from __future__ import annotations

import math
from collections import deque

import numpy as np

from war_ai.features.models import BattlefieldFeatures, ContributionIndex, FrontSegment
from war_ai.sim.adapter import BASE_STEP_DISTANCE
from war_ai.sim.state import SimulationState, UnitState

TIME_WINDOWS = (5.0, 15.0, 30.0, 60.0)
TERRAIN_CODES = {"water": 0.0, "plains": 0.25, "forest": 0.5, "hill": 0.75, "mountain": 1.0}


class BattlefieldTensorBuilder:
    """Converts a grounded SimulationState into named battlefield intelligence channels."""

    def __init__(self, time_windows: tuple[float, ...] = TIME_WINDOWS) -> None:
        self.time_windows = time_windows

    def build(self, state: SimulationState, player_id: int) -> BattlefieldFeatures:
        shape = (state.terrain.width, state.terrain.height)
        cell_size = state.terrain.cell_size
        xs = np.arange(shape[0], dtype=float)[:, None] * cell_size
        ys = np.arange(shape[1], dtype=float)[None, :] * cell_size
        terrain_names = np.asarray(state.terrain.terrain_type)
        movement_cost = np.asarray(state.terrain.movement_cost, dtype=float)
        blocked = (terrain_names == "mountain") | ~np.isfinite(movement_cost)
        finite_cost = np.where(blocked, 4.0, movement_cost)
        terrain_type = np.vectorize(TERRAIN_CODES.get)(terrain_names)
        channels: dict[str, np.ndarray] = {
            "terrain_type": terrain_type.astype(float),
            "movement_cost": finite_cost,
            "friendly_infantry_density": np.zeros(shape, dtype=float),
            "enemy_infantry_density": np.zeros(shape, dtype=float),
            "friendly_total_force": np.zeros(shape, dtype=float),
            "enemy_total_force": np.zeros(shape, dtype=float),
            "friendly_threat": np.zeros(shape, dtype=float),
            "enemy_threat": np.zeros(shape, dtype=float),
            "friendly_control": np.zeros(shape, dtype=float),
            "enemy_control": np.zeros(shape, dtype=float),
            "objective_value": np.zeros(shape, dtype=float),
        }
        for side in ("friendly", "enemy"):
            channels[f"{side}_arrival_time"] = np.full(shape, np.inf, dtype=float)
            for window in self.time_windows:
                channels[f"{side}_force_{self._window_name(window)}"] = np.zeros(shape, dtype=float)

        contributions = ContributionIndex()
        nearest_ids: dict[str, np.ndarray] = {
            "friendly": np.full(shape, -1, dtype=np.int64),
            "enemy": np.full(shape, -1, dtype=np.int64),
        }

        for unit in state.units:
            side = "friendly" if unit.owner == player_id else "enemy"
            self._add_unit(
                state,
                unit,
                side,
                xs,
                ys,
                finite_cost,
                blocked,
                channels,
                contributions,
                nearest_ids[side],
            )

        self._add_production(
            state, player_id, xs, ys, finite_cost, blocked, channels, contributions
        )
        self._add_objectives(state, player_id, xs, ys, channels)
        channels["relative_force_now"] = (
            channels["friendly_total_force"] - channels["enemy_total_force"]
        )
        contributions.combine_signed(
            "relative_force_now", "friendly_total_force", "enemy_total_force"
        )
        channels["force_ratio_now"] = channels["friendly_total_force"] / np.maximum(
            channels["enemy_total_force"], 0.1
        )
        for window in self.time_windows:
            suffix = self._window_name(window)
            friendly = channels[f"friendly_force_{suffix}"]
            enemy = channels[f"enemy_force_{suffix}"]
            channels[f"relative_force_{suffix}"] = friendly - enemy
            contributions.combine_signed(
                f"relative_force_{suffix}",
                f"friendly_force_{suffix}",
                f"enemy_force_{suffix}",
            )
            channels[f"force_ratio_{suffix}"] = friendly / np.maximum(enemy, 0.1)

        friendly_control = channels["friendly_control"]
        enemy_control = channels["enemy_control"]
        control_total = friendly_control + enemy_control
        channels["contested_control"] = np.where(
            (friendly_control > 0.25) & (enemy_control > 0.25),
            np.minimum(friendly_control, enemy_control),
            0.0,
        )
        balance = 1.0 - np.abs(friendly_control - enemy_control) / np.maximum(control_total, 0.01)
        channels["frontline_probability"] = np.clip(
            channels["contested_control"] * balance, 0.0, None
        )
        channels["friendly_control"] = np.clip(friendly_control, 0.0, None)
        channels["enemy_control"] = np.clip(enemy_control, 0.0, None)

        for side, ids in nearest_ids.items():
            eta_name = f"{side}_arrival_time"
            eta = channels[eta_name]
            for gx, gy in zip(*np.where(ids >= 0), strict=False):
                contributions.set_single(
                    eta_name, int(gx), int(gy), int(ids[gx, gy]), float(eta[gx, gy])
                )

        fronts = self._extract_fronts(state, player_id, channels)
        return BattlefieldFeatures(
            player_id=player_id,
            tick=state.tick,
            channels=channels,
            contributions=contributions,
            fronts=fronts,
            time_windows=self.time_windows,
            notes={
                "arrival_time": "Terrain-adjusted approximate seconds from exact unit positions.",
                "force_windows": "Sum of exact unit force able to reach each cell by the window.",
                "production": "Queued future infantry is attributed to its real producing building ID.",
                "movement_cost": "Inverse native terrain speed; mountains render as blocked maximum.",
            },
        )

    def _add_unit(
        self,
        state: SimulationState,
        unit: UnitState,
        side: str,
        xs: np.ndarray,
        ys: np.ndarray,
        movement_cost: np.ndarray,
        blocked: np.ndarray,
        channels: dict[str, np.ndarray],
        contributions: ContributionIndex,
        nearest_ids: np.ndarray,
    ) -> None:
        distance = np.hypot(xs - unit.x, ys - unit.y)
        force = unit.force_value
        density_radius = 140.0
        density = force * np.clip(1.0 - distance / density_radius, 0.0, 1.0)
        density_name = f"{side}_infantry_density"
        force_name = f"{side}_total_force"
        channels[density_name] += density
        channels[force_name] += density

        threat_radius = unit.attack_range + unit.vision_range + unit.speed * 20.0
        threat = (
            unit.attack_value
            * unit.health_fraction
            * np.clip(1.0 - distance / threat_radius, 0.0, 1.0)
        )
        threat_name = f"{side}_threat"
        channels[threat_name] += threat

        control_radius = 180.0
        control = force * np.clip(1.0 - distance / control_radius, 0.0, 1.0)
        control_name = f"{side}_control"
        channels[control_name] += control / 10.0

        origin_x = max(
            0, min(state.terrain.width - 1, int(round(unit.x / state.terrain.cell_size)))
        )
        origin_y = max(
            0, min(state.terrain.height - 1, int(round(unit.y / state.terrain.cell_size)))
        )
        origin_cost = movement_cost[origin_x, origin_y]
        speed_world_per_second = BASE_STEP_DISTANCE * state.ticks_per_second * max(unit.speed, 0.01)
        eta = distance * ((movement_cost + origin_cost) * 0.5) / speed_world_per_second
        eta = np.where(blocked, np.inf, eta)
        eta_name = f"{side}_arrival_time"
        is_better = eta < channels[eta_name]
        channels[eta_name] = np.minimum(channels[eta_name], eta)
        nearest_ids[is_better] = unit.id

        self._index_positive(contributions, density_name, unit.id, density)
        self._index_positive(contributions, force_name, unit.id, density)
        self._index_positive(contributions, threat_name, unit.id, threat)
        self._index_positive(contributions, control_name, unit.id, control / 10.0)

        for window in self.time_windows:
            field_name = f"{side}_force_{self._window_name(window)}"
            available = np.where(eta <= window, force, 0.0)
            channels[field_name] += available
            self._index_positive(contributions, field_name, unit.id, available)

    def _add_objectives(
        self,
        state: SimulationState,
        player_id: int,
        xs: np.ndarray,
        ys: np.ndarray,
        channels: dict[str, np.ndarray],
    ) -> None:
        for objective in state.objectives:
            distance = np.hypot(xs - objective.x, ys - objective.y)
            importance = objective.value * (0.6 if objective.owner == player_id else 1.0)
            channels["objective_value"] += importance * np.clip(1.0 - distance / 220.0, 0.0, 1.0)
            if objective.owner is None:
                continue
            side = "friendly" if objective.owner == player_id else "enemy"
            channels[f"{side}_control"] += 1.5 * np.clip(1.0 - distance / 220.0, 0.0, 1.0)

    def _add_production(
        self,
        state: SimulationState,
        player_id: int,
        xs: np.ndarray,
        ys: np.ndarray,
        movement_cost: np.ndarray,
        blocked: np.ndarray,
        channels: dict[str, np.ndarray],
        contributions: ContributionIndex,
    ) -> None:
        speed_world_per_second = BASE_STEP_DISTANCE * state.ticks_per_second
        for building in state.buildings:
            side = "friendly" if building.owner == player_id else "enemy"
            if building.owner is None:
                continue
            distance = np.hypot(xs - building.x, ys - building.y)
            origin_x = max(
                0, min(state.terrain.width - 1, int(round(building.x / state.terrain.cell_size)))
            )
            origin_y = max(
                0, min(state.terrain.height - 1, int(round(building.y / state.terrain.cell_size)))
            )
            origin_cost = movement_cost[origin_x, origin_y]
            travel_time = distance * ((movement_cost + origin_cost) * 0.5) / speed_world_per_second
            travel_time = np.where(blocked, np.inf, travel_time)
            for order in building.production_queue:
                if order.time_remaining is None:
                    continue
                eta = travel_time + order.time_remaining
                for window in self.time_windows:
                    field_name = f"{side}_force_{self._window_name(window)}"
                    available = np.where(eta <= window, 10.0, 0.0)
                    channels[field_name] += available
                    self._index_positive(contributions, field_name, building.id, available)

    @staticmethod
    def _index_positive(
        contributions: ContributionIndex, field_name: str, unit_id: int, values: np.ndarray
    ) -> None:
        for gx, gy in zip(*np.where(values > 1e-5), strict=False):
            contributions.add(field_name, int(gx), int(gy), unit_id, float(values[gx, gy]))

    def _extract_fronts(
        self, state: SimulationState, player_id: int, channels: dict[str, np.ndarray]
    ) -> list[FrontSegment]:
        probability = channels["frontline_probability"]
        active = probability > 0.08
        visited = np.zeros(active.shape, dtype=bool)
        fronts: list[FrontSegment] = []
        next_id = 1
        for start_x, start_y in zip(*np.where(active), strict=False):
            if visited[start_x, start_y]:
                continue
            cells: list[tuple[int, int]] = []
            queue = deque([(int(start_x), int(start_y))])
            visited[start_x, start_y] = True
            while queue:
                gx, gy = queue.popleft()
                cells.append((gx, gy))
                for nx, ny in ((gx - 1, gy), (gx + 1, gy), (gx, gy - 1), (gx, gy + 1)):
                    if (
                        0 <= nx < active.shape[0]
                        and 0 <= ny < active.shape[1]
                        and active[nx, ny]
                        and not visited[nx, ny]
                    ):
                        visited[nx, ny] = True
                        queue.append((nx, ny))
            if len(cells) < 2:
                continue
            fronts.append(self._summarize_front(next_id, cells, state, player_id, channels))
            next_id += 1
        return fronts

    def _summarize_front(
        self,
        front_id: int,
        cells: list[tuple[int, int]],
        state: SimulationState,
        player_id: int,
        channels: dict[str, np.ndarray],
    ) -> FrontSegment:
        indices = tuple(np.asarray(axis) for axis in zip(*cells, strict=False))
        center_gx = float(np.mean(indices[0]))
        center_gy = float(np.mean(indices[1]))
        center_x = center_gx * state.terrain.cell_size
        center_y = center_gy * state.terrain.cell_size

        def mean(field: str) -> float:
            return float(np.mean(channels[field][indices]))

        friendly_now = mean("friendly_total_force")
        enemy_now = mean("enemy_total_force")
        friendly_by_time = {
            window: mean(f"friendly_force_{self._window_name(window)}")
            for window in self.time_windows
        }
        enemy_by_time = {
            window: mean(f"enemy_force_{self._window_name(window)}") for window in self.time_windows
        }
        friendly_15 = friendly_by_time.get(15.0, friendly_now)
        enemy_15 = enemy_by_time.get(15.0, enemy_now)
        total_15 = friendly_15 + enemy_15 + 0.1
        collapse_risk = max(0.0, min(1.0, 0.5 + (enemy_15 - friendly_15) / total_15))
        breakthrough = max(0.0, min(1.0, 0.5 + (friendly_15 - enemy_15) / total_15))
        nearby_radius = 300.0
        nearby_units = [
            unit
            for unit in state.units
            if math.hypot(unit.x - center_x, unit.y - center_y) <= nearby_radius
        ]
        nearby_objectives = [
            objective
            for objective in state.objectives
            if math.hypot(objective.x - center_x, objective.y - center_y) <= nearby_radius
        ]
        return FrontSegment(
            id=front_id,
            cells=cells,
            center_x=center_x,
            center_y=center_y,
            length_estimate=math.sqrt(len(cells)) * state.terrain.cell_size,
            friendly_force_now=friendly_now,
            enemy_force_now=enemy_now,
            friendly_force_by_time=friendly_by_time,
            enemy_force_by_time=enemy_by_time,
            terrain_defensibility=mean("movement_cost"),
            objective_value_nearby=sum(objective.value for objective in nearby_objectives),
            collapse_risk=collapse_risk,
            breakthrough_opportunity=breakthrough,
            friendly_unit_ids=[unit.id for unit in nearby_units if unit.owner == player_id],
            enemy_unit_ids=[unit.id for unit in nearby_units if unit.owner != player_id],
            objective_ids=[objective.id for objective in nearby_objectives],
        )

    @staticmethod
    def _window_name(window: float) -> str:
        return f"{int(window)}s"
