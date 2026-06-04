from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from constants import CELL_SIZE, COLORS, COLS, ROWS, WORLD_X, WORLD_Y
from war_ai.sim.commands import (
    Command,
    CommandResult,
    HoldCommand,
    LegalActions,
    MoveCommand,
    ProduceCommand,
)
from war_ai.sim.state import (
    BuildingState,
    ObjectiveState,
    ProductionOrder,
    SimulationEvent,
    SimulationState,
    TerrainGrid,
    UnitState,
)
from wod_server import Environment, Troop

TICKS_PER_SECOND = 45.0
BASE_STEP_DISTANCE = 0.1
UNIT_ATTACK = 10.0
UNIT_DEFENSE = 10.0
UNIT_VISION = 75.0
UNIT_ATTACK_RANGE = 32.0


@dataclass
class StepResult:
    state: SimulationState
    command_results: list[CommandResult]
    events: list[SimulationEvent]


class EnvironmentAdapter:
    """Owns a real Environment and exposes a grounded, headless-friendly API."""

    def __init__(
        self,
        seed: int = 1,
        environment: Environment | None = None,
        initial_troops_per_player: int = 1,
        spawn_spread: float = 45.0,
        layout: str = "home",
    ) -> None:
        random.seed(seed)
        self.seed = seed
        self.environment = environment or Environment()
        self._add_starting_troops(initial_troops_per_player, spawn_spread, layout)
        self.tick = 0
        self.last_events: list[SimulationEvent] = []
        self.command_counts: Counter[int] = Counter()
        self.invalid_command_counts: Counter[int] = Counter()
        self._terrain = self._build_terrain()
        self._previous_units = self._unit_owner_map()
        self._previous_buildings = self._building_owner_map()

    def _add_starting_troops(self, count: int, spread: float, layout: str) -> None:
        for player_id, player in enumerate(self.environment.players):
            anchor = player.start_pos
            if layout == "facing_front" and len(self.environment.players) == 2:
                anchor = (
                    WORLD_X * (0.42 if player_id == 0 else 0.58),
                    WORLD_Y * 0.5,
                )
            while len(player.troops) < max(1, count):
                position = player.start_pos
                for _ in range(100):
                    candidate = (
                        max(0.0, min(WORLD_X, anchor[0] + random.uniform(-spread, spread))),
                        max(0.0, min(WORLD_Y, anchor[1] + random.uniform(-spread, spread))),
                    )
                    gx = candidate[0] / CELL_SIZE
                    gy = candidate[1] / CELL_SIZE
                    if (
                        self.environment.get_terrain_name(
                            self.environment.terrain_marching.get_grid_value(gx, gy),
                            self.environment.forest_marching.get_grid_value(gx, gy),
                        )
                        != "mountain"
                    ):
                        position = candidate
                        break
                player.troops.append(Troop(position, player))

    def _build_terrain(self) -> TerrainGrid:
        env = self.environment
        terrain_type: list[list[str]] = []
        movement_cost: list[list[float]] = []
        for x in range(ROWS + 1):
            type_column: list[str] = []
            cost_column: list[float] = []
            for y in range(COLS + 1):
                name = env.get_terrain_name(
                    env.terrain_marching.grid[x][y], env.forest_marching.grid[x][y]
                )
                type_column.append(name)
                speed = env.terrain_speeds[name]
                cost_column.append(1_000_000.0 if name == "mountain" else 1.0 / max(speed, 0.01))
            terrain_type.append(type_column)
            movement_cost.append(cost_column)
        return TerrainGrid(
            cell_size=CELL_SIZE,
            width=ROWS + 1,
            height=COLS + 1,
            elevation=[column[:] for column in env.terrain_marching.grid],
            forest=[column[:] for column in env.forest_marching.grid],
            terrain_type=terrain_type,
            movement_cost=movement_cost,
        )

    def _unit_owner_map(self) -> dict[int, int]:
        return {
            troop.id: player_id
            for player_id, player in enumerate(self.environment.players)
            for troop in player.troops
        }

    def _building_owner_map(self) -> dict[int, int | None]:
        players = self.environment.players
        return {
            city.id: players.index(city.owner) if city.owner in players else None
            for city in self.environment.cities
        }

    def snapshot(self, events: list[SimulationEvent] | None = None) -> SimulationState:
        env = self.environment
        units: list[UnitState] = []
        for player_id, player in enumerate(env.players):
            for troop in player.troops:
                path = [tuple(point) for point in troop.path]
                target = path[0] if path else (None, None)
                units.append(
                    UnitState(
                        id=troop.id,
                        owner=player_id,
                        unit_type="infantry",
                        x=float(troop.position[0]),
                        y=float(troop.position[1]),
                        health=float(troop.health),
                        max_health=100.0,
                        attack_value=UNIT_ATTACK,
                        defense_value=UNIT_DEFENSE,
                        speed=1.0,
                        vision_range=UNIT_VISION,
                        attack_range=UNIT_ATTACK_RANGE,
                        current_order="move" if path else "hold",
                        target_x=float(target[0]) if target[0] is not None else None,
                        target_y=float(target[1]) if target[1] is not None else None,
                        path=path,
                    )
                )

        buildings: list[BuildingState] = []
        objectives: list[ObjectiveState] = []
        for city in env.cities:
            owner = env.players.index(city.owner) if city.owner in env.players else None
            rally_path = [tuple(point) for point in city.path]
            rally = rally_path[-1] if rally_path else (None, None)
            owned_city_count = sum(1 for other in env.cities if other.owner is city.owner)
            troops_per_city = (
                len(city.owner.troops) / max(1, owned_city_count) if city.owner is not None else 0.0
            )
            production_ticks = 45.0 * 30.0 * troops_per_city
            progress = (
                min(1.0, city.timer / max(1.0, production_ticks)) if troops_per_city < 10.0 else 0.0
            )
            time_remaining = (
                max(0.0, production_ticks - city.timer) / TICKS_PER_SECOND
                if owner is not None and troops_per_city < 10.0
                else None
            )
            queue = (
                [
                    ProductionOrder(
                        unit_type="infantry",
                        progress=progress,
                        time_remaining=time_remaining,
                        rally_x=rally[0],
                        rally_y=rally[1],
                    )
                ]
                if owner is not None
                else []
            )
            buildings.append(
                BuildingState(
                    id=city.id,
                    owner=owner,
                    building_type="city",
                    x=float(city.position[0]),
                    y=float(city.position[1]),
                    production_queue=queue,
                    rally_path=rally_path,
                )
            )
            objectives.append(
                ObjectiveState(
                    id=city.id,
                    x=float(city.position[0]),
                    y=float(city.position[1]),
                    owner=owner,
                    value=1.0,
                )
            )
        return SimulationState(
            tick=self.tick,
            time_seconds=self.tick / TICKS_PER_SECOND,
            ticks_per_second=TICKS_PER_SECOND,
            map_width=WORLD_X,
            map_height=WORLD_Y,
            player_count=len(env.players),
            terrain=self._terrain,
            units=units,
            buildings=buildings,
            objectives=objectives,
            colors=COLORS[: len(env.players)],
            events=list(events if events is not None else self.last_events),
        )

    def legal_actions(self, player_id: int) -> LegalActions:
        state = self.snapshot()
        return LegalActions(
            player_id=player_id,
            unit_ids=[unit.id for unit in state.units_for(player_id)],
            building_ids=[building.id for building in state.buildings_for(player_id)],
            production_types=["infantry"],
            map_width=state.map_width,
            map_height=state.map_height,
        )

    def validate_command(self, player_id: int, command: Command) -> str | None:
        legal = self.legal_actions(player_id)
        if isinstance(command, (MoveCommand, HoldCommand)):
            if not command.unit_ids:
                return "command has no units"
            unknown = set(command.unit_ids) - set(legal.unit_ids)
            if unknown:
                return f"units are not owned by player {player_id}: {sorted(unknown)}"
        if isinstance(command, MoveCommand):
            return self._validate_target(command.target_x, command.target_y)
        if isinstance(command, ProduceCommand):
            if command.building_id not in legal.building_ids:
                return f"building {command.building_id} is not owned by player {player_id}"
            if command.unit_type not in legal.production_types:
                return f"unsupported unit type: {command.unit_type}"
            return self._validate_target(command.rally_x, command.rally_y)
        return None

    def _validate_target(self, x: float, y: float) -> str | None:
        if not (0 <= x <= WORLD_X and 0 <= y <= WORLD_Y):
            return f"target ({x:.1f}, {y:.1f}) is outside the map"
        gx = max(0, min(ROWS, int(round(x / CELL_SIZE))))
        gy = max(0, min(COLS, int(round(y / CELL_SIZE))))
        if self._terrain.terrain_type[gx][gy] == "mountain":
            return f"target ({x:.1f}, {y:.1f}) is mountain terrain"
        return None

    def step(self, commands_by_player: dict[int, list[Command]] | None = None) -> StepResult:
        troop_paths: list[tuple[int, list[tuple[float, float]]]] = []
        city_paths: list[tuple[int, list[tuple[float, float]]]] = []
        command_results: list[CommandResult] = []

        for player_id, commands in (commands_by_player or {}).items():
            for command in commands:
                self.command_counts[player_id] += 1
                reason = self.validate_command(player_id, command)
                if reason:
                    self.invalid_command_counts[player_id] += 1
                    command_results.append(CommandResult(player_id, command, False, reason))
                    continue
                command_results.append(CommandResult(player_id, command, True))
                if isinstance(command, MoveCommand):
                    path = [(float(command.target_x), float(command.target_y))]
                    troop_paths.extend((unit_id, path[:]) for unit_id in command.unit_ids)
                elif isinstance(command, HoldCommand):
                    troop_paths.extend((unit_id, []) for unit_id in command.unit_ids)
                elif isinstance(command, ProduceCommand):
                    city_paths.append(
                        (command.building_id, [(float(command.rally_x), float(command.rally_y))])
                    )

        self.environment.update_cities(city_paths)
        self.environment.update_troops(troop_paths)
        self.tick += 1
        events = self._collect_events(command_results)
        self.last_events = events
        return StepResult(self.snapshot(events), command_results, events)

    def _collect_events(self, command_results: list[CommandResult]) -> list[SimulationEvent]:
        events: list[SimulationEvent] = []
        current_units = self._unit_owner_map()
        current_buildings = self._building_owner_map()

        for unit_id, owner in self._previous_units.items():
            if unit_id not in current_units:
                events.append(SimulationEvent(self.tick, "unit_destroyed", owner, unit_id))
        for unit_id, owner in current_units.items():
            if unit_id not in self._previous_units:
                events.append(SimulationEvent(self.tick, "unit_produced", owner, unit_id))
        for building_id, owner in current_buildings.items():
            previous_owner = self._previous_buildings.get(building_id)
            if owner != previous_owner:
                events.append(
                    SimulationEvent(
                        self.tick,
                        "objective_captured",
                        owner,
                        building_id,
                        {"previous_owner": previous_owner},
                    )
                )
        for result in command_results:
            events.append(
                SimulationEvent(
                    self.tick,
                    "command_applied" if result.accepted else "command_rejected",
                    result.player_id,
                    None,
                    {"reason": result.reason, "command": type(result.command).__name__},
                )
            )

        self._previous_units = current_units
        self._previous_buildings = current_buildings
        return events

    def winner(self) -> int | None:
        owners = [owner for owner in self._building_owner_map().values() if owner is not None]
        if owners and len(set(owners)) == 1 and len(owners) == len(self.environment.cities):
            return owners[0]
        return None

    def state_score(self, player_id: int) -> float:
        state = self.snapshot()
        cities = sum(1 for building in state.buildings if building.owner == player_id)
        force = sum(unit.force_value for unit in state.units_for(player_id))
        return cities * 100.0 + force

    def load_state(self, state: SimulationState) -> None:
        """Replace dynamic environment state for replay/inspection helpers."""
        raise NotImplementedError("Live environments cannot be replaced from a snapshot")
