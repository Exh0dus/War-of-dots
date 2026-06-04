from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from war_ai.features.models import BattlefieldFeatures
from war_ai.sim.adapter import EnvironmentAdapter
from war_ai.sim.state import SimulationState


@dataclass
class GameResult:
    winner: int | None
    duration_ticks: int
    duration_seconds: float
    termination_reason: str
    objectives_captured_by_player: dict[int, int]
    final_objectives_by_player: dict[int, int]
    final_control_score: dict[int, float]
    units_destroyed_by_player: dict[int, int]
    unit_value_lost_by_player: dict[int, float]
    unit_value_produced_by_player: dict[int, float]
    final_force_by_player: dict[int, float]
    average_front_stability: dict[int, float]
    max_breakthrough_depth: dict[int, float]
    average_supply_or_distance_penalty: dict[int, float]
    production_efficiency: dict[int, float]
    encirclement_events: list[dict[str, Any]]
    command_count_by_player: dict[int, int]
    invalid_command_count_by_player: dict[int, int]
    agents: dict[int, str] = field(default_factory=dict)
    doctrines: dict[int, dict[str, float]] = field(default_factory=dict)
    scenario: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MatchMetrics:
    def __init__(self, player_count: int) -> None:
        self.player_count = player_count
        self.captures: Counter[int] = Counter()
        self.destroyed: Counter[int] = Counter()
        self.lost: Counter[int] = Counter()
        self.produced: Counter[int] = Counter()
        self.front_stability: dict[int, list[float]] = {
            player: [] for player in range(player_count)
        }
        self.breakthrough: dict[int, float] = {player: 0.0 for player in range(player_count)}
        self.supply_penalties: dict[int, list[float]] = {
            player: [] for player in range(player_count)
        }
        self.encirclement_events: list[dict[str, Any]] = []
        self._encircled_players: set[int] = set()

    def observe_state(self, state: SimulationState) -> None:
        for event in state.events:
            if event.event_type == "objective_captured" and event.player_id is not None:
                self.captures[event.player_id] += 1
            elif event.event_type == "unit_destroyed" and event.player_id is not None:
                self.lost[event.player_id] += 10
                if self.player_count == 2:
                    self.destroyed[1 - event.player_id] += 1
            elif event.event_type == "unit_produced" and event.player_id is not None:
                self.produced[event.player_id] += 10
        diagonal = max(1.0, (state.map_width**2 + state.map_height**2) ** 0.5)
        for player_id in range(self.player_count):
            units = state.units_for(player_id)
            owned = [objective for objective in state.objectives if objective.owner == player_id]
            if units and owned:
                distances = [
                    min(
                        ((unit.x - objective.x) ** 2 + (unit.y - objective.y) ** 2) ** 0.5
                        for objective in owned
                    )
                    / diagonal
                    for unit in units
                ]
                penalty = float(np.mean(distances))
            elif units:
                penalty = 1.0
            else:
                penalty = 0.0
            self.supply_penalties[player_id].append(penalty)
            if penalty > 0.6 and player_id not in self._encircled_players:
                self._encircled_players.add(player_id)
                self.encirclement_events.append(
                    {"tick": state.tick, "player_id": player_id, "distance_penalty": penalty}
                )
            elif penalty < 0.4:
                self._encircled_players.discard(player_id)

    def observe_features(self, player_id: int, features: BattlefieldFeatures) -> None:
        if features.fronts:
            stability = 1.0 - float(np.mean([front.collapse_risk for front in features.fronts]))
            breakthrough = float(max(front.breakthrough_opportunity for front in features.fronts))
        else:
            stability = 1.0
            breakthrough = 0.0
        self.front_stability[player_id].append(stability)
        self.breakthrough[player_id] = max(self.breakthrough[player_id], breakthrough)

    def finish(
        self,
        adapter: EnvironmentAdapter,
        state: SimulationState,
        features_by_player: dict[int, BattlefieldFeatures],
        winner: int | None,
        reason: str,
        agents: dict[int, str],
        doctrines: dict[int, dict[str, float]],
        scenario: dict[str, Any],
    ) -> GameResult:
        objectives = Counter(
            objective.owner for objective in state.objectives if objective.owner is not None
        )
        final_force = {
            player: sum(unit.force_value for unit in state.units_for(player))
            for player in range(self.player_count)
        }
        control = {
            player: float(np.mean(features_by_player[player].channels["friendly_control"]))
            for player in range(self.player_count)
        }
        stability = {
            player: (
                float(np.mean(self.front_stability[player]))
                if self.front_stability[player]
                else 1.0
            )
            for player in range(self.player_count)
        }
        return GameResult(
            winner=winner,
            duration_ticks=state.tick,
            duration_seconds=state.time_seconds,
            termination_reason=reason,
            objectives_captured_by_player=dict(self.captures),
            final_objectives_by_player={
                player: objectives[player] for player in range(self.player_count)
            },
            final_control_score=control,
            units_destroyed_by_player=dict(self.destroyed),
            unit_value_lost_by_player=dict(self.lost),
            unit_value_produced_by_player=dict(self.produced),
            final_force_by_player=final_force,
            average_front_stability=stability,
            max_breakthrough_depth=dict(self.breakthrough),
            average_supply_or_distance_penalty={
                player: (
                    float(np.mean(self.supply_penalties[player]))
                    if self.supply_penalties[player]
                    else 0.0
                )
                for player in range(self.player_count)
            },
            production_efficiency={
                player: self.produced[player] / max(1.0, self.lost[player])
                for player in range(self.player_count)
            },
            encirclement_events=self.encirclement_events,
            command_count_by_player={
                player: adapter.command_counts[player] for player in range(self.player_count)
            },
            invalid_command_count_by_player={
                player: adapter.invalid_command_counts[player]
                for player in range(self.player_count)
            },
            agents=agents,
            doctrines=doctrines,
            scenario=scenario,
        )
