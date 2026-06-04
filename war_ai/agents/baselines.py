from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path

from war_ai.agents.base import GeneralAgent
from war_ai.agents.doctrine import Doctrine
from war_ai.features.models import BattlefieldFeatures, FrontSegment
from war_ai.sim.commands import Command, LegalActions, MoveCommand, ProduceCommand
from war_ai.sim.state import SimulationState, UnitState


class RandomLegalAgent(GeneralAgent):
    name = "random"

    def __init__(self, seed: int = 1) -> None:
        super().__init__()
        self.rng = random.Random(seed)

    def decide(
        self,
        state: SimulationState,
        derived: BattlefieldFeatures,
        legal_actions: LegalActions,
    ) -> list[Command]:
        commands: list[Command] = []
        targets = [objective for objective in state.objectives if objective.owner != self.player_id]
        if not targets:
            targets = state.objectives
        for unit_id in legal_actions.unit_ids:
            if self.rng.random() < 0.45 and targets:
                target = self.rng.choice(targets)
                commands.append(
                    MoveCommand([unit_id], target.x, target.y, priority=self.rng.random())
                )
        for building_id in legal_actions.building_ids:
            if self.rng.random() < 0.35 and targets:
                target = self.rng.choice(targets)
                commands.append(
                    ProduceCommand(building_id, "infantry", target.x, target.y, "random reserve")
                )
        return commands


class GreedyObjectiveAgent(GeneralAgent):
    name = "greedy_objective"

    def decide(
        self,
        state: SimulationState,
        derived: BattlefieldFeatures,
        legal_actions: LegalActions,
    ) -> list[Command]:
        objectives = [
            objective for objective in state.objectives if objective.owner != self.player_id
        ]
        if not objectives:
            return []
        grouped: dict[int, list[int]] = defaultdict(list)
        objective_by_id = {objective.id: objective for objective in objectives}
        for unit in state.units_for(self.player_id):
            target = min(
                objectives,
                key=lambda objective: math.hypot(unit.x - objective.x, unit.y - objective.y)
                / max(objective.value, 0.1),
            )
            grouped[target.id].append(unit.id)
        commands: list[Command] = [
            MoveCommand(unit_ids, objective_by_id[target_id].x, objective_by_id[target_id].y)
            for target_id, unit_ids in grouped.items()
        ]
        highest = max(objectives, key=lambda objective: objective.value)
        commands.extend(
            ProduceCommand(building_id, "infantry", highest.x, highest.y, "capture objective")
            for building_id in legal_actions.building_ids
        )
        return commands


class FrontReinforcerAgent(GeneralAgent):
    name = "front_reinforcer"

    def __init__(self, doctrine: Doctrine | None = None) -> None:
        super().__init__()
        self.doctrine = doctrine or Doctrine()

    def decide(
        self,
        state: SimulationState,
        derived: BattlefieldFeatures,
        legal_actions: LegalActions,
    ) -> list[Command]:
        units = state.units_for(self.player_id)
        if not units:
            return []
        if not derived.fronts:
            return self._objective_fallback(state, units, legal_actions)

        ranked_fronts = sorted(derived.fronts, key=self._front_priority, reverse=True)
        assignments: dict[int, list[int]] = defaultdict(list)
        retreats: dict[int, list[int]] = defaultdict(list)
        front_by_id = {front.id: front for front in ranked_fronts}
        owned_objectives = [o for o in state.objectives if o.owner == self.player_id]
        objective_by_id = {objective.id: objective for objective in owned_objectives}

        for unit in units:
            front = self._select_front(unit, ranked_fronts)
            if front is None:
                continue
            if (
                owned_objectives
                and front.collapse_risk > 1.0 - self.doctrine.retreat_threshold
                and front.collapse_risk > self.doctrine.loss_tolerance
            ):
                refuge = min(
                    owned_objectives,
                    key=lambda objective: math.hypot(unit.x - objective.x, unit.y - objective.y),
                )
                retreats[refuge.id].append(unit.id)
                continue
            guarding = any(
                math.hypot(unit.x - objective.x, unit.y - objective.y) < 90.0
                for objective in owned_objectives
            )
            if guarding and self.doctrine.supply_caution > front.collapse_risk:
                continue
            eta = math.hypot(unit.x - front.center_x, unit.y - front.center_y) / 4.5
            useful_window = 15.0 + 45.0 * self.doctrine.loss_tolerance
            if eta <= useful_window:
                assignments[front.id].append(unit.id)

        commands: list[Command] = []
        for objective_id, unit_ids in retreats.items():
            objective = objective_by_id[objective_id]
            commands.append(
                MoveCommand(
                    unit_ids,
                    objective.x,
                    objective.y,
                    engagement_rule="retreat",
                    priority=1.0,
                )
            )
        for front_id, unit_ids in assignments.items():
            front = front_by_id[front_id]
            target_x, target_y = self._flank_target(front, state)
            commands.append(
                MoveCommand(
                    unit_ids,
                    target_x,
                    target_y,
                    engagement_rule="attack_move",
                    priority=self._front_priority(front),
                )
            )

        best_front = ranked_fronts[0]
        rally_x, rally_y = self._safe_target(state, best_front.center_x, best_front.center_y)
        commands.extend(
            ProduceCommand(
                building_id,
                "infantry",
                rally_x,
                rally_y,
                "front reinforcement",
            )
            for building_id in legal_actions.building_ids
        )
        return commands

    def _front_priority(self, front: FrontSegment) -> float:
        defensive = front.collapse_risk * (
            self.doctrine.reserve_commitment_threshold + self.doctrine.supply_caution
        )
        offensive = front.breakthrough_opportunity * (
            self.doctrine.aggression + self.doctrine.preferred_attack_concentration
        )
        objective = min(1.0, front.objective_value_nearby / 3.0) * self.doctrine.objective_obsession
        return defensive + offensive + objective

    def _select_front(self, unit: UnitState, fronts: list[FrontSegment]) -> FrontSegment | None:
        if not fronts:
            return None
        return max(
            fronts,
            key=lambda front: self._front_priority(front)
            - math.hypot(unit.x - front.center_x, unit.y - front.center_y) / 1000.0,
        )

    def _flank_target(self, front: FrontSegment, state: SimulationState) -> tuple[float, float]:
        offset = (self.doctrine.flanking_preference - 0.5) * 160.0
        return self._safe_target(
            state,
            max(0.0, min(state.map_width, front.center_x)),
            max(0.0, min(state.map_height, front.center_y + offset)),
        )

    @staticmethod
    def _safe_target(state: SimulationState, x: float, y: float) -> tuple[float, float]:
        cell = state.terrain.cell_size
        gx = max(0, min(state.terrain.width - 1, int(round(x / cell))))
        gy = max(0, min(state.terrain.height - 1, int(round(y / cell))))
        for radius in range(max(state.terrain.width, state.terrain.height)):
            for nx in range(max(0, gx - radius), min(state.terrain.width, gx + radius + 1)):
                for ny in range(max(0, gy - radius), min(state.terrain.height, gy + radius + 1)):
                    if state.terrain.terrain_type[nx][ny] != "mountain":
                        return nx * cell, ny * cell
        return x, y

    def _objective_fallback(
        self, state: SimulationState, units: list[UnitState], legal_actions: LegalActions
    ) -> list[Command]:
        objectives = [
            objective for objective in state.objectives if objective.owner != self.player_id
        ]
        if not objectives:
            return []
        target = max(
            objectives,
            key=lambda objective: objective.value
            - min(math.hypot(unit.x - objective.x, unit.y - objective.y) for unit in units)
            / 2000.0,
        )
        commands: list[Command] = [
            MoveCommand(
                [unit.id for unit in units],
                target.x,
                target.y,
                engagement_rule="attack_move",
                priority=self.doctrine.objective_obsession,
            )
        ]
        commands.extend(
            ProduceCommand(building_id, "infantry", target.x, target.y, "objective reinforcement")
            for building_id in legal_actions.building_ids
        )
        return commands


def create_agent(name: str, doctrine_path: str | Path | None = None, seed: int = 1) -> GeneralAgent:
    normalized = name.strip().lower().replace("-", "_")
    if normalized in {"random", "random_legal"}:
        return RandomLegalAgent(seed)
    if normalized in {"greedy", "greedy_objective"}:
        return GreedyObjectiveAgent()
    if normalized in {"front", "front_reinforcer"}:
        doctrine = Doctrine.load(doctrine_path) if doctrine_path else Doctrine()
        return FrontReinforcerAgent(doctrine)
    if normalized in {"human", "none"}:
        return GreedyObjectiveAgent()
    raise ValueError(f"Unknown agent: {name}")
