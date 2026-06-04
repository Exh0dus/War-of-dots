from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from war_ai.features.models import BattlefieldFeatures
from war_ai.sim.commands import Command, LegalActions
from war_ai.sim.state import SimulationState


@dataclass(frozen=True)
class ScenarioInfo:
    name: str
    seed: int
    max_ticks: int
    decision_interval: int


class GeneralAgent(ABC):
    name = "base"

    def __init__(self) -> None:
        self.player_id = -1
        self.scenario: ScenarioInfo | None = None

    def begin_game(self, player_id: int, scenario: ScenarioInfo) -> None:
        self.player_id = player_id
        self.scenario = scenario

    @abstractmethod
    def decide(
        self,
        state: SimulationState,
        derived: BattlefieldFeatures,
        legal_actions: LegalActions,
    ) -> list[Command]:
        raise NotImplementedError

    def end_game(self, result: Any) -> None:
        pass
