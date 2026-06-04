from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from war_ai.agents.base import ScenarioInfo


@dataclass(frozen=True)
class Scenario:
    name: str = "basic_01"
    seed: int = 1
    max_ticks: int = 4500
    decision_interval: int = 45
    feature_interval: int = 45
    replay_interval: int = 45
    initial_troops_per_player: int = 6
    spawn_spread: float = 45.0
    layout: str = "home"

    def info(self) -> ScenarioInfo:
        return ScenarioInfo(self.name, self.seed, self.max_ticks, self.decision_interval)

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Scenario:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
