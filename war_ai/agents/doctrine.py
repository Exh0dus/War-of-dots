from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Doctrine:
    aggression: float = 0.65
    loss_tolerance: float = 0.45
    reserve_commitment_threshold: float = 0.55
    preferred_attack_concentration: float = 0.7
    flanking_preference: float = 0.5
    supply_caution: float = 0.55
    retreat_threshold: float = 0.3
    objective_obsession: float = 0.65

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Doctrine:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def random(cls, rng: random.Random) -> Doctrine:
        return cls(**{key: rng.random() for key in cls.__dataclass_fields__})

    def mutate(self, rng: random.Random, scale: float = 0.15) -> Doctrine:
        values = {}
        for key, value in self.to_dict().items():
            values[key] = max(0.0, min(1.0, value + rng.gauss(0.0, scale)))
        return Doctrine(**values)

    def crossover(self, other: Doctrine, rng: random.Random) -> Doctrine:
        return Doctrine(
            **{
                key: (value if rng.random() < 0.5 else other.to_dict()[key])
                for key, value in self.to_dict().items()
            }
        )
