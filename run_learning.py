from __future__ import annotations

import json
from pathlib import Path

import typer

from war_ai.headless.scenario import Scenario
from war_ai.learning import EvolutionTrainer


def main(
    scenario: Path = Path("scenarios/basic_01.json"),
    population: int = 6,
    generations: int = 3,
    max_ticks: int | None = None,
    output: Path = Path("runs/learning_latest"),
    seed: int = 1,
) -> None:
    loaded = Scenario.load(scenario)
    if max_ticks is not None:
        loaded = Scenario(**{**loaded.to_dict(), "max_ticks": max_ticks})
    best = EvolutionTrainer(loaded, population, generations, seed, output).run()
    print(json.dumps({"fitness": best.fitness, "doctrine": best.doctrine.to_dict()}, indent=2))


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
