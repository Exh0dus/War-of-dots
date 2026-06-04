from __future__ import annotations

import json
from pathlib import Path

import typer

from war_ai.headless.scenario import Scenario
from war_ai.headless.tournament import run_tournament


def main(
    agents: str = "random,greedy_objective,front_reinforcer",
    scenarios: str = "scenarios/basic_01.json",
    games_per_matchup: int = 1,
    output: Path = Path("runs/tournament_latest"),
    save_replays: bool = True,
    max_ticks: int | None = None,
) -> None:
    loaded = [Scenario.load(path.strip()) for path in scenarios.split(",")]
    if max_ticks is not None:
        loaded = [Scenario(**{**scenario.to_dict(), "max_ticks": max_ticks}) for scenario in loaded]
    summary = run_tournament(agents.split(","), loaded, games_per_matchup, output, save_replays)
    print(json.dumps(summary["agents"], indent=2))


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
