from __future__ import annotations

import json
from pathlib import Path

import typer

from war_ai.headless.runner import run_match
from war_ai.headless.scenario import Scenario


def main(
    scenario: Path = Path("scenarios/basic_01.json"),
    agent_a: str = "front_reinforcer",
    agent_b: str = "greedy_objective",
    max_ticks: int | None = None,
    output: Path = Path("runs/latest/result.json"),
    replay: Path = Path("runs/latest/replay.jsonl"),
    doctrine_a: Path | None = None,
    doctrine_b: Path | None = None,
    snapshot_interval: int = 0,
    snapshot_root: Path = Path("runs/snapshots"),
) -> None:
    loaded = Scenario.load(scenario)
    if max_ticks is not None:
        loaded = Scenario(**{**loaded.to_dict(), "max_ticks": max_ticks})
    result = run_match(
        agent_a,
        agent_b,
        loaded,
        output,
        replay,
        doctrine_a,
        doctrine_b,
        snapshot_interval,
        snapshot_root,
    )
    print(json.dumps(result.to_dict(), indent=2))


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
