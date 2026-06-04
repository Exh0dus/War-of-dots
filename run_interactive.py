from __future__ import annotations

from pathlib import Path

import typer

from war_ai.viz.viewer import BattlefieldViewer


def main(
    seed: int = 1,
    agent_a: str = "front_reinforcer",
    agent_b: str = "greedy_objective",
    max_frames: int = 0,
    screenshot: Path | None = None,
) -> None:
    BattlefieldViewer.live(seed, agent_a, agent_b).run(max_frames, screenshot)


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
