from __future__ import annotations

from pathlib import Path

import typer

from war_ai.viz.viewer import BattlefieldViewer


def main(replay: Path, max_frames: int = 0, screenshot: Path | None = None) -> None:
    BattlefieldViewer.replay(replay).run(max_frames, screenshot)


def cli() -> None:
    typer.run(main)


if __name__ == "__main__":
    cli()
