from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from war_ai.headless.scoring import GameResult
from war_ai.sim.commands import CommandResult, command_to_dict
from war_ai.sim.state import SimulationState, TerrainGrid


class ReplayWriter:
    def __init__(
        self, path: str | Path, metadata: dict[str, Any], initial: SimulationState
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf-8")
        self._write(
            {
                "record_type": "header",
                "metadata": metadata,
                "terrain": initial.to_dict()["terrain"],
            }
        )

    def frame(self, state: SimulationState, command_results: Iterable[CommandResult]) -> None:
        self._write(
            {
                "record_type": "frame",
                "state": state.to_dict(include_terrain=False),
                "commands": [
                    {
                        "player_id": result.player_id,
                        "accepted": result.accepted,
                        "reason": result.reason,
                        "command": command_to_dict(result.command),
                    }
                    for result in command_results
                ],
            }
        )

    def finish(self, result: GameResult) -> None:
        self._write({"record_type": "result", "result": result.to_dict()})
        self.file.close()

    def _write(self, record: dict[str, Any]) -> None:
        self.file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def load_replay(path: str | Path) -> tuple[dict[str, Any], TerrainGrid, list[dict[str, Any]], dict]:
    header: dict[str, Any] | None = None
    frames: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["record_type"] == "header":
                header = record
            elif record["record_type"] == "frame":
                frames.append(record)
            elif record["record_type"] == "result":
                result = record["result"]
    if header is None:
        raise ValueError(f"Replay has no header: {path}")
    return header["metadata"], TerrainGrid(**header["terrain"]), frames, result
