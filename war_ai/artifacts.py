from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

from war_ai.features.models import BattlefieldFeatures
from war_ai.sim.state import SimulationState


def export_snapshot(
    state: SimulationState,
    features: BattlefieldFeatures,
    root: str | Path = "runs/snapshots",
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(root) / f"run_{stamp}" / f"tick_{state.tick:06d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "state.json").write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    (run_dir / "fronts.json").write_text(
        json.dumps([front.to_dict() for front in features.fronts], indent=2),
        encoding="utf-8",
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "tick": state.tick,
                "time_seconds": state.time_seconds,
                "player_id": features.player_id,
                "channels": sorted(features.channels),
                "time_windows": features.time_windows,
                "notes": features.notes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    savez_compressed = cast(Any, np.savez_compressed)
    savez_compressed(run_dir / "channels.npz", **features.channels)
    return run_dir


def load_snapshot(path: str | Path) -> tuple[SimulationState, dict[str, np.ndarray]]:
    snapshot = Path(path)
    state = SimulationState.from_dict(
        json.loads((snapshot / "state.json").read_text(encoding="utf-8"))
    )
    with np.load(snapshot / "channels.npz") as stored:
        channels = {name: stored[name] for name in stored.files}
    return state, channels
