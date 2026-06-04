from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from war_ai.headless.runner import run_match
from war_ai.headless.scenario import Scenario


def run_tournament(
    agent_names: list[str],
    scenarios: list[Scenario],
    games_per_matchup: int,
    output_dir: str | Path,
    save_replays: bool = True,
) -> dict[str, Any]:
    output = Path(output_dir)
    matches_dir = output / "matches"
    replays_dir = output / "replays"
    matches_dir.mkdir(parents=True, exist_ok=True)
    if save_replays:
        replays_dir.mkdir(parents=True, exist_ok=True)

    aggregates: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    match_records: list[dict[str, Any]] = []
    match_id = 0
    for scenario in scenarios:
        for agent_a in agent_names:
            for agent_b in agent_names:
                if agent_a == agent_b:
                    continue
                for game_index in range(games_per_matchup):
                    match_id += 1
                    seeded = Scenario(
                        **{
                            **scenario.to_dict(),
                            "seed": scenario.seed + game_index + match_id * 17,
                        }
                    )
                    result_path = matches_dir / f"match_{match_id:06d}.json"
                    replay_path = (
                        replays_dir / f"match_{match_id:06d}.jsonl" if save_replays else None
                    )
                    result = run_match(
                        agent_a,
                        agent_b,
                        seeded,
                        output=result_path,
                        replay=replay_path,
                    )
                    record = {
                        "match_id": match_id,
                        "scenario": scenario.name,
                        "agent_a": agent_a,
                        "agent_b": agent_b,
                        **result.to_dict(),
                    }
                    match_records.append(record)
                    for player_id, agent_name in enumerate((agent_a, agent_b)):
                        stats = aggregates[agent_name]
                        stats["games"] += 1
                        stats["wins"] += 1 if result.winner == player_id else 0
                        stats["draws"] += 1 if result.winner is None else 0
                        stats["duration_ticks"] += result.duration_ticks
                        stats["objectives"] += result.final_objectives_by_player.get(player_id, 0)
                        stats["control"] += result.final_control_score.get(player_id, 0.0)
                        stats["force"] += result.final_force_by_player.get(player_id, 0.0)
                        stats["invalid_commands"] += result.invalid_command_count_by_player.get(
                            player_id, 0
                        )

    summary: dict[str, dict[str, float]] = {}
    for agent_name, values in aggregates.items():
        games = max(1.0, values["games"])
        summary[agent_name] = {
            "games": values["games"],
            "wins": values["wins"],
            "draws": values["draws"],
            "win_rate": values["wins"] / games,
            "average_duration_ticks": values["duration_ticks"] / games,
            "average_objectives": values["objectives"] / games,
            "average_control": values["control"] / games,
            "average_force": values["force"] / games,
            "invalid_commands": values["invalid_commands"],
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps({"agents": summary, "matches": match_records}, indent=2), encoding="utf-8"
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "agent",
                "games",
                "wins",
                "draws",
                "win_rate",
                "average_duration_ticks",
                "average_objectives",
                "average_control",
                "average_force",
                "invalid_commands",
            ],
        )
        writer.writeheader()
        for agent_name, values in summary.items():
            writer.writerow({"agent": agent_name, **values})
    return {"agents": summary, "matches": match_records}
