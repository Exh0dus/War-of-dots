from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, TypeAlias


@dataclass(frozen=True)
class MoveCommand:
    unit_ids: list[int]
    target_x: float
    target_y: float
    engagement_rule: str | None = None
    priority: float = 1.0


@dataclass(frozen=True)
class ProduceCommand:
    building_id: int
    unit_type: str
    rally_x: float
    rally_y: float
    intended_role: str | None = None


@dataclass(frozen=True)
class HoldCommand:
    unit_ids: list[int]


Command: TypeAlias = MoveCommand | ProduceCommand | HoldCommand
CommandType = Literal["move", "produce", "hold"]


@dataclass(frozen=True)
class CommandResult:
    player_id: int
    command: Command
    accepted: bool
    reason: str = ""


@dataclass(frozen=True)
class LegalActions:
    player_id: int
    unit_ids: list[int]
    building_ids: list[int]
    production_types: list[str]
    map_width: int
    map_height: int


def command_to_dict(command: Command) -> dict[str, Any]:
    command_type = {
        MoveCommand: "move",
        ProduceCommand: "produce",
        HoldCommand: "hold",
    }[type(command)]
    return {"type": command_type, **asdict(command)}


def command_from_dict(data: dict[str, Any]) -> Command:
    command_type = data["type"]
    values = {key: value for key, value in data.items() if key != "type"}
    if command_type == "move":
        return MoveCommand(**values)
    if command_type == "produce":
        return ProduceCommand(**values)
    if command_type == "hold":
        return HoldCommand(**values)
    raise ValueError(f"Unknown command type: {command_type}")
