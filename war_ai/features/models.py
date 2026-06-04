from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldContribution:
    field_name: str
    grid_x: int
    grid_y: int
    contributing_unit_ids: list[int]
    contribution_values: dict[int, float]


class ContributionIndex:
    def __init__(self, max_units_per_cell: int = 8) -> None:
        self.max_units_per_cell = max_units_per_cell
        self._values: dict[tuple[str, int, int], dict[int, float]] = {}

    def add(self, field_name: str, grid_x: int, grid_y: int, unit_id: int, value: float) -> None:
        if abs(value) <= 1e-6:
            return
        key = (field_name, grid_x, grid_y)
        values = self._values.setdefault(key, {})
        values[unit_id] = values.get(unit_id, 0.0) + float(value)
        if len(values) > self.max_units_per_cell * 2:
            best = sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[
                : self.max_units_per_cell
            ]
            self._values[key] = dict(best)

    def set_single(
        self, field_name: str, grid_x: int, grid_y: int, unit_id: int, value: float
    ) -> None:
        self._values[(field_name, grid_x, grid_y)] = {unit_id: float(value)}

    def get(self, field_name: str, grid_x: int, grid_y: int) -> FieldContribution:
        values = self._values.get((field_name, grid_x, grid_y), {})
        best = sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[
            : self.max_units_per_cell
        ]
        return FieldContribution(
            field_name=field_name,
            grid_x=grid_x,
            grid_y=grid_y,
            contributing_unit_ids=[unit_id for unit_id, _ in best],
            contribution_values={unit_id: value for unit_id, value in best},
        )

    def combine_signed(self, target: str, positive: str, negative: str) -> None:
        for (field_name, grid_x, grid_y), values in list(self._values.items()):
            if field_name not in {positive, negative}:
                continue
            sign = 1.0 if field_name == positive else -1.0
            for unit_id, value in values.items():
                self.add(target, grid_x, grid_y, unit_id, sign * value)


@dataclass(frozen=True)
class FrontSegment:
    id: int
    cells: list[tuple[int, int]]
    center_x: float
    center_y: float
    length_estimate: float
    friendly_force_now: float
    enemy_force_now: float
    friendly_force_by_time: dict[float, float]
    enemy_force_by_time: dict[float, float]
    terrain_defensibility: float
    objective_value_nearby: float
    collapse_risk: float
    breakthrough_opportunity: float
    friendly_unit_ids: list[int] = field(default_factory=list)
    enemy_unit_ids: list[int] = field(default_factory=list)
    objective_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BattlefieldFeatures:
    player_id: int
    tick: int
    channels: dict[str, np.ndarray]
    contributions: ContributionIndex
    fronts: list[FrontSegment]
    time_windows: tuple[float, ...]
    notes: dict[str, str] = field(default_factory=dict)

    def channel(self, name: str) -> np.ndarray:
        if name not in self.channels:
            raise KeyError(f"Unknown battlefield channel: {name}")
        return self.channels[name]

    def inspect_cell(self, grid_x: int, grid_y: int, field_name: str) -> dict[str, Any]:
        grid_x = max(0, min(self.channels[field_name].shape[0] - 1, grid_x))
        grid_y = max(0, min(self.channels[field_name].shape[1] - 1, grid_y))
        contribution = self.contributions.get(field_name, grid_x, grid_y)
        return {
            "field": field_name,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "value": float(self.channels[field_name][grid_x, grid_y]),
            "contributors": contribution.contribution_values,
        }
