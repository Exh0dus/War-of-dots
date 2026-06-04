from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TerrainGrid:
    cell_size: float
    width: int
    height: int
    elevation: list[list[float]]
    forest: list[list[float]]
    terrain_type: list[list[str]]
    movement_cost: list[list[float]]


@dataclass(frozen=True)
class UnitState:
    id: int
    owner: int
    unit_type: str
    x: float
    y: float
    health: float
    max_health: float
    attack_value: float
    defense_value: float
    speed: float
    vision_range: float
    attack_range: float
    current_order: str | None
    target_x: float | None
    target_y: float | None
    path: list[tuple[float, float]] = field(default_factory=list)

    @property
    def health_fraction(self) -> float:
        return max(0.0, min(1.0, self.health / max(self.max_health, 1.0)))

    @property
    def force_value(self) -> float:
        return (self.attack_value + self.defense_value) * 0.5 * self.health_fraction


@dataclass(frozen=True)
class ProductionOrder:
    unit_type: str
    progress: float
    time_remaining: float | None = None
    rally_x: float | None = None
    rally_y: float | None = None
    intended_role: str | None = None


@dataclass(frozen=True)
class BuildingState:
    id: int
    owner: int | None
    building_type: str
    x: float
    y: float
    production_queue: list[ProductionOrder] = field(default_factory=list)
    rally_path: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class ObjectiveState:
    id: int
    x: float
    y: float
    owner: int | None
    value: float


@dataclass(frozen=True)
class SimulationEvent:
    tick: int
    event_type: str
    player_id: int | None
    entity_id: int | None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationState:
    tick: int
    time_seconds: float
    ticks_per_second: float
    map_width: int
    map_height: int
    player_count: int
    terrain: TerrainGrid
    units: list[UnitState]
    buildings: list[BuildingState]
    objectives: list[ObjectiveState]
    colors: list[tuple[int, int, int]]
    events: list[SimulationEvent] = field(default_factory=list)

    def units_for(self, player_id: int) -> list[UnitState]:
        return [unit for unit in self.units if unit.owner == player_id]

    def enemy_units_for(self, player_id: int) -> list[UnitState]:
        return [unit for unit in self.units if unit.owner != player_id]

    def buildings_for(self, player_id: int) -> list[BuildingState]:
        return [building for building in self.buildings if building.owner == player_id]

    def to_dict(self, include_terrain: bool = True) -> dict[str, Any]:
        result = asdict(self)
        if not include_terrain:
            result.pop("terrain", None)
        return result

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], terrain: TerrainGrid | dict[str, Any] | None = None
    ) -> SimulationState:
        terrain_data = data.get("terrain", terrain)
        if terrain_data is None:
            raise ValueError("SimulationState requires terrain data")
        terrain_grid = (
            terrain_data if isinstance(terrain_data, TerrainGrid) else TerrainGrid(**terrain_data)
        )
        return cls(
            tick=int(data["tick"]),
            time_seconds=float(data["time_seconds"]),
            ticks_per_second=float(data["ticks_per_second"]),
            map_width=int(data["map_width"]),
            map_height=int(data["map_height"]),
            player_count=int(data["player_count"]),
            terrain=terrain_grid,
            units=[UnitState(**unit) for unit in data.get("units", [])],
            buildings=[
                BuildingState(
                    **{
                        **building,
                        "production_queue": [
                            ProductionOrder(**order)
                            for order in building.get("production_queue", [])
                        ],
                    }
                )
                for building in data.get("buildings", [])
            ],
            objectives=[ObjectiveState(**objective) for objective in data.get("objectives", [])],
            colors=[tuple(color) for color in data.get("colors", [])],
            events=[SimulationEvent(**event) for event in data.get("events", [])],
        )
