from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path
from typing import Iterable

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from war_ai.agents.base import GeneralAgent
from war_ai.agents.baselines import FrontReinforcerAgent, GreedyObjectiveAgent, RandomLegalAgent
from war_ai.artifacts import export_snapshot
from war_ai.features import BattlefieldTensorBuilder
from war_ai.headless.replay import load_replay
from war_ai.headless.scenario import Scenario
from war_ai.learning import OnlineDoctrineLearner
from war_ai.sim.adapter import EnvironmentAdapter
from war_ai.sim.commands import Command, MoveCommand, ProduceCommand
from war_ai.sim.state import SimulationEvent, SimulationState, TerrainGrid

PANEL_WIDTH = 430
BACKGROUND = (15, 18, 24)
PANEL_BACKGROUND = (25, 29, 38)
TEXT = (225, 230, 238)
MUTED = (155, 164, 178)
ACCENT = (255, 210, 70)
TERRAIN_COLORS = {
    "water": (47, 133, 184),
    "plains": (76, 145, 70),
    "forest": (35, 91, 48),
    "hill": (145, 135, 105),
    "mountain": (75, 78, 84),
}
OVERLAYS = {
    pygame.K_1: "movement_cost",
    pygame.K_2: "friendly_total_force",
    pygame.K_3: "enemy_total_force",
    pygame.K_4: "relative_force",
    pygame.K_5: "friendly_arrival_time",
    pygame.K_6: "enemy_arrival_time",
    pygame.K_7: "friendly_threat",
    pygame.K_8: "enemy_threat",
    pygame.K_9: "contested_control",
    pygame.K_0: "frontline_probability",
}


class ConsoleBuffer:
    def __init__(self, max_lines: int = 600) -> None:
        self.lines: deque[str] = deque(maxlen=max_lines)
        self.scroll = 0

    def add(self, message: str) -> None:
        self.lines.append(message)
        self.scroll = 0

    def page(self, line_count: int) -> list[str]:
        values = list(self.lines)
        end = max(0, len(values) - self.scroll)
        start = max(0, end - line_count)
        return values[start:end]

    def scroll_by(self, amount: int) -> None:
        self.scroll = max(0, min(max(0, len(self.lines) - 1), self.scroll + amount))


class BattlefieldViewer:
    def __init__(
        self,
        initial_state: SimulationState,
        adapter: EnvironmentAdapter | None = None,
        replay_states: list[SimulationState] | None = None,
        replay_commands: list[list[dict]] | None = None,
        agents: list[GeneralAgent | None] | None = None,
        title: str = "WAR OF DOTS: Battlefield Intelligence",
        width: int = 1600,
        height: int = 860,
    ) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)
        self.small_font = pygame.font.SysFont("consolas", 13)
        self.large_font = pygame.font.SysFont("consolas", 21, bold=True)
        self.width = width
        self.height = height
        self.panel_rect = pygame.Rect(width - PANEL_WIDTH, 0, PANEL_WIDTH, height)
        available_width = width - PANEL_WIDTH - 20
        available_height = height - 20
        self.scale = min(
            available_width / initial_state.map_width, available_height / initial_state.map_height
        )
        self.map_rect = pygame.Rect(
            10,
            10,
            int(initial_state.map_width * self.scale),
            int(initial_state.map_height * self.scale),
        )
        self.adapter = adapter
        self.replay_states = replay_states or []
        self.replay_commands = replay_commands or []
        self.replay_index = 0
        self.state = initial_state
        self.agents = agents or [None for _ in range(initial_state.player_count)]
        self.scenario = Scenario(name="interactive", seed=adapter.seed if adapter else 0)
        for player_id, agent in enumerate(self.agents):
            if agent:
                agent.begin_game(player_id, self.scenario.info())
        self.builder = BattlefieldTensorBuilder()
        self.perspective = 0
        self.features = self.builder.build(self.state, self.perspective)
        self.console = ConsoleBuffer()
        self.console.add("Battlefield intelligence viewer ready")
        self.console.add("F1 toggles overlays; 1-0 selects a field; [ and ] change time")
        self.console.add("F cycles projected force; C cycles control; O shows objectives")
        self.console.add("P pauses; N steps; E exports; L toggles learning; A cycles player 0")
        if self.replay_states:
            self.console.add(f"Replay loaded: {len(self.replay_states)} frames")
        self.learning = OnlineDoctrineLearner(seed=initial_state.tick + 1)
        self.pending_commands: dict[int, list[Command]] = {}
        self.selected_unit_id: int | None = None
        self.selected_building_id: int | None = None
        self.selected_front_id: int | None = None
        self.debug_visible = True
        self.contribution_mode = True
        self.overlay = "relative_force"
        self.time_windows = (0.0, *self.features.time_windows)
        self.time_window_index = 2
        self.paused = False
        self.single_step = False
        self.done = False
        self.frame_count = 0
        self._last_feature_tick = -999
        self._last_decision_tick = -999
        self._last_replay_advance = 0
        self._terrain_surface = self._build_terrain_surface(initial_state.terrain)
        self._last_overlay_range = (0.0, 1.0)

    @classmethod
    def live(
        cls,
        seed: int = 1,
        agent_a: str = "front_reinforcer",
        agent_b: str = "greedy_objective",
    ) -> BattlefieldViewer:
        adapter = EnvironmentAdapter(
            seed=seed,
            initial_troops_per_player=10,
            spawn_spread=90.0,
            layout="facing_front",
        )
        agents: list[GeneralAgent | None] = [
            cls._agent_from_name(agent_a, seed),
            cls._agent_from_name(agent_b, seed + 1),
        ]
        return cls(adapter.snapshot(), adapter=adapter, agents=agents)

    @classmethod
    def replay(cls, path: str | Path) -> BattlefieldViewer:
        metadata, terrain, frames, _ = load_replay(path)
        states = [SimulationState.from_dict(frame["state"], terrain) for frame in frames]
        commands = [frame.get("commands", []) for frame in frames]
        if not states:
            raise ValueError(f"Replay contains no frames: {path}")
        return cls(
            states[0],
            replay_states=states,
            replay_commands=commands,
            title=f"WAR OF DOTS Replay: {metadata.get('scenario', {}).get('name', path)}",
        )

    @staticmethod
    def _agent_from_name(name: str, seed: int) -> GeneralAgent | None:
        normalized = name.lower().replace("-", "_")
        if normalized in {"human", "none"}:
            return None
        if normalized in {"front", "front_reinforcer"}:
            return FrontReinforcerAgent()
        if normalized in {"greedy", "greedy_objective"}:
            return GreedyObjectiveAgent()
        if normalized in {"random", "random_legal"}:
            return RandomLegalAgent(seed)
        raise ValueError(f"Unknown viewer agent: {name}")

    def run(self, max_frames: int = 0, screenshot: str | Path | None = None) -> None:
        while not self.done and (max_frames <= 0 or self.frame_count < max_frames):
            self._handle_events()
            self._advance()
            self._draw()
            pygame.display.flip()
            self.frame_count += 1
            self.clock.tick(45 if self.adapter else 15)
        if screenshot:
            output = Path(screenshot)
            output.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(self.screen, output)
        pygame.quit()

    def _advance(self) -> None:
        if self.paused and not self.single_step:
            return
        if self.adapter:
            commands = self._agent_commands()
            for player_id, queued in self.pending_commands.items():
                commands.setdefault(player_id, []).extend(queued)
            self.pending_commands.clear()
            step = self.adapter.step(commands)
            self.state = step.state
            self._log_command_results(step.command_results)
            self._log_events(step.events)
            agent = self.agents[0] if self.agents else None
            if isinstance(agent, FrontReinforcerAgent):
                for message in self.learning.update(
                    self.state.tick, self.adapter.state_score(0), agent
                ):
                    self.console.add(message)
        elif self.replay_states and self.replay_index < len(self.replay_states) - 1:
            self.replay_index += 1
            self.state = self.replay_states[self.replay_index]
            if self.replay_index < len(self.replay_commands):
                self._log_replay_commands(self.replay_commands[self.replay_index])
            self._log_events(self.state.events)
        self.single_step = False
        if (
            self.state.tick - self._last_feature_tick >= 15
            or self.features.player_id != self.perspective
        ):
            self.features = self.builder.build(self.state, self.perspective)
            self._last_feature_tick = self.state.tick

    def _agent_commands(self) -> dict[int, list[Command]]:
        if self.state.tick - self._last_decision_tick < self.scenario.decision_interval:
            return {}
        self._last_decision_tick = self.state.tick
        commands: dict[int, list[Command]] = {}
        assert self.adapter is not None
        for player_id, agent in enumerate(self.agents):
            if agent is None:
                continue
            derived = self.builder.build(self.state, player_id)
            commands[player_id] = agent.decide(
                self.state, derived, self.adapter.legal_actions(player_id)
            )
        return commands

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.done = True
            elif event.type == pygame.KEYDOWN:
                self._handle_key(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    self._select_at(event.pos)
                elif event.button == 3:
                    self._issue_order(event.pos)
                elif event.button == 4 and self.panel_rect.collidepoint(event.pos):
                    self.console.scroll_by(4)
                elif event.button == 5 and self.panel_rect.collidepoint(event.pos):
                    self.console.scroll_by(-4)
            elif event.type == pygame.MOUSEWHEEL and self.panel_rect.collidepoint(
                pygame.mouse.get_pos()
            ):
                self.console.scroll_by(event.y * 4)

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.done = True
        elif key == pygame.K_F1:
            self.debug_visible = not self.debug_visible
        elif key in OVERLAYS:
            self.overlay = OVERLAYS[key]
            self.debug_visible = True
            self.console.add(f"Overlay: {self._active_field()}")
        elif key == pygame.K_LEFTBRACKET:
            self.time_window_index = max(0, self.time_window_index - 1)
            self.console.add(f"Time window: {self._time_label()}")
        elif key == pygame.K_RIGHTBRACKET:
            self.time_window_index = min(len(self.time_windows) - 1, self.time_window_index + 1)
            self.console.add(f"Time window: {self._time_label()}")
        elif key == pygame.K_u:
            self.contribution_mode = not self.contribution_mode
            self.console.add(
                f"Unit contributions {'visible' if self.contribution_mode else 'hidden'}"
            )
        elif key == pygame.K_p:
            self.paused = not self.paused
            self.console.add("Paused" if self.paused else "Running")
        elif key == pygame.K_n:
            self.paused = True
            self.single_step = True
        elif key == pygame.K_e:
            path = export_snapshot(self.state, self.features)
            self.console.add(f"Snapshot exported: {path}")
        elif key == pygame.K_l:
            if self.adapter and isinstance(self.agents[0], FrontReinforcerAgent):
                self.console.add(self.learning.toggle(self.state.tick))
            else:
                self.console.add("Learning requires player 0 front_reinforcer in a live game")
        elif key == pygame.K_a and self.adapter:
            self._cycle_player_agent()
        elif key == pygame.K_f:
            self._cycle_overlay(
                ["projected_friendly_force", "projected_enemy_force", "relative_force"]
            )
        elif key == pygame.K_c:
            self._cycle_overlay(["friendly_control", "enemy_control", "contested_control"])
        elif key == pygame.K_o:
            self.overlay = "objective_value"
            self.debug_visible = True
            self.console.add("Overlay: objective_value")
        elif key == pygame.K_TAB:
            self.perspective = (self.perspective + 1) % self.state.player_count
            self.features = self.builder.build(self.state, self.perspective)
            self.console.add(f"Perspective: player {self.perspective}")
        elif key == pygame.K_PAGEUP:
            self.console.scroll_by(15)
        elif key == pygame.K_PAGEDOWN:
            self.console.scroll_by(-15)
        elif key == pygame.K_HOME:
            self.console.scroll_by(10000)
        elif key == pygame.K_END:
            self.console.scroll = 0

    def _cycle_overlay(self, choices: list[str]) -> None:
        try:
            index = choices.index(self.overlay)
        except ValueError:
            index = -1
        self.overlay = choices[(index + 1) % len(choices)]
        self.debug_visible = True
        self.console.add(f"Overlay: {self._active_field()}")

    def _cycle_player_agent(self) -> None:
        current = self.agents[0]
        if current is None:
            next_agent: GeneralAgent | None = FrontReinforcerAgent()
        elif isinstance(current, FrontReinforcerAgent):
            next_agent = GreedyObjectiveAgent()
        elif isinstance(current, GreedyObjectiveAgent):
            next_agent = RandomLegalAgent(self.state.tick + 1)
        else:
            next_agent = None
        self.agents[0] = next_agent
        if next_agent:
            next_agent.begin_game(0, self.scenario.info())
        self.console.add(f"Player 0 control: {next_agent.name if next_agent else 'human'}")

    def _select_at(self, pos: tuple[int, int]) -> None:
        world = self._screen_to_world(pos)
        if world is None:
            return
        wx, wy = world
        units = self.state.units_for(0)
        nearest_unit = min(
            units, key=lambda unit: math.hypot(unit.x - wx, unit.y - wy), default=None
        )
        if nearest_unit and math.hypot(nearest_unit.x - wx, nearest_unit.y - wy) <= 20.0:
            self.selected_unit_id = nearest_unit.id
            self.selected_building_id = None
            self.selected_front_id = None
            self.console.add(f"Selected unit {nearest_unit.id}")
            return
        buildings = self.state.buildings_for(0)
        nearest_building = min(
            buildings,
            key=lambda building: math.hypot(building.x - wx, building.y - wy),
            default=None,
        )
        if (
            nearest_building
            and math.hypot(nearest_building.x - wx, nearest_building.y - wy) <= 25.0
        ):
            self.selected_building_id = nearest_building.id
            self.selected_unit_id = None
            self.selected_front_id = None
            self.console.add(f"Selected city {nearest_building.id}")
        else:
            self.selected_unit_id = None
            self.selected_building_id = None
            gx = int(round(wx / self.state.terrain.cell_size))
            gy = int(round(wy / self.state.terrain.cell_size))
            front = next(
                (
                    candidate
                    for candidate in self.features.fronts
                    if (gx, gy) in candidate.cells
                    or math.hypot(candidate.center_x - wx, candidate.center_y - wy) <= 70.0
                ),
                None,
            )
            self.selected_front_id = front.id if front else None
            if front:
                self.console.add(
                    f"Selected front {front.id}: risk {front.collapse_risk:.2f}, "
                    f"opportunity {front.breakthrough_opportunity:.2f}"
                )

    def _issue_order(self, pos: tuple[int, int]) -> None:
        if not self.adapter:
            return
        world = self._screen_to_world(pos)
        if world is None:
            return
        wx, wy = world
        command: Command | None = None
        if self.selected_unit_id is not None:
            command = MoveCommand([self.selected_unit_id], wx, wy)
        elif self.selected_building_id is not None:
            command = ProduceCommand(self.selected_building_id, "infantry", wx, wy, "manual rally")
        if command:
            self.pending_commands.setdefault(0, []).append(command)
            self.console.add(f"Queued manual order to ({wx:.0f}, {wy:.0f})")

    def _draw(self) -> None:
        self.screen.fill(BACKGROUND)
        self.screen.blit(self._terrain_surface, self.map_rect.topleft)
        if self.debug_visible:
            self._draw_overlay()
        self._draw_objectives()
        self._draw_units()
        if self.debug_visible and self.overlay == "frontline_probability":
            self._draw_fronts()
        self._draw_panel()

    def _build_terrain_surface(self, terrain: TerrainGrid) -> pygame.Surface:
        surface = pygame.Surface(self.map_rect.size)
        surface.fill(TERRAIN_COLORS["water"])
        cell = max(1, int(math.ceil(terrain.cell_size * self.scale)))
        for gx in range(terrain.width):
            for gy in range(terrain.height):
                pygame.draw.rect(
                    surface,
                    TERRAIN_COLORS[terrain.terrain_type[gx][gy]],
                    pygame.Rect(
                        int(gx * terrain.cell_size * self.scale),
                        int(gy * terrain.cell_size * self.scale),
                        cell,
                        cell,
                    ),
                )
        return surface

    def _draw_overlay(self) -> None:
        field = self._active_field()
        values = self.features.channels[field]
        overlay = pygame.Surface(self.map_rect.size, pygame.SRCALPHA)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return
        if field.startswith("relative_force"):
            limit = float(max(0.1, np.percentile(np.abs(finite), 95)))
            minimum, maximum = -limit, limit
        else:
            minimum = float(np.percentile(finite, 5))
            maximum = float(np.percentile(finite, 95))
            if maximum <= minimum:
                maximum = minimum + 1.0
        self._last_overlay_range = (minimum, maximum)
        cell_size = self.state.terrain.cell_size
        cell = max(2, int(math.ceil(cell_size * self.scale)))
        for gx in range(values.shape[0]):
            for gy in range(values.shape[1]):
                value = float(values[gx, gy])
                if not math.isfinite(value):
                    color = (45, 45, 52, 145)
                else:
                    color = self._heat_color(field, value, minimum, maximum)
                if color[3] <= 0:
                    continue
                pygame.draw.rect(
                    overlay,
                    color,
                    pygame.Rect(
                        int(gx * cell_size * self.scale),
                        int(gy * cell_size * self.scale),
                        cell,
                        cell,
                    ),
                )
        self.screen.blit(overlay, self.map_rect.topleft)

    @staticmethod
    def _heat_color(
        field: str, value: float, minimum: float, maximum: float
    ) -> tuple[int, int, int, int]:
        if field.startswith("relative_force"):
            limit = max(abs(minimum), abs(maximum), 0.1)
            strength = min(1.0, abs(value) / limit)
            if strength < 0.03:
                return (0, 0, 0, 0)
            return (
                (40, 110, 255, int(35 + 125 * strength))
                if value >= 0
                else (255, 65, 55, int(35 + 125 * strength))
            )
        t = max(0.0, min(1.0, (value - minimum) / max(maximum - minimum, 1e-6)))
        if t < 0.02 and field not in {"movement_cost", "terrain_type"}:
            return (0, 0, 0, 0)
        if "friendly" in field:
            return (45, 115, 255, int(35 + 120 * t))
        if "enemy" in field:
            return (255, 65, 55, int(35 + 120 * t))
        if "arrival_time" in field:
            return (255, int(220 * (1.0 - t)), 35, int(45 + 110 * t))
        return (255, 205, 45, int(35 + 120 * t))

    def _draw_objectives(self) -> None:
        for building in self.state.buildings:
            center = self._world_to_screen(building.x, building.y)
            color = (
                self.state.colors[building.owner] if building.owner is not None else (230, 220, 170)
            )
            radius = max(6, int(12 * self.scale))
            pygame.draw.circle(self.screen, (25, 25, 25), center, radius + 3)
            pygame.draw.circle(self.screen, color, center, radius)
            if building.id == self.selected_building_id:
                pygame.draw.circle(self.screen, ACCENT, center, radius + 7, 2)

    def _draw_units(self) -> None:
        for unit in self.state.units:
            center = self._world_to_screen(unit.x, unit.y)
            color = self.state.colors[unit.owner]
            radius = max(4, int(7 * self.scale))
            if unit.path:
                points = [center, *[self._world_to_screen(x, y) for x, y in unit.path]]
                if len(points) >= 2:
                    pygame.draw.lines(self.screen, (*color, 180), False, points, 2)
            pygame.draw.circle(self.screen, (12, 12, 15), center, radius + 2)
            pygame.draw.circle(self.screen, color, center, radius)
            health_width = max(2, int(radius * 2 * unit.health_fraction))
            pygame.draw.rect(
                self.screen,
                (40, 230, 80),
                pygame.Rect(center[0] - radius, center[1] - radius - 5, health_width, 3),
            )
            if unit.id == self.selected_unit_id:
                pygame.draw.circle(self.screen, ACCENT, center, radius + 6, 2)

    def _draw_fronts(self) -> None:
        for front in self.features.fronts:
            for gx, gy in front.cells:
                rect = pygame.Rect(
                    self.map_rect.x + int(gx * self.state.terrain.cell_size * self.scale),
                    self.map_rect.y + int(gy * self.state.terrain.cell_size * self.scale),
                    max(2, int(self.state.terrain.cell_size * self.scale)),
                    max(2, int(self.state.terrain.cell_size * self.scale)),
                )
                color = (255, 255, 255) if front.id == self.selected_front_id else ACCENT
                pygame.draw.rect(self.screen, color, rect, 2)
            center = self._world_to_screen(front.center_x, front.center_y)
            pygame.draw.circle(
                self.screen,
                (255, 255, 255) if front.id == self.selected_front_id else ACCENT,
                center,
                7,
                2,
            )
            label = self.small_font.render(
                f"F{front.id} risk {front.collapse_risk:.2f}", True, TEXT
            )
            self.screen.blit(label, (center[0] + 8, center[1] - 8))

    def _draw_panel(self) -> None:
        pygame.draw.rect(self.screen, PANEL_BACKGROUND, self.panel_rect)
        x = self.panel_rect.x + 14
        y = 12
        self.screen.blit(self.large_font.render("Battlefield Intelligence", True, TEXT), (x, y))
        y += 30
        status = (
            f"{'REPLAY' if self.replay_states else 'LIVE'}  tick {self.state.tick}  "
            f"t={self.state.time_seconds:.1f}s  {'PAUSED' if self.paused else 'RUN'}"
        )
        self.screen.blit(self.small_font.render(status, True, ACCENT), (x, y))
        y += 22
        agent_label = ", ".join(agent.name if agent else "human" for agent in self.agents)
        self.screen.blit(self.small_font.render(f"Agents: {agent_label}", True, MUTED), (x, y))
        y += 22
        field = self._active_field()
        minimum, maximum = self._last_overlay_range
        self.screen.blit(self.font.render(f"Overlay: {field}", True, TEXT), (x, y))
        y += 20
        self.screen.blit(
            self.small_font.render(
                f"range {minimum:.2f} .. {maximum:.2f} | perspective P{self.perspective}",
                True,
                MUTED,
            ),
            (x, y),
        )
        y += 24
        y = self._draw_hover_details(x, y)
        y = self._draw_selected_front_details(x, y)
        y += 8
        pygame.draw.line(self.screen, (58, 64, 76), (x, y), (self.width - 12, y))
        y += 8
        self.screen.blit(self.font.render("Scrolling console", True, TEXT), (x, y))
        y += 22
        for line in self.console.page(max(5, (self.height - y - 16) // 17)):
            for wrapped in self._wrap(line, 52):
                self.screen.blit(self.small_font.render(wrapped, True, MUTED), (x, y))
                y += 17
                if y > self.height - 16:
                    break
            if y > self.height - 16:
                break

    def _draw_hover_details(self, x: int, y: int) -> int:
        world = self._screen_to_world(pygame.mouse.get_pos())
        if world is None:
            self.screen.blit(
                self.small_font.render("Hover the battlefield to inspect a cell", True, MUTED),
                (x, y),
            )
            return y + 18
        gx = max(
            0,
            min(self.state.terrain.width - 1, int(round(world[0] / self.state.terrain.cell_size))),
        )
        gy = max(
            0,
            min(self.state.terrain.height - 1, int(round(world[1] / self.state.terrain.cell_size))),
        )
        field = self._active_field()
        details = self.features.inspect_cell(gx, gy, field)
        lines = [
            f"Cell ({gx}, {gy}) world ({world[0]:.0f}, {world[1]:.0f})",
            f"terrain: {self.state.terrain.terrain_type[gx][gy]}  value: {details['value']:.3f}",
            f"friendly ETA: {self.features.channels['friendly_arrival_time'][gx, gy]:.1f}s",
            f"enemy ETA: {self.features.channels['enemy_arrival_time'][gx, gy]:.1f}s",
            f"force now F/E: {self.features.channels['friendly_total_force'][gx, gy]:.2f} / "
            f"{self.features.channels['enemy_total_force'][gx, gy]:.2f}",
        ]
        window = self.time_windows[self.time_window_index]
        if window > 0:
            lines.append(
                f"force {int(window)}s F/E: "
                f"{self.features.channels[f'friendly_force_{int(window)}s'][gx, gy]:.2f} / "
                f"{self.features.channels[f'enemy_force_{int(window)}s'][gx, gy]:.2f}"
            )
        if self.contribution_mode:
            contributors = list(details["contributors"].items())[:5]
            lines.append(
                "contributors: "
                + (", ".join(f"{unit_id}:{value:.1f}" for unit_id, value in contributors) or "none")
            )
        for line in lines:
            self.screen.blit(self.small_font.render(line, True, MUTED), (x, y))
            y += 17
        return y

    def _draw_selected_front_details(self, x: int, y: int) -> int:
        front = next(
            (
                candidate
                for candidate in self.features.fronts
                if candidate.id == self.selected_front_id
            ),
            None,
        )
        if front is None:
            return y
        lines = [
            f"Front {front.id}: risk {front.collapse_risk:.2f} / opportunity "
            f"{front.breakthrough_opportunity:.2f}",
            f"now F/E {front.friendly_force_now:.1f}/{front.enemy_force_now:.1f}; "
            f"15s {front.friendly_force_by_time.get(15.0, 0.0):.1f}/"
            f"{front.enemy_force_by_time.get(15.0, 0.0):.1f}",
            f"units F/E {len(front.friendly_unit_ids)}/{len(front.enemy_unit_ids)}; "
            f"objectives {front.objective_ids}",
        ]
        for line in lines:
            self.screen.blit(self.small_font.render(line, True, ACCENT), (x, y))
            y += 17
        return y

    def _active_field(self) -> str:
        if self.overlay == "relative_force":
            window = self.time_windows[self.time_window_index]
            return "relative_force_now" if window == 0 else f"relative_force_{int(window)}s"
        if self.overlay == "projected_friendly_force":
            window = self.time_windows[self.time_window_index]
            return "friendly_total_force" if window == 0 else f"friendly_force_{int(window)}s"
        if self.overlay == "projected_enemy_force":
            window = self.time_windows[self.time_window_index]
            return "enemy_total_force" if window == 0 else f"enemy_force_{int(window)}s"
        return self.overlay

    def _time_label(self) -> str:
        window = self.time_windows[self.time_window_index]
        return "now" if window == 0 else f"{int(window)}s"

    def _world_to_screen(self, x: float, y: float) -> tuple[int, int]:
        return (
            self.map_rect.x + int(x * self.scale),
            self.map_rect.y + int(y * self.scale),
        )

    def _screen_to_world(self, pos: tuple[int, int]) -> tuple[float, float] | None:
        if not self.map_rect.collidepoint(pos):
            return None
        return (
            (pos[0] - self.map_rect.x) / self.scale,
            (pos[1] - self.map_rect.y) / self.scale,
        )

    def _log_command_results(self, results: Iterable) -> None:
        accepted = [result for result in results if result.accepted]
        rejected = [result for result in results if not result.accepted]
        if accepted:
            counts: dict[str, int] = {}
            for result in accepted:
                name = type(result.command).__name__
                counts[name] = counts.get(name, 0) + 1
            self.console.add(
                f"tick {self.state.tick}: applied "
                + ", ".join(f"{count} {name}" for name, count in counts.items())
            )
        for result in rejected:
            self.console.add(f"REJECTED P{result.player_id}: {result.reason}")

    def _log_events(self, events: Iterable[SimulationEvent]) -> None:
        for event in events:
            if event.event_type == "objective_captured":
                self.console.add(
                    f"CAPTURE: player {event.player_id} took city {event.entity_id} "
                    f"from {event.details.get('previous_owner')}"
                )
            elif event.event_type == "unit_destroyed":
                self.console.add(f"LOSS: player {event.player_id} unit {event.entity_id} destroyed")
            elif event.event_type == "unit_produced":
                self.console.add(f"PRODUCTION: player {event.player_id} unit {event.entity_id}")

    def _log_replay_commands(self, commands: list[dict]) -> None:
        accepted = [command for command in commands if command.get("accepted")]
        if not accepted:
            return
        labels = [
            f"P{command.get('player_id')} {command.get('command', {}).get('type', 'command')}"
            for command in accepted[:8]
        ]
        suffix = f" (+{len(accepted) - 8} more)" if len(accepted) > 8 else ""
        self.console.add(f"REPLAY commands: {', '.join(labels)}{suffix}")

    @staticmethod
    def _wrap(text: str, width: int) -> list[str]:
        words = text.split()
        if not words:
            return [""]
        lines: list[str] = []
        current = words[0]
        for word in words[1:]:
            if len(current) + len(word) + 1 <= width:
                current += " " + word
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return lines
