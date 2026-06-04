import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from war_ai.agents.baselines import FrontReinforcerAgent, GreedyObjectiveAgent, RandomLegalAgent
from war_ai.artifacts import export_snapshot, load_snapshot
from war_ai.features import BattlefieldTensorBuilder
from war_ai.headless.replay import load_replay
from war_ai.headless.runner import run_match
from war_ai.headless.scenario import Scenario
from war_ai.sim.adapter import EnvironmentAdapter
from war_ai.sim.commands import MoveCommand
from war_ai.sim.state import BuildingState, ProductionOrder, SimulationState, TerrainGrid, UnitState


def unit(unit_id, owner, x, y, speed=1.0):
    return UnitState(
        id=unit_id,
        owner=owner,
        unit_type="infantry",
        x=x,
        y=y,
        health=100,
        max_health=100,
        attack_value=10,
        defense_value=10,
        speed=speed,
        vision_range=75,
        attack_range=32,
        current_order="hold",
        target_x=None,
        target_y=None,
    )


def state_with_units(units, movement_cost=None, objectives=None):
    size = 7
    movement = movement_cost or [[1.0 for _ in range(size)] for _ in range(size)]
    terrain_type = [
        ["mountain" if not np.isfinite(movement[x][y]) else "plains" for y in range(size)]
        for x in range(size)
    ]
    terrain = TerrainGrid(
        cell_size=20,
        width=size,
        height=size,
        elevation=[[0.2 for _ in range(size)] for _ in range(size)],
        forest=[[0.0 for _ in range(size)] for _ in range(size)],
        terrain_type=terrain_type,
        movement_cost=movement,
    )
    return SimulationState(
        tick=0,
        time_seconds=0,
        ticks_per_second=45,
        map_width=(size - 1) * 20,
        map_height=(size - 1) * 20,
        player_count=2,
        terrain=terrain,
        units=units,
        buildings=[],
        objectives=objectives or [],
        colors=[(255, 0, 0), (0, 0, 255)],
    )


class BattlefieldFeaturesTest(unittest.TestCase):
    def test_eta_respects_speed_terrain_and_blocking(self):
        movement = [[1.0 for _ in range(7)] for _ in range(7)]
        movement[3][1] = 3.0
        movement[4][1] = float("inf")
        state = state_with_units([unit(1, 0, 20, 20), unit(2, 0, 20, 20, speed=2.0)], movement)
        features = BattlefieldTensorBuilder().build(state, 0)
        eta = features.channels["friendly_arrival_time"]
        self.assertLess(eta[1, 3], eta[3, 1])
        self.assertTrue(np.isinf(eta[4, 1]))
        contribution = features.contributions.get("friendly_arrival_time", 1, 3)
        self.assertEqual([2], contribution.contributing_unit_ids)

    def test_relative_force_flips_sign(self):
        state = state_with_units([unit(1, 0, 20, 60), unit(2, 1, 100, 60)])
        features = BattlefieldTensorBuilder().build(state, 0)
        relative = features.channels["relative_force_now"]
        self.assertGreater(relative[1, 3], 0)
        self.assertLess(relative[5, 3], 0)
        contributions = features.contributions.get("relative_force_now", 3, 3)
        self.assertEqual({1, 2}, set(contributions.contributing_unit_ids))
        self.assertLess(contributions.contribution_values[2], 0)

    def test_fronts_require_opposing_armies(self):
        opposing = state_with_units([unit(1, 0, 40, 60), unit(2, 1, 80, 60)])
        one_sided = state_with_units([unit(1, 0, 40, 60)])
        builder = BattlefieldTensorBuilder()
        self.assertTrue(builder.build(opposing, 0).fronts)
        self.assertFalse(builder.build(one_sided, 0).fronts)

    def test_future_production_enters_force_windows_after_completion(self):
        state = state_with_units([])
        building = BuildingState(
            id=99,
            owner=0,
            building_type="city",
            x=60,
            y=60,
            production_queue=[ProductionOrder("infantry", 0.9, time_remaining=3.0)],
        )
        features = BattlefieldTensorBuilder().build(replace(state, buildings=[building]), 0)
        self.assertEqual(10.0, features.channels["friendly_force_5s"][3, 3])
        self.assertEqual(0.0, features.channels["friendly_total_force"][3, 3])
        self.assertEqual(
            [99],
            features.contributions.get("friendly_force_5s", 3, 3).contributing_unit_ids,
        )


class AdapterAndAgentTest(unittest.TestCase):
    def test_adapter_rejects_out_of_bounds_and_applies_grounded_move(self):
        adapter = EnvironmentAdapter(seed=2)
        state = adapter.snapshot()
        own = state.units_for(0)[0]
        invalid = MoveCommand([own.id], -10, 20)
        self.assertIsNotNone(adapter.validate_command(0, invalid))
        valid = MoveCommand([own.id], own.x, own.y)
        result = adapter.step({0: [valid]})
        self.assertTrue(result.command_results[0].accepted)
        self.assertEqual(1, result.state.tick)

    def test_baseline_agents_only_emit_legal_commands(self):
        adapter = EnvironmentAdapter(seed=3)
        state = adapter.snapshot()
        builder = BattlefieldTensorBuilder()
        for agent in [RandomLegalAgent(3), GreedyObjectiveAgent(), FrontReinforcerAgent()]:
            agent.begin_game(0, Scenario(max_ticks=10).info())
            commands = agent.decide(state, builder.build(state, 0), adapter.legal_actions(0))
            for command in commands:
                self.assertIsNone(adapter.validate_command(0, command), (agent.name, command))

    def test_real_environment_combat_uses_fractional_damage(self):
        adapter = EnvironmentAdapter(seed=5)
        position = adapter.environment.players[0].start_pos
        first = adapter.environment.players[0].troops[0]
        second = adapter.environment.players[1].troops[0]
        first.position = position
        second.position = position
        adapter.environment.update_troops([])
        self.assertLess(first.health, 100)
        self.assertLess(second.health, 100)


class ArtifactAndRunnerTest(unittest.TestCase):
    def test_snapshot_round_trip(self):
        adapter = EnvironmentAdapter(seed=4)
        state = adapter.snapshot()
        features = BattlefieldTensorBuilder().build(state, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = export_snapshot(state, features, directory)
            loaded_state, channels = load_snapshot(path)
            self.assertEqual(state.tick, loaded_state.tick)
            self.assertIn("relative_force_15s", channels)

    def test_headless_match_writes_result_and_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            replay = Path(directory) / "replay.jsonl"
            result = run_match(
                "front_reinforcer",
                "greedy_objective",
                Scenario(max_ticks=5, replay_interval=1),
                output,
                replay,
            )
            self.assertEqual(5, result.duration_ticks)
            self.assertEqual(0, sum(result.invalid_command_count_by_player.values()))
            frames = load_replay(replay)[2]
            self.assertEqual(5, len(frames) - 1)
            self.assertTrue(any(frame["commands"] for frame in frames))
            self.assertEqual(5, json.loads(output.read_text())["duration_ticks"])


if __name__ == "__main__":
    unittest.main()
