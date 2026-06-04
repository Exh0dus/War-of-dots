from __future__ import annotations

import json
from pathlib import Path

from war_ai.agents.base import GeneralAgent
from war_ai.agents.baselines import FrontReinforcerAgent, create_agent
from war_ai.agents.doctrine import Doctrine
from war_ai.artifacts import export_snapshot
from war_ai.features import BattlefieldTensorBuilder
from war_ai.features.models import BattlefieldFeatures
from war_ai.headless.replay import ReplayWriter
from war_ai.headless.scenario import Scenario
from war_ai.headless.scoring import GameResult, MatchMetrics
from war_ai.sim.adapter import EnvironmentAdapter


class HeadlessMatchRunner:
    def __init__(
        self,
        scenario: Scenario,
        agents: list[GeneralAgent],
        replay_path: str | Path | None = None,
        snapshot_interval: int = 0,
        snapshot_root: str | Path = "runs/snapshots",
    ) -> None:
        self.scenario = scenario
        self.agents = agents
        self.adapter = EnvironmentAdapter(
            seed=scenario.seed,
            initial_troops_per_player=scenario.initial_troops_per_player,
            spawn_spread=scenario.spawn_spread,
            layout=scenario.layout,
        )
        if len(agents) != len(self.adapter.environment.players):
            raise ValueError("One agent is required for each environment player")
        self.builder = BattlefieldTensorBuilder()
        self.metrics = MatchMetrics(len(agents))
        self.features_by_player: dict[int, BattlefieldFeatures] = {}
        self.snapshot_interval = snapshot_interval
        self.snapshot_root = snapshot_root
        for player_id, agent in enumerate(agents):
            agent.begin_game(player_id, scenario.info())
        initial = self.adapter.snapshot()
        self.replay = (
            ReplayWriter(
                replay_path,
                {
                    "scenario": scenario.to_dict(),
                    "agents": {player_id: agent.name for player_id, agent in enumerate(agents)},
                },
                initial,
            )
            if replay_path
            else None
        )

    def run(self) -> GameResult:
        state = self.adapter.snapshot()
        replay_pending_results = []
        for _ in range(self.scenario.max_ticks):
            commands_by_player = {}
            if state.tick % self.scenario.decision_interval == 0:
                for player_id, agent in enumerate(self.agents):
                    features = self.builder.build(state, player_id)
                    self.features_by_player[player_id] = features
                    self.metrics.observe_features(player_id, features)
                    commands_by_player[player_id] = agent.decide(
                        state, features, self.adapter.legal_actions(player_id)
                    )
            step = self.adapter.step(commands_by_player)
            state = step.state
            replay_pending_results.extend(step.command_results)
            self.metrics.observe_state(state)
            if self.replay and state.tick % self.scenario.replay_interval == 0:
                self.replay.frame(state, replay_pending_results)
                replay_pending_results = []
            if self.snapshot_interval > 0 and state.tick % self.snapshot_interval == 0:
                export_snapshot(state, self.builder.build(state, 0), self.snapshot_root)
            winner = self.adapter.winner()
            if winner is not None:
                return self._finish(
                    state, winner, "all_objectives_controlled", replay_pending_results
                )
        return self._finish(state, self._score_winner(), "max_ticks", replay_pending_results)

    def _score_winner(self) -> int | None:
        scores = [self.adapter.state_score(player_id) for player_id in range(len(self.agents))]
        best = max(scores)
        winners = [player_id for player_id, score in enumerate(scores) if abs(score - best) < 1e-6]
        return winners[0] if len(winners) == 1 else None

    def _finish(self, state, winner: int | None, reason: str, pending_results) -> GameResult:
        for player_id in range(len(self.agents)):
            if player_id not in self.features_by_player:
                self.features_by_player[player_id] = self.builder.build(state, player_id)
        doctrines = {
            player_id: agent.doctrine.to_dict()
            for player_id, agent in enumerate(self.agents)
            if isinstance(agent, FrontReinforcerAgent) and isinstance(agent.doctrine, Doctrine)
        }
        result = self.metrics.finish(
            self.adapter,
            state,
            self.features_by_player,
            winner,
            reason,
            {player_id: agent.name for player_id, agent in enumerate(self.agents)},
            doctrines,
            self.scenario.to_dict(),
        )
        for agent in self.agents:
            agent.end_game(result)
        if self.replay:
            self.replay.frame(state, pending_results)
            self.replay.finish(result)
        return result


def run_match(
    agent_a: str = "front_reinforcer",
    agent_b: str = "greedy_objective",
    scenario: Scenario | None = None,
    output: str | Path | None = None,
    replay: str | Path | None = None,
    doctrine_a: str | Path | None = None,
    doctrine_b: str | Path | None = None,
    snapshot_interval: int = 0,
    snapshot_root: str | Path = "runs/snapshots",
) -> GameResult:
    scenario = scenario or Scenario()
    agents = [
        create_agent(agent_a, doctrine_a, scenario.seed),
        create_agent(agent_b, doctrine_b, scenario.seed + 1),
    ]
    result = HeadlessMatchRunner(scenario, agents, replay, snapshot_interval, snapshot_root).run()
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
