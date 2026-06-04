from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from war_ai.agents.baselines import FrontReinforcerAgent, GreedyObjectiveAgent
from war_ai.agents.doctrine import Doctrine
from war_ai.headless.runner import HeadlessMatchRunner
from war_ai.headless.scenario import Scenario
from war_ai.headless.scoring import GameResult


@dataclass(frozen=True)
class EvaluatedDoctrine:
    doctrine: Doctrine
    fitness: float
    results: list[dict[str, Any]]


class EvolutionTrainer:
    def __init__(
        self,
        scenario: Scenario,
        population_size: int = 6,
        generations: int = 3,
        seed: int = 1,
        output_dir: str | Path = "runs/learning",
    ) -> None:
        if population_size < 2:
            raise ValueError("population_size must be at least 2")
        self.scenario = scenario
        self.population_size = population_size
        self.generations = generations
        self.rng = random.Random(seed)
        self.output_dir = Path(output_dir)

    def run(self) -> EvaluatedDoctrine:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        population = [Doctrine.random(self.rng) for _ in range(self.population_size)]
        best: EvaluatedDoctrine | None = None
        for generation in range(self.generations):
            evaluated = [
                self._evaluate(doctrine, generation, index)
                for index, doctrine in enumerate(population)
            ]
            evaluated.sort(key=lambda item: item.fitness, reverse=True)
            best = evaluated[0] if best is None or evaluated[0].fitness > best.fitness else best
            self._save_generation(generation, evaluated)
            elite_count = max(2, self.population_size // 3)
            elites = evaluated[:elite_count]
            population = [item.doctrine for item in elites]
            while len(population) < self.population_size:
                parent_a = self.rng.choice(elites).doctrine
                parent_b = self.rng.choice(elites).doctrine
                population.append(parent_a.crossover(parent_b, self.rng).mutate(self.rng))
        assert best is not None
        best.doctrine.save(self.output_dir / "best_doctrine.json")
        (self.output_dir / "best_result.json").write_text(
            json.dumps(
                {
                    "fitness": best.fitness,
                    "doctrine": best.doctrine.to_dict(),
                    "results": best.results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return best

    def _evaluate(self, doctrine: Doctrine, generation: int, index: int) -> EvaluatedDoctrine:
        results: list[GameResult] = []
        for position in (0, 1):
            scenario = Scenario(
                **{
                    **self.scenario.to_dict(),
                    "seed": self.scenario.seed + generation * 1000 + index * 31 + position,
                }
            )
            learner = FrontReinforcerAgent(doctrine)
            baseline = GreedyObjectiveAgent()
            agents = [learner, baseline] if position == 0 else [baseline, learner]
            results.append(HeadlessMatchRunner(scenario, agents).run())
        fitness = (
            sum(self._fitness(result, position) for position, result in enumerate(results)) / 2.0
        )
        return EvaluatedDoctrine(doctrine, fitness, [result.to_dict() for result in results])

    @staticmethod
    def _fitness(result: GameResult, learner_position: int) -> float:
        opponent = 1 - learner_position
        outcome = (
            100.0
            if result.winner == learner_position
            else (-100.0 if result.winner == opponent else 0.0)
        )
        objective_delta = result.final_objectives_by_player.get(
            learner_position, 0
        ) - result.final_objectives_by_player.get(opponent, 0)
        force_delta = result.final_force_by_player.get(
            learner_position, 0.0
        ) - result.final_force_by_player.get(opponent, 0.0)
        control_delta = result.final_control_score.get(
            learner_position, 0.0
        ) - result.final_control_score.get(opponent, 0.0)
        return outcome + objective_delta * 15.0 + force_delta + control_delta * 50.0

    def _save_generation(self, generation: int, evaluated: list[EvaluatedDoctrine]) -> None:
        path = self.output_dir / f"generation_{generation:03d}.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "fitness": item.fitness,
                        "doctrine": item.doctrine.to_dict(),
                        "results": item.results,
                    }
                    for item in evaluated
                ],
                indent=2,
            ),
            encoding="utf-8",
        )


class OnlineDoctrineLearner:
    def __init__(self, seed: int = 1, interval_ticks: int = 900) -> None:
        self.rng = random.Random(seed)
        self.interval_ticks = interval_ticks
        self.enabled = False
        self.next_tick = interval_ticks
        self.baseline_score: float | None = None
        self.previous_doctrine: Doctrine | None = None

    def toggle(self, tick: int) -> str:
        self.enabled = not self.enabled
        self.next_tick = tick + self.interval_ticks
        return f"Online doctrine learning {'enabled' if self.enabled else 'disabled'}"

    def update(self, tick: int, score: float, agent: FrontReinforcerAgent) -> list[str]:
        if not self.enabled or tick < self.next_tick:
            return []
        messages: list[str] = []
        if self.baseline_score is None:
            self.baseline_score = score
            messages.append(f"Learning baseline score: {score:.1f}")
        elif score + 0.5 >= self.baseline_score:
            messages.append(
                f"Accepted doctrine mutation: score {self.baseline_score:.1f} -> {score:.1f}"
            )
            self.baseline_score = score
        elif self.previous_doctrine is not None:
            agent.doctrine = self.previous_doctrine
            messages.append(f"Reverted doctrine mutation: score fell to {score:.1f}")
        self.previous_doctrine = agent.doctrine
        agent.doctrine = agent.doctrine.mutate(self.rng, scale=0.08)
        self.next_tick = tick + self.interval_ticks
        messages.append("Trying a new bounded doctrine mutation")
        return messages
