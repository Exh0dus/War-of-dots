"""Grounded baseline generals and doctrine helpers."""

from war_ai.agents.baselines import (
    FrontReinforcerAgent,
    GreedyObjectiveAgent,
    RandomLegalAgent,
    create_agent,
)

__all__ = [
    "FrontReinforcerAgent",
    "GreedyObjectiveAgent",
    "RandomLegalAgent",
    "create_agent",
]
