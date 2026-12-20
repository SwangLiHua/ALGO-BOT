"""Strategy registry.

To add a strategy:
  1. Create bot/strategies/my_strategy.py with a class that subclasses Strategy.
  2. Import it here and add it to STRATEGIES.
  3. Set `strategy.name` in config/settings.yaml.
"""

from __future__ import annotations

from typing import Any

from .base import Signal, Strategy
from .sma_crossover import SMACrossover

STRATEGIES: dict[str, type[Strategy]] = {
    SMACrossover.name: SMACrossover,
}


def build_strategy(name: str, params: dict[str, Any] | None = None) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGIES)}")
    return STRATEGIES[name](**(params or {}))


__all__ = ["Signal", "Strategy", "SMACrossover", "STRATEGIES", "build_strategy"]
