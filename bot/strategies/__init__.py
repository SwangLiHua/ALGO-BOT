"""Strategy registry.

To add a strategy:
  1. Create bot/strategies/my_strategy.py with a class that subclasses Strategy.
  2. Import it here and add it to STRATEGIES.
  3. In config/settings.yaml, set `strategy.name` and add its settings to `strategy_params`.
"""

from __future__ import annotations

from typing import Any

from .base import Signal, Strategy
from .rsi_reversion import RSIReversion, rsi
from .sma_crossover import SMACrossover

STRATEGIES: dict[str, type[Strategy]] = {
    SMACrossover.name: SMACrossover,
    RSIReversion.name: RSIReversion,
}


def build_strategy(name: str, params: dict[str, Any] | None = None) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGIES)}")
    try:
        return STRATEGIES[name](**(params or {}))
    except TypeError as exc:
        raise ValueError(f"Bad settings for strategy '{name}': {exc}") from exc


__all__ = ["Signal", "Strategy", "SMACrossover", "RSIReversion", "STRATEGIES",
           "build_strategy", "rsi"]
