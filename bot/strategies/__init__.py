"""Strategy registry.

To add a strategy:
  1. Create bot/strategies/my_strategy.py with a class that subclasses Strategy.
  2. Import it here and add it to STRATEGIES.
  3. In config/settings.yaml, set `strategy.name` and add its settings to `strategy_params`.

It doesn't join the team by itself. To let it, add it to `strategy.team` in the settings.
"""

from __future__ import annotations

from typing import Any

from .base import Signal, Strategy
from .bollinger import BollingerReversion
from .breakout import Breakout
from .fund_rotation import FundRotation
from .panic_dip import PanicDip
from .rsi_helper import RSIHelper
from .rsi_reversion import RSIReversion, rsi
from .sma_crossover import SMACrossover
from .trend_200 import Trend200
from .yearly_trend import YearlyTrend

STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls for cls in (SMACrossover, RSIReversion, Breakout, BollingerReversion, Trend200,
                              YearlyTrend, FundRotation, PanicDip)
}
_HELPER_SETTINGS = {"rsi_mode": "mode", "rsi_level": "level", "rsi_period": "period", "rsi_wait_days": "wait_days"}


def build_strategy(name: str, params: dict[str, Any] | None = None) -> Strategy:
    """Build a strategy. Settings starting with `rsi_` add the RSI helper on top (any strategy)."""
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGIES)}")
    params = dict(params or {})
    helper = {new: params.pop(old) for old, new in _HELPER_SETTINGS.items() if old in params}
    try:
        base = STRATEGIES[name](**params)
    except TypeError as exc:
        raise ValueError(f"Bad settings for strategy '{name}': {exc}") from exc
    if not helper.get("mode"):
        return base
    if base.compares_funds:
        raise ValueError(f"The RSI helper judges one fund at a time, so it can't be used with '{name}'.")
    return RSIHelper(base, **helper)


__all__ = ["BollingerReversion", "Breakout", "FundRotation", "PanicDip", "RSIHelper", "RSIReversion", "SMACrossover",
           "STRATEGIES", "Signal", "Strategy", "Trend200", "YearlyTrend", "build_strategy", "rsi"]
