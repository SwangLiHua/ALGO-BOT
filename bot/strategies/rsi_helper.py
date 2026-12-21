"""RSI as a helper: a second opinion on another strategy's BUY signals.

Turn it on for any strategy with `rsi_mode` in config/settings.yaml:

* confirm     Only buy if RSI agrees with the idea behind the strategy.
              Trend strategies: RSI must be at or ABOVE `rsi_level` (buyers are in charge).
              Dip buyers:       RSI must be at or BELOW `rsi_level` (it really is oversold).
* dont_chase  Skip buying while RSI is ABOVE `rsi_level` (it already ran up a lot).

If RSI says no, the signal isn't thrown away. It waits up to `rsi_wait_days` for RSI to say
yes, unless the strategy says SELL first. RSI never blocks or delays a SELL.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy
from .rsi_reversion import _LOOKBACK_MULTIPLE, rsi

MODES = ("confirm", "dont_chase")
DEFAULT_LEVELS = {("confirm", "trend"): 50.0, ("confirm", "dip"): 30.0,
                  ("dont_chase", "trend"): 70.0, ("dont_chase", "dip"): 70.0}


class RSIHelper(Strategy):
    def __init__(self, base: Strategy, mode: str, level: float | None = None, period: int = 14,
                 wait_days: int = 5):
        if mode not in MODES:
            raise ValueError(f"rsi_mode must be one of {MODES}, or null for off (got {mode!r}).")
        self.base, self.mode = base, mode
        self.level = float(DEFAULT_LEVELS[mode, base.style] if level is None else level)
        self.period, self.wait_days = int(period), int(wait_days)
        if not 0 < self.level < 100 or self.period < 2 or self.wait_days < 0:
            raise ValueError("RSI helper needs 0 < rsi_level < 100, rsi_period >= 2 and rsi_wait_days >= 0.")
        self.name = f"{base.name}_rsi_{mode}"
        self.style = base.style

    @property
    def warmup(self) -> int:
        return max(self.base.warmup, self.period + 1) + self.wait_days

    def approves(self, history: pd.DataFrame) -> bool:
        value = rsi(history["close"].to_numpy()[-self.period * _LOOKBACK_MULTIPLE:], self.period)
        if self.mode == "confirm" and self.style == "trend":
            return value >= self.level
        return value <= self.level

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        signal = self.base.generate_signal(history)
        if signal is Signal.SELL or len(history) < self.warmup:
            return signal if signal is Signal.SELL else Signal.HOLD
        if signal is Signal.HOLD and self.wait_days == 0:
            return Signal.HOLD
        if not self.approves(history):
            return Signal.HOLD
        if signal is Signal.BUY:
            return Signal.BUY
        # RSI just turned to yes. Is there a recent BUY that it has been holding back?
        for back in range(1, self.wait_days + 1):
            past = history.iloc[:-back]
            if self.approves(past):
                return Signal.HOLD            # it already said yes since then: nothing is waiting
            signal = self.base.generate_signal(past)
            if signal is not Signal.HOLD:
                return Signal.BUY if signal is Signal.BUY else Signal.HOLD
        return Signal.HOLD
