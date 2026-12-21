"""Breakout: buy when the price climbs above everything seen lately.

If a stock closes higher than it has in months, something may have changed and the move
may keep going. This is the idea behind the "Turtle Traders" of the 1980s.

Rules (with the Turtles' classic 55 / 20 days):
* Close is above the highest close of the previous 55 days -> BUY
* Close is below the lowest close of the previous 20 days  -> SELL

Weak spot: "false breakouts", where the price peeks out and falls right back.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy


class Breakout(Strategy):
    name = "breakout"

    def __init__(self, entry_days: int = 55, exit_days: int = 20):
        self.entry_days, self.exit_days = int(entry_days), int(exit_days)
        if self.entry_days < 2 or self.exit_days < 2:
            raise ValueError("Breakout needs entry_days and exit_days of at least 2.")

    @property
    def warmup(self) -> int:
        return max(self.entry_days, self.exit_days) + 1

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if len(history) < self.warmup:
            return Signal.HOLD
        closes = history["close"].to_numpy()[-self.warmup:]
        today, before = closes[-1], closes[:-1]
        if today > before[-self.entry_days:].max():
            return Signal.BUY
        if today < before[-self.exit_days:].min():
            return Signal.SELL
        return Signal.HOLD
