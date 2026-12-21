"""200-day trend: own it only while it trades above its long-term average.

The simplest trend rule there is. It can't pick tops or bottoms. Its job is to step aside
during long declines like 2008.

Rules:
* Close is above the 200-day average -> BUY (or keep holding)
* Close is below it                  -> SELL

Weak spot: when the price wobbles around the average, it buys and sells over and over.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy


class Trend200(Strategy):
    name = "trend_200"

    def __init__(self, window: int = 200):
        self.window = int(window)
        if self.window < 5:
            raise ValueError("trend_200 needs window >= 5.")

    @property
    def warmup(self) -> int:
        return self.window

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if len(history) < self.warmup:
            return Signal.HOLD
        closes = history["close"].to_numpy()[-self.window:]
        average = closes.mean()
        if closes[-1] > average:
            return Signal.BUY
        if closes[-1] < average:
            return Signal.SELL
        return Signal.HOLD
