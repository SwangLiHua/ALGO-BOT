"""Bollinger band reversion: buy unusually sharp dips, sell when things are back to normal.

The bands sit 2 standard deviations above and below the 20-day average. A calm stock has
narrow bands and a jumpy one has wide bands, so "unusually low" adapts to each stock.

Rules:
* Close drops below the lower band     -> BUY
* Close is back at the 20-day average  -> SELL

Weak spot: a crash is also "unusually low", every day, all the way down.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy


class BollingerReversion(Strategy):
    name = "bollinger"
    style = "dip"

    def __init__(self, window: int = 20, width: float = 2.0):
        self.window, self.width = int(window), float(width)
        if self.window < 5 or self.width <= 0:
            raise ValueError("Bollinger needs window >= 5 and width > 0.")

    @property
    def warmup(self) -> int:
        return self.window + 1

    def _below_band(self, closes) -> bool:
        return closes[-1] < closes.mean() - self.width * closes.std()

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if len(history) < self.warmup:
            return Signal.HOLD
        closes = history["close"].to_numpy()[-self.warmup:]
        if self._below_band(closes[1:]) and not self._below_band(closes[:-1]):
            return Signal.BUY                 # only the day it crosses
        if closes[-1] >= closes[1:].mean():
            return Signal.SELL
        return Signal.HOLD
