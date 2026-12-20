"""Simple Moving Average (SMA) crossover: a classic trend-following strategy.

SMA(n) = average closing price of the last n days.

* Fast SMA (e.g. 20 days) reacts quickly to price changes.
* Slow SMA (e.g. 50 days) reacts slowly; it shows the longer trend.

Rules:
* "Golden cross": fast crosses ABOVE slow  -> uptrend may be starting  -> BUY
* "Death cross":  fast crosses BELOW slow  -> downtrend may be starting -> SELL
* Otherwise HOLD.

We only act on the *crossing moment*, not merely "fast > slow", so the bot
doesn't jump back in right after a stop-loss kicked it out.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy


class SMACrossover(Strategy):
    name = "sma_crossover"

    def __init__(self, fast_window: int = 20, slow_window: int = 50):
        fast_window, slow_window = int(fast_window), int(slow_window)
        if not 0 < fast_window < slow_window:
            raise ValueError(f"Need 0 < fast_window < slow_window (got {fast_window}, {slow_window}).")
        self.fast_window = fast_window
        self.slow_window = slow_window

    @property
    def warmup(self) -> int:
        # +1 because we compare today's averages with yesterday's.
        return self.slow_window + 1

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if len(history) < self.warmup:
            return Signal.HOLD

        closes = history["close"].iloc[-self.warmup:]
        today = closes
        yesterday = closes.iloc[:-1]

        fast_now = today.iloc[-self.fast_window:].mean()
        slow_now = today.iloc[-self.slow_window:].mean()
        fast_prev = yesterday.iloc[-self.fast_window:].mean()
        slow_prev = yesterday.iloc[-self.slow_window:].mean()

        if fast_prev <= slow_prev and fast_now > slow_now:
            return Signal.BUY
        if fast_prev >= slow_prev and fast_now < slow_now:
            return Signal.SELL
        return Signal.HOLD
