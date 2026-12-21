"""RSI mean reversion: buy after a sharp fall, sell once the price has recovered.

RSI (Relative Strength Index) squeezes recent price action into a 0-100 score:

* Near 100: almost every recent day was up   ("overbought")
* Near 0:   almost every recent day was down ("oversold")

    RSI = 100 - 100 / (1 + average gain / average loss)

Think of a rubber band: the further it stretches, the harder it tends to snap back.
The danger is that sometimes the band breaks, and a falling stock just keeps falling.
That is why this strategy needs a stop-loss more than a trend strategy does.

Rules:
* RSI crosses BELOW `oversold` (e.g. 30)       -> BUY
* RSI is at or above `exit_level` (e.g. 55)    -> SELL
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Signal, Strategy

# Wilder's average never fully forgets old prices. Always using the same amount of
# history means the same day gives the same RSI in a backtest and in paper trading.
_LOOKBACK_MULTIPLE = 10


def rsi(closes: np.ndarray, period: int) -> float:
    """RSI of the LAST price in `closes`, using Wilder's smoothing (the standard version)."""
    changes = np.diff(np.asarray(closes, dtype=float))
    if len(changes) < period:
        return float("nan")
    gains = np.where(changes > 0, changes, 0.0)
    losses = np.where(changes < 0, -changes, 0.0)
    avg_gain, avg_loss = float(gains[:period].mean()), float(losses[:period].mean())
    for g, l in zip(gains[period:].tolist(), losses[period:].tolist()):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss == 0:
        return 50.0 if avg_gain == 0 else 100.0   # flat prices are neutral, not "overbought"
    return 100 - 100 / (1 + avg_gain / avg_loss)


class RSIReversion(Strategy):
    name = "rsi_reversion"
    style = "dip"

    def __init__(self, period: int = 14, oversold: float = 30, exit_level: float = 55):
        self.period = int(period)
        self.oversold = float(oversold)
        self.exit_level = float(exit_level)
        if self.period < 2:
            raise ValueError(f"RSI period must be at least 2 (got {period}).")
        if not 0 < self.oversold < self.exit_level < 100:
            raise ValueError(f"Need 0 < oversold < exit_level < 100 (got {oversold}, {exit_level}).")

    @property
    def warmup(self) -> int:
        return self.period + 2   # period changes, plus one day to compare with yesterday

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if len(history) < self.warmup:
            return Signal.HOLD
        window = self.period * _LOOKBACK_MULTIPLE
        closes = history["close"].iloc[-(window + 1):].to_numpy()
        now = rsi(closes[-window:], self.period)
        before = rsi(closes[:-1][-window:], self.period)
        if before >= self.oversold > now:
            return Signal.BUY
        if now >= self.exit_level:
            return Signal.SELL
        return Signal.HOLD
