"""Yearly trend: own a fund only while it is higher than it was a year ago.

Researchers call this "time series momentum". Moskowitz, Ooi and Pedersen (2012) found it in
58 markets: things that went up over the past year tended to keep going up for a while.

Rules, checked once a month (on the first trading day, after the close):
* Close is above the close 252 trading days earlier -> own it
* Otherwise                                         -> don't

Weak spot: a year is a long memory, so it reacts late to a sudden crash.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy

_LONGEST_MONTH = 23            # trading days


class YearlyTrend(Strategy):
    name = "yearly_trend"

    def __init__(self, lookback_days: int = 252):
        self.lookback_days = int(lookback_days)
        if self.lookback_days < 20:
            raise ValueError("yearly_trend needs lookback_days >= 20.")

    @property
    def warmup(self) -> int:
        return self.lookback_days + _LONGEST_MONTH + 1

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if len(history) < self.warmup:
            return Signal.HOLD
        months = history.index[-(_LONGEST_MONTH + 1):].month
        back = 1                                     # how far back this month's first trading day is
        while back < _LONGEST_MONTH and months[-back] == months[-back - 1]:
            back += 1
        closes = history["close"].to_numpy()
        return Signal.BUY if closes[-back] > closes[-back - self.lookback_days] else Signal.SELL
