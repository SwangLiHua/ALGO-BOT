"""Fund rotation: every week, own the strongest few funds.

Think of a relay team that always sends out the runners who are fastest right now. This is
known as "dual momentum", because a fund has to pass two tests: it must beat the other funds,
and it must be going up. In a market where everything falls, it owns nothing.

Rules, checked once a week (Wednesday after the close, or the next trading day):
* Score = average of the fund's 10-week and 25-week return
* Among the top `hold` funds, and the score is above zero -> own it
* Otherwise                                               -> don't

Weak spot: when the leaders keep changing, it buys high and sells low over and over.

This is the only strategy that compares funds, so it needs several symbols to be useful.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .base import Signal, Strategy

_WEDNESDAY = 2


class FundRotation(Strategy):
    name = "fund_rotation"
    compares_funds = True

    def __init__(self, hold: int = 3, short_days: int = 50, long_days: int = 125):
        self.hold, self.short_days, self.long_days = int(hold), int(short_days), int(long_days)
        if self.hold < 1 or not 5 <= self.short_days < self.long_days:
            raise ValueError("fund_rotation needs hold >= 1 and 5 <= short_days < long_days.")

    @property
    def warmup(self) -> int:
        return self.long_days + 10                   # the last ranking can be up to a week or so old

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        return self.generate_signals({"only": history}, ["only"])["only"]

    def generate_signals(self, histories: Mapping[str, pd.DataFrame], symbols: list[str]) -> dict[str, Signal]:
        day = self._ranking_day(histories)
        scores = {}
        for symbol, history in histories.items():
            end = history.index.searchsorted(day, side="right") if day is not None else 0
            if end > self.long_days:
                closes = history["close"].to_numpy()[:end]
                scores[symbol] = (closes[-1] / closes[-1 - self.short_days]
                                  + closes[-1] / closes[-1 - self.long_days]) / 2 - 1
        best = sorted(scores, key=lambda s: -scores[s])[: self.hold]        # a tie goes to the first listed
        return {s: Signal.HOLD if s not in scores else Signal.BUY if s in best and scores[s] > 0 else Signal.SELL
                for s in symbols}

    @staticmethod
    def _ranking_day(histories: Mapping[str, pd.DataFrame]) -> pd.Timestamp | None:
        """The latest day that was the first trading day of its week from Wednesday on."""
        dates = sorted(set().union(*(h.index[-12:] for h in histories.values())))
        for before, day in reversed(list(zip(dates, dates[1:]))):
            new_week = before.isocalendar()[:2] != day.isocalendar()[:2]
            if day.weekday() >= _WEDNESDAY and (new_week or before.weekday() < _WEDNESDAY):
                return day
        return None
