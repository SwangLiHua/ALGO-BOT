"""Panic dip: buy when a fund closes near its low of the day, sell a day later.

    IBS (Internal Bar Strength) = (close - low) / (high - low)

* Near 0: sellers were still in charge at the closing bell
* Near 1: buyers were

Late panic selling often overshoots, and the price tends to bounce the next day. Pagonidis
described this in 2013, and Quantpedia found it still worked, but more weakly, from 2013 to 2026.

Rules:
* IBS is below `threshold` (0.10) -> BUY
* It isn't                        -> SELL

Weak spot: it trades a lot, so costs eat into it. The research also buys at the very close that
gives the signal. This bot buys at the next morning's open, after part of the bounce may be over.
"""

from __future__ import annotations

import pandas as pd

from .base import Signal, Strategy


class PanicDip(Strategy):
    name = "panic_dip"
    style = "dip"
    warmup = 1

    def __init__(self, threshold: float = 0.10):
        self.threshold = float(threshold)
        if not 0 < self.threshold < 1:
            raise ValueError("panic_dip needs a threshold between 0 and 1.")

    def generate_signal(self, history: pd.DataFrame) -> Signal:
        if not len(history):
            return Signal.HOLD
        high, low, close = (float(history[c].iloc[-1]) for c in ("high", "low", "close"))
        # The price never moved all day: there is no low to be near.
        return Signal.BUY if high > low and (close - low) / (high - low) < self.threshold else Signal.SELL
