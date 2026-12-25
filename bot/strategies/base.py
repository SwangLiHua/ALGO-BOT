"""The contract every strategy must follow.

A strategy has ONE job: look at past bars and say BUY, SELL, or HOLD.
It does NOT decide how much to buy (that's the risk manager) or place
orders (that's the broker). Keeping it this narrow means you can swap
strategies without touching anything else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import Enum

import pandas as pd


class Signal(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


class Strategy(ABC):
    #: Short id used in config/settings.yaml (strategy.name)
    name: str = "base"
    #: "trend" = buys strength, "dip" = buys weakness. Tells the RSI helper what to look for.
    style: str = "trend"
    #: True if it ranks funds against each other instead of judging each one alone
    compares_funds: bool = False

    @property
    @abstractmethod
    def warmup(self) -> int:
        """How many bars of history the strategy needs before it can signal."""

    @abstractmethod
    def generate_signal(self, history: pd.DataFrame) -> Signal:
        """Decide what to do now.

        `history` contains bars up to and INCLUDING the current bar and
        nothing after it. The engine guarantees this, so a strategy
        physically cannot peek at the future (no look-ahead bias).
        """

    def generate_signals(self, histories: Mapping[str, pd.DataFrame], symbols: list[str]) -> dict[str, Signal]:
        """Decide for several symbols on the same day. `histories` holds every symbol the bot trades.

        Most strategies judge each symbol alone, which is what this does. Override it to compare them.
        """
        return {s: self.generate_signal(histories[s]) for s in symbols}

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items())
        return f"{type(self).__name__}({params})"
