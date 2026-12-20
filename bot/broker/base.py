"""The broker interface: the ONLY part of the bot that touches money.

Everything else talks to `Broker`, never to a specific brokerage. Today we
plug in `PaperBroker` (fake money). Later a real-brokerage class can be
added with the same methods, and nothing else in the bot needs to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import pandas as pd


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Order:
    """A request to trade. Market orders only for now (fill at next available price)."""
    symbol: str
    side: Side
    qty: int
    reason: str = ""


@dataclass(frozen=True)
class Fill:
    """What actually happened when an order executed."""
    symbol: str
    side: Side
    qty: int
    price: float
    commission: float
    timestamp: pd.Timestamp
    reason: str = ""


@dataclass
class Position:
    symbol: str
    qty: int
    avg_price: float          # cost per share, commission included
    opened_at: pd.Timestamp


@dataclass(frozen=True)
class ClosedTrade:
    """One round trip: buy ... then sell."""
    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    qty: int
    entry_price: float
    exit_price: float
    pnl: float                # profit/loss in dollars after costs
    return_pct: float
    exit_reason: str = ""


class Broker(ABC):
    @abstractmethod
    def submit_order(self, order: Order) -> None: ...

    @abstractmethod
    def has_pending(self, symbol: str) -> bool: ...

    @abstractmethod
    def get_cash(self) -> float: ...

    @abstractmethod
    def get_position(self, symbol: str) -> Position | None: ...

    @abstractmethod
    def get_equity(self) -> float:
        """Cash + current value of all positions."""
