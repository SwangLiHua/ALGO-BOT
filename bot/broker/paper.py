"""PaperBroker: a simulated brokerage with fake money.

How fills work (this is what keeps backtests honest):
  * The bot decides at the CLOSE of day T and submits an order.
  * The order fills at the OPEN of day T+1, the first price you could
    realistically get, made slightly worse by slippage, minus commission.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

from bot.utils.logger import get_logger

from .base import Broker, ClosedTrade, Fill, Order, Position, Side

log = get_logger(__name__)


class PaperBroker(Broker):
    def __init__(self, starting_cash: float, commission_per_trade: float = 0.0,
                 slippage_bps: float = 0.0):
        self.starting_cash = float(starting_cash)
        self.cash = float(starting_cash)
        self.commission = float(commission_per_trade)
        self.slippage = float(slippage_bps) / 10_000
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.closed_trades: list[ClosedTrade] = []
        self._pending: list[Order] = []
        self._last_price: dict[str, float] = {}

    # ── Broker interface ─────────────────────────────────────
    def submit_order(self, order: Order) -> None:
        if order.qty <= 0:
            raise ValueError(f"Order quantity must be positive: {order}")
        log.debug("Order submitted: %s %d %s (%s)", order.side.value, order.qty, order.symbol, order.reason)
        self._pending.append(order)

    def has_pending(self, symbol: str) -> bool:
        return any(o.symbol == symbol for o in self._pending)

    def get_cash(self) -> float:
        return self.cash

    def get_position(self, symbol: str) -> Position | None:
        return self.positions.get(symbol)

    def get_equity(self) -> float:
        value = sum(p.qty * self._last_price.get(s, p.avg_price) for s, p in self.positions.items())
        return self.cash + value

    # ── simulation ───────────────────────────────────────────
    def on_bar(self, symbol: str, timestamp: pd.Timestamp, bar: Mapping) -> list[Fill]:
        """Feed the broker a new bar: fill waiting orders at its open, then mark to its close."""
        fills: list[Fill] = []
        remaining: list[Order] = []
        for order in self._pending:
            if order.symbol != symbol:
                remaining.append(order)
                continue
            fill = self._execute(order, float(bar["open"]), timestamp)
            if fill is not None:
                fills.append(fill)
        self._pending = remaining
        self._last_price[symbol] = float(bar["close"])
        return fills

    def cancel_all(self) -> int:
        n = len(self._pending)
        self._pending.clear()
        return n

    def _execute(self, order: Order, open_price: float, ts: pd.Timestamp) -> Fill | None:
        if order.side is Side.BUY:
            return self._buy(order, open_price, ts)
        return self._sell(order, open_price, ts)

    def _buy(self, order: Order, open_price: float, ts: pd.Timestamp) -> Fill | None:
        price = open_price * (1 + self.slippage)
        affordable = math.floor((self.cash - self.commission) / price) if self.cash > self.commission else 0
        qty = min(order.qty, affordable)
        if qty <= 0:
            log.warning("%s BUY rejected on %s: not enough cash ($%.2f)", order.symbol, ts.date(), self.cash)
            return None
        if qty < order.qty:
            log.info("%s BUY reduced %d -> %d shares (price gapped up)", order.symbol, order.qty, qty)

        cost = qty * price + self.commission
        self.cash -= cost
        pos = self.positions.get(order.symbol)
        if pos is None:
            self.positions[order.symbol] = Position(order.symbol, qty, cost / qty, ts)
        else:
            total_cost = pos.qty * pos.avg_price + cost
            pos.qty += qty
            pos.avg_price = total_cost / pos.qty

        fill = Fill(order.symbol, Side.BUY, qty, price, self.commission, ts, order.reason)
        self.fills.append(fill)
        log.info("FILL  BUY  %4d %s @ %.2f on %s  (%s)", qty, order.symbol, price, ts.date(), order.reason)
        return fill

    def _sell(self, order: Order, open_price: float, ts: pd.Timestamp) -> Fill | None:
        pos = self.positions.get(order.symbol)
        if pos is None:
            log.warning("%s SELL rejected on %s: no position (short selling not supported)", order.symbol, ts.date())
            return None
        qty = min(order.qty, pos.qty)
        price = open_price * (1 - self.slippage)
        proceeds = qty * price - self.commission
        self.cash += proceeds

        pnl = proceeds - qty * pos.avg_price
        self.closed_trades.append(ClosedTrade(
            symbol=order.symbol, entry_time=pos.opened_at, exit_time=ts, qty=qty,
            entry_price=pos.avg_price, exit_price=price, pnl=pnl,
            return_pct=pnl / (qty * pos.avg_price), exit_reason=order.reason,
        ))
        pos.qty -= qty
        if pos.qty == 0:
            del self.positions[order.symbol]

        fill = Fill(order.symbol, Side.SELL, qty, price, self.commission, ts, order.reason)
        self.fills.append(fill)
        log.info("FILL  SELL %4d %s @ %.2f on %s  (%s)  P&L $%.2f", qty, order.symbol, price, ts.date(),
                 order.reason, pnl)
        return fill
