"""PaperBroker: a simulated brokerage with fake money.

How fills work (this is what keeps backtests honest):
  * The bot decides at the CLOSE of day T and submits an order.
  * The order fills at the OPEN of day T+1, the first price you could
    realistically get, made slightly worse by slippage, minus commission.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, replace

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

    def pending_order(self, symbol: str) -> Order | None:
        return next((o for o in self._pending if o.symbol == symbol), None)

    def last_price(self, symbol: str) -> float:
        return self._last_price[symbol]

    def get_cash(self) -> float:
        return self.cash

    def get_position(self, symbol: str) -> Position | None:
        return self.positions.get(symbol)

    def get_equity(self) -> float:
        value = sum(p.qty * self._last_price.get(s, p.avg_price) for s, p in self.positions.items())
        return self.cash + value

    def open_symbols(self) -> list[str]:
        return list(self.positions)

    # ── simulation ───────────────────────────────────────────
    def on_day(self, timestamp: pd.Timestamp, bars: Mapping[str, Mapping]) -> list[Fill]:
        """Fill waiting orders at today's open, then value everything at today's close.

        Sells fill before buys so their cash is available. An order for a symbol with
        no bar today (e.g. trading was halted) keeps waiting for the next bar.
        """
        ready = [o for o in self._pending if o.symbol in bars]
        self._pending = [o for o in self._pending if o.symbol not in bars]
        ready.sort(key=lambda o: o.side is Side.BUY)   # stable: sells first, order kept

        fills = [self._execute(o, float(bars[o.symbol]["open"]), timestamp) for o in ready]

        for symbol, bar in bars.items():
            close = float(bar["close"])
            self._last_price[symbol] = close
            pos = self.positions.get(symbol)
            if pos is not None:
                pos.high_close = max(pos.high_close, close)
        return [f for f in fills if f is not None]

    def on_bar(self, symbol: str, timestamp: pd.Timestamp, bar: Mapping) -> list[Fill]:
        """Shortcut for a single symbol."""
        return self.on_day(timestamp, {symbol: bar})

    def cancel_pending(self, symbol: str | None = None) -> int:
        keep = [o for o in self._pending if symbol is not None and o.symbol != symbol]
        cancelled = len(self._pending) - len(keep)
        self._pending = keep
        return cancelled

    def liquidate(self, timestamp: pd.Timestamp, reason: str = "end of test") -> list[Fill]:
        """Sell everything at the last close (with costs), so a test can't end on a free exit."""
        fills = [self._sell(Order(s, Side.SELL, p.qty, reason), self._last_price[s], timestamp)
                 for s, p in list(self.positions.items())]
        return [f for f in fills if f is not None]

    # ── saving and loading (daily paper trading) ─────────────
    def to_dict(self) -> dict:
        def plain(item) -> dict:
            out = {}
            for k, v in asdict(item).items():
                out[k] = v.isoformat() if isinstance(v, pd.Timestamp) else v.value if isinstance(v, Side) else v
            return out
        return {
            "starting_cash": self.starting_cash,
            "cash": self.cash,
            "positions": [plain(p) for p in self.positions.values()],
            "pending": [plain(o) for o in self._pending],
            "fills": [plain(f) for f in self.fills],
            "closed_trades": [plain(t) for t in self.closed_trades],
            "last_price": dict(self._last_price),
        }

    def load_dict(self, state: dict) -> None:
        ts = pd.Timestamp
        self.starting_cash = state["starting_cash"]
        self.cash = state["cash"]
        self.positions = {p["symbol"]: Position(**{**p, "opened_at": ts(p["opened_at"])})
                          for p in state["positions"]}
        self._pending = [Order(**{**o, "side": Side(o["side"])}) for o in state["pending"]]
        self.fills = [Fill(**{**f, "side": Side(f["side"]), "timestamp": ts(f["timestamp"])})
                      for f in state["fills"]]
        self.closed_trades = [ClosedTrade(**{**t, "entry_time": ts(t["entry_time"]),
                                             "exit_time": ts(t["exit_time"])})
                              for t in state["closed_trades"]]
        self._last_price = dict(state["last_price"])

    def rescale(self, symbol: str, new_last_close: float) -> None:
        """Adjust a holding after a split or dividend rewrote the price history.

        Data providers shrink old prices when a stock splits or pays a dividend. Without
        this, a 2-for-1 split would look like a 50% crash and trigger the stop-loss.
        The value of the holding is unchanged; rounding leftovers go to cash.
        """
        old = self._last_price.get(symbol)
        if not old or abs(new_last_close / old - 1) < 1e-6:
            return
        factor = new_last_close / old
        pos = self.positions.get(symbol)
        new_qty = None
        if pos is not None:
            new_qty = max(round(pos.qty / factor), 1)
            self.cash += pos.qty * old - new_qty * new_last_close
            pos.avg_price *= pos.qty / new_qty
            pos.high_close *= factor
            pos.qty = new_qty
        self._pending = [
            o if o.symbol != symbol else
            replace(o, qty=new_qty if o.side is Side.SELL and new_qty else max(round(o.qty / factor), 1))
            for o in self._pending
        ]
        self._last_price[symbol] = new_last_close
        log.warning("%s price history was rescaled by %.4f (split or dividend); holding adjusted.",
                    symbol, factor)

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
            self.positions[order.symbol] = Position(order.symbol, qty, cost / qty, ts, price)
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
