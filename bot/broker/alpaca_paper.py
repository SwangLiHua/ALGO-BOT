"""Alpaca PAPER trading: fake money, but filled against real market prices.

SAFETY: the address below is fixed to Alpaca's paper server and cannot be changed by a
setting. Real-money trading uses a different server and different keys, so this class
cannot reach it.

Keys are read from environment variables, never from a file in the project:
    APCA_API_KEY_ID, APCA_API_SECRET_KEY

Orders are sent after the close and queue for the next open. Each order gets an ID built
from the date, symbol and side. Alpaca refuses a repeated ID, so if the bot crashes and
runs again, it cannot place the same order twice.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping

import pandas as pd

from bot.utils.logger import get_logger

from .base import Broker, Fill, Order, Position, Side

log = get_logger(__name__)

PAPER_URL = "https://paper-api.alpaca.markets"
_FINISHED_UNFILLED = {"canceled", "expired", "rejected", "done_for_day", "stopped", "suspended"}

# (method, path, body) -> (HTTP status, decoded JSON). Tests plug in a fake one.
Transport = Callable[[str, str, dict | None], tuple[int, object]]


def _http_transport(key: str, secret: str) -> Transport:
    def send(method: str, path: str, body: dict | None) -> tuple[int, object]:
        request = urllib.request.Request(
            PAPER_URL + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                     "Content-Type": "application/json"},
        )
        # Retrying is safe even for orders, because a repeated order ID is refused.
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    return response.status, json.loads(response.read() or b"null")
            except urllib.error.HTTPError as exc:
                if exc.code != 429 and exc.code < 500 or attempt == 3:
                    text = exc.read().decode(errors="replace")
                    try:
                        return exc.code, json.loads(text)
                    except ValueError:
                        return exc.code, {"message": text[:200]}
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == 3:
                    raise ConnectionError(f"Can't reach Alpaca: {exc}") from exc
            time.sleep(2**attempt)
        raise AssertionError("unreachable")
    return send


class AlpacaPaperBroker(Broker):
    def __init__(self, symbols: list[str], transport: Transport | None = None):
        if transport is None:
            key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
            if not key or not secret:
                raise ValueError("Alpaca paper keys not found. Set the environment variables "
                                 "APCA_API_KEY_ID and APCA_API_SECRET_KEY (see README).")
            transport = _http_transport(key, secret)
        self._send = transport
        self.symbols = set(symbols)
        self.cash = self.equity = 0.0
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self._pending: dict[str, Order] = {}          # order ID -> order
        self._memory: dict[str, dict] = {}            # what Alpaca doesn't track: opened_at, high_close
        self._last_price: dict[str, float] = {}
        self._today: pd.Timestamp | None = None

    def _call(self, method: str, path: str, body: dict | None = None, allow: tuple[int, ...] = ()) -> tuple[int, object]:
        status, data = self._send(method, path, body)
        if status >= 400 and status not in allow:
            message = data.get("message") if isinstance(data, dict) else data
            hint = " Check that these are PAPER keys." if status in (401, 403) else ""
            raise ConnectionError(f"Alpaca refused {method} {path}: {status} {message}.{hint}")
        return status, data

    # ── market calendar ──────────────────────────────────────
    def check_ready(self, last_bar: pd.Timestamp) -> None:
        """Refuse to trade while the market is open, or on out-of-date prices."""
        _, clock = self._call("GET", "/v2/clock")
        if clock["is_open"]:
            raise ValueError("The market is open. Run this after 4:15 pm New York time, when the day's prices are final.")
        next_open = pd.Timestamp(clock["next_open"][:10])
        start = (next_open - pd.Timedelta(days=14)).date()
        _, calendar = self._call("GET", f"/v2/calendar?start={start}&end={next_open.date()}")
        last_session = max(pd.Timestamp(d["date"]) for d in calendar if pd.Timestamp(d["date"]) < next_open)
        if last_bar != last_session:
            raise ValueError(f"Price data ends {last_bar.date()}, but the last trading day was "
                             f"{last_session.date()}. Run with --update to refresh it. No orders were sent.")

    # ── Broker interface ─────────────────────────────────────
    def on_day(self, timestamp: pd.Timestamp, bars: Mapping[str, Mapping]) -> list[Fill]:
        self._today = timestamp
        fills, resell = [], []
        for order_id, order in list(self._pending.items()):
            _, data = self._call("GET", f"/v2/orders:by_client_order_id?client_order_id={urllib.parse.quote(order_id)}")
            status = data["status"]
            if status != "filled" and status not in _FINISHED_UNFILLED:
                continue                                            # still waiting
            qty = int(float(data.get("filled_qty") or 0))
            if qty:
                fills.append(Fill(order.symbol, order.side, qty, float(data["filled_avg_price"]), 0.0,
                                  timestamp, order.reason))
            if qty < order.qty:
                log.warning("%s %s order ended '%s' with %d of %d shares filled.",
                            order.symbol, order.side.value, status, qty, order.qty)
                if order.side is Side.SELL:
                    resell.append((order, order.qty - qty))
            del self._pending[order_id]
        self.fills.extend(fills)
        self._refresh(bars)
        for order, missing in resell:                                        # an exit must not be forgotten
            pos = self.positions.get(order.symbol)
            if pos is not None and not self.has_pending(order.symbol):
                self.submit_order(Order(order.symbol, Side.SELL, min(missing, pos.qty), order.reason))
        return fills

    def _refresh(self, bars: Mapping[str, Mapping]) -> None:
        _, account = self._call("GET", "/v2/account")
        self.cash, self.equity = float(account["cash"]), float(account["equity"])
        _, rows = self._call("GET", "/v2/positions")
        self._last_price.update({s: float(b["close"]) for s, b in bars.items()})
        self.positions = {}
        for row in rows:
            symbol, qty = row["symbol"], int(float(row["qty"]))
            if symbol not in self.symbols or qty <= 0:
                continue                                            # not ours to manage
            price = self._last_price.get(symbol, float(row["avg_entry_price"]))
            memo = self._memory.setdefault(symbol, {"opened_at": self._today.isoformat(), "high_close": price})
            memo["high_close"] = max(memo["high_close"], price)
            self.positions[symbol] = Position(symbol, qty, float(row["avg_entry_price"]),
                                              pd.Timestamp(memo["opened_at"]), memo["high_close"])
        self._memory = {s: m for s, m in self._memory.items() if s in self.positions}

    def submit_order(self, order: Order) -> None:
        if order.qty <= 0:
            raise ValueError(f"Order quantity must be positive: {order}")
        order_id = f"algobot-{self._today:%Y%m%d}-{order.symbol}-{order.side.value}"
        status, data = self._call("POST", "/v2/orders", {
            "symbol": order.symbol, "qty": str(order.qty), "side": order.side.value,
            "type": "market", "time_in_force": "day", "client_order_id": order_id,
        }, allow=(403, 422))
        if status in (403, 422):
            found, _ = self._call("GET", f"/v2/orders:by_client_order_id?client_order_id={urllib.parse.quote(order_id)}",
                                  allow=(404,))
            if found == 404:
                log.warning("Alpaca rejected %s %d %s: %s", order.side.value, order.qty, order.symbol, data.get("message"))
                return
            log.info("%s was already sent before a restart; not sending it again.", order_id)
        self._pending[order_id] = order
        log.info("PAPER ORDER %s %d %s (%s)", order.side.value.upper(), order.qty, order.symbol, order.reason)

    def has_pending(self, symbol: str) -> bool:
        return any(o.symbol == symbol for o in self._pending.values())

    def cancel_pending(self, symbol: str | None = None) -> int:
        cancelled = 0
        for order_id, order in list(self._pending.items()):
            if symbol is not None and order.symbol != symbol:
                continue
            _, data = self._call("GET", f"/v2/orders:by_client_order_id?client_order_id={urllib.parse.quote(order_id)}")
            self._call("DELETE", f"/v2/orders/{data['id']}", allow=(404, 422))   # 422: too late to cancel
            cancelled += 1
        return cancelled                     # stays pending until Alpaca confirms, checked next run

    def get_cash(self) -> float:
        return self.cash

    def get_position(self, symbol: str) -> Position | None:
        return self.positions.get(symbol)

    def open_symbols(self) -> list[str]:
        return list(self.positions)

    def get_equity(self) -> float:
        return self.equity

    # ── saving and loading ───────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "pending": {i: {"symbol": o.symbol, "side": o.side.value, "qty": o.qty, "reason": o.reason}
                        for i, o in self._pending.items()},
            "memory": self._memory,
            "last_price": self._last_price,
            "avg_prices": {s: p.avg_price for s, p in self.positions.items()},
            "fills": [{"symbol": f.symbol, "side": f.side.value, "qty": f.qty, "price": f.price, "commission": 0.0,
                       "timestamp": f.timestamp.isoformat(), "reason": f.reason} for f in self.fills],
        }

    def load_dict(self, state: dict) -> None:
        self._pending = {i: Order(o["symbol"], Side(o["side"]), o["qty"], o["reason"])
                         for i, o in state["pending"].items()}
        self._memory = state["memory"]
        self._last_price = state["last_price"]
        # Needed to tell whether a sale that filled overnight won or lost.
        self.positions = {s: Position(s, 0, avg, pd.Timestamp(self._memory[s]["opened_at"]), self._memory[s]["high_close"])
                          for s, avg in state["avg_prices"].items() if s in self._memory}
        self.fills = [Fill(**{**f, "side": Side(f["side"]), "timestamp": pd.Timestamp(f["timestamp"])})
                      for f in state["fills"]]

    def rescale(self, symbol: str, new_last_close: float) -> None:
        """Alpaca adjusts the shares for splits; we only fix our own remembered prices."""
        old = self._last_price.get(symbol)
        if old and abs(new_last_close / old - 1) >= 1e-6:
            if symbol in self._memory:
                self._memory[symbol]["high_close"] *= new_last_close / old
            self._last_price[symbol] = new_last_close
