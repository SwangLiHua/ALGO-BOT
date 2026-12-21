"""A pretend Alpaca paper server, following the documented behavior: orders sent after the close
queue for the next open, and a repeated client_order_id is refused."""

from urllib.parse import parse_qs, urlparse

import pandas as pd


class FakeAlpaca:
    def __init__(self, bars, cash=10_000.0):
        self.bars, self.cash = bars, cash
        self.days = next(iter(bars.values())).index
        self.now = None                   # last finished session
        self.orders, self.shares, self.cost = {}, {}, {}
        self.is_open = False
        self.posts = 0
        self.fail_after_post = False      # simulate the connection dying after the order arrived
        self.cancel_next_open = False

    def advance_to(self, day):
        """Move to the evening of `day`, filling queued orders at that day's open."""
        self.now = day
        for o in sorted(self.orders.values(), key=lambda o: o["side"] == "buy"):
            if o["status"] != "accepted":
                continue
            if self.cancel_next_open:
                o["status"] = "canceled"
                continue
            qty, price = int(o["qty"]), float(self.bars[o["symbol"]].loc[day, "open"])
            s = o["symbol"]
            if o["side"] == "buy":
                qty = min(qty, int(self.cash // price))
                have = self.shares.get(s, 0)
                self.cost[s] = (self.cost.get(s, 0) * have + price * qty) / max(have + qty, 1)
                self.shares[s] = have + qty
                self.cash -= qty * price
            else:
                assert self.shares.get(s, 0) >= qty, "sold shares it doesn't have"
                self.shares[s] -= qty
                self.cash += qty * price
            o.update(status="filled", filled_qty=str(qty), filled_avg_price=str(price))
        self.cancel_next_open = False

    def __call__(self, method, path, body):
        url = urlparse(path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if method == "POST":
            self.posts += 1
            if body["client_order_id"] in self.orders:
                return 422, {"message": "client_order_id must be unique"}
            order = {**body, "id": str(len(self.orders)), "status": "accepted", "filled_qty": "0", "filled_avg_price": None}
            self.orders[body["client_order_id"]] = order
            if self.fail_after_post:
                self.fail_after_post = False
                raise ConnectionError("connection lost")
            return 200, order
        if url.path == "/v2/orders:by_client_order_id":
            order = self.orders.get(query["client_order_id"])
            return (200, order) if order else (404, {"message": "not found"})
        if url.path == "/v2/clock":
            return 200, {"is_open": self.is_open, "next_open": f"{self._next().date()}T09:30:00-05:00"}
        if url.path == "/v2/calendar":
            days = [d for d in [*self.days, self._next()] if query["start"] <= str(d.date()) <= query["end"]]
            return 200, [{"date": str(d.date())} for d in days]
        if url.path == "/v2/account":
            value = sum(q * float(self.bars[s].loc[self.now, "close"]) for s, q in self.shares.items())
            return 200, {"cash": str(self.cash), "equity": str(self.cash + value)}
        if url.path == "/v2/positions":
            return 200, [{"symbol": s, "qty": str(q), "avg_entry_price": str(self.cost[s])}
                         for s, q in self.shares.items() if q]
        raise AssertionError(f"unexpected call {method} {path}")

    def _next(self):
        later = self.days[self.days > self.now]
        return later[0] if len(later) else self.now + pd.offsets.BDay()
