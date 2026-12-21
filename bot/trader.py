"""The bot's daily routine, shared by backtesting AND paper trading.

Both modes run this exact code. That matters: if they were separate, a bug in one could
make paper trading behave differently from the backtest you trusted.

Every trading day, after the close:
  1. Yesterday's orders fill at today's OPEN; holdings are valued at today's CLOSE.
  2. Drawdown halt check. If triggered: sell everything, buy nothing.
  3. For each holding: forced exits (stops, take-profit), then the strategy's SELL.
  4. For each other symbol: the strategy's BUY, if the risk manager allows it.
Orders created today fill at tomorrow's open.

All symbols share one pot of cash. If several want to buy on the same day, they are
served in the order they are listed in the settings.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from bot.broker.base import Broker, Fill, Order, Side
from bot.risk.manager import DRAWDOWN_HALT, RiskManager, average_true_range
from bot.strategies.base import Signal, Strategy
from bot.utils.logger import get_logger

log = get_logger(__name__)


class Trader:
    def __init__(self, strategy: Strategy, broker: Broker, risk: RiskManager, symbols: list[str],
                 slippage_bps: float = 0.0, commission: float = 0.0):
        self.strategy = strategy
        self.broker = broker
        self.risk = risk
        self.symbols = list(symbols)
        self.slippage = slippage_bps / 10_000
        self.commission = commission

    def run_day(self, ts: pd.Timestamp, history: Mapping[str, pd.DataFrame]) -> tuple[float, list[Fill]]:
        """Process one day. `history[symbol]` must hold bars up to `ts` and nothing later."""
        today = {}
        for symbol, bars in history.items():
            if len(bars) and bars.index[-1] > ts:
                raise ValueError(f"{symbol}: history contains future bars (after {ts.date()}).")
            if len(bars) and bars.index[-1] == ts:
                today[symbol] = bars.iloc[-1]

        # 1. fills and valuation
        self.risk.next_day()
        held_before = {s: self.broker.get_position(s) for s in self.broker.open_symbols()}
        cost_basis = {s: p.avg_price for s, p in held_before.items()}
        fills = self.broker.on_day(ts, today)
        for f in fills:
            if f.side is Side.SELL:
                pnl = f.qty * (f.price - cost_basis.get(f.symbol, f.price)) - f.commission
                self.risk.record_exit(f.symbol, f.reason, pnl)
        equity = self.broker.get_equity()

        # 2. circuit breaker
        if self.risk.update(equity):
            for symbol in self.symbols:
                pos = self.broker.get_position(symbol)
                if pos is None:
                    self.broker.cancel_pending(symbol)      # no new positions
                elif not self.broker.has_pending(symbol):
                    self.broker.submit_order(Order(symbol, Side.SELL, pos.qty, DRAWDOWN_HALT))
            return equity, fills

        # 3. exits
        signals: dict[str, Signal] = {}
        for symbol in self.symbols:
            if symbol not in today or self.broker.has_pending(symbol):
                continue
            signals[symbol] = self.strategy.generate_signal(history[symbol])
            if signals[symbol] is not Signal.HOLD:
                log.debug("%s %s signal: %s", ts.date(), symbol, signals[symbol].value)
            pos = self.broker.get_position(symbol)
            if pos is None:
                continue
            reason = self.risk.exit_reason(pos, float(today[symbol]["close"]))
            if reason is None and signals[symbol] is Signal.SELL:
                reason = "signal: sell"
            if reason:
                self.broker.submit_order(Order(symbol, Side.SELL, pos.qty, reason))

        # 4. entries: money already promised to another order can't be spent twice
        cash = self.broker.get_cash()
        slots_used = len(self.broker.open_symbols())
        for symbol in self.symbols:                          # buys still waiting from an earlier day
            if self.broker.get_position(symbol) is None and self.broker.has_pending(symbol):
                slots_used += 1
                cash -= equity * self.risk.config.max_position_pct
        limit = self.risk.config.max_open_positions
        for symbol, signal in signals.items():
            if signal is not Signal.BUY or self.broker.get_position(symbol) is not None:
                continue
            blocked = self.risk.buy_blocked(symbol)
            if blocked is None and limit is not None and slots_used >= limit:
                blocked = "position limit"
            if blocked:
                log.info("%s BUY %s skipped (%s)", ts.date(), symbol, blocked)
                continue
            price = float(today[symbol]["close"]) * (1 + self.slippage)
            atr = (average_true_range(history[symbol], self.risk.config.atr_period)
                   if self.risk.config.risk_per_trade_pct is not None else None)
            qty = self.risk.size_buy(equity, cash, price, atr, self.commission)
            if qty > 0:
                self.broker.submit_order(Order(symbol, Side.BUY, qty, "signal: buy"))
                cash -= qty * price + self.commission
                slots_used += 1
        return equity, fills
