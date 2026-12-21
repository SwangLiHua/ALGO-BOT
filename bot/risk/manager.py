"""Risk manager: the bot's safety officer.

The strategy says WHAT to do; the risk manager decides HOW MUCH and can veto trades.

How much to buy
  * max_position_pct     never put more than this share of the account in one symbol
  * max_open_positions   never hold more than this many symbols at once
  * risk_per_trade_pct   volatility sizing: buy fewer shares of jumpier stocks

When to get out (checked every day at the close)
  * stop_loss_pct        fell this far below what we paid
  * trailing_stop_pct    fell this far below its best close since we bought
  * take_profit_pct      rose this far above what we paid

When to stop buying (selling is always allowed)
  * cooldown_days        after selling a symbol, leave it alone for this many trading days
  * stop_guard_*         several losing stops close together: pause ALL buying for a while
  * max_drawdown_halt    circuit breaker: sell everything and stop for good

"Days" always means trading days, not calendar days.
Trailing stop, cooldown and stop guard are ideas popularized by the Freqtrade bot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.broker.base import Position
from bot.config import RiskConfig
from bot.utils.logger import get_logger

log = get_logger(__name__)

# Computers store decimals imprecisely: 1 - 9600/12000 = 0.19999999999999996, not 0.2.
# This tiny tolerance makes "exactly at the limit" count as hitting it.
_EPS = 1e-9

STOP_LOSS = "stop loss"
TRAILING_STOP = "trailing stop"
TAKE_PROFIT = "take profit"
DRAWDOWN_HALT = "drawdown halt"


def average_true_range(history: pd.DataFrame, period: int) -> float:
    """ATR: how many dollars the price typically moves in a day (including overnight gaps)."""
    recent = history.iloc[-(period + 1):]
    if len(recent) < period + 1:
        return float("nan")
    high, low = recent["high"].to_numpy()[1:], recent["low"].to_numpy()[1:]
    prev_close = recent["close"].to_numpy()[:-1]
    true_range = np.maximum(high - low, np.maximum(abs(high - prev_close), abs(low - prev_close)))
    return float(true_range.mean())


class RiskManager:
    def __init__(self, config: RiskConfig):
        self.config = config
        self.peak_equity: float | None = None
        self.halted = False
        self.day = 0                              # trading days seen so far
        self.last_exit_day: dict[str, int] = {}
        self.losing_stop_days: list[int] = []
        self.guard_until = 0                      # no buying up to and including this day

    # ── how much ─────────────────────────────────────────────
    def size_buy(self, equity: float, cash: float, est_price: float, atr: float | None = None,
                 commission: float = 0.0) -> int:
        """Whole number of shares to buy at roughly `est_price`."""
        if est_price <= 0 or equity <= 0:
            return 0
        budget = min(cash - commission, equity * self.config.max_position_pct)
        shares = max(int(budget // est_price), 0)

        if self.config.risk_per_trade_pct is not None:
            if atr is None or not atr > 0:      # also catches NaN: can't measure risk, so don't trade
                return 0
            risk_dollars = equity * self.config.risk_per_trade_pct
            shares = min(shares, int(risk_dollars // (atr * self.config.atr_multiple)))
        return shares

    # ── when to get out ──────────────────────────────────────
    def stop_loss_hit(self, avg_price: float, current_price: float) -> bool:
        if self.config.stop_loss_pct is None:
            return False
        return current_price <= avg_price * (1 - self.config.stop_loss_pct) * (1 + _EPS)

    def exit_reason(self, position: Position, current_price: float) -> str | None:
        """Why we must sell now, or None to keep holding."""
        c = self.config
        if self.stop_loss_hit(position.avg_price, current_price):
            return STOP_LOSS
        if c.trailing_stop_pct is not None:
            armed = position.high_close >= position.avg_price * (1 + c.trailing_start_pct) * (1 - _EPS)
            if armed and current_price <= position.high_close * (1 - c.trailing_stop_pct) * (1 + _EPS):
                return TRAILING_STOP
        if c.take_profit_pct is not None:
            if current_price >= position.avg_price * (1 + c.take_profit_pct) * (1 - _EPS):
                return TAKE_PROFIT
        return None

    # ── when to stop buying ──────────────────────────────────
    def record_exit(self, symbol: str, reason: str, pnl: float) -> None:
        self.last_exit_day[symbol] = self.day
        c = self.config
        if c.stop_guard_count is None or reason not in (STOP_LOSS, TRAILING_STOP) or pnl >= 0:
            return
        self.losing_stop_days.append(self.day)
        self.losing_stop_days = [d for d in self.losing_stop_days if self.day - d < c.stop_guard_window_days]
        if len(self.losing_stop_days) >= c.stop_guard_count:
            self.guard_until = self.day + c.stop_guard_pause_days
            self.losing_stop_days.clear()
            log.warning("STOP GUARD: %d losing stops within %d days; no buying for %d trading days.",
                        c.stop_guard_count, c.stop_guard_window_days, c.stop_guard_pause_days)

    def buy_blocked(self, symbol: str) -> str | None:
        """Why buying `symbol` is not allowed today, or None if it is."""
        if self.halted:
            return DRAWDOWN_HALT
        if self.day <= self.guard_until:
            return "stop guard"
        last = self.last_exit_day.get(symbol)
        if last is not None and self.day - last < self.config.cooldown_days:
            return "cooldown"
        return None

    # ── circuit breaker ──────────────────────────────────────
    def current_drawdown(self, equity: float) -> float:
        if not self.peak_equity:
            return 0.0
        return max(0.0, 1 - equity / self.peak_equity)

    def next_day(self) -> None:
        self.day += 1

    def update(self, equity: float) -> bool:
        """Track the equity peak; return True if trading is halted."""
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        limit = self.config.max_drawdown_halt_pct
        if not self.halted and limit is not None and self.current_drawdown(equity) >= limit - _EPS:
            self.halted = True
            log.warning("DRAWDOWN HALT: equity $%.2f is %.1f%% below peak $%.2f; trading stopped.",
                        equity, 100 * self.current_drawdown(equity), self.peak_equity)
        return self.halted

    # ── saving and loading (daily paper trading) ─────────────
    _STATE = ("peak_equity", "halted", "day", "last_exit_day", "losing_stop_days", "guard_until")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self._STATE}

    def load_dict(self, state: dict) -> None:
        for k in self._STATE:
            setattr(self, k, state[k])
