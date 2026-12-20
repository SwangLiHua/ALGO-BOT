"""Risk manager: the bot's safety officer.

The strategy says WHAT to do; the risk manager decides HOW MUCH and can
veto trades. Three rules for now:

1. Position sizing:  never put more than `max_position_pct` of equity in one trade.
2. Stop-loss:        exit if price falls `stop_loss_pct` below the entry price.
3. Drawdown halt:    if equity falls `max_drawdown_halt_pct` from its highest
                     point ever, close everything and stop trading. This is a
                     circuit breaker in case something is badly wrong.
"""

from __future__ import annotations

from bot.config import RiskConfig
from bot.utils.logger import get_logger

log = get_logger(__name__)

# Computers store decimals imprecisely: 1 - 9600/12000 = 0.19999999999999996, not 0.2.
# This tiny tolerance makes "exactly at the limit" count as hitting it.
_EPS = 1e-9


class RiskManager:
    def __init__(self, config: RiskConfig):
        self.config = config
        self.peak_equity: float | None = None
        self.halted = False

    def size_buy(self, equity: float, cash: float, est_price: float) -> int:
        """Whole number of shares to buy at roughly `est_price`."""
        if est_price <= 0 or equity <= 0:
            return 0
        budget = min(cash, equity * self.config.max_position_pct)
        return max(int(budget // est_price), 0)

    def stop_loss_hit(self, avg_price: float, current_price: float) -> bool:
        if self.config.stop_loss_pct is None:
            return False
        return current_price <= avg_price * (1 - self.config.stop_loss_pct) * (1 + _EPS)

    def current_drawdown(self, equity: float) -> float:
        if not self.peak_equity:
            return 0.0
        return max(0.0, 1 - equity / self.peak_equity)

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
