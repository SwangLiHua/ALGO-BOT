"""Backtest engine: replays history one bar at a time, like a time machine.

Each day, in this exact order:
  1. Broker fills yesterday's orders at today's OPEN.
  2. Broker marks positions to today's CLOSE; we record equity.
  3. Risk checks: drawdown halt, then stop-loss.
  4. Strategy sees bars up to TODAY ONLY and returns a signal.
  5. Risk manager sizes it; order is submitted (fills tomorrow at step 1).

Because the strategy only ever receives `bars.iloc[:i + 1]`, it cannot
use future data. tests/test_no_lookahead.py proves this.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from bot.backtest.metrics import compute_metrics
from bot.broker.base import ClosedTrade, Fill, Order, Side
from bot.broker.paper import PaperBroker
from bot.data.loader import validate_bars
from bot.risk.manager import RiskManager
from bot.strategies.base import Signal, Strategy
from bot.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class BacktestResult:
    symbol: str
    strategy_name: str
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    fills: list[Fill]
    closed_trades: list[ClosedTrade]
    metrics: dict[str, float] = field(default_factory=dict)
    open_position_qty: int = 0
    halted: bool = False

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.__dict__ for t in self.closed_trades])


class BacktestEngine:
    def __init__(self, strategy: Strategy, broker: PaperBroker, risk: RiskManager,
                 symbol: str, slippage_bps: float = 0.0):
        self.strategy = strategy
        self.broker = broker
        self.risk = risk
        self.symbol = symbol
        self.slippage = slippage_bps / 10_000

    def run(self, bars: pd.DataFrame) -> BacktestResult:
        validate_bars(bars, self.symbol)
        if len(bars) <= self.strategy.warmup:
            raise ValueError(f"{self.symbol}: {len(bars)} bars is not enough; "
                             f"strategy needs more than {self.strategy.warmup}.")

        sym = self.symbol
        equity_points: list[float] = []
        log.info("Backtesting %s with %r on %d bars (%s to %s)", sym, self.strategy, len(bars),
                 bars.index[0].date(), bars.index[-1].date())

        for i, (ts, bar) in enumerate(bars.iterrows()):
            # 1-2. fills at open, mark to close
            self.broker.on_bar(sym, ts, bar)
            equity = self.broker.get_equity()
            equity_points.append(equity)

            # 3. risk checks
            halted = self.risk.update(equity)
            position = self.broker.get_position(sym)
            if self.broker.has_pending(sym):
                continue
            if position is not None:
                if halted:
                    self.broker.submit_order(Order(sym, Side.SELL, position.qty, "drawdown halt"))
                    continue
                if self.risk.stop_loss_hit(position.avg_price, float(bar["close"])):
                    self.broker.submit_order(Order(sym, Side.SELL, position.qty, "stop loss"))
                    continue
            if halted:
                continue

            # 4. strategy sees only the past and present
            signal = self.strategy.generate_signal(bars.iloc[: i + 1])
            if signal is not Signal.HOLD:
                log.debug("%s %s signal: %s", ts.date(), sym, signal.value)

            # 5. size & submit
            if signal is Signal.BUY and position is None:
                est_price = float(bar["close"]) * (1 + self.slippage)
                qty = self.risk.size_buy(equity, self.broker.get_cash(), est_price)
                if qty > 0:
                    self.broker.submit_order(Order(sym, Side.BUY, qty, "signal: buy"))
            elif signal is Signal.SELL and position is not None:
                self.broker.submit_order(Order(sym, Side.SELL, position.qty, "signal: sell"))

        dropped = self.broker.cancel_all()
        if dropped:
            log.info("%d order(s) submitted on the last bar were never filled (no next bar).", dropped)

        equity_curve = pd.Series(equity_points, index=bars.index, name="equity")
        start_cash = self.broker.starting_cash
        benchmark = (bars["close"] / bars["close"].iloc[0] * start_cash).rename("buy_and_hold")
        position = self.broker.get_position(sym)

        result = BacktestResult(
            symbol=sym,
            strategy_name=self.strategy.name,
            equity_curve=equity_curve,
            benchmark_curve=benchmark,
            fills=list(self.broker.fills),
            closed_trades=list(self.broker.closed_trades),
            open_position_qty=position.qty if position else 0,
            halted=self.risk.halted,
        )
        result.metrics = compute_metrics(equity_curve, result.closed_trades, benchmark)
        return result
