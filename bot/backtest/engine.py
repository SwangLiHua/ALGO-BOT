"""Backtest engine: replays history one day at a time, like a time machine.

The decisions themselves live in bot/trader.py, which paper trading also uses.
This file only controls what the bot is allowed to see: on each day it hands over
bars up to THAT day and nothing later. tests/test_no_lookahead.py proves it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

import pandas as pd

from bot.backtest.metrics import compute_metrics
from bot.broker.base import ClosedTrade, Fill
from bot.broker.paper import PaperBroker
from bot.data.loader import validate_bars
from bot.risk.manager import RiskManager
from bot.strategies.base import Strategy
from bot.trader import Trader
from bot.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class BacktestResult:
    symbol: str                    # "SPY", or "PORTFOLIO" when several share the cash
    strategy_name: str
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    fills: list[Fill]
    closed_trades: list[ClosedTrade]
    metrics: dict[str, float] = field(default_factory=dict)
    open_positions: dict[str, int] = field(default_factory=dict)
    halted: bool = False
    symbols: list[str] = field(default_factory=list)
    invested_curve: pd.Series | None = None
    trader: object | None = None          # the team, if there was one, so it can explain itself

    def trades_frame(self) -> pd.DataFrame:
        columns = list(ClosedTrade.__dataclass_fields__)
        return pd.DataFrame([asdict(t) for t in self.closed_trades], columns=columns)


def buy_and_hold(bars: Mapping[str, pd.DataFrame], dates: pd.DatetimeIndex, cash: float) -> pd.Series:
    """Benchmark: split the cash equally on day one and never touch it (no trading costs)."""
    growth = []
    for df in bars.values():
        close = df["close"].reindex(dates).ffill()
        first = close.first_valid_index()
        # Money for a symbol that isn't listed yet waits as cash.
        growth.append(close.fillna(close[first]) / close[first] if first is not None
                      else pd.Series(1.0, index=dates))
    return (sum(growth) / len(growth) * cash).rename("buy_and_hold")


class BacktestEngine:
    def __init__(self, strategy: Strategy, broker: PaperBroker, risk: RiskManager,
                 symbol: str | list[str], slippage_bps: float = 0.0, trader=None):
        self.strategy = strategy
        self.broker = broker
        self.risk = risk
        self.symbols = [symbol] if isinstance(symbol, str) else list(symbol)
        self.trader = trader or Trader(strategy, broker, risk, self.symbols, slippage_bps, broker.commission)

    def run(self, bars: pd.DataFrame | Mapping[str, pd.DataFrame],
            trade_start: pd.Timestamp | None = None, close_at_end: bool = False) -> BacktestResult:
        """Replay `bars` (one DataFrame, or {symbol: DataFrame}).

        trade_start:  earlier bars are only used to warm up indicators, not to trade.
        close_at_end: sell everything on the last day, including costs.
        """
        if isinstance(bars, pd.DataFrame):
            if len(self.symbols) != 1:
                raise ValueError("Several symbols need a {symbol: bars} dictionary.")
            bars = {self.symbols[0]: bars}
        missing = [s for s in self.symbols if s not in bars]
        if missing:
            raise ValueError(f"No bars given for {missing}.")
        bars = {s: validate_bars(bars[s], s) for s in self.symbols}
        for s, df in bars.items():
            if len(df) <= self.strategy.warmup:
                raise ValueError(f"{s}: {len(df)} bars is not enough; "
                                 f"strategy needs more than {self.strategy.warmup}.")

        dates = pd.DatetimeIndex(sorted(set().union(*(df.index for df in bars.values()))), name="date")
        if trade_start is not None:
            dates = dates[dates >= trade_start]
        if len(dates) < 2:
            raise ValueError("Need at least 2 trading days to backtest.")
        ends = {s: df.index.searchsorted(dates, side="right") for s, df in bars.items()}

        label = self.symbols[0] if len(self.symbols) == 1 else "PORTFOLIO"
        log.debug("Backtesting %s with %r on %d days", label, self.strategy, len(dates))
        equity, invested = [], []
        for i, ts in enumerate(dates):
            value, _ = self.trader.run_day(ts, {s: df.iloc[: ends[s][i]] for s, df in bars.items()})
            equity.append(value)
            invested.append(1 - self.broker.get_cash() / value if value > 0 else 0.0)

        dropped = self.broker.cancel_pending()
        if dropped:
            log.debug("%d order(s) from the last day were never filled (no next day).", dropped)
        if close_at_end:
            self.broker.liquidate(dates[-1])
            equity[-1] = self.broker.get_equity()

        result = BacktestResult(
            symbol=label,
            strategy_name=self.strategy.name,
            equity_curve=pd.Series(equity, index=dates, name="equity"),
            benchmark_curve=buy_and_hold(bars, dates, self.broker.starting_cash),
            fills=list(self.broker.fills),
            closed_trades=list(self.broker.closed_trades),
            open_positions={s: self.broker.get_position(s).qty for s in self.broker.open_symbols()},
            halted=self.risk.halted,
            symbols=self.symbols,
            invested_curve=pd.Series(invested, index=dates, name="invested"),
        )
        result.metrics = compute_metrics(result.equity_curve, result.closed_trades,
                                         result.benchmark_curve, result.invested_curve)
        return result
