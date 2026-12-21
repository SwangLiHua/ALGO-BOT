"""Walk-forward testing: the honest exam.

A normal backtest lets you study with the answer key. Walk-forward doesn't:

    |---- study (train) ----|-- exam (test) --|
                  |---- study (train) ----|-- exam (test) --|
                                |---- study (train) ----|-- exam (test) --|

For each window: find the best settings on the study period, then trade the exam period
with them. The exam scores are glued together into one result. Every day of that result
was traded with settings chosen WITHOUT seeing that day.

Each exam starts in cash and ends by selling everything (costs included), and the risk
manager starts fresh, so the drawdown halt and cooldowns don't carry between windows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bot.backtest import buy_and_hold, max_drawdown, sharpe_ratio
from bot.config import Settings
from bot.research.sweep import quiet, run_sweep
from bot.runner import backtest

MIN_TEST_DAYS = 20


@dataclass(frozen=True)
class Window:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    params: dict[str, Any]
    train_sharpe: float
    test_return: float
    test_trades: int


@dataclass
class WalkForwardResult:
    strategy_name: str
    windows: list[Window]
    equity_curve: pd.Series        # exam periods only, glued together
    benchmark_curve: pd.Series
    train_sharpe: float            # average score while studying
    test_sharpe: float             # score on the exams
    warnings: list[str]


def split_windows(dates: pd.DatetimeIndex, train_days: int, test_days: int) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    out = []
    start = 0
    while True:
        train = dates[start: start + train_days]
        test = dates[start + train_days: start + train_days + test_days]
        if len(train) < train_days or len(test) < MIN_TEST_DAYS:
            return out
        out.append((train, test))
        start += test_days


def run_walk_forward(settings: Settings, bars: Mapping[str, pd.DataFrame], strategy: str | None = None,
                     grid: Mapping[str, list] | None = None) -> WalkForwardResult:
    name = strategy or settings.strategy.name
    wf = settings.walk_forward
    # Only use dates where every symbol exists, so each window is a fair comparison.
    first = max(df.index[0] for df in bars.values())
    last = min(df.index[-1] for df in bars.values())
    dates = pd.DatetimeIndex(sorted(set().union(*(df.index for df in bars.values()))))
    dates = dates[(dates >= first) & (dates <= last)]
    splits = split_windows(dates, wf.train_days, wf.test_days)
    if not splits:
        raise ValueError(f"Not enough data for walk-forward: {len(dates)} shared days, but one window needs "
                         f"{wf.train_days} + {MIN_TEST_DAYS}. Get more data or lower walk_forward.train_days.")

    windows, pieces = [], []
    capital = settings.broker.starting_cash
    for train, test in splits:
        # The sweep physically never receives a bar from the exam period.
        study = {s: df.loc[: train[-1]] for s, df in bars.items()}
        sweep = run_sweep(settings, study, name, grid, trade_start=train[0])
        exam_bars = {s: df.loc[: test[-1]] for s, df in bars.items()}
        with quiet():
            exam = backtest(settings, exam_bars, name, sweep.best_params,
                            trade_start=test[0], close_at_end=True)
        piece = exam.equity_curve / settings.broker.starting_cash * capital
        capital = float(piece.iloc[-1])
        pieces.append(piece)
        windows.append(Window(train[0], train[-1], test[0], test[-1], sweep.best_params,
                              float(sweep.table["sharpe"].iloc[0]), exam.metrics["total_return"],
                              int(exam.metrics["num_trades"])))

    equity = pd.concat(pieces)
    benchmark = buy_and_hold(bars, equity.index, settings.broker.starting_cash)
    train_sharpe = sum(w.train_sharpe for w in windows) / len(windows)
    test_sharpe = sharpe_ratio(equity)
    if test_sharpe != test_sharpe:
        test_sharpe = 0.0                  # never traded

    warnings = []
    if train_sharpe > 0 and test_sharpe < train_sharpe / 2:
        warnings.append(f"OVERFITTING: Sharpe fell from {train_sharpe:.2f} while studying to {test_sharpe:.2f} "
                        f"on unseen data.")
    if equity.iloc[-1] < settings.broker.starting_cash:
        warnings.append("LOST MONEY on unseen data.")
    if equity.iloc[-1] <= benchmark.iloc[-1]:
        warnings.append("LOSES TO BUY & HOLD on unseen data.")
    trades = sum(w.test_trades for w in windows)
    if trades < 30:
        warnings.append(f"TOO FEW TRADES: {trades} on unseen data. Under 30 proves very little.")
    return WalkForwardResult(name, windows, equity, benchmark, train_sharpe, test_sharpe, warnings)


def format_walk_forward(r: WalkForwardResult) -> str:
    lines = [f" Walk-forward: {r.strategy_name} ({len(r.windows)} windows)",
             f"  {'exam period':<25}{'settings chosen':<48}{'study Sharpe':>13}{'exam return':>13}{'trades':>8}"]
    for w in r.windows:
        params = ", ".join(f"{k}={v}" for k, v in w.params.items())
        lines.append(f"  {w.test_start.date()} to {w.test_end.date()} {params:<48}{w.train_sharpe:>13.2f}"
                     f"{w.test_return:>+13.2%}{w.test_trades:>8}")
    total = r.equity_curve.iloc[-1] / r.equity_curve.iloc[0] - 1
    bench = r.benchmark_curve.iloc[-1] / r.benchmark_curve.iloc[0] - 1
    lines += ["",
              f"  Unseen data:  return {total:+.2%} | Sharpe {r.test_sharpe:.2f} | max drawdown -{max_drawdown(r.equity_curve):.2%}",
              f"  Buy & hold:   return {bench:+.2%} | max drawdown -{max_drawdown(r.benchmark_curve):.2%}", ""]
    lines += [f"  !! {w}" for w in r.warnings] or ["  No warnings. Next step: paper trade it for a few months."]
    return "\n".join(lines)
