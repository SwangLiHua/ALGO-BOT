"""Parameter sweep: try many settings, then ask "is the winner real, or just lucky?"

Imagine 100 people each flip a coin 10 times. Someone will probably get 8 heads.
That person isn't skilled; you simply watched enough people. Trying 100 settings on the
same price history works the same way: the best one looks good partly by luck.

`luck_check` measures this with the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014):
  1. From how many settings were tried, and how much their results varied, work out how
     good the best one would look if NONE of them had any real skill.
  2. Report the confidence that the winner beats that "best by luck" score.
Below 95% confidence, treat the winner as luck.

Passing is necessary, not sufficient. A strategy that simply owned stocks while the
market rose can pass too, so always compare with buy & hold and run walk-forward.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import pandas as pd

from bot.backtest import BacktestResult
from bot.config import Settings
from bot.runner import backtest
from bot.strategies import build_strategy

MIN_TRADES = 30          # fewer closed trades than this is too little evidence
CONFIDENCE_NEEDED = 0.95
_EULER_GAMMA = 0.5772156649015329


@dataclass
class SweepResult:
    strategy_name: str
    table: pd.DataFrame            # one row per combination, best Sharpe first
    best_params: dict[str, Any]
    best: BacktestResult
    confidence: float              # 0-1: chance the winner is better than "best by luck"
    warnings: list[str]


@contextmanager
def quiet():
    """Hide routine messages while running hundreds of backtests."""
    logger = logging.getLogger("bot")
    before = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(before)


def combinations(strategy: str, grid: Mapping[str, list]) -> list[dict[str, Any]]:
    """Every valid combination (e.g. skips SMA settings where fast >= slow)."""
    if not grid:
        raise ValueError(f"No sweep settings for '{strategy}'. Add them under `sweep:` in the config.")
    out = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        try:
            build_strategy(strategy, params)
        except ValueError as exc:
            if "Bad settings" in str(exc):     # a misspelled name, not an invalid pair
                raise
            continue
        out.append(params)
    if not out:
        raise ValueError(f"The sweep for '{strategy}' has no valid combinations.")
    return out


def luck_check(best_equity: pd.Series, all_sharpes: list[float]) -> float:
    """Deflated Sharpe Ratio. `all_sharpes` are yearly Sharpe ratios of every setting tried."""
    returns = best_equity.pct_change().dropna()
    std = returns.std(ddof=1)
    if len(returns) < 30 or not std > 0:
        return 0.0
    sharpe = returns.mean() / std                               # per day, not per year
    normal = NormalDist()

    n = len(all_sharpes)
    best_by_luck = 0.0
    if n > 1:
        spread = pd.Series(all_sharpes).std(ddof=1) / math.sqrt(252)
        best_by_luck = spread * ((1 - _EULER_GAMMA) * normal.inv_cdf(1 - 1 / n)
                                 + _EULER_GAMMA * normal.inv_cdf(1 - 1 / (n * math.e)))
    skew, kurtosis = returns.skew(), returns.kurt() + 3         # pandas reports excess kurtosis
    uncertainty = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if uncertainty <= 0:
        return 0.0
    return normal.cdf((sharpe - best_by_luck) * math.sqrt(len(returns) - 1) / math.sqrt(uncertainty))


def run_sweep(settings: Settings, bars: Mapping[str, pd.DataFrame], strategy: str | None = None,
              grid: Mapping[str, list] | None = None, **run_options) -> SweepResult:
    name = strategy or settings.strategy.name
    grid = grid if grid is not None else settings.sweep.get(name) or {}
    rows, best = [], None
    combos = combinations(name, grid)
    with quiet():
        for params in combos:
            result = backtest(settings, bars, name, params, **run_options)
            m = result.metrics
            sharpe = m["sharpe"] if m["sharpe"] == m["sharpe"] else 0.0     # never traded -> 0
            rows.append({**params, "sharpe": sharpe, "total_return": m["total_return"],
                         "max_drawdown": m["max_drawdown"], "trades": int(m["num_trades"])})
            if best is None or sharpe > best[0]:
                best = (sharpe, params, result)

    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False, kind="stable").reset_index(drop=True)
    _, best_params, best_result = best
    confidence = luck_check(best_result.equity_curve, table["sharpe"].tolist())

    warnings = []
    if confidence < CONFIDENCE_NEEDED:
        warnings.append(f"LIKELY LUCK: only {confidence:.0%} confident the winner beats what luck alone gives "
                        f"after trying {len(rows)} settings (want {CONFIDENCE_NEEDED:.0%}+).")
    trades = int(best_result.metrics["num_trades"])
    if trades < MIN_TRADES:
        warnings.append(f"TOO FEW TRADES: the winner closed {trades} trades. Under {MIN_TRADES} proves very little.")
    if best_result.metrics["total_return"] <= best_result.metrics["benchmark_return"]:
        warnings.append("LOSES TO BUY & HOLD: even the best settings returned less than doing nothing.")
    return SweepResult(name, table, best_params, best_result, confidence, warnings)


def format_sweep(r: SweepResult, top: int = 10) -> str:
    shown = r.table.head(top).copy()
    shown["sharpe"] = shown["sharpe"].map("{:.2f}".format)
    shown["total_return"] = shown["total_return"].map("{:+.1%}".format)
    shown["max_drawdown"] = shown["max_drawdown"].map("-{:.1%}".format)
    lines = [f" Sweep: {r.strategy_name} ({len(r.table)} settings, best {len(shown)} shown)",
             shown.to_string(index=False), ""]
    lines += [f"  !! {w}" for w in r.warnings]
    if not r.warnings:
        lines.append(f"  Passed the luck check ({r.confidence:.0%}). Confirm it with: python main.py walkforward")
    return "\n".join(lines)
