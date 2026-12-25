"""Does RSI improve a strategy? A study with the rules fixed before looking at results.

  1. Split the prices into a study period (older) and an exam period (newer).
  2. On the STUDY period only, try the RSI helper at a few textbook levels and keep the
     version with the best Sharpe ratio.
  3. On the EXAM period, run that one version against the plain strategy, once.
  4. Shuffle the exam days thousands of times to see how much the gap could be luck.

Every symbol gets an equal share of the account and there is no position limit, so the
order of the symbols can't matter. The drawdown halt is off, because one early halt would
end a strategy's whole test. The account is $1,000,000 so that rounding to whole shares
doesn't blur the comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from bot.backtest import BacktestResult
from bot.config import Settings
from bot.research.sweep import quiet
from bot.runner import backtest
from bot.strategies import STRATEGIES

LEVELS = {("confirm", "trend"): (50, 55, 60), ("confirm", "dip"): (40, 35, 30),
          ("dont_chase", "trend"): (75, 70, 65)}

HELPED = "RSI helped"
MAYBE = "Maybe: better, but could be luck"
FADED = "Looked good at first, failed the exam"
HURT = "RSI didn't help"
SAME = "No difference"


@dataclass
class StudyRow:
    strategy: str
    study_plain: BacktestResult
    study_versions: list[tuple[dict[str, Any], BacktestResult]]
    chosen: dict[str, Any]
    study_chosen: BacktestResult
    exam_plain: BacktestResult
    exam_chosen: BacktestResult
    gap_low: float                 # 95% range for the exam Sharpe gap
    gap_high: float
    verdict: str


def study_settings(settings: Settings, n_symbols: int) -> Settings:
    return replace(settings, broker=replace(settings.broker, starting_cash=1_000_000.0),
                   risk=replace(settings.risk, max_position_pct=1 / n_symbols, max_open_positions=None,
                                max_drawdown_halt_pct=None))


def rsi_versions(strategy: str) -> list[dict[str, Any]]:
    """A dip buyer never buys while RSI is high, so `dont_chase` is only tried on trend strategies."""
    style = STRATEGIES[strategy].style
    return [{"rsi_mode": mode, "rsi_level": level}
            for (mode, s), levels in LEVELS.items() if s == style for level in levels]


def _sharpe(r: np.ndarray) -> np.ndarray:
    spread = r.std(axis=-1, ddof=1)
    return np.divide(r.mean(axis=-1), spread, out=np.zeros_like(spread), where=spread > 0) * np.sqrt(252)


def sharpe_gap_range(plain: pd.Series, other: pd.Series, repeats: int = 4000, block: int = 20,
                     seed: int = 0) -> tuple[float, float]:
    """95% range for (other's Sharpe - plain's Sharpe), from reshuffling the same days for both.

    Days are drawn in blocks of about a month because calm and wild days come in clusters.
    If the range includes zero, the gap could easily be luck.
    """
    a, b = (s.pct_change().dropna().to_numpy() for s in (plain, other))
    n, rng, gaps = len(a), np.random.default_rng(seed), []
    blocks = int(np.ceil(n / block))
    for _ in range(repeats // 500):
        starts = rng.integers(0, n, (500, blocks))
        days = ((starts[:, :, None] + np.arange(block)) % n).reshape(500, -1)[:, :n]
        gaps.append(_sharpe(b[days]) - _sharpe(a[days]))
    low, high = np.percentile(np.concatenate(gaps), [2.5, 97.5])
    return float(low), float(high)


def sharpe_of(result: BacktestResult) -> float:
    s = result.metrics["sharpe"]
    return s if s == s else 0.0


def judge(study_gap: float, exam_gap: float, gap_low: float, changed: bool) -> str:
    if not changed:
        return SAME
    if study_gap <= 0:
        return HURT
    if exam_gap <= 0:
        return FADED
    return HELPED if gap_low > 0 else MAYBE


def run_rsi_study(settings: Settings, bars: Mapping[str, pd.DataFrame], exam_start: str | pd.Timestamp | None = None,
                  strategies: list[str] | None = None) -> tuple[list[StudyRow], pd.Timestamp]:
    # rsi_reversion already IS RSI, and the helper can't be used when funds are compared.
    names = strategies or [n for n, cls in STRATEGIES.items() if n != "rsi_reversion" and not cls.compares_funds]
    settings = study_settings(settings, len(bars))
    first = max(df.index[0] for df in bars.values())
    dates = pd.DatetimeIndex(sorted(set().union(*(df.index for df in bars.values()))))
    dates = dates[dates >= first]
    if len(dates) < 500:
        raise ValueError(f"The RSI study needs at least 500 shared days (got {len(dates)}).")
    study_start = dates[210]                                    # everyone is warmed up by then
    exam = dates[int(len(dates) * 0.6)] if exam_start is None else dates[dates >= pd.Timestamp(exam_start)][0]
    study_bars = {s: df.loc[df.index < exam] for s, df in bars.items()}

    def run(data, start, name, extra):
        params = {k: v for k, v in settings.params_for(name).items() if not k.startswith("rsi_")}
        with quiet():
            return backtest(settings, data, name, {**params, **extra}, trade_start=start)

    rows = []
    for name in names:
        plain = run(study_bars, study_start, name, {})
        versions = [(v, run(study_bars, study_start, name, v)) for v in rsi_versions(name)]
        chosen, best = max(versions, key=lambda pair: sharpe_of(pair[1]))
        exam_plain, exam_chosen = run(bars, exam, name, {}), run(bars, exam, name, chosen)
        low, high = sharpe_gap_range(exam_plain.equity_curve, exam_chosen.equity_curve)
        verdict = judge(sharpe_of(best) - sharpe_of(plain), sharpe_of(exam_chosen) - sharpe_of(exam_plain), low,
                        exam_plain.fills != exam_chosen.fills)
        rows.append(StudyRow(name, plain, versions, chosen, best, exam_plain, exam_chosen, low, high, verdict))
    return rows, exam


def format_rsi_study(rows: list[StudyRow], exam: pd.Timestamp) -> str:
    lines = [f" Does RSI help? Chosen before {exam.date()}, tested from {exam.date()}",
             f"  {'strategy':<15}{'RSI version':<16}{'study Sharpe':>16}{'exam Sharpe':>16}{'gap range':>18}   verdict"]
    for r in rows:
        version = f"{r.chosen['rsi_mode']} {r.chosen['rsi_level']}"
        lines.append(f"  {r.strategy:<15}{version:<16}"
                     f"{sharpe_of(r.study_plain):>7.2f} -> {sharpe_of(r.study_chosen):<5.2f}"
                     f"{sharpe_of(r.exam_plain):>7.2f} -> {sharpe_of(r.exam_chosen):<5.2f}"
                     f"{r.gap_low:>+9.2f} to {r.gap_high:<+5.2f}   {r.verdict}")
    b = rows[0].exam_plain.metrics
    lines += ["", f"  Buy & hold in the exam period: Sharpe {b['benchmark_sharpe']:.2f}, return {b['benchmark_return']:+.1%}",
              "  A gap range that includes 0 means the difference could be luck."]
    return "\n".join(lines)
