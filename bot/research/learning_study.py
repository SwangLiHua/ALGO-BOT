"""Does learning help? A search with a fixed list and one final exam.

The rules, written before any result was seen:
  1. PRACTICE: run every candidate below on the practice funds. Nothing else gets tried.
  2. The learner with the best Sharpe ratio wins. Volatility sizing isn't learning, so it is
     judged separately.
  3. EXAM: run the winner once on funds that were never used before, with an empty memory.
  4. The bar to beat is the plain team: the same strategies with equal shares, no learning.
  5. "Learning helped" needs a better Sharpe ratio on both, and an exam gap that luck is
     unlikely to explain (the 95% range stays above zero).

Learners can't peek: on every day they only know trades that had already finished.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import pandas as pd

from bot.backtest import BacktestResult
from bot.config import LearningConfig, Settings
from bot.research.rsi_study import FADED, HURT, MAYBE, sharpe_gap_range, sharpe_of, study_settings
from bot.research.sweep import quiet
from bot.runner import backtest

HELPED = "Learning helped"

_OFF = dict(coach_halflife_days=None, coach_by_fund=False, scorer=None, risk_memory=None, volatility_sizing=False)
CANDIDATES: dict[str, dict] = {
    "coach, 1-year memory": dict(coach_halflife_days=252),
    "coach, 3-month memory": dict(coach_halflife_days=63),
    "coach, 3-year memory": dict(coach_halflife_days=756),
    "coach per fund": dict(coach_halflife_days=252, coach_by_fund=True),
    "scorer, skip bad trades": dict(scorer="skip"),
    "scorer, resize trades": dict(scorer="tilt"),
    "coach + skip": dict(coach_halflife_days=252, scorer="skip"),
    "coach + resize": dict(coach_halflife_days=252, scorer="tilt"),
}
# Round 2, added after all 8 candidates above lost to the plain team on the practice funds, and
# before the exam funds were touched. They learn how BIG results are instead of how GOOD they are.
CANDIDATES |= {
    "risk memory, by fund": dict(risk_memory="fund"),
    "risk memory, by strategy": dict(risk_memory="strategy"),
    "risk memory, by both": dict(risk_memory="both"),
    "risk memory by fund + volatility": dict(risk_memory="fund", volatility_sizing=True),
}
VOLATILITY = "volatility sizing (no learning)"


@dataclass
class LearningStudy:
    practice_plain: BacktestResult
    practice: dict[str, BacktestResult]
    winner: str
    exam_plain: BacktestResult | None = None
    exam_winner: BacktestResult | None = None
    gap_range: tuple[float, float] | None = None
    verdict: str = ""


def run_team(settings: Settings, bars: Mapping[str, pd.DataFrame], warmup_days: int = 210, **learning) -> BacktestResult:
    """One team backtest. mode="none" gives the plain team, "on" lets the learner decide everything."""
    s = study_settings(settings, len(bars))
    s = replace(s, risk=replace(s.risk, max_position_pct=1.0), learning=replace(LearningConfig(), **{**_OFF, **learning}))
    first = max(df.index[0] for df in bars.values())
    dates = next(iter(bars.values())).index
    start = dates[dates >= first][warmup_days]
    with quiet():
        return backtest(s, bars, "team", trade_start=start)


def run_learning_study(settings: Settings, practice: Mapping[str, pd.DataFrame],
                       exam: Mapping[str, pd.DataFrame] | None = None) -> LearningStudy:
    if exam and set(practice) & set(exam):
        raise ValueError(f"Exam funds must be new, but these were practiced on: {sorted(set(practice) & set(exam))}")
    plain = run_team(settings, practice, mode="none")
    results = {name: run_team(settings, practice, mode="on", **c) for name, c in CANDIDATES.items()}
    winner = max(results, key=lambda n: sharpe_of(results[n]))
    results[VOLATILITY] = run_team(settings, practice, mode="on", volatility_sizing=True)
    study = LearningStudy(plain, results, winner)
    if exam:
        a = study.exam_plain = run_team(settings, exam, mode="none")
        b = study.exam_winner = run_team(settings, exam, mode="on", **CANDIDATES[winner])
        study.gap_range = sharpe_gap_range(a.equity_curve, b.equity_curve)
        study.verdict = verdict(sharpe_of(results[winner]) - sharpe_of(plain), sharpe_of(b) - sharpe_of(a),
                                study.gap_range[0])
    return study


def verdict(practice_gap: float, exam_gap: float, gap_low: float) -> str:
    if practice_gap <= 0:
        return HURT.replace("RSI", "Learning")
    if exam_gap <= 0:
        return FADED
    return HELPED if gap_low > 0 else MAYBE


def format_learning_study(s: LearningStudy) -> str:
    def line(name: str, r: BacktestResult) -> str:
        m = r.metrics
        return f"  {name:<34}{sharpe_of(r):>8.2f}{m['total_return']:>+11.1%}{-m['max_drawdown']:>12.1%}{len(r.fills):>9}"
    lines = [" Can the bot learn? Practice funds", f"  {'':<34}{'Sharpe':>8}{'return':>11}{'worst drop':>12}{'orders':>9}",
             line("plain team (no learning)", s.practice_plain)]
    lines += [line(n, r) for n, r in sorted(s.practice.items(), key=lambda kv: -sharpe_of(kv[1]))]
    lines.append(f"\n  Best learner: {s.winner}")
    if s.exam_winner is None:
        lines.append("  No exam was run. Add new funds with --exam-symbol to test the winner on them once.")
        return "\n".join(lines)
    lines += ["\n Final exam: funds it has never traded", line("plain team (no learning)", s.exam_plain),
              line(s.winner, s.exam_winner),
              f"  Sharpe gap {sharpe_of(s.exam_winner) - sharpe_of(s.exam_plain):+.2f}, "
              f"range {s.gap_range[0]:+.2f} to {s.gap_range[1]:+.2f}", f"  Verdict: {s.verdict}"]
    return "\n".join(lines)
