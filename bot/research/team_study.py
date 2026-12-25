"""Does a new strategy make the team better? Practice first, then one exam.

  1. The bar to beat is the plain team: its current members with equal money, no learning.
  2. PRACTICE: add each new strategy to the team, one at a time. No better Sharpe ratio? It's out.
  3. EXAM: add each survivor to the team on funds that were never used before, once.
  4. If several survive the practice, they are also added together, for information.

Settings aren't tuned here. Every version is scored on the same days.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import pandas as pd

from bot.backtest import BacktestResult
from bot.config import Settings
from bot.research.learning_study import run_team
from bot.research.rsi_study import FADED, MAYBE, sharpe_gap_range, sharpe_of
from bot.strategies import STRATEGIES

HELPED = "Helped"
HURT = "Didn't help in practice"
TOGETHER = "all survivors together"
WARMUP_DAYS = 300                     # the slowest strategy looks back a year and a bit


@dataclass
class TeamStudy:
    practice_team: BacktestResult
    practice: dict[str, BacktestResult]
    exam_team: BacktestResult | None = None
    exam: dict[str, BacktestResult] = field(default_factory=dict)
    gap_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    verdicts: dict[str, str] = field(default_factory=dict)


def run_with(settings: Settings, bars: Mapping[str, pd.DataFrame], extra: list[str]) -> BacktestResult:
    """The plain team plus `extra` members."""
    team = replace(settings.strategy, team=[*settings.strategy.team, *extra])
    return run_team(replace(settings, strategy=team), bars, WARMUP_DAYS, mode="none")


def run_team_study(settings: Settings, practice: Mapping[str, pd.DataFrame],
                   exam: Mapping[str, pd.DataFrame] | None = None,
                   candidates: list[str] | None = None) -> TeamStudy:
    if exam and set(practice) & set(exam):
        raise ValueError(f"Exam funds must be new, but these were practiced on: {sorted(set(practice) & set(exam))}")
    names = candidates or [n for n in STRATEGIES if n not in settings.strategy.team]
    if not names:
        raise ValueError("Every strategy is already in the team, so there is nothing to test.")
    study = TeamStudy(run_with(settings, practice, []), {n: run_with(settings, practice, [n]) for n in names})
    bar = sharpe_of(study.practice_team)
    survivors = [n for n in names if sharpe_of(study.practice[n]) > bar]
    study.verdicts = {n: HURT for n in names if n not in survivors}
    if len(survivors) > 1:
        study.practice[TOGETHER] = run_with(settings, practice, survivors)
    if not exam or not survivors:
        return study

    study.exam_team = run_with(settings, exam, [])
    study.exam = {n: run_with(settings, exam, [n]) for n in survivors}
    if len(survivors) > 1:
        study.exam[TOGETHER] = run_with(settings, exam, survivors)
    for n, result in study.exam.items():
        low, high = study.gap_ranges[n] = sharpe_gap_range(study.exam_team.equity_curve, result.equity_curve)
        better = sharpe_of(result) > sharpe_of(study.exam_team)
        study.verdicts[n] = FADED if not better else HELPED if low > 0 else MAYBE
    return study


def format_team_study(s: TeamStudy) -> str:
    def table(title: str, team: BacktestResult, results: dict[str, BacktestResult]) -> list[str]:
        out = [title, f"  {'':<26}{'Sharpe':>8}{'vs team':>9}{'return':>10}{'worst drop':>12}{'orders':>8}"]
        for name, r in {"the team as it is": team, **{f"+ {n}": r for n, r in results.items()}}.items():
            m, gap = r.metrics, "" if r is team else f"{sharpe_of(r) - sharpe_of(team):+.2f}"
            out.append(f"  {name:<26}{sharpe_of(r):>8.2f}{gap:>9}{m['total_return']:>+10.1%}"
                       f"{-m['max_drawdown']:>12.1%}{len(r.fills):>8}")
        m = team.metrics
        return [*out, f"  {'buy & hold':<26}{m['benchmark_sharpe']:>8.2f}{'':>9}{m['benchmark_return']:>+10.1%}"
                      f"{-m['benchmark_max_drawdown']:>12.1%}"]

    lines = table(" Would a new strategy improve the team? Practice funds", s.practice_team, s.practice)
    if s.exam_team is not None:
        lines += ["", *table(" Final exam: funds it has never traded", s.exam_team, s.exam)]
    elif len(s.verdicts) < len([n for n in s.practice if n != TOGETHER]):
        lines += ["", "  No exam was run. Add new funds with --exam-symbol to test the survivors on them once."]
    lines += ["", " Verdicts"]
    for name, text in s.verdicts.items():
        gap = "" if name not in s.gap_ranges else "  (exam gap 95% range {:+.2f} to {:+.2f})".format(*s.gap_ranges[name])
        lines.append(f"  {name:<26}{text}{gap}")
    return "\n".join(lines)
