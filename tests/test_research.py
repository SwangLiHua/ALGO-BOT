import numpy as np
import pandas as pd
import pytest

from bot.data.synthetic import make_synthetic_bars
from bot.research import luck_check, run_sweep, run_walk_forward
from bot.research.sweep import combinations
from tests.helpers import make_settings

GRID = {"fast_window": [3, 6], "slow_window": [10, 20]}


def test_invalid_pairs_are_skipped_but_typos_are_not():
    assert len(combinations("sma_crossover", {"fast_window": [10, 60], "slow_window": [50]})) == 1
    with pytest.raises(ValueError, match="Bad settings"):
        combinations("sma_crossover", {"fast": [10]})


def test_luck_check_is_rarely_fooled_by_pure_luck():
    """Best of 50 worthless strategies, 400 times over: a 95% test should pass about 5% of them."""
    rng = np.random.default_rng(0)
    fooled = naive_fooled = 0
    for _ in range(400):
        returns = rng.normal(0, 0.01, (50, 750))
        sharpes = returns.mean(axis=1) / returns.std(axis=1, ddof=1) * np.sqrt(252)
        equity = pd.Series(np.cumprod(1 + np.r_[0, returns[sharpes.argmax()]]))
        fooled += luck_check(equity, sharpes.tolist()) >= 0.95
        naive_fooled += luck_check(equity, [sharpes.max()]) >= 0.95      # pretends only one was tried
    assert fooled / 400 < 0.08
    assert naive_fooled / 400 > 0.5       # without the correction, luck wins most of the time


def test_luck_check_recognizes_real_skill():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, (50, 750))
    returns[7] += 0.003
    sharpes = returns.mean(axis=1) / returns.std(axis=1, ddof=1) * np.sqrt(252)
    assert luck_check(pd.Series(np.cumprod(1 + returns[7])), sharpes.tolist()) > 0.95


def test_sweep_ranks_and_reports():
    bars = {"AAA": make_synthetic_bars(300)}
    r = run_sweep(make_settings(), bars, grid=GRID)
    assert len(r.table) == 4 and r.table["sharpe"].is_monotonic_decreasing
    assert r.best_params == {k: r.table.iloc[0][k] for k in GRID}
    assert r.warnings


def test_walk_forward_windows_never_overlap_and_cover_unseen_days_once():
    bars = {"AAA": make_synthetic_bars(400)}
    r = run_walk_forward(make_settings(), bars, grid=GRID)
    assert len(r.windows) == 7
    for w in r.windows:
        assert w.train_end < w.test_start
    assert r.equity_curve.index.is_unique and r.equity_curve.index.is_monotonic_increasing
    assert (r.equity_curve.index == bars["AAA"].index[120:400]).all()
    grown = np.prod([1 + w.test_return for w in r.windows]) * 10_000
    assert r.equity_curve.iloc[-1] == pytest.approx(grown)


def test_choices_ignore_the_exam_period():
    """Scramble everything after the first study period: the first choice must not change."""
    bars = make_synthetic_bars(300)
    changed = bars.copy()
    noise = np.random.default_rng(2).uniform(0.5, 2, len(bars) - 120)
    changed.iloc[120:, :4] = changed.iloc[120:, :4].mul(noise, axis=0)
    a, b = (run_walk_forward(make_settings(), {"AAA": x}, grid=GRID).windows[0] for x in (bars, changed))
    assert (a.params, a.train_sharpe) == (b.params, b.train_sharpe)


def test_too_little_data_is_explained():
    with pytest.raises(ValueError, match="Not enough data"):
        run_walk_forward(make_settings(), {"AAA": make_synthetic_bars(100)}, grid=GRID)
