import numpy as np
import pandas as pd
import pytest

from bot.data.synthetic import make_synthetic_bars
from bot.strategies import RSIReversion, Signal, build_strategy, rsi
from tests.helpers import make_bars

# A widely published worked example of 14-day RSI (prices rounded to cents).
TEXTBOOK = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03, 45.61, 46.28,
            46.28, 46.00, 46.03, 46.41, 46.22, 45.64]


@pytest.mark.parametrize("days, expected", [(15, 70.53), (16, 66.32), (17, 66.55), (18, 69.41), (20, 57.97)])
def test_matches_published_example(days, expected):
    assert rsi(np.array(TEXTBOOK[:days]), 14) == pytest.approx(expected, abs=0.1)


def test_matches_a_separate_calculation():
    close = make_synthetic_bars(500)["close"]
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    other = 100 - 100 / (1 + gain / loss)
    for i in range(300, 500, 7):
        assert rsi(close.to_numpy()[: i + 1], 14) == pytest.approx(other.iloc[i], abs=0.001)


def test_extremes():
    assert rsi(np.arange(1.0, 30), 14) == 100
    assert rsi(np.arange(30.0, 1, -1), 14) == 0
    assert rsi(np.full(30, 5.0), 14) == 50
    assert np.isnan(rsi(np.array([1.0, 2.0]), 14))


def test_buys_once_on_a_fall_and_sells_on_recovery():
    closes = [100, 101] * 10 + [97, 93, 89, 85] + [90, 96, 103, 110]
    bars, s = make_bars(closes), RSIReversion(period=5)
    out = [s.generate_signal(bars.iloc[: i + 1]) for i in range(len(bars))]
    assert out.count(Signal.BUY) == 1            # the crossing day only, not every oversold day
    assert Signal.SELL in out[out.index(Signal.BUY):]


def test_signal_depends_only_on_recent_history():
    """Paper trading and backtests may hold different amounts of history; signals must agree."""
    bars, s = make_synthetic_bars(600), RSIReversion()
    for i in range(300, 600):
        assert s.generate_signal(bars.iloc[: i + 1]) is s.generate_signal(bars.iloc[i - 200: i + 1])


def test_bad_settings_are_explained():
    with pytest.raises(ValueError, match="oversold"):
        RSIReversion(oversold=60, exit_level=50)
    with pytest.raises(ValueError, match="Bad settings"):
        build_strategy("rsi_reversion", {"fast_window": 20})
