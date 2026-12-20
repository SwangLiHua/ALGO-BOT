import pytest

from bot.strategies import Signal, SMACrossover, build_strategy
from tests.helpers import make_bars


def signals(strategy, bars):
    return [strategy.generate_signal(bars.iloc[: i + 1]) for i in range(len(bars))]


def test_golden_cross_gives_buy_then_death_cross_gives_sell():
    s = SMACrossover(fast_window=2, slow_window=4)
    # falling, then rising (golden cross), then falling (death cross)
    closes = [10, 9, 8, 7, 6, 7, 9, 11, 13, 12, 9, 6, 4]
    out = signals(s, make_bars(closes))
    assert Signal.BUY in out and Signal.SELL in out
    assert out.index(Signal.BUY) < out.index(Signal.SELL)
    # No signal before warmup
    assert all(x is Signal.HOLD for x in out[: s.warmup - 1])


def test_flat_prices_never_signal():
    s = SMACrossover(fast_window=3, slow_window=5)
    assert set(signals(s, make_bars([50.0] * 30))) == {Signal.HOLD}


def test_invalid_windows_rejected():
    with pytest.raises(ValueError):
        SMACrossover(fast_window=50, slow_window=20)


def test_registry():
    assert isinstance(build_strategy("sma_crossover", {"fast_window": 5, "slow_window": 10}), SMACrossover)
    with pytest.raises(ValueError, match="Unknown strategy"):
        build_strategy("does_not_exist")
