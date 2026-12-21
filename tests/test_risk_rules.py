import pandas as pd
import pytest

from bot.broker import Position
from bot.config import RiskConfig, load_settings
from bot.risk import RiskManager
from bot.risk.manager import STOP_LOSS, TAKE_PROFIT, TRAILING_STOP, average_true_range
from tests.helpers import make_bars

T = pd.Timestamp("2024-01-02")


def manager(**rules):
    return RiskManager(RiskConfig(**{"stop_loss_pct": None, "max_drawdown_halt_pct": None, **rules}))


def holding(paid=100.0, best=100.0):
    return Position("X", 10, paid, T, best)


def test_trailing_stop_follows_the_best_close():
    r = manager(trailing_stop_pct=0.10)
    assert r.exit_reason(holding(best=150), 136) is None
    assert r.exit_reason(holding(best=150), 135) == TRAILING_STOP


def test_trailing_stop_waits_for_the_starting_gain():
    r = manager(trailing_stop_pct=0.05, trailing_start_pct=0.10)
    assert r.exit_reason(holding(best=109), 90) is None
    assert r.exit_reason(holding(best=110), 104) == TRAILING_STOP


def test_take_profit():
    r = manager(take_profit_pct=0.20)
    assert r.exit_reason(holding(best=119.9), 119.9) is None
    assert r.exit_reason(holding(best=120), 120) == TAKE_PROFIT


def test_stop_loss_is_reported_first():
    r = manager(stop_loss_pct=0.08, trailing_stop_pct=0.05)
    assert r.exit_reason(holding(best=100), 90) == STOP_LOSS


def test_cooldown_blocks_only_that_symbol_for_exactly_n_days():
    r = manager(cooldown_days=3)
    r.next_day()
    r.record_exit("X", "signal: sell", 50)
    blocked = []
    for _ in range(5):
        blocked.append(r.buy_blocked("X"))
        assert r.buy_blocked("Y") is None
        r.next_day()
    assert blocked == ["cooldown"] * 3 + [None] * 2


def test_stop_guard_counts_only_losing_stops():
    r = manager(stop_guard_count=2, stop_guard_window_days=5, stop_guard_pause_days=3)
    r.next_day()
    r.record_exit("A", STOP_LOSS, -10)
    r.record_exit("B", TRAILING_STOP, +10)        # a stop that locked in a gain
    r.record_exit("C", "signal: sell", -10)       # a loss, but not a stop
    assert r.buy_blocked("Z") is None
    r.record_exit("D", TRAILING_STOP, -10)
    blocked = []
    for _ in range(6):
        blocked.append(r.buy_blocked("Z"))
        r.next_day()
    assert blocked == ["stop guard"] * 4 + [None] * 2   # today plus 3 more days


def test_stop_guard_forgets_old_stops():
    r = manager(stop_guard_count=2, stop_guard_window_days=5)
    r.record_exit("A", STOP_LOSS, -10)
    for _ in range(5):
        r.next_day()
    r.record_exit("B", STOP_LOSS, -10)
    assert r.buy_blocked("Z") is None


def test_average_true_range_includes_overnight_gaps():
    bars = make_bars([100, 100, 100, 120])
    # last day: high 121.2, low 118.8, previous close 100 -> true range 21.2
    # earlier days: high 101, low 99 -> 2
    assert average_true_range(bars, 3) == pytest.approx((2 + 2 + 21.2) / 3)
    assert average_true_range(bars, 10) != average_true_range(bars, 10)    # NaN: not enough days


def test_volatility_sizing_buys_less_of_jumpier_stocks():
    r = manager(max_position_pct=1.0, risk_per_trade_pct=0.01, atr_multiple=2.0)
    assert r.size_buy(10_000, 10_000, 50, atr=1.0) == 50     # $100 risk / $2
    assert r.size_buy(10_000, 10_000, 50, atr=5.0) == 10     # $100 risk / $10
    assert r.size_buy(10_000, 10_000, 50, atr=0.01) == 200   # still capped by the account
    assert r.size_buy(10_000, 10_000, 50, atr=float("nan")) == 0


@pytest.mark.parametrize("text, message", [
    ("risk: {trailing_stop_pct: 10}", "fraction"),
    ("risk: {stop_los_pct: 0.1}", "stop_los_pct"),
    ("risk: {take_profit_pct: 20}", "take_profit"),
    ("risk: {max_open_positions: 0}", "max_open_positions"),
    ("paper: {broker: alpaca_live}", "paper.broker"),
    ("stratgy: {name: x}", "stratgy"),
])
def test_config_mistakes_are_caught(tmp_path, text, message):
    path = tmp_path / "bad.yaml"
    path.write_text("symbols: [X]\n" + text)
    with pytest.raises(ValueError, match=message):
        load_settings(path)
