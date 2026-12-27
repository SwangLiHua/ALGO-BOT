import numpy as np
import pandas as pd
import pytest

from bot.data.synthetic import make_synthetic_bars
from bot.research.rsi_study import (FADED, HELPED, HURT, MAYBE, SAME, judge, rsi_versions, run_rsi_study,
                                    sharpe_gap_range)
from bot.runner import backtest
from bot.strategies import (STRATEGIES, BollingerReversion, Breakout, RSIHelper, Signal, Strategy, Trend200,
                            build_strategy)
from tests.helpers import make_bars, make_settings
from tests.test_paper import expected_fills, fills_in, market, run_paper, state_of, upto

B, S, H = Signal.BUY, Signal.SELL, Signal.HOLD
HELPED_VERSIONS = [(name, v) for name, cls in STRATEGIES.items() if name != "rsi_reversion" and not cls.compares_funds
                   for v in rsi_versions(name)[::2]]


def signals(strategy, bars):
    return [strategy.generate_signal(bars.iloc[: i + 1]) for i in range(len(bars))]


def test_breakout_by_hand():
    s = Breakout(entry_days=4, exit_days=2)
    #         10  11  12  11  12  13  12  12  11   8
    assert signals(s, make_bars([10, 11, 12, 11, 12, 13, 12, 12, 11, 8])) == [H, H, H, H, H, B, H, H, S, S]


def test_bollinger_buys_the_first_day_of_a_sharp_dip_and_sells_at_the_average():
    closes = [100, 101] * 10 + [90, 89, 95, 101]
    out = signals(BollingerReversion(window=20), make_bars(closes))
    assert out[20:] == [B, H, H, S]


def test_trend_200_is_in_above_and_out_below():
    out = signals(Trend200(window=5), make_bars([10, 10, 10, 10, 11, 12, 9, 8, 13]))
    assert out == [H, H, H, H, B, B, S, S, B]


@pytest.mark.parametrize("name, bad", [("breakout", {"entry_days": 1}), ("bollinger", {"width": 0}),
                                       ("trend_200", {"window": 2}), ("breakout", {"rsi_mode": "sideways"}),
                                       ("breakout", {"rsi_mode": "confirm", "rsi_level": 150})])
def test_bad_settings_are_refused(name, bad):
    with pytest.raises(ValueError):
        build_strategy(name, bad)


# ── RSI helper ───────────────────────────────────────────────
class Scripted(Strategy):
    """Says exactly what it's told, one signal per day."""
    name, warmup = "scripted", 1

    def __init__(self, script):
        self.script = script

    def generate_signal(self, history):
        return self.script[len(history) - 1]


def helped(script, rsi_ok, wait_days):
    """Run the helper with a scripted strategy and a scripted RSI opinion."""
    h = RSIHelper(Scripted(script), "confirm", period=2, wait_days=wait_days)
    h.approves = lambda history: rsi_ok[len(history) - 1]
    h.__class__ = type("Ready", (RSIHelper,), {"warmup": 1})
    return signals(h, make_bars([100.0] * len(script)))


def test_helper_passes_approved_buys_and_every_sell():
    assert helped([B, H, S, S], [True, False, False, True], 3) == [B, H, S, S]


def test_blocked_buy_waits_then_fires_once():
    assert helped([H, B, H, H, H, H], [False, False, False, True, True, True], 5) == [H, H, H, B, H, H]


def test_blocked_buy_expires():
    assert helped([B, H, H, H, H], [False, False, False, True, True], 3)[3] is B
    assert helped([B, H, H, H, H], [False, False, False, False, True], 3) == [H] * 5


def test_sell_cancels_a_waiting_buy():
    assert helped([B, S, H, H], [False, False, False, True], 5) == [H, S, H, H]


def test_a_buy_that_was_already_taken_is_not_repeated():
    """After a stop-loss, the helper must not bring back a BUY the bot already acted on."""
    assert helped([B, H, H, H], [True, False, True, True], 5) == [B, H, H, H]


def test_what_counts_as_approval():
    up, down = make_bars(list(range(100, 140))), make_bars(list(range(140, 100, -1)))
    assert RSIHelper(Breakout(), "confirm").approves(up) and not RSIHelper(Breakout(), "confirm").approves(down)
    assert RSIHelper(BollingerReversion(), "confirm").approves(down)
    assert not RSIHelper(BollingerReversion(), "confirm").approves(up)
    assert RSIHelper(Breakout(), "dont_chase").approves(down) and not RSIHelper(Breakout(), "dont_chase").approves(up)


def test_helper_is_off_by_default_and_when_null():
    assert isinstance(build_strategy("breakout", {}), Breakout)
    assert isinstance(build_strategy("breakout", {"rsi_mode": None, "rsi_level": 50}), Breakout)
    assert build_strategy("breakout", {"rsi_mode": "confirm"}).name == "breakout_rsi_confirm"


@pytest.mark.parametrize("name, helper", HELPED_VERSIONS)
def test_cannot_see_the_future(name, helper):
    bars, cut = market(400), 300
    changed = {}
    for s, df in bars.items():
        df, noise = df.copy(), np.random.default_rng(3).uniform(0.5, 2, len(df) - cut - 1)
        df.iloc[cut + 1:, :4] = df.iloc[cut + 1:, :4].mul(noise, axis=0)
        changed[s] = df
    a, b = (backtest(make_settings(), x, name, helper) for x in (bars, changed))
    day = bars["AAA"].index[cut]
    pd.testing.assert_series_equal(a.equity_curve[:day], b.equity_curve[:day])


@pytest.mark.parametrize("name, helper", [HELPED_VERSIONS[0], HELPED_VERSIONS[-1], ("bollinger", rsi_versions("bollinger")[0])])
def test_paper_trading_matches_the_backtest_with_the_helper(tmp_path, name, helper):
    bars, s = market(), make_settings(tmp_path, max_position_pct=0.5, stop_loss_pct=0.05)
    s.strategy.name, s.strategy.params = name, {**helper, **({"window": 40} if name == "trend_200" else {})}
    _, expected = expected_fills(s, bars, 60)
    for i in range(61, 261, 7):
        run_paper(s, upto(bars, i))
    run_paper(s, bars)
    assert expected and fills_in(state_of(s)) == expected


# ── the study ────────────────────────────────────────────────
def test_exam_prices_cannot_influence_the_choice():
    bars = {s: make_synthetic_bars(700, seed=i) for i, s in enumerate(["AAA", "BBB"])}
    exam = bars["AAA"].index[450]
    changed = {}
    for s, df in bars.items():
        df, noise = df.copy(), np.random.default_rng(4).uniform(0.5, 2, 250)
        df.iloc[450:, :4] = df.iloc[450:, :4].mul(noise, axis=0)
        changed[s] = df
    (a, _), (b, _) = (run_rsi_study(make_settings(), x, exam) for x in (bars, changed))
    for x, y in zip(a, b):
        assert x.chosen == y.chosen
        pd.testing.assert_series_equal(x.study_chosen.equity_curve, y.study_chosen.equity_curve)
        assert x.study_plain.equity_curve.index[-1] < exam <= x.exam_plain.equity_curve.index[0]


def test_gap_range_is_right_about_95_percent_of_the_time():
    """Two equally good strategies: the range should wrongly exclude zero about 5% of the time."""
    rng, wrong = np.random.default_rng(5), 0
    for i in range(200):
        shared = rng.normal(0.0004, 0.008, 1500)
        a, b = (pd.Series(np.cumprod(1 + shared + rng.normal(0, 0.005, 1500))) for _ in range(2))
        low, high = sharpe_gap_range(a, b, repeats=500, seed=i)
        wrong += low > 0 or high < 0
    assert 2 <= wrong <= 22


def test_gap_range_notices_a_real_improvement():
    rng = np.random.default_rng(6)
    returns = rng.normal(0.0002, 0.01, 2000)
    low, _ = sharpe_gap_range(pd.Series(np.cumprod(1 + returns)), pd.Series(np.cumprod(1 + returns + 0.0005)), 500)
    assert low > 0


def test_verdicts():
    assert judge(0.1, 0.1, 0.05, True) == HELPED
    assert judge(0.1, 0.1, -0.05, True) == MAYBE
    assert judge(0.1, -0.1, -0.3, True) == FADED
    assert judge(-0.1, 0.5, 0.2, True) == HURT          # wouldn't have been picked, so it doesn't count
    assert judge(0.1, 0.0, 0.0, False) == SAME
