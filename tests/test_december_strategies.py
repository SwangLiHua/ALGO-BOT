"""yearly_trend, fund_rotation and panic_dip, and the rule that new strategies join the team by hand."""
import numpy as np
import pandas as pd
import pytest

from bot.config import DEFAULT_TEAM, load_settings
from bot.data.synthetic import make_synthetic_bars
from bot.research.rsi_study import FADED, MAYBE, sharpe_of
from bot.research.team_study import HELPED, HURT, TOGETHER, format_team_study, run_team_study
from bot.runner import backtest, build_team
from bot.strategies import STRATEGIES, FundRotation, PanicDip, Signal, YearlyTrend, build_strategy
from tests.helpers import make_bars, make_settings
from tests.test_paper import expected_fills, fills_in, run_paper, state_of, upto

B, S, H = Signal.BUY, Signal.SELL, Signal.HOLD
NEW = {"yearly_trend": {"lookback_days": 40}, "fund_rotation": {"hold": 1, "short_days": 10, "long_days": 25},
       "panic_dip": {"threshold": 0.3}}


def market(days=400, funds=3):
    names = ["AAA", "BBB", "CCC", "DDD"][:funds]
    return {n: make_synthetic_bars(days, seed=20 + i) for i, n in enumerate(names)}


# ── yearly trend ─────────────────────────────────────────────
def test_yearly_trend_only_changes_its_mind_on_the_first_trading_day_of_a_month():
    rng = np.random.default_rng(0)
    bars = make_bars(list(100 * np.cumprod(1 + rng.normal(0, 0.03, 400))))
    s = YearlyTrend(lookback_days=30)
    closes, months = bars["close"].to_numpy(), bars.index.month
    expected, flips = H, 0
    for i in range(1, len(bars)):
        if months[i] != months[i - 1] and i >= 30:
            new = B if closes[i] > closes[i - 30] else S
            flips, expected = flips + (expected is not H and new is not expected), new
        if i + 1 >= s.warmup:
            assert s.generate_signal(bars.iloc[: i + 1]) is expected, bars.index[i]
    assert flips >= 3


def test_yearly_trend_waits_for_enough_history():
    s = YearlyTrend()
    assert s.warmup == 276
    rising = make_bars(list(np.linspace(100, 200, 276)))
    assert s.generate_signal(rising.iloc[:275]) is H and s.generate_signal(rising) is B
    assert s.generate_signal(make_bars(list(np.linspace(200, 100, 276)))) is S


# ── fund rotation ────────────────────────────────────────────
def growing(daily, days=60, **kw):
    return make_bars(list(100 * (1 + daily) ** np.arange(days)), **kw)


def test_rotation_owns_the_strongest_funds_that_are_going_up():
    funds = {"slow": growing(0.001), "fast": growing(0.004), "falling": growing(-0.002), "mid": growing(0.002)}
    rotation = FundRotation(hold=2, short_days=10, long_days=25)
    assert rotation.generate_signals(funds, list(funds)) == {"slow": S, "fast": B, "falling": S, "mid": B}
    # Third best, but going down: cash is better.
    assert FundRotation(4, 10, 25).generate_signals(funds, list(funds))["falling"] is S


def test_rotation_ranks_by_the_average_of_both_returns():
    base = [100.0] * 60
    recent, older = base.copy(), base.copy()
    recent[-10:] = [110.0] * 10                    # +10% on both lists
    older[-20:] = [112.0] * 20                     # +12% on the long list, 0% on the short one
    # 2024-03-22 is a Friday, so the ranking uses the close of Wednesday the 20th.
    funds = {"recent": make_bars(recent), "older": make_bars(older)}
    assert FundRotation(1, 10, 25).generate_signals(funds, list(funds)) == {"recent": B, "older": S}


def test_rotation_only_reranks_from_wednesday_and_copes_with_holidays():
    def ranking_day(dates):
        return FundRotation._ranking_day({"A": pd.DataFrame(index=pd.DatetimeIndex(dates))})
    week = pd.bdate_range("2024-01-01", "2024-01-19")
    assert ranking_day(week[week <= "2024-01-16"]) == pd.Timestamp("2024-01-10")     # Tuesday: last week's list
    assert ranking_day(week[week <= "2024-01-17"]) == pd.Timestamp("2024-01-17")
    assert ranking_day(week) == pd.Timestamp("2024-01-17")                           # Friday: this week's
    assert ranking_day(week.drop("2024-01-17")) == pd.Timestamp("2024-01-18")        # Wednesday was a holiday
    assert ranking_day(week.drop(["2024-01-15", "2024-01-16", "2024-01-17"])) == pd.Timestamp("2024-01-18")


def test_rotation_leaves_out_funds_that_are_too_new():
    funds = {"new": growing(0.01, 20, start="2024-02-26"), "old": growing(0.001)}
    assert FundRotation(1, 10, 25).generate_signals(funds, list(funds)) == {"new": H, "old": B}


def test_rotation_really_switches_and_respects_the_number_to_hold():
    result = backtest(make_settings(max_position_pct=0.3), market(funds=4), "fund_rotation",
                      {"hold": 2, "short_days": 10, "long_days": 25})
    held, traded = set(), set()
    for f in result.fills:
        (held.add if f.side.value == "buy" else held.discard)(f.symbol)
        traded.add(f.symbol)
        assert len(held) <= 2
    assert len(traded) == 4


def test_rsi_helper_is_refused_when_funds_are_compared():
    with pytest.raises(ValueError, match="one fund at a time"):
        build_strategy("fund_rotation", {"rsi_mode": "confirm"})


# ── panic dip ────────────────────────────────────────────────
def test_panic_dip_by_hand():
    bars = make_bars([100.0] * 4)
    bars["high"], bars["low"] = 110.0, 100.0
    bars["close"] = [100.9, 101.0, 109.0, 100.0]             # 9%, exactly 10%, 90% and 0% of the range
    bars.loc[bars.index[3], ["high", "low"]] = 100.0         # never moved all day
    assert [PanicDip().generate_signal(bars.iloc[: i + 1]) for i in range(4)] == [B, S, S, S]


def test_panic_dip_buys_and_sells_at_the_next_opens():
    bars = make_bars([100, 100, 100, 100], opens=[100, 98, 103, 104])
    bars["high"], bars["low"] = 110.0, 90.0
    bars.loc[bars.index[0], "low"] = 99.9                    # the first day closes at its low
    s = make_settings()
    s.broker.slippage_bps = 0
    fills = backtest(s, {"A": bars}, "panic_dip").fills
    assert [(f.side.value, f.price) for f in fills] == [("buy", 98), ("sell", 103)]


# ── all three ────────────────────────────────────────────────
@pytest.mark.parametrize("name, bad", [("yearly_trend", {"lookback_days": 5}), ("fund_rotation", {"hold": 0}),
                                       ("fund_rotation", {"short_days": 125}), ("panic_dip", {"threshold": 1}),
                                       ("panic_dip", {"treshold": 0.1})])
def test_bad_settings_are_refused(name, bad):
    with pytest.raises(ValueError):
        build_strategy(name, bad)


@pytest.mark.parametrize("name", NEW)
def test_cannot_see_the_future(name):
    bars, cut, rng = market(), 300, np.random.default_rng(3)
    changed = {}
    for s, df in bars.items():                               # every fund gets a different future
        df = df.copy()
        df.iloc[cut + 1:, :4] = df.iloc[cut + 1:, :4].mul(rng.uniform(0.5, 2, len(df) - cut - 1), axis=0)
        changed[s] = df
    a, b = (backtest(make_settings(max_position_pct=0.33), x, name, NEW[name]) for x in (bars, changed))
    day = bars["AAA"].index[cut]
    before = [f for f in a.fills if f.timestamp <= day]
    assert before and before == [f for f in b.fills if f.timestamp <= day]
    pd.testing.assert_series_equal(a.equity_curve[:day], b.equity_curve[:day])


@pytest.mark.parametrize("name", NEW)
def test_paper_trading_matches_the_backtest(tmp_path, name):
    bars, s = market(260), make_settings(tmp_path, max_position_pct=0.33, stop_loss_pct=0.05)
    s.strategy.name, s.strategy.params = name, NEW[name]
    _, expected = expected_fills(s, bars, 80)
    for i in range(81, 261, 7):
        run_paper(s, upto(bars, i))
    run_paper(s, bars)
    assert expected and fills_in(state_of(s)) == expected


# ── the team ─────────────────────────────────────────────────
def test_new_strategies_do_not_join_the_team_by_themselves():
    """A paper account's memory only fits the exact team it was made with, so this text must not change."""
    s = make_settings()
    s.strategy.name, s.strategy.params = "team", {}
    team = build_team(s)
    assert tuple(team.members) == DEFAULT_TEAM and set(STRATEGIES) - set(DEFAULT_TEAM) == set(NEW)
    assert repr(team) == (
        "Team(SMACrossover(fast_window=20, slow_window=50), RSIReversion(period=14, oversold=30.0, exit_level=55.0), "
        "Breakout(entry_days=55, exit_days=20), BollingerReversion(window=20, width=2.0), Trend200(window=200), "
        "LearningConfig(mode='trial', coach_halflife_days=None, coach_by_fund=False, scorer=None, risk_memory='fund', "
        "volatility_sizing=True, min_trades=100, study_every_days=21, trial_days=252, min_trade_pct=0.005, "
        "practice_days=1260))")


def test_the_team_can_be_chosen_in_the_settings(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("symbols: [A]\nstrategy: {name: team, team: [breakout, fund_rotation]}\n")
    assert list(build_team(load_settings(path)).members) == ["breakout", "fund_rotation"]
    for bad in ("[]", "breakout", "[breakout, breakout]"):
        path.write_text(f"symbols: [A]\nstrategy: {{name: team, team: {bad}}}\n")
        with pytest.raises(ValueError, match="strategy.team"):
            load_settings(path)
    path.write_text("symbols: [A]\nstrategy: {name: team, team: [magic]}\n")
    with pytest.raises(ValueError, match="magic"):
        build_team(load_settings(path))


def test_team_study_only_examines_what_survived_the_practice():
    practice, exam = market(700), {f"X{i}": make_synthetic_bars(700, seed=40 + i) for i in range(3)}
    s = make_settings(stop_loss_pct=0.08)
    study = run_team_study(s, practice, exam)
    better = {n for n in NEW if sharpe_of(study.practice[n]) > sharpe_of(study.practice_team)}
    assert set(study.exam) - {TOGETHER} == better
    assert {n for n, v in study.verdicts.items() if v == HURT} == set(NEW) - better
    for n, r in study.exam.items():
        low, _ = study.gap_ranges[n]
        gap = sharpe_of(r) - sharpe_of(study.exam_team)
        assert study.verdicts[n] == (FADED if gap <= 0 else HELPED if low > 0 else MAYBE)
    assert s.strategy.team == list(DEFAULT_TEAM)                                      # nothing was switched on
    everyone = [study.practice_team, *study.practice.values()]
    assert len({(r.equity_curve.index[0], len(r.equity_curve)) for r in everyone}) == 1   # same days for all
    assert "Verdicts" in format_team_study(study)
    with pytest.raises(ValueError, match="must be new"):
        run_team_study(s, practice, practice)
