import json

import numpy as np
import pandas as pd
import pytest

from bot.broker import AlpacaPaperBroker, Order, PaperBroker, Side
from bot.config import LearningConfig, load_settings
from bot.data.synthetic import make_synthetic_bars
from bot.learning import Coach, RiskMemory, TeamTrader, TradeScorer
from bot.research.learning_study import CANDIDATES, HELPED, run_learning_study, run_team, verdict
from bot.research.rsi_study import FADED, MAYBE
from bot.risk import RiskManager
from bot.runner import backtest, build_trader
from tests.fake_alpaca import FakeAlpaca
from tests.helpers import make_settings
from tests.test_paper import fills_in, run_paper, state_of, upto

EVERYTHING = dict(coach_halflife_days=60, scorer="skip", risk_memory="both", volatility_sizing=True, min_trades=30)


def market(days=500, funds=3):
    return {f"F{i}": make_synthetic_bars(days, seed=70 + i) for i in range(funds)}


def settings(tmp_path=None, **learning):
    s = make_settings(tmp_path, max_position_pct=1.0, stop_loss_pct=0.08)
    s.strategy.name, s.strategy.params = "team", {}
    s.learning = LearningConfig(**{"trial_days": 80, "practice_days": 0, **learning})
    return s


def walk(s, bars, start, stop):
    broker = PaperBroker(s.broker.starting_cash, 0, s.broker.slippage_bps)
    trader = build_trader(s, broker, RiskManager(s.risk), list(bars), 0)
    dates = next(iter(bars.values())).index
    for ts in dates[start:stop]:
        trader.run_day(ts, {k: df.loc[:ts] for k, df in bars.items()})
    return trader


# ── it can't peek ────────────────────────────────────────────
@pytest.mark.parametrize("mode", ["on", "trial"])
def test_everything_it_knows_is_unchanged_when_the_future_changes(mode):
    """The strongest check: scramble tomorrow onward, and its whole memory today must be identical."""
    bars, cut = market(700), 620
    noise = np.random.default_rng(1).uniform(0.5, 2, 700 - cut)
    changed = {}
    for k, df in bars.items():
        df = df.copy()
        df.iloc[cut:, :4] = df.iloc[cut:, :4].mul(noise, axis=0)
        changed[k] = df
    a, b = (walk(settings(mode=mode, **EVERYTHING), x, 210, cut) for x in (bars, changed))
    assert a.finished_trades > 30 and a.scorer.model is not None
    assert json.dumps(a.to_dict()) == json.dumps(b.to_dict())
    pd.testing.assert_series_equal(*(backtest(settings(mode=mode, **EVERYTHING), x, trade_start=bars["F0"].index[210])
                                     .equity_curve.iloc[: cut - 210] for x in (bars, changed)))


def test_it_learns_only_from_finished_trades():
    trader = walk(settings(mode="on", **EVERYTHING), market(), 210, 500)
    assert len(trader.scorer.results) == trader.finished_trades
    held = {f"{n}|{s}" for n, t in trader.scouts.items() for s in t.broker.open_symbols()}
    waiting = {f"{n}|{s}" for n, t in trader.scouts.items() for s in trader.symbols if t.broker.pending_order(s)}
    assert set(trader.open_trades) <= held | waiting          # unfinished trades wait here, unlearned


# ── it really does learn when there is something to learn ────
def test_risk_memory_finds_the_wild_fund():
    m, rng = RiskMemory("fund"), np.random.default_rng(0)
    for _ in range(80):
        m.learn("trend", "CALM", rng.normal(0, 0.01))
        m.learn("trend", "WILD", rng.normal(0, 0.04))
    assert m.wildness("trend", "WILD") > 2 * m.wildness("trend", "CALM")
    assert m.size("trend", "WILD") < 1 < m.size("trend", "CALM")
    assert 0.5 <= m.size("trend", "WILD") and m.size("trend", "CALM") <= 2


def test_risk_memory_ignores_whether_trades_won():
    winners, losers = RiskMemory("fund"), RiskMemory("fund")
    for r in (0.02, 0.05, 0.01, 0.03):
        winners.learn("s", "A", r)
        losers.learn("s", "A", -r)
    assert winners.to_dict() == losers.to_dict()


def test_risk_memory_starts_neutral_and_forgets():
    m = RiskMemory("both")
    assert m.size("s", "NEW") == 1
    for _ in range(60):
        m.learn("s", "A", 0.05)
        m.learn("s", "B", 0.01)
    wild = m.wildness("s", "A")
    for _ in range(200):
        m.learn("s", "A", 0.01)
        m.learn("s", "B", 0.01)
    assert m.wildness("s", "A") < wild * 0.8


def test_coach_shifts_money_slowly_to_a_real_winner():
    c, rng, shares = Coach(["good", "bad"], 252), np.random.default_rng(0), []
    for _ in range(750):
        c.learn({"good": rng.normal(0.001, 0.01), "bad": rng.normal(-0.001, 0.01)})
        shares.append(c.multipliers()["good"])
    assert abs(shares[5] - 1) < 0.35 and shares[-1] > 1.5
    assert sum(c.multipliers().values()) == pytest.approx(2)


def test_scorer_learns_a_planted_pattern_but_not_noise():
    rng = np.random.default_rng(0)
    for planted in (True, False):
        s = TradeScorer({"a": "trend", "b": "dip"})
        for _ in range(600):
            values = rng.normal(0, 1, 6).tolist()
            result = (0.8 * values[2] if planted else 0) + rng.normal(0, 1)
            s.learn("a", s.describe("a", values), 1.0, result)
        assert s.expected(s.describe("a", [0] * 6)) is None    # nothing studied yet
        s.study()
        gap = s.expected(s.describe("a", [0, 0, 2, 0, 0, 0])) - s.expected(s.describe("a", [0, 0, -2, 0, 0, 0]))
        assert gap > 1.5 if planted else abs(gap) < 0.5


# ── who is in charge ─────────────────────────────────────────
def test_modes_put_the_right_player_in_charge():
    bars = market()
    none, on = (run_team(settings(), bars, mode=m, risk_memory="fund", volatility_sizing=True) for m in ("none", "on"))
    assert none.trader.plain.get_equity() == pytest.approx(none.equity_curve.iloc[-1])
    assert on.trader.learner.get_equity() == pytest.approx(on.equity_curve.iloc[-1])
    assert none.equity_curve.iloc[-1] != on.equity_curve.iloc[-1]


def test_trial_mode_only_lets_a_winning_learner_lead():
    trader = walk(settings(mode="trial"), market(), 210, 400)
    trader.finished_trades = 500
    up, flat = np.cumprod(1 + np.tile([0.004, -0.002], 41)), np.cumprod(1 + np.tile([0.004, -0.004], 41))
    trader.track = [[a, b] for a, b in zip(flat, up)]
    trader._decide_who_leads()
    assert trader.in_control
    trader.track = [[a, b] for a, b in zip(up, flat)]
    trader._decide_who_leads()
    assert not trader.in_control
    trader.track = [[a, b] for a, b in zip(flat, up)][:30]      # too short a record to judge
    trader._decide_who_leads()
    assert not trader.in_control


def test_never_borrows_or_oversells():
    for seed in range(4):
        bars = {f"F{i}": make_synthetic_bars(420, seed=seed * 9 + i) for i in range(3)}
        r = backtest(settings(mode="on", **EVERYTHING), bars, trade_start=bars["F0"].index[210])
        cash, shares = 10_000.0, {}
        for f in r.fills:
            sign = 1 if f.side is Side.BUY else -1
            cash -= sign * f.qty * f.price
            shares[f.symbol] = shares.get(f.symbol, 0) + sign * f.qty
            assert cash > -1e-6 and shares[f.symbol] >= 0
        assert r.fills


# ── daily paper trading ──────────────────────────────────────
def test_switching_the_bot_off_and_on_changes_nothing(tmp_path):
    bars = market(420)
    s = settings(tmp_path, mode="trial", **EVERYTHING)
    straight = walk(s, bars, 299, 420)
    for i in [300, 301, 302, 310, 311, 350, 380, 419, 420]:
        run_paper(s, upto(bars, i))
    state = state_of(s)
    assert state["memory"]["team"] == json.loads(json.dumps(straight.to_dict()))
    assert fills_in(state) == [(str(f.timestamp.date()), f.symbol, f.side.value, f.qty, round(f.price, 6))
                               for f in straight.broker.fills]


def test_first_run_practices_on_the_past_without_trading_it(tmp_path):
    bars, s = market(420), settings(tmp_path, practice_days=150)
    update = run_paper(s, bars)
    team = state_of(s)["memory"]["team"]
    assert update.days == [bars["F0"].index[-1]] and update.equity == 10_000
    assert team["day"] == 151 and team["finished_trades"] > 10
    assert any("finished trades" in line.lower() for line in update.lessons)


def test_changing_the_team_makes_it_relearn_but_keeps_the_account(tmp_path):
    bars, s = market(420), settings(tmp_path, practice_days=100)
    for i in range(300, 330, 5):
        run_paper(s, upto(bars, i))
    before = state_of(s)
    s.learning.scorer = "tilt"
    run_paper(s, upto(bars, 331))
    after = state_of(s)
    assert after["memory"]["made_for"] != before["memory"]["made_for"]
    assert after["started"] == before["started"] and len(after["equity"]) == len(before["equity"]) + 6


def test_split_is_not_learned_as_a_wild_trade(tmp_path):
    bars, s = market(420), settings(tmp_path, mode="on")
    for i in range(300, 361, 10):
        run_paper(s, upto(bars, i))
    split = {k: df.copy() for k, df in bars.items()}
    split["F0"].iloc[:, :4] /= 2                                # 2-for-1 split rewrites the past
    old = state_of(s)["memory"]["team"]
    run_paper(s, upto(split, 361))
    new = state_of(s)["memory"]["team"]
    for name, equity in new["last_equity"].items():
        assert equity == pytest.approx(old["last_equity"][name], rel=0.05)


def test_alpaca_paper_mode_matches_the_simulated_account(tmp_path):
    bars, s = market(380), settings(tmp_path, mode="on")
    s.broker.slippage_bps = 0
    s.paper.broker = "alpaca_paper"
    server = FakeAlpaca(bars)
    straight = walk(s, bars, 299, 380)
    for i in range(299, 380):
        server.advance_to(bars["F0"].index[i])
        run_paper(s, upto(bars, i + 1), transport=server)
    mine = [(str(f.timestamp.date()), f.symbol, f.side.value, f.qty, round(f.price, 6)) for f in straight.broker.fills]
    assert len(mine) > 10 and fills_in(state_of(s)) == mine


def test_alpaca_mode_learns_from_days_it_missed_without_acting_on_them(tmp_path):
    bars, s = market(380), settings(tmp_path, mode="on")
    s.paper.broker = "alpaca_paper"
    server = FakeAlpaca(bars)
    server.advance_to(bars["F0"].index[299])
    run_paper(s, upto(bars, 300), transport=server)
    server.advance_to(bars["F0"].index[329])
    update = run_paper(s, upto(bars, 330), transport=server)
    assert len(update.days) == 1 and state_of(s)["memory"]["team"]["day"] == 31


# ── the study ────────────────────────────────────────────────
def test_the_exam_must_use_new_funds():
    bars = market(300, 2)
    with pytest.raises(ValueError, match="must be new"):
        run_learning_study(settings(), bars, {"F1": bars["F1"]})


def test_verdicts():
    assert verdict(0.1, 0.1, 0.01) == HELPED
    assert verdict(0.1, 0.1, -0.05) == MAYBE
    assert verdict(0.1, -0.1, -0.3) == FADED
    assert verdict(-0.1, 0.2, 0.1) == "Learning didn't help"


def test_candidate_list_is_the_one_in_the_write_up():
    assert len(CANDIDATES) == 12


@pytest.mark.parametrize("text", ["mode: always", "scorer: magic", "risk_memory: sector", "min_trades: 5"])
def test_bad_settings_are_refused(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text("symbols: [X]\nlearning: {" + text + "}")
    with pytest.raises(ValueError, match="learning"):
        load_settings(path)


def test_yaml_off_means_none(tmp_path):
    path = tmp_path / "ok.yaml"
    path.write_text("symbols: [X]\nlearning: {mode: off}")
    assert load_settings(path).learning.mode == "none"


def test_big_bets_are_scaled_back_instead_of_borrowing():
    trader = walk(settings(mode="on"), market(420), 210, 400)
    invested = sum(trader._targets()[0].values())
    assert invested > 0.1 and set(trader.open_trades)
    for size, expected in ((0.5, None), (2 / invested, 1.0)):
        for memo in trader.open_trades.values():
            memo["size"] = size
        total = sum(trader._targets()[1].values())
        assert total <= 1 + 1e-9
        if expected:
            assert total == pytest.approx(expected)          # wanted 200%, got exactly 100%


def test_a_cancelled_trim_sells_only_what_was_meant():
    """Selling 5 of 20 shares gets cancelled: tomorrow it must try 5 again, not all 20."""
    bars = market(300, 1)
    server, days = FakeAlpaca(bars), bars["F0"].index
    broker = AlpacaPaperBroker(["F0"], server)

    def evening(i):
        server.advance_to(days[i])
        broker.on_day(days[i], {"F0": bars["F0"].iloc[i]})

    evening(10)
    broker.submit_order(Order("F0", Side.BUY, 20))
    evening(11)
    broker.submit_order(Order("F0", Side.SELL, 5))
    server.cancel_next_open = True
    evening(12)
    assert broker.get_position("F0").qty == 20 and broker.has_pending("F0")
    evening(13)
    assert broker.get_position("F0").qty == 15 and not broker.has_pending("F0")


@pytest.mark.parametrize("limit", [1, 2, None])
def test_the_team_obeys_the_position_limit(limit):
    s, bars = settings(mode="trial"), market(420)
    s.risk.max_open_positions = limit
    broker = PaperBroker(10_000, 0, 5)
    trader = build_trader(s, broker, RiskManager(s.risk), list(bars), 0)
    most = 0
    for ts in bars["F0"].index[210:]:
        trader.run_day(ts, {k: df.loc[:ts] for k, df in bars.items()})
        most = max(most, len(broker.open_symbols()))
    assert most == (limit or 3)


def test_a_handled_day_missing_from_new_prices_stops_the_bot_untouched(tmp_path):
    bars, s = market(420), settings(tmp_path)
    run_paper(s, upto(bars, 400))
    before = state_of(s)
    gap = {k: df.drop(df.index[399]) for k, df in upto(bars, 402).items()}
    with pytest.raises(ValueError, match="missing"):
        run_paper(s, gap)
    assert state_of(s) == before
    assert len(run_paper(s, upto(bars, 402)).days) == 2          # it catches up once the day is back
