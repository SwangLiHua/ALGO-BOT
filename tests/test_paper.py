import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import bot.paper.session as session
from bot.broker import AlpacaPaperBroker, Order, PaperBroker, Side
from bot.broker.alpaca_paper import PAPER_URL
from bot.data.synthetic import make_synthetic_bars
from bot.paper import drop_unfinished_day, run_paper
from bot.runner import backtest
from tests.fake_alpaca import FakeAlpaca
from tests.helpers import make_bars, make_settings

RULES = dict(max_position_pct=0.5, stop_loss_pct=0.05, trailing_stop_pct=0.07, cooldown_days=3,
             stop_guard_count=2, max_drawdown_halt_pct=0.4)


def market(days=260):
    return {"AAA": make_synthetic_bars(days, seed=5), "BBB": make_synthetic_bars(days, seed=6)}


def upto(bars, i):
    return {s: df.iloc[:i] for s, df in bars.items()}


def state_of(settings):
    return json.loads(open(settings.paper.state_file).read())


def fills_in(state):
    return [(f["timestamp"][:10], f["symbol"], f["side"], f["qty"], round(f["price"], 6)) for f in state["broker"]["fills"]]


def expected_fills(settings, bars, start):
    result = backtest(settings, bars, trade_start=bars["AAA"].index[start])
    return result, [(str(f.timestamp.date()), f.symbol, f.side.value, f.qty, round(f.price, 6)) for f in result.fills]


# ── local mode ───────────────────────────────────────────────
def test_day_by_day_paper_trading_equals_the_backtest(tmp_path):
    bars, s = market(), make_settings(tmp_path, **RULES)
    result, expected = expected_fills(s, bars, 60)
    i, rng = 61, np.random.default_rng(0)
    while i <= 260:                                    # stop and restart after 1-5 days at a time
        run_paper(s, upto(bars, i))
        i = 260 if i < 260 and i + 5 > 260 else i + int(rng.integers(1, 6))
    state = state_of(s)
    assert len(expected) > 10 and fills_in(state) == expected
    assert [v for _, v in state["equity"]] == pytest.approx(result.equity_curve.tolist(), abs=1e-9)


def test_running_twice_changes_nothing(tmp_path):
    bars, s = market(), make_settings(tmp_path, **RULES)
    run_paper(s, bars, replay_from="2019-06-03")
    before = open(s.paper.state_file).read()
    assert run_paper(s, bars).days == []
    assert open(s.paper.state_file).read() == before


@pytest.mark.parametrize("crash_at", [3, 40, 111])
def test_crash_while_saving_never_loses_or_repeats_a_trade(tmp_path, monkeypatch, crash_at):
    bars, s = market(), make_settings(tmp_path, **RULES)
    _, expected = expected_fills(s, bars, 60)
    real, calls = os.replace, []

    def dies(a, b):
        calls.append(a)
        if len(calls) == crash_at:
            raise KeyboardInterrupt
        real(a, b)

    monkeypatch.setattr(session.os, "replace", dies)
    with pytest.raises(KeyboardInterrupt):
        run_paper(s, bars, replay_from=str(bars["AAA"].index[60].date()))
    run_paper(s, bars)
    assert fills_in(state_of(s)) == expected


def test_two_copies_cannot_run_together(tmp_path):
    s = make_settings(tmp_path)
    lock = tmp_path / "state.lock"
    lock.touch()
    with pytest.raises(ValueError, match="already running"):
        run_paper(s, market())
    os.utime(lock, (0, 0))                              # left behind by an old crash
    run_paper(s, market())
    assert not lock.exists()


def test_damaged_memory_is_reported_not_wiped(tmp_path):
    s = make_settings(tmp_path)
    (tmp_path / "state.json").write_text('{"version": 1, "mo')
    with pytest.raises(ValueError, match="damaged"):
        run_paper(s, market())
    assert (tmp_path / "state.json").read_text() == '{"version": 1, "mo'


def test_removing_a_symbol_you_hold_is_refused(tmp_path):
    bars, s = market(), make_settings(tmp_path)
    i = 61
    run_paper(s, upto(bars, i))
    while not state_of(s)["broker"]["positions"]:
        i += 1
        run_paper(s, upto(bars, i))
    held = state_of(s)["broker"]["positions"][0]["symbol"]
    with pytest.raises(ValueError, match="still holds"):
        run_paper(s, {k: v for k, v in bars.items() if k != held})


def test_waits_for_a_symbol_whose_prices_are_late(tmp_path):
    bars, s = market(), make_settings(tmp_path)
    late = {"AAA": bars["AAA"], "BBB": bars["BBB"].iloc[:-3]}
    assert run_paper(s, late).days == [bars["BBB"].index[-4]]
    assert len(run_paper(s, bars).days) == 3


@pytest.mark.parametrize("factor", [0.5, 0.997, 4.0])   # 2-for-1 split, dividend, reverse split
def test_split_or_dividend_is_not_mistaken_for_a_crash(factor):
    b = PaperBroker(10_000)
    t = pd.Timestamp("2024-01-02")
    b.submit_order(Order("A", Side.BUY, 40))
    b.on_day(t, {"A": {"open": 100, "close": 110}})
    b.submit_order(Order("A", Side.SELL, 40))
    value = b.get_equity()
    b.rescale("A", 110 * factor)
    pos = b.get_position("A")
    assert b.get_equity() == pytest.approx(value)
    assert 110 * factor / pos.avg_price == pytest.approx(1.10, abs=0.02)      # gain so far is unchanged
    b.on_day(t + pd.Timedelta(days=1), {"A": {"open": 110 * factor, "close": 110 * factor}})
    assert b.get_position("A") is None                                        # the waiting sale sold it all


def test_unfinished_day_is_ignored():
    bars = make_bars([10, 11, 12], start="2024-01-02")            # Tue, Wed, Thu
    assert len(drop_unfinished_day(bars, datetime(2024, 1, 4, 15, 59))) == 2
    assert len(drop_unfinished_day(bars, datetime(2024, 1, 4, 16, 15))) == 3
    assert len(drop_unfinished_day(bars, datetime(2024, 1, 5, 9, 0))) == 3


# ── Alpaca paper mode (against a pretend server) ─────────────
def alpaca_settings(tmp_path):
    s = make_settings(tmp_path, **RULES)
    s.paper.broker = "alpaca_paper"
    s.broker.slippage_bps = 0
    return s


def test_only_the_paper_server_can_ever_be_used():
    assert PAPER_URL == "https://paper-api.alpaca.markets"
    source = open("bot/broker/alpaca_paper.py").read()
    assert "https://api.alpaca.markets" not in source and source.count("https://") == 1


def test_missing_keys_are_explained(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    with pytest.raises(ValueError, match="APCA_API_KEY_ID"):
        AlpacaPaperBroker(["AAA"])


def test_alpaca_mode_makes_the_same_trades_as_the_backtest(tmp_path):
    bars, s = market(), alpaca_settings(tmp_path)
    server = FakeAlpaca(bars)
    _, expected = expected_fills(s, bars, 60)
    for i in range(60, 260):
        server.advance_to(bars["AAA"].index[i])
        run_paper(s, upto(bars, i + 1), transport=server)
        run_paper(s, upto(bars, i + 1), transport=server)          # an accidental second run
    assert len(expected) > 10 and fills_in(state_of(s)) == expected
    assert server.posts == len(server.orders)                       # nothing was ever sent twice


def test_connection_lost_after_sending_does_not_double_the_order(tmp_path):
    bars, s = market(), alpaca_settings(tmp_path)
    server = FakeAlpaca(bars)
    _, expected = expected_fills(s, bars, 60)
    crashes = 0
    for i in range(60, 260):
        server.advance_to(bars["AAA"].index[i])
        server.fail_after_post = True
        try:
            run_paper(s, upto(bars, i + 1), transport=server)
        except ConnectionError:
            crashes += 1
            run_paper(s, upto(bars, i + 1), transport=server)
    assert crashes > 10 and fills_in(state_of(s)) == expected


def test_a_cancelled_sale_is_sent_again(tmp_path):
    bars, s = market(), alpaca_settings(tmp_path)
    server = FakeAlpaca(bars)
    cancelled = None
    for i in range(60, 260):
        waiting = [o for o in server.orders.values() if o["status"] == "accepted" and o["side"] == "sell"]
        if waiting and cancelled is None:
            server.cancel_next_open, cancelled = True, waiting[0]["symbol"]
            server.advance_to(bars["AAA"].index[i])
            run_paper(s, upto(bars, i + 1), transport=server)
            assert any(o["status"] == "accepted" and o["side"] == "sell" and o["symbol"] == cancelled
                       for o in server.orders.values())
            return
        server.advance_to(bars["AAA"].index[i])
        run_paper(s, upto(bars, i + 1), transport=server)
    pytest.fail("no sale happened")


def test_refuses_to_trade_when_open_or_out_of_date(tmp_path):
    bars, s = market(), alpaca_settings(tmp_path)
    server = FakeAlpaca(bars)
    server.advance_to(bars["AAA"].index[100])
    with pytest.raises(ValueError, match="--update"):
        run_paper(s, upto(bars, 100), transport=server)
    server.is_open = True
    with pytest.raises(ValueError, match="market is open"):
        run_paper(s, upto(bars, 101), transport=server)
    assert server.posts == 0


def test_leaves_your_other_holdings_alone(tmp_path):
    bars, s = market(), alpaca_settings(tmp_path)
    server = FakeAlpaca({**bars, "MINE": bars["AAA"]})
    server.shares["MINE"], server.cost["MINE"] = 5, 1.0
    for i in range(60, 200):
        server.advance_to(bars["AAA"].index[i])
        run_paper(s, upto(bars, i + 1), transport=server)
    assert server.shares["MINE"] == 5 and server.posts > 0


def test_risk_rules_are_remembered_between_runs(tmp_path):
    """Cooldown and stop guard last many days, so they must survive the bot being switched off."""
    bars = market()
    rules = dict(max_position_pct=0.5, stop_loss_pct=0.02, cooldown_days=40, stop_guard_count=1,
                 stop_guard_pause_days=40, max_drawdown_halt_pct=0.05)
    s = make_settings(tmp_path, **rules)
    _, expected = expected_fills(s, bars, 60)
    for i in range(61, 261):
        run_paper(s, upto(bars, i))
    state = state_of(s)
    assert fills_in(state) == expected
    assert state["risk"]["day"] == 200 and state["risk"]["last_exit_day"]
