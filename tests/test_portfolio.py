import itertools

import numpy as np
import pandas as pd
import pytest

from bot.backtest import BacktestEngine
from bot.broker import Order, PaperBroker, Side
from bot.config import RiskConfig
from bot.data import load_bars
from bot.data.synthetic import make_synthetic_bars
from bot.risk import RiskManager
from bot.strategies import Signal, SMACrossover, Strategy, build_strategy
from tests.helpers import make_bars, make_settings

ALL_RULES = dict(max_position_pct=0.5, max_open_positions=2, risk_per_trade_pct=0.02, stop_loss_pct=0.05,
                 trailing_stop_pct=0.06, trailing_start_pct=0.02, take_profit_pct=0.12, cooldown_days=3,
                 stop_guard_count=2, stop_guard_window_days=30, stop_guard_pause_days=5, max_drawdown_halt_pct=0.4)


def market(n=3, days=400, seed=0):
    return {f"S{i}": make_synthetic_bars(days, seed=seed * 100 + i) for i in range(n)}


def run(bars, strategy="sma_crossover", rules=None, cash=10_000, commission=1.0, slippage=5, **options):
    params = {"sma_crossover": {"fast_window": 5, "slow_window": 15}, "rsi_reversion": {"period": 7, "oversold": 35}}
    engine = BacktestEngine(build_strategy(strategy, params[strategy]), PaperBroker(cash, commission, slippage),
                            RiskManager(RiskConfig(**(rules or ALL_RULES))), list(bars), slippage)
    return engine.run(bars, **options), engine


class AlwaysBuy(Strategy):
    name = "always_buy"
    warmup = 1

    def generate_signal(self, history):
        return Signal.BUY


def test_same_result_as_the_first_version_of_the_bot():
    """Rebuilding the engine must not change what one symbol with the old settings does."""
    broker = PaperBroker(10_000, 0, 5)
    risk = RiskManager(RiskConfig(max_position_pct=0.95, stop_loss_pct=0.08, max_drawdown_halt_pct=0.25))
    result = BacktestEngine(SMACrossover(20, 50), broker, risk, "DEMO", 5).run(load_bars("DEMO", "data/sample"))
    assert result.metrics["end_equity"] == pytest.approx(8331.45, abs=0.01)
    assert len(result.closed_trades) == 14


@pytest.mark.parametrize("strategy, seed", list(itertools.product(["sma_crossover", "rsi_reversion"], range(12))))
def test_money_always_adds_up(strategy, seed):
    """Random markets and random rules: cash never goes negative and no dollar appears from nowhere."""
    rng = np.random.default_rng(seed)
    rules = {k: v for k, v in ALL_RULES.items() if k == "max_position_pct" or rng.random() < 0.6}
    rules["max_position_pct"] = float(rng.uniform(0.2, 1.0))
    result, engine = run(market(4, seed=seed), strategy, rules, commission=float(rng.uniform(0, 5)),
                         slippage=float(rng.uniform(0, 50)))
    cash, shares = 10_000.0, {}
    for f in result.fills:
        sign = 1 if f.side is Side.BUY else -1
        cash -= sign * f.qty * f.price + f.commission
        shares[f.symbol] = shares.get(f.symbol, 0) + sign * f.qty
        assert cash >= -1e-6, "spent money it didn't have"
        assert shares[f.symbol] >= 0, "sold shares it didn't own"
    assert cash == pytest.approx(engine.broker.cash)
    assert {s: q for s, q in shares.items() if q} == result.open_positions
    unrealized = sum(p.qty * (engine.broker._last_price[s] - p.avg_price) for s, p in engine.broker.positions.items())
    assert result.equity_curve.iloc[-1] == pytest.approx(
        10_000 + sum(t.pnl for t in result.closed_trades) + unrealized)
    limit = rules.get("max_open_positions")
    if limit:
        held = set()
        for f in result.fills:
            (held.add if f.side is Side.BUY else held.discard)(f.symbol)
            assert len(held) <= limit


@pytest.mark.parametrize("strategy", ["sma_crossover", "rsi_reversion"])
@pytest.mark.parametrize("cut", [120, 250, 380])
def test_portfolio_cannot_see_the_future(strategy, cut):
    bars, rng = market(), np.random.default_rng(1)
    changed = {}
    for s, df in bars.items():
        df = df.copy()
        df.iloc[cut + 1:, :4] = df.iloc[cut + 1:, :4].mul(rng.uniform(0.5, 2, len(df) - cut - 1), axis=0)
        changed[s] = df
    (a, _), (b, _) = run(bars, strategy), run(changed, strategy)
    day = a.equity_curve.index[cut]
    before = [f for f in a.fills if f.timestamp <= day]
    assert before and before == [f for f in b.fills if f.timestamp <= day]
    pd.testing.assert_series_equal(a.equity_curve[:day], b.equity_curve[:day])


def test_trader_refuses_future_bars():
    _, engine = run(market())
    bars = market()
    with pytest.raises(ValueError, match="future"):
        engine.trader.run_day(bars["S0"].index[50], bars)


def test_cash_is_not_promised_twice():
    bars = {s: make_bars([100.0] * 5) for s in "ABC"}
    engine = BacktestEngine(AlwaysBuy(), PaperBroker(1_000), RiskManager(RiskConfig(max_position_pct=0.6)), list("ABC"))
    result = engine.run(bars)
    assert [(f.symbol, f.qty) for f in result.fills] == [("A", 6), ("B", 4)]


def test_symbols_with_different_calendars():
    bars = market(2, days=200)
    bars["S1"] = bars["S1"].drop(bars["S1"].index[[50, 51, 120]]).iloc[30:]     # late listing, trading halts
    result, _ = run(bars)
    assert len(result.equity_curve) == 200
    own_days = set(bars["S1"].index)
    assert all(f.timestamp in own_days for f in result.fills if f.symbol == "S1")


def test_halt_sells_everything_and_never_buys_again():
    closes = [100.0] * 5 + [70.0] * 3 + [100.0] * 20
    engine = BacktestEngine(AlwaysBuy(), PaperBroker(1_000),
                            RiskManager(RiskConfig(max_position_pct=1.0, stop_loss_pct=None, max_drawdown_halt_pct=0.2)), "A")
    result = engine.run(make_bars(closes))
    assert result.halted and result.open_positions == {}
    assert [f.side for f in result.fills] == [Side.BUY, Side.SELL]


def test_warmup_bars_are_not_traded_and_test_can_end_in_cash():
    bars = market()
    start = bars["S0"].index[200]
    result, engine = run(bars, trade_start=start, close_at_end=True)
    assert result.equity_curve.index[0] == start and result.equity_curve.iloc[0] == 10_000
    assert all(f.timestamp > start for f in result.fills)
    assert result.open_positions == {}
    assert result.equity_curve.iloc[-1] == pytest.approx(engine.broker.cash)


def test_sells_fill_before_buys():
    b = PaperBroker(1_000)
    t = pd.bdate_range("2024-01-01", periods=2)
    b.submit_order(Order("A", Side.BUY, 10))
    b.on_day(t[0], {"A": {"open": 100, "close": 100}})
    b.submit_order(Order("B", Side.BUY, 10))
    b.submit_order(Order("A", Side.SELL, 10))
    fills = b.on_day(t[1], {s: {"open": 100, "close": 100} for s in "AB"})
    assert [(f.symbol, f.qty) for f in fills] == [("A", 10), ("B", 10)]


def test_orders_sent_never_add_up_to_more_than_the_cash():
    """Checked on the orders themselves: a real broker might fill an oversized one on borrowed money."""
    broker = PaperBroker(1_000)
    sent = []
    original = broker.submit_order
    broker.submit_order = lambda order: (sent.append(order), original(order))
    bars = {s: make_bars([100.0] * 3) for s in "ABC"}
    BacktestEngine(AlwaysBuy(), broker, RiskManager(RiskConfig(max_position_pct=0.6)), list("ABC")).run(bars)
    assert [(o.symbol, o.qty) for o in sent[:2]] == [("A", 6), ("B", 4)]
    assert all(o.symbol != "C" for o in sent)
