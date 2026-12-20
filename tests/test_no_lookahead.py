"""The most important test in the repo.

If the bot could see the future, a backtest would look amazing and then
fail with real money. We prove it can't: scramble every price AFTER day k
and check that everything the bot did up to day k is identical.
"""

import numpy as np

from bot.backtest import BacktestEngine
from bot.broker import PaperBroker
from bot.config import RiskConfig
from bot.data.synthetic import make_synthetic_bars
from bot.risk import RiskManager
from bot.strategies import SMACrossover


def run(bars):
    engine = BacktestEngine(
        SMACrossover(10, 30),
        PaperBroker(10_000, commission_per_trade=1.0, slippage_bps=5),
        RiskManager(RiskConfig(max_position_pct=0.9, stop_loss_pct=0.05, max_drawdown_halt_pct=0.5)),
        symbol="DEMO",
        slippage_bps=5,
    )
    return engine.run(bars)


def test_future_prices_do_not_change_past_decisions():
    bars = make_synthetic_bars(n_days=600, seed=7)
    k = 400

    scrambled = bars.copy()
    rng = np.random.default_rng(0)
    factor = rng.uniform(0.5, 2.0, len(bars) - k - 1)
    for col in ["open", "high", "low", "close"]:
        scrambled.iloc[k + 1:, scrambled.columns.get_loc(col)] *= factor

    a, b = run(bars), run(scrambled)

    # Equity through day k must match exactly.
    np.testing.assert_allclose(a.equity_curve.iloc[: k + 1], b.equity_curve.iloc[: k + 1])
    # Every fill through day k must match exactly.
    cutoff = bars.index[k]
    assert [f for f in a.fills if f.timestamp <= cutoff] == [f for f in b.fills if f.timestamp <= cutoff]
    # Sanity: the bot actually traded, so this test isn't trivially passing.
    assert any(f.timestamp <= cutoff for f in a.fills)


def test_backtest_runs_end_to_end():
    result = run(make_synthetic_bars(n_days=500, seed=3))
    assert len(result.equity_curve) == 500
    assert result.equity_curve.iloc[0] == 10_000
    assert (result.equity_curve > 0).all()
    assert "sharpe" in result.metrics
