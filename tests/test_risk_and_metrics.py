import pandas as pd
import pytest

from bot.backtest import max_drawdown
from bot.config import RiskConfig, load_settings
from bot.risk import RiskManager


def test_position_sizing_respects_max_pct_and_cash():
    r = RiskManager(RiskConfig(max_position_pct=0.5))
    assert r.size_buy(equity=10_000, cash=10_000, est_price=100) == 50
    assert r.size_buy(equity=10_000, cash=1_000, est_price=100) == 10   # cash is the limit
    assert r.size_buy(equity=10_000, cash=10_000, est_price=0) == 0


def test_stop_loss():
    r = RiskManager(RiskConfig(stop_loss_pct=0.10))
    assert not r.stop_loss_hit(avg_price=100, current_price=91)
    assert r.stop_loss_hit(avg_price=100, current_price=90)
    assert not RiskManager(RiskConfig(stop_loss_pct=None)).stop_loss_hit(100, 1)


def test_drawdown_halt_triggers_and_stays_on():
    r = RiskManager(RiskConfig(max_drawdown_halt_pct=0.20))
    assert not r.update(10_000)
    assert not r.update(12_000)          # new peak
    assert not r.update(9_700)           # 19.2% down
    assert r.update(9_600)               # 20% down -> halt
    assert r.update(20_000)              # stays halted


def test_max_drawdown():
    equity = pd.Series([100, 120, 90, 130, 65, 70])
    assert max_drawdown(equity) == pytest.approx(0.5)   # 130 -> 65


def test_config_rejects_percent_typo(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("symbols: [X]\nrisk:\n  stop_loss_pct: 8\n")
    with pytest.raises(ValueError, match="fraction"):
        load_settings(cfg)


def test_default_config_loads():
    s = load_settings("config/settings.yaml")
    assert s.symbols and s.strategy.name == "sma_crossover"
