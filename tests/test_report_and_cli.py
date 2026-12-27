import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

import main
from bot.backtest import compute_metrics
from bot.data.download import tidy_download
from bot.report import build_html
from bot.report.html import monthly_returns
from bot.runner import backtest
from bot.data.synthetic import make_synthetic_bars
from tests.helpers import make_settings


@pytest.fixture
def config(tmp_path):
    raw = yaml.safe_load(open("config/settings.yaml", encoding="utf-8"))
    raw["results_dir"] = str(tmp_path / "results")
    raw["paper"]["state_file"] = str(tmp_path / "state.json")
    raw["logging"]["file"] = None
    raw["sweep"]["sma_crossover"] = {"fast_window": [10, 20], "slow_window": [50]}
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.dump(raw))
    return str(path)


@pytest.mark.parametrize("command, expected", [
    (["backtest"], "report.html"), (["backtest", "--symbol", "DEMO", "--strategy", "rsi_reversion"], "rsi_reversion"),
    (["compare"], "buy & hold"), (["sweep", "--symbol", "DEMO"], "LIKELY LUCK"),
    (["walkforward", "--symbol", "DEMO"], "Unseen data"), (["rsistudy", "--symbol", "DEMO"], "verdict"), (["backtest", "--strategy", "team"], "What it has learned"), (["paper", "--replay-from", "2023-06-01"], "fake money"),
    (["teamstudy"], "Verdicts"), (["backtest", "--strategy", "fund_rotation"], "fund_rotation"),
])
def test_every_command_works(config, capsys, command, expected):
    assert main.main([*command, "--config", config]) == 0
    assert expected in capsys.readouterr().out


def test_mistakes_give_a_message_not_a_crash(config, capsys):
    assert main.main(["backtest", "--config", config, "--symbol", "NOPE"]) == 1
    assert "No data file" in capsys.readouterr().err
    assert main.main(["paper", "--config", config, "--update"]) == 1


def test_new_statistics_by_hand():
    equity = pd.Series([100, 110, 99, 108.9], index=pd.bdate_range("2024-01-01", periods=4))
    m = compute_metrics(equity, [])
    returns = np.array([0.10, -0.10, 0.10])
    assert m["sortino"] == pytest.approx(returns.mean() / np.sqrt(0.01 / 3) * np.sqrt(252))
    assert m["max_drawdown"] == pytest.approx(0.10)
    assert m["calmar"] == pytest.approx(m["cagr"] / 0.10)


def test_monthly_returns_multiply_to_the_total():
    r = backtest(make_settings(), {"AAA": make_synthetic_bars(400)})
    table = monthly_returns(r.equity_curve)
    assert np.nanprod(1 + table.to_numpy()) == pytest.approx(r.equity_curve.iloc[-1] / r.equity_curve.iloc[0])


def test_report_is_complete_and_works_offline():
    r = backtest(make_settings(), {"<AAA>": make_synthetic_bars(300)})
    page = build_html(r, fake_data=True)
    assert "@@" not in page and "http" not in page and "<AAA>" not in page
    data = json.loads(re.search(r"const D=(\{.*?\}),W=", page).group(1))
    assert len(data["dates"]) == len(data["bot"]) == len(data["hold"]) == 300
    assert "randomly generated" in page


def test_yahoo_format_is_understood():
    """Newer yfinance returns two-level columns; dividends can also leave tiny rounding errors."""
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["SPY"]], names=["Price", "Ticker"])
    raw = pd.DataFrame([[10.0, 9.99999, 9, 9.5, 100], [11, 12, 10, 10.5, 200]], index=idx, columns=cols)
    df = tidy_download(raw, "SPY")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df["high"].iloc[0] == 10.0 and df.index.name == "date"
