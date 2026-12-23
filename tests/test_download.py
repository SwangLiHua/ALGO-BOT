"""Downloading prices, with a stand-in for Yahoo so the tests need no internet."""

import sys
import types

import pandas as pd
import pytest

import main
from bot.data import load_bars
from bot.data.download import download
from tests.helpers import make_bars

HISTORY = make_bars([100.0 + i % 7 for i in range(4500)], start="2007-02-07")


@pytest.fixture
def yahoo(monkeypatch):
    """Records what was asked for; `oldest` pretends Yahoo has nothing before that day."""
    fake = types.SimpleNamespace(asked=[], oldest="2000-01-01", blank=None, ticks=78)

    def fetch(symbol, start, end=None, interval="1d", **_):
        if interval == "5m":
            times = pd.date_range(f"{start} 14:30", periods=fake.ticks, freq="5min", tz="UTC")
            price = pd.Series([50.0 + i / 100 for i in range(fake.ticks)], index=times)
            return pd.DataFrame({"Open": price, "High": price + 1, "Low": price - 1, "Close": price, "Volume": 10.0})
        fake.asked.append(start)
        if fake.blank is not None:
            table = HISTORY.rename(columns=str.title).assign(Dividends=0.0)
            table.loc[fake.blank, ["Open", "High", "Low", "Close", "Volume"]] = float("nan")
            table.loc[table.index[-1], "Dividends"] = fake.dividend
            return table
        return HISTORY.loc[max(pd.Timestamp(start), pd.Timestamp(fake.oldest)):].rename(columns=str.title)

    fake.download = fetch
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    monkeypatch.setattr("bot.data.download._use_query1", lambda: None)
    return fake


def test_update_keeps_the_older_history(tmp_path, yahoo):
    download(["SPY"], tmp_path, "2007-02-07")
    download(["SPY"], tmp_path, "2015-01-01", keep_history=True)
    assert yahoo.asked == ["2007-02-07", "2007-02-07"]
    assert load_bars("SPY", tmp_path).index[0] == HISTORY.index[0]


def test_a_new_symbol_and_a_plain_download_start_where_they_are_told(tmp_path, yahoo):
    download(["SPY"], tmp_path, "2015-01-01", keep_history=True)
    download(["SPY"], tmp_path, "2018-01-01")
    assert yahoo.asked == ["2015-01-01", "2018-01-01"]


def test_a_short_answer_from_yahoo_does_not_replace_the_file(tmp_path, yahoo):
    download(["SPY"], tmp_path, "2007-02-07")
    before = (tmp_path / "SPY.csv").read_bytes()
    yahoo.oldest = "2020-01-01"
    with pytest.raises(ValueError, match="old file was kept"):
        download(["SPY"], tmp_path, "2015-01-01", keep_history=True)
    assert (tmp_path / "SPY.csv").read_bytes() == before


@pytest.mark.parametrize("dividend", [0.0, 1.0])
def test_a_blank_day_is_rebuilt_from_5_minute_prices(tmp_path, yahoo, dividend):
    yahoo.blank, yahoo.dividend = HISTORY.index[-2], dividend
    download(["SPY"], tmp_path, "2007-02-07")
    day = load_bars("SPY", tmp_path).loc[yahoo.blank]
    keep = 1 - dividend / 50.77                              # a dividend paid later lowers the older price
    assert day["open"] == pytest.approx(50 * keep) and day["close"] == pytest.approx(50.77 * keep)
    assert day["high"] == pytest.approx(51.77 * keep) and day["low"] == pytest.approx(49 * keep)
    assert day["volume"] == 780


def test_a_blank_day_that_cannot_be_rebuilt_stops_the_download(tmp_path, yahoo):
    yahoo.blank, yahoo.dividend, yahoo.ticks = HISTORY.index[-2], 0.0, 5
    with pytest.raises(ValueError, match="try again later"):
        download(["SPY"], tmp_path, "2007-02-07")
    assert not (tmp_path / "SPY.csv").exists()


def test_an_old_blank_day_is_skipped(tmp_path, yahoo):
    yahoo.blank, yahoo.dividend, yahoo.ticks = HISTORY.index[100], 0.0, 0
    download(["SPY"], tmp_path, "2007-02-07")
    assert len(load_bars("SPY", tmp_path)) == len(HISTORY) - 1


def test_paper_update_asks_to_keep_history(tmp_path, monkeypatch):
    asked = {}

    def stop_here(*_, **options):
        asked.update(options)
        raise ValueError("stop here")

    monkeypatch.setattr("bot.data.download.download", stop_here)
    config = tmp_path / "paper.yaml"
    config.write_text(f"symbols: [SPY]\ndata: {{csv_dir: '{tmp_path.as_posix()}'}}\nlogging: {{file: null}}\n")
    assert main.main(["paper", "--update", "--config", str(config)]) == 1
    assert asked == {"keep_history": True}


def test_the_real_price_settings_load_and_leave_room_for_every_fund():
    from bot.config import load_settings
    s = load_settings("config/paper.yaml")
    assert s.strategy.name == "team" and s.paper.broker == "local"
    assert s.risk.max_open_positions == len(s.symbols) == 8
