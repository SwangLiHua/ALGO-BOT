import pandas as pd
import pytest

from bot.data import load_bars, validate_bars
from bot.data.synthetic import make_synthetic_bars
from tests.helpers import make_bars


def test_synthetic_bars_are_valid_and_reproducible():
    a = make_synthetic_bars(n_days=300, seed=1)
    b = make_synthetic_bars(n_days=300, seed=1)
    validate_bars(a)
    pd.testing.assert_frame_equal(a, b)


def test_load_bars_roundtrip_and_date_filter(tmp_path):
    bars = make_synthetic_bars(n_days=100)
    bars.to_csv(tmp_path / "TEST.csv")
    loaded = load_bars("test", tmp_path, start="2019-02-01")
    assert loaded.index[0] >= pd.Timestamp("2019-02-01")
    assert list(loaded.columns) == ["open", "high", "low", "close", "volume"]


def test_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_sample_data"):
        load_bars("NOPE", tmp_path)


@pytest.mark.parametrize("breakage", ["high_below_low", "nan", "duplicate_date", "negative"])
def test_validate_rejects_bad_data(breakage):
    bars = make_bars([10, 11, 12, 13])
    if breakage == "high_below_low":
        bars.iloc[1, bars.columns.get_loc("high")] = 1.0
    elif breakage == "nan":
        bars.iloc[2, bars.columns.get_loc("close")] = float("nan")
    elif breakage == "duplicate_date":
        bars = pd.concat([bars, bars.iloc[[0]]]).sort_index()
    elif breakage == "negative":
        bars.iloc[0, bars.columns.get_loc("low")] = -1.0
    with pytest.raises(ValueError):
        validate_bars(bars)
