"""Load OHLCV price bars from CSV and sanity-check them.

A "bar" = one time period (here: one trading day) summarized as
Open, High, Low, Close, Volume. Bad data (missing days, high < low,
duplicate dates) silently produces fake results, so we validate hard.

Expected CSV format (one file per symbol, e.g. data/sample/DEMO.csv):

    date,open,high,low,close,volume
    2019-01-02,100.00,101.20,99.50,100.80,1200000
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_bars(symbol: str, csv_dir: str | Path, start: str | None = None,
              end: str | None = None) -> pd.DataFrame:
    path = Path(csv_dir) / f"{symbol.upper()}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"No data file for {symbol} at {path}. "
            f"Run `python scripts/make_sample_data.py` (fake data) or "
            f"`python scripts/download_data.py {symbol}` (real data)."
        )

    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" not in df.columns:
        raise ValueError(f"{path} needs a 'date' column.")

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    if start:
        df = df.loc[pd.Timestamp(start):]
    if end:
        df = df.loc[: pd.Timestamp(end)]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    return validate_bars(df[REQUIRED_COLUMNS].astype(float), symbol)


def validate_bars(df: pd.DataFrame, symbol: str = "?") -> pd.DataFrame:
    """Raise ValueError if the bars are unusable; return them unchanged if OK."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{symbol}: missing columns {missing}")
    if df.empty:
        raise ValueError(f"{symbol}: no bars in the selected date range.")
    if df.index.has_duplicates:
        raise ValueError(f"{symbol}: duplicate dates in data.")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: dates are not in order.")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(f"{symbol}: data contains blank/NaN values.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"{symbol}: prices must be positive.")
    if (df["high"] < df["low"]).any():
        raise ValueError(f"{symbol}: found a bar where high < low.")
    if (df["high"] < df[["open", "close"]].max(axis=1)).any():
        raise ValueError(f"{symbol}: found a bar where high is below open/close.")
    if (df["low"] > df[["open", "close"]].min(axis=1)).any():
        raise ValueError(f"{symbol}: found a bar where low is above open/close.")
    return df
