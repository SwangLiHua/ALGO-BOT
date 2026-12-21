"""Download real daily prices from Yahoo Finance (needs `pip install yfinance`)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .loader import REQUIRED_COLUMNS, validate_bars


def tidy_download(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Turn yfinance's table into the format the bot uses, and check it."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):        # newer yfinance: (Price, Ticker) columns
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).strip().lower() for c in df.columns]
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df = df[REQUIRED_COLUMNS].dropna().astype(float)
    # Adjusting for dividends can leave high/low a hair inside open/close from rounding.
    top, bottom = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    df["high"] = df["high"].where(~((df["high"] < top) & (df["high"] > top * 0.9999)), top)
    df["low"] = df["low"].where(~((df["low"] > bottom) & (df["low"] < bottom * 1.0001)), bottom)
    return validate_bars(df, symbol)


def download(symbols: list[str], out_dir: str | Path, start: str = "2015-01-01", end: str | None = None) -> None:
    try:
        import yfinance as yf
    except ImportError:
        raise ValueError("yfinance is not installed. Run:  pip install yfinance") from None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for symbol in symbols:
        # auto_adjust: prices account for splits and dividends, so returns are realistic.
        raw = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            raise ValueError(f"Yahoo returned no prices for {symbol}. Check the ticker and your internet connection.")
        df = tidy_download(raw, symbol)
        path = out_dir / f"{symbol}.csv"
        temp = path.with_suffix(".tmp")
        df.to_csv(temp)
        os.replace(temp, path)
        print(f"Wrote {len(df)} days for {symbol} to {path} (up to {df.index[-1].date()})")
