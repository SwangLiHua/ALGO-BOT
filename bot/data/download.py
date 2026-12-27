"""Download real daily prices from Yahoo Finance (needs `pip install yfinance`)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .loader import REQUIRED_COLUMNS, load_bars, validate_bars

YAHOO = "https://query1.finance.yahoo.com"
_REPAIR_DAYS = 30          # blank days older than this are just skipped (Yahoo keeps 5-minute prices for 60 days)
_FULL_DAY = 40             # 5-minute prices in the shortest trading day (it closes at 1 pm)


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


def _use_query1() -> None:
    """Yahoo serves the same prices from two addresses. yfinance picks query2, which some networks block."""
    from yfinance import base, const
    from yfinance.scrapers import history
    for module in (const, base, history):
        if hasattr(module, "_BASE_URL_"):
            module._BASE_URL_ = YAHOO


def fill_blank_days(raw: pd.DataFrame, symbol: str, fetch) -> pd.DataFrame:
    """Yahoo sometimes lists a recent day with no prices. Skipping it would make the paper account mistake that
    day's move for a dividend, so rebuild the day from its 5-minute prices, or stop if they're missing too."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    prices = ["Open", "High", "Low", "Close"]
    blank = df.index[df[prices].isna().any(axis=1) & (df.index >= df.index[-1] - pd.Timedelta(days=_REPAIR_DAYS))]
    for day in blank:
        ticks = fetch(symbol, start=day.date().isoformat(), end=(day + pd.Timedelta(days=1)).date().isoformat(),
                      interval="5m", auto_adjust=False, progress=False)
        if ticks is not None and isinstance(ticks.columns, pd.MultiIndex):
            ticks.columns = ticks.columns.get_level_values(0)
        ticks = ticks.dropna(subset=prices) if ticks is not None and len(ticks) else pd.DataFrame()
        if len(ticks) < _FULL_DAY:
            raise ValueError(f"Yahoo has no {symbol} prices for {day.date()} yet. Nothing was changed; try again later.")
        # 5-minute prices ignore dividends, so take off the ones paid since, like the daily prices do.
        adjust = 1.0
        if "Dividends" in df:
            close = df["Close"].copy()
            close[day] = ticks["Close"].iloc[-1]
            paid = df["Dividends"] / close.ffill().shift()
            adjust = float((1 - paid[(df.index > day) & (df["Dividends"] > 0)]).prod())
        df.loc[day, prices] = [ticks["Open"].iloc[0] * adjust, ticks["High"].max() * adjust,
                               ticks["Low"].min() * adjust, ticks["Close"].iloc[-1] * adjust]
        df.loc[day, "Volume"] = ticks["Volume"].sum()
        print(f"{symbol}: Yahoo's {day.date()} was blank, so it was rebuilt from 5-minute prices")
    return df


def download(symbols: list[str], out_dir: str | Path, start: str = "2015-01-01", end: str | None = None,
             keep_history: bool = False) -> None:
    """Write <SYMBOL>.csv for each symbol. The whole file is always downloaded again, because every dividend
    changes the older adjusted prices. `keep_history` goes back at least as far as the file already does."""
    try:
        import yfinance as yf
    except ImportError:
        raise ValueError("yfinance is not installed. Run:  pip install yfinance") from None
    _use_query1()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for symbol in symbols:
        path = out_dir / f"{symbol}.csv"
        first_day = load_bars(symbol, out_dir).index[0] if keep_history and path.exists() else None
        since = min(start, first_day.date().isoformat()) if first_day is not None else start
        # auto_adjust: prices account for splits and dividends, so returns are realistic.
        # keepna: show us blank days instead of hiding them.
        raw = yf.download(symbol, start=since, end=end, auto_adjust=True, progress=False, keepna=True, actions=True)
        if raw is None or raw.empty:
            raise ValueError(f"Yahoo returned no prices for {symbol}. Check the ticker and your internet connection.")
        df = tidy_download(fill_blank_days(raw, symbol, yf.download), symbol)
        if first_day is not None and df.index[0] > first_day:
            raise ValueError(f"Yahoo only returned {symbol} prices from {df.index[0].date()}, but {path} starts on "
                             f"{first_day.date()}. The old file was kept; try again later.")
        temp = path.with_suffix(".tmp")
        df.to_csv(temp)
        os.replace(temp, path)
        print(f"Wrote {len(df)} days for {symbol} to {path} (up to {df.index[-1].date()})")
