from __future__ import annotations

import pandas as pd


def make_bars(closes: list[float], opens: list[float] | None = None,
              start: str = "2024-01-01") -> pd.DataFrame:
    """Build valid OHLCV bars from a list of closes (open = close unless given)."""
    opens = opens or closes
    idx = pd.Index(pd.bdate_range(start, periods=len(closes)), name="date")
    df = pd.DataFrame({"open": opens, "close": closes}, index=idx, dtype=float)
    df["high"] = df[["open", "close"]].max(axis=1) * 1.01
    df["low"] = df[["open", "close"]].min(axis=1) * 0.99
    df["volume"] = 1_000_000.0
    return df[["open", "high", "low", "close", "volume"]]
