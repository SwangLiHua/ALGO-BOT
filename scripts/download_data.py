"""Download REAL daily prices from Yahoo Finance into data/raw/<SYMBOL>.csv.

Needs the optional package:  pip install yfinance

    python scripts/download_data.py SPY AAPL --start 2015-01-01

Prices are split/dividend-adjusted (auto_adjust=True) so returns are realistic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("symbols", nargs="+", help="Tickers, e.g. SPY AAPL")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--out", default=str(ROOT / "data" / "raw"))
    args = parser.parse_args()

    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed. Run:  pip install yfinance")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for symbol in args.symbols:
        symbol = symbol.upper()
        df = yf.download(symbol, start=args.start, end=args.end, auto_adjust=True, progress=False)
        if df is None or df.empty:
            print(f"!! No data returned for {symbol}; skipping.")
            continue
        # Newer yfinance versions return two-level column names; flatten them.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        df = df[["date", "open", "high", "low", "close", "volume"]].dropna()
        path = out_dir / f"{symbol}.csv"
        df.to_csv(path, index=False)
        print(f"Wrote {len(df)} bars for {symbol} to {path}")


if __name__ == "__main__":
    main()
