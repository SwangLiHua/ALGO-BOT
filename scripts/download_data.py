"""Download REAL daily prices from Yahoo Finance into data/raw/<SYMBOL>.csv.

Needs the optional package:  pip install yfinance

    python scripts/download_data.py SPY AAPL --start 2015-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.data.download import download  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("symbols", nargs="+", help="Tickers, e.g. SPY AAPL")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--out", default=str(ROOT / "data" / "raw"))
    args = parser.parse_args()
    try:
        download([s.upper() for s in args.symbols], args.out, args.start, args.end)
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
