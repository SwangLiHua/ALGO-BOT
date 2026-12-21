"""Write FAKE demo prices to data/sample/ (DEMO, DEMO2, DEMO3).

    python scripts/make_sample_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.data.synthetic import make_synthetic_bars  # noqa: E402

SEEDS = {"DEMO": 42, "DEMO2": 7, "DEMO3": 11}


def main() -> None:
    folder = ROOT / "data" / "sample"
    folder.mkdir(parents=True, exist_ok=True)
    for symbol, seed in SEEDS.items():
        bars = make_synthetic_bars(seed=seed)
        bars.to_csv(folder / f"{symbol}.csv")
        print(f"Wrote {len(bars)} synthetic bars to data/sample/{symbol}.csv")


if __name__ == "__main__":
    main()
