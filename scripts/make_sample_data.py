"""Write FAKE demo prices to data/sample/DEMO.csv.

    python scripts/make_sample_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.data.synthetic import make_synthetic_bars  # noqa: E402


def main() -> None:
    out = ROOT / "data" / "sample" / "DEMO.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    bars = make_synthetic_bars()
    bars.to_csv(out)
    print(f"Wrote {len(bars)} synthetic bars to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
