"""The trade scorer: remembers what past trades looked like and how they ended.

When a strategy wants to buy, the scorer takes a snapshot of the market (below). When that
trade is finished, it files the snapshot together with the result. About once a month it
studies the whole file and updates its opinion of which snapshots tend to end well.

It learns ONLY from finished trades, and it scores a trade using only what was known at the
moment of buying. The model is a ridge regression: simple, and hard to fool with little data.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from bot.strategies.rsi_reversion import rsi

FEATURES = ("RSI", "distance above the 200-day average", "how jumpy it is right now", "3-month move",
            "1-week move", "share of funds above their 200-day average", "how this strategy's last 10 trades went")
CAUTION = 100.0          # like 100 imaginary past trades that say "nothing matters"
MEMORY = 3000            # finished trades to remember


def snapshot(symbol: str, history: Mapping[str, pd.DataFrame]) -> tuple[list[float], float]:
    """Describe the market at today's close. Returns (6 numbers, size of a normal one-month move)."""
    closes = history[symbol]["close"].to_numpy()[-253:]
    moves = np.diff(np.log(closes))
    month, year = max(moves[-20:].std(), 1e-9), max(moves.std(), 1e-9)

    def scaled(days: int) -> float:
        return float(np.clip(np.log(closes[-1] / closes[-1 - days]) / (year * np.sqrt(days)), -3, 3))

    above = [len(h) >= 200 and h["close"].iloc[-1] > h["close"].to_numpy()[-200:].mean() for h in history.values()]
    values = [
        (rsi(closes[-140:], 14) - 50) / 50,
        float(np.clip(np.log(closes[-1] / closes[-200:].mean()) / (year * np.sqrt(200)), -3, 3)),
        float(np.log(month / year)),
        scaled(63),
        scaled(5),
        float(np.mean(above)),
    ]
    return values, float(month * np.sqrt(20))


class TradeScorer:
    def __init__(self, strategies: dict[str, str], min_trades: int = 100):
        """`strategies` maps each strategy's name to its style ("trend" or "dip")."""
        self.names = list(strategies)
        self.styles = dict(strategies)
        self.min_trades = min_trades
        self.inputs: list[list[float]] = []
        self.results: list[float] = []
        self.recent: dict[str, list[float]] = {n: [] for n in self.names}
        self.model: dict | None = None

    def describe(self, strategy: str, values: list[float]) -> list[float]:
        """The model's input row. Trend and dip strategies get separate opinions on every feature."""
        form = self.recent[strategy]
        base = [*values, float(np.mean(form)) if form else 0.0]
        dip = self.styles[strategy] == "dip"
        return [*base, *[v if dip else 0.0 for v in base], *[1.0 if n == strategy else 0.0 for n in self.names]]

    def learn(self, strategy: str, row: list[float], unit: float, trade_return: float) -> None:
        """File one FINISHED trade. Results are measured in normal one-month moves, so a 5% gain
        on a calm bond fund counts for more than 5% on silver."""
        result = float(np.clip(trade_return / unit, -3, 3))
        self.inputs.append(row)
        self.results.append(result)
        self.recent[strategy] = [*self.recent[strategy], result][-10:]
        del self.inputs[:-MEMORY], self.results[:-MEMORY]

    def study(self) -> None:
        """Update the model from everything in memory."""
        if len(self.results) < self.min_trades:
            return
        x, y = np.array(self.inputs), np.array(self.results)
        center, spread = x.mean(axis=0), x.std(axis=0)
        spread[spread < 1e-9] = 1.0
        z = (x - center) / spread
        weights = np.linalg.solve(z.T @ z + CAUTION * np.eye(z.shape[1]), z.T @ (y - y.mean()))
        self.model = {"center": center.tolist(), "spread": spread.tolist(), "weights": weights.tolist(),
                      "average": float(y.mean())}

    def expected(self, row: list[float]) -> float | None:
        """Expected result of a trade, in normal one-month moves. None until it has learned enough."""
        if self.model is None:
            return None
        m = self.model
        z = (np.array(row) - np.array(m["center"])) / np.array(m["spread"])
        return m["average"] + float(z @ np.array(m["weights"]))

    def to_dict(self) -> dict:
        return {"inputs": self.inputs, "results": self.results, "recent": self.recent, "model": self.model}

    def load_dict(self, state: dict) -> None:
        self.inputs, self.results = state["inputs"], state["results"]
        self.recent, self.model = state["recent"], state["model"]
