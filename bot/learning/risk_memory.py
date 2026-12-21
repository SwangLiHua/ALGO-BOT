"""The risk memory: learns from finished trades how wild each fund is, and bets less on wild ones.

It doesn't try to guess whether a trade will win. It only remembers how BIG the results were,
up or down, because the size of price swings tends to repeat while their direction doesn't.

Every finished trade is compared with a typical trade of the same strategy:
    1.0 = a normal-sized result, 2.0 = twice as big as usual.
A fund whose trades average 2.0 gets half the money, so one wild fund can't dominate.

It starts out assuming every fund is normal (like 10 imaginary normal trades), and old trades
slowly fade: after `HALFLIFE` more trades, a trade counts half as much.
"""

from __future__ import annotations

HALFLIFE = 20
IMAGINARY = 10
SMALLEST, LARGEST = 0.5, 2.0


class RiskMemory:
    def __init__(self, by: str):
        self.by = by                                         # "fund", "strategy" or "both"
        self.usual: dict[str, list[float]] = {}              # strategy -> [total size, trades]
        self.seen: dict[str, list[float]] = {}               # fund or "strategy|fund" -> [total, weight]

    def learn(self, strategy: str, fund: str, trade_return: float) -> None:
        size = abs(trade_return)
        total = self.usual.setdefault(strategy, [0.0, 0.0])
        total[0] += size
        total[1] += 1
        typical = total[0] / total[1]
        if typical <= 0:
            return
        fade = 0.5 ** (1 / HALFLIFE)
        for key in (fund, f"{strategy}|{fund}"):
            entry = self.seen.setdefault(key, [0.0, 0.0])
            entry[0] = entry[0] * fade + size / typical
            entry[1] = entry[1] * fade + 1

    def wildness(self, strategy: str, fund: str) -> float:
        """1.0 = normal, 2.0 = results twice as big as usual."""
        if self.by == "strategy":
            averages = {s: total / n for s, (total, n) in self.usual.items() if n >= IMAGINARY}
            if strategy not in averages:
                return 1.0
            return averages[strategy] / (sum(averages.values()) / len(averages))
        total, weight = self.seen.get(fund, (0.0, 0.0))
        value = (total + IMAGINARY) / (weight + IMAGINARY)
        if self.by == "both":                                # start from what the fund is like in general
            total, weight = self.seen.get(f"{strategy}|{fund}", (0.0, 0.0))
            value = (total + IMAGINARY * value) / (weight + IMAGINARY)
        return value

    def size(self, strategy: str, fund: str) -> float:
        return min(max(1 / max(self.wildness(strategy, fund), 1e-9), SMALLEST), LARGEST)

    def to_dict(self) -> dict:
        return {"usual": self.usual, "seen": self.seen}

    def load_dict(self, state: dict) -> None:
        self.usual, self.seen = state["usual"], state["seen"]
