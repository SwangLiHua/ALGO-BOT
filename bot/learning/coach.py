"""The coach: gives more money to strategies that have been doing well.

Every strategy trades in the background on its own fake account. Each day the coach looks
at how each one did and keeps a running score (its Sharpe ratio). Recent days count more:
after `halflife` trading days, a day counts half as much.

The coach is careful on purpose. A few good weeks are mostly luck, so its opinion starts at
"everyone is equal" and only drifts away from that as evidence builds up.
"""

from __future__ import annotations

import math

CAUTION_DAYS = 252      # with this many days of evidence, the coach trusts it halfway
BOLDNESS = 2.0          # how strongly a better score turns into more money


class Coach:
    def __init__(self, players: list[str], halflife: float):
        self.players = list(players)
        self.decay = 0.5 ** (1 / halflife)
        self.days = 0.0                                     # how many days of evidence, after fading
        self.total = {p: 0.0 for p in self.players}
        self.squares = {p: 0.0 for p in self.players}

    def learn(self, returns: dict[str, float]) -> None:
        """Take in one finished day."""
        self.days = self.days * self.decay + 1
        for p in self.players:
            r = returns[p]
            self.total[p] = self.total[p] * self.decay + r
            self.squares[p] = self.squares[p] * self.decay + r * r

    def score(self, player: str) -> float:
        """Yearly Sharpe ratio, with recent days counting more."""
        if self.days < 2:
            return 0.0
        mean = self.total[player] / self.days
        variance = self.squares[player] / self.days - mean * mean
        return mean / math.sqrt(variance) * math.sqrt(252) if variance > 1e-14 else 0.0

    def multipliers(self) -> dict[str, float]:
        """1.0 = an equal share, 2.0 = double, 0.5 = half. They always average 1."""
        trust = self.days / (self.days + CAUTION_DAYS)
        raw = {p: math.exp(BOLDNESS * trust * self.score(p)) for p in self.players}
        average = sum(raw.values()) / len(raw)
        return {p: v / average for p, v in raw.items()}

    def to_dict(self) -> dict:
        return {"days": self.days, "total": self.total, "squares": self.squares}

    def load_dict(self, state: dict) -> None:
        self.days, self.total, self.squares = state["days"], dict(state["total"]), dict(state["squares"])
