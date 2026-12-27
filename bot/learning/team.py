"""The team: several strategies together, with or without learning.

Who's who (all of them use fake money except, one day, maybe the last):
  scouts    one background account per strategy. They always take every trade, so the bot also
            finds out how the trades it skipped would have ended.
  plain     a background account that splits its money equally between the scouts. No learning.
  learner   a background account that listens to the coach, the trade scorer and the risk memory
            (whichever are switched on).
  account   the one you see. It copies `plain` or `learner`.

In trial mode the account copies `plain` until the learner has done better than `plain` over
the past year, and goes back if the learner falls behind. So learning has to earn the job.

Order of events each day, after the close:
  1. Scouts trade (bot/trader.py, the same code as everywhere else).
  2. Trades that finished today are filed; the coach sees today's returns.
  3. New trades the scouts want are sized, using only trades that have already finished.
  4. plain, learner and account place orders to match their targets, filled at the next open.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import replace

import pandas as pd

from bot.broker.base import Broker, Fill, Order, Side
from bot.broker.paper import PaperBroker
from bot.config import LearningConfig, RiskConfig
from bot.learning.coach import Coach
from bot.learning.risk_memory import RiskMemory
from bot.learning.scorer import FEATURES, TradeScorer, snapshot
from bot.risk.manager import DRAWDOWN_HALT, RiskManager
from bot.strategies.base import Strategy
from bot.trader import Trader
from bot.utils.logger import get_logger

log = get_logger(__name__)

_CASH = 1_000_000.0          # background accounts are large so that whole shares don't distort them


class Team:
    """Stands in for a single strategy: a name and the longest warm-up of its members."""
    name = "team"

    def __init__(self, members: dict[str, Strategy], learning: LearningConfig):
        self.members = members
        self.learning = learning
        self.warmup = max([200, *(m.warmup for m in members.values())])

    def __repr__(self) -> str:
        return f"Team({', '.join(map(repr, self.members.values()))}, {self.learning})"


def follow(broker: Broker, targets: dict[str, float], prices: dict[str, float], equity: float,
           slippage: float, commission: float, min_trade: float, free_slots: int | None = None) -> None:
    """Place the orders that move an account to its targets (share of the account per symbol).
    `free_slots` is how many new symbols it may still buy (None = no limit); the first listed go first."""
    changes = {}
    for symbol, price in prices.items():
        if broker.has_pending(symbol):
            continue
        position = broker.get_position(symbol)
        have = position.qty if position else 0
        want = int(targets.get(symbol, 0.0) * equity // (price * (1 + slippage)))
        if want != have and (want == 0 or abs(want - have) * price >= min_trade * equity):
            changes[symbol] = (have, want)
    for symbol, (have, want) in changes.items():
        if want < have:
            broker.submit_order(Order(symbol, Side.SELL, have - want, "team: exit" if want == 0 else "team: trim"))
    cash = broker.get_cash()
    for symbol, (have, want) in changes.items():
        if want > have:
            price = prices[symbol] * (1 + slippage)
            qty = min(want - have, max(int((cash - commission) // price), 0))
            if have == 0 and free_slots is not None and free_slots <= 0:
                log.info("BUY %s skipped (position limit)", symbol)
                continue
            if qty > 0:
                broker.submit_order(Order(symbol, Side.BUY, qty, "team: buy"))
                if have == 0 and free_slots is not None:
                    free_slots -= 1
                cash -= qty * price + commission


class TeamTrader:
    def __init__(self, team: Team, broker: Broker, risk: RiskManager, symbols: list[str],
                 slippage_bps: float = 0.0, commission: float = 0.0):
        self.team, self.broker, self.risk = team, broker, risk
        self.symbols = list(symbols)
        self.cfg: LearningConfig = team.learning
        self.slippage, self.commission = slippage_bps / 10_000, commission
        self.names = list(team.members)
        scout_risk: RiskConfig = replace(risk.config, max_position_pct=1 / len(symbols), max_open_positions=None,
                                         max_drawdown_halt_pct=None)
        self.scouts = {n: Trader(s, PaperBroker(_CASH, 0.0, slippage_bps), RiskManager(scout_risk), symbols, slippage_bps)
                       for n, s in team.members.items()}
        self.plain = PaperBroker(_CASH, 0.0, slippage_bps)
        self.learner = PaperBroker(_CASH, 0.0, slippage_bps)
        halflife = self.cfg.coach_halflife_days
        players = [f"{n}|{s}" for n in self.names for s in symbols] if self.cfg.coach_by_fund else self.names
        self.coach = Coach(players, halflife) if halflife else None
        self.scorer = TradeScorer({n: s.style for n, s in team.members.items()}, self.cfg.min_trades)
        self.memory = RiskMemory(self.cfg.risk_memory) if self.cfg.risk_memory else None
        self.day = 0
        self.finished_trades = 0
        self.in_control = self.cfg.mode == "on"
        self.open_trades: dict[str, dict] = {}            # "strategy|symbol" -> snapshot and size
        self.track: list[list[float]] = []                # [plain, learner] values, last year
        self.last_equity: dict[str, float] = {}
        self.last_sleeves: dict[str, float] = {}
        self.last_close: dict[str, float] = {}

    # ── the day ──────────────────────────────────────────────
    def run_day(self, ts: pd.Timestamp, history: Mapping[str, pd.DataFrame],
                act: bool = True) -> tuple[float, list[Fill]]:
        """`act=False` only watches and learns; the account itself is left alone."""
        bars = {s: h.iloc[-1] for s, h in history.items() if len(h) and h.index[-1] == ts}
        prices = {s: float(bars[s]["close"]) for s in self.symbols if s in bars}
        self.day += 1
        self._scouts_trade(ts, history)
        self._learn(prices)
        self._score_new_trades(history)
        plain, learned = self._targets()
        self._shadow_accounts(ts, bars, prices, plain, learned)
        self.last_close.update(prices)
        if not act:
            return self.broker.get_equity(), []

        self.risk.next_day()
        fills = self.broker.on_day(ts, bars)
        equity = self.broker.get_equity()
        if self.risk.update(equity):
            for symbol in self.symbols:
                position = self.broker.get_position(symbol)
                if position is None:
                    self.broker.cancel_pending(symbol)
                elif not self.broker.has_pending(symbol):
                    self.broker.submit_order(Order(symbol, Side.SELL, position.qty, DRAWDOWN_HALT))
            return equity, fills
        cap = self.risk.config.max_position_pct
        targets = {s: min(w, cap) for s, w in (learned if self.in_control else plain).items()}
        limit = self.risk.config.max_open_positions
        used = sum(self.broker.get_position(s) is not None or self.broker.has_pending(s) for s in self.symbols)
        follow(self.broker, targets, prices, equity, self.slippage, self.commission, self.cfg.min_trade_pct,
               None if limit is None else limit - used)
        return equity, fills

    def _scouts_trade(self, ts: pd.Timestamp, history: Mapping[str, pd.DataFrame]) -> None:
        self.returns = {}
        for name, scout in self.scouts.items():
            equity, _ = scout.run_day(ts, history)
            if name in self.last_equity:
                self.returns[name] = equity / self.last_equity[name] - 1
            self.last_equity[name] = equity
            for trade in scout.broker.closed_trades:
                memo = self.open_trades.pop(f"{name}|{trade.symbol}", None)
                if memo is not None:
                    self.scorer.learn(name, memo["row"], memo["unit"], trade.return_pct)
                if self.memory is not None:
                    self.memory.learn(name, trade.symbol, trade.return_pct)
                self.finished_trades += 1
            scout.broker.closed_trades.clear()
            scout.broker.fills.clear()

    def _learn(self, prices: dict[str, float]) -> None:
        if self.coach is not None and self.returns:
            if self.cfg.coach_by_fund:
                move = {s: prices[s] / self.last_close[s] - 1 if s in prices and s in self.last_close else 0.0
                        for s in self.symbols}
                self.returns = {key: weight * move[key.split("|")[1]] for key, weight in self.last_sleeves.items()}
            self.coach.learn(self.returns)
        if self.day % self.cfg.study_every_days == 0:
            self.scorer.study()

    def _score_new_trades(self, history: Mapping[str, pd.DataFrame]) -> None:
        shots: dict[str, tuple[list[float], float]] = {}
        for name, scout in self.scouts.items():
            for symbol in self.symbols:
                key = f"{name}|{symbol}"
                order = scout.broker.pending_order(symbol)
                wants_in = order is not None and order.side is Side.BUY
                if not wants_in and scout.broker.get_position(symbol) is None:
                    self.open_trades.pop(key, None)                  # the buy never happened
                if not wants_in or key in self.open_trades:
                    continue
                if len(history[symbol]) < 200:
                    continue                                         # too little history to describe
                if not shots:
                    shots = {s: snapshot(s, history) for s in self.symbols if len(history[s]) >= 200}
                values, unit = shots[symbol]
                row = self.scorer.describe(name, values)
                self.open_trades[key] = {"row": row, "unit": unit, "size": self._size(name, symbol, row, unit, shots)}

    def _size(self, name: str, symbol: str, row: list[float], unit: float, shots: dict) -> float:
        size = 1.0
        expected = self.scorer.expected(row) if self.cfg.scorer else None
        if expected is not None:
            if self.cfg.scorer == "skip":
                size = 0.0 if expected < 0 else 1.0
            else:
                size = 1.5 if expected >= self.scorer.model["average"] else 0.5
        if self.cfg.volatility_sizing:
            size *= min(max(statistics.median(u for _, u in shots.values()) / unit, 0.5), 2.0)
        if self.memory is not None:
            size *= self.memory.size(name, symbol)
        return size

    # ── turning opinions into targets ────────────────────────
    def _sleeve(self, name: str, symbol: str) -> float:
        """Share of a scout's account in this symbol once its waiting orders are filled."""
        broker = self.scouts[name].broker
        order, position = broker.pending_order(symbol), broker.get_position(symbol)
        if order is not None:
            qty = order.qty if order.side is Side.BUY else 0
        else:
            qty = position.qty if position else 0
        return qty * broker.last_price(symbol) / broker.get_equity() if qty else 0.0

    def _targets(self) -> tuple[dict[str, float], dict[str, float]]:
        boost = self.coach.multipliers() if self.coach else {}
        plain = {s: 0.0 for s in self.symbols}
        learned = dict(plain)
        for name in self.names:
            for symbol in self.symbols:
                key = f"{name}|{symbol}"
                sleeve = self._sleeve(name, symbol)
                self.last_sleeves[key] = sleeve
                share = sleeve / len(self.names)
                size = self.open_trades[key]["size"] if key in self.open_trades else 1.0
                plain[symbol] += share
                learned[symbol] += share * size * boost.get(key if self.cfg.coach_by_fund else name, 1.0)
        total = sum(learned.values())
        if total > 1:                                                # never borrow
            learned = {s: w / total for s, w in learned.items()}
        return plain, learned

    def _shadow_accounts(self, ts, bars, prices, plain, learned) -> None:
        values = []
        for broker, targets in ((self.plain, plain), (self.learner, learned)):
            broker.on_day(ts, bars)
            broker.fills.clear()
            broker.closed_trades.clear()
            values.append(broker.get_equity())
            follow(broker, targets, prices, values[-1], self.slippage, 0.0, self.cfg.min_trade_pct)
        self.track = [*self.track, values][-(self.cfg.trial_days + 1):]
        if self.cfg.mode == "trial" and self.day % self.cfg.study_every_days == 0:
            self._decide_who_leads()

    def _decide_who_leads(self) -> None:
        ready = len(self.track) > self.cfg.trial_days // 2 and self.finished_trades >= self.cfg.min_trades
        better = ready and self._sharpe(1) > self._sharpe(0)
        if better != self.in_control:
            log.info("%s", "The learner has beaten the plain team over its trial period and now leads."
                     if better else "The learner fell behind the plain team; the plain team leads again.")
        self.in_control = better

    def _sharpe(self, column: int) -> float:
        values = [row[column] for row in self.track]
        moves = [b / a - 1 for a, b in zip(values, values[1:])]
        spread = statistics.stdev(moves) if len(moves) > 1 else 0.0
        return statistics.fmean(moves) / spread * 252**0.5 if spread > 0 else 0.0

    # ── explaining itself ────────────────────────────────────
    def lessons(self) -> list[str]:
        """What the bot has learned so far, in plain English."""
        lines = [f"Finished trades it has learned from: {self.finished_trades}"]
        if self.coach is not None and not self.cfg.coach_by_fund:
            shares = {n: m / len(self.names) for n, m in self.coach.multipliers().items()}
            ranked = sorted(shares.items(), key=lambda kv: -kv[1])
            lines.append("Coach's split: " + ", ".join(f"{n} {s:.0%}" for n, s in ranked)
                         + f" (equal would be {1 / len(self.names):.0%} each)")
        if self.cfg.scorer:
            if self.scorer.model is None:
                lines.append(f"Trade scorer: still collecting ({len(self.scorer.results)} of {self.cfg.min_trades} trades)")
            else:
                weights = self.scorer.model["weights"]
                n = len(FEATURES)
                for style, offset in (("trend", 0), ("dip", n)):
                    if style not in self.scorer.styles.values():
                        continue
                    # The dip column is an extra on top of the shared opinion.
                    opinion = [weights[i] + (weights[n + i] if offset else 0.0) for i in range(n)]
                    i = max(range(n), key=lambda k: abs(opinion[k]))
                    lines.append(f"Trade scorer, {style} trades: the biggest clue is {FEATURES[i]} "
                                 f"({'higher' if opinion[i] > 0 else 'lower'} has ended better)")
        if self.memory is not None and self.memory.by != "strategy":
            wild = sorted(((self.memory.wildness("", s) if self.memory.by == "fund" else
                            sum(self.memory.wildness(n, s) for n in self.names) / len(self.names), s)
                           for s in self.symbols), reverse=True)
            lines.append("Risk memory, how big its wins and losses are compared with normal: " + ", ".join(f"{s} {w:.1f}x" for w, s in wild))
            lines.append(f"  So it bets the least on {wild[0][1]} and the most on {wild[-1][1]}")
        if self.cfg.mode == "trial":
            lines.append(f"Past {len(self.track) - 1} days: learner Sharpe {self._sharpe(1):.2f}, "
                         f"plain team {self._sharpe(0):.2f}")
            lines.append("In charge of the account: " + ("the learner" if self.in_control else "the plain team (no learning)"))
        return lines

    # ── saving and loading (daily paper trading) ─────────────
    _PLAIN_STATE = ("day", "finished_trades", "in_control", "open_trades", "track", "last_equity", "last_sleeves",
                    "last_close")

    def to_dict(self) -> dict:
        return {**{k: getattr(self, k) for k in self._PLAIN_STATE},
                "scouts": {n: {"broker": t.broker.to_dict(), "risk": t.risk.to_dict()} for n, t in self.scouts.items()},
                "plain": self.plain.to_dict(), "learner": self.learner.to_dict(),
                "coach": self.coach.to_dict() if self.coach else None, "scorer": self.scorer.to_dict(),
                "risk_memory": self.memory.to_dict() if self.memory else None}

    def load_dict(self, state: dict) -> None:
        for k in self._PLAIN_STATE:
            setattr(self, k, state[k])
        for n, t in self.scouts.items():
            t.broker.load_dict(state["scouts"][n]["broker"])
            t.risk.load_dict(state["scouts"][n]["risk"])
        self.plain.load_dict(state["plain"])
        self.learner.load_dict(state["learner"])
        if self.coach:
            self.coach.load_dict(state["coach"])
        self.scorer.load_dict(state["scorer"])
        if self.memory:
            self.memory.load_dict(state["risk_memory"])
        if self.cfg.mode == "on":
            self.in_control = True

    def rescale(self, symbol: str, new_last_close: float) -> None:
        """A split or dividend rewrote old prices: adjust every background account too."""
        for broker in [*(t.broker for t in self.scouts.values()), self.plain, self.learner]:
            broker.rescale(symbol, new_last_close)
        if symbol in self.last_close:
            self.last_close[symbol] = new_last_close
