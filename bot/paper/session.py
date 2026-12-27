"""Daily paper trading: the bot wakes up once a day, acts, saves its memory, and stops.

Run it once per trading day after the close. It works out which days it hasn't handled
yet, handles them in order, and saves after each one. Running it twice in a day is
harmless: the second run finds nothing new to do.

Two modes (paper.broker in the settings):
  local         simulated fills at the next day's open; no account needed
  alpaca_paper  sends fake-money orders to an Alpaca paper account
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bot.broker import AlpacaPaperBroker, Fill, PaperBroker
from bot.config import Settings
from bot.risk import RiskManager
from bot.learning import TeamTrader
from bot.research.sweep import quiet
from bot.runner import build_trader
from bot.utils.logger import get_logger

log = get_logger(__name__)

STATE_VERSION = 1
_STALE_LOCK_SECONDS = 600


@dataclass
class PaperUpdate:
    days: list[pd.Timestamp]
    equity: float
    cash: float
    positions: dict[str, tuple[int, float, float]]     # symbol -> shares, price paid, last price
    waiting: list[str]                                 # orders for the next open
    fills: list[Fill] = field(default_factory=list)
    halted: bool = False
    started: str = ""
    start_equity: float = 0.0
    lessons: list[str] = field(default_factory=list)


def drop_unfinished_day(bars: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Remove today's bar while the market is still open: its 'close' isn't final yet."""
    now = now or datetime.now(ZoneInfo("America/New_York"))
    unfinished = (now.hour, now.minute) < (16, 15)
    today = pd.Timestamp(now.date())
    return bars[bars.index < today] if unfinished else bars[bars.index <= today]


@contextmanager
def _only_one_running(state_file: Path):
    lock = state_file.with_suffix(".lock")
    if lock.exists() and time.time() - lock.stat().st_mtime > _STALE_LOCK_SECONDS:
        lock.unlink(missing_ok=True)                    # left behind by a crash
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        raise ValueError(f"The paper bot is already running (or crashed in the last 10 minutes). "
                         f"If you're sure it isn't running, delete {lock}.") from None
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _save(path: Path, state: dict) -> None:
    """Write to a temporary file, then swap it in, so a crash can't leave half a file."""
    temp = path.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=None if "memory" in state else 1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is damaged. Restore a backup, or delete it to start over.") from exc
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"{path} was made by a different version of the bot. Delete it to start over.")
    return state


def run_paper(settings: Settings, bars: Mapping[str, pd.DataFrame], replay_from: str | None = None,
              transport=None) -> PaperUpdate:
    path = Path(settings.paper.state_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _only_one_running(path):
        return _run(settings, bars, path, replay_from, transport)


def _run(settings: Settings, bars: Mapping[str, pd.DataFrame], path: Path, replay_from: str | None,
         transport) -> PaperUpdate:
    symbols = list(bars)
    mode = settings.paper.broker
    b = settings.broker
    alpaca = mode == "alpaca_paper"
    if alpaca and replay_from:
        raise ValueError("--replay-from only works with the local paper broker.")

    # Wait until every symbol has a day's prices before handling that day.
    ends = {s: df.index[-1] for s, df in bars.items() if len(df)}
    if len(ends) < len(symbols):
        raise ValueError("Some symbols have no usable prices yet.")
    last = min(ends.values())
    if max(ends.values()) != last:
        behind = [s for s, e in ends.items() if e == last]
        log.warning("%s only has prices up to %s; waiting for it before going further.", behind, last.date())
    dates = pd.DatetimeIndex(sorted(set().union(*(df.index for df in bars.values()))))
    dates = dates[dates <= last]

    broker = (AlpacaPaperBroker(symbols, transport) if alpaca
              else PaperBroker(b.starting_cash, b.commission_per_trade, b.slippage_bps))
    risk = RiskManager(settings.risk)
    trader = build_trader(settings, broker, risk, symbols, 0.0 if alpaca else b.commission_per_trade)
    learns = isinstance(trader, TeamTrader)
    strategy_label = repr(trader.team if learns else trader.strategy)

    state = _load(path)
    if state is None:
        todo = dates[dates >= pd.Timestamp(replay_from)] if replay_from else dates[-1:]
        state = {"version": STATE_VERSION, "mode": mode, "started": None, "last_day": None, "equity": []}
    else:
        if replay_from:
            raise ValueError(f"Paper trading already started ({path}). Delete that file to replay from a date.")
        if state["mode"] != mode:
            raise ValueError(f"{path} belongs to the '{state['mode']}' broker, but settings say '{mode}'. "
                             f"Use a different paper.state_file.")
        if state["strategy"] != strategy_label:
            log.warning("Strategy changed: %s -> %s", state["strategy"], strategy_label)
        broker.load_dict(state["broker"])
        risk.load_dict(state["risk"])
        orphans = sorted(set(broker.open_symbols()) - set(symbols))
        if orphans:
            raise ValueError(f"The bot still holds {orphans}, which are missing from `symbols`. "
                             f"Put them back so it can manage (and sell) them.")
        last_day = pd.Timestamp(state["last_day"])
        gaps = [s for s, df in bars.items() if len(df) and df.index[0] < last_day and last_day not in df.index]
        if gaps:
            # Comparing with an earlier day instead would look like a dividend and change the holdings.
            raise ValueError(f"The prices for {gaps} are missing {last_day.date()}, a day the bot already handled. "
                             f"Nothing was changed; download the prices again later.")
        for s, df in bars.items():
            known = df.loc[:last_day, "close"]
            if len(known):
                broker.rescale(s, float(known.iloc[-1]))
            elif broker.get_position(s) is not None:
                raise ValueError(f"{s}: price history no longer covers {last_day.date()}.")
        todo = dates[dates > last_day]

    if learns and len(todo):
        # The memory only fits the exact team and symbols it was built with.
        memory = state.get("memory")
        if memory and memory["made_for"] == [strategy_label, symbols]:
            trader.load_dict(memory["team"])
            for s, df in bars.items():
                known = df.loc[:last_day, "close"]
                if len(known):
                    trader.rescale(s, float(known.iloc[-1]))
        else:
            _practice(trader, bars, dates[dates < todo[0]], settings.learning.practice_days, bool(memory))

    if alpaca and len(todo):
        broker.check_ready(last)
        risk.day += len(todo) - 1          # days the bot was off still count toward cooldowns
        if learns:
            for ts in todo[:-1]:           # it can still learn from what it missed
                trader.run_day(ts, {s: df.loc[:ts] for s, df in bars.items()}, act=False)
        todo = todo[-1:]                   # but never act on old signals

    fills: list[Fill] = []
    for ts in todo:
        equity, new = trader.run_day(ts, {s: df.loc[:ts] for s, df in bars.items()})
        fills += new
        state["started"] = state["started"] or ts.date().isoformat()
        state["last_day"] = ts.date().isoformat()
        state["strategy"] = strategy_label
        state["equity"].append([ts.date().isoformat(), equity])
        state["broker"] = broker.to_dict()
        state["risk"] = risk.to_dict()
        if learns:
            state["memory"] = {"made_for": [strategy_label, symbols], "team": trader.to_dict()}
            state["lessons"] = trader.lessons()
        else:
            state.pop("memory", None), state.pop("lessons", None)
        _save(path, state)

    if not state["equity"]:
        raise ValueError(f"No trading days on or after {replay_from}; prices end {last.date()}.")
    saved = state["broker"]
    pending = saved["pending"].values() if alpaca else saved["pending"]
    prices = saved["last_price"]
    if alpaca and not len(todo):
        broker._today = last
        broker._refresh({})
    return PaperUpdate(
        days=list(todo),
        equity=state["equity"][-1][1],
        cash=broker.get_cash(),
        positions={s: (p.qty, p.avg_price, prices.get(s, p.avg_price))
                   for s in broker.open_symbols() if (p := broker.get_position(s))},
        waiting=[f"{o['side'].upper()} {o['qty']} {o['symbol']} ({o['reason']})" for o in pending],
        fills=fills,
        halted=risk.halted,
        started=state["started"],
        start_equity=state["equity"][0][1],
        lessons=state.get("lessons", []),
    )


def _practice(trader: TeamTrader, bars: Mapping[str, pd.DataFrame], past: pd.DatetimeIndex, days: int,
              again: bool) -> None:
    """Let the bot learn from history before its first real decision, day by day, without peeking ahead.
    The account itself doesn't trade."""
    ready = max(df.index[min(trader.team.warmup, len(df) - 1)] for df in bars.values())
    past = past[past >= ready][-days:] if days else past[:0]
    if len(past):
        log.warning("%s Practicing on %d past days first; this can take a minute.",
                    "The team or its symbols changed, so it starts learning again." if again else "First run.", len(past))
    with quiet():
        for ts in past:
            trader.run_day(ts, {s: df.loc[:ts] for s, df in bars.items()}, act=False)


def format_update(u: PaperUpdate) -> str:
    lines = [" Paper trading (fake money)"]
    if u.days:
        span = f"{u.days[0].date()}" + (f" to {u.days[-1].date()}" if len(u.days) > 1 else "")
        lines.append(f"  Handled {len(u.days)} new day(s): {span}")
    else:
        lines.append("  Nothing new: every available day is already handled.")
    lines += [f"  Filled: {f.side.value.upper()} {f.qty} {f.symbol} @ {f.price:.2f} on {f.timestamp.date()} ({f.reason})"
              for f in u.fills[-10:]]
    if len(u.fills) > 10:
        lines.append(f"  (showing the last 10 of {len(u.fills)} fills)")
    lines.append(f"  Account: ${u.equity:,.2f} ({u.equity / u.start_equity - 1:+.2%} since {u.started}), cash ${u.cash:,.2f}")
    lines += [f"  Holding: {q} {s}, paid {paid:.2f}, now {now:.2f} ({now / paid - 1:+.1%})"
              for s, (q, paid, now) in u.positions.items()] or ["  Holding: nothing"]
    lines += [f"  At the next open: {w}" for w in u.waiting] or ["  At the next open: no orders"]
    if u.lessons:
        lines += ["", " What it has learned"] + [f"  {x}" for x in u.lessons]
    if u.halted:
        lines.append("  !! DRAWDOWN HALT is on. The bot won't buy again until you reset it.")
    return "\n".join(lines)
