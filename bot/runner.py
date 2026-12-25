"""Build all the pieces from the settings and run one backtest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from bot.backtest import BacktestEngine, BacktestResult
from bot.broker import PaperBroker
from bot.config import Settings
from bot.data import load_bars
from bot.learning import Team, TeamTrader
from bot.risk import RiskManager
from bot.strategies import build_strategy
from bot.trader import Trader


def load_all(settings: Settings, symbols: list[str]) -> dict[str, pd.DataFrame]:
    d = settings.data
    return {s: load_bars(s, d.csv_dir, d.start, d.end) for s in symbols}


def build_team(settings: Settings) -> Team:
    return Team({n: build_strategy(n, settings.params_for(n)) for n in settings.strategy.team}, settings.learning)


def build_trader(settings: Settings, broker, risk: RiskManager, symbols: list[str], commission: float):
    """The one place that decides who makes the decisions, for backtests and paper trading alike."""
    slippage = settings.broker.slippage_bps
    if settings.strategy.name == Team.name:
        return TeamTrader(build_team(settings), broker, risk, symbols, slippage, commission)
    strategy = build_strategy(settings.strategy.name, settings.params_for(settings.strategy.name))
    return Trader(strategy, broker, risk, symbols, slippage, commission)


def backtest(settings: Settings, bars: Mapping[str, pd.DataFrame], strategy: str | None = None,
             params: dict[str, Any] | None = None, **run_options) -> BacktestResult:
    """Always starts with a fresh broker and risk manager, so runs can't affect each other."""
    name = strategy or settings.strategy.name
    b = settings.broker
    if name == Team.name:
        broker, risk = PaperBroker(b.starting_cash, b.commission_per_trade, b.slippage_bps), RiskManager(settings.risk)
        trader = TeamTrader(build_team(settings), broker, risk, list(bars), b.slippage_bps, b.commission_per_trade)
        engine = BacktestEngine(trader.team, broker, risk, list(bars), b.slippage_bps, trader)
        result = engine.run(bars, **run_options)
        result.trader = trader
        return result
    engine = BacktestEngine(
        build_strategy(name, settings.params_for(name) if params is None else params),
        PaperBroker(b.starting_cash, b.commission_per_trade, b.slippage_bps),
        RiskManager(settings.risk),
        list(bars),
        b.slippage_bps,
    )
    return engine.run(bars, **run_options)
