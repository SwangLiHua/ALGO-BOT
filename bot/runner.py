"""Build all the pieces from the settings and run one backtest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from bot.backtest import BacktestEngine, BacktestResult
from bot.broker import PaperBroker
from bot.config import Settings
from bot.data import load_bars
from bot.risk import RiskManager
from bot.strategies import build_strategy


def load_all(settings: Settings, symbols: list[str]) -> dict[str, pd.DataFrame]:
    d = settings.data
    return {s: load_bars(s, d.csv_dir, d.start, d.end) for s in symbols}


def backtest(settings: Settings, bars: Mapping[str, pd.DataFrame], strategy: str | None = None,
             params: dict[str, Any] | None = None, **run_options) -> BacktestResult:
    """Always starts with a fresh broker and risk manager, so runs can't affect each other."""
    name = strategy or settings.strategy.name
    b = settings.broker
    engine = BacktestEngine(
        build_strategy(name, settings.params_for(name) if params is None else params),
        PaperBroker(b.starting_cash, b.commission_per_trade, b.slippage_bps),
        RiskManager(settings.risk),
        list(bars),
        b.slippage_bps,
    )
    return engine.run(bars, **run_options)
