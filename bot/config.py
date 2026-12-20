"""Load and validate config/settings.yaml into typed objects.

Why bother? A typo like `stop_loss_pct: 8` (meaning 800%!) should fail
loudly at startup, not silently wreck a backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    source: str = "csv"
    csv_dir: str = "data/sample"
    start: str | None = None
    end: str | None = None


@dataclass
class BrokerConfig:
    type: str = "paper"
    starting_cash: float = 10_000.0
    commission_per_trade: float = 0.0
    slippage_bps: float = 5.0


@dataclass
class StrategyConfig:
    name: str = "sma_crossover"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskConfig:
    max_position_pct: float = 0.95
    stop_loss_pct: float | None = 0.08
    max_drawdown_halt_pct: float | None = 0.25


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str | None = "logs/bot.log"


@dataclass
class Settings:
    symbols: list[str]
    data: DataConfig
    broker: BrokerConfig
    strategy: StrategyConfig
    risk: RiskConfig
    logging: LoggingConfig
    results_dir: str = "results"


def _check_fraction(name: str, value: float | None, allow_none: bool = True) -> None:
    if value is None:
        if not allow_none:
            raise ValueError(f"{name} is required")
        return
    if not 0 < float(value) <= 1:
        raise ValueError(f"{name} must be a fraction between 0 and 1 (got {value}). "
                         f"Example: 0.08 means 8%.")


def load_settings(path: str | Path) -> Settings:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}

    symbols = [str(s).upper() for s in raw.get("symbols", [])]
    if not symbols:
        raise ValueError("Config must list at least one symbol under `symbols`.")

    settings = Settings(
        symbols=symbols,
        data=DataConfig(**(raw.get("data") or {})),
        broker=BrokerConfig(**(raw.get("broker") or {})),
        strategy=StrategyConfig(**(raw.get("strategy") or {})),
        risk=RiskConfig(**(raw.get("risk") or {})),
        logging=LoggingConfig(**(raw.get("logging") or {})),
        results_dir=raw.get("results_dir", "results"),
    )

    # ── validation ──
    if settings.data.source != "csv":
        raise ValueError(f"Unsupported data source '{settings.data.source}' (only 'csv' so far).")
    if settings.broker.type != "paper":
        raise ValueError(f"Unsupported broker '{settings.broker.type}' (only 'paper' so far).")
    if settings.broker.starting_cash <= 0:
        raise ValueError("broker.starting_cash must be positive.")
    if settings.broker.commission_per_trade < 0 or settings.broker.slippage_bps < 0:
        raise ValueError("Commission and slippage cannot be negative.")
    _check_fraction("risk.max_position_pct", settings.risk.max_position_pct, allow_none=False)
    _check_fraction("risk.stop_loss_pct", settings.risk.stop_loss_pct)
    _check_fraction("risk.max_drawdown_halt_pct", settings.risk.max_drawdown_halt_pct)

    return settings
