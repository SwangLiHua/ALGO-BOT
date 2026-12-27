"""Load and validate config/settings.yaml into typed objects.

Why bother? A typo like `stop_loss_pct: 8` (meaning 800%!) should fail
loudly at startup, not silently wreck a backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


DEFAULT_TEAM = ("sma_crossover", "rsi_reversion", "breakout", "bollinger", "trend_200")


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
    # Who trades when name is "team". New strategies have to be added here by hand, because
    # changing the team makes a running paper account learn from scratch.
    team: list[str] = field(default_factory=lambda: list(DEFAULT_TEAM))


@dataclass
class RiskConfig:
    # How much to buy
    max_position_pct: float = 0.95
    max_open_positions: int | None = None
    risk_per_trade_pct: float | None = None   # volatility sizing; None = off
    atr_period: int = 14
    atr_multiple: float = 2.0
    # When to get out
    stop_loss_pct: float | None = 0.08
    trailing_stop_pct: float | None = None
    trailing_start_pct: float = 0.0
    take_profit_pct: float | None = None
    # When to stop buying
    cooldown_days: int = 0
    stop_guard_count: int | None = None
    stop_guard_window_days: int = 20
    stop_guard_pause_days: int = 10
    max_drawdown_halt_pct: float | None = 0.25


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: str | None = "logs/bot.log"


@dataclass
class WalkForwardConfig:
    train_days: int = 504
    test_days: int = 126


@dataclass
class LearningConfig:
    """Only used when strategy.name is "team"."""
    mode: str = "trial"                          # "none", "trial" or "on"
    coach_halflife_days: float | None = None     # None = no coach
    coach_by_fund: bool = False
    scorer: str | None = None                    # "skip", "tilt" or None
    risk_memory: str | None = "fund"             # "fund", "strategy", "both" or None
    volatility_sizing: bool = True
    min_trades: int = 100
    study_every_days: int = 21
    trial_days: int = 252
    min_trade_pct: float = 0.005
    practice_days: int = 1260


@dataclass
class PaperConfig:
    broker: str = "local"               # "local" or "alpaca_paper"
    state_file: str = "state/paper_state.json"


@dataclass
class Settings:
    symbols: list[str]
    data: DataConfig
    broker: BrokerConfig
    strategy: StrategyConfig
    risk: RiskConfig
    logging: LoggingConfig
    results_dir: str = "results"
    strategy_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    sweep: dict[str, dict[str, list]] = field(default_factory=dict)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)

    def params_for(self, name: str) -> dict[str, Any]:
        """Settings for one strategy. `strategy.params` (if given) wins for the active one."""
        params = dict(self.strategy_params.get(name) or {})
        if name == self.strategy.name:
            params.update(self.strategy.params or {})
        return params


def _section(cls, raw: dict, key: str):
    """Build a config section, turning a misspelled setting into a clear message."""
    values = raw.get(key) or {}
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown setting(s) under `{key}`: {sorted(unknown)}. "
                         f"Valid ones: {[f.name for f in fields(cls)]}")
    return cls(**values)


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
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    symbols = [str(s).upper() for s in raw.get("symbols", [])]
    if not symbols:
        raise ValueError("Config must list at least one symbol under `symbols`.")
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"The same symbol is listed twice: {symbols}")
    known = {f.name for f in fields(Settings)}
    if set(raw) - known:
        raise ValueError(f"Unknown section(s) in config: {sorted(set(raw) - known)}. Valid: {sorted(known)}")

    settings = Settings(
        symbols=symbols,
        data=_section(DataConfig, raw, "data"),
        broker=_section(BrokerConfig, raw, "broker"),
        strategy=_section(StrategyConfig, raw, "strategy"),
        risk=_section(RiskConfig, raw, "risk"),
        logging=_section(LoggingConfig, raw, "logging"),
        results_dir=raw.get("results_dir", "results"),
        strategy_params=raw.get("strategy_params") or {},
        sweep=raw.get("sweep") or {},
        walk_forward=_section(WalkForwardConfig, raw, "walk_forward"),
        paper=_section(PaperConfig, raw, "paper"),
        learning=_section(LearningConfig, raw, "learning"),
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
    team = settings.strategy.team
    if not isinstance(team, list) or not team or len(set(map(str, team))) != len(team):
        raise ValueError(f"strategy.team must list at least one strategy, each once (got {team!r}).")
    validate_risk(settings.risk)
    validate_learning(settings.learning)

    wf = settings.walk_forward
    if wf.train_days < 60 or wf.test_days < 20:
        raise ValueError("walk_forward needs train_days >= 60 and test_days >= 20.")
    if settings.paper.broker not in ("local", "alpaca_paper"):
        raise ValueError(f"paper.broker must be 'local' or 'alpaca_paper' (got '{settings.paper.broker}').")
    return settings


def validate_learning(c: LearningConfig) -> None:
    if c.mode is False:            # YAML reads a bare `off` as False
        c.mode = "none"
    if c.mode not in ("none", "trial", "on"):
        raise ValueError(f"learning.mode must be none, trial or on (got {c.mode!r}).")
    if c.scorer not in (None, "skip", "tilt"):
        raise ValueError(f"learning.scorer must be skip, tilt or null (got {c.scorer!r}).")
    if c.risk_memory not in (None, "fund", "strategy", "both"):
        raise ValueError(f"learning.risk_memory must be fund, strategy, both or null (got {c.risk_memory!r}).")
    if c.coach_halflife_days is not None and c.coach_halflife_days < 5:
        raise ValueError("learning.coach_halflife_days must be at least 5, or null.")
    if c.min_trades < 30 or c.study_every_days < 1 or c.trial_days < 60 or c.practice_days < 0:
        raise ValueError("learning: min_trades >= 30, study_every_days >= 1, trial_days >= 60, practice_days >= 0.")
    _check_fraction("learning.min_trade_pct", c.min_trade_pct, allow_none=False)


def validate_risk(r: RiskConfig) -> None:
    _check_fraction("risk.max_position_pct", r.max_position_pct, allow_none=False)
    _check_fraction("risk.risk_per_trade_pct", r.risk_per_trade_pct)
    _check_fraction("risk.stop_loss_pct", r.stop_loss_pct)
    _check_fraction("risk.trailing_stop_pct", r.trailing_stop_pct)
    _check_fraction("risk.max_drawdown_halt_pct", r.max_drawdown_halt_pct)
    if r.take_profit_pct is not None and not 0 < r.take_profit_pct <= 10:
        raise ValueError(f"risk.take_profit_pct must be between 0 and 10 (got {r.take_profit_pct}). "
                         f"Example: 0.20 means sell at +20%.")
    if not 0 <= r.trailing_start_pct <= 1:
        raise ValueError(f"risk.trailing_start_pct must be between 0 and 1 (got {r.trailing_start_pct}).")
    for name, low in [("max_open_positions", 1), ("stop_guard_count", 1)]:
        value = getattr(r, name)
        if value is not None and value < low:
            raise ValueError(f"risk.{name} must be at least {low}, or null (got {value}).")
    if r.cooldown_days < 0 or r.stop_guard_window_days < 1 or r.stop_guard_pause_days < 1:
        raise ValueError("risk: cooldown_days must be >= 0; stop_guard days must be >= 1.")
    if r.atr_period < 2 or r.atr_multiple <= 0:
        raise ValueError("risk: atr_period must be >= 2 and atr_multiple must be positive.")
