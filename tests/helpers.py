from __future__ import annotations

import pandas as pd


def make_bars(closes: list[float], opens: list[float] | None = None,
              start: str = "2024-01-01") -> pd.DataFrame:
    """Build valid OHLCV bars from a list of closes (open = close unless given)."""
    opens = opens or closes
    idx = pd.Index(pd.bdate_range(start, periods=len(closes)), name="date")
    df = pd.DataFrame({"open": opens, "close": closes}, index=idx, dtype=float)
    df["high"] = df[["open", "close"]].max(axis=1) * 1.01
    df["low"] = df[["open", "close"]].min(axis=1) * 0.99
    df["volume"] = 1_000_000.0
    return df[["open", "high", "low", "close", "volume"]]


def make_settings(tmp_path=None, **risk):
    """Default settings with chosen risk rules; everything not named is switched off."""
    from bot.config import (BrokerConfig, DataConfig, LoggingConfig, PaperConfig, RiskConfig, Settings,
                            StrategyConfig, WalkForwardConfig)
    rules = {"max_position_pct": 0.95, "stop_loss_pct": None, "max_drawdown_halt_pct": None, **risk}
    return Settings(
        symbols=["AAA"], data=DataConfig(), broker=BrokerConfig(),
        strategy=StrategyConfig("sma_crossover", {"fast_window": 5, "slow_window": 15}),
        risk=RiskConfig(**rules), logging=LoggingConfig(),
        walk_forward=WalkForwardConfig(120, 40),
        paper=PaperConfig(state_file=str(tmp_path / "state.json") if tmp_path else "state.json"),
    )
