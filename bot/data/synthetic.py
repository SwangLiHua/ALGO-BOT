"""Generate FAKE price data so the bot can run without internet or an account.

Uses a random walk (geometric Brownian motion) that switches between
up-trend, down-trend and sideways "regimes" so a trend strategy has
something to react to. These prices are NOT real and say nothing about
how a strategy would do in a real market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_bars(n_days: int = 1260, start_price: float = 100.0,
                        start_date: str = "2019-01-02", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)

    # Regimes: (daily drift, daily volatility)
    regimes = [(0.0008, 0.010), (-0.0007, 0.015), (0.0, 0.008)]
    drift = np.empty(n_days)
    vol = np.empty(n_days)
    i = 0
    while i < n_days:
        length = int(rng.integers(60, 180))
        mu, sigma = regimes[int(rng.integers(len(regimes)))]
        drift[i:i + length] = mu
        vol[i:i + length] = sigma
        i += length

    log_returns = drift - 0.5 * vol**2 + vol * rng.standard_normal(n_days)
    close = start_price * np.exp(np.cumsum(log_returns))

    prev_close = np.concatenate([[start_price], close[:-1]])
    open_ = prev_close * (1 + rng.normal(0, 0.003, n_days))       # small overnight gap
    top = np.maximum(open_, close)
    bottom = np.minimum(open_, close)
    high = top * (1 + np.abs(rng.normal(0, 0.004, n_days)))
    low = bottom * (1 - np.abs(rng.normal(0, 0.004, n_days)))
    volume = rng.integers(800_000, 2_500_000, n_days)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume.astype(float)},
        index=pd.Index(dates, name="date"),
    )
    return df.round({"open": 2, "high": 2, "low": 2, "close": 2})
