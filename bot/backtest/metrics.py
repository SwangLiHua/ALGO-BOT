"""Performance statistics: how good was a strategy, really?

Key terms:
* Total return:   % gain from start to finish.
* CAGR:           Compound Annual Growth Rate, the average yearly return.
* Volatility:     how much daily returns bounce around (annualized). Higher = bumpier.
* Sharpe ratio:   return per unit of volatility. ~1 is decent, <0.5 is weak.
                  (Risk-free rate assumed 0 here for simplicity.)
* Sortino ratio:  like Sharpe, but only counts DOWNWARD bumps as risk.
* Max drawdown:   worst peak-to-bottom drop. "How much pain would I have sat through?"
* Win rate:       % of closed trades that made money.
* Calmar ratio:   yearly return divided by max drawdown.
* Profit factor:  dollars won / dollars lost. Below 1 means losing money overall.
* Time invested:  average share of the account in stocks. A bot that sits in cash half
                  the time takes less risk, so compare returns with that in mind.
* Benchmark:      buy-and-hold of the same asset. If you can't beat this, the bot
                  isn't adding value.
"""

from __future__ import annotations

import math

import pandas as pd

from bot.broker.base import ClosedTrade

TRADING_DAYS_PER_YEAR = 252


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline as a positive fraction (0.25 = -25%)."""
    if equity.empty:
        return 0.0
    running_peak = equity.cummax()
    return float((1 - equity / running_peak).max())


def sharpe_ratio(equity: pd.Series) -> float:
    daily = equity.pct_change().dropna()
    std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    return float(daily.mean()) / std * math.sqrt(TRADING_DAYS_PER_YEAR) if std > 1e-12 else float("nan")


def compute_metrics(equity: pd.Series, closed_trades: list[ClosedTrade],
                    benchmark: pd.Series | None = None,
                    invested: pd.Series | None = None) -> dict[str, float]:
    if len(equity) < 2:
        raise ValueError("Need at least 2 equity points to compute metrics.")

    start, end = float(equity.iloc[0]), float(equity.iloc[-1])
    total_return = end / start - 1
    years = (len(equity) - 1) / TRADING_DAYS_PER_YEAR
    cagr = (end / start) ** (1 / years) - 1 if years > 0 and end > 0 else float("nan")

    daily = equity.pct_change().dropna()
    std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    volatility = std * math.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = sharpe_ratio(equity)

    downside = math.sqrt(float((daily.clip(upper=0) ** 2).mean())) if len(daily) else 0.0
    sortino = (float(daily.mean()) / downside * math.sqrt(TRADING_DAYS_PER_YEAR)
               if downside > 0 else float("nan"))
    drawdown = max_drawdown(equity)
    won = sum(t.pnl for t in closed_trades if t.pnl > 0)
    lost = -sum(t.pnl for t in closed_trades if t.pnl < 0)

    wins = [t for t in closed_trades if t.pnl > 0]
    metrics = {
        "start_equity": start,
        "end_equity": end,
        "total_return": total_return,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": drawdown,
        "calmar": cagr / drawdown if drawdown > 0 else float("nan"),
        "profit_factor": won / lost if lost > 0 else float("nan"),
        "time_invested": float(invested.mean()) if invested is not None else float("nan"),
        "num_trades": float(len(closed_trades)),
        "win_rate": len(wins) / len(closed_trades) if closed_trades else float("nan"),
        "avg_trade_return": (sum(t.return_pct for t in closed_trades) / len(closed_trades)
                             if closed_trades else float("nan")),
    }
    if benchmark is not None and len(benchmark) >= 2:
        metrics["benchmark_return"] = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1)
        metrics["benchmark_max_drawdown"] = max_drawdown(benchmark)
        metrics["benchmark_sharpe"] = sharpe_ratio(benchmark)
    return metrics


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x * 100:+.2f}%"  # x != x is True only for NaN


def _num(x: float) -> str:
    return "n/a" if x != x else f"{x:.2f}"


def report_rows(m: dict[str, float]) -> list[tuple[str, str]]:
    """(label, value) pairs, shared by the terminal report and the HTML report."""
    rows = [
        ("Start equity", f"${m['start_equity']:,.2f}"),
        ("End equity", f"${m['end_equity']:,.2f}"),
        ("Total return", _pct(m["total_return"])),
        ("CAGR", _pct(m["cagr"])),
        ("Volatility (ann.)", _pct(m["volatility"]).lstrip("+")),
        ("Sharpe ratio", _num(m["sharpe"])),
        ("Sortino ratio", _num(m["sortino"])),
        ("Calmar ratio", _num(m["calmar"])),
        ("Max drawdown", f"-{m['max_drawdown'] * 100:.2f}%"),
        ("Time invested", _pct(m["time_invested"]).lstrip("+")),
        ("Closed trades", f"{int(m['num_trades'])}"),
        ("Win rate", _pct(m["win_rate"]).lstrip("+")),
        ("Profit factor", _num(m["profit_factor"])),
        ("Avg trade return", _pct(m["avg_trade_return"])),
    ]
    if "benchmark_return" in m:
        rows += [
            ("Buy & hold return", _pct(m["benchmark_return"])),
            ("Buy & hold Sharpe", _num(m["benchmark_sharpe"])),
            ("Buy & hold max DD", f"-{m['benchmark_max_drawdown'] * 100:.2f}%"),
        ]
    return rows


def format_report(symbol: str, strategy: str, m: dict[str, float]) -> str:
    rows = report_rows(m)
    width = max(len(k) for k, _ in rows)
    title = f" Backtest: {symbol} | {strategy} "
    line = "=" * max(len(title), width + 18)
    body = "\n".join(f"  {k:<{width}}  {v:>14}" for k, v in rows)
    return f"{line}\n{title}\n{line}\n{body}\n{line}"


def format_comparison(metrics: dict[str, dict[str, float]]) -> str:
    """Several strategies side by side, with buy & hold as the last column."""
    names = list(metrics)
    first = metrics[names[0]]
    rows = [
        ("Total return", "total_return", _pct, first["benchmark_return"]),
        ("Sharpe ratio", "sharpe", _num, first["benchmark_sharpe"]),
        ("Max drawdown", "max_drawdown", lambda x: f"-{x * 100:.2f}%", first["benchmark_max_drawdown"]),
        ("Time invested", "time_invested", lambda x: _pct(x).lstrip("+"), 1.0),
        ("Closed trades", "num_trades", lambda x: str(int(x)), None),
        ("Win rate", "win_rate", lambda x: _pct(x).lstrip("+"), None),
        ("Profit factor", "profit_factor", _num, None),
    ]
    header = f"  {'':<14}" + "".join(f"{n:>16}" for n in names) + f"{'buy & hold':>16}"
    lines = [header, "  " + "-" * (len(header) - 2)]
    for label, key, fmt, bench in rows:
        cells = "".join(f"{fmt(metrics[n][key]):>16}" for n in names)
        lines.append(f"  {label:<14}{cells}{fmt(bench) if bench is not None else '-':>16}")
    return "\n".join(lines)
