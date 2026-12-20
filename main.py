"""ALGO-BOT command line.

    python main.py backtest                    # uses config/settings.yaml
    python main.py backtest --symbol SPY       # override the symbol list
    python main.py backtest --config my.yaml --no-save
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from bot.backtest import BacktestEngine, BacktestResult, format_report
from bot.broker import PaperBroker
from bot.config import Settings, load_settings
from bot.data import load_bars
from bot.risk import RiskManager
from bot.strategies import build_strategy
from bot.utils.logger import get_logger, setup_logging

log = get_logger("main")


def run_backtest(settings: Settings, symbol: str) -> BacktestResult:
    bars = load_bars(symbol, settings.data.csv_dir, settings.data.start, settings.data.end)
    strategy = build_strategy(settings.strategy.name, settings.strategy.params)
    broker = PaperBroker(settings.broker.starting_cash, settings.broker.commission_per_trade,
                         settings.broker.slippage_bps)
    risk = RiskManager(settings.risk)
    engine = BacktestEngine(strategy, broker, risk, symbol, settings.broker.slippage_bps)
    return engine.run(bars)


def save_result(result: BacktestResult, results_dir: str) -> list[Path]:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{dt.date.today().isoformat()}-{result.symbol}-{result.strategy_name}"
    saved = []

    curves = result.equity_curve.to_frame().join(result.benchmark_curve)
    path = out / f"{stem}-equity.csv"
    curves.to_csv(path)
    saved.append(path)

    path = out / f"{stem}-trades.csv"
    result.trades_frame().to_csv(path, index=False)
    saved.append(path)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.info("matplotlib not installed; skipping chart.")
        return saved

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(curves.index, curves["equity"], label=f"Bot ({result.strategy_name})", linewidth=1.6)
    ax.plot(curves.index, curves["buy_and_hold"], label="Buy & hold", linewidth=1.2, alpha=0.7)
    ax.set_title(f"{result.symbol}: equity curve")
    ax.set_ylabel("Account value ($)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out / f"{stem}-equity.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(path)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ALGO-BOT")
    sub = parser.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="Test the strategy on historical data")
    bt.add_argument("--config", default="config/settings.yaml")
    bt.add_argument("--symbol", action="append", help="Override symbols (repeatable)")
    bt.add_argument("--no-save", action="store_true", help="Don't write results files")

    sub.add_parser("paper", help="Live paper trading (not built yet)")

    args = parser.parse_args(argv)

    if args.command == "paper":
        print("Live paper trading isn't built yet. See the Roadmap in README.md.")
        return 1

    settings = load_settings(args.config)
    setup_logging(settings.logging.level, settings.logging.file)
    symbols = [s.upper() for s in args.symbol] if args.symbol else settings.symbols

    for symbol in symbols:
        result = run_backtest(settings, symbol)
        print()
        print(format_report(symbol, result.strategy_name, result.metrics))
        if result.open_position_qty:
            print(f"  (Still holding {result.open_position_qty} shares at the end; valued at last close.)")
        if result.halted:
            print("  (Drawdown halt was triggered during this backtest.)")
        if not args.no_save:
            for path in save_result(result, settings.results_dir):
                print(f"  saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
