"""ALGO-BOT command line.

    python main.py backtest                      test the strategy on past prices
    python main.py compare                       all strategies side by side
    python main.py sweep                         try many settings, check for luck
    python main.py walkforward                   the honest test, on unseen data
    python main.py rsistudy                      does RSI improve the other strategies?
    python main.py learnstudy                    does learning from its own trades help?
    python main.py teamstudy                     would a new strategy improve the team?
    python main.py paper                         daily paper trading (fake money)

Add --symbol SPY (repeatable) or --strategy team to any of them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from bot.backtest import BacktestResult, format_comparison, format_report
from bot.config import Settings, load_settings
from bot.report import build_html
from bot.research import run_learning_study, run_rsi_study, run_sweep, run_team_study, run_walk_forward
from bot.research.learning_study import format_learning_study
from bot.research.rsi_study import format_rsi_study
from bot.research.sweep import format_sweep, quiet
from bot.research.team_study import format_team_study
from bot.research.walk_forward import format_walk_forward
from bot.runner import backtest, load_all
from bot.strategies import STRATEGIES
from bot.utils.logger import get_logger, setup_logging

log = get_logger("main")


def save_result(result: BacktestResult, results_dir: str) -> list[Path]:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{dt.date.today().isoformat()}-{result.symbol}-{result.strategy_name}"
    report, equity, trades = (Path(f"{stem}-{end}") for end in ("report.html", "equity.csv", "trades.csv"))
    fake = any(s.startswith("DEMO") for s in result.symbols)
    report.write_text(build_html(result, fake_data=fake), encoding="utf-8")
    result.equity_curve.to_frame().join(result.benchmark_curve).to_csv(equity)
    result.trades_frame().to_csv(trades, index=False)
    return [report, equity, trades]


def cmd_backtest(args, settings: Settings, bars) -> None:
    result = backtest(settings, bars)
    print("\n" + format_report(result.symbol, result.strategy_name, result.metrics))
    if result.open_positions:
        held = ", ".join(f"{q} {s}" for s, q in result.open_positions.items())
        print(f"  (Still holding {held} at the end; valued at the last close.)")
    if result.trader is not None:
        print("\n What it has learned\n" + "\n".join(f"  {line}" for line in result.trader.lessons()))
    if result.halted:
        print("  (The drawdown halt was triggered during this backtest.)")
    if not args.no_save:
        for path in save_result(result, settings.results_dir):
            print(f"  saved {path}")


def cmd_compare(args, settings: Settings, bars) -> None:
    with quiet():                      # eight strategies would otherwise print every single trade
        results = {name: backtest(settings, bars, name).metrics for name in [*STRATEGIES, "team"]}
    print("\n Same prices, same risk rules, different strategies\n")
    print(format_comparison(results))


def cmd_sweep(args, settings: Settings, bars) -> None:
    print("\n" + format_sweep(run_sweep(settings, bars)))


def cmd_walkforward(args, settings: Settings, bars) -> None:
    print("\n" + format_walk_forward(run_walk_forward(settings, bars)))


def cmd_rsistudy(args, settings: Settings, bars) -> None:
    print("\n" + format_rsi_study(*run_rsi_study(settings, bars, args.exam_start)))


def exam_bars(args, settings: Settings):
    return load_all(settings, [s.upper() for s in args.exam_symbol]) if args.exam_symbol else None


def cmd_learnstudy(args, settings: Settings, bars) -> None:
    print("\n" + format_learning_study(run_learning_study(settings, bars, exam_bars(args, settings))))


def cmd_teamstudy(args, settings: Settings, bars) -> None:
    print("\n" + format_team_study(run_team_study(settings, bars, exam_bars(args, settings))))


def cmd_paper(args, settings: Settings, bars) -> None:
    from bot.paper import drop_unfinished_day, run_paper
    from bot.paper.session import format_update
    bars = {s: drop_unfinished_day(df) for s, df in bars.items()}
    print("\n" + format_update(run_paper(settings, bars, args.replay_from)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {
        "backtest": (cmd_backtest, "Test the strategy on past prices"),
        "compare": (cmd_compare, "Run every strategy on the same prices"),
        "sweep": (cmd_sweep, "Try many settings and check whether the best is just luck"),
        "walkforward": (cmd_walkforward, "Choose settings on old data, score them on unseen data"),
        "rsistudy": (cmd_rsistudy, "Test every strategy with and without the RSI helper"),
        "learnstudy": (cmd_learnstudy, "Test whether learning from its own trades helps"),
        "teamstudy": (cmd_teamstudy, "Test whether a new strategy would improve the team"),
        "paper": (cmd_paper, "Handle new trading days with fake money (run once a day)"),
    }
    for name, (_, text) in commands.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", default="config/settings.yaml")
        p.add_argument("--symbol", action="append", help="Override the symbols (repeatable)")
        p.add_argument("--strategy", choices=[*sorted(STRATEGIES), "team"], help="Override the strategy")
        if name == "backtest":
            p.add_argument("--no-save", action="store_true", help="Don't write result files")
        if name in ("learnstudy", "teamstudy"):
            p.add_argument("--exam-symbol", action="append", help="New fund for the final exam (repeatable)")
        if name == "rsistudy":
            p.add_argument("--exam-start", metavar="YYYY-MM-DD", help="First day of the exam (default: last 40%%)")
        if name == "paper":
            p.add_argument("--update", action="store_true", help="Download the latest prices first (needs yfinance)")
            p.add_argument("--replay-from", metavar="YYYY-MM-DD", help="First run only: start in the past and catch up")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.config)
        setup_logging(settings.logging.level, settings.logging.file)
        if args.strategy and args.strategy != settings.strategy.name:
            settings.strategy.name, settings.strategy.params = args.strategy, {}
        symbols = list(dict.fromkeys(s.upper() for s in args.symbol)) if args.symbol else settings.symbols
        if args.command == "paper":
            settings.data.end = None                     # paper trading always wants the newest prices
            if args.update:
                if any(s.startswith("DEMO") for s in symbols):
                    raise ValueError("DEMO prices are fake and can't be updated. Set real symbols first (see README).")
                from bot.data.download import download
                download(symbols, settings.data.csv_dir, settings.data.start or "2015-01-01",
                         keep_history=True)
        commands[args.command][0](args, settings, load_all(settings, symbols))
    except (ValueError, FileNotFoundError, ConnectionError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
