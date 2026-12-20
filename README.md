# ALGO-BOT

A modular **algorithmic trading bot** written in Python, built as a learning project.
It currently **backtests** strategies on historical data with a **simulated (paper) broker**.
No brokerage account or real money is involved.

> ⚠️ **Educational project, not financial advice.** Backtest results, especially on the
> included synthetic `DEMO` data, say nothing about future real-world performance.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/make_sample_data.py # writes FAKE prices to data/sample/DEMO.csv
python main.py backtest            # run the strategy, print stats, save results/
python -m pytest                   # run the test suite
```

### Use real prices
```bash
pip install yfinance
python scripts/download_data.py SPY --start 2015-01-01   # -> data/raw/SPY.csv
```
Then in `config/settings.yaml` set `symbols: [SPY]` and `data.csv_dir: data/raw`.

---

## How it works

```
  ┌──────────┐   bars   ┌──────────┐  signal  ┌──────────────┐  order  ┌──────────────┐
  │   Data   │ ───────▶ │ Strategy │ ───────▶ │ Risk manager │ ──────▶ │    Broker    │
  │  (CSV)   │          │ BUY/SELL │          │ size + veto  │         │ (paper/fake) │
  └──────────┘          └──────────┘          └──────────────┘         └──────────────┘
                              ▲                                               │
                              └──────────── Backtest engine (day by day) ◀────┘
```

Each simulated day:
1. Yesterday's orders fill at **today's open** (+ slippage, + commission).
2. Positions are valued at **today's close**.
3. Risk checks run: **drawdown halt**, then **stop-loss**.
4. The strategy sees **only bars up to today** and returns BUY / SELL / HOLD.
5. The risk manager sizes the trade and an order is queued for tomorrow.

`tests/test_no_lookahead.py` proves the bot can't use future data: it scrambles all
prices after day *k* and checks that every decision up to day *k* stays identical.

## Project layout

| Path | What it does |
|---|---|
| `config/settings.yaml` | All knobs: symbols, cash, fees, strategy params, risk limits |
| `bot/data/` | Load and validate OHLCV bars; synthetic data generator |
| `bot/strategies/` | `Strategy` base class + `SMACrossover` example + registry |
| `bot/risk/` | Position sizing, stop-loss, max-drawdown circuit breaker |
| `bot/broker/` | `Broker` interface + `PaperBroker` (simulated fills) |
| `bot/backtest/` | Engine that replays history + performance metrics |
| `main.py` | Command line entry point |
| `scripts/` | Make sample data / download real data |
| `tests/` | pytest suite |

## Reading the report

| Metric | Meaning |
|---|---|
| **Total return / CAGR** | Overall gain / average yearly gain |
| **Volatility** | How bumpy daily returns are (annualized) |
| **Sharpe ratio** | Return per unit of risk. Above ~1 is decent |
| **Max drawdown** | Worst peak-to-bottom drop you'd have lived through |
| **Win rate** | % of closed trades that made money |
| **Buy & hold** | Benchmark: just buying on day 1 and holding. Beat this or the bot adds nothing |

## Adding a strategy

1. Create `bot/strategies/my_strategy.py`:
   ```python
   from .base import Signal, Strategy

   class MyStrategy(Strategy):
       name = "my_strategy"
       def __init__(self, lookback: int = 14):
           self.lookback = lookback
       @property
       def warmup(self) -> int:
           return self.lookback
       def generate_signal(self, history):
           ...  # return Signal.BUY / Signal.SELL / Signal.HOLD
   ```
2. Register it in `bot/strategies/__init__.py` (`STRATEGIES` dict).
3. Set `strategy.name: my_strategy` in `config/settings.yaml`.
4. Add a test in `tests/`.

## Current limitations

- Long-only (no short selling), market orders only, daily bars.
- Each symbol is backtested separately with its own cash (no shared portfolio yet).
- The SMA strategy acts only on the **crossing moment**, so it won't enter mid-trend.

## Roadmap

- [ ] Second strategy (RSI mean reversion) to compare against SMA crossover
- [ ] Walk-forward / out-of-sample testing to catch overfitting
- [ ] Multi-symbol portfolio with shared cash
- [ ] Parameter sweep tool (with overfitting warnings)
- [ ] Live **paper** trading against a broker's paper-trading API
- [ ] Live trading (only after long paper-trading results; requires an adult/custodial account)
