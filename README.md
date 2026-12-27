# ALGO-BOT

A modular **algorithmic trading bot** in Python, built as a learning project.
It **backtests** strategies on past prices, checks whether good results are **just luck**,
and **paper trades** daily with fake money. It cannot trade real money.

> **Educational project, not financial advice.** Results on the included `DEMO` data
> (randomly generated) say nothing about real markets.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate             # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py backtest            # test the strategy; writes an HTML report to results/
python main.py compare             # all strategies side by side
python main.py sweep               # try many settings, check the winner for luck
python main.py walkforward         # the honest test: score on unseen data
python main.py rsistudy            # does RSI improve the other strategies?
python main.py learnstudy          # does learning from its own trades help?
python main.py teamstudy           # would a new strategy improve the team?
python main.py paper               # daily paper trading
python -m pytest                   # run the tests (about a minute)
```

Add `--symbol SPY` (repeatable) or `--strategy team` to any `main.py` command.

### Use real prices

```bash
pip install yfinance
python scripts/download_data.py SPY QQQ IWM EFA TLT GLD XLE XLF --start 2007-02-07
python main.py backtest --config config/paper.yaml
```

`config/paper.yaml` holds the real-price setup: those 8 funds and the learning team.

## The order to do things in

1. **`backtest`**: does the idea work at all?
2. **`sweep`**: which settings did best, and is that more than luck?
3. **`walkforward`**: do settings chosen on old data still work on data they never saw?
4. **`paper`**: does it hold up for months on prices that didn't exist when you built it?

Most ideas die at step 2 or 3. That's the tools doing their job.

## Strategies

| Name | Buys when | Sells when | Weak spot |
|---|---|---|---|
| `sma_crossover` | 20-day average crosses above the 50-day | It crosses back below | Choppy, sideways markets |
| `rsi_reversion` | RSI drops below 30 (sharp fall) | RSI recovers to 55 | Prices that keep on falling |
| `breakout` | New 55-day high | New 20-day low | False breakouts |
| `bollinger` | Unusually sharp dip (2 standard deviations) | Back at the 20-day average | Crashes |
| `trend_200` | Price is above its 200-day average | Price is below it | Wobbling around the average |
| `yearly_trend` | Higher than a year ago (checked monthly) | Lower than a year ago | Reacts late to a crash |
| `fund_rotation` | Among the 3 strongest funds and going up (checked weekly) | No longer in the top 3, or falling | Leaders that keep changing |
| `panic_dip` | Closed near its low of the day | The next day, unless it happens again | Trades a lot, so costs hurt |

The last three were added in December 2026. On funds they had never seen they added almost nothing to the team, so they
aren't in it. See [the study](docs/2026-12-25-new-strategies-study.md). `fund_rotation` compares your symbols with each
other, so it needs several and can't use the RSI helper.

### RSI as a helper

Any other strategy can ask RSI for a second opinion before it buys. In `config/settings.yaml`:

```yaml
strategy_params:
  breakout:
    rsi_mode: confirm      # confirm: RSI must agree. dont_chase: skip if it ran up too far. null: off
    rsi_level: 60
```

It's **off by default**, because on real 2019-2026 prices its effect was small enough to be luck.
See [the study](docs/2026-12-21-rsi-study.md).

## The team: a bot that learns from its trades

Set `strategy.name: team` (or add `--strategy team`) and several strategies trade together. `strategy.team` lists who's
in it: the first five in the table, unless you change it. A new team has to learn from scratch.

1. **Scouts.** Each strategy also trades on its own background account, so the bot sees how every trade ended.
2. **Risk memory.** After each finished trade it remembers how big the win or loss was. Funds with wild results get
   smaller bets, calm ones get bigger bets. It doesn't try to guess which trade will win, because in testing every
   learner that tried did worse than not learning at all.
3. **Trial mode.** Learning has to earn the job. The account follows the plain team (equal money, no learning) and
   switches to the learner only while the learner has beaten it over the past year.

`paper` prints what it has learned each day. On its first run it practices on about 5 years of past prices first.
Results and caveats: [can the bot learn?](docs/2026-12-21-learning-study.md)

## Safety rules (`risk:` in the settings)

| Rule | Setting | Default |
|---|---|---|
| Biggest position | `max_position_pct` | 33% of the account |
| Most positions at once | `max_open_positions` | 3 |
| Stop-loss | `stop_loss_pct` | 8% below what you paid |
| Drawdown halt | `max_drawdown_halt_pct` | Sell all and stop at 25% below the peak |
| Trailing stop | `trailing_stop_pct`, `trailing_start_pct` | off |
| Take-profit | `take_profit_pct` | off |
| Cooldown after a sale | `cooldown_days` | off |
| Stop-loss guard | `stop_guard_count`, `..._window_days`, `..._pause_days` | off |
| Volatility-based sizing | `risk_per_trade_pct`, `atr_period`, `atr_multiple` | off |

Turn on one at a time and compare, so you can see what each one does.
Rules are checked at the close and the sale happens at the next open, so a sudden overnight
drop can lose more than the stop-loss percentage.

## Daily paper trading

Run this once per trading day, **after 4:15 pm New York time**:

```bash
python main.py paper --update --config config/paper.yaml     # --update downloads the newest prices first
```

The bot remembers its positions, and what the team has learned, in the `state/` folder. Running it twice is harmless,
and if you miss days it catches up. To start over (also after a drawdown halt), delete the file there.
To see it work on demo data: `python main.py paper --replay-from 2023-01-03`.

### Optional: Alpaca paper account

This sends fake-money orders to [Alpaca](https://alpaca.markets) so they fill at real market prices.

1. Create a **paper-only** account and paper API keys. Check their age rules with a parent first.
2. Set the keys as environment variables. **Never put keys in a file in this project.**
   ```powershell
   $env:APCA_API_KEY_ID = "..."
   $env:APCA_API_SECRET_KEY = "..."
   ```
3. In the settings, set `paper.broker: alpaca_paper` and a new `paper.state_file`.

Alpaca mode sizes trades from the Alpaca account balance, not `starting_cash`. It refuses to
trade while the market is open or when prices are out of date. If you miss days, it skips old signals.

## How it works

```
 prices -> Strategy -> Risk manager -> Broker
           buy/sell?   how much?       fills at the next open
```

`bot/trader.py` holds the daily routine. **Backtests and paper trading both run that same code**,
so they can't drift apart.

| Path | What it does |
|---|---|
| `config/settings.yaml` | Every setting, on demo prices |
| `config/paper.yaml` | The settings for paper trading on real prices |
| `bot/trader.py` | The daily routine |
| `bot/strategies/` | When to buy and sell |
| `bot/risk/` | How much to buy, when to get out, when to stop |
| `bot/broker/` | Simulated broker and Alpaca paper connection |
| `bot/backtest/` | Replays history, computes statistics |
| `bot/learning/` | The team: risk memory, coach, trade scorer, trial mode |
| `bot/research/` | Parameter sweep, luck check, walk-forward, RSI, learning and team studies |
| `docs/` | Study results |
| `bot/paper/` | Daily paper trading with saved memory |
| `bot/report/` | HTML report |
| `bot/data/` | Loads, checks and downloads prices |
| `tests/` | The test suite; GitHub also runs it on every push |

## Reading the numbers

| Number | Meaning |
|---|---|
| **Sharpe ratio** | Return per unit of bumpiness. Around 1 is decent |
| **Sortino ratio** | Same, but only downward bumps count |
| **Max drawdown** | Worst drop from a high point |
| **Calmar ratio** | Yearly return divided by max drawdown |
| **Profit factor** | Dollars won / dollars lost. Below 1 loses money |
| **Time invested** | Average share of the account in stocks |
| **Buy & hold** | Splitting the money equally on day 1 and doing nothing. The bar to beat |

## Adding a strategy

1. Copy `bot/strategies/rsi_reversion.py` and change the rules.
2. Add it to `STRATEGIES` in `bot/strategies/__init__.py`.
3. Add its settings under `strategy_params` and `sweep` in `config/settings.yaml`.
4. Add a test.
5. Run `python main.py teamstudy --exam-symbol ...` to see if it would improve the team. It never joins by itself:
   add it to `strategy.team` if it earns a place.

## Limits to know about

- Only buys and sells stocks it owns (no shorting), once a day, whole shares.
- Testing only on companies that exist today hides the ones that failed (survivorship bias).
  Broad funds like SPY avoid most of this.
- Real trades can fill worse than the simulated 0.05% slippage.

## Roadmap

- [x] RSI strategy and side-by-side comparison
- [x] Breakout, Bollinger and 200-day trend strategies, RSI helper, and a study on real prices
- [x] A team of all strategies that learns from its own trades
- [x] Yearly trend, fund rotation and panic dip, tested for the team (not switched on)
- [x] Shared-cash portfolio
- [x] Parameter sweep with luck check
- [x] Walk-forward testing
- [x] Daily paper trading (local and Alpaca paper)
- [ ] Months of paper-trading results
- [ ] Real money: left out on purpose. Needs the step above and an adult/custodial account.

## Credits

Ideas (not code): trailing stop, cooldown and stop-loss guard from
[Freqtrade](https://github.com/freqtrade/freqtrade); Deflated Sharpe Ratio from
Bailey & Lopez de Prado (2014).
