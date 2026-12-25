# Do three new strategies improve the team? (25 Dec 2026)

**Short answer: not enough to switch them on.** All three helped a little on the practice funds. On 8 funds the bot
had never traded, the gains almost vanished: between 0.000 and +0.013 of Sharpe ratio. Gaps that small could easily
be luck. The strategies are in the bot to use and study, but the team stays as it was.

## Results

Sharpe ratio of the team, 2007 to 24 Dec 2026:

| Team | Practice funds | Gap | Exam funds | Gap | 95% range of the exam gap | Verdict |
|---|---|---|---|---|---|---|
| Five strategies, as it is | 0.65 | | 0.56 | | | |
| + `yearly_trend` | 0.69 | +0.04 | 0.58 | +0.013 | -0.04 to +0.07 | Maybe, could be luck |
| + `fund_rotation` | 0.68 | +0.03 | 0.56 | +0.000 | -0.04 to +0.04 | Maybe, could be luck |
| + `panic_dip` | 0.70 | +0.05 | 0.57 | +0.006 | -0.06 to +0.08 | Maybe, could be luck |
| + all three (information only) | 0.75 | +0.10 | 0.59 | +0.021 | -0.06 to +0.10 | Maybe, could be luck |
| Buy & hold | 0.66 | | 0.59 | | | |

By the letter of the rules below, all three "raised" the exam score. In practice +0.000 is a tie. This is why the
exam exists: adding all three looked like a clear win on the practice funds (95% range +0.01 to +0.19).

Return and worst drop:

| Team | Practice return | Practice worst drop | Exam return | Exam worst drop |
|---|---|---|---|---|
| Five strategies, as it is | +102.5% | -10.3% | +83.4% | -12.0% |
| + `yearly_trend` | +127.4% | -10.7% | +100.1% | -13.1% |
| + `fund_rotation` | +105.8% | -9.3% | +82.5% | -11.1% |
| + `panic_dip` | +99.8% | -10.1% | +74.0% | -11.6% |
| + all three | +121.9% | -10.6% | +88.3% | -12.3% |
| Buy & hold | +485.8% | -39.7% | +430.2% | -47.0% |

The team keeps more than half of its money in cash on average. That is why it earns far less than buy & hold and
also falls far less.

## Extra checks, done after the exam

These explain the result. They weren't used to choose anything.

**Each strategy alone** (Sharpe ratio):

| | Practice | Exam |
|---|---|---|
| `trend_200` | 0.72 | 0.60 |
| `yearly_trend` | 0.70 | 0.56 |
| `fund_rotation` | 0.73 | 0.50 |
| `sma_crossover` | 0.53 | 0.51 |
| `breakout` | 0.43 | 0.47 |
| `bollinger` | 0.37 | 0.30 |
| `panic_dip` | 0.47 | 0.23 |
| `rsi_reversion` | 0.18 | 0.12 |

`yearly_trend` and `fund_rotation` are decent alone. They add little because the team already has three strategies
that buy what is going up.

**Why `panic_dip` is weaker here than in the research.** The same signal, simplified (no stop-loss), under three
assumptions:

| | Practice Sharpe | Exam Sharpe |
|---|---|---|
| Buy at the close that gave the signal, no costs (like the research) | 1.04 | 0.90 |
| Buy at the next open, no costs | 0.87 | 0.74 |
| Buy at the next open, 0.05% cost per trade (like the bot) | 0.50 | 0.26 |

Costs do most of the damage, because it trades so often: about 3,700 trades, against 115 for `yearly_trend`.

**Doubling costs to 0.10%.** `yearly_trend` still adds a little on the exam funds (0.54 against 0.52),
`fund_rotation` ties, and `panic_dip` makes the team worse (0.46 against 0.52).

**When the gains came.** All of the small exam gains came before June 2020. Since then the gaps were -0.02
(`yearly_trend`), -0.04 (`fund_rotation`) and 0.00 (`panic_dip`).

## Reasons to stay careful

- The practice and exam funds lived through the same years, so this isn't two fully separate tests.
- The research behind `fund_rotation` picked its settings on data up to March 2026, so part of this period had already
  helped to choose them. The `panic_dip` rule has been fixed since 2013, and `yearly_trend` since 2012.
- Yahoo hadn't published the 24 December prices yet, so that one day was rebuilt from 5-minute prices and can be about
  0.1% off. Leaving the day out gives the same results.
- Cash earns nothing in the bot. With interest rates at 4% and more, real cash would earn something.

## Run it again

Download the 16 funds from 2006 with `scripts/download_data.py`, set `data.csv_dir: data/raw`, then:

```bash
python main.py teamstudy --symbol SPY --symbol QQQ --symbol IWM --symbol EFA --symbol TLT --symbol GLD --symbol XLE --symbol XLF --exam-symbol DIA --exam-symbol MDY --exam-symbol XLK --exam-symbol XLP --exam-symbol EWC --exam-symbol EWZ --exam-symbol AGG --exam-symbol DBC
```

These exam funds are now used up. A new idea needs new ones.

## The rules, written before any result was seen

**The question.** The team trades five strategies together. Does adding `yearly_trend`, `fund_rotation` or
`panic_dip` raise its Sharpe ratio (return per unit of bumpiness)?

**The settings are fixed.** They come from published research and aren't tuned here:

| Strategy | Rule | Where it comes from | What had to change to fit the bot |
|---|---|---|---|
| `yearly_trend` | Own a fund while it is higher than 252 trading days ago. Checked once a month | [Moskowitz, Ooi and Pedersen](https://papers.ssrn.com/abstract=2089463) | No short selling; compares with zero, not with interest on cash; checked on the first trading day of the month |
| `fund_rotation` | Every Wednesday, rank funds by the average of their 10-week and 25-week returns. Own the top 3, but only those that went up | [Quantpedia](https://quantpedia.com/active-dual-momentum-gtaa-strategy/) | One list ranked on the average, instead of two half-size lists |
| `panic_dip` | Buy when the close is in the bottom 10% of the day's range. Sell when it isn't | [Quantpedia](https://quantpedia.com/buy-the-panic-skip-the-euphoria-the-internal-bar-strength-effect-thirteen-years-later-2013-2026/) | Buys and sells at the next morning's open, not at the close that gave the signal |

**Practice funds:** SPY, QQQ, IWM, EFA, TLT, GLD, XLE, XLF. These are the funds the bot paper trades.

**Exam funds:** DIA, MDY, XLK, XLP, EWC, EWZ, AGG, DBC. The bot has never been tested on them, and neither
Quantpedia article lists them.

**Prices:** Yahoo Finance, adjusted for dividends and splits, 2006 to 24 Dec 2026. The first 300 days only warm up
the indicators, so every version is scored on the same days.

**The steps**

1. The bar to beat is the plain team: the five strategies with equal money and no learning.
2. Practice: add each new strategy to the team, one at a time. If the Sharpe ratio doesn't go up, it's out.
3. Exam: each survivor is added to the team on the exam funds, once. If the Sharpe ratio doesn't go up, it's out.
4. If more than one survives, they are also added together. That is for information only.
5. "Helped" also needs an exam gap that luck is unlikely to explain: the 95% range from shuffling 20-day blocks
   stays above zero. Without that, the verdict is "maybe".

Costs are 0.05% per trade, as everywhere in the bot. The stop-loss stays at 8%. Every fund can get at most an equal
share, and the drawdown halt is off, as in the earlier studies.
