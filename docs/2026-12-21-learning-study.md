# Can the bot learn from its own trades? (21 Dec 2026)

**Short answer: yes, if it learns risk instead of trying to pick winners.** On 8 funds it had never
traded, the learning version scored a Sharpe ratio of 0.59 against 0.51 without learning. The gap is
still small enough to be luck, and all of it came before mid-2020.

## What was tried

Five strategies trade as a team. The bar to beat is the **plain team**: equal money for each, no learning.
12 learners were tested on the 8 practice funds, 2007 to 2026. None of them can see the future: each day
they only know trades that had already finished.

| Learner | What it learns from finished trades | Sharpe | vs plain team (0.64) |
|---|---|---|---|
| **Risk memory by fund + volatility** | **How big results are on each fund; bets less on wild ones** | **0.80** | **+0.16** |
| Risk memory, by both | Same, per strategy and fund | 0.71 | +0.07 |
| Risk memory, by fund | Same, without looking at today's volatility | 0.69 | +0.05 |
| Risk memory, by strategy | How big results are for each strategy | 0.67 | +0.02 |
| Scorer, resize trades | Which market conditions led to good trades | 0.60 | -0.05 |
| Scorer, skip bad trades | Same, but skips trades with bad odds | 0.55 | -0.09 |
| Coach, 3-year memory | Which strategies are doing well | 0.55 | -0.09 |
| Coach, 1-year memory | Same | 0.52 | -0.12 |
| Coach + resize | Both | 0.49 | -0.15 |
| Coach, 3-month memory | Which strategies are doing well | 0.49 | -0.15 |
| Coach + skip | Both | 0.47 | -0.17 |
| Coach per fund | Which strategy is doing well on which fund | 0.36 | -0.29 |

Every learner that chased **profit** lost to the plain team. Every learner that learned **risk** beat it.
The search ran in two rounds: the 8 profit learners first, then the 4 risk learners after those failed.

For comparison, volatility sizing alone, which learns nothing, scored 0.74.

## The final exam: 8 new funds

EEM, EWJ, VNQ, LQD, SLV, XLV, XLU and XLI, with an empty memory, Dec 2007 to Dec 2026.

| | Return | Sharpe | Worst drop |
|---|---|---|---|
| **Learner** | +89.3% | **0.59** | -16.2% |
| Account in trial mode | +91.6% | 0.58 | -16.2% |
| Volatility sizing only | +73.6% | 0.56 | -14.0% |
| Plain team | +70.0% | 0.51 | -12.8% |
| Buy & hold all 8 | +251.6% | 0.50 | -43.1% |

- Gap to the plain team: **+0.08**, 95% range **-0.08 to +0.25**. Verdict: **maybe: better, but could be luck.**
- Gap to volatility sizing alone: +0.03, range -0.07 to +0.13. The learning part itself is a small extra.
- It stayed ahead with any one fund removed (7 of 8 checked on the exam funds, all 8 on the practice funds)
  and with trading costs four times higher.

## Reasons to stay careful

- **The edge faded.** Split into thirds, the exam gap was +0.13, +0.11 and then 0.00 (from August 2020).
  The practice funds show the same: +0.16, +0.33, 0.00.
- **Its worst drop was bigger** on the exam funds: 16.2% against 12.8%.
- The practice and exam funds lived through the same years, so this isn't two fully separate tests.
- 12 learners were tried, so the practice score of the winner is partly luck. That's why the exam exists.
- The exam was run twice: once, then again with the same winner after fixing the dividend data (below).

That's why the bot uses **trial mode**: the learner only runs the account while it has beaten the plain team
over the past year.

## What the research says

- Newfound Research picked among 1,023 trend strategies by recent performance and found little evidence it
  beats simply holding them all equally. That's the coach's problem.
  [Source](https://blog.thinknewfound.com/2019/12/timing-trend-model-specification-with-momentum/)
- Murphy and Gebbie let an online learner weight technical strategies by their results. On daily data it
  made consistent losses after trading costs. [Source](https://www.arxiv.org/pdf/1903.02228)
- Filtering trades with a second model ("meta-labeling", our scorer) didn't beat a single model in one public
  experiment. [Source](https://www.quantconnect.com/forum/discussion/14706/why-meta-labeling-is-not-a-silver-bullet/)
- Harvey and others found that scaling positions by volatility improved the Sharpe ratio for US stocks from 0.40 to
  0.48-0.51. [Source](https://alphaarchitect.com/2019/05/volatility-targeting-improves-risk-adjusted-returns/)
- Cederburg and others disagree: across 103 strategies, it didn't systematically win for real-time
  investors. [Source](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117)

## The data problem found along the way

The provider ([Bigdata.com](https://bigdata.com)) hadn't adjusted many older dividends of XLE and XLU for their
2-for-1 split in 2025, which made both funds look better than they were. The dividends were repaired, and the
yearly returns then matched Yahoo Finance ([XLE](https://ca.finance.yahoo.com/quote/XLE/performance?p=XLE),
[XLU](https://au.finance.yahoo.com/quote/XLU/performance?p=XLU)). All numbers here use the repaired data.
Prices downloaded with `scripts/download_data.py` come from Yahoo and don't have this problem.

## How it was checked

A second, separately written simulator matched the bot on all 73,570 orders compared, for all 12 learners.
The tests also scramble future prices and require the bot's entire memory to stay exactly the same.

Repeat it (needs yfinance; numbers will differ slightly, and it takes several minutes):

```bash
python scripts/download_data.py SPY QQQ IWM EFA TLT GLD XLE XLF EEM EWJ VNQ LQD SLV XLV XLU XLI --start 2007-02-07
# set data.csv_dir: data/raw in config/settings.yaml, then:
python main.py learnstudy --symbol SPY --symbol QQQ --symbol IWM --symbol EFA --symbol TLT --symbol GLD --symbol XLE --symbol XLF --exam-symbol EEM --exam-symbol EWJ --exam-symbol VNQ --exam-symbol LQD --exam-symbol SLV --exam-symbol XLV --exam-symbol XLU --exam-symbol XLI
```
