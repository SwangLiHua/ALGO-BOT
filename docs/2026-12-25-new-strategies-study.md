# Do three new strategies improve the team? (25 Dec 2026)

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
