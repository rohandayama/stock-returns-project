# News Sentiment and Short-Term Stock Returns

I wanted to see if the tone of financial news headlines can predict where a stock goes over the next few days. I scored about 240k headlines with FinBERT, lined them up with daily prices, and checked whether positive news is followed by the stock beating the market (and negative news by it lagging).

Short answer: sentiment lines up strongly with the return on the day the news comes out, but it doesn't predict anything after that. A long-short strategy built on it loses money once you add trading costs.

## Research question

Does headline sentiment predict a stock's abnormal return (stock return minus SPY) over the 1, 3, and 5 trading days after the news is public?

## Data

- **Headlines:** Kaggle "Massive Stock News Analysis DB for NLP/Backtests" (`raw_analyst_ratings.csv`), about 1.4M headlines from 2009-2020 with a ticker and a date.
- **Prices:** daily adjusted closes from yfinance for each ticker, plus SPY as the market.

Cleaning:

- Dropped list-style headlines that get attached to lots of tickers at once, like "Stocks That Hit 52-Week Lows On Thursday" (424k rows). Those aren't about one company, and the 52-week ones are caused by the price move rather than predicting it.
- Dropped syndicated copies: the same headline (ignoring case and punctuation) for the same ticker within 72 hours. Kept the earliest copy (12k rows).
- Kept the 300 tickers with the most headlines (314k headlines) to keep the FinBERT run reasonable. 217 of those still have price data on Yahoo, which leaves 238k headlines.

## Method

1. **Sentiment.** Each headline goes through [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert). Score = P(positive) - P(negative), so it's between -1 and 1. Scores are cached by headline text so nothing gets scored twice.
2. **Timing.** Each headline is mapped to the first trading day whose 4pm close comes after the news:
   - Timed headlines before 4pm on a trading day count for that day. After 4pm, or on a weekend/holiday, they move to the next trading day.
   - Only about 3% of the dataset has a time of day. The rest only have a date, so I assume they might have come out after the close and push them to the next trading day. This is conservative but avoids lookahead.
   - Multiple headlines for the same ticker on the same day are averaged, which gives 124k ticker-days.
3. **Returns.** Abnormal return = stock return - SPY return over the same window. The 1/3/5-day windows start at the close of the event day, so they only use prices from after the news was out. I also compute an "event window" return from the last close before the news to the event-day close. That one contains the news itself, so it's a check that FinBERT is picking up something real, not something you could trade on.
4. **Analysis.** Sort ticker-days into sentiment quintiles and compare average abnormal returns, then run OLS of abnormal return on sentiment with standard errors clustered by date. Abnormal returns are winsorized at 1%/99% for this part.
5. **Backtest.** At each close, go long tickers with sentiment >= 0.5 and short tickers with sentiment <= -0.5, equal-weighted, $1 per side (SPY fills in if one side is empty). Hold for 1 or 5 days. Costs are charged per dollar traded at 0, 5, 10, and 20 bps. Compared against buy-and-hold SPY.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project folder with your Kaggle API token:

```
KAGGLE_API_TOKEN=your_token_here
```

Then run everything:

```bash
python run_pipeline.py
```

The first run downloads about 330 MB of headlines and the FinBERT model, then scores around 206k unique headlines. That took about 17 minutes on an M5 MacBook using the GPU (MPS). After that everything is cached in `data/`, so reruns take a minute or two. Settings like the number of tickers and the date range are in `src/config.py`.

Note: the versions in `requirements.txt` are pinned to torch 2.2.2 because my Python was an Intel (x86) build, and that's the last torch release for Intel Macs. On a native Apple Silicon or Linux Python you can use newer versions.

Project layout:

```
run_pipeline.py      runs all steps in order
src/config.py        paths and settings
src/data.py          headline download/cleaning, price download
src/sentiment.py     FinBERT scoring + cache
src/returns.py       trading-day alignment, abnormal returns
src/analysis.py      quintiles, regressions, plots
src/backtest.py      long-short backtest
results/             tables and plots
```

## Results

![Abnormal returns by sentiment quintile](results/quintile_returns.png)

| | Event window | Next 1 day | Next 3 days | Next 5 days |
|---|---|---|---|---|
| Q1 (most negative) | -79.5 bps | 0.1 | -2.4 | -3.4 |
| Q5 (most positive) | 55.0 bps | 1.8 | 1.3 | -1.0 |
| Q5 - Q1 | 134.4 bps (t = 51) | 1.7 (t = 1.1) | 3.7 (t = 1.4) | 2.4 (t = 0.7) |

- In the event window there's a big, clean difference. The most negative quintile underperforms SPY by about 80 bps and the most positive beats it by about 55 bps. The regression slope is 93 bps per unit of sentiment (t = 48). So FinBERT is clearly measuring something the market cares about.
- After the event-day close, the effect is basically gone. The 1/3/5-day slopes are all under 3 bps with t-stats below 1.4. The market seems to price the news by the close, at least for these fairly large, heavily covered stocks.
- Restricting to ticker-days with an actual timestamp (only 821 of them) gives the same picture: a significant event-window effect and nothing afterward.

Full tables are in `results/quintile_returns.csv`, `results/regression_summary.csv`, and `results/regressions.txt`.

![Backtest equity curves](results/backtest_equity.png)

| Strategy | Cost (bps) | Annual return | Sharpe | Max drawdown |
|---|---|---|---|---|
| Long-short, hold 1d | 0 | -2.8% | -0.06 | -45% |
| Long-short, hold 1d | 10 | -61.7% | -5.00 | -100% |
| Long-short, hold 5d | 0 | 0.6% | 0.11 | -28% |
| Long-short, hold 5d | 10 | -16.7% | -1.88 | -85% |
| Buy-and-hold SPY | 0 | 12.5% | 0.77 | -34% |

The backtest matches the regressions. Even with zero costs the strategy is about flat. The 1-day version trades its whole book almost every day (average turnover around 3.7x per day), so even 5 bps of cost wipes it out. Holding for 5 days cuts turnover by about 5x but there's still no edge to pay for it. Buy-and-hold SPY wins easily.

## Limitations

- **Survivorship bias.** 83 of the 300 tickers (YHOO, LNKD, SHLD, WBA, DISH and others) were acquired or delisted, and Yahoo no longer has their prices, so they're dropped. The remaining sample leans toward companies that survived, and stocks that collapsed after bad news are the most likely to be missing. The list is saved in `data/prices/failed_tickers.txt`. I did map a few simple ticker changes back (PCLN to BKNG, GPS to GAP, etc.).
- **Mostly date-only timestamps.** 97% of headlines don't have a time, so I can't tell pre-market news from after-close news. Pushing them all to the next day avoids lookahead but probably means some of the reaction lands in the "event window" instead of the 1-day window.
- **Close-to-close only.** I only use daily closes, so the backtest assumes you trade at the close right after the signal. A real strategy would probably try to trade at the next open or intraday, which this can't test.
- **Simple abnormal return model.** I just subtract SPY (beta = 1). A proper factor model (CAPM beta, Fama-French) might change the numbers a bit.
- **Noisy ticker tags.** Some headlines in the dataset are tagged to the wrong ticker or are only loosely related (for example, general coronavirus news tagged to a biotech). There are also a few ETFs in the sample.
- **Sample choice.** I only used the 300 most-covered tickers. Smaller, less-covered stocks might react more slowly to news, which is where a delayed effect would be more likely to show up.
- **FinBERT on headlines only.** No article text, and FinBERT wasn't fine-tuned on this data.
- **Generic headlines.** Even after the roundup filter, some headlines are generic market updates that are only loosely tied to the ticker they're tagged to.
