"""Run the full pipeline: python run_pipeline.py

Each step caches its output under data/, so re-running only redoes work that
isn't cached yet (FinBERT scores especially). Plots and tables go to results/.
"""

import argparse

import pandas as pd

from src import analysis, backtest, config, data, returns, sentiment


def main(rebuild: bool = False) -> None:
    # 1. Headlines and prices
    data.download_headlines()
    headlines = data.load_headlines(rebuild=rebuild)
    prices = data.download_prices(headlines["ticker"].unique().tolist())
    print(f"Price table: {prices.shape[0]:,} days x {prices.shape[1]:,} tickers, "
          f"{prices.index.min():%Y-%m-%d} to {prices.index.max():%Y-%m-%d}")

    # Only score headlines we can actually match to prices.
    headlines = headlines[headlines["ticker"].isin(prices.columns)]

    # 2. FinBERT sentiment (cached)
    scored = sentiment.score_headlines(headlines)

    # 3. Trading-day alignment and abnormal returns
    events = returns.build_events(scored, prices)
    events.to_parquet(config.PROCESSED_DIR / "events.parquet", index=False)

    # 4. Quintiles and regressions
    analysis.run_analysis(events, scored)

    # 5. Backtest
    backtest.run_backtest(events, prices)


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the cleaned headline table from the raw CSV")
    main(rebuild=parser.parse_args().rebuild)
