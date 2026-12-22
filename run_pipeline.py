"""Run the full pipeline: python run_pipeline.py

Steps are added phase by phase; each step caches its output under data/,
so re-running only redoes work that isn't cached yet.
"""

import argparse

from src import data


def main(rebuild: bool = False) -> None:
    # 1. Headlines and prices
    data.download_headlines()
    headlines = data.load_headlines(rebuild=rebuild)
    prices = data.download_prices(headlines["ticker"].unique().tolist())
    print(f"Price table: {prices.shape[0]:,} days x {prices.shape[1]:,} tickers, "
          f"{prices.index.min():%Y-%m-%d} to {prices.index.max():%Y-%m-%d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the cleaned headline table from the raw CSV")
    main(rebuild=parser.parse_args().rebuild)
