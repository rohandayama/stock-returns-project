"""Project-wide settings: paths, dataset ids, and sample filters."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PRICES_DIR = DATA_DIR / "prices"
RESULTS_DIR = ROOT / "results"

# Kaggle "Massive Stock News Analysis DB for NLP/Backtests" (miguelaenlle).
# raw_analyst_ratings.csv has full timestamps (with time of day, ET offset).
KAGGLE_DATASET = "miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests"
KAGGLE_FILE = "raw_analyst_ratings.csv"

HEADLINES_RAW = RAW_DIR / KAGGLE_FILE
HEADLINES_CLEAN = PROCESSED_DIR / "headlines.parquet"
PRICES_FILE = PRICES_DIR / "prices.parquet"
FAILED_TICKERS_FILE = PRICES_DIR / "failed_tickers.txt"

MARKET_TICKER = "SPY"
MARKET_TZ = "America/New_York"

# Sample filters. Set MAX_TICKERS to an int to keep only the most-covered
# tickers (useful for a quick test run); None keeps every ticker.
START_DATE = "2010-01-01"
END_DATE = "2020-06-30"
MIN_HEADLINES_PER_TICKER = 20
MAX_TICKERS = 300  # ~300k headlines; None = all ~5,900 tickers

# Two headlines for the same ticker whose normalized text matches and that
# arrive within this many hours of each other count as one syndicated story.
DEDUP_WINDOW_HOURS = 72

# The same headline attached to this many tickers on one day is a market
# roundup ("Stocks That Hit 52-Week Lows...") rather than company news.
ROUNDUP_MIN_TICKERS = 5
# Exact headline text reused for this many tickers over the whole sample is
# generic ("Benzinga's Top Upgrades") and also dropped.
GENERIC_MIN_TICKERS = 20

# Tickers that changed symbol but kept the same company's price history on
# Yahoo. Headlines keep the old symbol; prices are fetched under the new one.
# Mergers (e.g. GMCR -> KDP) are left out on purpose: the new symbol's early
# history belongs to a different company.
TICKER_RENAMES = {
    "PCLN": "BKNG",  # Priceline -> Booking Holdings
    "GPS": "GAP",    # Gap Inc.
    "COH": "TPR",    # Coach -> Tapestry
    "JEC": "J",      # Jacobs Engineering
    "BBRY": "BB",    # BlackBerry
    "SYMC": "GEN",   # Symantec -> NortonLifeLock -> Gen Digital
}

# Price history needs to run a bit past the last headline so the 5-day
# forward return window is complete.
PRICE_BUFFER_DAYS = 15
