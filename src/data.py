"""Loading the headline dataset and downloading daily prices.

Pipeline for this module:
    download_headlines()  -> data/raw/raw_analyst_ratings.csv
    load_headlines()      -> cleaned, deduplicated DataFrame (cached as parquet)
    download_prices()     -> adjusted daily closes for each ticker + SPY
"""

import io
import logging
import os
import re
import zipfile

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

from src import config

# yfinance logs an error line for every delisted ticker; we track those ourselves.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


# ---------------------------------------------------------------------------
# Headlines
# ---------------------------------------------------------------------------

def download_headlines(force: bool = False) -> None:
    """Download the headline CSV from Kaggle if it isn't already on disk.

    Uses the Kaggle REST API with KAGGLE_USERNAME / KAGGLE_KEY from .env.
    If you'd rather download by hand, put the CSV at config.HEADLINES_RAW.
    """
    if config.HEADLINES_RAW.exists() and not force:
        print(f"Headlines already downloaded: {config.HEADLINES_RAW}")
        return

    load_dotenv(config.ROOT / ".env")
    user, key = os.getenv("KAGGLE_USERNAME"), os.getenv("KAGGLE_KEY")
    if not user or not key:
        raise RuntimeError(
            "KAGGLE_USERNAME and KAGGLE_KEY must be set in .env "
            f"(or place {config.KAGGLE_FILE} in {config.RAW_DIR} manually)."
        )

    url = (f"https://www.kaggle.com/api/v1/datasets/download/"
           f"{config.KAGGLE_DATASET}/{config.KAGGLE_FILE}")
    print(f"Downloading {config.KAGGLE_FILE} from Kaggle...")
    resp = requests.get(url, auth=(user, key), timeout=600)
    resp.raise_for_status()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Kaggle usually serves single files zipped; handle both cases.
    if resp.content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            config.HEADLINES_RAW.write_bytes(zf.read(name))
    else:
        config.HEADLINES_RAW.write_bytes(resp.content)
    print(f"Saved to {config.HEADLINES_RAW}")


def _normalize(text: pd.Series) -> pd.Series:
    """Lowercase, drop punctuation, and collapse whitespace for dedup matching."""
    text = text.str.lower().str.replace(r"[^a-z0-9 ]+", " ", regex=True)
    return text.str.replace(r"\s+", " ", regex=True).str.strip()


def deduplicate(df: pd.DataFrame, window_hours: int = config.DEDUP_WINDOW_HOURS) -> pd.DataFrame:
    """Drop syndicated copies of the same story.

    Within each (ticker, normalized headline) group, a row is dropped if it
    arrives within `window_hours` of the previous copy. The earliest copy is
    kept, since that's when the information first became public.
    """
    df = df.sort_values("timestamp").copy()
    df["_norm"] = _normalize(df["headline"])
    gap = df.groupby(["ticker", "_norm"])["timestamp"].diff()
    is_copy = gap.notna() & (gap <= pd.Timedelta(hours=window_hours))
    return df.loc[~is_copy].drop(columns="_norm")


def load_headlines(rebuild: bool = False) -> pd.DataFrame:
    """Return the cleaned headline table, building it from the raw CSV if needed.

    Columns: headline, ticker, publisher, url, timestamp (tz-aware, US/Eastern),
    has_time (False when the source only gave a date, i.e. time is 00:00:00).
    """
    if config.HEADLINES_CLEAN.exists() and not rebuild:
        return pd.read_parquet(config.HEADLINES_CLEAN)

    raw = pd.read_csv(config.HEADLINES_RAW)
    df = raw.rename(columns={"title": "headline", "stock": "ticker"})
    df = df[["headline", "ticker", "publisher", "url", "date"]]
    n_raw = len(df)

    df = df.dropna(subset=["headline", "ticker", "date"])
    df["headline"] = df["headline"].str.strip()
    df["ticker"] = df["ticker"].str.strip().str.upper()
    df = df[df["headline"].str.len() > 0]

    # Source timestamps carry their own UTC offset (e.g. -04:00); parse to UTC
    # first so mixed offsets (EST vs EDT) are handled, then convert to ET.
    df["timestamp"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).drop(columns="date")
    df["timestamp"] = df["timestamp"].dt.tz_convert(config.MARKET_TZ)

    # A timestamp of exactly midnight ET almost always means "date only".
    # Flag these so the alignment step can treat them conservatively.
    df["has_time"] = df["timestamp"] != df["timestamp"].dt.normalize()

    start = pd.Timestamp(config.START_DATE, tz=config.MARKET_TZ)
    end = pd.Timestamp(config.END_DATE, tz=config.MARKET_TZ) + pd.Timedelta(days=1)
    df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]

    # Share-class tickers like BRK.B are BRK-B on Yahoo.
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    df = df[df["ticker"].str.fullmatch(r"[A-Z][A-Z0-9\-]{0,9}")]

    n_before_dedup = len(df)
    df = deduplicate(df)
    n_dupes = n_before_dedup - len(df)

    counts = df["ticker"].value_counts()
    keep = counts[counts >= config.MIN_HEADLINES_PER_TICKER]
    if config.MAX_TICKERS:
        keep = keep.head(config.MAX_TICKERS)
    df = df[df["ticker"].isin(keep.index)].reset_index(drop=True)

    print(f"Headlines: {n_raw:,} raw -> {n_before_dedup:,} after cleaning/date filter "
          f"-> {n_dupes:,} syndicated duplicates dropped -> {len(df):,} kept "
          f"across {df['ticker'].nunique():,} tickers")
    print(f"Share with a real time of day: {df['has_time'].mean():.1%}")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.HEADLINES_CLEAN, index=False)
    return df


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------

def _fetch_closes(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download split/dividend-adjusted daily closes for a batch of tickers."""
    data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                       progress=False, threads=True, group_by="column")
    if data.empty:
        return pd.DataFrame()
    closes = data["Close"]
    if isinstance(closes, pd.Series):  # single-ticker batch
        closes = closes.to_frame(tickers[0])
    return closes.dropna(axis=1, how="all")


def download_prices(tickers: list[str], start: str = config.START_DATE,
                    end: str | None = None, batch_size: int = 100) -> pd.DataFrame:
    """Return a wide DataFrame of adjusted closes (dates x tickers), incl. SPY.

    Results are cached in data/prices/prices.parquet; only tickers that aren't
    already cached (and haven't previously failed) are downloaded. Tickers that
    Yahoo has no data for, usually because they were delisted or renamed, are
    written to failed_tickers.txt. Losing those is a survivorship-bias source.
    The cache is keyed by ticker only, so delete data/prices/ after changing
    the date range in config.py.
    """
    if end is None:
        end = (pd.Timestamp(config.END_DATE)
               + pd.Timedelta(days=config.PRICE_BUFFER_DAYS)).strftime("%Y-%m-%d")

    config.PRICES_DIR.mkdir(parents=True, exist_ok=True)
    cached = (pd.read_parquet(config.PRICES_FILE)
              if config.PRICES_FILE.exists() else pd.DataFrame())
    failed = (set(config.FAILED_TICKERS_FILE.read_text().split())
              if config.FAILED_TICKERS_FILE.exists() else set())

    wanted = sorted(set(tickers) | {config.MARKET_TICKER})
    todo = [t for t in wanted if t not in cached.columns and t not in failed]
    print(f"Prices: {len(wanted) - len(todo):,} cached/known-missing, "
          f"{len(todo):,} to download")

    frames = [cached] if not cached.empty else []
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        closes = _fetch_closes(batch, start, end)
        failed |= set(batch) - set(closes.columns)
        frames.append(closes)
        print(f"  batch {i // batch_size + 1}/{-(-len(todo) // batch_size)}: "
              f"{closes.shape[1]}/{len(batch)} tickers returned data")

    prices = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"

    prices.to_parquet(config.PRICES_FILE)
    config.FAILED_TICKERS_FILE.write_text("\n".join(sorted(failed)))

    have = [t for t in wanted if t in prices.columns]
    print(f"Prices: {len(have):,}/{len(wanted):,} tickers available "
          f"({len(failed & set(wanted)):,} missing on Yahoo)")
    return prices[have]
