"""Map headlines to trading days and compute abnormal returns.

Timing convention (no lookahead):
  * Event day t = the first trading day whose 4:00pm close comes after the
    news is public.
      - timed headline on a trading day before 16:00 ET   -> t = that day
      - timed headline after 16:00 ET, or on a weekend/holiday -> next trading day
      - date-only headline (no time of day, ~97% of the data) -> the next
        trading day after its date, since it could have come out after the close
  * Forward abnormal returns are measured from the close of t to the close of
    t+h, so they only use prices from after the signal is known. These are the
    returns the analysis and backtest care about.
  * ar_event is the return from the last close *before* the news to the close
    of t. It contains the news itself, so it's useful to check that FinBERT
    picks up real information, but it is not tradeable.

Abnormal return = stock return - SPY return over the same window (a
market-adjusted model, i.e. beta assumed to be 1).
"""

import numpy as np
import pandas as pd

from src import config

HORIZONS = (1, 2, 3, 4, 5)
MARKET_CLOSE = pd.Timedelta(hours=16)


def align_to_trading_days(headlines: pd.DataFrame,
                          trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Add event_day (first close after the news) and prev_close_day columns."""
    days = trading_days.values
    ts = headlines["timestamp"]
    local_date = ts.dt.tz_localize(None).dt.normalize()
    after_close = (ts.dt.tz_localize(None) - local_date) >= MARKET_CLOSE

    # Timed news: same day if before the close, else the next trading day.
    # searchsorted(side="left") finds the first trading day >= the date;
    # side="right" finds the first trading day > the date.
    first_on_or_after = np.searchsorted(days, local_date.values, side="left")
    first_after = np.searchsorted(days, local_date.values, side="right")
    use_next = after_close.values | ~headlines["has_time"].values
    event_idx = np.where(use_next, first_after, first_on_or_after)

    # The last close strictly before the news. For date-only news that's the
    # close before its date; for timed news it's the last close before the
    # timestamp (the same day's close if the news came out after 16:00).
    prev_idx = np.where(headlines["has_time"].values & after_close.values,
                        first_on_or_after, first_on_or_after - 1)
    # Timed after-close news on a non-trading day: first_on_or_after points
    # to the next trading day, which is after the news, so step back one.
    is_trading = np.isin(local_date.values, days)
    prev_idx = np.where(headlines["has_time"].values & after_close.values & ~is_trading,
                        first_on_or_after - 1, prev_idx)

    out = headlines.copy()
    n = len(days)
    out["event_day"] = pd.NaT
    out["prev_close_day"] = pd.NaT
    ok = (event_idx < n) & (prev_idx >= 0)
    out.loc[ok, "event_day"] = days[event_idx[ok]]
    out.loc[ok, "prev_close_day"] = days[prev_idx[ok]]
    out["event_day"] = pd.to_datetime(out["event_day"])
    out["prev_close_day"] = pd.to_datetime(out["prev_close_day"])
    return out.dropna(subset=["event_day", "prev_close_day"])


def aggregate_daily(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, event_day): mean sentiment over that day's headlines."""
    agg = (scored.groupby(["ticker", "event_day"])
           .agg(sentiment=("sentiment", "mean"),
                n_headlines=("sentiment", "size"),
                any_timed=("has_time", "any"),
                prev_close_day=("prev_close_day", "min"))
           .reset_index())
    return agg


def add_abnormal_returns(events: pd.DataFrame, prices: pd.DataFrame,
                         horizons=HORIZONS) -> pd.DataFrame:
    """Add ar_event and ar_{h}d (forward, from the event-day close) columns.

    Rows where a needed price is missing (e.g. the stock stops trading within
    the window) get NaN for that horizon.
    """
    prices = prices.sort_index()
    log_p = np.log(prices)
    spy = log_p[config.MARKET_TICKER]
    day_pos = pd.Series(np.arange(len(prices)), index=prices.index)

    tick_col = {t: i for i, t in enumerate(prices.columns)}
    events = events[events["ticker"].isin(tick_col)].copy()
    col = events["ticker"].map(tick_col).values
    t_pos = day_pos.reindex(events["event_day"]).values
    p_pos = day_pos.reindex(events["prev_close_day"]).values

    lp = log_p.values
    spy_v = spy.values
    n = len(prices)

    def simple_ret(start, end, column):
        """Simple return from row `start` to `end` for each event's column."""
        valid = (start >= 0) & (end < n)
        s, e = np.where(valid, start, 0), np.where(valid, end, 0)
        r = np.exp(lp[e, column] - lp[s, column]) - 1
        m = np.exp(spy_v[e] - spy_v[s]) - 1
        return np.where(valid, r, np.nan), np.where(valid, m, np.nan)

    t_pos = t_pos.astype(int)
    p_pos = p_pos.astype(int)

    r, m = simple_ret(p_pos, t_pos, col)
    events["ret_event"] = r
    events["ar_event"] = r - m
    for h in horizons:
        r, m = simple_ret(t_pos, t_pos + h, col)
        events[f"ret_{h}d"] = r
        events[f"spy_{h}d"] = m
        events[f"ar_{h}d"] = r - m
    return events


def build_events(scored: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Full Phase 3 step: align, aggregate to ticker-days, add abnormal returns."""
    trading_days = prices[config.MARKET_TICKER].dropna().index
    aligned = align_to_trading_days(scored, trading_days)
    events = aggregate_daily(aligned)
    events = add_abnormal_returns(events, prices)
    events = events.dropna(subset=["ar_1d"]).reset_index(drop=True)
    print(f"Events: {len(scored):,} headlines -> {len(events):,} ticker-days "
          f"({events['ticker'].nunique()} tickers, "
          f"{events['event_day'].min():%Y-%m-%d} to {events['event_day'].max():%Y-%m-%d})")
    return events
