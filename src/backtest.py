"""Long-short sentiment strategy with transaction costs, vs buy-and-hold SPY.

Rules:
  * At the close of event day t, go long every ticker whose average
    sentiment that day is >= +threshold and short every ticker <= -threshold.
    Each leg is equal-weighted with $1 gross per side.
  * If only one leg has names that day, the other side is SPY (so a
    long-only day is long stocks / short SPY). No names at all -> cash.
  * Each day's positions are held for `hold` days. With hold > 1, the book is
    the average of the last `hold` daily cohorts (overlapping portfolios),
    so 1/hold of the book turns over each day.
  * Costs: `cost_bps` per dollar traded (one-way), charged on the change in
    weights each day. Weights drift between rebalances is ignored.
  * Returns come from raw (not winsorized) adjusted closes. Sharpe uses a
    zero risk-free rate.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

THRESHOLD = 0.5
HOLDS = (1, 5)
COSTS_BPS = (0, 5, 10, 20)


def cohort_weights(events: pd.DataFrame, columns, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Target weights for the cohort formed at each event-day close."""
    spy = config.MARKET_TICKER
    w = pd.DataFrame(0.0, index=sorted(events["event_day"].unique()), columns=columns)
    for day, g in events.groupby("event_day"):
        longs = g.loc[g["sentiment"] >= threshold, "ticker"].unique()
        shorts = g.loc[g["sentiment"] <= -threshold, "ticker"].unique()
        if len(longs):
            w.loc[day, longs] += 1.0 / len(longs)
        else:
            w.loc[day, spy] += 1.0 if len(shorts) else 0.0
        if len(shorts):
            w.loc[day, shorts] -= 1.0 / len(shorts)
        else:
            w.loc[day, spy] -= 1.0 if len(longs) else 0.0
    return w


def run_strategy(events: pd.DataFrame, prices: pd.DataFrame, hold: int = 1,
                 cost_bps: float = 0.0, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Daily gross/net returns and turnover for one parameter setting."""
    rets = prices.pct_change().fillna(0.0)  # a missing price counts as a flat day
    cohorts = cohort_weights(events, prices.columns, threshold).reindex(prices.index, fill_value=0.0)
    book = cohorts.rolling(hold, min_periods=1).sum() / hold

    # Weights set at the close of day d earn day d+1's return.
    gross = (book.shift(1) * rets).sum(axis=1)
    turnover = book.diff().abs().sum(axis=1)
    cost = turnover.shift(1).fillna(0.0) * cost_bps / 1e4
    out = pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost,
                        "turnover": turnover,
                        "n_long": (book > 0).sum(axis=1), "n_short": (book < 0).sum(axis=1)})
    start = events["event_day"].min()
    return out.loc[out.index > start]


def summarize(daily: pd.Series, turnover: pd.Series | None = None) -> dict:
    """Annualized return/vol, Sharpe, max drawdown for a daily return series."""
    equity = (1 + daily).cumprod()
    years = len(daily) / 252
    stats = {
        "ann_return": equity.iloc[-1] ** (1 / years) - 1,
        "ann_vol": daily.std() * np.sqrt(252),
        "sharpe": daily.mean() / daily.std() * np.sqrt(252),
        "max_drawdown": (equity / equity.cummax() - 1).min(),
        "total_return": equity.iloc[-1] - 1,
        "hit_rate": (daily > 0).mean(),
    }
    if turnover is not None:
        stats["avg_daily_turnover"] = turnover.mean()
    return stats


def run_backtest(events: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Phase 5: grid over holding period and costs, plus SPY. Saves results/."""
    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for hold in HOLDS:
        base = run_strategy(events, prices, hold=hold, cost_bps=0)
        for c in COSTS_BPS:
            net = base["gross"] - base["turnover"].shift(1).fillna(0.0) * c / 1e4
            rows.append({"strategy": f"long-short, hold {hold}d", "cost_bps": c,
                         **summarize(net, base["turnover"])})
            curves[(hold, c)] = (1 + net).cumprod()

    spy = prices[config.MARKET_TICKER].pct_change().loc[base.index]
    rows.append({"strategy": "buy-and-hold SPY", "cost_bps": 0, **summarize(spy)})
    curves["SPY"] = (1 + spy).cumprod()

    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "backtest_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curves["SPY"], color="black", lw=1.5, label="Buy-and-hold SPY")
    styles = {(1, 0): ("#2166ac", "-"), (1, 10): ("#2166ac", "--"),
              (5, 0): ("#b2182b", "-"), (5, 10): ("#b2182b", "--")}
    for (hold, c), (color, ls) in styles.items():
        ax.plot(curves[(hold, c)], color=color, ls=ls,
                label=f"Long-short, hold {hold}d, {c} bps cost")
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title(f"Sentiment long-short (|score| >= {THRESHOLD}) vs SPY")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "backtest_equity.png", dpi=150)
    plt.close(fig)

    print("\nBacktest summary:")
    print(table.round(3).to_string(index=False))
    return table
