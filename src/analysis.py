"""Quintile sorts and OLS regressions of abnormal returns on sentiment.

Abnormal returns are winsorized at the 1st/99th percentile before the
analysis so a handful of extreme moves (buyouts, biotech trial results) don't
dominate the averages. The backtest uses raw returns.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from src import config  # noqa: E402

AR_COLS = ["ar_event", "ar_1d", "ar_3d", "ar_5d"]
LABELS = {"ar_event": "Event window (not tradeable)", "ar_1d": "Next 1 day",
          "ar_3d": "Next 3 days", "ar_5d": "Next 5 days"}


def winsorize(events: pd.DataFrame, cols, lower=0.01, upper=0.99) -> pd.DataFrame:
    out = events.copy()
    for c in cols:
        lo, hi = out[c].quantile([lower, upper])
        out[c] = out[c].clip(lo, hi)
    return out


def add_quintiles(events: pd.DataFrame) -> pd.DataFrame:
    """Q1 = most negative sentiment, Q5 = most positive.

    Ranking first breaks ties, which matters because many ticker-days share
    the same (near-neutral) score.
    """
    out = events.copy()
    out["quintile"] = pd.qcut(out["sentiment"].rank(method="first"), 5,
                              labels=[1, 2, 3, 4, 5]).astype(int)
    return out


def quintile_table(events: pd.DataFrame) -> pd.DataFrame:
    """Mean abnormal return (bps), t-stat, and count per quintile, plus Q5-Q1."""
    rows = []
    for col in AR_COLS:
        sub = events.dropna(subset=[col])
        g = sub.groupby("quintile")[col]
        mean, se, n = g.mean(), g.std() / np.sqrt(g.size()), g.size()
        for q in mean.index:
            rows.append({"horizon": col, "quintile": f"Q{q}",
                         "mean_bps": mean[q] * 1e4, "t_stat": mean[q] / se[q],
                         "n": n[q],
                         "avg_sentiment": sub.loc[sub["quintile"] == q, "sentiment"].mean()})
        diff = mean[5] - mean[1]
        se_diff = np.sqrt(se[5] ** 2 + se[1] ** 2)
        rows.append({"horizon": col, "quintile": "Q5-Q1", "mean_bps": diff * 1e4,
                     "t_stat": diff / se_diff, "n": n[5] + n[1], "avg_sentiment": np.nan})
    return pd.DataFrame(rows)


def run_regressions(events: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """OLS of each abnormal return on sentiment, with date-clustered SEs.

    Standard errors are clustered by event day because events on the same day
    share the same market shock. Specs:
      (1) ar ~ sentiment
      (2) ar ~ sentiment + log(n_headlines)
      (3) spec (1) on ticker-days with at least one timed headline only
    """
    df = events.copy()
    df["log_n"] = np.log(df["n_headlines"])
    df["date_id"] = df["event_day"].factorize()[0]

    specs = [("all", "sentiment", df),
             ("all + log(n)", "sentiment + log_n", df),
             ("timed only", "sentiment", df[df["any_timed"]])]
    rows, text = [], []
    for col in AR_COLS:
        for name, rhs, data in specs:
            d = data.dropna(subset=[col])
            fit = smf.ols(f"{col} ~ {rhs}", data=d).fit(
                cov_type="cluster", cov_kwds={"groups": d["date_id"]})
            rows.append({"horizon": col, "spec": name, "n": int(fit.nobs),
                         "beta_sentiment_bps": fit.params["sentiment"] * 1e4,
                         "t_stat": fit.tvalues["sentiment"],
                         "p_value": fit.pvalues["sentiment"],
                         "r_squared": fit.rsquared})
            text.append(f"=== {col} | {name} ===\n{fit.summary().tables[1]}\n"
                        f"N = {int(fit.nobs):,}   R^2 = {fit.rsquared:.5f}\n")
    return pd.DataFrame(rows), "\n".join(text)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_quintiles(table: pd.DataFrame, path) -> None:
    """Bar chart of mean abnormal return by quintile, one panel per horizon."""
    fig, axes = plt.subplots(1, len(AR_COLS), figsize=(15, 4))
    for ax, col in zip(axes, AR_COLS):
        t = table[(table["horizon"] == col) & (table["quintile"] != "Q5-Q1")]
        err = 1.96 * t["mean_bps"] / t["t_stat"]
        colors = ["#b2182b", "#ef8a62", "#bbbbbb", "#67a9cf", "#2166ac"]
        ax.bar(t["quintile"], t["mean_bps"], yerr=err.abs(), color=colors, capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(LABELS[col])
        ax.set_xlabel("Sentiment quintile (Q1 = most negative)")
    axes[0].set_ylabel("Mean abnormal return (bps)")
    fig.suptitle("Abnormal return vs SPY by FinBERT sentiment quintile (95% CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_car_paths(events: pd.DataFrame, path) -> None:
    """Average cumulative abnormal return after the event-day close, by quintile."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {1: "#b2182b", 2: "#ef8a62", 3: "#999999", 4: "#67a9cf", 5: "#2166ac"}
    days = [0, 1, 2, 3, 4, 5]
    for q, g in events.groupby("quintile"):
        path_bps = [0] + [g[f"ar_{h}d"].mean() * 1e4 for h in days[1:]]
        ax.plot(days, path_bps, marker="o", color=colors[q], label=f"Q{q}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Trading days after event-day close")
    ax.set_ylabel("Cumulative abnormal return (bps)")
    ax.set_title("Post-event drift by sentiment quintile")
    ax.legend(title="Quintile")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sentiment_hist(scored: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scored["sentiment"].dropna(), bins=80, color="#4d4d4d")
    ax.set_xlabel("FinBERT sentiment (P(pos) - P(neg))")
    ax.set_ylabel("Headlines")
    ax.set_title("Distribution of headline sentiment")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_analysis(events: pd.DataFrame, scored: pd.DataFrame) -> dict:
    """Phase 4: quintiles, regressions, and plots. Writes everything to results/."""
    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    ev = add_quintiles(winsorize(events, AR_COLS + [f"ar_{h}d" for h in (2, 4)]))
    qt = quintile_table(ev)
    reg, reg_text = run_regressions(ev)

    qt.round(4).to_csv(out / "quintile_returns.csv", index=False)
    reg.round(6).to_csv(out / "regression_summary.csv", index=False)
    (out / "regressions.txt").write_text(reg_text)

    plot_quintiles(qt, out / "quintile_returns.png")
    plot_car_paths(ev, out / "car_by_quintile.png")
    plot_sentiment_hist(scored, out / "sentiment_distribution.png")

    pd.set_option("display.width", 140)
    print("\nMean abnormal return by quintile (bps):")
    print(qt.pivot(index="quintile", columns="horizon", values="mean_bps")[AR_COLS].round(1))
    print("\nRegression slope on sentiment (bps per unit of sentiment):")
    print(reg.round(3).to_string(index=False))
    return {"quintiles": qt, "regressions": reg}
