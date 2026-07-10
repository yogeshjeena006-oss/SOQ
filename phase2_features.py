"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
Phase 2 — Feature Engineering

Turns the Phase-1 dataset into a numeric description of the market's *state*
(calm vs stressed, trending vs falling) that a Hidden Markov Model can consume
in Phase 3.

Feature set (all derived from the Nifty series + India VIX):

    mom_5, mom_21, mom_63   rolling SUM of daily log returns = cumulative log
                            return over the window ("Nifty is down 8% over the
                            last 63 trading days"). Sum, not mean: log returns
                            are additive across time, so the sum IS the window
                            return — this is exactly why Phase 1 made log
                            returns the primary series.
    vol_5, vol_21, vol_63   rolling standard deviation of daily log returns,
                            annualized (x sqrt(252)) purely for human
                            readability — the HMM sees z-scores anyway.
    vix                     India VIX level: the market's own *implied* (i.e.
                            forward-looking-by-contract, but known at time t)
                            volatility. Complements realized vol: it spikes
                            instantly on shocks, while a 21-day realized
                            window takes days to catch up.
    dd_252                  drawdown from the rolling 252-day (52-week) high:
                            price / rolling_max(price, 252) - 1, in [-1, 0].
                            Bear/Crisis regimes live far below the 52-week
                            high; fresh highs mean dd ~ 0.

Why only Nifty + VIX (and not gold/bond features)?
    The regimes we want (Bull / Bear / Crisis) are *equity-market* states that
    then drive allocation across all assets. Keeping the feature space small
    (8 dims) also helps a 3-state Gaussian HMM on ~2.5k observations.
    Crucially, both inputs are NSE-synchronous — Phase 1 flagged that AGG's
    close prints ~2am IST *after* the NSE close, so any bond-derived feature
    would have to be lagged one day to avoid lookahead. By excluding bond
    features entirely, that risk never enters the matrix. If you extend the
    feature set to a US-listed asset, .shift(1) it first.

LOOKAHEAD DISCIPLINE (the project's #1 risk):
    * pandas .rolling(w) windows end at the current row — they see rows
      [t-w+1 .. t], never t+1. No center=True anywhere, no negative shifts.
    * Feature row at date t therefore uses information available at the NSE
      close of t, no later.
    * This is not left to trust: assert_no_lookahead() re-computes features
      from *truncated* data (as if today were date t) for sampled dates and
      asserts bit-for-bit equality with the full-sample matrix. If any
      feature peeked past t, truncation would change it and the assert fires.
    * Warmup rows (the first dd_window-1 days, where rolling windows are not
      yet full) are NaN by construction and are dropped, not filled.

Usage:
    python phase2_features.py          # build matrix, run checks, save plots
    from phase2_features import build_features
    X = build_features(df)             # df = Phase-1 DataFrame
"""

import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

MOM_WINDOWS = (5, 21, 63)     # ~1 week / 1 month / 1 quarter of trading days
VOL_WINDOWS = (5, 21, 63)
DD_WINDOW = 252               # 52-week high — the standard drawdown anchor
TRADING_DAYS = 252            # annualization factor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
PHASE1_CSV = os.path.join(DATA_DIR, "phase1_clean_data.csv")

# Chart chrome (reference palette; see plots for roles)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, BLUE_LIGHT, AQUA = "#2a78d6", "#b7d3f6", "#1baf7a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlelocation": "left", "axes.titlesize": 10,
    "axes.titlecolor": INK2, "font.size": 9,
    "legend.frameon": False,
})


# --------------------------------------------------------------------------
# Feature construction
# --------------------------------------------------------------------------

def build_features(df: pd.DataFrame, asset: str = "nifty",
                   mom_windows=MOM_WINDOWS, vol_windows=VOL_WINDOWS,
                   dd_window: int = DD_WINDOW) -> pd.DataFrame:
    """
    Phase-2 deliverable: Phase-1 DataFrame -> clean, NaN-free feature matrix.

    Every window is a trailing pandas .rolling() — it ends at the current row,
    so row t only ever sees data up to and including t (no lookahead).
    """
    logret = df[f"logret_{asset}"]
    price = df[f"price_{asset}"]

    X = pd.DataFrame(index=df.index)
    for w in mom_windows:
        # sum of log returns over the window = window's cumulative log return
        X[f"mom_{w}"] = logret.rolling(w).sum()
    for w in vol_windows:
        X[f"vol_{w}"] = logret.rolling(w).std() * np.sqrt(TRADING_DAYS)
    X["vix"] = df["vix"]
    # how far price sits below its highest close of the past dd_window days
    X[f"dd_{dd_window}"] = price / price.rolling(dd_window).max() - 1.0

    # Warmup rows: the longest window (dd_window) needs that many past days
    # before it is defined. Drop them — never fill a half-warm feature.
    X = X.dropna()

    assert not X.isna().any().any(), "feature matrix must be NaN-free"
    assert X.index.is_monotonic_increasing and X.index.is_unique
    return X


def assert_no_lookahead(df: pd.DataFrame, X: pd.DataFrame,
                        asset: str = "nifty", n_checks: int = 6,
                        verbose: bool = True) -> None:
    """
    Executable proof that build_features is backward-looking.

    For sampled dates t: rebuild the features using ONLY df up to t (as if t
    were "today"), and demand the row for t matches the full-sample matrix
    exactly. Any calculation that used data after t would differ.
    """
    # evenly spaced sample dates + the COVID crash (a date we care about)
    idx = X.index
    dates = list(idx[:: max(1, len(idx) // n_checks)])
    covid = idx[idx.get_indexer([pd.Timestamp("2020-03-24")], method="nearest")[0]]
    if covid not in dates:
        dates.append(covid)

    for t in dates:
        truncated = build_features(df.loc[:t], asset=asset)
        pd.testing.assert_series_equal(
            truncated.loc[t], X.loc[t],
            check_names=False, rtol=1e-12, atol=1e-14,
        )
    if verbose:
        print(f"  no-lookahead check PASSED: features at {len(dates)} sampled "
              f"dates are identical when computed from truncated data "
              f"(e.g. {covid.date()})")


def sanity_check_stress_periods(X: pd.DataFrame, verbose: bool = True) -> None:
    """
    Quantitative version of the 'does volatility spike in 2020/2022?' check.
    2020 must be an extreme of the whole sample; 2022 clearly elevated.
    """
    vol = X["vol_21"]
    pct = vol.rank(pct=True)

    covid_peak_day = vol.loc["2020-02-01":"2020-05-31"].idxmax()
    p2020 = pct.loc[covid_peak_day]
    assert p2020 > 0.99, f"COVID vol should be a >99th-pct extreme, got {p2020:.1%}"

    y2022_peak_day = vol.loc["2022-01-01":"2022-12-31"].idxmax()
    p2022 = pct.loc[y2022_peak_day]
    assert p2022 > 0.70, f"2022 vol should be clearly elevated, got {p2022:.1%}"

    if verbose:
        print(f"  stress-period check PASSED: vol_21 peaks at "
              f"{vol.loc[covid_peak_day]:.0%} ann. on {covid_peak_day.date()} "
              f"({p2020:.1%} percentile) and "
              f"{vol.loc[y2022_peak_day]:.0%} ann. on {y2022_peak_day.date()} "
              f"({p2022:.1%} percentile)")


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_overview(X: pd.DataFrame, path: str) -> None:
    """Small multiples: every feature over the full sample, one per panel."""
    cols = list(X.columns)
    n = len(cols)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(12, 1.9 * ((n + 1) // 2)),
                             sharex=True)
    for ax, col in zip(axes.ravel(), cols):
        ax.plot(X.index, X[col], lw=0.7, color=BLUE)
        ax.set_title(col)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.suptitle("Phase 2 — feature matrix overview (all trailing-window features)",
                 y=0.995, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_stress_zoom(df: pd.DataFrame, X: pd.DataFrame, path: str,
                     asset: str = "nifty") -> None:
    """
    The readme's sanity check: show that the volatility features spike during
    the known 2020 and 2022 stress periods. Rows share y-scales so the two
    years are honestly comparable (2022 *should* look milder than 2020).
    """
    windows = {"2020 — COVID crash": ("2020-01-01", "2020-12-31"),
               "2022 — inflation / rate shock": ("2022-01-01", "2022-12-31")}

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharey="row")
    for j, (title, (t0, t1)) in enumerate(windows.items()):
        d = df.loc[t0:t1]
        x = X.loc[t0:t1]

        ax = axes[0, j]
        ax.plot(d.index, d[f"price_{asset}"], lw=1.6, color=BLUE)
        ax.set_title(f"{title}\nNIFTY 50 price")

        ax = axes[1, j]
        ax.plot(x.index, x["vol_21"] * 100, lw=1.6, color=BLUE,
                label="21d realized vol (ann. %)")
        ax.plot(x.index, x["vix"], lw=1.6, color=AQUA, label="India VIX")
        peak_day = x["vol_21"].idxmax()
        peak = x.loc[peak_day, "vol_21"] * 100
        ax.annotate(f"{peak:.0f}%", (peak_day, peak), textcoords="offset points",
                    xytext=(6, 4), color=INK2, fontsize=9)
        ax.set_title("volatility features")
        if j == 0:
            ax.legend(loc="upper right", fontsize=8)

        ax = axes[2, j]
        ax.fill_between(x.index, x["dd_252"] * 100, 0, color=BLUE_LIGHT, alpha=0.6)
        ax.plot(x.index, x["dd_252"] * 100, lw=1.4, color=BLUE)
        ax.set_title("drawdown from 252d high (%)")

        for ax in axes[:, j]:
            ax.set_xlim(pd.Timestamp(t0), pd.Timestamp(t1))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

    fig.suptitle("Phase 2 — sanity check: stress shows up where it should",
                 y=0.995, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Script entry point
# --------------------------------------------------------------------------

def load_phase1(csv_path: str = PHASE1_CSV) -> pd.DataFrame:
    """Load the Phase-1 dataset (from CSV if present, else re-download)."""
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path, index_col=0, parse_dates=True)
    from phase1_data_pipeline import load_data
    return load_data()


def main() -> pd.DataFrame:
    print("Phase 2: building the feature matrix ...")
    df = load_phase1()
    X = build_features(df)

    print(f"  feature matrix: {X.shape[0]} days x {X.shape[1]} features, "
          f"{X.index[0].date()} -> {X.index[-1].date()} "
          f"({len(df) - len(X)} warmup rows dropped)")

    assert_no_lookahead(df, X)
    sanity_check_stress_periods(X)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    out_csv = os.path.join(DATA_DIR, "phase2_features.csv")
    X.to_csv(out_csv)
    print(f"  saved to {out_csv}")

    print("\nFeature summary:")
    print(X.describe().loc[["mean", "std", "min", "max"]].T.to_string(
        float_format=lambda v: f"{v: .4f}"))

    plot_overview(X, os.path.join(PLOT_DIR, "phase2_features_overview.png"))
    plot_stress_zoom(df, X, os.path.join(PLOT_DIR, "phase2_sanity_2020_2022.png"))
    print(f"\nPlots saved to {PLOT_DIR}")
    return X


if __name__ == "__main__":
    main()
