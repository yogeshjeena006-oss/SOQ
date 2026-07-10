"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
Phase 1 — Data Pipeline

Pulls daily price data for a small multi-asset universe (equity / gold / bonds)
plus India VIX, aligns everything onto one common date index, and converts
prices to returns (log returns primary).

Key design decisions (the "why"):

1. TICKERS — the universe is India-centric (the strategy trades from an Indian
   macro point of view), so we prefer INR-denominated NSE-listed instruments
   where Yahoo Finance has enough clean history. Fallbacks to US ETFs (GLD /
   AGG) are documented as *proxies* — they are USD-denominated, so their
   returns include an implicit USD/INR exposure for an Indian investor.

2. DATE ALIGNMENT — the master calendar is the *Nifty trading calendar* (days
   where ^NSEI has a price). Rationale: the strategy is anchored to the Indian
   market and India VIX only exists on NSE trading days. Any asset that did
   not trade on a given NSE day (e.g. a US ETF during a US holiday, or a
   low-volume NSE ETF with a data gap) is forward-filled — its last known
   price is still the best available estimate of its value that day.
   Forward-fill is capped (FFILL_LIMIT days) so a long data outage cannot
   silently fabricate weeks of flat prices; anything still missing after the
   capped ffill is dropped.

3. NaN POLICY — (a) leading rows before *all* series exist are dropped (we
   need a complete cross-section for regime features later); (b) interior
   holes are forward-filled as above — note this creates a legitimate 0 log
   return on the filled day and puts the "catch-up" move on the next traded
   day, which is standard practice; (c) the first return row (undefined by
   construction) is dropped.

4. LOG RETURNS PRIMARY — r_t = ln(P_t / P_{t-1}). Log returns are additive
   across time (sum of daily log returns = log return of the period), which
   makes the rolling-window momentum features in Phase 2 clean sums instead
   of messy compounding products. Simple returns are also included for
   comparison (and Phase 6's portfolio arithmetic will use simple returns,
   because *portfolio* returns aggregate across assets, not time).

5. VIX IS A LEVEL, NOT AN ASSET — India VIX is not investable here; it is a
   market-state variable. We keep its raw level as a column and do not
   compute returns for it.

6. SOURCE-DATA GLITCH REPAIR — free data (Yahoo) contains corporate-action
   errors: GOLDBEES.NS is shown at 1/100th of its true level for two days in
   Dec-2019 (a misapplied unit split). A repair step detects short "jump >5x
   then snap back" runs and replaces them with the last good price; a jump
   that does not snap back raises an error instead of guessing. Without this,
   the return series would contain a fake +/-460% day that would dominate
   every volatility estimate and hallucinate a Crisis regime.

Usage:
    python phase1_data_pipeline.py          # runs the pipeline + saves plots
    from phase1_data_pipeline import load_data
    df = load_data()                        # the Phase-1 deliverable

Output DataFrame (date-indexed, no NaNs):
    price_<asset>   adjusted close per asset
    logret_<asset>  daily log return per asset          <- primary
    simpret_<asset> daily simple return per asset       <- for comparison
    vix             India VIX level
"""

import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

import matplotlib
matplotlib.use("Agg")  # headless-safe: we save figures to files
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# Asset universe: logical name -> Yahoo Finance ticker.
# Chosen after a data-availability + quality probe (2026-07-07):
#   - GOLDBEES.NS : INR gold ETF, clean daily data since 2014 (one 2-day
#                   split-adjustment artifact in Dec-2019, auto-repaired below).
#   - AGG         : US aggregate bond ETF, used as a *proxy* for bonds. Every
#                   Indian gilt ETF on Yahoo failed quality checks — SETF10GILT
#                   prints 23%-113% annualised "volatility" during 2016-2020
#                   (thin-trading noise around NAV; a real 10y gilt runs ~4-7%)
#                   and is only clean from 2021 (too short); LTGILTBEES starts
#                   2018 with a 167-day hole; NETFLTGILT is delisted.
ASSET_TICKERS = {
    "nifty": "^NSEI",        # Equity — Nifty 50 index (INR, price index)
    "gold":  "GOLDBEES.NS",  # Gold   — Nippon India Gold BeES ETF (INR)
    "bonds": "AGG",          # Bonds  — iShares US Aggregate Bond ETF (USD, proxy)
}
VIX_TICKER = "^INDIAVIX"

# Honest-limitations notes, printed by load_data and destined for the README.
DATA_NOTES = {
    "nifty": "^NSEI is a *price* index (excludes dividends), while the ETFs' "
             "adjusted closes include distributions — a small consistency caveat.",
    "gold":  "GOLDBEES's violent early-2026 prints (±7-11% days) were verified "
             "genuine against GLD (which itself fell 10.8% on 2026-01-30); the "
             "extra amplitude is real premium/discount swing around NAV.",
    "bonds": "AGG is a USD proxy for Indian bonds (no usable INR gilt ETF data): "
             "(a) its INR-investor return embeds USD/INR moves we do not model; "
             "(b) its close prints at ~2am IST *after* the NSE close of the same "
             "calendar date — Phase 2 features must lag bond data by one day to "
             "avoid lookahead.",
}

START = "2015-01-01"   # ~11 years: covers 2016 (demonetisation), 2020 (COVID), 2022
FFILL_LIMIT = 5        # max consecutive trading days we are willing to forward-fill

REPAIR_FACTOR = 5.0    # a >5x one-day level jump that reverts = data error
REPAIR_MAX_RUN = 5     # only auto-repair runs this short; longer ones -> hard fail

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")


# --------------------------------------------------------------------------
# Download helpers
# --------------------------------------------------------------------------

def _download_close(ticker: str, start: str = START) -> pd.Series:
    """Download the (auto-adjusted) daily close for one ticker as a Series."""
    df = yf.download(ticker, start=start, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for ticker {ticker!r}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):          # yfinance MultiIndex quirk
        close = close.iloc[:, 0]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close.dropna().rename(ticker)


def _repair_split_artifacts(price: pd.Series, name: str = "?",
                            verbose: bool = True) -> pd.Series:
    """
    Neutralize short runs where the price level jumps by more than
    REPAIR_FACTOR (up or down) and then reverts to the pre-jump level.

    That pattern is the signature of a misapplied split / corporate-action
    adjustment in the source data — e.g. Yahoo shows GOLDBEES.NS at exactly
    1/100th of its true level on 2019-12-19/20 (its unit split, applied to the
    wrong two days). No broad index/ETF ever really moves 5x in a day and
    snaps straight back. Bad days are replaced with the last good price, so
    their return becomes ~0 and the glitch never reaches the return series.

    A >REPAIR_FACTOR jump that does NOT revert within REPAIR_MAX_RUN days is
    something else (a genuinely unadjusted split) — we refuse to guess and
    raise, because silently corrupted prices would poison every later phase.

    LOOKAHEAD FLAG (from the final audit; kept deliberately, documented in
    the README): the *decision* that a day is a bad print peeks up to
    REPAIR_MAX_RUN days ahead to see whether the level snaps back. A live
    system could not do this on the glitch day itself — it would rely on its
    vendor's real-time error filters instead. The replacement *value* is the
    last PAST good price (no future information), the rule only ever fires
    on data errors (2 days out of ~2,800 here, both fake 100x moves), and
    removing fake prices grants no foresight about real returns — but in a
    strict accounting, this cleaning step is not causally reproducible
    day-by-day, so it is flagged rather than hidden.
    """
    logp = np.log(price.to_numpy(dtype=float))
    thr = np.log(REPAIR_FACTOR)
    bad = np.zeros(len(logp), dtype=bool)
    last_good = 0
    i = 1
    while i < len(logp):
        if abs(logp[i] - logp[last_good]) > thr:    # level broke vs last good day
            j = i
            while j < len(logp) and abs(logp[j] - logp[last_good]) > thr:
                j += 1                              # extend run until level reverts
            if j < len(logp) and (j - i) <= REPAIR_MAX_RUN:
                bad[i:j] = True                     # j itself is good again
                last_good = j
                i = j + 1
                continue
            raise RuntimeError(
                f"{name}: price level jumps >{REPAIR_FACTOR}x at "
                f"{price.index[i].date()} and does not revert within "
                f"{REPAIR_MAX_RUN} days — looks like an unadjusted split; "
                f"inspect the source data manually.")
        last_good = i
        i += 1
    if bad.any():
        repaired = price.copy()
        repaired[bad] = np.nan
        repaired = repaired.ffill()
        if verbose:
            days = ", ".join(str(d.date()) for d in price.index[bad])
            print(f"  REPAIRED {name}: {int(bad.sum())} bad price(s) "
                  f"[{days}] — split-artifact jump, replaced with last good price")
        return repaired
    return price


# --------------------------------------------------------------------------
# Core pipeline
# --------------------------------------------------------------------------

def load_data(start: str = START,
              asset_tickers: dict | None = None,
              vix_ticker: str = VIX_TICKER,
              verbose: bool = True) -> pd.DataFrame:
    """
    Phase-1 deliverable: download, align and return the clean dataset.

    Returns a date-indexed DataFrame with price_*, logret_*, simpret_* columns
    per asset plus the India VIX level — guaranteed NaN-free.
    """
    tickers = asset_tickers or ASSET_TICKERS

    # -- 1. Download raw close prices (+ repair source-data glitches) ------
    raw = {}
    for name, ticker in tickers.items():
        raw[name] = _repair_split_artifacts(
            _download_close(ticker, start), name, verbose)
        if verbose:
            s = raw[name]
            print(f"  downloaded {name:<6s} ({ticker:<11s}): {len(s):5d} rows, "
                  f"{s.index[0].date()} -> {s.index[-1].date()}")
    vix = _repair_split_artifacts(
        _download_close(vix_ticker, start), "vix", verbose)
    if verbose:
        print(f"  downloaded vix    ({vix_ticker:<11s}): {len(vix):5d} rows, "
              f"{vix.index[0].date()} -> {vix.index[-1].date()}")

    # -- 2. Align on the Nifty (NSE) trading calendar ---------------------
    # Master calendar = days where the Indian equity market actually traded.
    master_index = raw["nifty"].index

    prices = pd.DataFrame(index=master_index)
    for name, series in raw.items():
        # Reindex onto NSE days, then bridge short gaps (foreign holidays /
        # missing rows) with a *capped* forward-fill using the last known price.
        prices[f"price_{name}"] = series.reindex(master_index).ffill(limit=FFILL_LIMIT)
    prices["vix"] = vix.reindex(master_index).ffill(limit=FFILL_LIMIT)

    # -- 3. Drop rows that are still incomplete ---------------------------
    # This removes (a) the head before every series exists, (b) anything a
    # capped ffill could not bridge. We report what was dropped.
    n_before = len(prices)
    prices = prices.dropna()
    if verbose:
        print(f"  aligned on NSE calendar: {n_before} days -> {len(prices)} "
              f"complete days after dropna ({n_before - len(prices)} dropped)")

    # -- 4. Returns --------------------------------------------------------
    df = prices.copy()
    for name in tickers:
        p = df[f"price_{name}"]
        df[f"logret_{name}"] = np.log(p / p.shift(1))   # primary
        df[f"simpret_{name}"] = p.pct_change()          # comparison only
    df = df.iloc[1:]  # first row has undefined returns

    # -- 5. Sanity checks --------------------------------------------------
    assert not df.isna().any().any(), "final DataFrame must be NaN-free"
    assert df.index.is_monotonic_increasing and df.index.is_unique

    if verbose:
        for name, note in DATA_NOTES.items():
            if name in tickers:
                print(f"  NOTE [{name}]: {note}")
    return df


# --------------------------------------------------------------------------
# Plots (visual sanity checks)
# --------------------------------------------------------------------------

def plot_prices(df: pd.DataFrame, path: str) -> None:
    """One subplot per asset price series, plus the India VIX level."""
    assets = [c.removeprefix("price_") for c in df.columns if c.startswith("price_")]
    fig, axes = plt.subplots(len(assets) + 1, 1, figsize=(11, 2.6 * (len(assets) + 1)),
                             sharex=True)
    for ax, name in zip(axes, assets):
        ax.plot(df.index, df[f"price_{name}"], lw=0.9)
        ax.set_title(f"{name.upper()} — adjusted close ({ASSET_TICKERS.get(name, '?')})",
                     fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    axes[-1].plot(df.index, df["vix"], lw=0.9, color="tab:red")
    axes[-1].set_title(f"INDIA VIX — level ({VIX_TICKER})", fontsize=10, loc="left")
    axes[-1].grid(alpha=0.3)
    fig.suptitle("Phase 1 — price series (aligned, NSE calendar)", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_returns(df: pd.DataFrame, path: str) -> None:
    """One subplot per asset: daily log returns."""
    assets = [c.removeprefix("logret_") for c in df.columns if c.startswith("logret_")]
    fig, axes = plt.subplots(len(assets), 1, figsize=(11, 2.6 * len(assets)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), assets):
        ax.plot(df.index, df[f"logret_{name}"], lw=0.5)
        ax.set_title(f"{name.upper()} — daily log returns", fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    fig.suptitle("Phase 1 — daily log returns", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Script entry point
# --------------------------------------------------------------------------

def main() -> pd.DataFrame:
    print("Phase 1: downloading and building the dataset ...")
    df = load_data()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    # Persist so later phases don't need to re-download.
    out_csv = os.path.join(DATA_DIR, "phase1_clean_data.csv")
    df.to_csv(out_csv)

    print(f"\nFinal dataset: {df.shape[0]} days x {df.shape[1]} columns, "
          f"{df.index[0].date()} -> {df.index[-1].date()}")
    print(f"Saved to {out_csv}\n")
    print(df.head(3).to_string())

    # Log vs simple returns: numerically almost identical at daily horizon —
    # show that explicitly (max absolute divergence over the whole sample).
    print("\nLog vs simple daily returns (they diverge only for big moves):")
    for name in ASSET_TICKERS:
        diff = (df[f"simpret_{name}"] - df[f"logret_{name}"]).abs()
        print(f"  {name:<6s} max |simple - log| = {diff.max():.5f} "
              f"(on {diff.idxmax().date()})")

    plot_prices(df, os.path.join(PLOT_DIR, "phase1_prices.png"))
    plot_returns(df, os.path.join(PLOT_DIR, "phase1_returns.png"))
    print(f"\nPlots saved to {PLOT_DIR}")
    return df


if __name__ == "__main__":
    main()
