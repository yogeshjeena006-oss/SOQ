"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
Phase 6 — Final Backtest (with transaction costs, against benchmarks)

Turns the Phase-5 daily target weights into a portfolio simulation and
answers the only question that matters: would the regime strategy have beaten
doing something simple?

Mechanics (each one is a correctness decision, so they are spelled out):

  * EXECUTION LAG — the regime label for day t is known at t's close (Phase 4
    made it causal). We trade AT the close of day t, so the new weights earn
    returns from day t+1 onward. The holdings that earn day t's return were
    decided strictly before day t: there is no same-day information loop.

  * REBALANCE ONLY ON REGIME CHANGE (the readme's rule) — between changes the
    weights are NOT pinned to target; they drift with relative performance:
        h_i(t+1) = h_i(t) * (1 + r_i(t)) / (1 + r_p(t)),
    which is what actually happens to an untouched portfolio (winners grow
    into bigger shares; the sum stays exactly 1).

  * TRANSACTION COSTS — every rebalance pays  cost = TC * sum_i |target_i -
    drifted_i|  (both legs of the trade, i.e. total traded value, per the
    brief), deducted from portfolio value at the moment of the trade. The
    initial move from cash into the market is charged the same way for every
    strategy. Base case TC = 10 bps (the conservative end of the brief's
    5-10 bps); 0 / 5 / 10 bps are reported side by side.

  * BENCHMARKS on the identical dates, costs and engine:
      - "60/40"        : 60% Nifty / 40% bonds, rebalanced QUARTERLY (63
                         trading days). We rebalance it (rather than pure
                         buy-and-hold) because a drifting 60/40 stops being
                         60/40 within a couple of years — quarterly is the
                         standard institutional treatment. Stated per brief.
      - "Equal-weight" : 1/3 each asset, also rebalanced quarterly.

  * METRICS — CAGR, annualized vol, Sharpe and Sortino (vs the same 6% p.a.
    risk-free rate used in Phase 5; Sortino's denominator is downside
    deviation below rf), max drawdown, Calmar (CAGR / |MaxDD|), total &
    annualized turnover, number of rebalances.

  * ENGINE SELF-TEST — before touching real data, the engine must reproduce
    hand-computed values on a toy example (drift arithmetic, turnover of a
    known rebalance, cost application). Runs on every execution; dies loudly
    if the accounting is ever broken.

Known limitations (for the README):
  * AGG's official close prints ~2am IST; daily accounting mixes NSE and US
    close times, so INR-realizable returns differ slightly from these.
  * Single backtest path, no bootstrap/confidence intervals — treat the
    metric differences as estimates, not proofs.
"""

import os
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from phase2_features import load_phase1
from phase3_hmm_regimes import CHART_STYLE, REGIME_COLORS, draw_regime_bands
from phase5_portfolio import ASSETS, RF_DAILY, TRADING_DAYS, WEIGHTS_CSV

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

TC_BASE = 0.0010          # 10 bps per unit of traded value (conservative end)
TC_GRID = (0.0, 0.0005, 0.0010)
BENCH_REBAL_DAYS = 63     # quarterly rebalance for both benchmarks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOT_DIR = os.path.join(BASE_DIR, "plots")

STRAT_COLORS = {"Dynamic Regime": "#2a78d6", "60/40": "#1baf7a",
                "Equal-weight": "#eda100"}


# --------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------

def run_backtest(returns: pd.DataFrame, events: dict, tc: float
                 ) -> tuple[pd.Series, dict]:
    """
    Simulate one strategy.

    returns : daily SIMPLE returns, one column per asset (dates ascending)
    events  : {date -> target weight ndarray}; trading happens at that
              date's CLOSE, so the new weights first earn the NEXT day's
              return (see module docstring on the execution lag)
    tc      : proportional cost per unit of total traded value

    Returns (equity_curve, stats) where equity starts at 1.0 before the
    initial buy and stats carries turnover/rebalance accounting.
    """
    dates = returns.index
    R = returns.to_numpy()
    h = None                      # holdings (weights) entering the day
    V = 1.0
    total_turnover, n_rebalances = 0.0, 0
    equity = np.empty(len(dates))

    for i, t in enumerate(dates):
        if h is not None:         # earn today's return with yesterday's weights
            r = R[i]
            day_ret = float(h @ r)
            V *= 1.0 + day_ret
            h = h * (1.0 + r) / (1.0 + day_ret)      # natural drift

        if t in events:           # trade at today's close
            target = events[t]
            turn = 1.0 if h is None else float(np.abs(target - h).sum())
            h = target.astype(float).copy()
            V *= 1.0 - tc * turn
            total_turnover += turn
            n_rebalances += 1

        equity[i] = V
        if h is not None:
            assert abs(h.sum() - 1.0) < 1e-9, "weights must stay fully invested"

    curve = pd.Series(equity, index=dates, name="equity")
    years = (len(dates) - 1) / TRADING_DAYS
    return curve, {"total_turnover": total_turnover,
                   "annual_turnover": total_turnover / years,
                   "n_rebalances": n_rebalances}


def _self_test() -> None:
    """The engine must reproduce hand-computed numbers on a toy tape."""
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    rets = pd.DataFrame([[0.0, 0.0], [0.10, 0.0], [0.0, 0.10]],
                        index=dates, columns=["A", "B"])
    ev = {dates[0]: np.array([0.5, 0.5])}

    curve, stats = run_backtest(rets, ev, tc=0.0)
    # A: 0.5 -> 0.55; B: 0.5 -> 0.55  =>  V = 1.10 exactly
    assert np.isclose(curve.iloc[-1], 1.10) and stats["n_rebalances"] == 1

    # add a rebalance back to 50/50 at close of day 2 (after A's +10% drift
    # leaves h = [0.55, 0.50]/1.05); known turnover = 2 * |0.5238... - 0.5|
    ev2 = {dates[0]: np.array([0.5, 0.5]), dates[1]: np.array([0.5, 0.5])}
    tc = 0.0010
    curve2, stats2 = run_backtest(rets, ev2, tc=tc)
    expected_turn = 2 * abs(0.55 / 1.05 - 0.5)
    expected_final = (1 - tc) * 1.05 * (1 - tc * expected_turn) * 1.05
    assert np.isclose(stats2["total_turnover"], 1.0 + expected_turn)
    assert np.isclose(curve2.iloc[-1], expected_final)
    print("  engine self-test PASSED (drift, turnover and cost arithmetic "
          "match hand-computed values)")


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def compute_metrics(curve: pd.Series, stats: dict) -> dict:
    rets = curve.pct_change().dropna()
    years = len(rets) / TRADING_DAYS
    cagr = (curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    excess = rets - RF_DAILY
    sharpe = excess.mean() / rets.std() * np.sqrt(TRADING_DAYS)
    downside = np.sqrt(np.mean(np.square(np.minimum(excess, 0.0))))
    sortino = (excess.mean() / downside * np.sqrt(TRADING_DAYS)
               if downside > 0 else np.inf)
    dd = curve / curve.cummax() - 1.0
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.inf
    return {"CAGR": cagr, "Ann. vol": vol, "Sharpe": sharpe,
            "Sortino": sortino, "Max drawdown": max_dd, "Calmar": calmar,
            "Turnover p.a.": stats["annual_turnover"],
            "Rebalances": stats["n_rebalances"]}


def format_metrics_table(metrics: dict[str, dict]) -> pd.DataFrame:
    tbl = pd.DataFrame(metrics)
    pct_rows = ["CAGR", "Ann. vol", "Max drawdown"]
    out = tbl.copy().astype(object)
    for r in tbl.index:
        for c in tbl.columns:
            v = tbl.loc[r, c]
            if r in pct_rows:
                out.loc[r, c] = f"{v:8.2%}"
            elif r == "Rebalances":
                out.loc[r, c] = f"{int(v):8d}"
            else:
                out.loc[r, c] = f"{v:8.2f}"
    return out


# --------------------------------------------------------------------------
# Strategy event schedules
# --------------------------------------------------------------------------

def dynamic_events(W: pd.DataFrame) -> dict:
    """Initial buy + a trade at the close of every regime-change day."""
    regimes = W["regime"]
    change = regimes.ne(regimes.shift())
    change.iloc[0] = True
    return {t: W.loc[t, ASSETS].to_numpy(dtype=float)
            for t in W.index[change]}


def periodic_events(dates: pd.DatetimeIndex, target: dict,
                    every: int = BENCH_REBAL_DAYS) -> dict:
    w = np.array([target.get(a, 0.0) for a in ASSETS], dtype=float)
    return {dates[i]: w for i in range(0, len(dates), every)}


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_equity_curves(curves: dict[str, pd.Series], regimes: pd.Series,
                       tc_bps: float, path: str) -> None:
    plt.rcParams.update(CHART_STYLE)
    fig, (ax0, ax1, ax2) = plt.subplots(
        3, 1, figsize=(13, 9), sharex=True,
        gridspec_kw={"height_ratios": [0.12, 1.0, 0.45]})

    draw_regime_bands(ax0, regimes, alpha=0.55)
    ax0.set_yticks([])
    ax0.set_title("detected regime (walk-forward)", fontsize=10)
    ax0.legend(handles=[Patch(color=c, alpha=0.6, label=r)
                        for r, c in REGIME_COLORS.items()],
               loc="center left", bbox_to_anchor=(1.002, 0.5),
               frameon=False, fontsize=8)

    for name, curve in curves.items():
        ax1.plot(curve.index, curve, lw=1.6, color=STRAT_COLORS[name],
                 label=name)
        ax1.annotate(f"x{curve.iloc[-1]:.2f}",
                     (curve.index[-1], curve.iloc[-1]),
                     textcoords="offset points", xytext=(6, -3),
                     color=STRAT_COLORS[name], fontsize=9)
    ax1.set_title(f"growth of 1 unit, net of {tc_bps:.0f} bps costs",
                  fontsize=11)
    ax1.legend(loc="upper left", frameon=False)

    for name, curve in curves.items():
        dd = (curve / curve.cummax() - 1.0) * 100
        ax2.plot(dd.index, dd, lw=1.2, color=STRAT_COLORS[name])
    ax2.set_title("drawdown (%)", fontsize=10)

    ax2.set_xlim(regimes.index[0], regimes.index[-1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cost_impact(curves_by_tc: dict[float, pd.Series], path: str) -> None:
    """Dynamic strategy under 0 / 5 / 10 bps — an ordered (sequential) set."""
    plt.rcParams.update(CHART_STYLE)
    ramp = {0.0: "#86b6ef", 0.0005: "#2a78d6", 0.0010: "#104281"}
    fig, ax = plt.subplots(figsize=(13, 5))
    for tc, curve in curves_by_tc.items():
        ax.plot(curve.index, curve, lw=1.6, color=ramp[tc],
                label=f"{tc * 1e4:.0f} bps  (final x{curve.iloc[-1]:.2f})")
    gross, net = curves_by_tc[0.0], curves_by_tc[TC_BASE]
    ax.fill_between(gross.index, gross, net, color="#86b6ef", alpha=0.25,
                    lw=0)
    drag = (gross.iloc[-1] / net.iloc[-1]) ** (
        TRADING_DAYS / max(len(gross) - 1, 1)) - 1
    ax.set_title("Dynamic Regime strategy — transaction-cost drag "
                 f"(shaded gap; ≈{drag * 1e4:.0f} bps per year at "
                 f"{TC_BASE * 1e4:.0f} bps per trade)", fontsize=11)
    ax.legend(loc="upper left", frameon=False)
    ax.set_xlim(gross.index[0], gross.index[-1])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Script entry point
# --------------------------------------------------------------------------

def load_weights() -> pd.DataFrame:
    if not os.path.exists(WEIGHTS_CSV):
        import phase5_portfolio
        phase5_portfolio.main()
    return pd.read_csv(WEIGHTS_CSV, index_col=0, parse_dates=True)


def main() -> pd.DataFrame:
    print("Phase 6: full backtest vs benchmarks ...")
    _self_test()

    df = load_phase1()
    W = load_weights()
    returns = df.loc[W.index, [f"simpret_{a}" for a in ASSETS]]
    returns.columns = ASSETS

    schedules = {
        "Dynamic Regime": dynamic_events(W),
        "60/40": periodic_events(W.index, {"nifty": 0.60, "bonds": 0.40}),
        "Equal-weight": periodic_events(W.index, {a: 1 / 3 for a in ASSETS}),
    }
    print(f"  window: {W.index[0].date()} -> {W.index[-1].date()} "
          f"({len(W)} trading days)")
    print("  rebalance events: " +
          ", ".join(f"{k}={len(v)}" for k, v in schedules.items()) +
          f" (benchmarks quarterly, every {BENCH_REBAL_DAYS} trading days)")

    # headline run (net of TC_BASE) + gross run for the comparison the
    # readme asks for, + the dynamic strategy across the whole cost grid
    metrics_net, metrics_gross, curves_net = {}, {}, {}
    for name, ev in schedules.items():
        curve_net, stats_net = run_backtest(returns, ev, TC_BASE)
        curve_gross, stats_gross = run_backtest(returns, ev, 0.0)
        curves_net[name] = curve_net
        metrics_net[name] = compute_metrics(curve_net, stats_net)
        metrics_gross[name] = compute_metrics(curve_gross, stats_gross)

    dyn_by_tc = {tc: run_backtest(returns, schedules["Dynamic Regime"], tc)[0]
                 for tc in TC_GRID}

    print(f"\n=== Results NET of {TC_BASE * 1e4:.0f} bps costs ===")
    print(format_metrics_table(metrics_net).to_string())
    print("\n=== Results WITHOUT costs (gross) ===")
    print(format_metrics_table(metrics_gross).to_string())

    print("\nCost sensitivity — final wealth multiple of the Dynamic "
          "strategy:")
    for tc, curve in dyn_by_tc.items():
        print(f"  tc = {tc * 1e4:3.0f} bps -> x{curve.iloc[-1]:.3f}")

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    pd.DataFrame(metrics_net).to_csv(os.path.join(DATA_DIR,
                                                  "phase6_metrics_net.csv"))
    pd.DataFrame(curves_net).to_csv(os.path.join(DATA_DIR,
                                                 "phase6_equity_curves.csv"))
    plot_equity_curves(curves_net, W["regime"], TC_BASE * 1e4,
                       os.path.join(PLOT_DIR, "phase6_equity_curves.png"))
    plot_cost_impact(dyn_by_tc,
                     os.path.join(PLOT_DIR, "phase6_cost_impact.png"))
    print(f"\nSaved: data\\phase6_metrics_net.csv, "
          f"data\\phase6_equity_curves.csv and 2 plots in plots\\")
    return pd.DataFrame(metrics_net)


if __name__ == "__main__":
    main()
