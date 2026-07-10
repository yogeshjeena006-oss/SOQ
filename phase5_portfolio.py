"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
Phase 5 — Regime-Conditional Portfolio Optimization (cvxpy)

Given the walk-forward regime labels from Phase 4, compute an optimal target
portfolio for every day, where the *objective itself* depends on the regime:

    Bull   -> maximize the Sharpe ratio
    Bear   -> maximize expected return SUBJECT TO an annualized volatility cap
              (defensive: take return only where it doesn't buy extra risk)
    Crisis -> minimize portfolio variance (pure capital preservation)

cvxpy in one paragraph (the readme asks for this):
    You declare a variable (w = cp.Variable(3)), build an objective that cvxpy
    can *prove* convex under its DCP ruleset (e.g. cp.quad_form(w, Sigma) is
    convex because Sigma is PSD; mu @ w is linear), attach constraints as a
    plain list, and call .solve(). Our constraint set for weights:
        cp.sum(w) == 1          fully invested
        w >= 0                  long-only / no short selling (per the brief)
        w <= MAX_WEIGHT (0.60)  concentration cap per asset
    Convexity is the price of admission: it buys a guaranteed global optimum
    in milliseconds, with no starting point and no local minima.

The Sharpe trap (why Bull is NOT written as maximize(mu@w / sqrt(w'Σw))):
    A ratio of a linear over a concave function is not concave — cvxpy will
    (correctly) refuse it as non-DCP. The standard fix is a change of
    variables (Charnes-Cooper / Schaible transform): solve
        minimize   y' Σ y
        s.t.       (mu - rf)' y == 1,   y >= 0,   y_i <= 0.60 * sum(y)
    and recover w = y / sum(y). Because the weight constraints are
    scale-invariant (homogeneous), they survive the substitution as linear
    constraints in y. Feasible iff some capped long-only portfolio has
    positive excess return — when it isn't (no asset beats the risk-free
    rate), chasing Sharpe is meaningless anyway, and we fall back to the
    defensive Bear objective, then to min-variance (fallbacks are counted
    and reported, never silent).

Regime-conditional statistics with NO future data (readme #2):
    To solve for day t we need mu and Sigma *for the current regime*. We use
    only past data, in this order:
        1. days labeled with regime r inside the trailing EST_WINDOW=504
           trading days up to t          (preferred: recent + regime-specific)
        2. if that yields < MIN_REGIME_OBS=63 days: ALL past days labeled r
           (regimes like Crisis are rare — reach further back, still causal)
        3. if still too few (young label history): the whole trailing window
           unconditionally (causal, just not regime-specific yet)
    The regime labels themselves are Phase 4's walk-forward labels, so label
    AND statistics at t both derive purely from data available at t's close.
    Weights computed at t's close are therefore tradable from t+1 — Phase 6
    must (and will) apply them with that one-day execution lag.

    Note on inputs: optimization consumes SIMPLE returns (portfolio return
    is the weighted sum of simple returns — that identity is false for log
    returns, which are for time-aggregation, as established in Phase 1).

Solve schedule:
    Re-solve when the regime changes and every REFRESH_DAYS=21 trading days
    within a regime (statistics drift slowly; daily re-solving just adds
    estimation-noise wobble). Between solves the target is carried forward.

Deliverables: get_optimal_weights(regime, returns_window) -> weights (the
readme's requested function), a daily target-weight series for the whole
labeled sample, and the stacked-area composition chart.
"""

import os
import warnings

import cvxpy as cp
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from phase2_features import load_phase1
from phase3_hmm_regimes import CHART_STYLE, REGIME_COLORS, draw_regime_bands
from phase4_walkforward import WF_LABELS_CSV

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ASSETS = ["nifty", "gold", "bonds"]
TRADING_DAYS = 252
RF_ANNUAL = 0.06                      # ~Indian short rate; assumption, README'd
RF_DAILY = RF_ANNUAL / TRADING_DAYS

MAX_WEIGHT = 0.60                     # per-asset concentration cap
BEAR_VOL_CAP = 0.10                   # annualized vol ceiling in Bear
EST_WINDOW = 504                      # trailing stats window (~2 years)
MIN_REGIME_OBS = 63                   # need ~a quarter of regime days to trust stats
REFRESH_DAYS = 21                     # re-solve monthly within a regime
RIDGE = 1e-8                          # numerical PSD safety on sample cov

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
WEIGHTS_CSV = os.path.join(DATA_DIR, "phase5_target_weights.csv")

ASSET_COLORS = {"nifty": "#2a78d6", "gold": "#eda100", "bonds": "#1baf7a"}


# --------------------------------------------------------------------------
# The optimizer (Phase-5 deliverable)
# --------------------------------------------------------------------------

def _solve(problem: cp.Problem) -> bool:
    try:
        problem.solve()
    except cp.error.SolverError:
        return False
    return problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)


def _min_variance(mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray | None:
    w = cp.Variable(len(mu))
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, Sigma, assume_PSD=True)),
                      [cp.sum(w) == 1, w >= 0, w <= MAX_WEIGHT])
    return w.value if _solve(prob) else None


def _return_with_vol_cap(mu: np.ndarray, Sigma: np.ndarray,
                         vol_cap_annual: float) -> np.ndarray | None:
    w = cp.Variable(len(mu))
    daily_var_cap = vol_cap_annual ** 2 / TRADING_DAYS
    prob = cp.Problem(cp.Maximize(mu @ w),
                      [cp.sum(w) == 1, w >= 0, w <= MAX_WEIGHT,
                       cp.quad_form(w, Sigma, assume_PSD=True) <= daily_var_cap])
    return w.value if _solve(prob) else None


def _max_sharpe(mu: np.ndarray, Sigma: np.ndarray,
                rf_daily: float) -> np.ndarray | None:
    """Charnes-Cooper transform; see module docstring. w = y / sum(y)."""
    y = cp.Variable(len(mu), nonneg=True)
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, Sigma, assume_PSD=True)),
                      [(mu - rf_daily) @ y == 1,
                       y <= MAX_WEIGHT * cp.sum(y)])
    if not _solve(prob) or y.value is None or y.value.sum() <= 0:
        return None
    return y.value / y.value.sum()


def get_optimal_weights(regime: str, returns_window: pd.DataFrame,
                        rf_daily: float = RF_DAILY,
                        bear_vol_cap: float = BEAR_VOL_CAP,
                        ) -> tuple[pd.Series, str]:
    """
    The readme's requested function: current regime + a window of (simple,
    daily) returns to estimate from -> optimal weight vector.

    Returns (weights, method); method records which objective actually
    produced the weights ("bull_max_sharpe", "bear_vol_cap", "crisis_min_var"
    or a "*_fallback_*" chain entry), so fallbacks are auditable.
    """
    assets = list(returns_window.columns)
    mu = returns_window.mean().to_numpy()
    Sigma = returns_window.cov().to_numpy() + RIDGE * np.eye(len(assets))

    chain: list[tuple[str, np.ndarray | None]] = []
    if regime == "Bull":
        chain.append(("bull_max_sharpe", _max_sharpe(mu, Sigma, rf_daily)))
        chain.append(("bull_fallback_vol_cap",
                      _return_with_vol_cap(mu, Sigma, 1.5 * bear_vol_cap)))
    elif regime == "Bear":
        chain.append(("bear_vol_cap",
                      _return_with_vol_cap(mu, Sigma, bear_vol_cap)))
    elif regime == "Crisis":
        chain.append(("crisis_min_var", _min_variance(mu, Sigma)))
    else:
        raise ValueError(f"unknown regime {regime!r}")
    # universal last resort — min-variance is always feasible
    chain.append((f"{regime.lower()}_fallback_min_var",
                  _min_variance(mu, Sigma)))

    for method, w in chain:
        if w is not None:
            w = _tidy_weights(w)
            return pd.Series(w, index=assets), method
    raise RuntimeError("even min-variance failed — inspect the inputs")


def _tidy_weights(w: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """
    Crush solver round-off. Naive clip-then-renormalize is subtly wrong (the
    renormalization can push a capped asset back above the cap), so when the
    quick tidy still violates a bound we do the exact thing: project w onto
    the feasible set {sum=1, 0<=w<=MAX_WEIGHT} in the Euclidean sense.
    """
    v = np.clip(w, 0.0, MAX_WEIGHT)
    v = v / v.sum()
    if (v >= -tol).all() and (v <= MAX_WEIGHT + tol).all():
        return np.clip(v, 0.0, MAX_WEIGHT)
    x = cp.Variable(len(w))
    cp.Problem(cp.Minimize(cp.sum_squares(x - w)),
               [cp.sum(x) == 1, x >= 0, x <= MAX_WEIGHT]).solve()
    return np.clip(x.value, 0.0, MAX_WEIGHT)


# --------------------------------------------------------------------------
# Regime-conditional, causal statistics
# --------------------------------------------------------------------------

def select_estimation_window(t: pd.Timestamp, regime: str,
                             returns: pd.DataFrame, labels: pd.Series,
                             est_window: int = EST_WINDOW,
                             min_obs: int = MIN_REGIME_OBS,
                             ) -> tuple[pd.DataFrame, str]:
    """
    Pick the return sample for (t, regime) using ONLY data at or before t —
    the 3-step preference order from the module docstring.
    """
    past = returns.loc[:t]
    past_labels = labels.loc[:t]
    regime_days = past_labels.index[past_labels == regime]

    trailing = past.iloc[-est_window:]
    sel = trailing.loc[trailing.index.isin(regime_days)]
    if len(sel) >= min_obs:
        return sel, "trailing_regime"
    sel = past.loc[past.index.isin(regime_days)]
    if len(sel) >= min_obs:
        return sel, "all_past_regime"
    return trailing, "unconditional"


def build_target_weights(labels: pd.Series, returns: pd.DataFrame,
                         refresh_days: int = REFRESH_DAYS,
                         verbose: bool = True) -> pd.DataFrame:
    """
    Daily target-weight series over the labeled sample. Re-solves on regime
    change + monthly refresh; carries the target forward in between.
    """
    rows, methods, sources = [], [], []
    w_current: pd.Series | None = None
    prev_regime, since_solve, n_solves = None, 10 ** 9, 0

    for t in labels.index:
        regime = labels.loc[t]
        if regime != prev_regime or since_solve >= refresh_days:
            window, source = select_estimation_window(t, regime, returns, labels)
            w_current, method = get_optimal_weights(regime, window)
            n_solves += 1
            since_solve = 0
            methods.append(method)
            sources.append(source)
        rows.append(w_current.rename(t))
        prev_regime, since_solve = regime, since_solve + 1

    W = pd.DataFrame(rows)
    W["regime"] = labels
    assert not W.isna().any().any()
    assert np.allclose(W[ASSETS].sum(axis=1), 1.0)
    assert (W[ASSETS].to_numpy() >= -1e-9).all() and \
           (W[ASSETS].to_numpy() <= MAX_WEIGHT + 1e-9).all()

    if verbose:
        print(f"  {n_solves} optimizations across {len(W)} days "
              f"({(labels != labels.shift()).sum()} regime changes + monthly "
              f"refreshes)")
        print(f"  objective used: {pd.Series(methods).value_counts().to_dict()}")
        print(f"  stats source  : {pd.Series(sources).value_counts().to_dict()}")
    return W


# --------------------------------------------------------------------------
# Plot: stacked composition + regime strip
# --------------------------------------------------------------------------

def plot_weights(W: pd.DataFrame, path: str) -> None:
    plt.rcParams.update(CHART_STYLE)
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(13, 6.5), sharex=True,
        gridspec_kw={"height_ratios": [0.16, 1.0]})

    draw_regime_bands(ax0, W["regime"], alpha=0.55)
    ax0.set_yticks([])
    ax0.set_title("detected regime (walk-forward)", fontsize=10)
    ax0.legend(handles=[Patch(color=c, alpha=0.6, label=r)
                        for r, c in REGIME_COLORS.items()],
               loc="center left", bbox_to_anchor=(1.002, 0.5), frameon=False,
               fontsize=8)

    ax1.stackplot(W.index, [W[a].to_numpy() * 100 for a in ASSETS],
                  colors=[ASSET_COLORS[a] for a in ASSETS],
                  labels=[a.upper() for a in ASSETS], alpha=0.85, lw=0)
    ax1.set_ylim(0, 100)
    ax1.set_xlim(W.index[0], W.index[-1])
    ax1.set_ylabel("target weight (%)")
    ax1.set_title("regime-conditional target allocation "
                  "(cvxpy, per-asset cap 60%)", fontsize=11)
    ax1.legend(loc="center left", bbox_to_anchor=(1.002, 0.5), frameon=False,
               fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Script entry point
# --------------------------------------------------------------------------

def load_wf_labels() -> pd.Series:
    if not os.path.exists(WF_LABELS_CSV):
        import phase4_walkforward
        phase4_walkforward.main()
    return pd.read_csv(WF_LABELS_CSV, index_col=0, parse_dates=True)["regime"]


def main() -> pd.DataFrame:
    print("Phase 5: regime-conditional portfolio optimization ...")
    df = load_phase1()
    labels = load_wf_labels()

    # simple returns (portfolio math), columns renamed to plain asset names
    returns = df[[f"simpret_{a}" for a in ASSETS]]
    returns.columns = ASSETS

    W = build_target_weights(labels, returns)

    print("\nAverage target weights by regime (this is the strategy's "
          "personality):")
    avg = W.groupby("regime")[ASSETS].mean().loc[["Bull", "Bear", "Crisis"]]
    print((avg * 100).to_string(float_format=lambda v: f"{v:6.1f}%"))

    latest = W.iloc[-1]
    print(f"\n'Today' ({W.index[-1].date()}): regime={latest['regime']}, "
          "target = " + ", ".join(f"{a} {latest[a]:.1%}" for a in ASSETS))

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    W.to_csv(WEIGHTS_CSV)
    print(f"\nDaily target weights saved to {WEIGHTS_CSV}")

    plot_weights(W, os.path.join(PLOT_DIR, "phase5_weights_stacked.png"))
    print(f"Plot saved to {PLOT_DIR}\\phase5_weights_stacked.png")
    return W


if __name__ == "__main__":
    main()
