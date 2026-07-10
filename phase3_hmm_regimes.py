"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
Phase 3 — HMM Regime Classifier (Bull / Bear / Crisis)

Fits a 3-state Gaussian Hidden Markov Model on the Phase-2 feature matrix and
turns the anonymous hidden states into *named*, economically meaningful
regimes.

Why an HMM (and not, say, k-means)?
    Market regimes are persistent: tomorrow is overwhelmingly likely to be in
    the same regime as today. An HMM models exactly that — each day the market
    sits in a hidden state that emits the observed features, and a transition
    matrix controls how states persist/switch. Clustering ignores time order;
    the HMM's transition matrix is the whole point (Phase 5/6 trade on regime
    *changes*, and Phase 6's costs depend on how often regimes flip).

covariance_type — "diag" vs "full" (the readme asks for the trade-off):
    * "full"  : each state learns a full 8x8 covariance (36 free params per
                state, 108 total). It can represent within-state correlation
                between features — but our features are *deliberately*
                redundant (three momentum windows, three vol windows), so the
                within-state correlation is huge, the covariance matrices sit
                close to singular, and EM with ~2.5k observations happily
                overfits or collapses a state onto a handful of days.
    * "diag"  : each state learns only 8 variances. It wrongly assumes
                features are independent within a state (so correlated
                features "double count" evidence), but estimation is stable,
                never singular, and the regimes it finds are driven by feature
                *levels* — which is what we want economically.
    => Start with "diag" (we do, and hmmlearn's min_covar floor adds further
       protection). Try "full" only as a robustness check with fewer,
       de-correlated features.

Scaling:
    Features are z-scored with StandardScaler so no single feature's units
    dominate the Gaussian likelihood (VIX lives in [9, 84], momentum in
    [-0.5, 0.3]).
    *** DEMO-ONLY SHORTCUT, flagged loudly: the scaler AND the HMM here are
    fit on the FULL sample, so today's labels use statistics computed from
    future data. Fine for exploring what the model finds; NOT valid for
    backtesting. Phase 4 refits scaler + HMM inside each walk-forward
    training window so every label only uses the past. ***

State naming (implemented as logic, never hardcoded state numbers —
EM assigns state indices arbitrarily, so index 0 means nothing):
    1. Crisis = state with the highest average vol_21
    2. Bull   = of the remaining states, the one with the highest average mom_21
    3. Bear   = the leftover state

Deliverables: fitted model, named per-day regime labels (saved to CSV for the
Phase-4 comparison), transition matrix + plain-language reading of it, and a
price chart with regime-colored background bands.
"""

import os
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from phase2_features import load_phase1, build_features

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

N_STATES = 3
COVARIANCE_TYPE = "diag"      # see module docstring for the diag-vs-full case
N_RESTARTS = 5                # EM is init-sensitive: fit 5 seeds, keep best LL
N_ITER = 500
CRISIS_FEATURE = "vol_21"     # naming rule 1: highest mean here -> Crisis
BULL_FEATURE = "mom_21"       # naming rule 2: highest mean here -> Bull

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
LABELS_CSV = os.path.join(DATA_DIR, "phase3_regime_labels.csv")

# Regime colors = status roles (light washes under the price line)
REGIME_COLORS = {"Bull": "#0ca30c", "Bear": "#fab219", "Crisis": "#d03b3b"}
BLUE, INK, INK2 = "#2a78d6", "#0b0b0b", "#52514e"


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def fit_hmm(X_scaled: np.ndarray, n_states: int = N_STATES,
            covariance_type: str = COVARIANCE_TYPE,
            n_restarts: int = N_RESTARTS, verbose: bool = True) -> GaussianHMM:
    """
    Fit a Gaussian HMM with several random EM restarts and keep the one with
    the best in-sample log-likelihood (EM only finds local optima; different
    seeds can land on genuinely different solutions).
    """
    best_model, best_ll = None, -np.inf
    for seed in range(n_restarts):
        model = GaussianHMM(n_components=n_states,
                            covariance_type=covariance_type,
                            n_iter=N_ITER, tol=1e-4, random_state=seed)
        model.fit(X_scaled)
        ll = model.score(X_scaled)
        if verbose:
            conv = "converged" if model.monitor_.converged else "NOT converged"
            print(f"  restart seed={seed}: log-likelihood={ll:,.1f} ({conv})")
        if ll > best_ll:
            best_model, best_ll = model, ll
    assert best_model is not None and best_model.monitor_.converged, \
        "EM failed to converge on every restart — increase n_iter"
    return best_model


def name_states(labels: np.ndarray, X_raw: pd.DataFrame) -> dict[int, str]:
    """
    Map arbitrary state indices -> {"Bull","Bear","Crisis"} from what each
    state *is* (its average features), never from its index:
        Crisis = highest mean vol_21; Bull = highest mean mom_21 of the rest;
        Bear = the leftover.
    Computed on raw (unscaled) features — means are interpretable and the
    ordering is identical either way.
    """
    means = X_raw.groupby(labels).mean()
    crisis = means[CRISIS_FEATURE].idxmax()
    rest = means.drop(index=crisis)
    bull = rest[BULL_FEATURE].idxmax()
    (bear,) = [s for s in means.index if s not in (crisis, bull)]
    return {crisis: "Crisis", bull: "Bull", bear: "Bear"}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def regime_summary(labels: pd.Series, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Per-regime feature means + occupancy + persistence (in days)."""
    spells = (labels != labels.shift()).cumsum()
    spell_len = labels.groupby(spells).agg(["first", "size"])
    out = X_raw.groupby(labels.to_numpy())[
        ["mom_21", "mom_63", "vol_21", "vix", "dd_252"]].mean()
    out["days"] = labels.value_counts()
    out["share"] = out["days"] / len(labels)
    out["avg_spell_days"] = spell_len.groupby("first")["size"].mean()
    return out.loc[["Bull", "Bear", "Crisis"]]


def transition_report(model: GaussianHMM, mapping: dict[int, str]) -> pd.DataFrame:
    """Transition matrix with named rows/cols + a plain-language reading."""
    names = [mapping[i] for i in range(model.n_components)]
    T = pd.DataFrame(model.transmat_, index=names, columns=names)
    order = ["Bull", "Bear", "Crisis"]
    T = T.loc[order, order]

    print("\nTransition probability matrix  P(tomorrow's regime | today's):")
    print(T.map(lambda p: f"{p:8.4f}").to_string())
    print("\nHow to read it (each row sums to 1):")
    for r in order:
        stay = T.loc[r, r]
        expected = 1.0 / max(1.0 - stay, 1e-12)
        moves = ", ".join(f"{T.loc[r, c]:.2%} to {c}" for c in order if c != r)
        print(f"  {r:<6s}: stays put {stay:.2%} of days "
              f"(typical spell ~{expected:.0f} trading days); {moves}")
    return T


# --------------------------------------------------------------------------
# Plot: price with regime-colored background
# --------------------------------------------------------------------------

CHART_STYLE = {
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb", "axes.grid": True,
    "grid.color": "#e1e0d9", "axes.edgecolor": "#c3c2b7",
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": "#898781", "ytick.color": "#898781",
    "axes.titlelocation": "left", "axes.titlecolor": INK2,
}


def draw_regime_bands(ax, labels: pd.Series, alpha: float = 0.18) -> None:
    """One axvspan per contiguous regime spell (not per day)."""
    spells = (labels != labels.shift()).cumsum()
    for _, spell in labels.groupby(spells):
        ax.axvspan(spell.index[0], spell.index[-1],
                   color=REGIME_COLORS[spell.iloc[0]], alpha=alpha, lw=0)


def plot_regime_overlay(price: pd.Series, labels: pd.Series, path: str,
                        title: str) -> None:
    """Nifty price with regime-colored background bands."""
    plt.rcParams.update(CHART_STYLE)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    draw_regime_bands(ax, labels)
    ax.plot(price.index, price, color=BLUE, lw=1.1)
    ax.set_xlim(price.index[0], price.index[-1])
    ax.set_title(title, fontsize=11)
    ax.legend(handles=[Patch(color=c, alpha=0.35, label=r)
                       for r, c in REGIME_COLORS.items()],
              loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Script entry point
# --------------------------------------------------------------------------

def main() -> tuple[GaussianHMM, pd.Series]:
    print("Phase 3: fitting the Gaussian HMM regime classifier ...")
    df = load_phase1()
    X = build_features(df)

    print(f"  feature matrix: {X.shape[0]} days x {X.shape[1]} features")
    print("  WARNING: scaler + HMM fit on the FULL sample (demo). Labels are "
          "descriptive, not tradable —\n           Phase 4 refits both inside "
          "walk-forward training windows to remove this lookahead.")

    # z-score so every feature speaks with comparable volume
    scaler = StandardScaler().fit(X)          # <- full-sample fit: demo only
    X_scaled = scaler.transform(X)

    model = fit_hmm(X_scaled)

    # Viterbi decode (predict = most likely state PATH given the whole series)
    states = model.predict(X_scaled)
    mapping = name_states(states, X)
    labels = pd.Series([mapping[s] for s in states], index=X.index,
                       name="regime")

    print("\nPer-regime profile (raw feature means — this is what earned "
          "each state its name):")
    summary = regime_summary(labels, X)
    print(summary.to_string(float_format=lambda v: f"{v: .4f}"))

    transition_report(model, mapping)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    labels.to_frame().assign(state=states).to_csv(LABELS_CSV)
    print(f"\nLabels saved to {LABELS_CSV}")

    plot_regime_overlay(
        df.loc[X.index, "price_nifty"], labels,
        os.path.join(PLOT_DIR, "phase3_regime_overlay.png"),
        "Phase 3 — Nifty 50 with HMM regimes (full-sample fit, demo)")
    print(f"Plot saved to {PLOT_DIR}\\phase3_regime_overlay.png")
    return model, labels


if __name__ == "__main__":
    main()
