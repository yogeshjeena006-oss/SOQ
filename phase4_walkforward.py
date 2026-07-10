"""
Regime-Shift: Macro-Aware Tactical Asset Allocation Engine
Phase 4 — Walk-Forward Validation (leakage-free regime labels)

Phase 3 fit one HMM on the whole dataset — its labels are descriptive, not
tradable, because the model (and even the z-scoring) "saw" the future. This
phase produces a regime label series where the label for date T provably uses
no data after T.

The harness:
    1. Split the feature matrix into sequential windows: an initial training
       window (default 3 years = 756 trading days), then consecutive 6-month
       (126-day) test windows.
    2. Per window: fit StandardScaler on the TRAINING data only, fit a brand
       new HMM (from scratch — no reuse of the previous window's model) on
       the scaled TRAINING data only, then label the test window.
    3. Concatenate all test-window labels -> one continuous, leakage-free
       label series. Days inside the very first training window get no label
       at all: there is no honest way to label them.

EXPANDING vs ROLLING training window (readme asks for both + a verdict):
    * expanding — train on everything from the sample start up to the test
      window. More data every step -> stabler EM estimates, and (decisive
      here) rare regimes stay in the training set forever.
    * rolling  — train on only the most recent N years. Adapts faster if the
      market's structure changes, constant compute, but with a 3-year window
      an entire regime can vanish from training: 2021-2023 contains
      essentially zero Crisis days, so a rolling model heading into 2024
      would have to invent its "Crisis" state from calm data — the state
      names would silently stop meaning what we think they mean.
    => Crisis days are ~6.5% of the sample; keeping them all matters more
       than adapting to structural drift over one decade of one market.
       Default: expanding. (`scheme="rolling"` is implemented for robustness
       checks.)

DECODING — why NOT model.predict() here (subtle but real lookahead):
    predict() runs Viterbi, which returns the jointly most likely state PATH
    given the *entire* sequence passed in — so the state it assigns to day t
    is influenced by observations AFTER t (within the test window). That is
    smoothing, and it violates this phase's core requirement ("har din ka
    label sirf uss din tak ke past data se aaya ho"). Fine for Phase 3's
    descriptive picture; not fine here.
    Instead we decode with the FORWARD (filtered) recursion implemented in
    causal_filter_labels(): label(t) = argmax_s P(state_t = s | observations
    from the train start through t, model fit on training only). Strictly
    causal by construction — exactly what a live trader could have computed
    at the close of day t.

PROOF OF NO LOOKAHEAD (two independent layers):
    1. Structural asserts inside the split generator: every training range
       ends strictly before its test range begins; test windows tile the
       post-warmup sample without gaps or overlaps.
    2. Reconstruction test (the strong one): for sampled dates T, rerun the
       ENTIRE pipeline — features, splits, scaler, HMM fits, causal decoding
       — on a copy of the raw data truncated at T, and assert the label for
       T is identical. If any step anywhere peeked past T, truncation would
       change the answer. (Deterministic seeds + start-anchored windows make
       the runs comparable.)

Deliverable: walk_forward_hmm() -> leakage-free labels, plus the comparison
against Phase 3's all-data labels (they SHOULD differ — that difference is
the size of the lookahead illusion).
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from phase2_features import load_phase1, build_features
from phase3_hmm_regimes import (
    BLUE, CHART_STYLE, CRISIS_FEATURE, BULL_FEATURE, LABELS_CSV,
    REGIME_COLORS, draw_regime_bands, fit_hmm,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

TRAIN_DAYS = 756      # initial training window: ~3 years of trading days
TEST_DAYS = 126       # test window & step: ~6 months
SCHEME = "expanding"  # see docstring for the expanding-vs-rolling verdict
N_RESTARTS = 3        # per-window EM restarts (keep runtime sane)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
WF_LABELS_CSV = os.path.join(DATA_DIR, "phase4_walkforward_labels.csv")


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

def generate_windows(n: int, train_days: int = TRAIN_DAYS,
                     test_days: int = TEST_DAYS, scheme: str = SCHEME):
    """
    Yield (train_start, train_end, test_start, test_end) row positions.
    Ranges are half-open [start, end). Anchored at the sample start so the
    schedule is reproducible on truncated data (needed by the reconstruction
    proof).
    """
    assert scheme in ("expanding", "rolling")
    windows = []
    test_start = train_days
    while test_start < n:
        test_end = min(test_start + test_days, n)
        train_start = 0 if scheme == "expanding" else test_start - train_days
        windows.append((train_start, test_start, test_start, test_end))
        test_start = test_end

    # -- structural no-leakage asserts (readme requirement #4) -------------
    for tr_s, tr_e, te_s, te_e in windows:
        assert tr_e <= te_s, "training window must end before test begins"
        assert tr_s < tr_e and te_s < te_e
    # test windows tile the post-warmup sample: no gaps, no overlaps
    assert windows[0][2] == train_days and windows[-1][3] == n
    for prev, nxt in zip(windows, windows[1:]):
        assert prev[3] == nxt[2], "test windows must be contiguous"
    return windows


# --------------------------------------------------------------------------
# Causal decoding + state naming
# --------------------------------------------------------------------------

def _diag_variances(model) -> np.ndarray:
    """hmmlearn exposes covars_ as full (k,d,d) matrices even for diag."""
    c = np.asarray(model.covars_)
    return np.diagonal(c, axis1=1, axis2=2) if c.ndim == 3 else c


def causal_filter_labels(model, X_scaled: np.ndarray) -> np.ndarray:
    """
    Filtered decoding: state(t) = argmax_s P(state_t = s | obs_1..t).

    Forward recursion in log space:
        log a_1(s)  = log pi(s) + log B(s, x_1)
        log a_t(s)  = log B(s, x_t) + logsumexp_r[ log a_{t-1}(r) + log A(r,s) ]
    a_t only ever consumes observations up to t -> causal by construction
    (unlike Viterbi/predict(), which optimizes the whole path at once).
    """
    means = model.means_                    # (k, d), in scaled space
    var = _diag_variances(model)            # (k, d)
    k, d = means.shape

    # log emission likelihoods for every (day, state): diagonal Gaussians
    const = -0.5 * (d * np.log(2 * np.pi) + np.sum(np.log(var), axis=1))  # (k,)
    dev = X_scaled[:, None, :] - means[None, :, :]                        # (n,k,d)
    logB = const[None, :] - 0.5 * np.sum(dev ** 2 / var[None, :, :], axis=2)

    logA = np.log(model.transmat_ + 1e-300)
    log_alpha = np.log(model.startprob_ + 1e-300) + logB[0]
    states = np.empty(len(X_scaled), dtype=int)
    states[0] = int(np.argmax(log_alpha))
    for t in range(1, len(X_scaled)):
        log_alpha = logB[t] + logsumexp(log_alpha[:, None] + logA, axis=0)
        log_alpha -= logsumexp(log_alpha)   # renormalize to avoid underflow
        states[t] = int(np.argmax(log_alpha))
    return states


def name_states_from_model(model, feature_names) -> dict[int, str]:
    """
    Same naming rule as Phase 3 (highest vol_21 mean -> Crisis; highest
    mom_21 mean of the rest -> Bull; leftover -> Bear), but computed from the
    fitted Gaussian means directly. Two reasons: (a) it works even if a state
    decodes to zero training days, (b) z-scoring is a positive affine map, so
    the ordering of means is identical in scaled and raw space.
    """
    means = pd.DataFrame(model.means_, columns=list(feature_names))
    crisis = int(means[CRISIS_FEATURE].idxmax())
    rest = means.drop(index=crisis)
    bull = int(rest[BULL_FEATURE].idxmax())
    (bear,) = set(range(len(means))) - {crisis, bull}
    return {crisis: "Crisis", bull: "Bull", bear: "Bear"}


# --------------------------------------------------------------------------
# The walk-forward harness (Phase-4 deliverable)
# --------------------------------------------------------------------------

def walk_forward_hmm(X: pd.DataFrame, train_days: int = TRAIN_DAYS,
                     test_days: int = TEST_DAYS, scheme: str = SCHEME,
                     n_restarts: int = N_RESTARTS,
                     verbose: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """
    Leakage-free regime labels for every date after the initial training
    window. Returns (labels, window_log).
    """
    windows = generate_windows(len(X), train_days, test_days, scheme)
    pieces, log_rows = [], []

    for w, (tr_s, tr_e, te_s, te_e) in enumerate(windows):
        X_train = X.iloc[tr_s:tr_e]
        X_test = X.iloc[te_s:te_e]

        # date-level assert, on top of the positional ones (readme #4):
        # everything the model learns from predates every date it labels
        assert X_train.index.max() < X_test.index.min(), \
            "leak: training data must strictly predate the test window"

        # scaler: fit on TRAINING ONLY, applied to train+test (readme #2)
        scaler = StandardScaler().fit(X_train)
        # fresh HMM per window, trained on the training window only
        model = fit_hmm(scaler.transform(X_train), n_restarts=n_restarts,
                        verbose=False)
        mapping = name_states_from_model(model, X.columns)

        # causal (filtered) decode over train+test — all of it is data from
        # the PAST of each decoded day; emit labels for the test rows only
        states = causal_filter_labels(
            model, scaler.transform(pd.concat([X_train, X_test])))
        test_states = states[len(X_train):]
        pieces.append(pd.Series([mapping[s] for s in test_states],
                                index=X_test.index))

        counts = pd.Series([mapping[s] for s in test_states]).value_counts()
        log_rows.append({
            "window": w, "train_start": X_train.index[0].date(),
            "train_end": X_train.index[-1].date(),
            "test_start": X_test.index[0].date(),
            "test_end": X_test.index[-1].date(),
            "train_size": len(X_train),
            **{f"test_{r.lower()}_days": int(counts.get(r, 0))
               for r in ("Bull", "Bear", "Crisis")},
        })
        if verbose:
            print(f"  window {w:2d}: train {X_train.index[0].date()} -> "
                  f"{X_train.index[-1].date()} ({len(X_train):4d}d) | "
                  f"test {X_test.index[0].date()} -> {X_test.index[-1].date()}"
                  f" | {dict(counts)}")

    labels = pd.concat(pieces).rename("regime")
    assert labels.index.is_monotonic_increasing and labels.index.is_unique
    assert len(labels) == len(X) - train_days
    return labels, pd.DataFrame(log_rows)


# --------------------------------------------------------------------------
# Proof by reconstruction
# --------------------------------------------------------------------------

def assert_no_lookahead_by_reconstruction(df: pd.DataFrame,
                                          labels: pd.Series,
                                          sample_dates,
                                          verbose: bool = True,
                                          **wf_kwargs) -> None:
    """
    The strong guarantee: rerun the WHOLE pipeline (features -> splits ->
    scaler -> HMM -> causal decode) on raw data truncated at T, for sampled
    dates T, and demand the label for T is unchanged. Any lookahead anywhere
    in the chain would change the answer.
    """
    for t in sample_dates:
        t = labels.index[labels.index.get_indexer([pd.Timestamp(t)],
                                                  method="nearest")[0]]
        X_trunc = build_features(df.loc[:t])
        wf_trunc, _ = walk_forward_hmm(X_trunc, verbose=False, **wf_kwargs)
        assert wf_trunc.loc[t] == labels.loc[t], (
            f"LOOKAHEAD DETECTED: label at {t.date()} changed from "
            f"{labels.loc[t]!r} to {wf_trunc.loc[t]!r} when all later data "
            f"was removed")
        if verbose:
            print(f"  reconstruction check at {t.date()}: label "
                  f"{labels.loc[t]!r} unchanged when computed as-of {t.date()}"
                  f" — PASSED")


# --------------------------------------------------------------------------
# Comparison with the Phase-3 (all-data) labels
# --------------------------------------------------------------------------

def compare_with_fullsample(wf: pd.Series, full: pd.Series) -> None:
    common = wf.index.intersection(full.index)
    a, b = full.loc[common], wf.loc[common]
    agree = (a == b).mean()
    print(f"\nWalk-forward vs full-sample labels on {len(common)} common days:"
          f" agreement {agree:.1%}")
    print("\nConfusion matrix (rows = full-sample 'demo' fit, cols = "
          "walk-forward):")
    print(pd.crosstab(a, b).to_string())
    by_year = (a != b).groupby(a.index.year).mean()
    print("\nDisagreement rate by year (differences are EXPECTED — the "
          "full-sample fit\nknew the future, the walk-forward fit did not):")
    print(by_year.map(lambda v: f"{v:.1%}").to_string())


def plot_comparison(price: pd.Series, full: pd.Series, wf: pd.Series,
                    path: str) -> None:
    plt.rcParams.update(CHART_STYLE)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, labels, title in (
            (axes[0], full, "Phase 3 — full-sample fit (saw the future; demo)"),
            (axes[1], wf, "Phase 4 — walk-forward (leakage-free: each day "
                          "labeled using only its past)")):
        draw_regime_bands(ax, labels)
        p = price.loc[labels.index]
        ax.plot(p.index, p, color=BLUE, lw=1.0)
        ax.set_xlim(price.index[0], price.index[-1])
        ax.set_title(title, fontsize=11)
    axes[0].legend(handles=[Patch(color=c, alpha=0.35, label=r)
                            for r, c in REGIME_COLORS.items()],
                   loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Script entry point
# --------------------------------------------------------------------------

def main() -> pd.Series:
    print("Phase 4: walk-forward validation "
          f"(scheme={SCHEME}, train={TRAIN_DAYS}d, test/step={TEST_DAYS}d) ...")
    df = load_phase1()
    X = build_features(df)

    t0 = time.time()
    labels, window_log = walk_forward_hmm(X)
    print(f"  {len(window_log)} windows fit in {time.time() - t0:.1f}s; "
          f"labeled {len(labels)} days "
          f"({labels.index[0].date()} -> {labels.index[-1].date()}); "
          f"first {TRAIN_DAYS} days unlabeled by design (no honest label "
          f"exists for them)")
    print(f"  label counts: {dict(labels.value_counts())}")

    print("\nNo-lookahead proofs:")
    print("  structural asserts (train ends before test starts, contiguous "
          "tiling): PASSED during construction")
    assert_no_lookahead_by_reconstruction(
        df, labels, sample_dates=["2020-04-01", "2025-06-02"])

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    labels.to_csv(WF_LABELS_CSV)
    print(f"\nLabels saved to {WF_LABELS_CSV}")

    # comparison with Phase 3 (auto-generate its labels if missing)
    if not os.path.exists(LABELS_CSV):
        import phase3_hmm_regimes
        phase3_hmm_regimes.main()
    full = pd.read_csv(LABELS_CSV, index_col=0, parse_dates=True)["regime"]
    compare_with_fullsample(labels, full)

    plot_comparison(df["price_nifty"], full, labels,
                    os.path.join(PLOT_DIR, "phase4_walkforward_vs_fullsample.png"))
    print(f"\nPlot saved to {PLOT_DIR}\\phase4_walkforward_vs_fullsample.png")
    return labels


if __name__ == "__main__":
    main()
