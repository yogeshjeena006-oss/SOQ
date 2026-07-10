# Regime-Shift: Macro-Aware Tactical Asset Allocation Engine

A quant-finance capstone that detects the Indian equity market's hidden
**regime** — Bull, Bear or Crisis — with a Gaussian Hidden Markov Model fit
strictly walk-forward (no lookahead anywhere in the chain), switches a
Nifty 50 / gold / bonds portfolio between **regime-specific convex-optimized
allocations** (cvxpy: max-Sharpe in Bull, volatility-capped return in Bear,
minimum-variance in Crisis), and backtests the result against 60/40 and
equal-weight benchmarks with turnover-based transaction costs. The central
engineering theme is **leakage discipline**: every stage ships an executable
proof that no date's output used data from after that date.

![Equity curves](plots/phase6_equity_curves.png)

## Results (2019-02-08 → 2026-07-07, net of 10 bps costs)

| | Dynamic Regime | 60/40 | Equal-weight |
|---|---|---|---|
| CAGR | 9.73% | 7.97% | **12.01%** |
| Annualized vol | 11.21% | 10.64% | 8.83% |
| Sharpe (rf = 6%) | 0.35 | 0.21 | **0.65** |
| Sortino | 0.47 | 0.28 | **0.90** |
| Max drawdown | −17.95% | −23.64% | **−15.68%** |
| Calmar | 0.54 | 0.34 | **0.77** |
| Turnover p.a. | 4.52× | 0.28× | 0.32× |

*(Numbers frozen as of 2026-07-07; rerunning re-downloads fresh data and will
shift them slightly.)*

**The honest reading.** Against its natural benchmark the machinery works:
the regime strategy beats **60/40 on every metric**, and in March 2020 its
drawdown was a shallow dip while 60/40 fell 23.6% — the walk-forward HMM,
trained on data ending 2020-02-24, recognized COVID as a Crisis in real time
(113 of the next 126 days) and the portfolio was already defensive
(10% equity / 60% bonds). **Equal-weight still won the full period**, not by
being smarter but by permanently holding ⅓ gold through gold's historic
2024-25 run; the dynamic strategy also stayed defensive too long after 2020,
and its own worst drawdown came in the 2026 gold correction after the
trailing expected-return estimates had chased gold. Crash protection is real;
expected-return estimation remains the weakest link of any mean-variance
system.

The regime detector's output over the decade (full-sample demo fit vs the
tradable walk-forward labels):
![Walk-forward vs full-sample regimes](plots/phase4_walkforward_vs_fullsample.png)

## How it works

```
Phase 1  data pipeline      yfinance -> aligned daily prices + log returns (+ India VIX)
Phase 2  features           trailing momentum / realized vol / VIX / drawdown (causal, proven)
Phase 3  HMM (demo)         3-state Gaussian HMM on the full sample; states named by their stats
Phase 4  walk-forward       expanding-window refits + causal filtered decoding -> honest labels
Phase 5  optimization       per-regime cvxpy portfolios from regime-conditional past-only stats
Phase 6  backtest           rebalance on regime change, costs, drift, benchmarks, metrics
```

Each `phaseN_*.py` is runnable standalone (later phases auto-generate any
missing upstream artifacts) and re-verifies its own correctness checks on
every run. `regime_shift_capstone.ipynb` runs the whole chain top to bottom.

## Key design decisions (and why)

- **Why 3 regimes, not 2 or 4?** Two states would merge "grinding, choppy
  market" with "panic" — but those demand *different portfolios* (a vol-capped
  carry stance vs outright capital preservation), which is the whole point of
  the project. Four-plus states strain a diagonal-Gaussian HMM on ~2.5k
  observations and stop mapping onto nameable economic conditions. The fitted
  model justifies three empirically: the transition matrix shows a clean
  ladder (Bull ↔ Bear ↔ Crisis with **zero** direct Bull↔Crisis transitions),
  and the three states separate crisply in volatility (9% / 15% / 34%
  annualized). A BIC/AIC state-count sweep is listed as future work.
- **Why these features?** Momentum (5/21/63-day trailing sums of log returns)
  captures trend direction across horizons; realized volatility (same
  windows) plus **India VIX** captures stress — implied vol spikes instantly
  in crashes while a 21-day realized window takes days (visible in the 2020
  sanity plot), so they complement; drawdown from the 252-day high is the
  Crisis fingerprint. Features use only Nifty + VIX so the US-listed bond
  proxy's late close cannot leak into state detection, and 8 dimensions keeps
  the HMM estimable.
- **Why log returns as the primary series?** They are additive across time,
  so rolling momentum features are simple window sums. Portfolio arithmetic
  (Phases 5-6) uses simple returns instead, because cross-sectional
  aggregation (`portfolio return = Σ wᵢrᵢ`) is only true for simple returns.
- **Why an expanding (not rolling) training window?** Crisis days are ~6.5%
  of the sample; a rolling 3-year window over 2021-2023 contains essentially
  none, so a rolling model would have to invent its "Crisis" state from calm
  data. Keeping all rare-event history beats adapting to structural drift
  over a single decade. (`scheme="rolling"` is implemented for robustness
  checks.)
- **Why filtered decoding instead of `predict()` in the walk-forward?**
  `predict()` is Viterbi — it optimizes the state *path* given the entire
  sequence, so a day's label is influenced by later days in the same test
  window. Phase 4 decodes with the causal forward recursion
  (`P(state_t | observations ≤ t)`), which is what a live trader could
  actually have computed at that close.
- **Why is Bull's objective not literally `maximize Sharpe`?** A
  linear-over-concave ratio is not convex — cvxpy correctly refuses it. Bull
  uses the Charnes-Cooper change of variables (minimize `y'Σy` subject to
  `(μ−rf)'y = 1`, recover `w = y/Σy`); the long-only and 60%-cap constraints
  survive the substitution because they are scale-invariant. Fallbacks
  (vol-capped return, then min-variance) are counted and were never needed.
- **Why 10 bps transaction cost?** The brief allows 5-10 bps on traded value;
  10 bps is the conservative end and roughly matches an all-in cost for
  liquid Indian ETFs / index futures (spread + fees, no market impact
  modeled). Charged on both legs of every rebalance, including each
  strategy's initial buy; 0 / 5 / 10 bps are reported side by side — the drag
  on this strategy is ≈45 bps/year (final wealth ×2.02 gross → ×1.96 net).
- **Why rebalance benchmarks quarterly?** A never-rebalanced 60/40 stops
  being 60/40 within a couple of years; quarterly is the standard
  institutional treatment and makes the benchmarks pay costs through the
  same engine.

## No-lookahead guarantees

The project's #1 risk gets executable proofs, not promises:

1. **Features** (`phase2_features.py`): all windows are trailing;
   `assert_no_lookahead()` recomputes the features from data truncated at
   sampled dates and asserts bit-for-bit equality with the full matrix.
2. **Labels** (`phase4_walkforward.py`): per-window scaler + fresh-HMM refits
   with structural asserts on every split (training strictly predates test;
   test windows tile without gaps), causal filtered decoding, and a
   **reconstruction test** that reruns the entire pipeline on data truncated
   at date T and demands T's label is unchanged.
3. **Weights** (`phase5_portfolio.py`): regime-conditional μ/Σ from
   `.loc[:t]` only; the backtest (`phase6_backtest.py`) applies weights with
   a one-day execution lag, so the holdings earning any day's return were
   fixed strictly before that day.
4. **Kept & flagged** (final audit): the Phase-1 split-artifact repair
   classifies a price as a bad print by checking whether the level snaps
   back within 5 days — not causally reproducible on the glitch day itself.
   It fires only on data errors (two fake 100× prints in GOLDBEES), replaces
   them with *past* values, and grants no foresight about real returns.
5. Phase 3's full-sample fit (scaler + HMM) is **demo-only** and feeds
   nothing downstream — Phases 5-6 consume only the walk-forward labels.

## Setup & run

```powershell
python -m venv .venv                                  # Python 3.11-3.13
.venv\Scripts\python -m pip install -r requirements.txt

# everything, as a notebook (VS Code can run it directly via ipykernel;
# for browser Jupyter: pip install notebook, then jupyter notebook)
#   -> open regime_shift_capstone.ipynb, Run All          (~3-5 min)

# or as scripts — each phase standalone, later phases pull what they need
.venv\Scripts\python phase6_backtest.py               # full chain via cached CSVs
.venv\Scripts\python phase1_data_pipeline.py          # or step by step: 1..6
```

Outputs land in `data/` (CSV artifacts per phase) and `plots/` (all charts).
The original assignment brief is preserved in `project_brief.md`.

## Known limitations

- **Bond proxy**: AGG is a US aggregate bond ETF standing in for Indian
  government bonds — every Indian gilt ETF on Yahoo failed data-quality
  checks (e.g. SETF10GILT prints 23-113% annualized "volatility" pre-2021
  from thin trading). AGG's return embeds USD/INR for an Indian investor, and
  its close prints ~2 a.m. IST, so daily accounting mixes NSE and US close
  times (features deliberately exclude bond data for this reason).
- **^NSEI is a price index** (excludes dividends) while the ETFs' adjusted
  closes include distributions — equity performance is mildly understated.
- **Estimation noise**: expected returns from trailing daily windows are the
  noisiest input in the system; the 2026 drawdown (gold-chasing) is that
  limitation materializing. Shrinkage estimators are the natural next step.
- **Single backtest path** — no bootstrap or regime-resampled confidence
  intervals; metric differences are estimates, not proofs.
- **Costs are stylized**: flat 10 bps, no market impact, slippage, borrow or
  taxes; execution assumed at the close of the signal day.
- **Regime flicker**: occasional 1-2-day label flips add turnover; a minimum
  dwell-time or hysteresis filter would reduce it (future work, listed with
  BIC state-count selection and shrinkage μ/Σ).
- **Source data is free data** (Yahoo Finance), with documented repairs; a
  production system would use a vendor feed with real-time error filtering.
