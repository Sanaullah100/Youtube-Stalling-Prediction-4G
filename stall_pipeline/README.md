# Radio-KPI YouTube Stall Prediction — Analysis Pipeline

Reproducible pipeline for predicting YouTube buffering (stalls) from 4G/LTE radio
KPIs, using leakage-controlled temporal features, a tuned XGBoost model, SHAP
explainability, and pre-stall lead-time analysis.

**Student ID 771952 · University of Hull.** Data collected with the author's
*Field Expert* Android app (see `DATA_DICTIONARY`).

## What it does

Running `run_all.py` reproduces the dissertation's Track-1 results. It uses the
raw recordings when `DATA_ROOT` contains them, and otherwise falls back
automatically to the published anonymised CSV, so it runs from the public
release. (Exact p-values and frozen operating points depend on library versions;
the reported conclusions are stable.)

Research-question numbers below follow the final dissertation (RQ1–RQ4 for this
detection track; the hybrid-forecasting RQ5 lives in `hybrid_forecasting/`).
Output-file prefixes keep their original names for continuity — the mapping is
noted in the table.

| Research question | Output |
|---|---|
| RQ1 — XGBoost vs baselines B1/B2/B3 **and a logistic-regression linear ML baseline**; radio-only vs full | `results/tables/rq1_*` |
| RQ2 — which KPIs, at which second (SHAP) | `results/tables/rq2_*`, `figures/rq2_*` |
| RQ2b — logistic-regression importance (standardised coefficients + permutation), cross-check on SHAP | `results/tables/rq2b_*`, `figures/rq2b_*` |
| Physics-informed features — full vs full+physics (Shannon capacity, z-score, slope); confusion matrices | `results/tables/physics_feature_comparison`, `confusion_counts`; `figures/cm_*` |
| EDA — buffering rate vs slope and z-score of SINR / RSRP | `results/figures/eda_slope_buffering`, `eda_zscore_buffering` |
| EDA — empirical Shannon check: buffering vs SINR level and Shannon capacity | `results/figures/eda_shannon_validation` |
| RQ3 — temporal features vs instantaneous (t-1) | `results/tables/rq4_*` *(legacy prefix)* |
| RQ4 — pre-stall lead-time: retrospective Precision@Recall=0.8, **plus** episode-level early warning at independently frozen per-horizon thresholds (episode recall, median lead + IQR, false-alert seconds/hour) | `results/tables/rq5_*`, `figures/rq5_*` *(legacy prefix)* |
| Error analysis & sensitivity | `results/tables/err_*`, `sensitivity_*` |

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configure & run

1. To run on the raw recordings, edit `DATA_ROOT` in `config.py` to point at your
   recordings folder. To reproduce from the public release, do nothing — when no
   zips are found under `DATA_ROOT`, the pipeline loads the published anonymised
   CSV at `config.DATA_CSV` automatically.
2. Run the whole pipeline:

```bash
python run_all.py
```

Tables are written to `results/tables/` (CSV) and figures to `results/figures/` (PNG).
`results/best_params.json` records the tuned hyper-parameters.

Individual stages can also be run alone, e.g. `python -m src.data_loader`.

## Design choices (reproducibility)

- **Leakage control** — every feature uses only past values (`shift >= 1`); the
  value at time *t* is never used.
- **Temporal split** — earliest 70% of sessions train, latest 30% test (no future leakage).
- **Tuning** — Optuna on time-ordered CV *inside the training set only*; the full
  model is tuned once and its parameters reused for all feature-set/horizon
  comparisons, so differences reflect the data, not re-tuning.
- **Seed** — fixed (`config.SEED = 42`) across NumPy, Python and XGBoost.
- **Registered window** — 3 seconds (`config.WINDOW`); a 3/10/15 s sweep is reported
  as a sensitivity analysis.
- **Physics-informed features** — a Shannon spectral-efficiency signal from SINR
  (`CAP = log2(1 + 10^(SINR/10))`), plus per-KPI z-score (standardised deviation of the
  latest value from its recent baseline) and slope (per-second rate of change), all
  leakage-safe. They are kept separate from the base set, so the main results reproduce;
  a dedicated section compares `full` vs `full + physics` (re-tuned for fairness) and reports
  whether precision improves, with confusion matrices for both. The slope-vs-buffering EDA
  figure shows stall rate rising as SINR/RSRP fall.
- **Logistic-regression comparator** — a standardised, L2-regularised, class-balanced
  logistic regression is fitted on the same features/split. It is reported in RQ1 as a
  *linear* ML baseline (does the gradient boosting's non-linearity earn its keep?) and in
  RQ2b as an importance cross-check on SHAP (sign-aware standardised coefficients +
  permutation importance, aggregated per KPI). Because the KPIs are collinear
  (DL–UL r≈0.98), single raw coefficients are unstable; importance is therefore read at
  the KPI level and triangulated with permutation and SHAP, not off individual terms. `C`
  is chosen by CV F1 and saved to `results/logreg_best_C.json`.

## Labels

Ground truth comes from the YouTube IFrame Player API (`onStateChange`), not from
network measurements: `BUFFERING` = player state 3 after the first frame
(mid-playback rebuffer ≥ 1 s); start-up buffering is excluded. Labels are therefore
independent of the radio/throughput features.

## Privacy (before publishing data)

`python -m src.anonymize <input> <output>` strips precise GPS and cell identifiers
from the exported recordings. Review the output before any public release.

## Layout

```
config.py            all settings (paths, window, seed, horizons)
run_all.py           orchestrator — runs every stage
src/
  data_loader.py     Stage 1  load & clean
  features.py        Stage 2  leakage-controlled features, feature sets, split
  baselines.py       Stage 3  B1 / B2 / B3
  model.py           Stage 4  XGBoost + Optuna tuning
  logistic.py        Stage 4b logistic-regression comparator (RQ1 baseline + RQ2b importance)
  physics.py         Stage 4c physics-informed features comparison, slope-vs-buffering EDA, confusion matrix
  evaluate.py        Stage 5  metrics, Precision@Recall, session-aligned Wilcoxon
  explain.py         Stage 6  SHAP (RQ2)
  leadtime.py        Stage 7  pre-stall models (RQ4): frozen per-horizon thresholds, median lead, false-alert/h
  error_analysis.py  Stage 8  false alerts, threshold & feature-subset sensitivity
  anonymize.py       privacy step for data release
results/             tables/ and figures/ (generated)
```
