# Hybrid YouTube-stall forecasting pipeline

This folder contains the analysis pipeline for the **physics-informed hybrid**
approach to forecasting YouTube rebuffering from client-side 4G/LTE measurements.
It reproduces every table and figure in the hybrid results, from the published,
anonymised dataset in `../data/` — no raw logs required.

The hybrid approach predicts whether a stall will begin within the next **10 s or
30 s**, using four families of leakage-controlled features: radio KPIs,
burst-aware traffic features, player/QoE signals, and physics-inspired
buffer-dynamics features.

## Contents

```
hybrid_forecasting/
├── data/
│   ├── Updated_Buffering_Dataset_anonymised.csv   # 69,567 rows × 145 cols (anonymised)
│   ├── feature_sets.json                          # the feature groups per model
│   └── column_dictionary.csv                      # role of every column
├── DATA_DICTIONARY.md                             # full dataset documentation
└── pipeline/                                      # ← this folder
    ├── YouTube_Buffering_Dataset_and_Formulas.ipynb   # how the dataset was generated (needs the private raw logs)
    ├── _common.py                 # shared helpers (paths, splits, metrics, feature configurations)
    ├── 01_contribution_ladder.py  # tune LightGBM + evaluate each alternative feature-set configuration + logistic comparator
    ├── 02_confusion_significance.py  # rule baselines, confusion matrix, bootstrap CI on the improvement
    ├── 03_robustness_cv.py        # development chronological CV + leave-one-recording-out CV
    ├── 04_figures.py              # all figures
    ├── 05_buffer_ablation.py      # strictly nested buffer-dynamics ablation (Experiment B); reuses 01's tuned params
    ├── requirements.txt
    └── results/                   # JSON results + PNG figures (committed as reference outputs)
```

`_common.py` locates the dataset by a relative path (`../data/`), so the pipeline
runs as-is from inside this folder with no configuration.

## Reproduce the results

Run from inside the `pipeline/` folder, in order:

```bash
pip install -r requirements.txt
python 01_contribution_ladder.py       # ~3-5 min (Optuna tuning, both horizons)
python 02_confusion_significance.py
python 03_robustness_cv.py             # ~3-5 min (leave-one-recording-out)
python 04_figures.py
python 05_buffer_ablation.py           # nested buffer ablation (must run after 01; reuses its tuned params)
```

Outputs land in `results/`:
`ladder_results.json`, `analysis_results.json`, `robustness_results.json`,
`buffer_ablation.json`,
and `fig_ladder_ap.png`, `fig_pr_10.png`, `fig_pr_30.png`, `fig_cm_10.png`, `fig_cm_30.png`.
A fixed seed (`SEED = 42`) makes runs reproducible. The committed `results/` are
reference outputs; the scripts overwrite them on each run.

## Data provenance and privacy

- The dataset in `../data/` is **anonymised**: no GPS, no cell identifiers, no
  exact timestamps. Calendar dates are replaced by `day_index` (1-7, order
  preserved for the chronological split) and recordings by `recording_id`
  (1-20). Session IDs are integer pseudonyms with no published key.
- `YouTube_Buffering_Dataset_and_Formulas.ipynb` documents how the features were
  derived from the raw drive-test logs. The raw logs are **not** published
  (they contain location and cell information); the anonymised CSV above is the
  shared artefact, and scripts 01-05 reproduce all results from it alone.

## Evaluation protocol

- **Split:** development (earlier days) vs an exploratory test set (the latest
  days), via the `split` column (`day_index`-ordered).
- **Tuning:** LightGBM is tuned with Optuna on development chronological folds
  only; the test set is used once.
- **Thresholds:** operating thresholds are chosen on out-of-fold development
  predictions (recall ≥ 0.80), then applied unchanged to the test set.
- **Metrics:** Average Precision (AP) as the primary score, plus AUROC, and
  event-level measures (event detection rate, median lead time, false alarms per
  hour). Because the exploratory test set has been examined during development,
  the **development cross-validation and leave-one-recording-out** results in
  `03_robustness_cv.py` are reported as the uncontaminated estimates alongside it.

## Alternative feature-set configurations

Results are presented as a set of **alternative feature-set configurations**
(network baseline; network + traffic; network + player; player + buffer; and the
full hybrid of all four families). These configurations are **not nested**, so
the feature counts are non-monotonic and the comparison shows how configurations
perform relative to one another — it does **not** isolate each family's
independent marginal contribution, which would require a strictly cumulative
ablation. The paired bootstrap tests only the full hybrid against the network
baseline. The buffer-dynamics family is partly mechanical (a stall *is* the
buffer emptying); the strictly nested ablation below quantifies its contribution.

(The script is named `01_contribution_ladder.py` and writes `ladder_results.json`
/ `fig_ladder_ap.png` for filename continuity; "ladder" there is a legacy label
for these alternative feature-set configurations.)

## Nested buffer-dynamics ablation

`05_buffer_ablation.py` adds the strictly nested comparison the configurations
above cannot provide, isolating the marginal contribution of the
buffer-dynamics family conditional on all other features:

- **Experiment A** — radio + traffic only, no player, no buffer (73 features).
- **Experiment B** — full hybrid minus **all** buffer-derived features (98).
- **Full** — combined hybrid (128).
- **Buffer marginal contribution = Full − B**, reported per horizon.

The "buffer-derived features" removed for Experiment B are all 30 features that
encode buffer state: the 6 `Buffer ahead` measurements (grouped with player/QoE
in the configuration table) together with the 24 physics buffer-dynamics features
(slope, replenishment, time-to-empty and deficit at several windows), so the full
set of 128 drops to 98.

It reuses the hyperparameters tuned in `01` (read from `ladder_results.json`),
so every row is directly comparable with the committed ladder and no number is
re-tuned. Run `01` first, then `python 05_buffer_ablation.py`; output is
`results/buffer_ablation.json`.

Result (held-out exploratory test): the buffer-dynamics family contributes
**+0.11 AP at the 10 s horizon** but only **+0.026 AP at 30 s**. The short-horizon
forecast is therefore substantially a buffer-exhaustion forecast (the
"restatement of the target" effect), whereas the 30 s result is carried by the
radio/traffic signals and is essentially unchanged when all buffer features are
removed (0.871 → 0.845). The player/QoE (non-buffer) family adds ≈0 at both
horizons.
