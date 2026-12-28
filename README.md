# YouTube Stall Prediction in 4G Networks

Predicting YouTube playback stalls (rebuffering) from **device-side** 4G/LTE
measurements, using gradient boosting and explainable AI. This repository
accompanies an MSc dissertation (University of Hull) and contains a **new,
self-collected dataset** and **analysis pipelines** that reproduce the
dissertation's results from the published anonymised data. The raw drive-test
recordings (which contain GPS and cell identifiers) are not distributed; both
pipelines run on the released anonymised files. Exact p-values and frozen
operating points depend on library versions, but the reported conclusions are
stable.

**Repository:** https://github.com/Sanaullah100/Youtube-Stalling-Prediction-4G

The work has two complementary tracks:

| Track | Task | Dataset | Pipeline |
|-------|------|---------|----------|
| **1. Radio-KPI detection** | Detect a stall in the **current** second from radio KPIs (concurrent detection), tuned XGBoost + SHAP | `data/combined_timeline_anonymised.csv` (29 cols) | `stall_pipeline/` |
| **2. Physics-informed hybrid forecasting** | **Forecast** a stall **10 s / 30 s ahead** using radio + burst-aware traffic + player + physics buffer-dynamics features, tuned LightGBM | `hybrid_forecasting/data/Updated_Buffering_Dataset_anonymised.csv` (145 cols) | `hybrid_forecasting/pipeline/` |

Both tracks use the **same primary drive-test campaign**. Track 1 answers *can
device-side radio KPIs flag a stall as it happens, and which KPIs matter?* Track 2
is the dissertation's headline contribution: *physics-inspired features generate a
richer dataset that pushes the task forward to genuine early warning.*

---

## What this is

Streaming video is the dominant use of mobile networks, and mid-playback
rebuffering is the most damaging factor for quality of experience. This project
asks whether the measurements a phone already reports can **anticipate a stall**,
using only past observations (strict leakage control), and explains the
predictions.

The data are **primary**: they were collected by the researcher with a
purpose-built Android application, on the researcher's **own device and consumer
mobile subscription**, during ordinary travel. Measurement is consumer-side and
device-based; no operator network-side systems or privileged data were used.

---

## Repository layout

```
.
├── data/
│   └── combined_timeline_anonymised.csv    # Track 1 dataset (radio-KPI detection, 29 cols)
├── stall_pipeline/                          # Track 1 pipeline (XGBoost + SHAP) — see its README
│   ├── config.py  run_all.py  src/  requirements.txt  README.md
│
├── hybrid_forecasting/                      # Track 2 — self-contained
│   ├── data/
│   │   ├── Updated_Buffering_Dataset_anonymised.csv   # 145 cols (69,567 rows)
│   │   ├── feature_sets.json
│   │   └── column_dictionary.csv
│   ├── pipeline/                            # Track 2 pipeline (LightGBM; alternative feature-set configurations) — see its README
│   │   ├── _common.py  01..04 scripts  requirements.txt  README.md
│   │   ├── YouTube_Buffering_Dataset_and_Formulas.ipynb
│   │   └── results/                         # reference JSON + figures
│   └── DATA_DICTIONARY.md                   # 145-column hybrid dataset
│
├── DATA_DICTIONARY.md                       # Track 1 dataset (29 columns)
├── LICENSE                                  # MIT (code)
└── README.md                               # this file
```

---

## The datasets

Both are anonymised products of one drive-test campaign:

| | Track 1 (detection) | Track 2 (hybrid forecasting) |
|---|---|---|
| File | `data/combined_timeline_anonymised.csv` | `hybrid_forecasting/data/Updated_Buffering_Dataset_anonymised.csv` |
| Rows | 69,639 (1 Hz) | 69,567 (1 Hz) |
| Columns | 29 (raw KPIs + player state) | 145 (17 metadata + 128 engineered features) |
| Target | `State = BUFFERING` now | stall onset within 10 s / 30 s |
| Dictionary | [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`hybrid_forecasting/DATA_DICTIONARY.md`](hybrid_forecasting/DATA_DICTIONARY.md) |

| Shared campaign facts | |
|---|---|
| Period / place | 28 Oct – 4 Nov 2026, Riyadh, Saudi Arabia (during mobility) |
| Network | A major Saudi 4G/LTE operator (**anonymised**), Band B3 predominant, Wi-Fi disabled |
| Device | Samsung Galaxy S21 (SM-G991B), Android 12 |
| Content | Two public YouTube videos, fixed 1440p, ~5-minute cycles |
| Core KPIs | RSRP, RSRQ, SINR, CQI, DL throughput, UL throughput (all client-side) |

### Privacy / anonymisation

Before release, precise **GPS coordinates** and all **cell identifiers** (Cell ID,
PCI, EARFCN, ARFCN — including those embedded in handover event text) were removed,
and the **operator is not named**. No device identifiers (IMEI, IMSI, MSISDN) are
present.

Both datasets are anonymised the same way: **no absolute timestamps**. Exact
wall-clock/Unix times and recording filenames (which embedded dates) are removed
and replaced by order-preserving surrogates — `day_index` (1–7), `recording_id`
(1–20), integer `session_id`, and a chronological order index. See each track's
data dictionary for the full column list.

---

## Reproducing the results

**Track 1 — radio-KPI detection (XGBoost + SHAP):**

```bash
cd stall_pipeline
pip install -r requirements.txt
python run_all.py          # writes tables & figures to stall_pipeline/results/
```

**Track 2 — hybrid forecasting (LightGBM; alternative feature-set configurations):**

```bash
cd hybrid_forecasting/pipeline
pip install -r requirements.txt
python 01_contribution_ladder.py      # tune + evaluate the alternative feature-set configurations
python 02_confusion_significance.py   # rule baselines, confusion matrix, bootstrap CI
python 03_robustness_cv.py            # development CV + leave-one-recording-out
python 04_figures.py                  # all figures
```

Both pipelines use fixed seeds and locate their data by relative path, so they run
with no configuration. See each pipeline's own `README.md` for details.

---

## Research questions

**Track 1 (detection):**

- **RQ1** — Can radio KPIs detect stalls, and does gradient boosting beat rule-based baselines?
- **RQ2** — Which KPIs, and at which time positions, matter most (SHAP)?
- **RQ3** — Does temporal context (lagged/rolling features) improve on instantaneous values?
- **RQ4** — How far in advance can a reliable warning be issued (lead time)?

**Track 2 (hybrid forecasting):**

- Does enriching device-side radio KPIs with **burst-aware traffic**, **player/QoE**
  and **physics buffer-dynamics** features enable reliable **10 s / 30 s early
  warning**, and how do alternative feature-set configurations compare? (The
  configurations are not nested, so they are compared rather than used to isolate
  each family's independent marginal contribution.)
- Is the improvement statistically significant, and does it hold under
  recording-independent (leave-one-recording-out) evaluation?

---

## Licensing

- **Code** (`stall_pipeline/`, `hybrid_forecasting/pipeline/`): **MIT License** (see `LICENSE`).
- **Datasets**: **Creative Commons Attribution 4.0 (CC-BY-4.0)**.

Third-party libraries (XGBoost, LightGBM, scikit-learn, SHAP, Optuna, pandas,
NumPy, SciPy, Matplotlib) are the property of their respective authors and used
under their own licences.

---

## Citation

If you use this dataset or code, please cite the dissertation:

> Ullah, S. (2026) *YouTube Stall Prediction in 4G Networks using Gradient Boosting
> and Explainable AI*. MSc dissertation, University of Hull.
> Code and data: https://github.com/Sanaullah100/Youtube-Stalling-Prediction-4G

```bibtex
@mastersthesis{ullah2026stallprediction,
  title  = {YouTube Stall Prediction in 4G Networks using Gradient Boosting and Explainable AI},
  author = {Ullah, Sana},
  school = {University of Hull},
  year   = {2026},
  note   = {Code and data: \url{https://github.com/Sanaullah100/Youtube-Stalling-Prediction-4G}}
}
```

---

## Ethics note

Data were collected under University of Hull ethical approval, using the
researcher's own consumer mobile subscription and the device's standard public
measurement APIs. No special operator authorisation or network-side access was
involved, and the only personal data processed were the researcher's own, which
were minimised and anonymised prior to release.
