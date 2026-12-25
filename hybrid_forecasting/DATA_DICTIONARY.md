# Data Dictionary — Hybrid Forecasting Dataset

**Dataset:** `data/Updated_Buffering_Dataset_anonymised.csv`
**Rows:** 69,567 one-second samples · **Columns:** 145 (17 metadata/evaluation + 128 model features)
**Coverage:** 20 drive-test recordings, 232 session groupings, 313 playback segments
**Target events:** 200 stall onsets, used to build the 10 s and 30 s forecasting labels

This is the **physics-informed hybrid** feature table used by the forecasting
pipeline in `pipeline/`. It is derived from the same primary drive-test campaign
as the concurrent-detection dataset in the repository root (`../data/`), but it is
engineered for a different task: instead of detecting a stall in the current
second, it **forecasts whether a stall will begin within the next 10 s or 30 s**,
using only leakage-controlled features computed from past observations.

Every column is listed with its role in **[`data/column_dictionary.csv`](data/column_dictionary.csv)**,
and the exact feature groups used for each model are in
**[`data/feature_sets.json`](data/feature_sets.json)**.

---

## Collection summary

Identical primary campaign to the root dataset (see the repository-root
`DATA_DICTIONARY.md`); measurement is **consumer-side and device-based**, on the
researcher's own device and consumer mobile subscription.

| Item | Value |
|------|-------|
| Period | 28 October – 4 November 2026 |
| Location | Riyadh, Saudi Arabia (collected during vehicular mobility / drive test) |
| Network | A major Saudi 4G/LTE operator (**anonymised**); Band B3 predominant |
| Connectivity | Wi-Fi disabled throughout — throughput is **cellular-only** |
| Device | Samsung Galaxy S21 (SM-G991B), Android 12 |
| Tool | *Field Expert*, a purpose-built Android measurement application |
| Content | Two public YouTube videos, fixed 1440p, ~5-minute cycles |
| Labels | YouTube IFrame Player API `onStateChange`; a mid-playback `BUFFERING` state (≥ 1 s, after first frame) is a stall onset. Labels are independent of the radio/throughput features. |

---

## Prediction targets

The hybrid task is **early warning**: at each eligible second, will a stall
*onset* occur within the next *H* seconds?

| Column | Meaning |
|--------|---------|
| `target_10s` | 1 if a stall onset occurs within the next 10 s, else 0 |
| `target_30s` | 1 if a stall onset occurs within the next 30 s, else 0 |
| `eligible_10s` / `eligible_30s` | 1 if the second is a valid prediction point for that horizon (playing, not already stalled, enough look-ahead) — rows are filtered to eligible seconds before training/evaluation |
| `event_id_10s` / `event_id_30s` | groups the seconds that belong to the same upcoming stall event (for event-level detection-rate and lead-time metrics) |
| `lead_time_10s` / `lead_time_30s` | seconds remaining until the stall onset, where known (for lead-time analysis) |

---

## Metadata / evaluation columns (17)

These are **not** model inputs; they identify rows and drive the evaluation
protocol.

| Column | Type | Description |
|--------|------|-------------|
| `row_id` | integer | Row index (stable key). |
| `session_id` | integer | Play-cycle pseudonym (integer; no published key). Grouping unit for per-cycle statistics and cycle-level bootstrap. |
| `segment` | integer | Continuous playing segment index within a cycle. |
| `recording_id` | integer (1–20) | Drive-test recording pseudonym. Grouping unit for **leave-one-recording-out** cross-validation. |
| `day_index` | integer (1–7) | Collection day, **order preserved** (replaces calendar dates). Drives the chronological development/test split and the development CV folds. |
| `elapsed_segment_s` | numeric | Seconds elapsed within the current playing segment. |
| `State` | text | Player state at this second (`PLAYING`, `BUFFERING`, …). |
| `buffering_onset` | 0/1 | 1 at the exact second a mid-playback stall begins. |
| `split` | text | `dev` (development) or `test` (held-out exploratory test), assigned chronologically by `day_index`. |
| `eligible_10s`, `target_10s`, `event_id_10s`, `lead_time_10s` | — | 10 s-horizon label columns (see *Prediction targets*). |
| `eligible_30s`, `target_30s`, `event_id_30s`, `lead_time_30s` | — | 30 s-horizon label columns. |

---

## Model features (128)

All features are **leakage-controlled**: each is computed only from the current
and past seconds, never from the future. They fall into four families, combined
progressively in the contribution ladder (radio → +traffic → +player → +buffer).

### 1. Network radio features (47)

Per-KPI summaries for the six core client-side radio KPIs — **RSRP, RSRQ, CQI,
SINR, DL throughput, UL throughput** — each in six forms:

- `__now` (latest value), `__mean5`, `__mean10` (rolling means),
  `__min10` (rolling minimum), `__delta5` (change over 5 s), `__std10` (rolling
  volatility).

Plus `cell_changes10` (handover count in the last 10 s — a **count**, not a cell
identifier) and one-hot indicators for radio technology (`Tech_4G/3G/2G`) and
frequency band (`Band_B1/B3/B20/B41/B8/B7/B28`).

### 2. Burst-aware traffic features (39)

Capture the on/off, bursty nature of streaming traffic on DL, UL and YouTube
network activity. For each of those three signals, over windows of 5/15/30/60 s:

- `__zero_fractionW` (fraction of idle seconds), `__burst_meanW` (mean of active
  seconds), `__burstwindow_meanW` (mean over the window), and `__idle_age`
  (seconds since the last non-zero sample).

### 3. Player / QoE features (18)

The same six summary forms (`now/mean5/min10/mean10/delta5/std10`) applied to the
three client-side player signals: **Buffer ahead (s)**, **YT connection speed
(kbps)**, and **YT network activity (KB)**.

### 4. Physics buffer-dynamics features (24)

Physics-inspired descriptors of the playout buffer, which is the quantity that
actually reaches zero when a stall occurs:

- `buffer_delta_1`, `inferred_replenish_1` — 1 s buffer change and inferred refill.
- For windows W = 3/5/10/20/30 s: `buffer_slope_W` (drain/fill rate),
  `buffer_replenish_W` (refill rate), `buffer_time_to_empty_W` (projected seconds
  to empty at the current slope), `buffer_deficit_W` (shortfall against a target).
- `buffer_vs_idle`, `buffer_vs_yt_idle` — buffer state relative to traffic-idle
  signals.

> **Interpretation note (buffer proximity).** A stall *is* the buffer reaching
> zero, so the buffer-dynamics family is partly mechanical rather than purely
> predictive. For this reason the results are reported as an **open contribution
> ladder** — radio-only, then +traffic, +player, +buffer — so the marginal value
> of each family (and the near-term nature of the buffer signal) is visible,
> rather than quoting only the full-hybrid number.

---

## Anonymisation

Prepared from the raw drive-test logs with the following removed, consistent with
the root dataset but **more strictly** (no timestamps are retained here):

- **Precise location** — GPS latitude/longitude (dropped entirely).
- **Cell identifiers** — Cell ID, PCI, EARFCN, ARFCN (and any embedded in handover
  text). Only the generic `Tech` and `Band` are kept.
- **Exact timestamps** — wall-clock time and Unix epoch are **not** present;
  calendar dates are replaced by `day_index` (1–7, order preserved) and recordings
  by `recording_id` (1–20).
- **Operator** — not named.

No device identifiers (IMEI, IMSI, MSISDN) are present. All data describe the
researcher's own device on the researcher's own consumer mobile subscription.

The raw logs themselves are **not** published; this anonymised CSV is the shared
artefact, and the scripts in `pipeline/` reproduce all hybrid results from it
alone. `pipeline/YouTube_Buffering_Dataset_and_Formulas.ipynb` documents how the
features were derived from the raw logs.

**Licence:** this dataset is released under **CC-BY-4.0** (same as the root dataset).
