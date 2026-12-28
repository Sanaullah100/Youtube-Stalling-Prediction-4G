"""
Central configuration for the stall-prediction pipeline.
Every tunable choice lives here so the whole pipeline is reproducible and
consistent: one data path, one window, one split, one seed.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths  (EDIT DATA_ROOT to point at your 4G recordings folder)
# ---------------------------------------------------------------------------
DATA_ROOT   = Path("data/raw")  # EDIT: point this at your local folder of raw 4G recordings
# Published anonymised CSV used automatically when no raw zips are found under
# DATA_ROOT, so the pipeline is runnable from the public release.
DATA_CSV    = Path(__file__).resolve().parent.parent / "data" / "combined_timeline_anonymised.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Data schema
# ---------------------------------------------------------------------------
TIMELINE_SHEET = "Timeline"
# raw export header  ->  canonical feature name
COLUMN_MAP = {
    "RSRP (dBm)": "RSRP", "RSRQ (dB)": "RSRQ", "SINR (dB)": "SINR", "CQI": "CQI",
    "DL (kbps)": "DL_bitrate", "UL (kbps)": "UL_bitrate",
}
KPIS          = ["RSRP", "RSRQ", "SINR", "CQI", "DL_bitrate", "UL_bitrate"]
RADIO_QUALITY = ["RSRP", "RSRQ", "SINR", "CQI"]          # pure radio-quality KPIs
THROUGHPUT    = ["DL_bitrate", "UL_bitrate"]             # throughput KPIs
PLAY_STATES   = ["PLAYING", "BUFFERING"]                 # IDLE/LOADING excluded

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
WINDOW       = 3            # registered 3-second look-back window (primary)
WINDOW_SWEEP = [3, 10, 15]  # sensitivity analysis only

# ---------------------------------------------------------------------------
# Train / test split (temporal, by session start time)
# ---------------------------------------------------------------------------
TEST_FRACTION = 0.30        # earliest 70% of sessions train, latest 30% test

# ---------------------------------------------------------------------------
# Model tuning (Optuna, time-ordered CV inside training only)
# ---------------------------------------------------------------------------
N_TRIALS = 30
N_FOLDS  = 4

# ---------------------------------------------------------------------------
# Lead-time / pre-stall (RQ4)
# ---------------------------------------------------------------------------
HORIZONS      = [3, 5, 10]  # "buffering within next N seconds"
TARGET_RECALL = 0.80        # for Precision@Recall

# ---------------------------------------------------------------------------
# Decision threshold
# ---------------------------------------------------------------------------
THRESHOLD = 0.50

# ---------------------------------------------------------------------------
# Logistic-regression comparator (linear ML baseline + coefficient importance)
# ---------------------------------------------------------------------------
LR_PENALTY      = "l2"                      # 'l2' (stable) ; 'l1' needs solver change
LR_C_GRID       = [0.01, 0.1, 1.0, 10.0]   # inverse-regularisation grid (CV-picked)
LR_MAX_ITER     = 2000
LR_PERM_REPEATS = 20                        # permutation-importance repeats
LR_PERM_SCORING = "average_precision"       # AUPRC: threshold-free, suits imbalance
