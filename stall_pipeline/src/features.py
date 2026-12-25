"""
Stage 2 — Feature engineering (leakage-controlled) + feature sets + temporal split.

For each KPI and a window W we build, using only PAST values (shift >= 1):
    lag1 .. lagW         raw values at t-1 .. t-W
    mean{W}, std{W}      rolling mean / std over the previous W seconds
    delta                lag1 - lagW  (change across the window)
No feature uses the value at time t, so there is no leakage from the present.

Physics-informed / anomaly add-ons (returned SEPARATELY, so the base feature
sets used by RQ1-RQ5 are unchanged and all earlier results reproduce exactly):
    z                    (lag1 - mean{W}) / std{W}   standardised deviation of the
                         latest value from its recent baseline (anomaly score)
    slope                (lag1 - lagW) / (W-1)        per-second rate of change
    CAP_*                Shannon spectral efficiency log2(1 + 10^(SINR/10)),
                         then lag1 / rolling-mean / slope (all leakage-safe)
"""
import numpy as np, pandas as pd
import config


def build_features(df: pd.DataFrame, window: int = config.WINDOW):
    """Add windowed features in place; return (df, colfeats, physfeats).
    `colfeats` maps each KPI to its BASE feature columns (unchanged from before);
    `physfeats` maps each signal to its physics/anomaly columns (new, opt-in).
    Rows without a full window are dropped."""
    df = df.copy()
    kpis = [k for k in config.KPIS if k in df.columns]
    # --- physics-derived signal: Shannon spectral efficiency from SINR (dB) ---
    cap = "SINR" in df.columns
    if cap:
        snr_lin = np.power(10.0, df["SINR"].clip(lower=-20, upper=40) / 10.0)
        df["CAP"] = np.log2(1.0 + snr_lin)              # bits/s/Hz
    g = df.groupby("session_id", sort=False)
    colfeats  = {k: [] for k in kpis}
    physfeats = {k: [] for k in kpis}
    for col in kpis:
        for k in range(1, window + 1):
            name = f"{col}_lag{k}"
            df[name] = g[col].shift(k)
            colfeats[col].append(name)
        m  = g[col].transform(lambda s: s.shift(1).rolling(window).mean())
        sd = g[col].transform(lambda s: s.shift(1).rolling(window).std())
        df[f"{col}_mean{window}"] = m
        df[f"{col}_std{window}"]  = sd
        df[f"{col}_delta"]        = df[f"{col}_lag1"] - df[f"{col}_lag{window}"]
        colfeats[col] += [f"{col}_mean{window}", f"{col}_std{window}", f"{col}_delta"]
        # physics / anomaly add-ons (do not touch colfeats)
        df[f"{col}_z"]     = (df[f"{col}_lag1"] - m) / sd.replace(0, np.nan)
        df[f"{col}_slope"] = df[f"{col}_delta"] / max(window - 1, 1)
        physfeats[col] += [f"{col}_z", f"{col}_slope"]
    # windowed Shannon-capacity features (leakage-safe)
    if cap:
        df["CAP_lag1"]  = g["CAP"].shift(1)
        df["CAP_mean"]  = g["CAP"].transform(lambda s: s.shift(1).rolling(window).mean())
        df["CAP_slope"] = (g["CAP"].shift(1) - g["CAP"].shift(window)) / max(window - 1, 1)
        physfeats["CAP"] = ["CAP_lag1", "CAP_mean", "CAP_slope"]
    # drop warm-up rows that lack a full window
    df = df.dropna(subset=[f"{kpis[0]}_lag{window}"]).reset_index(drop=True)
    return df, colfeats, physfeats


def feature_sets(colfeats: dict, window: int = config.WINDOW, physfeats: dict = None) -> dict:
    """Named feature subsets used across the research questions.
    When `physfeats` is given, two extra sets are added: `physics` (the new
    z/slope/capacity features alone) and `full_physics` (base full + physics)."""
    all_cols = [f for k in config.KPIS if k in colfeats for f in colfeats[k]]
    sets = {
        "full":              all_cols,
        "instantaneous":     [f"{k}_lag1" for k in config.KPIS if k in colfeats],
        "radio_only":        [c for c in all_cols if "DL_bitrate" not in c],      # dissertation def (excl. DL)
        "radio_quality":     [f for k in config.RADIO_QUALITY if k in colfeats for f in colfeats[k]],
        "throughput_only":   [f for k in config.THROUGHPUT if k in colfeats for f in colfeats[k]],
    }
    if physfeats:
        phys_cols = [f for sig in physfeats for f in physfeats[sig]]
        sets["physics"]      = phys_cols
        sets["full_physics"] = all_cols + phys_cols
    return sets


def temporal_split(df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION):
    """Train on the earliest sessions, test on the latest (no future leakage).
    Returns (train_mask, test_mask, train_ids, session_order)."""
    order = df.groupby("session_id")["Epoch ms"].min().sort_values()
    n_train = int(len(order) * (1 - test_fraction))
    train_ids = set(order.index[:n_train])
    train_mask = df["session_id"].isin(train_ids).values
    test_mask = ~train_mask
    return train_mask, test_mask, train_ids, order


def cv_folds(df_train, train_ids, session_order, n_folds: int = config.N_FOLDS):
    """Time-ordered CV folds within the training set (expanding window).
    `df_train` must be the training-row subset, in the same row order as the
    feature matrix passed to the tuner, so the returned boolean masks align."""
    tr_order = [s for s in session_order.index if s in train_ids]
    blocks = np.array_split(tr_order, n_folds + 1)
    folds = []
    for k in range(1, n_folds + 1):
        tr = df_train["session_id"].isin(set(np.concatenate(blocks[:k]))).values
        va = df_train["session_id"].isin(set(blocks[k])).values
        folds.append((tr, va))
    return folds
