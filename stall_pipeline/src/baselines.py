"""
Stage 3 — Rule-based baselines (predict current buffering).
Definitions ported verbatim from the dissertation notebook:
  B1  single-KPI threshold : alert if ANY KPI_lag1 < training 10th percentile      (OR logic)
  B2  absolute delta       : alert if ANY KPI_delta <= -(training p90 of |neg deltas|)
  B3  RSRP EMA             : alert if RSRP 5-sample EMA (alpha=0.4) at t-1 < training RSRP p10
Each is thresholded on the TRAINING set only.
"""
import numpy as np, pandas as pd
import config

EMA_ALPHA = 0.4


def _ema(series: pd.Series, alpha: float = EMA_ALPHA) -> pd.Series:
    out = series.astype(float).values.copy()
    e = out[0] if np.isfinite(out[0]) else 0.0
    for i in range(1, len(out)):
        v = out[i]
        if not np.isfinite(v):
            out[i] = e
        else:
            e = alpha * v + (1 - alpha) * e
            out[i] = e
    return pd.Series(out, index=series.index)


def b1_single_kpi(train, test, window):
    pred = pd.Series(False, index=test.index)
    for c in [k for k in config.KPIS if f"{k}_lag1" in train.columns]:
        thr = train[f"{c}_lag1"].quantile(0.10)
        pred = pred | (test[f"{c}_lag1"] < thr)
    return pred.astype(int).values


def b2_abs_delta(train, test, window):
    pred = pd.Series(False, index=test.index)
    for c in [k for k in config.KPIS if f"{k}_delta" in train.columns]:
        neg = train[f"{c}_delta"].dropna()
        neg = neg[neg < 0].abs()
        thr = neg.quantile(0.90) if len(neg) else np.inf
        pred = pred | (test[f"{c}_delta"] <= -thr)
    return pred.astype(int).values


def b3_rsrp_ema(train, test, window):
    if "RSRP" not in train.columns:
        return np.zeros(len(test), dtype=int)
    thr = train["RSRP"].quantile(0.10)
    t = test.copy()
    t["ema"] = t.groupby("session_id")["RSRP"].transform(_ema)
    t["ema_lag1"] = t.groupby("session_id")["ema"].shift(1)
    return (t["ema_lag1"] < thr).fillna(False).astype(int).values


def all_baselines(train, test, window=config.WINDOW):
    return {
        "B1 single-KPI threshold": b1_single_kpi(train, test, window),
        "B2 absolute delta":       b2_abs_delta(train, test, window),
        "B3 RSRP EMA":             b3_rsrp_ema(train, test, window),
    }
