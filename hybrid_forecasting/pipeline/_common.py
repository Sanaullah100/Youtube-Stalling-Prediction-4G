"""
Shared helpers for the hybrid YouTube-stall forecasting pipeline.

All scripts read the published, anonymised dataset in ../data/ and write
their outputs to ./results/. No raw data is required.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

DATASET = DATA / "Updated_Buffering_Dataset_anonymised.csv"
HORIZONS = [10, 30]
SEED = 42

# Chronological expanding-window folds, expressed in day_index
# (1 = first recording day ... 7 = last). Train = day_index < val_start.
CV_FOLDS = [(2, 2), (3, 3), (4, 5)]

# Feature sets shown in the contribution ladder, from weakest to full.
LADDER = ["network baseline", "network burst-aware", "combined baseline",
          "player hybrid", "combined hybrid"]


def load():
    """Return (dataframe, feature_sets_dict)."""
    D = pd.read_csv(DATASET)
    fs = json.loads((DATA / "feature_sets.json").read_text())["lightgbm"]
    return D, fs


def splits(D, H):
    """Eligible development and exploratory-test rows for horizon H."""
    e = D[D[f"eligible_{H}s"].eq(1)]
    return e[e.split.eq("development")].copy(), e[e.split.eq("exploratory_test")].copy()


def scale_pos_weight(y):
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def make_lgbm(params, spw):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**params, scale_pos_weight=spw,
                          random_state=SEED, verbose=-1)


def thr_for_recall(y, score, target=0.80):
    """Smallest decision threshold achieving >= target recall on (y, score)."""
    pr, rc, th = precision_recall_curve(y, score)
    ok = np.where(rc[:-1] >= target)[0]
    return float(th[ok[-1]]) if len(ok) else 0.5


def oof_threshold(dev, H, cols, params, target=0.80):
    """Pick an operating threshold on out-of-fold development predictions only."""
    y = dev[f"target_{H}s"].astype(int).values
    oof = np.full(len(dev), np.nan)
    X = dev[cols].values
    day = dev["day_index"].values
    for vs, ve in CV_FOLDS:
        tr = day < vs
        va = (day >= vs) & (day <= ve)
        if va.sum() == 0 or y[tr].sum() == 0:
            continue
        m = make_lgbm(params, scale_pos_weight(y[tr])).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    ok = ~np.isnan(oof)
    return thr_for_recall(y[ok], oof[ok], target)


def event_metrics(test, H, pred, score):
    """Second-level and event-level metrics for horizon H."""
    yte = test[f"target_{H}s"].astype(int).values
    ev = test[f"event_id_{H}s"].values
    ld = test[f"lead_time_{H}s"].values
    pos = set(pd.unique(ev[~pd.isna(ev)]))
    tp = (pred == 1) & (yte == 1)
    det = set(pd.unique(ev[tp & ~pd.isna(ev)]))
    edr = len(det & pos) / max(len(pos), 1)
    leads = [np.nanmax(ld[(ev == e) & tp]) for e in det if e in pos]
    med_lead = float(np.median(leads)) if leads else 0.0
    # false-alarm events = contiguous runs of false positives within a segment
    seg = test["segment"].values
    fp = (pred == 1) & (yte == 0)
    t = pd.DataFrame({"seg": seg, "fp": fp})
    fa = 0
    for _, g in t.groupby("seg"):
        f = g["fp"].values
        fa += int((f[1:] & ~f[:-1]).sum() + (1 if len(f) and f[0] else 0))
    return dict(
        AP=round(float(average_precision_score(yte, score)), 3),
        AUROC=round(float(roc_auc_score(yte, score)), 3),
        P=round(float(precision_score(yte, pred, zero_division=0)), 3),
        R=round(float(recall_score(yte, pred, zero_division=0)), 3),
        F1=round(float(f1_score(yte, pred, zero_division=0)), 3),
        event_det=round(float(edr), 3),
        med_lead=med_lead,
        fa_per_h=round(fa / (len(test) / 3600), 1),
    )
