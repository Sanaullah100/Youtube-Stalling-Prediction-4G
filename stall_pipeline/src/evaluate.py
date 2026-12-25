"""
Stage 5 — Evaluation helpers: point metrics, Precision@Recall, per-session
Wilcoxon significance.
"""
import numpy as np, pandas as pd
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, precision_recall_curve)
from scipy.stats import wilcoxon
import config


def metrics(y_true, proba, threshold=config.THRESHOLD):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = dict(
        Precision=precision_score(y_true, pred, zero_division=0),
        Recall=recall_score(y_true, pred, zero_division=0),
        F1=f1_score(y_true, pred, zero_division=0),
        FPR=fp / (fp + tn) if (fp + tn) else np.nan,
    )
    if len(np.unique(y_true)) > 1:
        out["AUROC"] = roc_auc_score(y_true, proba)
        out["AUPRC"] = average_precision_score(y_true, proba)
    else:
        out["AUROC"] = np.nan; out["AUPRC"] = np.nan
    return out


def binary_metrics(y_true, pred):
    """Metrics for a hard prediction vector (baselines have no probability)."""
    return dict(
        Precision=precision_score(y_true, pred, zero_division=0),
        Recall=recall_score(y_true, pred, zero_division=0),
        F1=f1_score(y_true, pred, zero_division=0),
    )


def precision_at_recall(y_true, proba, target=config.TARGET_RECALL):
    pr, rc, _ = precision_recall_curve(y_true, proba)
    idx = int(np.argmin(np.abs(rc - target)))
    return float(pr[idx]), float(rc[idx])


def per_session_f1(y_true, pred, session_ids):
    out = []
    for s in pd.unique(session_ids):
        m = session_ids == s
        if y_true[m].sum() == 0 and pred[m].sum() == 0:
            continue
        out.append(f1_score(y_true[m], pred[m], zero_division=0))
    return np.array(out)


def wilcoxon_vs(f1_a, f1_b):
    n = min(len(f1_a), len(f1_b))
    if n < 1:
        return np.nan
    try:
        _, p = wilcoxon(f1_a[:n], f1_b[:n])
        return float(p)
    except ValueError:      # all-equal / degenerate
        return np.nan
