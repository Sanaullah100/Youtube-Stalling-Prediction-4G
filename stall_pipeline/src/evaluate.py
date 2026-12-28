"""
Stage 5 — Evaluation helpers: point metrics, Precision@Recall, per-session
Wilcoxon significance.

NOTE (methodological correction, 2026-12):
    The paired per-session Wilcoxon signed-rank test is now aligned by
    ``session_id``.  The previous implementation returned an unlabelled array
    per model and dropped sessions where a model made no positive prediction;
    because that drop depended on each model's own predictions, two models
    could end up with arrays of different length/membership, which were then
    compared element-by-element after truncation to the shorter length.  That
    could pair F1 values from different sessions.  The functions below instead
    key F1 by ``session_id`` and pair models on their shared sessions, so the
    signed-rank test always compares the same sessions.  Exact p-values depend
    on library versions, but the significance conclusions are unchanged.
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
    """Per-session F1 keyed by ``session_id`` as a pandas Series.

    The session set is prediction-independent: every session is included
    (in first-appearance order).  Sessions with no actual stall second yield
    F1 = 0 for every model and therefore form ties that the signed-rank test
    discards, so including them does not change the result but guarantees that
    two models can be paired on identical sessions.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    session_ids = np.asarray(session_ids)
    vals = {}
    for s in pd.unique(session_ids):
        m = session_ids == s
        vals[s] = f1_score(y_true[m], pred[m], zero_division=0)
    return pd.Series(vals, name="f1")


def wilcoxon_vs(f1_a, f1_b):
    """Paired Wilcoxon signed-rank on per-session F1, aligned by ``session_id``.

    ``f1_a`` and ``f1_b`` are the Series returned by :func:`per_session_f1`.
    They are inner-joined on their session index so that only matching sessions
    are compared, pairwise.  Zero differences (ties) are dropped internally by
    ``scipy.stats.wilcoxon``.
    """
    a, b = pd.Series(f1_a).align(pd.Series(f1_b), join="inner")
    if len(a) < 1:
        return np.nan
    try:
        _, p = wilcoxon(a.values, b.values)
        return float(p)
    except ValueError:      # all-equal / degenerate
        return np.nan
