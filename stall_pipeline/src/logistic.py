"""
Logistic-regression comparator (added alongside XGBoost).

Two jobs:
  1. A *linear* machine-learning baseline for buffering prediction, so RQ1 can
     show whether the gradient-boosting model's non-linearity and feature
     interactions actually earn their keep versus a simple linear classifier.
  2. Two interpretable importance views that cross-check the SHAP results (RQ2):
       - standardised coefficients  (sign = direction, magnitude = strength)
       - permutation importance     (threshold-free, aggregated per KPI)

Design notes / honesty caveats:
  * Features are standardised INSIDE a Pipeline so the scaler is fitted on the
    training fold only (no leakage), and coefficients are directly comparable.
  * L2 regularisation + class_weight='balanced' handle the correlated KPIs
    (DL-UL r~0.98) and the ~7% buffering base rate.
  * With collinear predictors, individual raw coefficients are unstable; that is
    why importance is reported as |coefficient| aggregated per KPI and is
    triangulated with permutation importance rather than read off single terms.
"""
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.inspection import permutation_importance

import config
from . import utils
from .utils import NAVY, MID, GREY


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_lr(C: float):
    """Standardise -> regularised logistic regression, class-balanced for imbalance.
    L2 uses the lbfgs default (no explicit `penalty`, so this stays warning-free
    across scikit-learn versions); L1 switches to the liblinear solver."""
    kw = dict(C=C, class_weight="balanced",
              max_iter=config.LR_MAX_ITER, random_state=config.SEED)
    if config.LR_PENALTY == "l1":
        kw.update(penalty="l1", solver="liblinear")
    else:
        kw.update(solver="lbfgs")          # default penalty is already L2
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(**kw))])


def tune_C(X, y, folds):
    """Pick C from LR_C_GRID by mean CV F1 on the same time-ordered folds used
    for XGBoost, so the comparison is fair. Returns the best C."""
    Xv = X.values if hasattr(X, "values") else X
    best_C, best_score = config.LR_C_GRID[0], -1.0
    for C in config.LR_C_GRID:
        scores = []
        for tr, va in folds:
            m = make_lr(C).fit(Xv[tr], y[tr])
            pred = (m.predict_proba(Xv[va])[:, 1] >= config.THRESHOLD).astype(int)
            scores.append(f1_score(y[va], pred, zero_division=0))
        s = float(np.mean(scores))
        if s > best_score:
            best_C, best_score = C, s
    return best_C


def fit(X_train, y_train, C: float):
    return make_lr(C).fit(X_train, y_train)


# ---------------------------------------------------------------------------
# Importance view 1 — standardised coefficients
# ---------------------------------------------------------------------------
def _kpi_of(feature_name: str):
    for k in config.KPIS:
        if feature_name.startswith(k + "_"):
            return k
    return None


def coef_table(pipe, feat_cols):
    """Per-feature standardised coefficients (log-odds), sorted by |coef|."""
    coef = pipe.named_steps["lr"].coef_.ravel()
    df = pd.DataFrame({"feature": feat_cols, "coef": coef})
    df["abs_coef"] = df["coef"].abs()
    df["KPI"] = df["feature"].map(_kpi_of)
    return df.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def coef_by_kpi(coef_tbl):
    """Aggregate |coefficient| to KPI level and express as a share (%), so it is
    directly comparable to the SHAP by-signal table."""
    g = coef_tbl.groupby("KPI")["abs_coef"].sum()
    tot = g.sum() or 1.0
    out = (g / tot * 100).reset_index().rename(columns={"abs_coef": "share_pct"})
    out["share_pct"] = out["share_pct"].round(1)
    return out.sort_values("share_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Importance view 2 — permutation importance (threshold-free), per KPI
# ---------------------------------------------------------------------------
def permutation_by_kpi(pipe, X_test, y_test, feat_cols):
    # keep X_test as a DataFrame so feature names match the fitted pipeline
    r = permutation_importance(
        pipe, X_test, y_test, scoring=config.LR_PERM_SCORING,
        n_repeats=config.LR_PERM_REPEATS, random_state=config.SEED, n_jobs=-1)
    df = pd.DataFrame({"feature": feat_cols, "imp": r.importances_mean})
    df["imp"] = df["imp"].clip(lower=0)          # negative = noise -> 0
    df["KPI"] = df["feature"].map(_kpi_of)
    g = df.groupby("KPI")["imp"].sum()
    tot = g.sum() or 1.0
    out = (g / tot * 100).reset_index().rename(columns={"imp": "share_pct"})
    out["share_pct"] = out["share_pct"].round(1)
    return out.sort_values("share_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figure — LogReg (coef) vs permutation, per KPI
# ---------------------------------------------------------------------------
def figure_importance(coef_kpi, perm_kpi):
    merged = coef_kpi.merge(perm_kpi, on="KPI", how="outer",
                            suffixes=("_coef", "_perm")).fillna(0)
    merged = merged.sort_values("share_pct_coef")
    y = np.arange(len(merged)); h = 0.38
    fig, ax = utils.plt.subplots(figsize=(6.6, 3.4), dpi=200)
    ax.barh(y + h / 2, merged["share_pct_coef"], height=h, color=NAVY, label="|coefficient|")
    ax.barh(y - h / 2, merged["share_pct_perm"], height=h, color=MID, label="permutation")
    ax.set_yticks(y); ax.set_yticklabels(merged["KPI"])
    ax.set_xlabel("Share of logistic-regression importance (%)", fontsize=9, color=GREY)
    ax.set_title("Logistic-regression KPI importance (cross-check on SHAP)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    utils.strip_axes(ax)
    return fig
