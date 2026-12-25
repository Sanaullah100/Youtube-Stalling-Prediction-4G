"""
Stage 8 — Error analysis & sensitivity (on the primary classification model):
  A  false-alert rate per session (second- and event-level)
  B  decision-threshold sensitivity (precision/recall/F1/alerts)
  C  feature-subset sensitivity (throughput vs radio-quality vs full)
"""
import numpy as np, pandas as pd
import config
from . import model as model_mod
from . import evaluate as ev
from . import utils
from .utils import NAVY, CORAL, TEAL, GREY


def false_alerts(df, test_mask, proba, y_test):
    te = df.loc[test_mask, ["session_id"]].copy()
    te["pred"] = (proba >= config.THRESHOLD).astype(int)
    te["y"] = y_test
    n_sess = te["session_id"].nunique()
    fp_sec = int(((te["pred"] == 1) & (te["y"] == 0)).sum())
    events = 0
    for _, s in te.groupby("session_id"):
        fp = ((s["pred"].values == 1) & (s["y"].values == 0)).astype(int)
        events += int((np.diff(np.r_[0, fp]) == 1).sum())
    return pd.DataFrame([dict(fp_seconds=fp_sec, fp_sec_per_session=round(fp_sec / n_sess, 2),
                              fp_events=events, fp_events_per_session=round(events / n_sess, 2))])


def threshold_sweep(df, test_mask, proba, y_test):
    te = df.loc[test_mask, ["session_id"]].copy()
    n_sess = te["session_id"].nunique()
    rows = []
    for t in np.round(np.arange(0.1, 0.91, 0.1), 2):
        pred = (proba >= t).astype(int)
        m = ev.binary_metrics(y_test, pred)
        fp = int(((pred == 1) & (y_test == 0)).sum())
        rows.append(dict(threshold=t, **{k: round(v, 3) for k, v in m.items()},
                         fp_per_session=round(fp / n_sess, 2)))
    return pd.DataFrame(rows)


def feature_subset_sensitivity(df, fsets, best_params, train_mask, test_mask, y_train, y_test):
    rows = []
    for name in ["throughput_only", "radio_quality", "radio_only", "full"]:
        cols = fsets[name]
        spw = model_mod.scale_pos_weight(y_train)
        m = model_mod.fit(df.loc[train_mask, cols].fillna(0), y_train, best_params, spw)
        proba = m.predict_proba(df.loc[test_mask, cols].fillna(0))[:, 1]
        mt = ev.metrics(y_test, proba)
        rows.append(dict(subset=name, n_features=len(cols),
                         **{k: round(v, 3) for k, v in mt.items()}))
    return pd.DataFrame(rows)


def figure_threshold(sweep):
    fig, ax = utils.plt.subplots(figsize=(5.4, 3.3), dpi=200)
    ax.plot(sweep["threshold"], sweep["Precision"], "o-", color=NAVY, label="Precision")
    ax.plot(sweep["threshold"], sweep["Recall"], "s-", color=CORAL, label="Recall")
    ax.plot(sweep["threshold"], sweep["F1"], "^-", color=TEAL, label="F1")
    ax.set_xlabel("Decision threshold", fontsize=9, color=GREY)
    ax.set_ylabel("Score", fontsize=9, color=GREY); ax.set_ylim(0, 1)
    ax.set_title("Operating-point trade-off", fontsize=10)
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=.25); utils.strip_axes(ax)
    return fig
