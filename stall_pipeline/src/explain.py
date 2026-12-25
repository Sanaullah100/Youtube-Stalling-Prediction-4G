"""
Stage 6 — Explainability (RQ2): SHAP global importance by KPI and per-KPI
window position (t-1 / t-2 / t-3).
"""
import numpy as np, pandas as pd
import shap
import config
from . import utils
from .utils import NAVY, MID, GREY


def shap_importance(model, X_test, feat_cols, window=config.WINDOW):
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X_test)
    if isinstance(sv, list):
        sv = sv[1]
    imp = pd.Series(np.abs(sv).mean(axis=0), index=feat_cols)
    return imp


def by_signal_table(imp, window=config.WINDOW):
    kpis = [k for k in config.KPIS if any(f.startswith(k + "_") for f in imp.index)]
    tot = imp.sum() or 1.0
    rows = []
    for k in kpis:
        vals = {s: float(imp.get(f"{k}_{s}", 0.0))
                for s in [f"lag1", f"lag2", f"lag3", f"mean{window}", f"std{window}", "delta"]}
        ktot = sum(vals.values())
        lags = {"t-1": vals["lag1"], "t-2": vals["lag2"], "t-3": vals["lag3"]}
        peak = max(lags, key=lags.get)
        rows.append(dict(KPI=k, **{"t-1": round(vals["lag1"], 4), "t-2": round(vals["lag2"], 4),
                                    "t-3": round(vals["lag3"], 4)},
                         share_pct=round(ktot / tot * 100, 1), peak_position=peak))
    return pd.DataFrame(rows).sort_values("share_pct", ascending=False).reset_index(drop=True)


def figure_by_signal(tab):
    fig, ax = utils.plt.subplots(figsize=(6.4, 3.2), dpi=200)
    d = tab.sort_values("share_pct")
    ax.barh(d["KPI"], d["share_pct"], color=[NAVY if v > 15 else MID for v in d["share_pct"]])
    for i, v in enumerate(d["share_pct"]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8, color=GREY)
    ax.set_xlabel("Share of total |SHAP| (%)", fontsize=9, color=GREY)
    ax.set_title("RQ2 — KPI importance (SHAP)", fontsize=10)
    utils.strip_axes(ax)
    return fig
