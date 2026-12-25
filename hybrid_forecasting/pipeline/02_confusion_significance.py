"""
02 - Rule baselines, confusion matrix and significance of the improvement.

Reads the tuned hyperparameters from results/ladder_results.json and produces:
  - two rule baselines built from the notebook's own buffer formulas
  - the hybrid confusion matrix at an out-of-fold-frozen threshold
  - a block-bootstrap confidence interval on the AP gain (hybrid vs radio-only)

Output: results/analysis_results.json

Run (after 01):  python 02_confusion_significance.py
"""
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
import os, sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

warnings.filterwarnings("ignore")
rng = np.random.default_rng(C.SEED)


def rule(dev, test, H, score_col, fill):
    """A single-feature rule: risk high when score_col is low. Threshold on dev folds."""
    day = dev["day_index"].values
    y = dev[f"target_{H}s"].astype(int).values
    vp, vy = [], []
    for vs, ve in C.CV_FOLDS:
        va = (day >= vs) & (day <= ve)
        if va.sum() == 0:
            continue
        vp.append(-dev[score_col].fillna(fill).values[va])
        vy.append(y[va])
    thr = C.thr_for_recall(np.concatenate(vy), np.concatenate(vp))
    sc = -test[score_col].fillna(fill).values
    return C.event_metrics(test, H, (sc >= thr).astype(int), sc)


def main():
    D, fs = C.load()
    ladder = json.loads((C.RESULTS / "ladder_results.json").read_text())
    out = {}
    for H in C.HORIZONS:
        dev, test = C.splits(D, H)
        best = ladder[str(H)]["best_params"]
        ytr = dev[f"target_{H}s"].astype(int).values
        yte = test[f"target_{H}s"].astype(int).values
        spw = C.scale_pos_weight(ytr)
        res = {"rules": {}, "confusion": {}, "improvement": {}}

        # --- rule baselines (notebook buffer formulas) ---
        res["rules"]["buffer_level"] = rule(dev, test, H, "Buffer ahead (s)__now", 999.0)
        res["rules"]["buffer_projection"] = rule(dev, test, H, "buffer_time_to_empty_5", 120.0)

        # --- hybrid confusion matrix at OOF-frozen threshold ---
        cols = fs["combined hybrid"]
        m = C.make_lgbm(best, spw).fit(dev[cols].values, ytr)
        proba = m.predict_proba(test[cols].values)[:, 1]
        thr = C.oof_threshold(dev, H, cols, best)
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        res["confusion"] = dict(thr=round(thr, 3), TN=int(tn), FP=int(fp),
                                FN=int(fn), TP=int(tp),
                                precision=round(tp / (tp + fp), 3) if tp + fp else 0.0,
                                recall=round(tp / (tp + fn), 3) if tp + fn else 0.0)

        # --- improvement vs radio-only: block bootstrap by playback cycle ---
        rcols = fs["network baseline"]
        mr = C.make_lgbm(best, spw).fit(dev[rcols].values, ytr)
        pr_radio = mr.predict_proba(test[rcols].values)[:, 1]
        u = test["session_id"].values
        idxby = {s: np.where(u == s)[0] for s in pd.unique(u)}
        uniq = list(idxby)
        gains = []
        for _ in range(1000):
            samp = rng.choice(uniq, len(uniq), replace=True)
            ii = np.concatenate([idxby[s] for s in samp])
            if yte[ii].sum() == 0:
                continue
            gains.append(average_precision_score(yte[ii], proba[ii])
                         - average_precision_score(yte[ii], pr_radio[ii]))
        gains = np.array(gains)
        res["improvement"] = dict(
            hybrid_AP=round(float(average_precision_score(yte, proba)), 3),
            radio_AP=round(float(average_precision_score(yte, pr_radio)), 3),
            AP_gain=round(float(gains.mean()), 3),
            gain_CI=[round(float(np.percentile(gains, 2.5)), 3),
                     round(float(np.percentile(gains, 97.5)), 3)],
            prob_gain_gt0=round(float((gains > 0).mean()), 3))
        out[H] = res
        print(f"H={H}s  confusion P/R = {res['confusion']['precision']}/"
              f"{res['confusion']['recall']}  AP gain = {res['improvement']['AP_gain']} "
              f"CI {res['improvement']['gain_CI']}")
    (C.RESULTS / "analysis_results.json").write_text(json.dumps(out, indent=2))
    print("Saved results/analysis_results.json")


if __name__ == "__main__":
    main()
