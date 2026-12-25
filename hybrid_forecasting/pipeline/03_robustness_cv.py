"""
03 - Robustness checks that do not rely on the (repeatedly examined) test set.

  - Development chronological cross-validation: an uncontaminated performance
    estimate that never touches the exploratory test set.
  - Leave-one-recording-out cross-validation: trains on 19 recordings and tests
    on the held-out one, pooling out-of-fold predictions across all 20.

Both reuse the tuned hyperparameters from results/ladder_results.json.

Output: results/robustness_results.json

Run (after 01):  python 03_robustness_cv.py
"""
import json
import warnings
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import os, sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

warnings.filterwarnings("ignore")


def main():
    D, fs = C.load()
    ladder = json.loads((C.RESULTS / "ladder_results.json").read_text())
    out = {"dev_cv": {}, "loro": {}}
    for H in C.HORIZONS:
        best = ladder[str(H)]["best_params"]
        dev, _ = C.splits(D, H)
        day = dev["day_index"].values

        # --- development chronological CV (clean estimate) ---
        out["dev_cv"][H] = {}
        for name in C.LADDER:
            cols = fs[name]
            y = dev[f"target_{H}s"].astype(int).values
            X = dev[cols].values
            aps = []
            for vs, ve in C.CV_FOLDS:
                tr = day < vs
                va = (day >= vs) & (day <= ve)
                if va.sum() == 0 or y[tr].sum() == 0:
                    continue
                m = C.make_lgbm(best, C.scale_pos_weight(y[tr])).fit(X[tr], y[tr])
                aps.append(average_precision_score(y[va], m.predict_proba(X[va])[:, 1]))
            out["dev_cv"][H][name] = dict(AP_mean=round(float(np.mean(aps)), 3),
                                          AP_std=round(float(np.std(aps)), 3))

        # --- leave-one-recording-out (all eligible data, pooled OOF) ---
        out["loro"][H] = {}
        alle = D[D[f"eligible_{H}s"].eq(1)].copy()
        y_all = alle[f"target_{H}s"].astype(int).values
        recs = sorted(alle.recording_id.unique())
        for name in C.LADDER:
            cols = fs[name]
            X = alle[cols].values
            oof = np.full(len(alle), np.nan)
            for r in recs:
                te = alle.recording_id.values == r
                tr = ~te
                if y_all[tr].sum() == 0:
                    continue
                m = C.make_lgbm(best, C.scale_pos_weight(y_all[tr])).fit(X[tr], y_all[tr])
                oof[te] = m.predict_proba(X[te])[:, 1]
            ok = ~np.isnan(oof)
            out["loro"][H][name] = dict(
                AP=round(float(average_precision_score(y_all[ok], oof[ok])), 3),
                AUROC=round(float(roc_auc_score(y_all[ok], oof[ok])), 3))
        print(f"H={H}s  dev-CV full-hybrid AP = {out['dev_cv'][H]['combined hybrid']['AP_mean']}"
              f"  |  LORO full-hybrid AP = {out['loro'][H]['combined hybrid']['AP']}")
    (C.RESULTS / "robustness_results.json").write_text(json.dumps(out, indent=2))
    print("Saved results/robustness_results.json")


if __name__ == "__main__":
    main()
