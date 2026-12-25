"""
01 - Contribution ladder.

Tunes a LightGBM forecaster (Optuna, on development chronological folds only)
and evaluates every feature layer and a logistic-regression comparator on the
held-out exploratory test set, for the 10 s and 30 s horizons.

Output: results/ladder_results.json  (per-horizon rows + tuned hyperparameters)

Run:  python 01_contribution_ladder.py
"""
import json
import warnings
import numpy as np
import optuna
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
import os, sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = 25


def tune(dev, H, cols):
    y = dev[f"target_{H}s"].astype(int).values
    day = dev["day_index"].values
    X = dev[cols].values

    def objective(t):
        p = dict(
            n_estimators=t.suggest_int("n_estimators", 200, 600),
            learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=t.suggest_int("num_leaves", 15, 63),
            subsample=t.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.6, 1.0),
            min_child_samples=t.suggest_int("min_child_samples", 10, 80),
        )
        aps = []
        for vs, ve in C.CV_FOLDS:
            tr = day < vs
            va = (day >= vs) & (day <= ve)
            if va.sum() == 0 or y[tr].sum() == 0:
                continue
            m = C.make_lgbm(p, C.scale_pos_weight(y[tr])).fit(X[tr], y[tr])
            aps.append(average_precision_score(y[va], m.predict_proba(X[va])[:, 1]))
        return float(np.mean(aps))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=N_TRIALS)
    return study.best_params


def logistic(dev, test, H, cols):
    ytr = dev[f"target_{H}s"].astype(int).values
    yte = test[f"target_{H}s"].astype(int).values
    lr = Pipeline([("s", StandardScaler()),
                   ("lr", LogisticRegression(C=1.0, penalty="l2",
                                             class_weight="balanced", max_iter=2000))])
    lr.fit(dev[cols].fillna(0).values, ytr)
    p = lr.predict_proba(test[cols].fillna(0).values)[:, 1]
    return round(float(average_precision_score(yte, p)), 3)


def main():
    D, fs = C.load()
    out = {}
    for H in C.HORIZONS:
        dev, test = C.splits(D, H)
        best = tune(dev, H, fs["combined hybrid"])  # tuned once, reused across the ladder
        rows = []
        for name in C.LADDER:
            cols = fs[name]
            spw = C.scale_pos_weight(dev[f"target_{H}s"].astype(int).values)
            m = C.make_lgbm(best, spw).fit(dev[cols].values,
                                           dev[f"target_{H}s"].astype(int).values)
            proba = m.predict_proba(test[cols].values)[:, 1]
            thr = C.oof_threshold(dev, H, cols, best)
            met = C.event_metrics(test, H, (proba >= thr).astype(int), proba)
            met["feature_set"] = name
            met["n_feat"] = len(cols)
            rows.append(met)
        out[H] = {"best_params": best,
                  "logistic_AP": logistic(dev, test, H, fs["combined hybrid"]),
                  "rows": rows}
        print(f"H={H}s tuned; full-hybrid AP = "
              f"{[r['AP'] for r in rows if r['feature_set']=='combined hybrid'][0]}")
    (C.RESULTS / "ladder_results.json").write_text(json.dumps(out, indent=2))
    print("Saved results/ladder_results.json")


if __name__ == "__main__":
    main()
