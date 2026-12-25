"""
Stage 4 — Model: XGBoost with Optuna tuning on time-ordered CV.
The full model is tuned ONCE; the best parameters are reused across feature-set
and horizon comparisons so differences reflect the data, not re-tuning.
"""
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import config


def scale_pos_weight(y):
    pos = max((y == 1).sum(), 1)
    return (y == 0).sum() / pos


def make_model(params: dict, spw: float):
    return XGBClassifier(**params, scale_pos_weight=spw, eval_metric="logloss",
                         tree_method="hist", random_state=config.SEED, n_jobs=-1)


def tune(X, y, folds, spw, n_trials=config.N_TRIALS):
    """Optuna search maximising mean CV F1."""
    Xv = X.values if hasattr(X, "values") else X

    def objective(trial):
        p = dict(
            n_estimators=trial.suggest_int("n_estimators", 50, 300),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
        )
        scores = []
        for tr, va in folds:
            m = make_model(p, spw).fit(Xv[tr], y[tr])
            pred = (m.predict_proba(Xv[va])[:, 1] >= config.THRESHOLD).astype(int)
            scores.append(f1_score(y[va], pred, zero_division=0))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def fit(X_train, y_train, params, spw):
    return make_model(params, spw).fit(X_train, y_train)
