"""
05 - Buffer-dynamics ablation (strictly nested).

The contribution ladder in 01 combines the four feature families in
non-nested configurations, so it cannot isolate the marginal contribution of
the buffer-dynamics family conditional on everything else. This script adds the
two nested comparisons that do:

    Experiment A : radio + traffic only           (no player, no buffer)
                   == the "network burst-aware" set (73 features)
    Experiment B : full hybrid MINUS all buffer    (98 features)
    Full         : combined hybrid                 (128 features)

The marginal contribution of the buffer-dynamics family is Full - B, reported
per horizon. To keep every row directly comparable with the committed ladder,
the hyperparameters tuned in 01 (results/ladder_results.json) are reused
unchanged; this script performs no re-tuning and changes no committed number.

Run 01 first, then:  python 05_buffer_ablation.py
Output: results/buffer_ablation.json
"""
import json
import warnings
import numpy as np
import os, sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

warnings.filterwarnings("ignore")

BUFFER_TOKENS = ("buffer", "deplet", "exhaust", "deficit",
                 "replenish", "time_to_empty", "drain", "inferred_replenish")


def is_buffer(col):
    c = col.lower()
    return any(tok in c for tok in BUFFER_TOKENS)


def fit_eval(dev, test, H, cols, params):
    ytr = dev[f"target_{H}s"].astype(int).values
    spw = C.scale_pos_weight(ytr)
    m = C.make_lgbm(params, spw).fit(dev[cols].values, ytr)
    proba = m.predict_proba(test[cols].values)[:, 1]
    thr = C.oof_threshold(dev, H, cols, params)
    met = C.event_metrics(test, H, (proba >= thr).astype(int), proba)
    met["n_feat"] = len(cols)
    return met


def main():
    D, fs = C.load()
    ladder_path = C.RESULTS / "ladder_results.json"
    if not ladder_path.exists():
        raise SystemExit("Run 01_contribution_ladder.py first "
                         "(this script reuses its tuned hyperparameters).")
    ladder = json.loads(ladder_path.read_text())

    full = fs["combined hybrid"]
    cols_A = fs["network burst-aware"]            # radio + traffic, no player/buffer
    cols_B = [c for c in full if not is_buffer(c)]  # full minus ALL buffer features
    buffer_cols = [c for c in full if is_buffer(c)]

    out = {"buffer_features_removed": len(buffer_cols),
           "buffer_feature_names": buffer_cols}
    for H in C.HORIZONS:
        dev, test = C.splits(D, H)
        best = ladder[str(H)]["best_params"]      # committed tuned params
        A = fit_eval(dev, test, H, cols_A, best)
        B = fit_eval(dev, test, H, cols_B, best)
        F = fit_eval(dev, test, H, full, best)
        out[H] = {
            "radio_traffic_no_player_no_buffer": A,   # Experiment A (n=73)
            "full_minus_buffer": B,                   # Experiment B (n=98)
            "full_hybrid": F,                         # n=128
            "buffer_marginal_AP": round(F["AP"] - B["AP"], 3),
            "player_qoe_marginal_AP": round(B["AP"] - A["AP"], 3),
        }
        print(f"H={H}s  A(radio+traffic)={A['AP']}  "
              f"B(full-no-buffer)={B['AP']}  full={F['AP']}  "
              f"buffer marginal=+{out[H]['buffer_marginal_AP']}")
    (C.RESULTS / "buffer_ablation.json").write_text(json.dumps(out, indent=2))
    print("Saved results/buffer_ablation.json")


if __name__ == "__main__":
    main()
