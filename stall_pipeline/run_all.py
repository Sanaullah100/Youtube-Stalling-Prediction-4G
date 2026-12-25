"""
Orchestrator — runs the whole pipeline end to end and writes every table and
figure into results/.  Reproducible: one data path, one window, one split, one seed.

Usage:
    python run_all.py
"""
import json, sys, traceback
import numpy as np, pandas as pd

import config
from src import utils, data_loader, features, baselines, model, evaluate as ev
from src import explain, leadtime, error_analysis, logistic, physics


def banner(t):
    print("\n" + "#" * 72 + f"\n# {t}\n" + "#" * 72)


def main():
    utils.set_seed()
    utils.ensure_dirs()

    # ---- Stage 1-2: load, features, split --------------------------------
    banner("STAGE 1-2  Load, clean, features (window = %d)" % config.WINDOW)
    df0 = data_loader.load()
    df, colfeats, physfeats = features.build_features(df0, config.WINDOW)
    fsets = features.feature_sets(colfeats, config.WINDOW, physfeats)
    train_mask, test_mask, train_ids, order = features.temporal_split(df)
    folds = features.cv_folds(df.loc[train_mask], train_ids, order)
    y_train = df.loc[train_mask, "buf"].values
    y_test = df.loc[test_mask, "buf"].values
    sess_test = df.loc[test_mask, "session_id"].values
    full = fsets["full"]
    print(f"Train {train_mask.sum():,} | Test {test_mask.sum():,} | "
          f"features(full) {len(full)} | test buffering {y_test.mean()*100:.2f}%")

    # ---- Stage 4: tune the full model ONCE -------------------------------
    banner("STAGE 4  Tune XGBoost (once, reused)")
    spw = model.scale_pos_weight(y_train)
    best = model.tune(df.loc[train_mask, full].fillna(0), y_train, folds, spw)
    (config.RESULTS_DIR / "best_params.json").write_text(json.dumps(best, indent=2))
    print("best params:", best)
    full_model = model.fit(df.loc[train_mask, full].fillna(0), y_train, best, spw)
    proba_full = full_model.predict_proba(df.loc[test_mask, full].fillna(0))[:, 1]
    pred_full = (proba_full >= config.THRESHOLD).astype(int)

    # ---- Logistic-regression comparator (linear ML baseline) -------------
    banner("Fit logistic regression (standardised, L2, class-balanced)")
    Xtr_full = df.loc[train_mask, full].fillna(0)
    Xte_full = df.loc[test_mask, full].fillna(0)
    best_C = logistic.tune_C(Xtr_full, y_train, folds)
    (config.RESULTS_DIR / "logreg_best_C.json").write_text(json.dumps({"C": best_C}, indent=2))
    print("logreg best C:", best_C)
    lr_model = logistic.fit(Xtr_full, y_train, best_C)
    proba_lr = lr_model.predict_proba(Xte_full)[:, 1]
    pred_lr = (proba_lr >= config.THRESHOLD).astype(int)

    # ---- RQ1: model vs baselines, radio-only vs full ---------------------
    try:
        banner("RQ1  XGBoost vs baselines; radio-only vs full")
        rows = []
        bl = baselines.all_baselines(df.loc[train_mask], df.loc[test_mask], config.WINDOW)
        for name, pred in bl.items():
            rows.append(dict(model=name, **{k: round(v, 3) for k, v in ev.binary_metrics(y_test, pred).items()},
                             AUROC=np.nan, AUPRC=np.nan))
        # linear ML baseline (logistic regression) on the full feature set
        rows.append(dict(model="LogReg full", **{k: round(v, 3) for k, v in ev.metrics(y_test, proba_lr).items()}))
        for name in ["full", "radio_only", "radio_quality"]:
            m = full_model if name == "full" else model.fit(df.loc[train_mask, fsets[name]].fillna(0), y_train, best, spw)
            pb = proba_full if name == "full" else m.predict_proba(df.loc[test_mask, fsets[name]].fillna(0))[:, 1]
            rows.append(dict(model=f"XGBoost {name}", **{k: round(v, 3) for k, v in ev.metrics(y_test, pb).items()}))
        rq1 = pd.DataFrame(rows); utils.save_table(rq1, "rq1_model_vs_baselines"); print(rq1.to_string(index=False))

        xf = ev.per_session_f1(y_test, pred_full, sess_test)
        comps = {**bl, "LogReg full": pred_lr}      # include the linear ML baseline
        sig = [dict(comparison=f"XGBoost full vs {n}",
                    p_value=round(ev.wilcoxon_vs(xf, ev.per_session_f1(y_test, p, sess_test)), 4))
               for n, p in comps.items()]
        utils.save_table(pd.DataFrame(sig), "rq1_wilcoxon"); print(pd.DataFrame(sig).to_string(index=False))
    except Exception:
        print("RQ1 FAILED\n", traceback.format_exc())

    # ---- RQ2: SHAP explainability ----------------------------------------
    try:
        banner("RQ2  SHAP importance by KPI and window position")
        imp = explain.shap_importance(full_model, df.loc[test_mask, full].fillna(0), full, config.WINDOW)
        tab = explain.by_signal_table(imp, config.WINDOW)
        utils.save_table(tab, "rq2_shap_by_signal"); print(tab.to_string(index=False))
        utils.save_fig(explain.figure_by_signal(tab), "rq2_shap_by_signal")
    except Exception:
        print("RQ2 FAILED\n", traceback.format_exc())

    # ---- RQ2b: logistic-regression importance (cross-check on SHAP) -------
    try:
        banner("RQ2b  Logistic-regression importance (coefficients + permutation)")
        ct = logistic.coef_table(lr_model, full)
        utils.save_table(ct.head(15), "rq2b_logreg_top_coefficients")
        print("Top standardised coefficients (sign = direction):")
        print(ct.head(10).to_string(index=False))
        ck = logistic.coef_by_kpi(ct)
        utils.save_table(ck, "rq2b_logreg_coef_by_kpi"); print(ck.to_string(index=False))
        pk = logistic.permutation_by_kpi(lr_model, Xte_full, y_test, full)
        utils.save_table(pk, "rq2b_logreg_perm_by_kpi"); print(pk.to_string(index=False))
        utils.save_fig(logistic.figure_importance(ck, pk), "rq2b_logreg_importance")
    except Exception:
        print("RQ2b FAILED\n", traceback.format_exc())

    # ---- PHYSICS: Shannon-capacity + z-score + slope features ------------
    try:
        banner("PHYSICS  full vs full+physics (Shannon capacity, z-score, slope)")
        fp = fsets["full_physics"]; phys = fsets["physics"]
        # re-tune for full+physics so the comparison is fair (extra features)
        best_fp = model.tune(df.loc[train_mask, fp].fillna(0), y_train, folds, spw)
        fp_model = model.fit(df.loc[train_mask, fp].fillna(0), y_train, best_fp, spw)
        proba_fp = fp_model.predict_proba(df.loc[test_mask, fp].fillna(0))[:, 1]
        pred_fp = (proba_fp >= config.THRESHOLD).astype(int)
        # physics-only model (reuse base tuning)
        po_model = model.fit(df.loc[train_mask, phys].fillna(0), y_train, best, spw)
        proba_po = po_model.predict_proba(df.loc[test_mask, phys].fillna(0))[:, 1]
        rows = [
            dict(model="full (baseline)", n_features=len(full),
                 **{k: round(v, 3) for k, v in ev.metrics(y_test, proba_full).items()}),
            dict(model="physics only", n_features=len(phys),
                 **{k: round(v, 3) for k, v in ev.metrics(y_test, proba_po).items()}),
            dict(model="full + physics", n_features=len(fp),
                 **{k: round(v, 3) for k, v in ev.metrics(y_test, proba_fp).items()}),
        ]
        pc = pd.DataFrame(rows); utils.save_table(pc, "physics_feature_comparison")
        print(pc.to_string(index=False))
        p = ev.wilcoxon_vs(ev.per_session_f1(y_test, pred_full, sess_test),
                           ev.per_session_f1(y_test, pred_fp, sess_test))
        print(f"Wilcoxon full vs full+physics: p = {p:.4f}")
        utils.save_table(pd.DataFrame([dict(comparison="full vs full+physics", p_value=round(p, 4))]),
                         "physics_wilcoxon")
        (config.RESULTS_DIR / "physics_best_params.json").write_text(json.dumps(best_fp, indent=2))
        # confusion matrices (Tier 3)
        cm_rows = [dict(model="full (baseline)", **physics.confusion_counts(y_test, pred_full)),
                   dict(model="full + physics", **physics.confusion_counts(y_test, pred_fp))]
        utils.save_table(pd.DataFrame(cm_rows), "confusion_counts"); print(pd.DataFrame(cm_rows).to_string(index=False))
        utils.save_fig(physics.confusion_figure(y_test, pred_full, "Confusion — full model"), "cm_full")
        utils.save_fig(physics.confusion_figure(y_test, pred_fp, "Confusion — full + physics"), "cm_full_physics")
    except Exception:
        print("PHYSICS FAILED\n", traceback.format_exc())

    # ---- EDA: buffering rate vs KPI slope (Tier 2) -----------------------
    try:
        banner("EDA  Buffering rate vs slope and z-score of SINR / RSRP")
        utils.save_fig(physics.slope_buffering_figure(df, test_mask, kpis=("SINR", "RSRP")),
                       "eda_slope_buffering")
        utils.save_fig(physics.zscore_buffering_figure(df, test_mask, kpis=("SINR", "RSRP")),
                       "eda_zscore_buffering")
        utils.save_fig(physics.shannon_validation_figure(df, test_mask),
                       "eda_shannon_validation")
    except Exception:
        print("EDA FAILED\n", traceback.format_exc())

    # ---- RQ4: temporal vs instantaneous ----------------------------------
    try:
        banner("RQ4  Instantaneous (t-1) vs full temporal")
        inst = model.fit(df.loc[train_mask, fsets["instantaneous"]].fillna(0), y_train, best, spw)
        pbi = inst.predict_proba(df.loc[test_mask, fsets["instantaneous"]].fillna(0))[:, 1]
        rq4 = pd.DataFrame([
            dict(model="instantaneous (t-1)", n_features=len(fsets["instantaneous"]),
                 **{k: round(v, 3) for k, v in ev.metrics(y_test, pbi).items()}),
            dict(model="full temporal", n_features=len(full),
                 **{k: round(v, 3) for k, v in ev.metrics(y_test, proba_full).items()}),
        ])
        utils.save_table(rq4, "rq4_temporal_vs_instant"); print(rq4.to_string(index=False))
        p = ev.wilcoxon_vs(ev.per_session_f1(y_test, pred_full, sess_test),
                           ev.per_session_f1(y_test, (pbi >= config.THRESHOLD).astype(int), sess_test))
        print(f"Wilcoxon full vs instantaneous: p = {p:.4f}")
    except Exception:
        print("RQ4 FAILED\n", traceback.format_exc())

    # ---- RQ5: lead-time --------------------------------------------------
    try:
        banner("RQ5  Pre-stall lead-time, Precision@Recall=0.8")
        patr, epi = leadtime.run(df, full, best, train_mask, test_mask)
        utils.save_table(patr, "rq5_precision_at_recall"); print(patr.to_string(index=False))
        utils.save_table(epi, "rq5_episode_leadtime"); print(epi.to_string(index=False))
        utils.save_fig(leadtime.figure(patr), "rq5_leadtime")
    except Exception:
        print("RQ5 FAILED\n", traceback.format_exc())

    # ---- Error analysis & sensitivity ------------------------------------
    try:
        banner("ERROR ANALYSIS & SENSITIVITY")
        fa = error_analysis.false_alerts(df, test_mask, proba_full, y_test)
        utils.save_table(fa, "err_false_alerts"); print(fa.to_string(index=False))
        sw = error_analysis.threshold_sweep(df, test_mask, proba_full, y_test)
        utils.save_table(sw, "err_threshold_sweep"); print(sw.to_string(index=False))
        utils.save_fig(error_analysis.figure_threshold(sw), "err_threshold_sweep")
        fs = error_analysis.feature_subset_sensitivity(df, fsets, best, train_mask, test_mask, y_train, y_test)
        utils.save_table(fs, "err_feature_subsets"); print(fs.to_string(index=False))
    except Exception:
        print("ERROR ANALYSIS FAILED\n", traceback.format_exc())

    # ---- Window-length sensitivity ---------------------------------------
    try:
        banner("SENSITIVITY  Window length (fixed hyper-parameters)")
        rows = []
        for w in config.WINDOW_SWEEP:
            dfw, cfw, _ = features.build_features(df0, w)
            fw = features.feature_sets(cfw, w)["full"]
            trm, tem, trid, odr = features.temporal_split(dfw)
            ytr, yte = dfw.loc[trm, "buf"].values, dfw.loc[tem, "buf"].values
            mw = model.fit(dfw.loc[trm, fw].fillna(0), ytr, best, model.scale_pos_weight(ytr))
            pbw = mw.predict_proba(dfw.loc[tem, fw].fillna(0))[:, 1]
            rows.append(dict(window_s=w, n_features=len(fw), **{k: round(v, 3) for k, v in ev.metrics(yte, pbw).items()}))
        ws = pd.DataFrame(rows); utils.save_table(ws, "sensitivity_window"); print(ws.to_string(index=False))
    except Exception:
        print("WINDOW SENSITIVITY FAILED\n", traceback.format_exc())

    banner("DONE — all tables in results/tables, figures in results/figures")


if __name__ == "__main__":
    main()
