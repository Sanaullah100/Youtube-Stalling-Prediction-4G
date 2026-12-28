"""
Stage 7 — Lead-time / pre-stall models (RQ4).
Target = "a stall begins within the next H seconds" (ongoing-stall seconds dropped).

This stage reports two things per horizon:
  (1) a retrospective Precision@Recall=0.80 diagnostic (operating-point-free), and
  (2) an episode-level early-warning evaluation at an INDEPENDENTLY FROZEN
      per-horizon threshold.

Frozen-threshold protocol (matches the dissertation, Section 4.5 / 4.8.2):
  - For each horizon H the decision threshold is chosen on OUT-OF-FOLD training
    predictions as the lowest value achieving >= TARGET_RECALL second-level
    recall, then frozen and applied unchanged to the test partition.
  - Episode recall, lead time (reported as MEDIAN and inter-quartile range) and
    the false-alert burden (false-positive seconds per hour) are computed on the
    held-out test partition.

Eligibility mask:
  - A playing second is eligible only if its full H-second forward window lies
    within the session (or it is itself a pre-stall positive).  The final H
    seconds of a session, whose forward window is incomplete, are therefore
    excluded from both training and evaluation so they are not silently treated
    as negatives.

NOTE: exact frozen thresholds and episode-recall values depend on library
versions and the out-of-fold split; the qualitative conclusions (median lead
approx. equal to the horizon, and a false-alert burden that falls as the horizon
grows) are stable.
"""
import numpy as np, pandas as pd
import config
from . import model as model_mod
from . import evaluate as ev
from . import utils
from .utils import NAVY, CORAL, GREY


def prestall_label(df, horizon):
    """1 if any buffering second occurs within the next `horizon` seconds (per session)."""
    fut = np.zeros(len(df), dtype=bool)
    for n in range(1, horizon + 1):
        s = df.groupby("session_id")["buf"].shift(-n).fillna(0).values
        fut = fut | (s == 1)
    return fut.astype(int)


def eligible_mask(df, horizon, label):
    """True where the H-second forward window is complete within the session.

    The last `horizon` seconds of each session have an incomplete forward window;
    they are eligible only if they are already pre-stall positives.
    """
    tmax = df.groupby("session_id")["t"].transform("max").values
    complete = (tmax - df["t"].values) >= horizon
    return complete | (np.asarray(label) == 1)


def onsets(df):
    prev = df.groupby("session_id")["buf"].shift(1).fillna(0)
    return df[(df["buf"] == 1) & (prev == 0)][["session_id", "t"]].reset_index(drop=True)


def _oof_proba(tr_df, feat_cols, best_params, y_tr):
    """Out-of-fold probabilities on the (already-subset) TRAIN rows.

    ``tr_df`` is the eligible training playing rows; ``y_tr`` the aligned
    pre-stall labels.  Uses an expanding, session-grouped split so folds respect
    time order and no session appears in both its own training and validation
    folds.
    """
    order = tr_df.groupby("session_id")["Epoch ms"].min().sort_values()
    blocks = np.array_split(list(order.index), config.N_FOLDS + 1)
    sids = tr_df["session_id"].values
    X = tr_df[feat_cols].fillna(0)
    y = np.asarray(y_tr)
    oof = np.full(len(tr_df), np.nan)
    for k in range(1, config.N_FOLDS + 1):
        fit = np.isin(sids, list(set(np.concatenate(blocks[:k]))))
        val = np.isin(sids, list(set(blocks[k])))
        if y[fit].sum() == 0 or val.sum() == 0:
            continue
        spw = model_mod.scale_pos_weight(y[fit])
        m = model_mod.fit(X[fit], y[fit], best_params, spw)
        oof[val] = m.predict_proba(X[val])[:, 1]
    return oof, y


def _freeze_threshold(oof, y, target_recall):
    """Lowest threshold achieving >= target_recall on out-of-fold predictions."""
    ok = ~np.isnan(oof)
    if ok.sum() == 0 or y[ok].sum() == 0:
        return config.THRESHOLD
    o, yy = oof[ok], y[ok]
    chosen = config.THRESHOLD
    for thr in np.round(np.arange(0.01, 0.991, 0.001), 3):
        rec = (o[(yy == 1)] >= thr).mean()  # recall at this threshold
        if rec >= target_recall:
            chosen = float(thr)
        else:
            break
    return chosen


def run(df, feat_cols, best_params, train_mask, test_mask):
    play = df["buf"].values == 0
    all_onsets = onsets(df)
    train_ids = set(df.loc[train_mask, "session_id"].unique())
    test_onsets = all_onsets[~all_onsets["session_id"].isin(train_ids)]

    rows, ep_rows = [], []
    for H in config.HORIZONS:
        lab = prestall_label(df, H)
        elig = eligible_mask(df, H, lab)                       # exclude incomplete-window tails
        train_arr = np.asarray(train_mask); test_arr = np.asarray(test_mask)
        tr = play & train_arr & elig
        te = play & test_arr & elig
        Xtr, ytr = df.loc[tr, feat_cols].fillna(0), lab[tr]
        Xte, yte = df.loc[te, feat_cols].fillna(0), lab[te]
        spw = model_mod.scale_pos_weight(ytr)
        m = model_mod.fit(Xtr, ytr, best_params, spw)
        proba = m.predict_proba(Xte)[:, 1]

        # (1) retrospective Precision@Recall diagnostic
        p_at_r, r_got = ev.precision_at_recall(yte, proba)
        mt = ev.metrics(yte, proba)
        rows.append(dict(horizon_s=H, positive_pct=round(ytr.mean() * 100, 2),
                         precision_at_recall80=round(p_at_r, 3),
                         F1=round(mt["F1"], 3), AUPRC=round(mt["AUPRC"], 3)))

        # (2) frozen per-horizon threshold from out-of-fold TRAIN predictions
        oof, ytr_all = _oof_proba(df.loc[tr], feat_cols, best_params, ytr)
        thr = _freeze_threshold(oof, ytr_all, config.TARGET_RECALL)
        pred = (proba >= thr).astype(int)

        # episode-level: warned before each test onset? lead = onset - earliest alert
        te_df = df.loc[te, ["session_id", "t"]].copy()
        te_df["pred"] = pred
        warned, leads = 0, []
        for sid, ot in test_onsets.itertuples(index=False):
            w = te_df[(te_df["session_id"] == sid) & (te_df["t"] >= ot - H) & (te_df["t"] <= ot - 1)]
            fired = w[w["pred"] == 1]
            if len(fired):
                warned += 1
                leads.append(ot - fired["t"].min())
        leads = np.array(leads, dtype=float)

        # false-alert burden: false-positive playing seconds per hour (1 row = 1 s)
        fp = int(((pred == 1) & (yte == 0)).sum())
        test_secs = int(te.sum())
        fa_per_h = round(fp / (test_secs / 3600.0), 1) if test_secs else np.nan

        ep_rows.append(dict(
            horizon_s=H, frozen_threshold=round(thr, 3),
            episodes=len(test_onsets), warned=warned, missed=len(test_onsets) - warned,
            episode_recall=round(warned / max(len(test_onsets), 1), 3),
            median_lead_s=round(float(np.median(leads)), 1) if len(leads) else np.nan,
            lead_iqr_s=(f"{np.percentile(leads, 25):.0f}-{np.percentile(leads, 75):.0f}"
                        if len(leads) else ""),
            false_alert_s_per_h=fa_per_h))

    return pd.DataFrame(rows), pd.DataFrame(ep_rows)


def figure(df_patr):
    fig, ax = utils.plt.subplots(figsize=(5.2, 3.2), dpi=200)
    ax.plot(df_patr["horizon_s"], df_patr["precision_at_recall80"], "o-", color=NAVY)
    for _, r in df_patr.iterrows():
        ax.text(r["horizon_s"], r["precision_at_recall80"] + 0.02,
                f"{r['precision_at_recall80']:.3f}", ha="center", fontsize=8, color=GREY)
    ax.set_xlabel("Prediction horizon H (s)", fontsize=9, color=GREY)
    ax.set_ylabel("Precision @ Recall = 0.80", fontsize=9, color=GREY)
    ax.set_ylim(0, 1); ax.set_xticks(config.HORIZONS)
    ax.set_title("RQ4 — lead-time vs precision", fontsize=10)
    ax.grid(alpha=.25); utils.strip_axes(ax)
    return fig
