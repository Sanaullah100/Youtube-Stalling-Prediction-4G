"""
Stage 7 — Lead-time / pre-stall models (RQ5).
Target = "a stall begins within the next N seconds" (ongoing-stall seconds dropped).
Reports Precision@Recall=0.8 across horizons, plus episode recall and mean lead.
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


def onsets(df):
    prev = df.groupby("session_id")["buf"].shift(1).fillna(0)
    return df[(df["buf"] == 1) & (prev == 0)][["session_id", "t"]].reset_index(drop=True)


def run(df, feat_cols, best_params, train_mask, test_mask):
    play = df["buf"].values == 0
    all_onsets = onsets(df)
    train_ids = set(df.loc[train_mask, "session_id"].unique())
    test_onsets = all_onsets[~all_onsets["session_id"].isin(train_ids)]

    rows, ep_rows = [], []
    for H in config.HORIZONS:
        lab = prestall_label(df, H)
        tr = play & train_mask
        te = play & test_mask
        Xtr, ytr = df.loc[tr, feat_cols].fillna(0), lab[tr]
        Xte, yte = df.loc[te, feat_cols].fillna(0), lab[te]
        spw = model_mod.scale_pos_weight(ytr)
        m = model_mod.fit(Xtr, ytr, best_params, spw)
        proba = m.predict_proba(Xte)[:, 1]
        p_at_r, r_got = ev.precision_at_recall(yte, proba)
        mt = ev.metrics(yte, proba)
        rows.append(dict(horizon_s=H, positive_pct=round(ytr.mean() * 100, 2),
                         precision_at_recall80=round(p_at_r, 3),
                         F1=round(mt["F1"], 3), AUPRC=round(mt["AUPRC"], 3)))

        # episode-level: warned before each test onset?
        te_df = df.loc[te, ["session_id", "t"]].copy()
        te_df["pred"] = (proba >= config.THRESHOLD).astype(int)
        caught, leads = 0, []
        for sid, ot in test_onsets.itertuples(index=False):
            w = te_df[(te_df["session_id"] == sid) & (te_df["t"] >= ot - H) & (te_df["t"] <= ot - 1)]
            fired = w[w["pred"] == 1]
            if len(fired):
                caught += 1
                leads.append(ot - fired["t"].min())
        ep_rows.append(dict(horizon_s=H, episodes=len(test_onsets), caught=caught,
                            episode_recall=round(caught / max(len(test_onsets), 1), 3),
                            mean_lead_s=round(float(np.mean(leads)), 2) if leads else np.nan))

    return pd.DataFrame(rows), pd.DataFrame(ep_rows)


def figure(df_patr):
    fig, ax = utils.plt.subplots(figsize=(5.2, 3.2), dpi=200)
    ax.plot(df_patr["horizon_s"], df_patr["precision_at_recall80"], "o-", color=NAVY)
    for _, r in df_patr.iterrows():
        ax.text(r["horizon_s"], r["precision_at_recall80"] + 0.02,
                f"{r['precision_at_recall80']:.3f}", ha="center", fontsize=8, color=GREY)
    ax.set_xlabel("Prediction horizon N (s)", fontsize=9, color=GREY)
    ax.set_ylabel("Precision @ Recall = 0.80", fontsize=9, color=GREY)
    ax.set_ylim(0, 1); ax.set_xticks(config.HORIZONS)
    ax.set_title("RQ5 — lead-time vs precision", fontsize=10)
    ax.grid(alpha=.25); utils.strip_axes(ax)
    return fig
