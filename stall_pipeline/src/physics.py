"""
Physics-informed / anomaly analysis (Tiers 1-3).

  Tier 1  physics + z-score features are built in features.py (CAP_*, *_z, *_slope);
          this module provides the comparison plumbing and the confusion matrix.
  Tier 2  buffering-vs-slope exploratory figure (how stall rate rises as SINR/RSRP
          fall) — the "slope graph" the supervisor asked for.
  Tier 3  confusion-matrix figure + counts for the chosen model.

Shannon spectral efficiency: CAP = log2(1 + 10^(SINR_dB/10)) — the physical link
between signal quality and achievable rate, so predictions are grounded in the
radio physics rather than being purely statistical.
"""
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
import config
from . import utils
from .utils import NAVY, MID, CORAL, GREY


# ---------------------------------------------------------------------------
# Tier 2 — buffering rate vs a derived quantity (slope / |slope| / z-score)
# ---------------------------------------------------------------------------
def _rate_bins(sub, valcol, bins=8):
    """Equal-count (rank-based) bins of `valcol` in a [valcol, buf] frame, with the
    buffering rate per bin. Rank binning is robust to ties — important for
    slow-changing KPIs like RSRP, where plain quantile cuts collapse to a couple
    of bins."""
    sub = sub.dropna(subset=[valcol, "buf"])
    if sub.empty:
        return pd.DataFrame(columns=["x", "buffering_pct", "n"])
    nb = int(min(bins, max(sub[valcol].nunique(), 1)))
    lab = pd.qcut(sub[valcol].rank(method="first"), nb, labels=False, duplicates="drop")
    grp = sub.assign(_b=lab).groupby("_b", observed=True)
    return pd.DataFrame({
        "x": grp[valcol].mean().values,
        "buffering_pct": (grp["buf"].mean() * 100).values,
        "n": grp["buf"].size().values,
    })


def binned_rate(df, mask, col, bins=8):
    """Equal-count (rank-based) bins of `col` with the buffering rate per bin."""
    return _rate_bins(df.loc[mask, [col, "buf"]].copy(), col, bins)


def _eda_panel(ax, df, mask, col, kpi, kind):
    d = binned_rate(df, mask, col)
    ax.plot(d["x"], d["buffering_pct"], "-o", color=NAVY, ms=4, lw=1.6)
    if kind == "slope":
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        ax.set_title(f"{kpi}: stall rate vs slope", fontsize=9, color=NAVY)
        ax.set_xlabel(f"{kpi} slope (per s)  — falling ◄   ► rising", fontsize=8, color=GREY)
    else:  # z-score
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        ax.set_title(f"{kpi}: stall rate vs z-score", fontsize=9, color=NAVY)
        ax.set_xlabel(f"{kpi} z-score (SDs from recent baseline)", fontsize=8, color=GREY)
    ax.set_ylabel("Buffering rate (%)", fontsize=8, color=GREY)
    utils.strip_axes(ax)


def slope_buffering_figure(df, mask, kpis=("SINR", "RSRP")):
    """Buffering rate vs the MAGNITUDE of the per-second change (|slope|).
    Using |slope| rather than signed slope avoids the ambiguous, noisy region
    around zero (a steady signal can be steadily good or stuck bad) and gives a
    clean, monotonic 'more volatility -> more buffering' reading."""
    kpis = [k for k in kpis if f"{k}_slope" in df.columns]
    fig, axes = utils.plt.subplots(1, len(kpis), figsize=(3.6 * len(kpis), 3.1), dpi=200)
    if len(kpis) == 1:
        axes = [axes]
    for ax, kpi in zip(axes, kpis):
        sub = pd.DataFrame({"v": df.loc[mask, f"{kpi}_slope"].abs(),
                            "buf": df.loc[mask, "buf"]})
        d = _rate_bins(sub, "v")
        ax.plot(d["x"], d["buffering_pct"], "-o", color=NAVY, ms=4, lw=1.6)
        ax.set_title(f"{kpi}: stall rate vs |slope|", fontsize=9, color=NAVY)
        ax.set_xlabel(f"|{kpi} slope| (per s)  — larger = more volatile", fontsize=8, color=GREY)
        ax.set_ylabel("Buffering rate (%)", fontsize=8, color=GREY)
        utils.strip_axes(ax)
    fig.suptitle("Buffering rises as the signal becomes more volatile (|slope|)",
                 fontsize=10, color=NAVY, y=1.00)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def shannon_validation_figure(df, mask):
    """Empirical counterpart to the Shannon theorem: buffering rate vs the SINR
    LEVEL and vs the Shannon capacity LEVEL (CAP). If the data follow Shannon,
    buffering should fall as SINR / capacity rise. This is the Shannon-relevant
    graph (about signal LEVEL), distinct from the slope/volatility EDA."""
    panels = [("SINR_lag1", "SINR level (dB)"), ("CAP_lag1", "Shannon capacity (bits/s/Hz)")]
    panels = [(c, lab) for c, lab in panels if c in df.columns]
    fig, axes = utils.plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.1), dpi=200)
    if len(panels) == 1:
        axes = [axes]
    for ax, (col, lab) in zip(axes, panels):
        d = binned_rate(df, mask, col)
        ax.plot(d["x"], d["buffering_pct"], "-o", color=NAVY, ms=4, lw=1.6)
        ax.set_title(f"stall rate vs {lab.split(' (')[0]}", fontsize=9, color=NAVY)
        ax.set_xlabel(lab, fontsize=8, color=GREY)
        ax.set_ylabel("Buffering rate (%)", fontsize=8, color=GREY)
        utils.strip_axes(ax)
    fig.suptitle("Empirical Shannon check: buffering rate vs SINR level and capacity",
                 fontsize=10, color=NAVY, y=1.00)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def zscore_buffering_figure(df, mask, kpis=("SINR", "RSRP")):
    kpis = [k for k in kpis if f"{k}_z" in df.columns]
    fig, axes = utils.plt.subplots(1, len(kpis), figsize=(3.6 * len(kpis), 3.1), dpi=200)
    if len(kpis) == 1:
        axes = [axes]
    for ax, kpi in zip(axes, kpis):
        _eda_panel(ax, df, mask, f"{kpi}_z", kpi, "z")
    fig.suptitle("Buffering rises as KPIs deviate from their recent baseline (z-score)",
                 fontsize=10, color=NAVY, y=1.00)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ---------------------------------------------------------------------------
# Tier 3 — confusion matrix
# ---------------------------------------------------------------------------
def confusion_counts(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def confusion_figure(y_true, pred, title="Confusion matrix"):
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    fig, ax = utils.plt.subplots(figsize=(3.6, 3.2), dpi=200)
    ax.imshow(cm, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    vmax = cm.max() or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}", ha="center", va="center",
                    fontsize=10, color="white" if cm[i, j] > 0.5 * vmax else NAVY)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No stall", "Stall"], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No stall", "Stall"], fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9, color=GREY)
    ax.set_ylabel("Actual", fontsize=9, color=GREY)
    ax.set_title(title, fontsize=10, color=NAVY)
    return fig
