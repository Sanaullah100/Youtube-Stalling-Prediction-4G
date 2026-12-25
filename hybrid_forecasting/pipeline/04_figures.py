"""
04 - Figures for the dissertation.

Regenerates, from the saved result files and the published dataset:
  - fig_ladder_ap.png     contribution ladder (AP by feature layer, both horizons)
  - fig_pr_<H>.png        precision-recall curves (hybrid / radio-only / logistic)
  - fig_cm_<H>.png        hybrid confusion matrix

Output: results/*.png

Run (after 01 and 02):  python 04_figures.py
"""
import json
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
import os, sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

warnings.filterwarnings("ignore")
NAVY, MID, RED, GREY = "#1F3864", "#8FAADC", "#C0392B", "#7F7F7F"


def main():
    D, fs = C.load()
    ladder = json.loads((C.RESULTS / "ladder_results.json").read_text())
    analysis = json.loads((C.RESULTS / "analysis_results.json").read_text())

    # contribution-ladder AP bar chart
    labels = ["Radio\nbaseline", "+ traffic\nburst", "+ player", "player +\nbuffer", "Full\nhybrid"]
    ap = {H: [next(r["AP"] for r in ladder[str(H)]["rows"] if r["feature_set"] == s)
              for s in C.LADDER] for H in C.HORIZONS}
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(C.LADDER)); w = 0.38
    ax.bar(x - w/2, ap[10], w, label="10 s", color=MID)
    ax.bar(x + w/2, ap[30], w, label="30 s", color=NAVY)
    for i, (a, b) in enumerate(zip(ap[10], ap[30])):
        ax.text(i - w/2, a + .02, f"{a:.2f}", ha="center", fontsize=7)
        ax.text(i + w/2, b + .02, f"{b:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Average Precision"); ax.set_ylim(0, 1); ax.legend(); ax.grid(alpha=.25, axis="y")
    ax.set_title("Contribution ladder: AP by feature layer", color=NAVY)
    fig.tight_layout(); fig.savefig(C.RESULTS / "fig_ladder_ap.png", dpi=150); plt.close(fig)

    for H in C.HORIZONS:
        dev, test = C.splits(D, H)
        best = ladder[str(H)]["best_params"]
        ytr = dev[f"target_{H}s"].astype(int).values
        yte = test[f"target_{H}s"].astype(int).values
        spw = C.scale_pos_weight(ytr)
        ch, rb = fs["combined hybrid"], fs["network baseline"]
        ph = C.make_lgbm(best, spw).fit(dev[ch].values, ytr).predict_proba(test[ch].values)[:, 1]
        pr_ = C.make_lgbm(best, spw).fit(dev[rb].values, ytr).predict_proba(test[rb].values)[:, 1]

        # PR curves
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        for sc, lab, col, ls in [(ph, "Hybrid", NAVY, "-"), (pr_, "Radio-only", MID, "--")]:
            p, r, _ = precision_recall_curve(yte, sc)
            ax.plot(r, p, color=col, ls=ls, lw=2,
                    label=f"{lab} (AP={average_precision_score(yte, sc):.3f})")
        ax.axhline(yte.mean(), color=GREY, ls=":", lw=1, label=f"Prevalence ({yte.mean():.3f})")
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=8); ax.grid(alpha=.25); ax.set_title(f"Precision-Recall ({H}s)", color=NAVY)
        fig.tight_layout(); fig.savefig(C.RESULTS / f"fig_pr_{H}.png", dpi=150); plt.close(fig)

        # confusion matrix
        c = analysis[str(H)]["confusion"]
        cm = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
        fig, ax = plt.subplots(figsize=(4, 3.5)); ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else NAVY)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["No stall", "Stall"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["No stall", "Stall"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Hybrid confusion ({H}s)", color=NAVY)
        fig.tight_layout(); fig.savefig(C.RESULTS / f"fig_cm_{H}.png", dpi=150); plt.close(fig)
        print(f"H={H}s figures written")
    print("Saved figures to results/")


if __name__ == "__main__":
    main()
