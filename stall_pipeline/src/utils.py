"""Shared helpers: seeding, consistent plot style, and output saving."""
import os, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

# ---- house style (matches the dissertation figures) ------------------------
NAVY = "#1F3864"; MID = "#6E8CB5"; CORAL = "#B5551F"; TEAL = "#2E7D6B"; GREY = "#595959"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#CCCCCC",
                     "axes.titlecolor": NAVY, "savefig.facecolor": "white"})


def set_seed(seed: int = config.SEED):
    """Seed every source of randomness we rely on."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def save_table(df, name: str):
    """Save a results table as CSV and echo it to the console."""
    ensure_dirs()
    path = config.TABLES_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"  [table]  {path}")
    return path


def save_fig(fig, name: str):
    ensure_dirs()
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [figure] {path}")
    return path


def strip_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax
