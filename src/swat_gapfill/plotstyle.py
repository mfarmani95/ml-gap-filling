"""Shared matplotlib style and run colours for report figures (light surface).

Run colours follow the validated reference palette order; colour always follows the run,
never its rank. Baselines are gray; ground truth is ink.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
GRAY, LIGHT_GRAY = "#8a8984", "#d9d8d3"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

RUN_STYLE = {
    "S2": (BLUE, "S2 data graph"),
    "S1-full": (ORANGE, "S1-full (all connected)"),
    "S1-random-0": (AQUA, "S1-random (rewired S2)"),
    "S0": (YELLOW, "S0 (no graph)"),
    "S2-from-offline": (VIOLET, "S2, started from offline"),
    "S2-first": ("#86b6ef", "S2, first model"),
    "baseline:locf_causal": (GRAY, "carry forward"),
    "baseline:linear": (GRAY, "linear interpolation"),
    "baseline:mean": (LIGHT_GRAY, "training mean"),
}


def run_key(run):
    """'on-S2-from-offline' / 'v2-on-S2-from-offline' -> 'S2-from-offline'; 'v2-off-S2' -> 'S2'."""
    for prefix in ("v2-on-", "v2-off-", "on-"):
        if run.startswith(prefix):
            return run.removeprefix(prefix)
    return run


def apply():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "font.size": 9,
        }
    )


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name, flush=True)


def caption(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8, color=INK2, wrap=True)
