"""Regenerate every packaged figure from the packaged CSV/JSON files only.

Run from the package root (report_materials_complete/):

    python 08_figures/plotting_scripts/make_figures.py            # all figures
    python 08_figures/plotting_scripts/make_figures.py P01 G03    # selected figure IDs

Requires numpy, pandas, matplotlib (no GPU, no SWaT raw data, no training environment).
Every figure is written as PDF, SVG and PNG to 08_figures/<group>/ and listed in
08_figures/FIGURE_CATALOG.csv with its inputs, metric, mode, seeds and evidence level.
All results are on the 2015 VALIDATION period; nothing here uses the reserved test period.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

PKG = Path(__file__).resolve().parents[2]
R = PKG / "07_results"
G = PKG / "03_graph_construction"
PH = PKG / "05_physics_formulations"
FIG = PKG / "08_figures"

# ---------------------------------------------------------------- style
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY, LIGHT = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#8a8984", "#d9d8d3",
)  # fmt: skip
# experiment colours (fixed across figures)
EXP = {
    "v2-on-S4": ("S4", BLUE), "v2-on-S4+mass": ("S4 + mass", AQUA),
    "v2-on-S4+mass+act": ("S4 + mass + actuator", VIOLET), "v2-on-S2B": ("S2B", ORANGE),
    "v2-on-S2B+mass": ("S2B + mass", YELLOW),
}  # fmt: skip
GRAPH_COLOR = {"S0": YELLOW, "S1-random-0": "#8fd9bd", "R-S2-0": "#5fbf9a", "S1-full": "#f3b08f",
               "S1-full-xbw": "#d98c6a", "S2": "#86b6ef", "S2bw": "#5a95d9", "S2B": ORANGE,
               "S4": BLUE, "S5": VIOLET, "R-S5-0": "#a99ee8", "S2-init-off": GRAY}  # fmt: skip
LEVEL_FLOW = ["LIT101", "LIT301", "LIT401", "FIT101", "FIT201", "FIT301", "FIT401",
              "FIT501", "FIT502", "FIT503", "FIT601"]  # fmt: skip
CATALOG = []


def style():
    plt.rcParams["svg.hashsalt"] = "swat-report-materials"  # deterministic SVG ids
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8, "font.size": 9,
    })  # fmt: skip


def save(fig, group, fid, name, inputs, metric, mode, seeds, evidence, note=""):
    out = FIG / group
    out.mkdir(parents=True, exist_ok=True)
    meta = {"pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}, "png": {}}
    for ext in ("pdf", "svg", "png"):  # fixed metadata: reruns give identical files
        fig.savefig(out / f"{fid}_{name}.{ext}", dpi=200, bbox_inches="tight", metadata=meta[ext])
    plt.close(fig)
    CATALOG.append({"id": fid, "file": f"08_figures/{group}/{fid}_{name}.[pdf|svg|png]",
                    "inputs": inputs, "metric": metric, "mode": mode, "seeds": seeds,
                    "evidence": evidence, "period": "validation (2015)" if evidence != "schematic" else "-",
                    "note": note})  # fmt: skip
    print("wrote", fid, name)


def caption(fig, text, y=-0.03):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=7.5, color=INK2, wrap=True)


# ---------------------------------------------------------------- schematics
def box(ax, x, y, w, h, text, color=LIGHT, fs=8, ec=INK2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, a, b, color=INK2, style="-|>", lw=1.3, ls="-"):
    ax.add_patch(
        FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, lw=lw, linestyle=ls)
    )


def fig_process():
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 14)
    ax.axis("off")
    stages = [
        ("Stage 1\nraw water", 0.4, "T101 (LIT101)\ninlet FIT101, valve MV101\npumps P101/P102"),
        (
            "Stage 2\nchemical dosing",
            5.4,
            "FIT201, MV201\nAIT201 cond., AIT202 pH, AIT203 ORP\ndosing P201-P206",
        ),
        (
            "Stage 3\nultrafiltration (UF)",
            10.4,
            "T301 (LIT301)\nUF feed P301/P302, FIT301\nDPIT301, valves MV301-MV304",
        ),
        (
            "Stage 4\ndechlorination",
            15.4,
            "T401 (LIT401), P401/P402\nFIT401, UV401\nbisulfite P403/P404, AIT401/402",
        ),
        (
            "Stage 5\nreverse osmosis (RO)",
            20.4,
            "AIT501-504, FIT501-504\nPIT501-503, P501/P502\npermeate / reject",
        ),
        (
            "Stage 6\npermeate & backwash",
            25.4,
            "permeate store (P601 return)\nbackwash tank, P602\nFIT601 backwash flow",
        ),
    ]
    for title, x, body in stages:
        box(ax, x, 6.0, 4.2, 5.4, "", color="#f0efec")
        ax.text(x + 2.1, 10.8, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + 2.1, 8.3, body, ha="center", va="center", fontsize=7.4)
    # main water path (documented, S1/S3 Fig. 2)
    for i in range(5):
        arrow(ax, (0.4 + 5 * i + 4.2, 7.0), (0.4 + 5 * (i + 1), 7.0), color=BLUE, lw=2)
    ax.text(15, 6.35, "main water path: T101 → (P101, dosing, MV201) → T301 → (P302, UF, MV302) → T401 → (P401/402, UV, dechlorination) → RO",
            ha="center", fontsize=7.5, color=BLUE)  # fmt: skip
    # backwash loop and recycle
    arrow(ax, (27.5, 6.0), (12.5, 6.0), color=VIOLET, lw=1.6, ls="--")
    ax.text(20, 5.3, "UF backwash: P602 from backwash tank through UF (MV301, MV303 open) → FIT601; MV304 drain",
            ha="center", fontsize=7.5, color=VIOLET)  # fmt: skip
    arrow(ax, (26.5, 11.4), (2.5, 11.4), color=GRAY, lw=1.0, ls=":")
    ax.text(
        14.5,
        11.75,
        "permeate return P601 → T101 (constant in 2015 training)",
        ha="center",
        fontsize=7.5,
        color=GRAY,
    )
    # used in physics
    ax.text(
        0.4,
        3.9,
        "Used in the physics losses (fitted on 2015 training data):",
        fontsize=8.5,
        weight="bold",
    )
    lines = [
        "T101: d LIT101 = α·Σ(FIT101 − FIT201) + b·H     (lag 5 s)",
        "T301: d LIT301 = α·Σ(FIT201 − FIT301) + b·H     (lag 10 s)",
        "T401: d LIT401 = α·Σ(FIT301·[MV302 open] − FIT401) + b·H   (lag 20 s; with MV302 closed the UF output goes to drain)",
        "Actuator → flow: MV101→FIT101, {P101, MV201}→FIT201, P302→FIT301 (MV302 does not stop FIT301), {P602 backwash}→FIT601",
    ]
    for i, t in enumerate(lines):
        ax.text(0.6, 3.2 - 0.65 * i, t, fontsize=7.8, family="monospace")
    ax.set_title("SWaT six-stage process (2015 configuration) as used in this project", fontsize=12)
    caption(fig, "Documented relations from Mathur & Tippenhauer (2016, Fig. 2), the SUTD invariant patent (Tables 5-6), "
            "ICSE 2023 (Fig. 2, Table II) and iTrust; the MV302 gate and the fitted coefficients come from the 2015 "
            "training data (Phase A audit), not from documentation. Tag positions are schematic, not a P&ID.", y=0.02)  # fmt: skip
    save(fig, "main_figures", "M01", "swat_process", "none (schematic)", "-", "-", "-", "schematic")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.set_xlim(0, 28)
    ax.set_ylim(0, 13)
    ax.axis("off")
    box(
        ax,
        0.3,
        8.5,
        4.6,
        3.5,
        "Inputs per node and second (53 nodes)\nvalue (0 if hidden), visible flag,\nlog time since visible, log time to next\nvisible (offline only), anchor;\nactuator state embedding (4 codes)",
        fs=7.5,
    )
    box(
        ax,
        0.3,
        3.0,
        4.6,
        3.8,
        "Anchor (feature 5)\nonline: carry-forward of the last\nvisible value; offline: linear\ninterpolation. Hidden values are\nnever used.",
        fs=7.5,
        color="#e8f1fb",
    )
    box(
        ax,
        6.2,
        8.5,
        5.0,
        3.5,
        "Patch embedding\n10 s patches (180 per 30 min)\n+ node and patch-time embeddings",
        fs=7.5,
    )
    box(
        ax,
        12.4,
        8.5,
        6.0,
        3.5,
        "3 × block\n• temporal self-attention over patches\n  (causal mask online)\n• relation-aware graph attention\n  (key/value per edge type, self relation)\n• feed-forward",
        fs=7.5,
        color="#e8f1fb",
    )
    box(
        ax,
        19.6,
        8.5,
        4.0,
        3.5,
        "Online: shift by one patch\n(only complete earlier\npatches); repeat to seconds",
        fs=7.5,
    )
    box(
        ax,
        12.4,
        3.0,
        6.0,
        3.8,
        "Per-second refinement\ndepthwise temporal conv (11 s;\nleft-padded online), then graph\nattention + FFN at every second",
        fs=7.5,
        color="#e8f1fb",
    )
    box(
        ax,
        19.6,
        3.0,
        4.0,
        3.8,
        "Output head\nmean = anchor + correction\nlog-variance → 90% interval\n(head initialised at zero)",
        fs=7.5,
    )
    box(
        ax,
        24.6,
        3.0,
        3.2,
        3.8,
        "Loss on hidden\nscored sensors:\nMSE + 0.1·NLL\n(+ physics terms\nin E1/E2/E4)",
        fs=7.5,
        color="#fdf1d6",
    )
    for a, b in [((4.9, 10.2), (6.2, 10.2)), ((11.2, 10.2), (12.4, 10.2)), ((18.4, 10.2), (19.6, 10.2)),
                 ((21.6, 8.5), (16.0, 6.8)), ((18.4, 4.9), (19.6, 4.9)), ((23.6, 4.9), (24.6, 4.9)),
                 ((4.9, 4.9), (12.4, 4.9)), ((4.9, 9.0), (12.4, 6.5))]:  # fmt: skip
        arrow(ax, a, b)
    ax.text(14, 0.9, "Graph attention: every receiver attends jointly over its incoming edges (forward and reverse messages use separate weights)"
            " and itself. S0 has only the self relation; S1-full one 'full' relation; S2/S2B/S4/S5 several typed relations.",
            ha="center", fontsize=7.5, wrap=True)  # fmt: skip
    ax.set_title(
        "GNN v2 gap imputer (as implemented in src/swat_gapfill/gnn/model.py)", fontsize=12
    )
    save(
        fig,
        "main_figures",
        "M02",
        "gnn_v2_architecture",
        "none (schematic of model.py)",
        "-",
        "-",
        "-",
        "schematic",
    )


def fig_physics_schematic():
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set_xlim(0, 28)
    ax.set_ylim(0, 12.5)
    ax.axis("off")
    box(
        ax,
        0.3,
        8.2,
        5.0,
        3.6,
        "1  Training window (30 min)\nobserved channels + random mask\n(points, 1-3 sensor blocks, or\nwhole stage incl. actuators)",
        fs=7.5,
    )
    box(
        ax,
        6.4,
        8.2,
        4.4,
        3.6,
        "2  GNN v2 (unchanged)\npredicts mean and variance\nfor every node and second",
        fs=7.5,
        color="#e8f1fb",
    )
    box(
        ax,
        11.9,
        8.2,
        6.4,
        3.6,
        "3  Reconstructed trajectory X*\nobserved value where visible,\nprediction where hidden; converted to\nengineering units (training scaler)\n— hidden ground truth is NOT used",
        fs=7.5,
    )
    box(
        ax,
        19.4,
        9.3,
        8.2,
        2.5,
        "4  Mass residual per tank, H ∈ {60, 300, 900} s\nr = ΔL* − α Σ(g·Qin* − Qout*) − b·H ;   z = r / s_mass\nonly windows touching hidden tank channels; T401 needs MV302 visible",
        fs=7.2,
        color="#e7f6ef",
    )
    box(
        ax,
        19.4,
        5.6,
        8.2,
        2.9,
        "5  Actuator residual on hidden flow seconds\nQphys = first-order filter of Qss(u(t−d)) from OBSERVED actuators\nz = (Q* − Qphys) / s_act ;  skipped if any governing actuator\nis hidden over the response history",
        fs=7.2,
        color="#efebfb",
    )
    box(
        ax,
        6.4,
        2.2,
        7.5,
        3.0,
        "Supervised term (ground truth only here)\nL_base = MSE + 0.1·NLL on hidden scored sensors",
        fs=7.5,
    )
    box(
        ax,
        16.2,
        1.8,
        11.4,
        3.2,
        "6  L = L_base + λ_mass·mean Huber(z_mass) + λ_act·mean Huber(z_act)\nλ_mass = 0.003 (E1, E2, E4), λ_act = 0.001 (E2 only), fixed for all seeds\nα, b, d, τ, s are fixed buffers fitted on 2015 training data (not trained)",
        fs=7.5,
        color="#fdf1d6",
    )
    for a, b in [((5.3, 10.0), (6.4, 10.0)), ((10.8, 10.0), (11.9, 10.0)), ((18.3, 10.6), (19.2, 10.6)),
                 ((18.3, 9.0), (19.2, 7.2)), ((27.4, 10.6), (27.4, 5.0)), ((23.1, 5.6), (23.1, 5.0)),
                 ((8.6, 8.2), (10.0, 5.2)), ((13.9, 3.6), (16.2, 3.4))]:  # fmt: skip
        arrow(ax, a, b)
    ax.set_title(
        "Where the physics losses act (training objective only; graph edges and inputs unchanged)",
        fontsize=12,
    )
    caption(fig, "Soft penalties: the reconstruction is pushed towards, not forced onto, the balance. At inference the model "
            "is unchanged and strictly causal online.", y=0.04)  # fmt: skip
    save(fig, "physics_figures", "M03", "physics_loss_schematic", "05_physics_formulations/fitted_parameters/physics_v1.json",
         "-", "online", "-", "schematic")  # fmt: skip


# ---------------------------------------------------------------- topology
def nodes():
    return pd.read_csv(G / "graph_definitions/nodes_shared_by_all_graphs.csv")


def positions(nt):
    pos = {}
    for st, part in nt.groupby("stage"):
        rank = part.kind.map({"sensor": 0, "actuator_group": 1, "actuator": 2})
        part = part.assign(rank=rank).sort_values(["rank", "node"])
        for k, name in enumerate(part.node):
            pos[name] = (st * 2.2, -k - 0.5 * (st % 2))
    return pos


REL_COLOR = {"tank_storage": BLUE, "physical_transport": VIOLET, "actuator_to_sensor": AQUA, "control": YELLOW,
             "statistical_storage": "#86b6ef", "statistical_dynamic": ORANGE, "statistical_state_level": "#8fd9bd",
             "statistical_switch_response": "#f3b08f", "group_membership": LIGHT}  # fmt: skip
TANK_SETS = [
    ("LIT101", "FIT101", "FIT201"),
    ("LIT301", "FIT201", "FIT301"),
    ("LIT401", "FIT301", "FIT401"),
]


def topology(graph, fid, physics_overlay=False):
    nt = nodes()
    pos = positions(nt)
    e = pd.read_csv(G / f"edge_lists/{graph}_edges.csv")
    stats = pd.read_csv(G / "graph_statistics/graph_summary.csv").set_index("graph").loc[graph]
    iso = (
        set(str(stats.scored_targets_without_neighbour).split())
        if isinstance(stats.scored_targets_without_neighbour, str)
        else set()
    )
    fig, ax = plt.subplots(figsize=(13.5, 8.8))
    ax.axis("off")
    for r in e.itertuples():
        (x0, y0), (x1, y1) = pos[r.source], pos[r.target]
        span = abs(x1 - x0) / 2.2
        rad = 0.35 if span == 0 else (0.0 if span <= 1 else -0.18 * np.sign(x1 - x0))
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(
            arrowstyle="-|>" if r.relation != "group_membership" else "-", mutation_scale=7,
            color=REL_COLOR.get(r.relation, GRAY), lw=1.2, alpha=0.8,
            connectionstyle=f"arc3,rad={rad}", shrinkA=7, shrinkB=7), zorder=1)  # fmt: skip
    if physics_overlay:
        for lvl, qin, qout in TANK_SETS:
            for n in (lvl, qin, qout):
                x, y = pos[n]
                ax.scatter(
                    x, y, s=420, facecolor="none", edgecolor="#c0392b", lw=1.6, ls="--", zorder=4
                )
    for n in nt.itertuples():
        x, y = pos[n.node]
        if n.kind == "sensor":
            ax.scatter(x, y, s=130, facecolor=SURFACE if n.target else LIGHT,
                       edgecolor=ORANGE if n.node in iso else INK, lw=2 if n.node in iso else 1, zorder=3)  # fmt: skip
        elif n.kind == "actuator_group":
            ax.scatter(x, y, s=150, marker="D", facecolor=AQUA, edgecolor=INK, zorder=3)
        else:
            ax.scatter(x, y, s=95, marker="s", facecolor=SURFACE if n.varies_in_train else GRID,
                       edgecolor=INK if n.varies_in_train else GRAY, zorder=3)  # fmt: skip
        ax.text(
            x + 0.17,
            y,
            n.node,
            va="center",
            fontsize=7,
            color=INK if (n.kind != "actuator" or n.varies_in_train) else GRAY,
        )
    for st in range(1, 7):
        ax.text(st * 2.2, 0.9, f"Stage {st}", ha="center", fontsize=10, weight="bold")
    used = [r for r in REL_COLOR if r in set(e.relation)]
    handles = [Line2D([], [], color=REL_COLOR[r], lw=2.5, label=r.replace("_", " ")) for r in used]
    handles += [Line2D([], [], marker="o", color=ORANGE, markerfacecolor=SURFACE, markeredgewidth=2, lw=0, label="scored sensor without neighbour"),
                Line2D([], [], marker="s", color=GRAY, markerfacecolor=GRID, lw=0, label="actuator < 10 switches in training"),
                Patch(facecolor=AQUA, edgecolor=INK, label="actuator-group node")]  # fmt: skip
    if physics_overlay:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                color="#c0392b",
                markerfacecolor="none",
                ls="none",
                label="channels in a tank mass balance (loss only, not an edge)",
            )
        )
    ax.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14))
    ax.set_title(f"{graph}: {int(stats.evidence_edges)} evidence edges + {int(stats.membership_edges)} group memberships "
                 f"({int(stats.directed_messages_incl_reverse)} directed messages incl. reverse); arrows = edge direction", fontsize=11)  # fmt: skip
    note = (
        "Physics variants (+mass, +mass+actuator) use exactly this topology; the dashed circles only mark which "
        "channels enter the mass-balance loss."
        if physics_overlay
        else ""
    )
    caption(fig, f"Edges from 03_graph_construction/edge_lists/{graph}_edges.csv. The model also passes a reverse message "
            f"along each edge with separate weights; that is an inference device, not reverse physical causation. {note}", y=0.0)  # fmt: skip
    save(
        fig,
        "topology_figures",
        fid,
        f"topology_{graph}",
        f"03_graph_construction/edge_lists/{graph}_edges.csv",
        "-",
        "-",
        "-",
        "graph definition",
    )


def fig_adjacency():
    nt = nodes()
    order = nt.sort_values(["stage", "kind", "node"]).node.tolist()
    idx = {n: i for i, n in enumerate(order)}
    graphs = ["S0", "S1-random-0", "S1-full", "S2", "S2B", "S4", "S5", "S2bw"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5))
    cmap = {r: k + 1 for k, r in enumerate(REL_COLOR)} | {"full": len(REL_COLOR) + 1}
    colors = [SURFACE] + list(REL_COLOR.values()) + [INK2]
    from matplotlib.colors import ListedColormap

    for ax, g in zip(axes.flat, graphs):
        e = pd.read_csv(G / f"edge_lists/{g}_edges.csv")
        m = np.zeros((len(order), len(order)))
        for r in e.itertuples():
            m[idx[r.target], idx[r.source]] = cmap[r.relation]
            m[idx[r.source], idx[r.target]] = max(m[idx[r.source], idx[r.target]], cmap[r.relation])
        ax.imshow(
            m, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, interpolation="nearest"
        )
        ax.set_title(g, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        st = nt.set_index("node").loc[order].stage.to_numpy()
        for k in np.flatnonzero(np.diff(st)) + 0.5:
            ax.axhline(k, color=GRID, lw=0.5)
            ax.axvline(k, color=GRID, lw=0.5)
    handles = [Patch(color=REL_COLOR[r], label=r.replace("_", " ")) for r in REL_COLOR] + [
        Patch(color=INK2, label="full (all pairs)")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5)
    caption(fig, "Symmetrised adjacency (53 nodes ordered by stage, lines separate stages). S1-random-0 rewires S2's edges "
            "keeping total degree; R-S2-0/R-S5-0 (not shown) also keep roles and types.", y=0.02)  # fmt: skip
    save(
        fig,
        "topology_figures",
        "T05",
        "adjacency_comparison",
        "03_graph_construction/edge_lists/*.csv",
        "-",
        "-",
        "-",
        "graph definition",
    )


def fig_graph_structure_stats():
    nt = nodes().set_index("node")
    graphs = ["S2", "S2B", "S4", "S5"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for j, g in enumerate(graphs):
        e = pd.read_csv(G / f"edge_lists/{g}_edges.csv")
        ev = e[e.relation != "group_membership"]
        groups = (
            {r.Index: r.members.split() for r in nt.itertuples() if r.kind == "actuator_group"}
            if "members" in nt
            else {}
        )
        m = np.zeros((6, 6))
        for s, t in zip(ev.source, ev.target):
            for a in groups.get(s, [s]):
                for b in groups.get(t, [t]):
                    i, k = nt.loc[a, "stage"] - 1, nt.loc[b, "stage"] - 1
                    m[i, k] += 0.5
                    m[k, i] += 0.5
        axes[0, j].imshow(m, cmap="Blues")
        for i in range(6):
            for k in range(6):
                if m[i, k]:
                    axes[0, j].text(k, i, f"{m[i, k]:g}", ha="center", va="center", fontsize=8)
        axes[0, j].set_xticks(range(6), [f"S{i}" for i in range(1, 7)])
        axes[0, j].set_yticks(range(6), [f"S{i}" for i in range(1, 7)])
        axes[0, j].grid(False)
        axes[0, j].set_title(f"{g}: edges between stages", fontsize=10)
        deg = pd.read_csv(G / f"graph_statistics/{g}_degree.csv")
        for kind, c in (("sensor", BLUE), ("actuator", ORANGE), ("actuator_group", AQUA)):
            axes[1, j].hist(
                deg[deg.kind == kind].degree,
                bins=np.arange(0, deg.degree.max() + 2) - 0.5,
                color=c,
                alpha=0.7,
                label=kind,
            )
        axes[1, j].set_title(f"{g}: node degree", fontsize=10)
        axes[1, j].set_xlabel("undirected degree (incl. membership)")
        axes[1, j].legend(fontsize=7)
    caption(fig, "Top: cross-stage evidence edges (diagonal = within-stage; group edges counted per member). "
            "Bottom: degree distributions. Source: 03_graph_construction/edge_lists and graph_statistics.", y=0.0)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(
        fig,
        "topology_figures",
        "T06",
        "stage_connectivity_and_degree",
        "03_graph_construction/edge_lists, graph_statistics",
        "-",
        "-",
        "-",
        "graph definition",
    )


def fig_neighbours():
    cov = pd.read_csv(G / "graph_definitions/graph-s4-physical/graph_tables/target_coverage.csv")
    graphs = ["S2", "S2B", "S4", "S5"]
    colors = {"S2": "#86b6ef", "S2B": ORANGE, "S4": BLUE, "S5": VIOLET}
    fig, ax = plt.subplots(figsize=(13, 4.6))
    w = 0.2
    x = np.arange(len(cov))
    for k, g in enumerate(graphs):
        ax.bar(x + (k - 1.5) * w, cov[f"{g}_neighbours"], w * 0.95, color=colors[g], label=g)
        ax.bar(
            x + (k - 1.5) * w,
            cov[f"{g}_other_stage"],
            w * 0.95,
            color="none",
            edgecolor=INK,
            hatch="///",
            lw=0.4,
        )
    ax.set_xticks(x, cov.target, rotation=60, ha="right")
    ax.set_ylabel("direct neighbours")
    ax.legend(
        handles=[Patch(color=colors[g], label=g) for g in graphs]
        + [Patch(facecolor="none", edgecolor=INK, hatch="///", label="in another stage")],
        ncol=5,
    )
    ax.set_title("Neighbours per scored sensor (group nodes expanded)")
    save(
        fig,
        "topology_figures",
        "T07",
        "neighbour_counts",
        "03_graph_construction/graph_definitions/graph-s4-physical/graph_tables/target_coverage.csv",
        "-",
        "-",
        "-",
        "graph definition",
    )


# ---------------------------------------------------------------- graph-phase results (single seed)
def graph_phase():
    m = pd.read_csv(R / "master_results/run_metrics_v3.csv")
    on = m[
        m["mode"].astype(str).str.startswith("online")
        | m.run_folder.isin(["baseline_locf_causal", "baseline_mean"])
    ]
    single = on[(on.seed.fillna(0) == 0) & ~on.experiment.str.contains(r"\+")]
    single = single[single.run_folder != "baseline_mean"]
    lab = single.experiment.str.replace("v2-on-", "").str.replace("baseline-", "")
    order = single.assign(lab=lab).sort_values("primary_nrmse", ascending=False)
    boot = pd.read_csv(R / "paired_comparisons/graphphase_paired_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.3]})
    for y, r in enumerate(order.itertuples()):
        g = r.lab.replace("S2-init-off", "S2-init-off")
        axes[0].barh(y, r.primary_nrmse, color=GRAPH_COLOR.get(g, GRAY))
        axes[0].text(
            r.primary_nrmse + 0.005, y, f"{r.primary_nrmse:.4f}", va="center", fontsize=7.5
        )
    axes[0].set_yticks(range(len(order)), order.lab)
    axes[0].set_xlabel("primary nRMSE (online, 11 level+flow sensors × 4 long-gap scenarios)")
    axes[0].set_title("Graph phase: one training seed per graph")
    axes[0].grid(axis="y", visible=False)
    sel = boot[
        (boot.subset == "primary: level+flow, long gaps") & ~boot.A.str.startswith("baseline")
    ]
    for y, r in enumerate(sel.itertuples()):
        c = AQUA if r.ci_high < 0 else (ORANGE if r.ci_low > 0 else GRAY)
        axes[1].plot([r.ci_low, r.ci_high], [y, y], color=c, lw=2.5)
        axes[1].scatter(r.diff, y, color=c, zorder=3)
    axes[1].axvline(0, color=INK2, lw=1)
    axes[1].set_yticks(range(len(sel)), [q[:48] for q in sel.question], fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("B − A in primary nRMSE (< 0: B better)")
    axes[1].set_title("Paired hour-block bootstrap (validation-time variability only)")
    caption(fig, "Single seed per graph (seed 0); intervals do NOT include training-seed variability. Validation period. "
            "Sources: 07_results/master_results/run_metrics_v3.csv, paired_comparisons/graphphase_paired_bootstrap.csv.", y=-0.04)  # fmt: skip
    fig.tight_layout()
    save(fig, "main_figures", "G01", "graph_phase_primary_endpoint", "run_metrics_v3.csv; graphphase_paired_bootstrap.csv",
         "primary nRMSE", "online", "1 per graph", "single-seed")  # fmt: skip

    # online vs offline
    pairs = [g for g in ["S0", "S1-random-0", "S1-full", "S2", "S4", "S5"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for k, g in enumerate(pairs):
        a = m[(m.experiment == f"v2-on-{g}") & (m.seed == 0)].primary_nrmse
        b = m[m.experiment == f"v2-off-{g}"].primary_nrmse
        if len(a) and len(b):
            ax.bar(
                k - 0.18, a.iloc[0], 0.36, color=GRAPH_COLOR[g], label="online" if k == 0 else None
            )
            ax.bar(
                k + 0.18,
                b.iloc[0],
                0.36,
                color=GRAPH_COLOR[g],
                alpha=0.45,
                hatch="//",
                label="offline" if k == 0 else None,
            )
    ax.set_xticks(range(len(pairs)), pairs)
    ax.set_ylabel("primary nRMSE")
    ax.legend()
    ax.set_title("Online (causal) vs offline (uses data after the gap), seed 0")
    caption(
        fig,
        "Do not pool online and offline results: offline models see the future side of the gap.",
        y=-0.05,
    )
    save(
        fig,
        "main_figures",
        "G02",
        "online_vs_offline",
        "run_metrics_v3.csv",
        "primary nRMSE",
        "online and offline",
        "1",
        "single-seed",
    )

    # gap scenarios
    scen = ["point", "block60", "block300", "block900", "stage300", "stage900"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for g in ["S0", "S1-random-0", "S1-full", "S2", "S2B", "S4", "S5"]:
        r = m[(m.experiment == f"v2-on-{g}") & (m.seed == 0)]
        if len(r):
            ax.plot(
                range(6),
                [r.iloc[0][f"nrmse_{s}"] for s in scen],
                marker="o",
                color=GRAPH_COLOR[g],
                label=g,
            )
    r = m[m.run_folder == "baseline_locf_causal"].iloc[0]
    ax.plot(
        range(6),
        [r[f"nrmse_{s}"] for s in scen],
        marker="s",
        color=GRAY,
        ls="--",
        label="carry forward",
    )
    ax.set_xticks(
        range(6), ["random points", "1 min", "5 min", "15 min", "stage 5 min", "stage 15 min"]
    )
    ax.set_ylabel("nRMSE (macro over 23 scored sensors)")
    ax.legend(ncol=4)
    ax.set_title("Error by gap scenario (online, seed 0)")
    save(
        fig,
        "main_figures",
        "G03",
        "gap_scenarios",
        "run_metrics_v3.csv",
        "nRMSE per scenario (all 23 scored sensors)",
        "online",
        "1",
        "single-seed",
    )

    # channel heatmap
    c = pd.read_csv(R / "per_channel/channel_scenario_metrics_v3.csv.gz")
    long = c[
        c.scenario.isin(["block300", "block900", "stage300", "stage900"]) & (c.seed.fillna(0) == 0)
    ]
    cols = [
        "v2-on-S0",
        "v2-on-S1-random-0",
        "v2-on-S1-full",
        "v2-on-S2",
        "v2-on-S2bw",
        "v2-on-S2B",
        "v2-on-S4",
        "v2-on-S5",
    ]
    t = (
        long[long.experiment.isin(cols)]
        .groupby(["node", "experiment"])
        .nrmse.mean()
        .unstack()[cols]
    )
    t = t.loc[sorted(t.index, key=lambda n: (int(n[-3]), n))]
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.clip(t.to_numpy(), 0, 1.2), cmap="Blues", aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(
                j,
                i,
                f"{t.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if t.iloc[i, j] > 0.7 else INK,
            )
    ax.set_xticks(range(len(cols)), [x.replace("v2-on-", "") for x in cols], rotation=30)
    ax.set_yticks(range(len(t)), t.index)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.5, label="nRMSE (colour capped at 1.2)")
    ax.set_title("Long-gap nRMSE per channel, online, seed 0")
    save(
        fig,
        "main_figures",
        "G04",
        "channel_heatmap",
        "per_channel/channel_scenario_metrics_v3.csv.gz",
        "nRMSE mean of 4 long-gap scenarios",
        "online",
        "1",
        "single-seed",
    )

    # actuator availability
    fig, ax = plt.subplots(figsize=(10, 4.4))
    gs = ["S0", "S1-full", "S2", "S2B", "S4", "S5"]
    for k, g in enumerate(gs):
        r = m[(m.experiment == f"v2-on-{g}") & (m.seed == 0)].iloc[0]
        ax.bar(k - 0.18, r.levelflow_actuators_visible_nrmse, 0.36, color=GRAPH_COLOR[g], alpha=0.5)
        ax.bar(k + 0.18, r.levelflow_actuators_hidden_nrmse, 0.36, color=GRAPH_COLOR[g])
        ax.text(
            k,
            r.levelflow_actuators_hidden_nrmse + 0.01,
            f"×{r.levelflow_actuators_hidden_nrmse / r.levelflow_actuators_visible_nrmse:.2f}",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(len(gs)), gs)
    ax.set_ylabel("level+flow nRMSE, matched 15 min gaps")
    ax.set_title("Actuators visible (light) vs all 26 actuators hidden (dark), seed 0")
    save(fig, "main_figures", "G05", "actuator_availability_graphs", "run_metrics_v3.csv (block900_even / block900_noact)",
         "level+flow nRMSE", "online", "1", "single-seed")  # fmt: skip


# ---------------------------------------------------------------- physics phase (five seeds)
def physics():
    s = pd.read_csv(R / "per_seed/physics_seed_results.csv")
    order = list(EXP)
    # P01
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, e in enumerate(order):
        v = s[s.experiment == e].primary_nrmse
        ax.scatter(
            np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)),
            v,
            color=EXP[e][1],
            s=40,
            zorder=3,
        )
        ax.errorbar(i + 0.3, v.mean(), yerr=v.std(ddof=1), fmt="D", color=INK, capsize=4)
        ax.text(
            i + 0.38, v.mean(), f"{v.mean():.4f} ± {v.std(ddof=1):.4f}", va="center", fontsize=7.5
        )
    ax.set_xticks(range(5), [EXP[e][0] for e in order], rotation=12)
    ax.set_ylabel("primary nRMSE")
    ax.set_title("Five seeds per scenario: dots = seeds, diamond = mean ± SD")
    caption(
        fig,
        "Online, validation period. SD across 5 training seeds (sample SD). Source: 07_results/per_seed/physics_seed_results.csv.",
        y=-0.08,
    )
    save(
        fig,
        "main_figures",
        "P01",
        "physics_model_comparison",
        "per_seed/physics_seed_results.csv",
        "primary nRMSE",
        "online",
        "5",
        "five-seed",
    )
    # P02
    con = pd.read_csv(R / "paired_comparisons/physics_paired_comparisons.csv")
    sel = con[
        (con.metric == "primary_nrmse")
        & con.contrast.isin(["E1 - E0", "E2 - E1", "E2 - E0", "E4 - E3", "E1 - E4", "E0 - E3"])
    ]
    names = {"E1 - E0": "S4+mass − S4", "E2 - E1": "S4+mass+act − S4+mass", "E2 - E0": "S4+mass+act − S4",
             "E4 - E3": "S2B+mass − S2B", "E1 - E4": "S4+mass − S2B+mass", "E0 - E3": "S4 − S2B"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, r in enumerate(sel.itertuples()):
        vals = [getattr(r, f"diff_seed{k}") for k in range(5)]
        ax.scatter(np.full(5, i) + np.linspace(-0.1, 0.1, 5), vals, color=BLUE, s=32, zorder=3)
        ax.scatter(i + 0.25, r.mean_diff, marker="D", color=INK)
        ax.plot([i + 0.25] * 2, [r.hierarchical_ci_low, r.hierarchical_ci_high], color=INK, lw=1.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(
        range(len(sel)),
        [
            f"{names[r.contrast]}\n({int(r.n_seeds_improved)}/5 seeds better)"
            for r in sel.itertuples()
        ],
        fontsize=7.5,
    )
    ax.set_ylabel("paired Δ primary nRMSE (< 0: first better)")
    ax.set_title("Paired same-seed differences")
    caption(fig, "Dots: per-seed differences. Diamond + line: mean and a hierarchical sensitivity interval resampling seeds "
            "and 18 hourly blocks (2,000 draws) — a sensitivity analysis, not a formal significance test.", y=-0.1)  # fmt: skip
    save(
        fig,
        "main_figures",
        "P02",
        "physics_paired_effects",
        "paired_comparisons/physics_paired_comparisons.csv",
        "Δ primary nRMSE",
        "online",
        "5 paired",
        "five-seed",
    )
    # P03
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for e in order:
        p = s[s.experiment == e]
        ax.scatter(p.mass_mae_mm, p.primary_nrmse, color=EXP[e][1], s=40, label=EXP[e][0])
    ax.axvline(s.mass_mae_recorded_mm.iloc[0], color=INK2, ls="--", lw=1)
    ax.text(
        s.mass_mae_recorded_mm.iloc[0], ax.get_ylim()[1], " recorded data", va="top", fontsize=8
    )
    ax.set_xlabel("tank-balance residual of the reconstruction, MAE (mm)")
    ax.set_ylabel("primary nRMSE")
    ax.legend()
    ax.set_title("Physical consistency vs accuracy (each dot = one seed)")
    save(
        fig,
        "main_figures",
        "P03",
        "consistency_vs_accuracy",
        "per_seed/physics_seed_results.csv",
        "mass residual MAE; primary nRMSE",
        "online",
        "5",
        "five-seed",
    )
    # P05 channel effects
    ch = pd.read_csv(R / "per_channel/physics_channel_metrics.csv")
    mean = ch.groupby(["node", "experiment"]).nrmse_long.mean().unstack()[order]
    mean = mean.loc[sorted(mean.index, key=lambda n: (int(n[-3]), n))]
    rel = pd.DataFrame({"S4+mass − S4": mean["v2-on-S4+mass"] - mean["v2-on-S4"],
                        "S4+mass+act − S4+mass": mean["v2-on-S4+mass+act"] - mean["v2-on-S4+mass"],
                        "S2B+mass − S2B": mean["v2-on-S2B+mass"] - mean["v2-on-S2B"]})  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1, 0.75]})
    axes[0].imshow(mean.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=0.9)
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            axes[0].text(j, i, f"{mean.iloc[i, j]:.3f}", ha="center", va="center", fontsize=7)
    axes[0].set_xticks(range(5), [EXP[e][0] for e in order], rotation=25, ha="right")
    axes[0].set_yticks(range(len(mean)), mean.index)
    axes[0].grid(False)
    axes[0].set_title("Long-gap nRMSE per channel (mean of 5 seeds)")
    lim = np.abs(rel.to_numpy()).max()
    axes[1].imshow(rel.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-lim, vmax=lim)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            axes[1].text(j, i, f"{rel.iloc[i, j]:+.3f}", ha="center", va="center", fontsize=7)
    axes[1].set_xticks(range(3), rel.columns, rotation=20, ha="right", fontsize=8)
    axes[1].set_yticks([])
    axes[1].grid(False)
    axes[1].set_title("Change vs matched baseline (blue = better)")
    save(
        fig,
        "main_figures",
        "P05",
        "physics_channel_effects",
        "per_channel/physics_channel_metrics.csv",
        "nRMSE mean of 4 long-gap scenarios",
        "online",
        "5 (mean)",
        "five-seed",
    )
    # P06
    av = pd.read_csv(R / "robustness/physics_actuator_availability.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, e in enumerate(order):
        p = av[av.experiment == e]
        ax.bar(
            i - 0.18,
            p.even_levelflow_nrmse.mean(),
            0.35,
            color=EXP[e][1],
            alpha=0.5,
            yerr=p.even_levelflow_nrmse.std(ddof=1),
        )
        ax.bar(
            i + 0.18,
            p.noact_levelflow_nrmse.mean(),
            0.35,
            color=EXP[e][1],
            yerr=p.noact_levelflow_nrmse.std(ddof=1),
        )
        ax.text(
            i,
            p.noact_levelflow_nrmse.mean() + 0.06,
            f"×{p.ratio_hidden_over_visible.mean():.2f}",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(5), [EXP[e][0] for e in order], rotation=12)
    ax.set_ylabel("level+flow nRMSE, matched 15 min gaps")
    ax.set_title("Actuators visible (light) vs all 26 hidden (dark); mean ± SD of 5 seeds")
    save(
        fig,
        "main_figures",
        "P06",
        "physics_actuator_availability",
        "robustness/physics_actuator_availability.csv",
        "level+flow nRMSE",
        "online",
        "5",
        "five-seed",
    )
    # P07 residuals by tank and outage type
    ph = pd.read_csv(R / "physical_consistency/physics_physics_residual_metrics.csv")
    ph = ph[(ph.horizon_s.astype(str) == "all") & (ph.tank != "all")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, grp in zip(axes, ("single-sensor gaps", "stage outages")):
        p = ph[ph.gap_group == grp].groupby(["tank", "scenario"]).mae_mm.mean().unstack()
        exps = [e for e in ["E0", "E1", "E2", "E3", "E4", "recorded"] if e in p.columns]
        w = 0.13
        for k, e in enumerate(exps):
            col = {
                "E0": BLUE,
                "E1": AQUA,
                "E2": VIOLET,
                "E3": ORANGE,
                "E4": YELLOW,
                "recorded": INK,
            }[e]
            lab = {
                "E0": "S4",
                "E1": "S4+mass",
                "E2": "S4+mass+act",
                "E3": "S2B",
                "E4": "S2B+mass",
                "recorded": "recorded data",
            }[e]
            ax.bar(np.arange(3) + (k - 2.5) * w, p[e], w, color=col, label=lab)
        ax.set_xticks(range(3), p.index)
        ax.set_title(f"Tank-balance residual MAE (mm): {grp}")
    axes[0].legend(fontsize=7)
    caption(
        fig,
        "Mean over 5 seeds; recorded = the measured plant's own residual on the same windows.",
        y=-0.04,
    )
    save(
        fig,
        "physics_figures",
        "P07",
        "residual_by_tank",
        "physical_consistency/physics_physics_residual_metrics.csv",
        "mass residual MAE (mm)",
        "online",
        "5 (mean)",
        "five-seed",
    )


def traces():
    tr = pd.read_csv(R / "reconstruction_traces/traces.csv.gz")
    cases = pd.read_csv(R / "reconstruction_traces/trace_cases.csv")
    models = ["S4 (E0)", "S4+mass (E1)", "S4+mass+act (E2)", "S2B (E3)", "S2B+mass (E4)"]
    colors = dict(zip(models, [BLUE, AQUA, VIOLET, ORANGE, YELLOW]))
    for kind, tag in (("median difficulty", "median"), ("difficult (90th pct)", "difficult")):
        sel = cases[cases.label.str.endswith(kind) & (cases.scenario == "stage900")]
        fig, axes = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
        for j, c in enumerate(sel.itertuples()):
            for i, ch in enumerate(c.channels.split()):
                ax = axes[i, j]
                p = tr[(tr.case_id == c.case_id) & (tr.channel == ch)]
                rec = p[p.model == models[0]]
                ax.axvspan(c.gap_start_s / 60, c.gap_stop_s / 60, color=LIGHT, alpha=0.5, lw=0)
                for mdl in models:
                    q = p[(p.model == mdl) & p.hidden]
                    ax.plot(q.t_s / 60, q.pred_mean, color=colors[mdl], lw=1.2, label=mdl)
                ax.plot(rec.t_s / 60, rec.recorded, color=INK, lw=0.9, label="recorded")
                hid = "hidden" if rec.hidden.any() else "visible"
                ax.set_title(f"{ch} ({hid}) — {c.label.split('|')[1]}", fontsize=9)
        axes[0, 0].legend(fontsize=7, ncol=3)
        for ax in axes[-1]:
            ax.set_xlabel("minutes in the 30 min window")
        caption(fig, f"Seed-0 models on identical validation cases; case = {kind} by the S4 (E0) error on the hidden level "
                "(fixed rule). Gray = hidden interval. Source: 07_results/reconstruction_traces.", y=0.0)  # fmt: skip
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        save(fig, "reconstruction_examples", "P04" + ("a" if tag == "median" else "b"), f"tank_levels_{tag}",
             "reconstruction_traces/traces.csv.gz", "-", "online", "seed 0", "example (seed 0)")  # fmt: skip
        sel = cases[cases.label.str.endswith(kind) & (cases.scenario == "block900")]
        fig, axes = plt.subplots(4, 2, figsize=(15, 13))
        for ax, c in zip(axes.flat, sel.itertuples()):
            ch = c.channels
            p = tr[(tr.case_id == c.case_id) & (tr.channel == ch)]
            rec = p[p.model == models[0]]
            ax.axvspan(c.gap_start_s / 60, c.gap_stop_s / 60, color=LIGHT, alpha=0.5, lw=0)
            for mdl in models:
                q = p[(p.model == mdl) & p.hidden]
                ax.plot(q.t_s / 60, q.pred_mean, color=colors[mdl], lw=1.2, label=mdl)
            ax.plot(rec.t_s / 60, rec.recorded, color=INK, lw=0.9, label="recorded")
            ax.set_title(f"{ch}: one sensor hidden 15 min", fontsize=9)
        axes[0, 0].legend(fontsize=7, ncol=3)
        fig.tight_layout()
        save(fig, "reconstruction_examples", "P08" + ("a" if tag == "median" else "b"), f"channels_{tag}",
             "reconstruction_traces/traces.csv.gz", "-", "online", "seed 0", "example (seed 0)")  # fmt: skip


# ---------------------------------------------------------------- feasibility
def feasibility():
    f = pd.read_csv(PH / "feasibility_results/tank_fits.csv")
    lag = pd.read_csv(PH / "feasibility_results/tank_lag_scan.csv")
    modes = pd.read_csv(PH / "feasibility_results/tank_modes.csv")
    resp = pd.read_csv(PH / "feasibility_results/actuator_response.csv")
    cv = pd.read_csv(PH / "feasibility_results/actuator_model_cv.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for tank, c in zip(["T101", "T301", "T401"], (BLUE, ORANGE, AQUA)):
        p = lag[lag.tank == tank]
        axes[0].plot(p.lag_s, p.r2_cv, color=c, label=tank)
    axes[0].set_xlabel("flow-to-level lag (s)")
    axes[0].set_ylabel("held-out R² (300 s windows)")
    axes[0].legend()
    axes[0].set_title("Lag sensitivity")
    models = ["persistence", "shared_alpha", "shared_alpha+b", "shared_alpha+b UNGATED"]
    for k, (tank, c) in enumerate(zip(["T101", "T301", "T401"], (BLUE, ORANGE, AQUA))):
        p = f[(f.tank == tank) & (f.horizon_s == 300)].set_index("model")
        vals = [p.rmse.get(m, np.nan) for m in models]
        axes[1].bar(np.arange(len(models)) + (k - 1) * 0.27, vals, 0.27, color=c, label=tank)
    axes[1].set_xticks(
        range(len(models)),
        ["persistence\n(ΔL = 0)", "α only", "α + b", "α + b,\nT401 ungated"],
        fontsize=8,
    )
    axes[1].set_yscale("log")
    axes[1].set_ylabel("held-out residual RMSE (mm, log)")
    axes[1].set_title("Balance models at 300 s (T401 gated by MV302)")
    axes[1].legend()
    p = modes[modes.horizon_s == 300]
    for k, tank in enumerate(["T101", "T301", "T401"]):
        q = p[p.tank == tank]
        axes[2].scatter(
            np.full(len(q), k) + np.linspace(-0.2, 0.2, len(q)),
            q.rmse,
            color=(BLUE, ORANGE, AQUA)[k],
        )
        for x, (mname, r) in zip(np.linspace(-0.2, 0.2, len(q)) + k, zip(q["mode"], q.rmse)):
            axes[2].text(x, r + 0.05, mname, fontsize=6, rotation=60)
    axes[2].set_xticks(range(3), ["T101", "T301", "T401"])
    axes[2].set_ylabel("residual RMSE by operating mode (mm)")
    axes[2].set_title("Operating-mode diagnostics (300 s)")
    caption(
        fig,
        "2015 training period only; leave-one-14 h-block-out (6 folds). Source: 05_physics_formulations/feasibility_results.",
        y=-0.06,
    )
    fig.tight_layout()
    save(fig, "physics_figures", "F01", "tank_balance_diagnostics", "feasibility_results/tank_fits.csv, tank_lag_scan.csv, tank_modes.csv",
         "held-out R² / RMSE", "-", "-", "training-period calibration")  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    rel = resp.relation.unique()
    for k, ev in enumerate(("on", "off")):
        q = resp[resp.event == ev].set_index("relation").loc[rel]
        for j, col in enumerate(("t10_s", "t50_s", "t90_s")):
            axes[0].bar(
                np.arange(len(rel)) + (k * 3 + j - 2.5) * 0.12,
                q[col],
                0.12,
                color=(AQUA, BLUE, VIOLET)[j],
                alpha=1 if ev == "on" else 0.45,
            )
    axes[0].set_xticks(range(len(rel)), rel, rotation=15, fontsize=8)
    axes[0].set_ylabel("seconds after switch")
    axes[0].set_title("Step-response times: t10/t50/t90 (solid = on, light = off)")
    axes[1].bar(
        np.arange(len(cv)) - 0.2, cv.r2_static_cv, 0.4, color=GRAY, label="static Qss(u(t))"
    )
    axes[1].bar(
        np.arange(len(cv)) + 0.2, cv.r2_first_order_cv, 0.4, color=BLUE, label="first order + delay"
    )
    axes[1].set_xticks(range(len(cv)), cv.relation, rotation=15, fontsize=8)
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_ylabel("held-out R²")
    axes[1].legend()
    axes[1].set_title("Actuator → flow model fit (6-fold, training)")
    save(fig, "physics_figures", "F02", "actuator_flow_diagnostics", "feasibility_results/actuator_response.csv, actuator_model_cv.csv",
         "response times; held-out R²", "-", "-", "training-period calibration")  # fmt: skip


FIGS = {
    "M01": fig_process, "M02": fig_architecture, "M03": fig_physics_schematic,
    "T01": lambda: topology("S2", "T01"), "T02": lambda: topology("S2B", "T02", physics_overlay=True),
    "T03": lambda: topology("S4", "T03", physics_overlay=True), "T04": lambda: topology("S5", "T04"),
    "T05": fig_adjacency, "T06": fig_graph_structure_stats, "T07": fig_neighbours,
    "G": graph_phase, "P": physics, "P04": traces, "F": feasibility,
}  # fmt: skip


def main():
    style()
    want = sys.argv[1:]
    for key, fn in FIGS.items():
        if not want or any(key.startswith(w) or w.startswith(key) for w in want):
            fn()
    cat = FIG / "FIGURE_CATALOG.csv"
    new = pd.DataFrame(CATALOG)
    if cat.exists() and want:
        old = pd.read_csv(cat)
        new = pd.concat([old[~old.id.isin(new.id)], new]).sort_values("id")
    new.to_csv(cat, index=False)


if __name__ == "__main__":
    main()
