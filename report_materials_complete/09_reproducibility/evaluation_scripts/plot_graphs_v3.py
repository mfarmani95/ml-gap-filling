"""Figures for the S4/S5 graph construction (no GPU, no validation data).

  PYTHONPATH=src .venv/bin/python scripts/plot_graphs_v3.py
Writes reports/swat/graph-s4-physical/figures/{g1..g4}.{png,svg,pdf}.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.data import graph_edges

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/swat/graph-s4-physical"
OUT = BASE / "figures"
NODES = pd.read_csv(ROOT / "reports/swat/graph-s2-data/S2/nodes.csv")
GROUPS = {"AG_transfer": ["P101", "MV201", "P203"], "AG_backwash": ["MV301", "P602"]}

TYPE_COLOR = {
    "tank_storage": ps.BLUE,
    "physical_transport": ps.VIOLET,
    "actuator_to_sensor": ps.AQUA,
    "control": ps.YELLOW,
    "statistical_storage": "#86b6ef",
    "statistical_dynamic": ps.ORANGE,
    "statistical_state_level": "#8fd9bd",
    "statistical_switch_response": "#f3b08f",
    "group_membership": ps.LIGHT_GRAY,
}
TYPE_LABEL = {
    "tank_storage": "tank storage (documented)",
    "physical_transport": "physical transport (documented)",
    "actuator_to_sensor": "actuator → sensor (documented)",
    "control": "sensor → actuator control (documented)",
    "statistical_storage": "storage (statistical)",
    "statistical_dynamic": "dynamic (statistical)",
    "statistical_state_level": "actuator state level (statistical)",
    "group_membership": "group membership",
}
PROV_COLOR = {"statistical": ps.ORANGE, "documented": ps.BLUE, "both": ps.AQUA}


def positions():
    pos = {}
    for st, part in NODES.groupby("stage"):
        rank = part.kind.map({"sensor": 0, "actuator_group": 1, "actuator": 2})
        part = part.assign(rank=rank).sort_values(["rank", "node"])
        for k, name in enumerate(part.node):
            pos[name] = (st * 2.2, -k - 0.5 * (st % 2))
    return pos


def draw(ax, edges, color_of, isolated, title):
    pos = positions()
    ax.grid(False)
    ax.set_axis_off()
    for e in edges.itertuples():
        (x0, y0), (x1, y1) = pos[e.source], pos[e.target]
        span = abs(x1 - x0) / 2.2
        rad = 0.35 if span == 0 else (0.0 if span <= 1 else -0.18 * np.sign(x1 - x0))
        directed = e.relation != "group_membership"
        ax.annotate(
            "",
            (x1, y1),
            (x0, y0),
            arrowprops=dict(
                arrowstyle="-|>" if directed else "-",
                mutation_scale=7,
                color=color_of(e),
                lw=1.3,
                alpha=0.8,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=7,
                shrinkB=7,
            ),
            zorder=1,
        )
    for n in NODES.itertuples():
        x, y = pos[n.node]
        if n.kind == "sensor":
            ax.scatter(
                x,
                y,
                s=140,
                facecolor=ps.SURFACE if n.target else ps.LIGHT_GRAY,
                edgecolor=ps.ORANGE if n.node in isolated else ps.INK,
                linewidth=2 if n.node in isolated else 1,
                zorder=3,
            )
        elif n.kind == "actuator_group":
            ax.scatter(x, y, s=160, marker="D", facecolor=ps.AQUA, edgecolor=ps.INK, zorder=3)
        else:
            ax.scatter(
                x,
                y,
                s=100,
                marker="s",
                facecolor=ps.SURFACE if n.varies_in_train else ps.GRID,
                edgecolor=ps.INK if n.varies_in_train else ps.GRAY,
                zorder=3,
            )
        ax.text(
            x + 0.17,
            y,
            n.node,
            va="center",
            fontsize=7,
            color=ps.INK if (n.kind != "actuator" or n.varies_in_train) else ps.GRAY,
        )
    for st in range(1, 7):
        ax.text(st * 2.2, 0.9, f"Stage {st}", ha="center", fontsize=10, weight="bold")
    ax.set_title(title, fontsize=12, pad=24)


def node_handles():
    return [
        Line2D([], [], marker="o", color=ps.INK, markerfacecolor=ps.SURFACE, lw=0, label="sensor"),
        Line2D(
            [],
            [],
            marker="o",
            color=ps.ORANGE,
            markerfacecolor=ps.SURFACE,
            markeredgewidth=2,
            lw=0,
            label="scored sensor without neighbour",
        ),
        Line2D(
            [], [], marker="s", color=ps.INK, markerfacecolor=ps.SURFACE, lw=0, label="actuator"
        ),
        Line2D(
            [],
            [],
            marker="s",
            color=ps.GRAY,
            markerfacecolor=ps.GRID,
            lw=0,
            label="actuator < 10 switches",
        ),
        Patch(facecolor=ps.AQUA, edgecolor=ps.INK, label="actuator group"),
    ]


def fig_s4():
    edges = graph_edges("S4")
    summary = json.loads((BASE / "S4/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(13.5, 8.8))
    draw(
        ax,
        edges,
        lambda e: TYPE_COLOR[e.relation],
        set(summary["targets_without_neighbours"]),
        f"S4 documented graph: {summary['evidence_edges']} edges; arrow = physical / control direction",
    )
    used = [t for t in TYPE_COLOR if t in set(edges.relation)]
    handles = [Line2D([], [], color=TYPE_COLOR[t], lw=2.5, label=TYPE_LABEL[t]) for t in used]
    ax.legend(
        handles=handles + node_handles(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14)
    )
    ps.caption(
        fig,
        "Sources: SWaT documentation catalogue (configs/connection_evidence.csv, sources S1-S4) and "
        "on-testbed intervention tests (S3 Table II). Edges whose endpoint is constant in the 2015 "
        "training period are excluded (listed in s4_documented_edges.csv). The model also passes a "
        "reverse message along every edge with separate weights; that does not imply reverse causation.",
        y=0.0,
    )
    ps.save(fig, OUT, "g1_s4_graph")


def fig_s5():
    edges = graph_edges("S5")
    summary = json.loads((BASE / "S5/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(13.5, 8.8))
    draw(
        ax,
        edges,
        lambda e: ps.LIGHT_GRAY if e.relation == "group_membership" else PROV_COLOR[e.provenance],
        set(summary["targets_without_neighbours"]),
        f"S5 = S2 ∪ S4: {summary['evidence_edges']} edges by provenance",
    )
    counts = summary["edges_by_provenance"]
    handles = [
        Line2D([], [], color=PROV_COLOR[k], lw=2.5, label=f"{k} ({counts.get(k, 0)})")
        for k in ("statistical", "documented", "both")
    ] + [Line2D([], [], color=ps.LIGHT_GRAY, lw=2.5, label="group membership")]
    ax.legend(
        handles=handles + node_handles(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14)
    )
    ps.caption(
        fig,
        "statistical = S2 only (replicated data relation, no documented counterpart); documented = S4 "
        "only; both = documented and in S2 (S2 group-node edges count as their members).",
        y=0.0,
    )
    ps.save(fig, OUT, "g2_s5_graph")


def fig_structure():
    graphs = ["S2", "S2B", "S4", "S5"]
    stage = dict(zip(NODES.node, NODES.stage))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), gridspec_kw={"height_ratios": [1, 0.8]})
    deg_all = {}
    for ax, g in zip(axes[0], graphs):
        e = graph_edges(g)
        e = e[e.relation != "group_membership"]
        m = np.zeros((6, 6))
        for s, t in zip(e.source, e.target):
            for a in GROUPS.get(s, [s]):
                for b in GROUPS.get(t, [t]):
                    i, j = stage[a] - 1, stage[b] - 1
                    m[i, j] += 0.5
                    m[j, i] += 0.5
        ax.imshow(m, cmap="Blues", vmin=0, vmax=max(m.max(), 1))
        for i in range(6):
            for j in range(6):
                if m[i, j]:
                    ax.text(
                        j,
                        i,
                        f"{m[i, j]:g}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if m[i, j] > 0.6 * m.max() else ps.INK,
                    )
        ax.set_xticks(range(6), [f"S{k}" for k in range(1, 7)])
        ax.set_yticks(range(6), [f"S{k}" for k in range(1, 7)])
        ax.grid(False)
        ax.set_title(f"{g}: edges between stages", fontsize=10)
        deg = pd.Series(0, index=NODES.node)
        full = graph_edges(g)
        for s, t in zip(full.source, full.target):
            deg[s] += 1
            deg[t] += 1
        deg_all[g] = deg
    for ax, g in zip(axes[1], graphs):
        deg = deg_all[g]
        kinds = NODES.set_index("node").kind
        bins = np.arange(0, deg.max() + 2) - 0.5
        for kind, color in (
            ("sensor", ps.BLUE),
            ("actuator", ps.ORANGE),
            ("actuator_group", ps.AQUA),
        ):
            ax.hist(
                deg[kinds == kind],
                bins=bins,
                color=color,
                alpha=0.75,
                label=kind,
                histtype="stepfilled",
            )
        n = len(NODES)
        density = graph_edges(g).pipe(len) / (n * (n - 1) / 2)
        ax.set_title(f"{g}: degree (density {density:.3f})", fontsize=10)
        ax.set_xlabel("undirected degree")
        ax.legend(fontsize=7)
    axes[1, 0].set_ylabel("nodes")
    ps.caption(
        fig,
        "Top: undirected edges between stages (diagonal = within a stage; group-node edges counted "
        "per member, so totals can exceed edge counts). Bottom: degree distribution including group "
        "membership; S1-full has degree 52 for every node (density 1).",
        y=0.0,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    ps.save(fig, OUT, "g3_stage_connectivity_degree")


def fig_coverage():
    cov = pd.read_csv(BASE / "graph_tables/target_coverage.csv")
    graphs = ["S2", "S2B", "S4", "S5"]
    colors = {"S2": ps.BLUE, "S2B": "#86b6ef", "S4": ps.VIOLET, "S5": ps.AQUA}
    fig, ax = plt.subplots(figsize=(13, 4.6))
    width = 0.2
    x = np.arange(len(cov))
    for k, g in enumerate(graphs):
        ax.bar(
            x + (k - 1.5) * width,
            cov[f"{g}_neighbours"],
            width * 0.95,
            color=colors[g],
            label=f"{g} all",
        )
        ax.bar(
            x + (k - 1.5) * width,
            cov[f"{g}_other_stage"],
            width * 0.95,
            color="none",
            edgecolor=ps.INK,
            hatch="///",
            lw=0.4,
        )
    ax.set_xticks(x, cov.target, rotation=60, ha="right")
    ax.set_ylabel("direct neighbours")
    ax.legend(
        handles=[Patch(color=colors[g], label=g) for g in graphs]
        + [
            Patch(
                facecolor="none", edgecolor=ps.INK, hatch="///", label="of which in another stage"
            )
        ],
        ncol=5,
        loc="upper right",
    )
    ax.set_title("Neighbours per scored sensor (group nodes expanded to members)")
    ax.grid(axis="x", visible=False)
    ps.caption(
        fig,
        "Hatched part = neighbours outside the target's stage, the only ones available when the whole "
        "stage is hidden. PIT502 has no neighbour in any graph; FIT502/FIT503 only through FIT501 (S4).",
        y=-0.08,
    )
    ps.save(fig, OUT, "g4_target_coverage")


def main():
    ps.apply()
    fig_s4()
    fig_s5()
    fig_structure()
    fig_coverage()


if __name__ == "__main__":
    main()
