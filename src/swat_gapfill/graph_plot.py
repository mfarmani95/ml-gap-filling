"""Readable grouped views of the existing graph; topology is unchanged."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as PlotPath

TITLES = {
    1: "Raw-water storage",
    2: "Chemical dosing",
    3: "Ultrafiltration",
    4: "Dechlorination",
    5: "Reverse osmosis",
    6: "Return / backwash",
    0: "Balance context",
}
NODE_COLORS = {"sensor": "#dbeafe", "actuator": "#dcfce7", "constraint_context": "#f3e8ff"}
EDGE_COLORS = {
    "documented": "#2563eb",
    "projected": "#d97706",
    "candidate_constraint": "#9333ea",
    "statistical": "#08916f",
}


def visible_edges(graph):
    return [
        e
        for e in graph["message_edges"]
        if e["source"] != e["target"]
        and "reverse_inference" not in e["relation"]
        and "from_context" not in e["relation"]
    ]


def draw_node(ax, node, xy, isolated):
    ax.text(
        *xy,
        node["name"],
        ha="center",
        va="center",
        fontsize=8,
        zorder=5,
        bbox={
            "boxstyle": "round,pad=.35",
            "facecolor": NODE_COLORS[node["node_type"]],
            "edgecolor": "#dc2626" if isolated else "#64748b",
            "linewidth": 1.7 if isolated else 0.8,
        },
    )


def save(fig, out, name):
    for extension in ["png", "svg", "pdf"]:
        fig.savefig(out / f"{name}.{extension}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_grouped(graph, out):
    nodes = {n["node_id"]: n for n in graph["nodes"]}
    groups = {stage: [n for n in nodes.values() if n["stage"] == stage] for stage in TITLES}
    groups = {stage: group for stage, group in groups.items() if group}
    edges = visible_edges(graph)
    isolated = set(graph["temporally_only_channels"])
    centers = {
        stage: np.array(
            [
                8.2 * np.cos(np.pi / 2 - (stage - 1) * np.pi / 3),
                8.2 * np.sin(np.pi / 2 - (stage - 1) * np.pi / 3),
            ]
        )
        for stage in range(1, 7)
    }
    centers[0] = np.array([0.0, 0.0])
    radius = {stage: 2.7 if stage else 2.0 for stage in TITLES}
    fig, ax = plt.subplots(figsize=(17, 18))
    bundles = defaultdict(list)
    for edge in edges:
        a, b = nodes[edge["source"]]["stage"], nodes[edge["target"]]["stage"]
        if a != b:
            bundles[tuple(sorted((a, b)))].append(edge)
    # Route quadratic curves around every unrelated group, then place labels on
    # those exact curves. This prevents a crossing from looking like a new edge.
    routes = []
    times = np.linspace(0, 1, 201)
    for (a, b), links in sorted(bundles.items()):
        vector = centers[b] - centers[a]
        unit = vector / np.linalg.norm(vector)
        start = centers[a] + unit * radius[a]
        end = centers[b] - unit * radius[b]
        delta = end - start
        basis = {e["basis"] for e in links}
        color = EDGE_COLORS[next(iter(basis))] if len(basis) == 1 else "#475569"
        candidates = []
        for bend in [0, 0.12, -0.12, 0.3, -0.3, 0.48, -0.48, 0.7, -0.7, 1.0, -1.0, 1.4, -1.4]:
            control = (start + end) / 2 + bend * np.array([delta[1], -delta[0]])
            points = (
                (1 - times[:, None]) ** 2 * start
                + 2 * (1 - times[:, None]) * times[:, None] * control
                + times[:, None] ** 2 * end
            )
            clearance = min(
                np.min(np.linalg.norm(points - center, axis=1)) - radius[stage]
                for stage, center in centers.items()
                if stage not in (a, b)
            )
            # Never bend back through the endpoint circles either.
            endpoint_clearance = min(
                np.min(np.linalg.norm(points[5:-5] - centers[stage], axis=1)) - radius[stage]
                for stage in (a, b)
            )
            score = 1000 * max(0, 0.35 - clearance) + 1000 * max(0, -endpoint_clearance) + abs(bend)
            candidates.append((score, control, points))
        _, control, points = min(candidates, key=lambda item: item[0])
        routes.append((a, b, links, color, start, control, end, points))
        ax.add_patch(
            PathPatch(
                PlotPath(
                    [start, control, end], [PlotPath.MOVETO, PlotPath.CURVE3, PlotPath.CURVE3]
                ),
                fill=False,
                lw=1.3 + np.log1p(len(links)) * 0.5,
                color=color,
                alpha=0.75,
                zorder=1,
            )
        )
    label_positions = []
    for route_index, (a, b, links, color, start, control, end, points) in enumerate(routes):
        options = []
        for t in np.linspace(0.18, 0.82, 65):
            point = (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t * t * end
            group_clearance = min(
                np.linalg.norm(point - center) - radius[stage] for stage, center in centers.items()
            )
            other_clearance = min(
                (
                    np.min(np.linalg.norm(other[-1] - point, axis=1))
                    for i, other in enumerate(routes)
                    if i != route_index
                ),
                default=10,
            )
            label_clearance = min(
                (np.linalg.norm(point - old) for old in label_positions), default=10
            )
            title_clearance = min(
                np.linalg.norm(point - (center + np.array([0, radius[stage] + 0.5])))
                for stage, center in centers.items()
            )
            score = min(
                group_clearance, other_clearance, label_clearance, title_clearance
            ) - 0.1 * abs(t - 0.5)
            options.append((score, point))
        _, position = max(options, key=lambda item: item[0])
        label_positions.append(position)
        ax.text(
            *position,
            str(len(links)),
            ha="center",
            va="center",
            fontsize=10,
            color=color,
            zorder=8,
            bbox={"facecolor": "white", "edgecolor": color, "boxstyle": "circle,pad=.25"},
        )
    for stage, group in groups.items():
        center = centers[stage]
        ax.add_patch(
            Circle(
                center, radius[stage], facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.3, zorder=2
            )
        )
        ax.text(
            center[0],
            center[1] + 0.1,
            f"Stage {stage}\n{TITLES[stage]}" if stage else TITLES[stage],
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            zorder=5,
        )
        ax.text(
            center[0],
            center[1] - 0.45,
            f"{len(group)} nodes",
            ha="center",
            color="#64748b",
            fontsize=9,
            zorder=3,
        )
        for i, node in enumerate(group):
            angle = np.pi / 2 + 2 * np.pi * i / len(group)
            xy = center + 0.73 * radius[stage] * np.array([np.cos(angle), np.sin(angle)])
            draw_node(ax, node, xy, node["name"] in isolated)
    legend = [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="#64748b",
            markersize=11,
            label=kind.replace("_", " "),
        )
        for kind, color in NODE_COLORS.items()
    ]
    legend += [
        Line2D([], [], color=color, lw=2, label=name.replace("_", " "))
        for name, color in EDGE_COLORS.items()
    ]
    legend += [
        Line2D([], [], color="#475569", lw=2, label="mixed relationship types"),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor="#dc2626",
            markersize=11,
            label="temporal-only node",
        ),
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.085),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    ax.set_title(
        f"SWaT grouped graph — {graph['profile']} profile\n"
        "Circle links summarize cross-group relationships; labels give counts",
        fontsize=16,
        pad=25,
    )
    ax.text(
        0.5,
        -0.12,
        "Within-group connections are shown in stage_details. Reverse messages and self edges are omitted.\n"
        "Group links have no flow direction. Balance context is provisional; conservation losses are disabled.",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color="#475569",
    )
    ax.set_xlim(-11.7, 11.7)
    ax.set_ylim(-11.7, 12)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, out, "graph_grouped")
    # Separate local edges from group links to eliminate the cross-stage hairball.
    fig, axes = plt.subplots(3, 2, figsize=(14, 18))
    for stage, ax in zip(range(1, 7), axes.flat):
        group = groups[stage]
        positions = {
            n["node_id"]: np.array(
                [
                    2 * np.cos(np.pi / 2 + 2 * np.pi * i / len(group)),
                    2 * np.sin(np.pi / 2 + 2 * np.pi * i / len(group)),
                ]
            )
            for i, n in enumerate(group)
        }
        ax.add_patch(Circle((0, 0), 2.65, facecolor="#f8fafc", edgecolor="#cbd5e1", zorder=0))
        local = [
            e
            for e in edges
            if nodes[e["source"]]["stage"] == stage and nodes[e["target"]]["stage"] == stage
        ]
        for edge in local:
            arrow = "<->" if edge["physical_direction"] == "coupled" else "->"
            ax.add_patch(
                FancyArrowPatch(
                    positions[edge["source"]],
                    positions[edge["target"]],
                    arrowstyle=arrow,
                    connectionstyle="arc3,rad=.12",
                    shrinkA=22,
                    shrinkB=22,
                    color=EDGE_COLORS[edge["basis"]],
                    lw=1.2,
                    alpha=0.75,
                    zorder=1,
                )
            )
        for node in group:
            draw_node(ax, node, positions[node["node_id"]], node["name"] in isolated)
        ax.set_title(
            f"Stage {stage}: {TITLES[stage]}\n{len(local)} within-stage catalogue relationships",
            fontsize=12,
        )
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(
        "Within-stage detail\nBlue: documented · orange: projected · green: statistical · red outline: temporal-only",
        fontsize=16,
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        "Arrows show catalogue relationships, not all GNN messages. Cross-stage links appear in graph_grouped.\n"
        "Groups reflect process stages; circle membership alone does not imply a connection.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    save(fig, out, "stage_details")
