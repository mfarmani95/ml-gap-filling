"""Figures showing the evidence behind the S2 data-graph edge selection.

Writes PNG, SVG and PDF to reports/swat/edge-analysis-2015-train/figures/.
Statistics shown come from training rows only; 2023/2020 panels are replication data.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from swat_gapfill.edge_analysis import (  # noqa: E402
    fixed_lag_corr,
    horizon_increments,
    window_means,
)
from swat_gapfill.split import rebuild_minute_timestamps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "Data/processed/swat_collection_v1"
SPLIT = ROOT / "Data/processed/swat_split_2015_v1/split_summary.json"
EVIDENCE = ROOT / "reports/swat/edge-analysis-2015-train"
GRAPH = ROOT / "reports/swat/graph-s2-data"
OUT = EVIDENCE / "figures"

# Reference palette (validated: 3 slots all-pairs, light surface); gray = not selected.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, LIGHT_GRAY = "#a3a29c", "#d9d8d3"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
TIER_STYLE = {
    "A": dict(color=BLUE, marker="o", label="A: strong (≥0.5), replicated in 2023"),
    "C": dict(color=AQUA, marker="^", label="C: moderate (0.3–0.5), replicated"),
    "B": dict(color=ORANGE, marker="s", label="B: strong in 2015, not replicated (review)"),
    "": dict(color=GRAY, marker=".", label="not selected"),
}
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


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def caption(fig, text):
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=8, color=INK2, wrap=True)


def load_recording(file_id, channels):
    data = np.load(COLLECTION / "recordings" / f"{file_id}.npz")
    return pd.DataFrame(data["values"][:, :51], columns=channels), data["timestamp_ns"]


def fig_startup(full, times):
    t = pd.to_datetime(times)
    hours = (t - t[0]).total_seconds() / 3600
    end = int(30 * 3600)
    warm = 5.5
    fig = plt.figure(figsize=(11.5, 6))
    grid = fig.add_gridspec(3, 2, width_ratios=[2.2, 1], hspace=0.55, wspace=0.28)
    ax0 = fig.add_subplot(grid[0, 0])
    for k, (tag, color) in enumerate([("P501", BLUE), ("P402", ORANGE), ("UV401", AQUA)]):
        ax0.step(
            hours[:end],
            full[tag].to_numpy()[:end] + 0.06 * k,
            color=color,
            lw=1.6,
            where="post",
            label=tag,
        )
    ax0.set_yticks([1, 2], ["off (1)", "on (2)"])
    ax0.set_title("RO-stage actuators switch on once, during start-up, then never change")
    ax0.legend(loc="lower right", ncol=3)
    for row, tag in [(1, "FIT501"), (2, "PIT501")]:
        ax = fig.add_subplot(grid[row, 0], sharex=ax0)
        ax.plot(hours[:end:10], full[tag].to_numpy()[:end:10], color=INK2, lw=0.8)
        ax.set_ylabel(tag)
    for ax in fig.axes[:3]:
        ax.axvspan(0, warm, color=LIGHT_GRAY, alpha=0.6, lw=0)
    fig.axes[0].text(
        warm / 2, 1.5, "warm-up\n(excluded)", ha="center", va="center", fontsize=8, color=INK2
    )
    fig.axes[2].set_xlabel("hours since recording start (22 Dec 2015 16:30)")
    rows = np.arange(len(full))
    warm_rows = rows < warm * 3600
    flow, pressure = full.FIT501.to_numpy(), full.PIT501.to_numpy()
    r_full = np.corrcoef(flow, pressure)[0, 1]
    r_post = np.corrcoef(flow[~warm_rows], pressure[~warm_rows])[0, 1]
    top = fig.add_subplot(grid[0:2, 1])
    for mask, color, label in [(warm_rows, ORANGE, "warm-up"), (~warm_rows, BLUE, "after warm-up")]:
        sel = np.flatnonzero(mask)[::20]
        top.scatter(flow[sel], pressure[sel], s=4, color=color, alpha=0.5, lw=0, label=label)
    top.set_title(f"Whole recording: r = {r_full:+.2f}")
    top.set_ylabel("PIT501 (RO pressure)")
    top.legend(loc="center right", markerscale=3)
    bottom = fig.add_subplot(grid[2, 1])
    sel = np.flatnonzero(~warm_rows)[::20]
    bottom.scatter(flow[sel], pressure[sel], s=3, color=BLUE, alpha=0.3, lw=0)
    bottom.set_title(f"After warm-up (zoomed): r = {r_post:+.2f}")
    bottom.set_xlabel("FIT501 (RO inlet flow)")
    bottom.set_ylabel("PIT501")
    caption(
        fig,
        "The old analysis rejected the RO pressure/flow pairs for 'sign reversal'. "
        "The reversal is the start-up step: after warm-up the relationship is steady "
        "and negative, and it replicates in 2023.",
    )
    save(fig, "fig1_startup_artefact")


def fig_storage(train, rep2023):
    g = 300
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    panels = [
        (train, "FIT301 change over the gap", "change", "2015 train: change vs change"),
        (train, "FIT301 mean during the gap", "mean", "2015 train: change vs mean (storage)"),
        (rep2023, "FIT301 mean during the gap", "mean", "2023 replication: change vs mean"),
    ]
    for ax, (frame, xlabel, kind, title) in zip(axes, panels):
        x = frame[["FIT301", "LIT401"]].to_numpy()
        ok = np.isfinite(x).all(axis=1)
        x = x[ok]
        dy = horizon_increments(x, g)[:, 1]
        dx = horizon_increments(x, g)[:, 0] if kind == "change" else window_means(x, g)[:, 0]
        sel = np.arange(0, len(dy), 30)
        r = np.corrcoef(dx, dy)[0, 1]
        ax.scatter(dx[sel], dy[sel], s=3, color=BLUE if kind == "mean" else GRAY, alpha=0.3, lw=0)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.text(
            0.03,
            0.97,
            f"r = {r:+.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color=INK,
            weight="bold",
        )
    axes[0].set_ylabel("LIT401 change over a 300 s gap")
    caption(
        fig,
        "Tank T401 is filled through the UF line (FIT301). Its level change over a gap "
        "tracks the mean inflow during the gap (storage), not the change in inflow. "
        "The old analysis measured only change-vs-change and missed these relations.",
    )
    save(fig, "fig2_storage_relation")


def replication_ratio_sensor(t):
    use_storage = t.evidence == "storage"
    ref = np.where(use_storage, t.storage_r, t.inc300_r)
    rep = np.where(use_storage, t.storage_rep_r, t.rep_2023_dec_inc300_r)
    return rep * np.sign(ref) / np.abs(ref)


def fig_selection_map():
    ss = pd.read_csv(EVIDENCE / "tiered_sensor_sensor.csv").fillna({"tier": ""})
    aa = pd.read_csv(EVIDENCE / "tiered_actuator_sensor.csv").fillna({"tier": ""})
    ss["ratio"] = replication_ratio_sensor(ss)
    aa["ratio"] = np.where(
        aa.evidence == "state_level", aa.rep_2023_dec_eta_squared / aa.eta_squared, np.nan
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    # label text positions in data coordinates (x, y), chosen to avoid collisions
    labels = {
        "sensor_sensor": [
            ("DPIT301", "LIT401", (0.74, 1.20)),
            ("PIT501", "PIT503", (0.80, 1.36)),
            ("FIT401", "FIT501", (0.76, 1.55)),
            ("FIT101", "LIT101", (0.84, 0.80)),
            ("AIT402", "LIT401", (0.86, 0.36)),
            ("LIT101", "AIT502", (0.88, 0.22)),
        ],
        "actuator_sensor": [
            ("MV101", "FIT101", (0.88, 0.80)),
            ("P203", "FIT201", (0.64, 0.80)),
            ("MV302", "DPIT301", (0.74, 1.14)),
            ("P205", "LIT101", (0.60, 0.72)),
            ("MV302", "LIT301", (0.56, 1.55)),
        ],
    }
    for ax, table, title in [
        (axes[0], ss, "Sensor–sensor pairs (300)"),
        (axes[1], aa, "Actuator–sensor pairs (varying actuators)"),
    ]:
        ax.add_patch(Rectangle((0.3, 0.5), 0.75, 1.1, color=BLUE, alpha=0.06, lw=0))
        ax.axvline(0.3, color=INK2, lw=0.8)
        ax.axvline(0.5, color=INK2, lw=0.8)
        ax.axhline(0.5, color=INK2, lw=0.8)
        ax.axhline(0, color=GRID, lw=1)
        for tier in ["", "B", "C", "A"]:
            part = table[table.tier == tier]
            style = TIER_STYLE[tier]
            switch = part.evidence == "switch_response"
            y = np.clip(part.ratio.fillna(-0.45), -0.5, 1.55)
            ax.scatter(
                part.strength[~switch],
                y[~switch],
                s=26 if tier else 8,
                color=style["color"],
                marker=style["marker"],
                edgecolor=SURFACE,
                linewidth=0.8,
                zorder=3,
                label=style["label"] if not switch.all() else None,
            )
            if switch.any():
                ax.scatter(
                    part.strength[switch],
                    y[switch],
                    s=22,
                    facecolor="none",
                    edgecolor=style["color"],
                    marker=style["marker"],
                    linewidth=1,
                    zorder=3,
                )
        pair_kind = table.pair_type.iloc[0]
        for a, b, place in labels[pair_kind]:
            row = table[(table.a == a) & (table.b == b)]
            if len(row):
                row = row.iloc[0]
                ax.annotate(
                    f"{a}–{b}",
                    (row.strength, np.clip(row.ratio, -0.5, 1.55)),
                    xytext=place,
                    textcoords="data",
                    va="center",
                    fontsize=7,
                    color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5),
                )
        ax.set_xlim(0, 1.03)
        ax.set_ylim(-0.55, 1.6)
        ax.set_title(title)
        ax.set_xlabel("strength in 2015 training data")
        ax.text(
            1.0, 0.53, "selected for S2 (A + C)", ha="right", va="bottom", fontsize=8, color=BLUE
        )
        ax.text(0.31, -0.5, "0.3", fontsize=7, color=INK2)
        ax.text(0.51, -0.5, "0.5", fontsize=7, color=INK2)
    axes[0].set_ylabel("2023 value / 2015 value (same sign)\n≥ 0.5 = replicated")
    handles = [
        Line2D(
            [],
            [],
            color=TIER_STYLE[t]["color"],
            marker=TIER_STYLE[t]["marker"],
            lw=0,
            markersize=7,
            label=TIER_STYLE[t]["label"],
        )
        for t in ["A", "C", "B", ""]
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=INK2,
            marker="o",
            markerfacecolor="none",
            lw=0,
            label="hollow: switch-response only (capped at B)",
        )
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    caption_text = (
        "Each point is a candidate edge. Right of 0.3 and above 0.5 = selected. "
        "Points at the bottom (y≈−0.45) have no comparable 2023 value. "
        "Strength: max of change/storage correlation (sensors), √η² (actuators)."
    )
    fig.text(0.01, -0.16, caption_text, fontsize=8, color=INK2)
    save(fig, "fig3_selection_map")


def fig_coswitch():
    share = pd.read_csv(GRAPH / "co_switch_share.csv", index_col=0)
    names = list(share.index)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(
        share.to_numpy(),
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "blue", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"]
        ),
        vmin=0,
        vmax=1,
    )
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            v = share.iat[i, j]
            if np.isfinite(v) and v >= 0.45:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if v > 0.7 else INK,
                )
    for members, label in [
        (["P101", "MV201", "P203"], "AG_transfer"),
        (["MV301", "P602"], "AG_backwash"),
    ]:
        idx = [names.index(m) for m in members]
        for i in idx:
            for j in idx:
                if i != j:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2))
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("share of row actuator's switches with a column switch within ±10 s")
    ax.set_title("Actuators switch in groups")
    caption(
        fig,
        "Orange boxes: groups with ≥ 0.9 co-switching in both directions "
        "(AG_transfer = P101, MV201, P203; AG_backwash = MV301, P602). Their effects "
        "cannot be separated, so their sensor edges attach to one group node.",
    )
    save(fig, "fig4_actuator_groups")


def fig_coverage():
    summary = pd.read_csv(EVIDENCE / "per_target_summary.csv")
    nodes = pd.read_csv(GRAPH / "S2/nodes.csv").set_index("node")
    summary["stage"] = summary.target.map(nodes.stage)
    summary = summary.sort_values(["stage", "target"], ascending=[False, False])
    fig, ax = plt.subplots(figsize=(8, 7.2))
    y = np.arange(len(summary))
    left = np.zeros(len(summary))
    for tier in ["A", "C", "B"]:
        ax.barh(
            y,
            summary[tier],
            left=left,
            color=TIER_STYLE[tier]["color"],
            height=0.62,
            edgecolor=SURFACE,
            linewidth=2,
            label=TIER_STYLE[tier]["label"],
        )
        left += summary[tier].to_numpy()
    ax.set_yticks(y, [f"{t}  (stage {s})" for t, s in zip(summary.target, summary.stage)])
    for k, row in enumerate(summary.itertuples()):
        note = "not scored" if not row.scored else ("no S2 neighbour" if row.A + row.C == 0 else "")
        if note:
            ax.text(left[k] + 0.3, k, note, va="center", fontsize=8, color=INK2)
    ax.set_xlabel("number of candidate neighbours")
    ax.set_title("Candidate neighbours per target sensor")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1)
    caption(
        fig,
        "Stages 1–4 are well covered. Most analyzers, FIT601 and the RO permeate/"
        "reject channels have no replicated neighbour: their edges must come from "
        "documents (S4), or the model should abstain on them.",
    )
    save(fig, "fig5_coverage")


def fig_nonreplicating(train, rep2023):
    t = pd.read_csv(EVIDENCE / "tiered_sensor_sensor.csv")
    row = t[(t.a == "LIT101") & (t.b == "AIT502")].iloc[0]
    lag = int(row.inc300_lag)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=False)
    for ax, frame, title in [(axes[0], train, "2015 training"), (axes[1], rep2023, "2023")]:
        x = frame[["LIT101", "AIT502"]].to_numpy()
        x = x[np.isfinite(x).all(axis=1)]
        inc = horizon_increments(x, 300)
        r = fixed_lag_corr(inc[:, 0], inc[:, 1], lag)
        a, b = (
            (inc[: len(inc) - lag, 0], inc[lag:, 1]) if lag >= 0 else (inc[-lag:, 0], inc[:lag, 1])
        )
        sel = np.arange(0, len(a), 30)
        ax.scatter(a[sel], b[sel], s=3, color=ORANGE, alpha=0.3, lw=0)
        ax.set_ylim(-2.5, 2.5)  # a few 2023 outliers (down to about -45) fall outside
        ax.set_title(title)
        ax.set_xlabel("LIT101 change over 300 s")
        ax.text(
            0.03,
            0.97,
            f"r = {r:+.2f}",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            color=INK,
            weight="bold",
        )
    axes[0].set_ylabel(f"AIT502 change over 300 s (lag {lag:+d} s)")
    axes[1].text(
        0.97,
        0.03,
        "y clipped to ±2.5; r uses all points",
        transform=axes[1].transAxes,
        ha="right",
        fontsize=7,
        color=INK2,
    )
    caption(
        fig,
        "A strong 2015 relation that vanishes in 2023 (tier B). Most of AIT502's "
        "variance is slow drift; its small fast part follows the tank cycle in 2015 "
        "only. Edges like this are kept out of S2 and tested separately in S2B.",
    )
    save(fig, "fig6_not_replicated")


def fig_sensitivity():
    ss = pd.read_csv(EVIDENCE / "tiered_sensor_sensor.csv")
    aa = pd.read_csv(EVIDENCE / "tiered_actuator_sensor.csv")
    ss["ratio"] = replication_ratio_sensor(ss)
    aa["ratio"] = np.where(
        aa.evidence == "state_level", aa.rep_2023_dec_eta_squared / aa.eta_squared, np.nan
    )
    aa = aa[aa.evidence == "state_level"]
    nodes = pd.read_csv(GRAPH / "S2/nodes.csv")
    targets = set(nodes[nodes.target].node)
    member_of = dict(zip(nodes.node, nodes.group.fillna("")))
    aa = aa.assign(a=[member_of.get(x) or x for x in aa.a])
    unscored = set(nodes[(nodes.kind == "sensor") & ~nodes.target].node)
    ss = ss[~ss.a.isin(unscored) & ~ss.b.isin(unscored)]
    aa = aa[~aa.b.isin(unscored)]
    cutoffs = np.round(np.arange(0.2, 0.91, 0.05), 2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for share, color in [(0.3, AQUA), (0.5, BLUE), (0.7, ORANGE)]:
        counts, isolated = [], []
        for c in cutoffs:
            keep = pd.concat(
                [
                    ss[(ss.strength >= c) & (ss.ratio >= share)][["a", "b"]],
                    aa[(aa.strength >= c) & (aa.ratio >= share)][["a", "b"]],
                ]
            )
            keep = keep.drop_duplicates()
            counts.append(len(keep))
            isolated.append(len(targets - set(keep.a) - set(keep.b)))
        axes[0].plot(
            cutoffs, counts, color=color, lw=2, marker="o", ms=4, label=f"replication ≥ {share:.1f}"
        )
        axes[1].plot(
            cutoffs,
            isolated,
            color=color,
            lw=2,
            marker="o",
            ms=4,
            label=f"replication ≥ {share:.1f}",
        )
    for ax in axes:
        ax.axvline(0.3, color=INK2, lw=0.8)
        ax.set_xlabel("strength cutoff")
    axes[0].set_title("Selected edges")
    axes[1].set_title(f"Scored targets with no neighbour (of {len(targets)})")
    axes[0].legend()
    axes[0].annotate(
        "S2 setting\n(0.3, 0.5)",
        (0.3, axes[0].get_ylim()[1] * 0.9),
        xytext=(8, 0),
        textcoords="offset points",
        fontsize=8,
        color=INK2,
        va="top",
    )
    caption(
        fig,
        "Same rules as S2 (groups merged, unscored sensors dropped). Lowering the cutoff "
        "below 0.3 adds weak edges but connects few more targets; above 0.5 targets lose "
        "their last neighbour quickly. On the right, 0.3 and 0.5 overlap. The final "
        "cutoff / top-k is chosen on the validation period.",
    )
    save(fig, "fig7_threshold_sensitivity")


def fig_graph():
    nodes = pd.read_csv(GRAPH / "S2/nodes.csv")
    edges = pd.read_csv(GRAPH / "S2/edges.csv")
    summary = json.loads((GRAPH / "S2/summary.json").read_text())
    pos = {}
    for st, part in nodes.groupby("stage"):
        rank = part.kind.map({"sensor": 0, "actuator_group": 1, "actuator": 2})
        part = part.assign(rank=rank).sort_values(["rank", "node"])
        for k, name in enumerate(part.node):
            pos[name] = (st * 2.2, -k - 0.5 * (st % 2))  # stagger alternate stages
    relation_color = {
        "statistical_storage": BLUE,
        "statistical_dynamic": ORANGE,
        "statistical_state_level": AQUA,
        "group_membership": LIGHT_GRAY,
    }
    fig, ax = plt.subplots(figsize=(13, 8.5))
    ax.grid(False)
    ax.set_axis_off()
    for e in edges.itertuples():
        (x0, y0), (x1, y1) = pos[e.source], pos[e.target]
        span = abs(x1 - x0) / 2.2
        # same column: arc; skipping a stage: bend so the line avoids intermediate nodes
        rad = 0.35 if span == 0 else (0.0 if span <= 1 else -0.18 * np.sign(x1 - x0))
        ax.annotate(
            "",
            (x1, y1),
            (x0, y0),
            arrowprops=dict(
                arrowstyle="-",
                color=relation_color[e.relation],
                lw=0.6 + 2.2 * np.nan_to_num(e.strength),
                alpha=0.75,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=7,
                shrinkB=7,
            ),
            zorder=1,
        )
    isolated = set(summary["targets_without_neighbours"])
    for n in nodes.itertuples():
        x, y = pos[n.node]
        if n.kind == "sensor":
            face = SURFACE if n.target else LIGHT_GRAY
            edge = ORANGE if n.node in isolated else INK
            ax.scatter(
                x,
                y,
                s=150,
                marker="o",
                facecolor=face,
                edgecolor=edge,
                linewidth=2 if n.node in isolated else 1,
                zorder=3,
            )
        elif n.kind == "actuator_group":
            ax.scatter(x, y, s=170, marker="D", facecolor=AQUA, edgecolor=INK, zorder=3)
        else:
            ax.scatter(
                x,
                y,
                s=110,
                marker="s",
                facecolor=SURFACE if n.varies_in_train else GRID,
                edgecolor=INK if n.varies_in_train else GRAY,
                zorder=3,
            )
        ax.text(
            x + 0.17,
            y,
            n.node,
            va="center",
            fontsize=7.5,
            color=INK if (n.kind != "actuator" or n.varies_in_train) else GRAY,
        )
    for st in range(1, 7):
        ax.text(st * 2.2, 0.8, f"Stage {st}", ha="center", fontsize=10, weight="bold", color=INK)
    handles = [
        Line2D([], [], color=BLUE, lw=2.5, label="storage (level change vs mean flow)"),
        Line2D([], [], color=ORANGE, lw=2.5, label="dynamic (change vs change)"),
        Line2D([], [], color=AQUA, lw=2.5, label="actuator state explains level (η²)"),
        Line2D([], [], color=LIGHT_GRAY, lw=2.5, label="group membership"),
        Line2D(
            [], [], marker="o", color=INK, markerfacecolor=SURFACE, lw=0, label="sensor (target)"
        ),
        Line2D(
            [],
            [],
            marker="o",
            color=ORANGE,
            markerfacecolor=SURFACE,
            lw=0,
            markeredgewidth=2,
            label="target with no S2 neighbour",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color=INK,
            markerfacecolor=LIGHT_GRAY,
            lw=0,
            label="sensor not scored (AIT401, FIT504)",
        ),
        Line2D([], [], marker="s", color=INK, markerfacecolor=SURFACE, lw=0, label="actuator"),
        Line2D(
            [],
            [],
            marker="s",
            color=GRAY,
            markerfacecolor=GRID,
            lw=0,
            label="actuator constant in training",
        ),
        Patch(facecolor=AQUA, edgecolor=INK, label="co-switching actuator group"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    ax.set_title(
        f"S2 data graph: {summary['evidence_edges']} evidence edges (tiers A + C); "
        "line width = strength",
        fontsize=12,
        pad=28,
    )
    save(fig, "fig8_s2_graph")


def main():
    manifest = json.loads((COLLECTION / "manifest.json").read_text())
    channels = manifest["channels"][:51]
    split = json.loads(SPLIT.read_text())
    train = next(p for p in split["periods"] if p["name"] == "train")
    file_id = Path(split["recording"]).stem
    full, times = load_recording(file_id, channels)
    train_frame = full.iloc[train["row_start"] : train["row_stop"]].reset_index(drop=True)
    rep2023, ts = load_recording("f3e8efecb2d00f5a-dc937b", channels)
    rebuild_minute_timestamps(ts)  # validates the 60-rows-per-minute structure
    fig_startup(full, times)
    fig_storage(train_frame, rep2023)
    fig_selection_map()
    fig_coswitch()
    fig_coverage()
    fig_nonreplicating(train_frame, rep2023)
    fig_sensitivity()
    fig_graph()


if __name__ == "__main__":
    main()
