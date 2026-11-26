"""Report figures (validation period only; no GPU needed).

Writes to reports/swat/gnn-results/figures/: training curves, gap scenarios, graph
scenarios, and result summaries. Run scripts/summarize_runs.py first.
``--round 1`` (default) = first model (prefix r*); ``--round 2`` = model v2 (prefix v2_*),
plus a v1-vs-v2 comparison figure.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.data import load_plant, load_relations
from swat_gapfill.gnn.masking import case_mask, eval_cases

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "reports/swat/gnn-results"
OUT = RESULTS / "figures"
STEP_FRACTION = 32 * 1800 / 302_400  # training-period share covered by one offline step
ROUND1_ONLINE = ["on-S0", "on-S1-random-0", "on-S1-full", "on-S2", "on-S2-from-offline"]
ROUND1_OFFLINE = ["S0", "S1-random-0", "S1-full", "S2"]
ROUND2_ONLINE = ["v2-on-" + r.removeprefix("on-") for r in ROUND1_ONLINE]
ROUND2_OFFLINE = ["v2-off-" + r for r in ROUND1_OFFLINE]
ONLINE, OFFLINE, PREFIX, SUFFIX = ROUND1_ONLINE, ROUND1_OFFLINE, "r", "-seed0"


def read_log(run):
    train, val, best = [], [], None
    for line in (RUNS / f"{run}{SUFFIX}" / "log.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "val_quick_mae" in record:
            val.append((record["step"], record["val_quick_mae"]))
            best = record["best_step"]
        elif "loss" in record:
            train.append((record["step"], record["mse"]))
    return np.array(train), np.array(val), best


def fig_training_curves():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    last_step = 0
    for col, (runs, title) in enumerate([(OFFLINE, "Offline"), (ONLINE, "Online")]):
        for run in runs:
            color, label = ps.RUN_STYLE[ps.run_key(run)]
            train, val, best = read_log(run)
            last_step = max(last_step, int(train[-1, 0]))
            smooth = pd.Series(train[:, 1]).rolling(10, min_periods=1).median()
            axes[0, col].plot(train[:, 0], smooth, color=color, lw=1.6, label=label)
            axes[1, col].plot(
                val[:, 0], val[:, 1], color=color, lw=2, marker="o", ms=3.5, label=label
            )
            b = val[val[:, 0] == best][0]
            axes[1, col].scatter(*b, s=70, facecolor="none", edgecolor=color, lw=1.8, zorder=4)
        axes[0, col].set_title(f"{title}: training loss (MSE on hidden entries)")
        axes[1, col].set_title(f"{title}: validation MAE (quick subset)")
        axes[0, col].set_yscale("log")
        axes[1, col].set_xlabel("training step")
        baseline = 0.150 if col == 0 else 0.210
        name = "linear interpolation" if col == 0 else "carry forward"
        axes[1, col].axhline(baseline, color=ps.GRAY, lw=1)
        axes[1, col].text(
            last_step,
            baseline,
            f" {name} {baseline:.3f}",
            va="bottom",
            ha="right",
            fontsize=8,
            color=ps.INK2,
        )
        axes[1, col].legend(loc="upper right")
    axes[0, 0].set_ylabel("MSE (log scale, 10-point median)")
    axes[1, 0].set_ylabel("MAE (training-std units)")
    ps.caption(
        fig,
        "Training loss is logged every 100 steps, validation every 1,000 steps on a "
        "fixed 1/8 subset of validation cases. Circles mark the checkpoint kept "
        f"(best validation). One offline step covers {STEP_FRACTION:.2f} of the "
        + (
            "training period (online: half that, batch 16), so 15,000 steps ≈ 2,900 "
            "(online ≈ 1,400) passes. "
            if PREFIX == "r"
            else "training period at batch 32; v2 uses batch 16 for 40,000 steps "
            f"(≈ {40000 * STEP_FRACTION / 2:,.0f} passes). "
        )
        + "Training loss is on random training gaps and is "
        "not directly comparable in level with the validation MAE.",
    )
    ps.save(fig, OUT, f"{PREFIX}1_training_curves")


def fig_gap_scenarios(plant):
    scored_idx = np.flatnonzero(plant.scored)
    stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    cases = eval_cases(
        plant.periods["val"], 1800, 300, scored_idx, [1, 2, 3, 4, 5, 6], stage, seed=123
    )
    first = cases[cases.start == cases.start.min()]
    lit401 = plant.nodes.index("LIT401")
    picks = [
        ("point", "Random points (10% of sensor entries)", first[first.scenario == "point"]),
        (
            "block60",
            "1 min gap, one sensor",
            first[(first.scenario == "block60") & (first.nodes == str(lit401))],
        ),
        (
            "block300",
            "5 min gap, one sensor",
            first[(first.scenario == "block300") & (first.nodes == str(lit401))],
        ),
        (
            "block900",
            "15 min gap, one sensor",
            first[(first.scenario == "block900") & (first.nodes == str(lit401))],
        ),
        (
            "stage300",
            "5 min outage, whole stage 3",
            first[
                (first.scenario == "stage300")
                & (first.nodes.str.contains(str(plant.nodes.index("LIT301"))))
            ],
        ),
        (
            "stage900",
            "15 min outage, whole stage 3",
            first[
                (first.scenario == "stage900")
                & (first.nodes.str.contains(str(plant.nodes.index("LIT301"))))
            ],
        ),
    ]
    order = sorted(range(51), key=lambda k: (plant.stages[k], plant.kinds[k] != "sensor", k))
    fig, axes = plt.subplots(2, 3, figsize=(13, 12), sharey=True, gridspec_kw={"hspace": 0.25})
    cmap = ListedColormap([ps.SURFACE, ps.ORANGE])
    for ax, (_, title, case) in zip(axes.flat, picks):
        mask = case_mask(case.iloc[0], 1800, len(plant.nodes), plant.scored)[:, order]
        ax.imshow(
            mask.T,
            aspect="auto",
            cmap=cmap,
            interpolation="nearest",
            extent=(0, 1800, len(order) - 0.5, -0.5),
        )
        ax.set_title(title)
        ax.grid(False)
        ax.set_xlabel("seconds in the 30 min window")
        for k in range(1, len(order)):
            if plant.stages[order[k]] != plant.stages[order[k - 1]]:
                ax.axhline(k - 0.5, color=ps.GRID, lw=0.8)
    axes[0, 0].set_yticks(range(len(order)), [plant.nodes[k] for k in order], fontsize=6.5)
    axes[1, 0].set_yticks(range(len(order)), [plant.nodes[k] for k in order], fontsize=6.5)
    fig.legend(
        handles=[
            Patch(color=ps.ORANGE, label="hidden from the model (scored if a sensor)"),
            Patch(facecolor=ps.SURFACE, edgecolor=ps.GRID, label="visible"),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.03),
    )
    ps.caption(
        fig,
        "Validation gap scenarios. Every scored sensor gets 1/5/15 min gaps in every "
        "30 min window; each stage gets 5/15 min outages (sensors and actuators "
        "hidden); random points hide 10% of sensor entries. Gaps keep ≥ 300 s of "
        "context on each side. Channels are ordered by stage; lines separate stages.",
        y=-0.06,
    )
    ps.save(fig, OUT, "r2_gap_scenarios")


def fig_graph_scenarios(plant):
    graphs = [
        ("S0", "S0: no edges"),
        ("S1-random-0", "S1-random: S2 edges rewired"),
        ("S1-full", "S1-full: all pairs"),
        ("S2", "S2: data graph (A + C)"),
    ]
    order = sorted(
        range(len(plant.nodes)),
        key=lambda k: (
            plant.stages[k] if k < 51 else plant.stages[k],
            plant.kinds[k] != "sensor",
            k,
        ),
    )
    kinds = {
        "statistical_storage": 1,
        "statistical_dynamic": 2,
        "statistical_state_level": 3,
        "group_membership": 4,
        "full": 5,
    }
    colors = [ps.SURFACE, ps.BLUE, ps.ORANGE, ps.AQUA, ps.GRAY, ps.INK2]
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2))
    for ax, (graph, title) in zip(axes, graphs):
        matrix = np.zeros((len(order), len(order)))
        relations = load_relations(graph, plant.nodes)
        edges = 0
        for name, adj in relations.items():
            if name.endswith("_rev"):
                continue
            adj = adj[np.ix_(order, order)]
            sym = adj | adj.T
            matrix[sym] = kinds[name]
            edges += int(adj.sum()) if name != "full" else int(adj.sum() // 2)
        ax.imshow(matrix, cmap=ListedColormap(colors), vmin=0, vmax=5, interpolation="nearest")
        ax.set_title(f"{title}\n{edges} undirected edges", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for k in range(1, len(order)):
            if plant.stages[order[k]] != plant.stages[order[k - 1]]:
                ax.axhline(k - 0.5, color=ps.GRID, lw=0.6)
                ax.axvline(k - 0.5, color=ps.GRID, lw=0.6)
    axes[0].set_yticks(range(len(order)), [plant.nodes[k] for k in order], fontsize=4.5)
    handles = [
        Patch(color=ps.BLUE, label="storage"),
        Patch(color=ps.ORANGE, label="dynamic"),
        Patch(color=ps.AQUA, label="actuator state (η²)"),
        Patch(color=ps.GRAY, label="actuator-group membership"),
        Patch(color=ps.INK2, label="fully connected"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    ps.caption(
        fig,
        "Adjacency matrices of the graph scenarios (53 nodes: 51 channels + 2 actuator "
        "groups, ordered by stage). S1-random keeps S2's edge count per node and edge "
        "types but rewires the endpoints. Every node also attends to itself.",
        y=-0.1,
    )
    ps.save(fig, OUT, "r3_graph_scenarios")


def label(run):
    return ps.RUN_STYLE[ps.run_key(run)][1]


def fig_summary(scen, group):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True, gridspec_kw={"wspace": 0.45})
    metrics = [
        ("overall", "all scenarios", "o"),
        ("long_gaps", "5–15 min gaps + stage outages", "s"),
        ("level+flow", "level + flow, long gaps (primary)", "D"),
    ]
    for ax, mode, runs in [
        (axes[0], "online", ONLINE + ["baseline:locf_causal"]),
        (axes[1], "offline", OFFLINE + ["baseline:linear"]),
    ]:
        rows = []
        for run in runs:
            run_name = run.removesuffix("-seed0")
            rows.append(
                (
                    run_name,
                    scen.loc[(mode, run_name), "overall"],
                    scen.loc[(mode, run_name), "long_gaps"],
                    group.loc[(mode, run_name), "level+flow"],
                )
            )
        rows.sort(key=lambda r: -r[3])
        for y, (run, overall, long_gaps, primary) in enumerate(rows):
            color = ps.RUN_STYLE[ps.run_key(run)][0]
            ax.plot(
                [min(overall, long_gaps, primary), max(overall, long_gaps, primary)],
                [y, y],
                color=ps.GRID,
                lw=2,
                zorder=1,
            )
            for value, (_, _, marker) in zip((overall, long_gaps, primary), metrics):
                ax.scatter(
                    value, y, color=color, marker=marker, s=60, edgecolor=ps.SURFACE, lw=1, zorder=3
                )
            ax.text(primary + 0.008, y, f"{primary:.3f}", va="center", fontsize=8, color=ps.INK)
        ax.set_yticks(range(len(rows)), [label(r[0]) for r in rows])
        ax.set_title(f"{mode.capitalize()} (validation)")
        ax.set_xlabel("MAE (training-std units; lower is better)")
        ax.set_xlim(0.09, 0.47)
        ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], color=ps.INK2, marker=m, lw=0, label=t) for _, t, m in metrics]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    ps.caption(
        fig,
        "Each row is one run (single seed) or baseline; marker shape = metric, "
        "number = primary endpoint. Online the reference is carry-forward; offline it "
        "is linear interpolation, which uses data after the gap.",
        y=-0.12,
    )
    ps.save(fig, OUT, f"{PREFIX}4_summary")


def fig_gap_length(scen):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    lengths = [60, 300, 900]
    for ax, mode, runs in [
        (axes[0], "online", ["baseline:locf_causal"] + ONLINE),
        (axes[1], "offline", ["baseline:linear"] + OFFLINE),
    ]:
        for run in runs:
            run_name = run.removesuffix("-seed0")
            color, name = ps.RUN_STYLE[ps.run_key(run_name)]
            single = [scen.loc[(mode, run_name), f"block{n}"] for n in lengths]
            stage = [scen.loc[(mode, run_name), f"stage{n}"] for n in (300, 900)]
            ax.plot(lengths, single, color=color, lw=2, marker="o", ms=5, label=name)
            ax.plot([300, 900], stage, color=color, lw=1.2, marker="s", ms=4, alpha=0.6)
        ax.set_xscale("log")
        ax.set_xticks(lengths, ["1 min", "5 min", "15 min"])
        ax.set_title(f"{mode.capitalize()}: error grows with gap length")
        ax.set_xlabel("gap length")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("MAE (training-std units)")
    ps.caption(
        fig,
        "Circles and thick lines: one sensor hidden. Squares and thin lines: whole "
        "stage hidden for 5 or 15 min. Validation period, single seed per run.",
    )
    ps.save(fig, OUT, f"{PREFIX}5_gap_length")


def fig_channel_types(group):
    types = ["level", "flow", "pressure", "quality"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, mode, runs in [
        (axes[0], "online", ["baseline:locf_causal"] + ONLINE),
        (axes[1], "offline", ["baseline:linear"] + OFFLINE),
    ]:
        width = 0.8 / len(runs)
        for k, run in enumerate(runs):
            run_name = run.removesuffix("-seed0")
            color, name = ps.RUN_STYLE[ps.run_key(run_name)]
            values = [group.loc[(mode, run_name), t] for t in types]
            ax.bar(
                np.arange(len(types)) + (k - (len(runs) - 1) / 2) * width,
                values,
                width=width * 0.92,
                color=color,
                label=name,
                edgecolor=ps.SURFACE,
                lw=0.5,
            )
        ax.set_xticks(range(len(types)), types)
        ax.set_title(f"{mode.capitalize()}: long gaps by channel type")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("MAE (training-std units)")
    ps.caption(
        fig,
        "5/15 min gaps and stage outages, averaged over the sensors of each type "
        "(level: 3, flow: 8 scored, pressure: 4, quality: 8 scored).",
    )
    ps.save(fig, OUT, f"{PREFIX}6_channel_types")


def fig_sensor_heatmap():
    node = pd.read_csv(RESULTS / "node_table.csv", index_col=0)
    cols = ["baseline:locf_causal"] + ONLINE
    plant_order = node.index.tolist()
    stage = {n: int("".join(c for c in n if c.isdigit())[0]) for n in plant_order}
    rows = sorted(plant_order, key=lambda n: (stage[n], n))
    data = node.loc[rows, cols].to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 9))
    cmap = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
    image = ax.imshow(np.clip(data, 0, 0.5), cmap=cmap, aspect="auto", vmin=0, vmax=0.5)
    for i in range(len(rows)):
        best = np.nanargmin(data[i])
        for j in range(len(cols)):
            v = data[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > 0.3 else ps.INK,
                weight="bold" if j == best else None,
            )
    ax.set_xticks(range(len(cols)), [label(c) for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), [f"{r}  (stage {stage[r]})" for r in rows])
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.6)
    bar.set_label("MAE, long gaps (colour capped at 0.5)")
    ax.set_title("Online, per sensor: where the graph helps")
    ps.caption(
        fig,
        "Bold = best per sensor. The graph cuts errors on stage 1–4 flows and levels "
        "several-fold; "
        + (
            "for stage 5 RO sensors and most analyzers, carry-forward is "
            "still better — the motivation for predicting a correction to carry-forward."
            if PREFIX == "r"
            else "v2 predicts a correction to carry-forward, so it no longer loses "
            "to it on most stage 5 and analyzer sensors."
        ),
    )
    ps.save(fig, OUT, f"{PREFIX}7_sensor_heatmap")


def fig_coverage(scen):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    runs = ONLINE + OFFLINE
    for y, run in enumerate(runs):
        mode = "online" if run in ONLINE else "offline"
        value = scen.loc[(mode, run), "coverage90"]
        color, name = ps.RUN_STYLE[ps.run_key(run)]
        ax.scatter(value, y, color=color, s=60, zorder=3, marker="o" if mode == "online" else "s")
        ax.text(value + 0.003, y, f"{value:.3f}", va="center", fontsize=8, color=ps.INK)
    ax.axvline(0.9, color=ps.INK2, lw=1)
    ax.set_yticks(
        range(len(runs)),
        [f"{label(r)} ({'on' if r in ONLINE else 'off'}line)" for r in runs],
    )
    ax.set_xlim(0.85, 0.95)
    ax.set_xlabel("share of hidden values inside the predicted 90% interval")
    ax.set_title("Uncertainty calibration (target 0.90)")
    ax.grid(axis="y", visible=False)
    ps.save(fig, OUT, f"{PREFIX}8_interval_coverage")


def fig_v1_vs_v2(scen, group):
    """Same graph and mode, first model vs v2: error (lower) and change correlation (higher)."""
    pairs = [("online", r1, r2) for r1, r2 in zip(ROUND1_ONLINE, ROUND2_ONLINE)] + [
        ("offline", r1, r2) for r1, r2 in zip(ROUND1_OFFLINE, ROUND2_OFFLINE)
    ]
    panels = [
        (scen, "overall", "MAE, all scenarios (lower is better)"),
        (group, "level+flow", "MAE, level + flow long gaps (primary)"),
        (
            group,
            "change_corr",
            "correlation of 10 s changes, level + flow\n(higher = ups and downs followed)",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (table, column, title) in zip(axes, panels):
        for y, (mode, r1, r2) in enumerate(pairs):
            color = ps.RUN_STYLE[ps.run_key(r1)][0]
            a, b = table.loc[(mode, r1), column], table.loc[(mode, r2), column]
            ax.annotate(
                "",
                xy=(b, y),
                xytext=(a, y),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8},
            )
            ax.scatter(a, y, color=ps.SURFACE, edgecolor=color, s=45, lw=1.5, zorder=3)
            ax.scatter(b, y, color=color, s=55, zorder=3)
        for kind, mode in [("locf_causal", "online"), ("linear", "offline")]:
            run = f"baseline:{kind}"
            if (mode, run) in table.index and not np.isnan(table.loc[(mode, run), column]):
                ys = [y for y, p in enumerate(pairs) if p[0] == mode]
                x = table.loc[(mode, run), column]
                ax.plot([x, x], [min(ys) - 0.4, max(ys) + 0.4], color=ps.GRAY, lw=1, ls="--")
                ax.text(
                    x,
                    min(ys) - 0.5,
                    ps.RUN_STYLE[run][1],
                    fontsize=7,
                    color=ps.INK2,
                    ha="center",
                    va="bottom",
                )
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
    labels = [f"{label(r1)} ({mode})" for mode, r1, _ in pairs]
    axes[0].set_yticks(range(len(pairs)), labels)
    axes[0].invert_yaxis()
    axes[0].axhline(len(ROUND1_ONLINE) - 0.5, color=ps.GRID, lw=1)
    handles = [
        Line2D(
            [], [], color=ps.INK2, marker="o", markerfacecolor=ps.SURFACE, lw=0, label="first model"
        ),
        Line2D(
            [], [], color=ps.INK2, marker="o", lw=0, label="v2 (per-second refinement + anchor)"
        ),
        Line2D(
            [], [], color=ps.GRAY, ls="--", label="baseline (carry forward online, linear offline)"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    ps.caption(
        fig,
        "Validation period, single seed per run. Arrows go from the first model to v2 for "
        "the same graph and mode. change_corr is the correlation between predicted and "
        "recorded 10 s changes inside 5/15 min gaps and stage outages; carry-forward has "
        "no changes, so it has no value there.",
        y=-0.1,
    )
    ps.save(fig, OUT, "v2_9_v1_vs_v2")


def main():
    global ONLINE, OFFLINE, PREFIX, SUFFIX
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1, choices=[1, 2])
    args = parser.parse_args()
    ps.apply()
    plant = load_plant()
    scen = pd.read_csv(RESULTS / "scenario_table.csv", index_col=[0, 1])
    group = pd.read_csv(RESULTS / "group_table.csv", index_col=[0, 1])
    if args.round == 2:
        ONLINE, OFFLINE, PREFIX, SUFFIX = ROUND2_ONLINE, ROUND2_OFFLINE, "v2_", ""
        fig_v1_vs_v2(scen, group)
    fig_training_curves()
    if args.round == 1:  # unchanged between rounds
        fig_gap_scenarios(plant)
        fig_graph_scenarios(plant)
    fig_summary(scen, group)
    fig_gap_length(scen)
    fig_channel_types(group)
    fig_sensor_heatmap()
    fig_coverage(scen)


if __name__ == "__main__":
    main()
