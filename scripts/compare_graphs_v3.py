"""Compare graph scenarios from evaluation v3 (validation period, raw sums per hour block).

  PYTHONPATH=src .venv/bin/python scripts/compare_graphs_v3.py
Writes reports/swat/gnn-results-v3/:
  run_table.csv          primary nRMSE (online level+flow long gaps), nMAE, per scenario, coverage
  channel_table.csv      long-gap nRMSE per channel x run (online and offline)
  channel_scenario.csv   nRMSE per channel x scenario x run
  paired_bootstrap.csv   prespecified paired comparisons, 95% block-bootstrap intervals
  figures/v3_*.png
Missing runs are skipped. One seed per configuration: intervals reflect validation-time
variability only, not training-seed variability.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.stats import LONG, cell_metrics, endpoint, paired_block_bootstrap

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "runs/eval_v3"
OUT = ROOT / "reports/swat/gnn-results-v3"
MAIN = ("point", "block60", "block300", "block900", "stage300", "stage900")
ONLINE = [
    "baseline_locf_causal",
    "v2-on-S0",
    "v2-on-S1-random-0",
    "v2-on-R-S2-0",
    "v2-on-S2",
    "v2-on-S2bw",
    "v2-on-S2B",
    "v2-on-S4",
    "v2-on-R-S5-0",
    "v2-on-S5",
    "v2-on-S1-full",
    "v2-on-S1-full-xbw",
    "v2-on-S2-from-offline",
]
OFFLINE = [
    "baseline_linear",
    "v2-off-S0",
    "v2-off-S1-random-0",
    "v2-off-S2",
    "v2-off-S4",
    "v2-off-S5",
    "v2-off-S1-full",
]
LEVEL_FLOW = [
    "LIT101", "LIT301", "LIT401", "FIT101", "FIT201", "FIT301", "FIT401",
    "FIT501", "FIT502", "FIT503", "FIT601",
]  # fmt: skip
POOR = ["FIT502", "FIT503", "FIT601", "AIT201", "AIT504", "PIT502"]  # no S2 neighbour
PAIRS = [  # (A, B, question); diff = B - A, negative = B better
    ("baseline_locf_causal", "v2-on-S2", "S2 vs carry-forward"),
    ("v2-on-S0", "v2-on-S2", "any graph vs none"),
    ("v2-on-S1-full", "v2-on-S2", "S2 vs fully connected"),
    ("v2-on-S1-random-0", "v2-on-S2", "S2 vs degree-preserving random (old control)"),
    ("v2-on-R-S2-0", "v2-on-S2", "S2 vs role/type-preserving random"),
    ("v2-on-S2", "v2-on-S2bw", "adding backwash edges to S2"),
    ("v2-on-S1-full", "v2-on-S1-full-xbw", "removing backwash edges from S1-full"),
    ("v2-on-S2", "v2-on-S2B", "adding tier B to S2"),
    ("v2-on-S2", "v2-on-S4", "documented vs statistical"),
    ("v2-on-S2", "v2-on-S5", "hybrid vs statistical"),
    ("v2-on-S4", "v2-on-S5", "hybrid vs documented"),
    ("v2-on-R-S5-0", "v2-on-S5", "S5 vs its role/type-preserving random (capacity control)"),
    ("v2-on-S1-full", "v2-on-S5", "hybrid vs fully connected"),
    ("v2-off-S2", "v2-off-S5", "offline: hybrid vs statistical"),
    ("v2-off-S1-full", "v2-off-S5", "offline: hybrid vs fully connected"),
]
SUBSETS = {
    "primary: level+flow, long gaps": (LEVEL_FLOW, LONG),
    "level+flow, stage outages": (LEVEL_FLOW, ("stage300", "stage900")),
    "level+flow, single-sensor long gaps": (LEVEL_FLOW, ("block300", "block900")),
    "level+flow, 15 min gap, actuators hidden": (LEVEL_FLOW, ("block900_noact",)),
    "poorly covered sensors, long gaps": (POOR, LONG),
    "FIT601, long gaps": (["FIT601"], LONG),
    "primary without FIT502 (sensitivity)": ([n for n in LEVEL_FLOW if n != "FIT502"], LONG),
    "all scored, short gaps (point, 1 min)": (None, ("point", "block60")),
}
LABEL = {
    "baseline_locf_causal": "carry forward",
    "baseline_linear": "linear interp.",
}


def label(run):
    if run in LABEL:
        return LABEL[run]
    return run.replace("v2-on-", "").replace("v2-off-", "")


def load():
    sums = {}
    for run in ONLINE + OFFLINE:
        path = EVAL / run / "sums.csv.gz"
        if path.exists():
            sums[run] = pd.read_csv(path)
    return sums


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    OUT = args.output_dir
    if args.require_complete:
        missing = [
            run
            for run in ONLINE + OFFLINE
            if not (EVAL / run / "summary.json").exists()
            or not (EVAL / run / "sums.csv.gz").exists()
        ]
        if missing:
            raise ValueError(f"Incomplete validation exports: {missing}")
        if OUT.exists():
            raise FileExistsError(f"Preserving previous analysis: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    sums = load()
    rows, channel_rows, cs_rows = [], [], []
    for run, s in sums.items():
        cells = cell_metrics(s)
        scen = cells.groupby("scenario")[["nrmse", "nmae", "coverage90", "width90"]].mean()
        row = {
            "run": run,
            "mode": "online" if run in ONLINE else "offline",
            "primary_nrmse": endpoint(s, LEVEL_FLOW, LONG, "nrmse"),
            "primary_nmae": endpoint(s, LEVEL_FLOW, LONG, "nmae"),
            "overall_nrmse": scen.loc[list(MAIN), "nrmse"].mean(),
            "overall_nmae": scen.loc[list(MAIN), "nmae"].mean(),
            "coverage90_long": cells[cells.scenario.isin(LONG)].coverage90.mean(),
            "width90_long": cells[cells.scenario.isin(LONG)].width90.mean(),
            "change_corr_levelflow_long": cells[
                cells.scenario.isin(LONG) & cells.node.isin(LEVEL_FLOW)
            ].change_corr.mean(),
            "noact_levelflow_nrmse": endpoint(s, LEVEL_FLOW, ("block900_noact",)),
            "even_levelflow_nrmse": endpoint(s, LEVEL_FLOW, ("block900_even",)),
        }
        row.update({f"nrmse_{k}": v for k, v in scen.nrmse.items()})
        rows.append(row)
        long = cells[cells.scenario.isin(LONG)].groupby("node").nrmse.mean()
        for node, v in long.items():
            channel_rows.append({"run": run, "node": node, "nrmse_long": v})
        cs_rows += cells.assign(run=run).to_dict("records")
    table = pd.DataFrame(rows).set_index("run")
    table.to_csv(OUT / "run_table.csv")
    channel = pd.DataFrame(channel_rows).pivot(index="node", columns="run", values="nrmse_long")
    channel = channel[[r for r in ONLINE + OFFLINE if r in channel.columns]]
    channel.to_csv(OUT / "channel_table.csv")
    pd.DataFrame(cs_rows).to_csv(OUT / "channel_scenario.csv", index=False)

    boot = []
    for a, b, question in PAIRS:
        if a not in sums or b not in sums:
            continue
        for subset, (nodes, scen) in SUBSETS.items():
            if a.startswith("v2-off") and "actuators" in subset:
                continue
            r = paired_block_bootstrap(sums[a], sums[b], nodes, scen, "nrmse", draws=4000, seed=1)
            boot.append({"A": a, "B": b, "question": question, "subset": subset, **r})
    boot = pd.DataFrame(boot)
    boot.to_csv(OUT / "paired_bootstrap.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["primary_nrmse", "primary_nmae", "overall_nrmse", "overall_nmae", "coverage90_long",
            "change_corr_levelflow_long", "noact_levelflow_nrmse", "even_levelflow_nrmse"]  # fmt: skip
    print(table[cols].round(4).to_string())
    if len(boot):
        print(
            boot[boot.subset.str.startswith("primary")][
                ["question", "a", "b", "diff", "ci_low", "ci_high"]
            ]
            .round(4)
            .to_string()
        )
    figures(table, channel, boot)


def figures(table, channel, boot):
    ps.apply()
    online = [r for r in ONLINE if r in table.index]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    prim = boot[boot.subset.str.startswith("primary")].set_index("B") if len(boot) else None
    order = sorted(online, key=lambda r: -table.loc[r, "primary_nrmse"])
    for y, run in enumerate(order):
        v = table.loc[run, "primary_nrmse"]
        color = ps.GRAY if run.startswith("baseline") else ps.BLUE
        ax.scatter(v, y, color=color, s=50, zorder=3)
        ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(order)), [label(r) for r in order])
    ax.set_xlabel("nRMSE (training-std units)")
    ax.set_title("Primary endpoint: online, level + flow, long gaps")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    if prim is not None and len(boot):
        sel = boot[boot.subset.str.startswith("primary") & ~boot.A.str.startswith("baseline")]
        for y, r in enumerate(sel.itertuples()):
            color = ps.AQUA if r.ci_high < 0 else (ps.ORANGE if r.ci_low > 0 else ps.GRAY)
            ax.plot([r.ci_low, r.ci_high], [y, y], color=color, lw=2.5)
            ax.scatter(r.diff, y, color=color, s=40, zorder=3)
        ax.axvline(0, color=ps.INK2, lw=1)
        ax.set_yticks(
            range(len(sel)), [f"{label(r.B)} − {label(r.A)}" for r in sel.itertuples()], fontsize=8
        )
        ax.invert_yaxis()
        ax.set_xlabel("difference in primary nRMSE (B − A; < 0: B better)")
        ax.set_title("Paired block-bootstrap 95% intervals (18 hour blocks)")
        ax.grid(axis="y", visible=False)
    ps.caption(
        fig,
        "Validation period, one training seed per model: the intervals cover variation over "
        "validation time blocks, not over training seeds, so they understate total uncertainty. "
        "Green: B better with the interval excluding 0; orange: B worse; gray: inconclusive.",
        y=-0.04,
    )
    fig.tight_layout()
    ps.save(fig, OUT / "figures", "v3_primary_endpoint")

    cols = [r for r in online if r in channel.columns and r != "v2-on-S2-from-offline"]
    ref = "v2-on-S2"
    if ref in channel.columns:
        order_nodes = sorted(channel.index, key=lambda n: (int(n[-3]), n))
        data = channel.loc[order_nodes, cols]
        rel = np.log2(data.div(data[ref], axis=0))
        fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3, 9))
        image = ax.imshow(rel.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
        for i in range(len(order_nodes)):
            for j in range(len(cols)):
                ax.text(j, i, f"{data.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(len(cols)), [label(c) for c in cols], rotation=35, ha="right")
        ax.set_yticks(range(len(order_nodes)), order_nodes)
        ax.grid(False)
        bar = fig.colorbar(image, ax=ax, shrink=0.6)
        bar.set_label("log2(nRMSE / S2 nRMSE): blue = better than S2")
        ax.set_title("Online long-gap nRMSE per channel (numbers) relative to S2 (colour)")
        ps.save(fig, OUT / "figures", "v3_channel_heatmap")


if __name__ == "__main__":
    main()
