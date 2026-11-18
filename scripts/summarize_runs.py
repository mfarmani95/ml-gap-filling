"""Collect validation results of all runs and baselines into comparison tables.

Writes reports/swat/gnn-results/{scenario_table,group_table,node_table}.csv and prints
them. Group = channel type (level, flow, pressure, quality); the proposal's primary
endpoint is online error on level and flow channels under contiguous/correlated gaps.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports/swat/gnn-results"
LONG = ["block300", "block900", "stage300", "stage900"]


def channel_group(node):
    for prefix, group in [
        ("LIT", "level"),
        ("FIT", "flow"),
        ("DPIT", "pressure"),
        ("PIT", "pressure"),
        ("AIT", "quality"),
    ]:
        if node.startswith(prefix):
            return group
    return "other"


def load():
    tables = []
    for kind in ["mean", "locf_causal", "linear"]:
        t = pd.read_csv(RUNS / f"baselines/{kind}_val_metrics.csv")
        t["run"], t["mode"] = f"baseline:{kind}", "online" if kind != "linear" else "offline"
        tables.append(t)
    for result in sorted(RUNS.glob("*/result.json")):
        if result.parent.name == "baselines":
            continue
        meta = json.loads(result.read_text())
        t = pd.read_csv(result.parent / "val_metrics.csv")
        t["run"] = result.parent.name.removesuffix("-seed0")
        t["mode"] = "online" if meta.get("online") else "offline"
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    table["group"] = table.node.map(channel_group)
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = load()
    scen = table.pivot_table(
        index=["mode", "run"], columns="scenario", values="mae", aggfunc="mean"
    )
    scen["overall"] = scen.mean(axis=1)
    scen["long_gaps"] = scen[LONG].mean(axis=1)
    cov = table.pivot_table(index=["mode", "run"], values="coverage90", aggfunc="mean")
    shape = (
        table[table.scenario.isin(LONG)]
        .pivot_table(index=["mode", "run"], values="change_corr", aggfunc="mean")
        .rename(columns={"change_corr": "change_corr_long"})
    )
    cov = cov.join(shape)
    scen = scen.join(cov).sort_values(["mode", "overall"])
    scen.to_csv(OUT / "scenario_table.csv")
    long = table[table.scenario.isin(LONG)]
    group = long.pivot_table(index=["mode", "run"], columns="group", values="mae", aggfunc="mean")
    group["level+flow"] = (
        long[long.group.isin(["level", "flow"])].groupby(["mode", "run"]).mae.mean()
    )
    group["change_corr"] = (
        long[long.group.isin(["level", "flow"])].groupby(["mode", "run"]).change_corr.mean()
    )
    group = group.sort_values(["mode", "level+flow"])
    group.to_csv(OUT / "group_table.csv")
    node = long.pivot_table(index="node", columns="run", values="mae", aggfunc="mean")
    node.to_csv(OUT / "node_table.csv")
    pd.set_option("display.width", 250)
    print("MAE by scenario (macro over sensors; lower is better)")
    print(scen.round(3).to_string())
    print("\nLong gaps and stage outages, MAE by channel type (change_corr: level+flow)")
    print(group.round(3).to_string())


if __name__ == "__main__":
    main()
