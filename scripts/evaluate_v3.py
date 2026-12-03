"""Evaluation v3 on the validation period: raw sums per hour block for nRMSE and bootstrap.

  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src .venv/bin/python scripts/evaluate_v3.py RUN [RUN ...]
  RUN = a folder name in runs/ or baseline:{mean,locf_causal,locf,linear}

Writes runs/eval_v3/<RUN>/ (never touches the run folder or its checkpoint):
  sums.csv.gz   raw sums per (scenario, hour block, node)   -> exact re-aggregation, bootstrap
  cells.csv     nRMSE, nMAE, coverage, width, change_corr, RMSE in units per scenario x node
  summary.json  primary endpoint (online level+flow long gaps, nRMSE) and secondaries

Cases: the same fixed validation cases as training/reporting (seed 123, 30 min windows every
5 min) plus ``block900_even`` / ``block900_noact``: the block900 cases of every other window with all 26
actuator channels hidden over the same 15 min (missing actuator information).
Time block of a case = hour of the validation period containing the gap centre.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import evaluate_sums
from swat_gapfill.gnn.masking import baseline_fill, eval_cases
from swat_gapfill.gnn.runs import RUNS, load_run, model_fill, run_uses_anchor
from swat_gapfill.gnn.stats import LONG, cell_metrics, endpoint, level_flow

OUT = RUNS / "eval_v3"
WINDOW, STRIDE, SEED = 1800, 300, 123
MAIN = ("point", "block60", "block300", "block900", "stage300", "stage900")


def v3_cases(plant):
    scored_idx = np.flatnonzero(plant.scored)
    stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    start, _ = plant.periods["val"]
    cases = eval_cases(
        plant.periods["val"], WINDOW, STRIDE, scored_idx, [1, 2, 3, 4, 5, 6], stage, seed=SEED
    )
    actuators = " ".join(map(str, np.flatnonzero(plant.actuator)))
    extra = cases[(cases.scenario == "block900") & (((cases.start - start) // STRIDE) % 2 == 0)]
    paired = extra.assign(scenario="block900_even")  # same cases, actuators visible
    extra = extra.assign(scenario="block900_noact", nodes=extra.nodes + " " + actuators)
    cases = pd.concat([cases, paired, extra], ignore_index=True)
    centre = np.where(
        cases.scenario == "point",
        cases.start + WINDOW // 2,
        cases.start + (cases.t0 + cases.t1) // 2,
    )
    return cases.assign(block=((centre - start) // 3600).astype(int))


def baseline(kind):
    def fill(features, states, values, visible):
        return baseline_fill(kind, values, visible), None

    return fill


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda")
    plant = load_plant()
    cases = v3_cases(plant)
    scale = dict(zip(plant.nodes, plant.scale))
    scored_names = [n for n, s in zip(plant.nodes, plant.scored) if s]
    primary_nodes = level_flow(scored_names)
    for run in args.runs:
        out = OUT / run.replace(":", "_")
        if (out / "summary.json").exists() and not args.force:
            print("skip (exists)", run, flush=True)
            continue
        began = time.time()
        if run.startswith("baseline:"):
            kind = run.split(":")[1]
            fill, offline, anchor, meta = baseline(kind), kind != "locf_causal", False, {}
            online = kind in ("locf_causal", "mean")
        else:
            model, config = load_run(run, plant, device)
            fill, online = model_fill(model), bool(config.get("online"))
            offline, anchor = not online, run_uses_anchor(config)
            meta = {"config": config}
        sums = evaluate_sums(
            fill,
            plant,
            cases,
            WINDOW,
            device,
            batch_size=args.batch,
            offline=offline,
            anchor=anchor,
        )
        out.mkdir(parents=True, exist_ok=True)
        sums.to_csv(out / "sums.csv.gz", index=False)
        cells = cell_metrics(sums, scale)
        cells.to_csv(out / "cells.csv", index=False)
        by_scenario = cells.groupby("scenario")[
            ["nrmse", "nmae", "coverage90", "change_corr"]
        ].mean()
        summary = {
            "run": run,
            "online": online,
            "primary_nrmse_levelflow_long": endpoint(sums, primary_nodes, LONG, "nrmse"),
            "primary_nmae_levelflow_long": endpoint(sums, primary_nodes, LONG, "nmae"),
            "levelflow_noact_nrmse": endpoint(sums, primary_nodes, ("block900_noact",), "nrmse"),
            "levelflow_block900_even_nrmse": endpoint(
                sums, primary_nodes, ("block900_even",), "nrmse"
            ),
            "overall_nrmse": float(
                by_scenario.loc[[s for s in by_scenario.index if s in MAIN], "nrmse"].mean()
            ),
            "overall_nmae": float(
                by_scenario.loc[[s for s in by_scenario.index if s in MAIN], "nmae"].mean()
            ),
            "by_scenario": by_scenario.round(5).to_dict(orient="index"),
            "primary_nodes": primary_nodes,
            "cases": int(len(cases)),
            "seconds": round(time.time() - began),
            **meta,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        print(
            run,
            {
                k: round(v, 4)
                for k, v in summary.items()
                if k.startswith(("primary", "overall", "levelflow")) and isinstance(v, float)
            },
            f"{summary['seconds']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
