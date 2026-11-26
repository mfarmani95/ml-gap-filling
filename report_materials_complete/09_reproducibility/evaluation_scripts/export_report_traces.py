"""Export reconstruction traces for the report's example figures (validation period only).

  CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venv/bin/python scripts/export_report_traces.py OUTDIR

Cases follow the fixed rule of scripts/plot_physics_timeseries.py: for each channel the median
and 90th-percentile block900 case ranked by the E0 (S4, seed 0) error, and for the tanks
LIT101/LIT301/LIT401 the same rule on stage900 outages of stages 1/3/4. Every model is run on
exactly the same cases. Writes OUTDIR/traces.csv.gz (one row per case x second x channel x
model, with the recorded value, hidden flag, predicted mean and std in engineering units),
OUTDIR/trace_cases.csv and OUTDIR/trace_actuators.csv.gz (actuator states of tank cases).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.runs import load_run

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pts", ROOT / "scripts/plot_physics_timeseries.py")
pts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pts)

MODELS = {  # label -> run folder (seed 0 unless stated)
    "S4 (E0)": "v2-on-S4",
    "S4+mass (E1)": "p5-E1-S4-mass-s0",
    "S4+mass+act (E2)": "p5-E2-S4-mass-act-s0",
    "S2B (E3)": "v2-on-S2B",
    "S2B+mass (E4)": "p5-E4-S2B-mass-s0",
    "S0": "v2-on-S0",
    "S2": "v2-on-S2",
    "S5": "v2-on-S5",
    "S1-full": "v2-on-S1-full",
}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    plant = load_plant()
    cs = pts.cases(plant)
    selector = pts.Models(plant, device)  # loads E0..E4 seed-0 models; E0 ranks the cases
    models = {k: load_run(r, plant, device) for k, r in MODELS.items()}
    actuator = torch.from_numpy(plant.actuator).to(device)
    t0 = pd.Timestamp("2015-12-22 16:30:00")
    chosen = []
    for name in pts.CHANNELS:
        node = plant.nodes.index(name)
        pool = cs[(cs.scenario == "block900") & (cs.nodes == str(node))]
        for kind, case in pts.pick(selector, pool, node).items():
            chosen.append((f"{name}|block900|{kind}", case, [name]))
    for stage, (lvl, qin, qout, acts) in pts.TANKS.items():
        node = plant.nodes.index(lvl)
        members = [k for k in range(51) if plant.stages[k] == stage]
        pool = cs[(cs.scenario == "stage900") & (cs.nodes.str.split().str[0] == str(members[0]))]
        for kind, case in pts.pick(selector, pool, node).items():
            chosen.append((f"{lvl}|stage{stage}_900|{kind}", case, [lvl, qin, qout]))
    rows, case_rows, act_rows = [], [], []
    for cid, (label, case, channels) in enumerate(chosen):
        values, present, hidden = selector.batch(case)
        start = int(case.start.iloc[0])
        stamps = (t0 + pd.to_timedelta(start + np.arange(pts.WINDOW), unit="s")).astype(str)
        case_rows.append({"case_id": cid, "label": label, "scenario": case.scenario.iloc[0],
                          "window_start_row": start, "gap_start_s": int(case.t0.iloc[0]),
                          "gap_stop_s": int(case.t1.iloc[0]), "window_start_time": stamps[0],
                          "channels": " ".join(channels)})  # fmt: skip
        preds = {}
        for key, (model, config) in models.items():
            from swat_gapfill.gnn.masking import build_inputs

            f, s = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                mean, log_var = model(f, s)
            preds[key] = (
                mean.float()[0].cpu().numpy(),
                torch.exp(0.5 * log_var.float())[0].cpu().numpy(),
            )
        for ch in channels:
            k = plant.nodes.index(ch)
            truth = values[0, :, k].cpu().numpy() * plant.scale[k] + plant.mean[k]
            hid = hidden[0, :, k].cpu().numpy()
            for key, (m, sd) in preds.items():
                rows.append(pd.DataFrame({"case_id": cid, "channel": ch, "model": key, "run": MODELS[key],
                                          "t_s": np.arange(pts.WINDOW), "timestamp": stamps, "hidden": hid,
                                          "recorded": np.round(truth, 5),
                                          "pred_mean": np.round(m[:, k] * plant.scale[k] + plant.mean[k], 5),
                                          "pred_std": np.round(sd[:, k] * plant.scale[k], 5)}))  # fmt: skip
        if case.scenario.iloc[0] == "stage900":
            for a in pts.TANKS[int(label.split("stage")[1][0])][3]:
                k = plant.nodes.index(a)
                act_rows.append(pd.DataFrame({"case_id": cid, "actuator": a, "t_s": np.arange(pts.WINDOW),
                                              "state": values[0, :, k].cpu().numpy().astype(int),
                                              "hidden": hidden[0, :, k].cpu().numpy()}))  # fmt: skip
        print(label, flush=True)
    pd.concat(rows).to_csv(out / "traces.csv.gz", index=False, compression="gzip")
    pd.DataFrame(case_rows).to_csv(out / "trace_cases.csv", index=False)
    pd.concat(act_rows).to_csv(out / "trace_actuators.csv.gz", index=False, compression="gzip")


if __name__ == "__main__":
    main()
