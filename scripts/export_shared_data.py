"""Export the data we used and key model outputs in analysis-friendly files (Data/shared/).

  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src .venv/bin/python scripts/export_shared_data.py data
  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src .venv/bin/python scripts/export_shared_data.py predictions RUN [RUN ...]

data:
  swat2015_normal_v1.csv.gz   the 2015 normal recording used by every model: one row per second,
                              timestamp, split period, 51 channels in engineering units
                              (actuators as state codes 0 = in transit, 1, 2)
  channels.csv                channel kind, stage, scored flag, training mean/std (the scaler)
  prediction_cases.csv        the validation gap cases that the prediction files cover
predictions/<RUN>.csv.gz      for every case: case_id, row, node, pred_mean, pred_std (engineering
                              units; pred_std empty for baselines). Join to the recording on `row`
                              to get the recorded value.

Cases: validation period, non-overlapping 30 min windows (every 6th window of the evaluation set,
seed 123), scenarios block900 (each scored sensor hidden 15 min) and stage900 (each stage hidden
15 min, sensors and actuators). Only hidden scored-sensor seconds are written.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import window_batch
from swat_gapfill.gnn.masking import baseline_fill, build_inputs, case_mask, eval_cases
from swat_gapfill.gnn.runs import load_run, run_uses_anchor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Data/shared"
SPLIT = ROOT / "Data/processed/swat_split_2015_v1/split_summary.json"
WINDOW, STRIDE, SEED, EVERY = 1800, 300, 123, 6
BATCH = 4  # small: runs alongside training jobs


def recording_start():
    import json

    split = json.loads(SPLIT.read_text())
    return pd.Timestamp(split["periods"][0]["start"]), split["periods"]


def cases_for(plant):
    scored_idx = np.flatnonzero(plant.scored)
    stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    start, _ = plant.periods["val"]
    cases = eval_cases(
        plant.periods["val"], WINDOW, STRIDE, scored_idx, [1, 2, 3, 4, 5, 6], stage, seed=SEED
    )
    keep = cases.scenario.isin(["block900", "stage900"]) & (
        ((cases.start - start) // STRIDE) % EVERY == 0
    )
    cases = cases[keep].reset_index(drop=True)
    cases.insert(0, "case_id", np.arange(len(cases)))
    return cases


def export_data(plant):
    OUT.mkdir(parents=True, exist_ok=True)
    t0, periods = recording_start()
    n = len(plant.values)
    period = np.full(n, "", dtype=object)
    for p in periods:
        period[p["row_start"] : p["row_stop"]] = p["name"]
    values = plant.values[:, :51].astype(np.float64).copy()
    sensor = plant.sensor[:51]
    values[:, sensor] = values[:, sensor] * plant.scale[:51][sensor] + plant.mean[:51][sensor]
    frame = pd.DataFrame(values, columns=plant.nodes[:51])
    for k, name in enumerate(plant.nodes[:51]):
        if plant.actuator[k]:
            frame[name] = frame[name].round().astype("int8")
        else:
            frame[name] = frame[name].round(6)
        frame.loc[~plant.present[:, k], name] = np.nan
    frame.insert(0, "period", period)
    frame.insert(0, "timestamp", (t0 + pd.to_timedelta(np.arange(n), unit="s")).astype(str))
    frame.insert(0, "row", np.arange(n))
    frame.to_csv(OUT / "swat2015_normal_v1.csv.gz", index=False, compression="gzip")
    pd.DataFrame(
        {
            "node": plant.nodes,
            "kind": plant.kinds,
            "stage": plant.stages,
            "scored": plant.scored,
            "train_mean": plant.mean,
            "train_std": plant.scale,
        }
    ).to_csv(OUT / "channels.csv", index=False)
    cases = cases_for(plant)
    named = cases.assign(
        nodes=[" ".join(plant.nodes[int(i)] for i in c.split()) for c in cases.nodes],
        window_start_row=cases.start,
        gap_start_row=cases.start + cases.t0,
        gap_stop_row=cases.start + cases.t1,
    )[["case_id", "scenario", "nodes", "window_start_row", "gap_start_row", "gap_stop_row"]]
    named.to_csv(OUT / "prediction_cases.csv", index=False)
    print("data:", n, "rows;", len(cases), "cases", flush=True)


def export_predictions(plant, runs, device):
    out = OUT / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    cases = cases_for(plant)
    actuator = torch.from_numpy(plant.actuator).to(device)
    scored = torch.from_numpy(plant.scored).to(device)
    for run in runs:
        if run.startswith("baseline:"):
            kind, model, offline, anchor = run.split(":")[1], None, None, False
        else:
            model, config = load_run(run, plant, device)
            offline, anchor = not config.get("online"), run_uses_anchor(config)
        parts = []
        for begin in range(0, len(cases), BATCH):
            part = cases.iloc[begin : begin + BATCH]
            values, present = window_batch(plant, part.start.to_numpy(), WINDOW, device)
            hidden = (
                torch.from_numpy(
                    np.stack(
                        [
                            case_mask(c, WINDOW, len(plant.nodes), plant.scored)
                            for c in part.itertuples()
                        ]
                    )
                ).to(device)
                & present
            )
            visible = present & ~hidden
            if model is None:
                mean, std = baseline_fill(kind, values * visible, visible), None
            else:
                features, states = build_inputs(
                    values, present, hidden, actuator, offline=offline, anchor=anchor
                )
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    m, log_var = model(features, states)
                mean, std = m.float(), torch.exp(0.5 * log_var.float())
            target = (hidden & scored).cpu().numpy()
            b, t, k = np.nonzero(target)
            mean = mean.cpu().numpy()[b, t, k]
            row = part.start.to_numpy()[b] + t
            scale, centre = plant.scale[k], plant.mean[k]
            frame = pd.DataFrame(
                {
                    "case_id": part.case_id.to_numpy()[b],
                    "row": row,
                    "node": np.asarray(plant.nodes)[k],
                    "pred_mean": np.round(mean * scale + centre, 6),
                }
            )
            frame["pred_std"] = (
                np.round(std.cpu().numpy()[b, t, k] * scale, 6) if std is not None else np.nan
            )
            parts.append(frame)
        table = pd.concat(parts, ignore_index=True)
        name = run.replace(":", "_")
        table.to_csv(out / f"{name}.csv.gz", index=False, compression="gzip")
        print(run, len(table), "rows", flush=True)


def main():
    plant = load_plant()
    if sys.argv[1] == "data":
        export_data(plant)
    elif sys.argv[1] == "predictions":
        export_predictions(plant, sys.argv[2:], torch.device("cuda"))
    else:
        raise SystemExit("usage: export_shared_data.py data | predictions RUN [RUN ...]")


if __name__ == "__main__":
    main()
