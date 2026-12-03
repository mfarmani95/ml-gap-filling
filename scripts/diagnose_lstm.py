"""Is the LSTM overfitting, or just not better than interpolation anywhere?

Scores a trained run and its baseline (linear interpolation offline, carry-forward online) on
the SAME evaluation-style cases (the validation scenarios) drawn from two places:
  - the training period (data the model was fitted on)
  - the validation period (held out)
A ratio below 1 means the LSTM beats the baseline. Training ratio well below 1 but validation
ratio near 1 means overfitting; both near 1 means the model has not learned to beat the
baseline anywhere. No training happens here and the test period is never read.

  PYTHONPATH=src python scripts/diagnose_lstm.py lstm-joint-off-cpu
"""

import argparse

import numpy as np
import pandas as pd
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import baseline_fill, evaluate, summarize
from swat_gapfill.gnn.masking import eval_cases
from swat_gapfill.gnn.runs import load_run, run_uses_anchor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--stride", type=int, default=3600, help="larger = fewer cases = faster")
    p.add_argument("--window", type=int, default=1800)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    device = torch.device("cpu")
    plant = load_plant()
    model, config = load_run(args.run, plant, device)
    offline = not config.get("online", False)
    anchor = run_uses_anchor(config)
    kind = "linear" if offline else "locf_causal"

    def fill_model(features, states, values, visible):
        with torch.no_grad():
            mean, log_var = model(features, states)
        return mean.float(), torch.exp(0.5 * log_var.float())

    def fill_base(features, states, values, visible):
        return baseline_fill(kind, values, visible), None

    scored_idx = np.flatnonzero(plant.scored)
    channel_stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    stage_ids = sorted({int(s) for s in channel_stage if s > 0})
    frames = {}
    for period in ("train", "val"):
        cases = eval_cases(
            plant.periods[period],
            args.window,
            args.stride,
            scored_idx,
            stage_ids,
            channel_stage,
            seed=123,
        )
        print(f"{period}: {len(cases)} cases", flush=True)
        lstm = summarize(
            evaluate(
                fill_model,
                plant,
                cases,
                args.window,
                device,
                batch_size=args.batch,
                offline=offline,
                anchor=anchor,
            )
        )["mae"]
        base = summarize(
            evaluate(
                fill_base,
                plant,
                cases,
                args.window,
                device,
                batch_size=args.batch,
                offline=offline,
            )
        )["mae"]
        frames[period] = pd.DataFrame({"lstm": lstm, kind: base, "ratio": lstm / base})
    table = pd.concat(frames, axis=1)
    print(f"\nMAE by scenario; ratio = lstm / {kind} (below 1 = LSTM better)")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
