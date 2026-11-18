"""Mean, carry-forward and linear-interpolation baselines on the validation cases."""

import json
from pathlib import Path

import numpy as np
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import baseline_fill, evaluate, summarize
from swat_gapfill.gnn.masking import eval_cases

ROOT = Path(__file__).resolve().parents[1]
WINDOW, STRIDE = 1800, 300


def main():
    device = torch.device("cuda")
    plant = load_plant()
    scored_idx = np.flatnonzero(plant.scored)
    channel_stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    stage_ids = sorted({int(s) for s in channel_stage if s > 0})
    cases = eval_cases(
        plant.periods["val"], WINDOW, STRIDE, scored_idx, stage_ids, channel_stage, seed=123
    )
    out = ROOT / "runs/baselines"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for kind in ("mean", "locf_causal", "locf", "linear"):

        def fill(features, states, values, visible, kind=kind):
            return baseline_fill(kind, values, visible), None

        table = evaluate(fill, plant, cases, WINDOW, device)
        table.to_csv(out / f"{kind}_val_metrics.csv", index=False)
        summary = summarize(table)
        summary.to_csv(out / f"{kind}_val_summary.csv")
        results[kind] = summary["mae"].round(4).to_dict()
        print(kind, json.dumps(results[kind]), flush=True)
    (out / "result.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
