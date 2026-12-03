"""Re-score saved checkpoints on the validation cases (adds newer metrics, e.g. change_corr).

  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src .venv/bin/python scripts/reevaluate_runs.py RUN [RUN ...]
Writes runs/RUN/val_metrics.csv and val_summary.csv (overwrites; the checkpoint is unchanged).
"""

import sys

import numpy as np
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import evaluate, summarize
from swat_gapfill.gnn.masking import eval_cases
from swat_gapfill.gnn.runs import RUNS, load_run, model_fill, run_uses_anchor


def main():
    device = torch.device("cuda")
    plant = load_plant()
    scored_idx = np.flatnonzero(plant.scored)
    stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    for run in sys.argv[1:]:
        model, config = load_run(run, plant, device)
        cases = eval_cases(
            plant.periods["val"],
            config["window"],
            config["val_stride"],
            scored_idx,
            sorted({int(s) for s in stage if s > 0}),
            stage,
            seed=123,
        )
        table = evaluate(
            model_fill(model),
            plant,
            cases,
            config["window"],
            device,
            batch_size=16,
            offline=not config.get("online"),
            anchor=run_uses_anchor(config),
        )
        table.to_csv(RUNS / run / "val_metrics.csv", index=False)
        summary = summarize(table)
        summary.to_csv(RUNS / run / "val_summary.csv")
        print(run, summary.loc["overall"].round(4).to_dict(), flush=True)


if __name__ == "__main__":
    main()
