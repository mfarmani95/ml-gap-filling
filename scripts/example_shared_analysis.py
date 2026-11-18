"""Minimal example: join shared model predictions to the recorded data, score and plot one gap.

  python scripts/example_shared_analysis.py [RUN]      (needs only numpy, pandas, matplotlib)
RUN defaults to v2-on-S2; any file name in Data/shared/predictions/ without .csv.gz works.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "Data/shared"


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "v2-on-S2"
    data = pd.read_csv(SHARED / "swat2015_normal_v1.csv.gz", index_col="row")
    channels = pd.read_csv(SHARED / "channels.csv", index_col="node")
    cases = pd.read_csv(SHARED / "prediction_cases.csv", index_col="case_id")
    pred = pd.read_csv(SHARED / f"predictions/{run}.csv.gz")

    # recorded value for every predicted (row, node)
    long = data[channels.index[:51]].stack().rename("recorded")
    long.index.names = ["row", "node"]
    pred = pred.join(long, on=["row", "node"])
    pred["error_norm"] = (pred.pred_mean - pred.recorded) / pred.node.map(channels.train_std)
    pred["scenario"] = pred.case_id.map(cases.scenario)

    # normalized RMSE per scenario and channel (macro over channels), as in the reports
    cell = pred.groupby(["scenario", "node"]).error_norm.apply(lambda e: np.sqrt(np.mean(e**2)))
    print(f"{run}: nRMSE macro over channels")
    print(cell.groupby("scenario").mean().round(3).to_string())
    print(cell.unstack("scenario").round(3).to_string())

    # one example: the first LIT301 single-sensor gap
    case_id = cases[(cases.scenario == "block900") & (cases.nodes == "LIT301")].index[0]
    c = cases.loc[case_id]
    window = data.loc[c.window_start_row : c.window_start_row + 1799, "LIT301"]
    p = pred[(pred.case_id == case_id) & (pred.node == "LIT301")]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(window.index - c.window_start_row, window, color="k", lw=1, label="recorded")
    ax.plot(p.row - c.window_start_row, p.pred_mean, lw=1.5, label=run)
    if p.pred_std.notna().any():
        ax.fill_between(
            p.row - c.window_start_row,
            p.pred_mean - 1.645 * p.pred_std,
            p.pred_mean + 1.645 * p.pred_std,
            alpha=0.2,
            label="90% interval",
        )
    ax.axvspan(c.gap_start_row - c.window_start_row, c.gap_stop_row - c.window_start_row, alpha=0.1)
    ax.set_xlabel("seconds in the 30 min window")
    ax.set_ylabel("LIT301")
    ax.legend()
    out = ROOT / f"example_{run}_LIT301.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
