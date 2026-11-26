"""Representative reconstructions for E0-E4 on identical validation cases (seed 0 models).

  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src .venv/bin/python scripts/plot_physics_timeseries.py

Case selection (fixed rule, not chosen by eye): for each channel, among its validation
block900 cases (one 15 min single-sensor gap per 30 min window), rank by the E0 seed-0
error on the hidden interval and take the median case ("median difficulty") and the 90th
percentile case ("difficult"). Tank figure: the same rule on stage900 outages of stages 1, 3
and 4, showing the level with its inflow/outflow and the relevant actuators.
Writes reports/swat/physics-phase-20261123/figures/F4_tank_levels*.png and D6_*.png.
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import window_batch
from swat_gapfill.gnn.masking import build_inputs, case_mask
from swat_gapfill.gnn.runs import load_run

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/swat/physics-phase-20261123/figures"
RUNS = {"E0": "v2-on-S4", "E1": "p5-E1-S4-mass-s0", "E2": "p5-E2-S4-mass-act-s0",
        "E3": "v2-on-S2B", "E4": "p5-E4-S2B-mass-s0"}  # fmt: skip
COLOR = {"E0": ps.BLUE, "E1": ps.AQUA, "E2": ps.VIOLET, "E3": ps.ORANGE, "E4": ps.YELLOW}
CHANNELS = ["LIT101", "LIT301", "LIT401", "FIT101", "FIT201", "FIT301", "FIT401", "FIT601"]
TANKS = {1: ("LIT101", "FIT101", "FIT201", ["MV101", "P101"]),
         3: ("LIT301", "FIT201", "FIT301", ["P302", "MV302"]),
         4: ("LIT401", "FIT301", "FIT401", ["MV302"])}  # fmt: skip
WINDOW = 1800


def cases(plant):
    spec = importlib.util.spec_from_file_location("ev3", ROOT / "scripts/evaluate_v3.py")
    ev3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev3)
    return ev3.v3_cases(plant)


class Models:
    def __init__(self, plant, device):
        self.plant, self.device = plant, device
        self.actuator = torch.from_numpy(plant.actuator).to(device)
        self.models = {
            k: load_run(r, plant, device)
            for k, r in RUNS.items()
            if (ROOT / "runs" / r / "best.pt").exists()
        }

    def batch(self, part):
        values, present = window_batch(self.plant, part.start.to_numpy(), WINDOW, self.device)
        hidden = (
            torch.from_numpy(
                np.stack(
                    [
                        case_mask(c, WINDOW, len(self.plant.nodes), self.plant.scored)
                        for c in part.itertuples()
                    ]
                )
            ).to(self.device)
            & present
        )
        return values, present, hidden

    def predict(self, key, part):
        model, config = self.models[key]
        values, present, hidden = self.batch(part)
        f, s = build_inputs(values, present, hidden, self.actuator, offline=False, anchor=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mean, log_var = model(f, s)
        return values, hidden, mean.float(), torch.exp(0.5 * log_var.float())


def units(plant, k, x):
    return x * plant.scale[k] + plant.mean[k]


def pick(models, pool, node):
    """Median and 90th-percentile cases by E0 error on the hidden interval."""
    errs = []
    for b in range(0, len(pool), 16):
        part = pool.iloc[b : b + 16]
        values, hidden, mean, _ = models.predict("E0", part)
        m = hidden[..., node].float()
        errs += (((mean - values).abs()[..., node] * m).sum(1) / m.sum(1)).cpu().tolist()
    order = np.argsort(errs)
    return {
        "median difficulty": pool.iloc[[order[len(order) // 2]]],
        "difficult (90th pct)": pool.iloc[[order[int(0.9 * (len(order) - 1))]]],
    }


def panel(ax, models, case, node, band_key="E1"):
    plant = models.plant
    minutes = np.arange(WINDOW) / 60
    t0, t1 = int(case.t0.iloc[0]), int(case.t1.iloc[0])
    ax.axvspan(t0 / 60, t1 / 60, color=ps.LIGHT_GRAY, alpha=0.5, lw=0)
    truth = None
    for key in models.models:
        values, hidden, mean, std = models.predict(key, case)
        truth = units(plant, node, values[0, :, node].cpu().numpy())
        m = units(plant, node, mean[0, :, node].cpu().numpy())
        ax.plot(minutes[t0:t1], m[t0:t1], color=COLOR[key], lw=1.4, label=key)
        if key == band_key:
            s = std[0, :, node].cpu().numpy() * plant.scale[node]
            ax.fill_between(
                minutes[t0:t1],
                (m - 1.645 * s)[t0:t1],
                (m + 1.645 * s)[t0:t1],
                color=COLOR[key],
                alpha=0.15,
                lw=0,
            )
    ax.plot(minutes, truth, color=ps.INK, lw=1.0, label="recorded")


def main():
    ps.apply()
    device = torch.device("cuda")
    plant = load_plant()
    cs = cases(plant)
    models = Models(plant, device)
    # D6: channels, single-sensor 15 min gaps
    for kind in ("median difficulty", "difficult (90th pct)"):
        fig, axes = plt.subplots(4, 2, figsize=(15, 13))
        for ax, name in zip(axes.flat, CHANNELS):
            node = plant.nodes.index(name)
            pool = cs[(cs.scenario == "block900") & (cs.nodes == str(node))]
            case = pick(models, pool, node)[kind]
            panel(ax, models, case, node)
            ax.set_title(f"{name}, one sensor hidden 15 min ({kind})", fontsize=10)
        axes[0, 0].legend(ncol=6, fontsize=7, loc="upper left")
        for ax in axes[-1]:
            ax.set_xlabel("minutes in the 30 min window")
        ps.caption(fig, "Same validation cases for every model (seed 0); gray = hidden; shaded = E1 90% interval. "
                   "Cases chosen by rank of the E0 error (median or 90th percentile), not by appearance.", y=0.0)  # fmt: skip
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        ps.save(fig, OUT, "D6_channels_" + ("median" if kind.startswith("median") else "difficult"))
    # F4: tanks under whole-stage outages, with inflow/outflow and actuators
    for kind in ("median difficulty", "difficult (90th pct)"):
        fig, axes = plt.subplots(
            4, 3, figsize=(16, 11), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1, 0.6]}
        )
        for j, (stage, (lvl, qin, qout, acts)) in enumerate(TANKS.items()):
            node = plant.nodes.index(lvl)
            members = [k for k in range(51) if plant.stages[k] == stage]
            pool = cs[
                (cs.scenario == "stage900") & (cs.nodes.str.split().str[0] == str(members[0]))
            ]
            case = pick(models, pool, node)[kind]
            panel(axes[0, j], models, case, node)
            axes[0, j].set_title(f"{lvl}: stage {stage} hidden 15 min ({kind})", fontsize=10)
            for i, q in ((1, qin), (2, qout)):
                k = plant.nodes.index(q)
                if plant.stages[k] == stage:
                    panel(axes[i, j], models, case, k)
                else:
                    values, _, _ = models.batch(case)
                    axes[i, j].plot(
                        np.arange(WINDOW) / 60,
                        units(plant, k, values[0, :, k].cpu().numpy()),
                        color=ps.INK,
                        lw=1,
                    )
                    axes[i, j].axvspan(
                        case.t0.iloc[0] / 60,
                        case.t1.iloc[0] / 60,
                        color=ps.LIGHT_GRAY,
                        alpha=0.3,
                        lw=0,
                    )
                axes[i, j].set_title(
                    f"{q} ({'inflow' if i == 1 else 'outflow'}; {'hidden' if plant.stages[k] == stage else 'visible'})",
                    fontsize=9,
                )
            values, _, _ = models.batch(case)
            for n_i, a in enumerate(acts):
                k = plant.nodes.index(a)
                axes[3, j].step(
                    np.arange(WINDOW) / 60,
                    n_i * 3 + values[0, :, k].cpu().numpy(),
                    where="post",
                    color=ps.INK2,
                    lw=1,
                )
                axes[3, j].text(0, n_i * 3 + 1.5, a, fontsize=7)
            axes[3, j].set_yticks([])
            axes[3, j].set_xlabel("minutes")
        axes[0, 0].legend(ncol=6, fontsize=7, loc="upper left")
        ps.caption(fig, "Tank level (top), inflow and outflow (middle), actuator states (bottom; hidden in the outage, "
                   "shown as recorded). Seed-0 models; same cases for all models.", y=0.0)  # fmt: skip
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        ps.save(
            fig, OUT, "F4_tank_levels_" + ("median" if kind.startswith("median") else "difficult")
        )


if __name__ == "__main__":
    main()
