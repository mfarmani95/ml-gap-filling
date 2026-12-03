"""Predicted vs recorded time series for single-sensor gaps and whole-stage outages.

Uses the validation period by default. The test period is reserved until the design is
frozen; ``--period test`` additionally requires ``--allow-test``.
Example selection rule (no cherry-picking): per sensor (or stage), the 15 min case whose
S2 error is the median over all such cases in the period.

  CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venv/bin/python scripts/plot_predictions.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import baseline_fill, window_batch
from swat_gapfill.gnn.masking import build_inputs, case_mask, eval_cases
from swat_gapfill.gnn.runs import load_run, run_uses_anchor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/swat/gnn-results/figures"
RECORDING_START = pd.Timestamp("2015-12-22 16:30:00")
WINDOW = 1800
SENSORS = [
    "LIT101",
    "FIT201",
    "LIT301",
    "DPIT301",
    "LIT401",
    "FIT501",
    "PIT501",
    "AIT503",
    "FIT601",
]
STAGES = [1, 3, 4, 5]
ROUNDS = {  # the last run picks the median case and draws the interval
    1: (
        [("on-S0-seed0", "S0"), ("on-S1-full-seed0", "S1-full"), ("on-S2-seed0", "S2")],
        [("S0-seed0", "S0"), ("S1-full-seed0", "S1-full"), ("S2-seed0", "S2")],
        "",
    ),
    2: (
        [
            ("on-S2-seed0", "S2-first"),
            ("v2-on-S0", "S0"),
            ("v2-on-S1-full", "S1-full"),
            ("v2-on-S2", "S2"),
        ],
        [
            ("S2-seed0", "S2-first"),
            ("v2-off-S0", "S0"),
            ("v2-off-S1-full", "S1-full"),
            ("v2-off-S2", "S2"),
        ],
        "_v2",
    ),
}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--period", default="val", choices=["val", "test"])
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--round", type=int, default=2, choices=[1, 2])
    return p.parse_args()


class Predictor:
    def __init__(self, plant, device):
        self.plant, self.device = plant, device
        self.actuator = torch.from_numpy(plant.actuator).to(device)
        self.models = {}

    def model(self, run):
        if run not in self.models:
            self.models[run] = load_run(run, self.plant, self.device)
        return self.models[run]

    def batch(self, cases):
        values, present = window_batch(self.plant, cases.start.to_numpy(), WINDOW, self.device)
        hidden = (
            torch.from_numpy(
                np.stack(
                    [
                        case_mask(c, WINDOW, len(self.plant.nodes), self.plant.scored)
                        for c in cases.itertuples()
                    ]
                )
            ).to(self.device)
            & present
        )
        return values, present, hidden

    def predict(self, run, cases):
        model, config = self.model(run)
        values, present, hidden = self.batch(cases)
        offline = not config.get("online")
        features, states = build_inputs(
            values,
            present,
            hidden,
            self.actuator,
            offline=offline,
            anchor=run_uses_anchor(config),
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mean, log_var = model(features, states)
        return values, hidden, mean.float(), torch.exp(0.5 * log_var.float())

    def baseline(self, kind, cases):
        values, present, hidden = self.batch(cases)
        visible = present & ~hidden
        return baseline_fill(kind, values * visible, visible)


def median_case(predictor, cases, run, nodes):
    """Case whose mean absolute error (run, on hidden entries of ``nodes``) is the median."""
    errors = []
    for begin in range(0, len(cases), 32):
        part = cases.iloc[begin : begin + 32]
        values, hidden, mean, _ = predictor.predict(run, part)
        mask = hidden[..., nodes].float()
        err = ((mean - values).abs()[..., nodes] * mask).sum((1, 2)) / mask.sum((1, 2))
        errors += err.cpu().tolist()
    errors = np.array(errors)
    return cases.iloc[[int(np.argsort(errors)[len(errors) // 2])]]


def to_units(plant, node, x):
    return x * plant.scale[node] + plant.mean[node]


def draw_panel(ax, plant, node, case, truth, series, band, title=None):
    minutes = np.arange(WINDOW) / 60
    ax.axvspan(case.t0.iloc[0] / 60, case.t1.iloc[0] / 60, color=ps.LIGHT_GRAY, alpha=0.5, lw=0)
    gap = slice(case.t0.iloc[0], case.t1.iloc[0])
    if band is not None:  # interval only where the model fills a gap
        low, high = band
        ax.fill_between(
            minutes[gap],
            to_units(plant, node, low)[gap],
            to_units(plant, node, high)[gap],
            color=ps.BLUE,
            alpha=0.15,
            lw=0,
        )
    ax.plot(minutes, to_units(plant, node, truth), color=ps.INK, lw=1.4, label="recorded")
    for name, (values, color) in series.items():
        ax.plot(minutes[gap], to_units(plant, node, values)[gap], color=color, lw=1.6, label=name)
    ax.set_title(title or plant.nodes[node], fontsize=10)


def time_label(case):
    start = RECORDING_START + pd.Timedelta(seconds=int(case.start.iloc[0]))
    return start.strftime("%d %b %H:%M")


def series_for(predictor, runs, baseline_kind, case, node):
    series = {}
    values, hidden, mean_s2, std_s2 = predictor.predict(runs[-1][0], case)
    truth = values[0, :, node].cpu().numpy()
    base = predictor.baseline(baseline_kind, case)[0, :, node].cpu().numpy()
    base_name = "carry forward" if baseline_kind == "locf_causal" else "linear interpolation"
    series[base_name] = (base, ps.GRAY)
    for run, key in runs:
        _, _, mean, _ = predictor.predict(run, case)
        series[ps.RUN_STYLE[key][1]] = (mean[0, :, node].cpu().numpy(), ps.RUN_STYLE[key][0])
    m, s = mean_s2[0, :, node].cpu().numpy(), std_s2[0, :, node].cpu().numpy()
    return truth, series, (m - 1.645 * s, m + 1.645 * s)


def fig_single_sensor(predictor, cases, runs, baseline_kind, mode, period, tag=""):
    plant = predictor.plant
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5))
    for ax, name in zip(axes.flat, SENSORS):
        node = plant.nodes.index(name)
        pool = cases[(cases.scenario == "block900") & (cases.nodes == str(node))]
        case = median_case(predictor, pool, runs[-1][0], [node])
        truth, series, band = series_for(predictor, runs, baseline_kind, case, node)
        draw_panel(
            ax, plant, node, case, truth, series, band, f"{name} — window from {time_label(case)}"
        )
    for ax in axes[-1]:
        ax.set_xlabel("minutes in the 30 min window")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=ps.BLUE, alpha=0.15))
    labels.append("S2 90% interval")
    handles.append(plt.Rectangle((0, 0), 1, 1, color=ps.LIGHT_GRAY, alpha=0.5))
    labels.append("hidden 15 min gap")
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        f"{mode.capitalize()} gap filling, one sensor hidden for 15 min ({period} period)",
        fontsize=13,
        weight="bold",
    )
    ps.caption(
        fig,
        "Engineering units of the recording. Each panel is the median-error case for "
        "that sensor under S2 (not the best case). "
        + (
            "Online: only data up to each second is used. "
            if mode == "online"
            else "Offline: data after the gap is also used. "
        )
        + "Single seed per model.",
        y=-0.06,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    ps.save(fig, OUT, f"p_{mode}_single_sensor_{period}{tag}")


def fig_stage_outages(predictor, cases, runs, baseline_kind, mode, period, tag=""):
    plant = predictor.plant
    for stage in STAGES:
        members = [k for k in range(51) if plant.stages[k] == stage]
        sensors = [k for k in members if plant.scored[k]]
        actuators = [k for k in members if plant.actuator[k]]
        pool = cases[
            (cases.scenario == "stage900") & (cases.nodes.str.split().str[0] == str(members[0]))
        ]
        case = median_case(predictor, pool, runs[-1][0], sensors)
        rows = len(sensors) + 1
        fig, axes = plt.subplots(
            rows,
            1,
            figsize=(11, 2.1 * rows),
            sharex=True,
            gridspec_kw={"height_ratios": [1] * len(sensors) + [0.7]},
        )
        for ax, node in zip(axes, sensors):
            truth, series, band = series_for(predictor, runs, baseline_kind, case, node)
            draw_panel(ax, plant, node, case, truth, series, band)
        values, _, _ = predictor.batch(case)
        minutes = np.arange(WINDOW) / 60
        ax = axes[-1]
        for k, node in enumerate(actuators):
            state = values[0, :, node].cpu().numpy()
            ax.step(minutes, k * 3 + state, where="post", color=ps.INK2, lw=1)
            ax.text(
                -0.3,
                k * 3 + float(state.mean()),
                plant.nodes[node],
                ha="right",
                va="center",
                fontsize=7,
            )
        ax.axvspan(case.t0.iloc[0] / 60, case.t1.iloc[0] / 60, color=ps.LIGHT_GRAY, alpha=0.5, lw=0)
        ax.set_yticks([])
        ax.set_title(
            "actuator states (also hidden during the outage; shown as recorded)", fontsize=9
        )
        ax.set_xlabel("minutes in the 30 min window")
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(handles, labels, loc="upper left", ncol=5, fontsize=7)
        fig.suptitle(
            f"{mode.capitalize()}: whole stage {stage} hidden for 15 min "
            f"(window from {time_label(case)}, {period})",
            fontsize=12,
            weight="bold",
        )
        ps.caption(
            fig,
            "Median-error stage outage for S2. Gray band = hidden; blue band = S2 90% "
            "interval. Every sensor and actuator of the stage is hidden together, so "
            "only other stages can inform the reconstruction.",
            y=0.0,
        )
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        ps.save(fig, OUT, f"p_{mode}_stage{stage}_outage_{period}{tag}")


def main():
    args = parse()
    if args.period == "test" and not args.allow_test:
        raise SystemExit(
            "The test period is reserved until the design is frozen; "
            "pass --allow-test deliberately."
        )
    ps.apply()
    device = torch.device("cuda")
    plant = load_plant()
    scored_idx = np.flatnonzero(plant.scored)
    stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    seed = 123 if args.period == "val" else 456
    cases = eval_cases(
        plant.periods[args.period], WINDOW, 300, scored_idx, [1, 2, 3, 4, 5, 6], stage, seed=seed
    )
    predictor = Predictor(plant, device)
    online, offline, tag = ROUNDS[args.round]
    fig_single_sensor(predictor, cases, online, "locf_causal", "online", args.period, tag)
    fig_stage_outages(predictor, cases, online, "locf_causal", "online", args.period, tag)
    fig_single_sensor(predictor, cases, offline, "linear", "offline", args.period, tag)


if __name__ == "__main__":
    main()
