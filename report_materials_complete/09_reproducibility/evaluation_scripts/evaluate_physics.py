"""Physical-consistency evaluation on the validation cases (phase physics v1).

  CUDA_VISIBLE_DEVICES=7 PYTHONPATH=src .venv/bin/python scripts/evaluate_physics.py RUN [RUN ...]
  RUN may also be baseline:locf_causal (carry forward) or recorded (the observed data itself)

For every evaluation case (same cases as evaluate_v3: validation period, seed 123) the
reconstructed trajectory X* (observed where visible, model mean where hidden) is converted to
engineering units, and with the FIXED parameters in configs/physics_v1.json:

mass balance: every window of 60/300/900 s (stride H/4) that contains a hidden entry of the
  tank's channels (and, for T401, a visible MV302 throughout) gets the residual
  r = dL* - alpha * sum(g Qin* - Qout*) - b H (mm), also for the recorded data on the same
  window ("intrinsic" residual). Aggregated per scenario x tank x horizon x hour block.
actuator-flow: on hidden flow seconds where the governing actuators are visible over the
  response history: response error Q* - Qphys, reconstruction error Q* - Q, split into
  stable (>= 60 s after an actuator switch) and transition seconds; for every switch inside a
  hidden gap, the time to 50% of the step for the reconstruction vs the recorded flow.

Writes runs/eval_physics/<RUN>/{mass.csv.gz, actuator.csv, delays.csv, summary.json}.
The test period is never read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import window_batch
from swat_gapfill.gnn.masking import baseline_fill, build_inputs, case_mask
from swat_gapfill.gnn.physics import ON, PhysicsLoss, load_physics_config
from swat_gapfill.gnn.runs import RUNS, load_run

ROOT = Path(__file__).resolve().parents[1]
OUT = RUNS / "eval_physics"
CONFIG = ROOT / "configs/physics_v1.json"
WINDOW = 1800
SCENARIOS = ("block60", "block300", "block900", "stage300", "stage900", "block900_noact",
             "block900_even")  # fmt: skip


def cases(plant):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ev3", ROOT / "scripts/evaluate_v3.py")
    ev3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev3)
    c = ev3.v3_cases(plant)
    return c[c.scenario.isin(SCENARIOS)].reset_index(drop=True)


def predictor(run, plant, device):
    if run == "recorded":
        return lambda values, present, hidden: values, "recorded"
    if run.startswith("baseline:"):
        kind = run.split(":")[1]

        def fill(values, present, hidden):
            visible = present & ~hidden
            return baseline_fill(kind, values * visible, visible)

        return fill, run
    model, config = load_run(run, plant, device)
    actuator = torch.from_numpy(plant.actuator).to(device)
    offline, anchor = not config.get("online"), config.get("model", "v1") == "v2"

    def fill(values, present, hidden):
        f, s = build_inputs(values, present, hidden, actuator, offline=offline, anchor=anchor)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mean, _ = model(f, s)
        return mean.float()

    return fill, run


def t50(series, start, before, after):
    """Seconds after `start` until the series crosses halfway between before and after."""
    half = before + 0.5 * (after - before)
    seg = series[start:]
    hit = np.flatnonzero((seg - half) * np.sign(after - before) >= 0)
    return float(hit[0]) if len(hit) else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda")
    plant = load_plant()
    cfg = load_physics_config(CONFIG)
    phys = PhysicsLoss(plant.nodes, plant.mean, plant.scale, cfg, use_mass=True, use_act=True).to(
        device
    )
    cs = cases(plant)
    val_start = plant.periods["val"][0]
    for run in args.runs:
        out = OUT / run.replace(":", "_")
        if (out / "summary.json").exists() and not args.force:
            print("skip (exists)", run, flush=True)
            continue
        began = time.time()
        fill, _ = predictor(run, plant, device)
        mass_acc, act_acc, delay_rows = {}, {}, []
        for (scenario, block), group in cs.groupby(["scenario", "block"], sort=False):
            group = group.reset_index(drop=True)
            for begin in range(0, len(group), args.batch):
                part = group.iloc[begin : begin + args.batch]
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
                mean = fill(values, present, hidden)
                x_rec = phys.reconstruct(mean, values, visible)
                x_true = phys.reconstruct(values, values, visible | True)
                # mass balance: same windows for reconstruction and recorded data
                res_rec = {
                    (n, h): (z, v)
                    for n, h, z, v in phys.mass_residuals(x_rec, hidden, visible, values)
                }
                res_true = {
                    (n, h): z for n, h, z, _ in phys.mass_residuals(x_true, hidden, visible, values)
                }
                for (name, h), (z, valid) in res_rec.items():
                    if not valid.any():
                        continue
                    s = phys.tanks[[t["name"] for t in phys.tanks].index(name)]["horizons"][h]
                    r = (z[valid] * s).cpu().numpy()
                    r0 = (res_true[(name, h)][valid] * s).cpu().numpy()
                    acc = mass_acc.setdefault((scenario, block, name, h), [])
                    acc.append(np.stack([r, r0], 1))
                # actuator-flow
                for rel in phys.relations:
                    q_phys, defined = phys.actuator_prediction(values, visible, rel)
                    k = rel["flow"]
                    mask = hidden[..., k] & defined
                    if not mask.any():
                        continue
                    on = torch.stack([values[..., a] == ON for a in rel["actuators"]], -1).all(-1)
                    switch = torch.zeros_like(on)
                    switch[:, 1:] = on[:, 1:] != on[:, :-1]
                    idx = torch.arange(WINDOW, device=device)[None].expand_as(on)
                    last = torch.where(switch, idx, torch.full_like(idx, -(10**6))).cummax(1).values
                    transition = (idx - last) < 60
                    qr, qt = x_rec[..., k], x_true[..., k]
                    for label, sel in (
                        ("stable", mask & ~transition),
                        ("transition", mask & transition),
                    ):
                        if not sel.any():
                            continue
                        a = act_acc.setdefault((scenario, block, rel["name"], label), np.zeros(5))
                        e_resp = (qr - q_phys)[sel]
                        e_rec = (qr - qt)[sel]
                        e_true = (qt - q_phys)[sel]
                        a += [
                            float(sel.sum()),
                            float((e_resp**2).sum()),
                            float((e_rec**2).sum()),
                            float(e_rec.abs().sum()),
                            float((e_true**2).sum()),
                        ]
                    # response delays of switches inside hidden gaps
                    sw = (switch & mask).nonzero().cpu().numpy()
                    qr_np, qt_np = qr.cpu().numpy(), qt.cpu().numpy()
                    for b_i, t_i in sw:
                        if t_i < 30 or t_i + 120 > WINDOW or not mask[b_i, t_i : t_i + 120].all():
                            continue
                        before = qt_np[b_i, t_i - 10 : t_i].mean()
                        after = qt_np[b_i, t_i + 90 : t_i + 120].mean()
                        if abs(after - before) < 0.5 * abs(rel["q_on"] - rel["q_off"]):
                            continue
                        delay_rows.append(
                            {
                                "scenario": scenario,
                                "relation": rel["name"],
                                "direction": "on" if after > before else "off",
                                "t50_recorded": t50(qt_np[b_i], t_i, before, after),
                                "t50_reconstructed": t50(qr_np[b_i], t_i, before, after),
                            }
                        )
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for (scenario, block, name, h), parts in mass_acc.items():
            arr = np.concatenate(parts)
            r, r0 = arr[:, 0], arr[:, 1]
            rows.append(
                {
                    "scenario": scenario,
                    "block": int(block),
                    "tank": name,
                    "horizon_s": h,
                    "n": len(r),
                    "sum_abs": float(np.abs(r).sum()),
                    "sum_sq": float((r**2).sum()),
                    "sum": float(r.sum()),
                    "n_gt_3s": int(
                        (
                            np.abs(r)
                            > 3
                            * phys.tanks[[t["name"] for t in phys.tanks].index(name)]["horizons"][h]
                        ).sum()
                    ),
                    "p99_abs": float(np.percentile(np.abs(r), 99)),
                    "sum_abs_recorded": float(np.abs(r0).sum()),
                    "sum_sq_recorded": float((r0**2).sum()),
                }
            )
        mass = pd.DataFrame(rows)
        mass.to_csv(out / "mass.csv.gz", index=False)
        act = pd.DataFrame(
            [
                {
                    "scenario": s,
                    "block": int(b),
                    "relation": r,
                    "phase": lab,
                    "n": v[0],
                    "sum_sq_response": v[1],
                    "sum_sq_recon": v[2],
                    "sum_abs_recon": v[3],
                    "sum_sq_recorded_vs_physics": v[4],
                }  # fmt: skip
                for (s, b, r, lab), v in act_acc.items()
            ]
        )
        act.to_csv(out / "actuator.csv", index=False)
        delays = pd.DataFrame(delay_rows)
        delays.to_csv(out / "delays.csv", index=False)
        main_s = [s for s in SCENARIOS if s not in ("block900_noact", "block900_even")]
        m = (
            mass[mass.scenario.isin(main_s)]
            .groupby(["tank", "horizon_s"])[
                ["n", "sum_abs", "sum_sq", "sum", "sum_abs_recorded", "sum_sq_recorded"]
            ]
            .sum()
        )
        summary = {
            "run": run,
            "mass_mae_mm": float(m.sum_abs.sum() / m.n.sum()),
            "mass_rmse_mm": float(np.sqrt(m.sum_sq.sum() / m.n.sum())),
            "mass_bias_mm": float(m["sum"].sum() / m.n.sum()),
            "mass_mae_recorded_mm": float(m.sum_abs_recorded.sum() / m.n.sum()),
            "mass_by_tank_horizon": {
                f"{t}_{h}": {
                    "mae": r.sum_abs / r.n,
                    "rmse": float(np.sqrt(r.sum_sq / r.n)),
                    "bias": r["sum"] / r.n,
                    "mae_recorded": r.sum_abs_recorded / r.n,
                    "n": int(r.n),
                }
                for (t, h), r in m.iterrows()
            },  # fmt: skip
            "seconds": round(time.time() - began),
        }
        if len(act):
            a = (
                act[act.scenario.isin(main_s)]
                .groupby(["relation", "phase"])[["n", "sum_sq_response", "sum_sq_recon"]]
                .sum()
            )
            summary["actuator"] = {
                f"{r}_{ph}": {"response_rmse": float(np.sqrt(v.sum_sq_response / v.n)), "recon_rmse": float(np.sqrt(v.sum_sq_recon / v.n)), "n": int(v.n)}
                for (r, ph), v in a.iterrows()
            }  # fmt: skip
        if len(delays):
            d = delays.dropna()
            summary["delay_error_s"] = (
                (d.t50_reconstructed - d.t50_recorded).groupby(d.relation).agg(["mean", "median", "count"]).round(2).to_dict(orient="index")
            )  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            run,
            {k: round(v, 3) for k, v in summary.items() if isinstance(v, float)},
            f"{summary['seconds']}s",
            flush=True,
        )
        _ = val_start


if __name__ == "__main__":
    main()
