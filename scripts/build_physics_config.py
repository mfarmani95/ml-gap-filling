"""Select physics constraints from the Phase A audit and freeze their parameters.

  PYTHONPATH=src .venv/bin/python scripts/build_physics_config.py

Reads reports/swat/physics-phase-20261123/feasibility/*.csv (training period only) and writes
  configs/physics_v1.json                                   (used by train_gnn --physics-config)
  reports/swat/physics-phase-20261123/physics_parameters.csv (parameters, units, validity)

Inclusion rules (fixed before any model training):
  tank balance, per horizon: shared-coefficient model CV R^2 >= 0.95, fold range of alpha
    within 5% of its mean, CV R^2 at least 0.5 above every null model, and the diagnostic
    separate in/out coefficients within 10% of each other.
  actuator-flow: first-order model CV R^2 >= 0.95, not worse than the static model, and the
    same delay and time constant selected in every fold.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "reports/swat/physics-phase-20261123"
FEAS = PHASE / "feasibility"
CONFIG = ROOT / "configs/physics_v1.json"
TANKS = {
    "T101": ("LIT101", "FIT101", "FIT201", None),
    "T301": ("LIT301", "FIT201", "FIT301", None),
    "T401": ("LIT401", "FIT301", "FIT401", "MV302"),
}
ACTUATORS = {  # relation in the audit -> (config name, governing actuators)
    "MV101->FIT101": ("MV101_FIT101", ["MV101"]),
    "AG_transfer->FIT201": ("transfer_FIT201", ["P101", "MV201"]),
    "P302->FIT301": ("P302_FIT301", ["P302"]),
    "AG_backwash->FIT601": ("backwash_FIT601", ["P602"]),
}
PERIOD = "2015 normal v1 training period, 2015-12-22 22:00 to 2015-12-26 10:00 (84 h)"


def main():
    fits = pd.read_csv(FEAS / "tank_fits.csv")
    act = pd.read_csv(FEAS / "actuator_model_cv.csv")
    rows, tanks, relations = [], [], []
    for tank, (level, qin, qout, gate) in TANKS.items():
        part = fits[fits.tank == tank]
        keep = {}
        for h in sorted(part.horizon_s.unique()):
            p = part[part.horizon_s == h].set_index("model")
            main = p.loc["shared_alpha+b"]
            nulls = p[p.index.str.startswith("null")].r2_cv.max()
            sep = p.loc["separate_alpha+b(diag)"]
            spread = (main.alpha_max - main.alpha_min) / main.alpha_mean
            in_out = abs(sep.alpha_out_mean - sep.alpha_mean) / sep.alpha_mean
            ok = (
                main.r2_cv >= 0.95
                and spread <= 0.05
                and main.r2_cv - nulls >= 0.5
                and in_out <= 0.10
            )
            rows.append(
                {
                    "constraint": f"mass_balance_{tank}",
                    "horizon_s": int(h),
                    "equation": f"d{level} = alpha*sum({qin}{'*[' + gate + ' open]' if gate else ''} - {qout}) + b*H",
                    "alpha_mm_per_m3h_s": main.alpha_mean,
                    "alpha_fold_range": f"{main.alpha_min:.5f}-{main.alpha_max:.5f}",
                    "implied_area_m2": 1000 / (3600 * main.alpha_mean),
                    "b_mm_per_s": main.b_mean_per_s,
                    "lag_s": int(main.lag_s),
                    "cv_r2": main.r2_cv,
                    "residual_rmse_mm": main.rmse,
                    "best_null_r2": nulls,
                    "alpha_in_vs_out_rel_diff": in_out,
                    "included": bool(ok),
                    "units": "level mm (assumed), flow m3/h (assumed); alpha fitted, not documented",
                    "validity": f"T401 inflow counted only while {gate} is open; {gate} must be visible"
                    if gate
                    else "all modes (no mode showed a material bias)",
                    "fitting_period": PERIOD,
                }
            )
            if ok:
                keep[int(h)] = main
        if keep:
            ref = keep[max(keep)]
            tanks.append(
                {
                    "tank": tank,
                    "level": level,
                    "inflow": qin,
                    "outflow": qout,
                    "gate": gate,
                    "lag_s": int(ref.lag_s),
                    "alpha": float(np.mean([m.alpha_mean for m in keep.values()])),
                    "b_per_s": float(np.mean([m.b_mean_per_s for m in keep.values()])),
                    "scale_mm": {str(h): float(m.rmse) for h, m in keep.items()},
                }
            )
    for r in act.itertuples():
        if r.relation not in ACTUATORS:
            continue
        name, actuators = ACTUATORS[r.relation]
        delays, taus = json.loads(r.delay_s_folds), json.loads(r.tau_s_folds)
        stable = len(set(delays)) == 1 and len(set(taus)) == 1
        ok = r.r2_first_order_cv >= 0.95 and r.r2_first_order_cv >= r.r2_static_cv and stable
        rows.append(
            {
                "constraint": f"actuator_flow_{name}",
                "horizon_s": np.nan,
                "equation": f"tau dQ/dt + Q = Qss({'&'.join(a + '=on' for a in actuators)} at t-d)",
                "q_on": r.q_on,
                "q_off": r.q_off,
                "delay_s": r.delay_s,
                "tau_s": r.tau_s,
                "cv_r2": r.r2_first_order_cv,
                "static_cv_r2": r.r2_static_cv,
                "residual_rmse_flow": r.rmse_first_order,
                "folds_agree": stable,
                "included": bool(ok),
                "units": "flow m3/h (assumed)",
                "validity": "governing actuators visible over the response history",
                "fitting_period": PERIOD,
            }
        )
        if ok:
            relations.append(
                {
                    "name": name,
                    "flow": r.flow,
                    "actuators": actuators,
                    "q_on": float(r.q_on),
                    "q_off": float(r.q_off),
                    "delay_s": int(r.delay_s),
                    "tau_s": float(r.tau_s),
                    "scale": float(r.rmse_first_order),
                }
            )
    pd.DataFrame(rows).to_csv(PHASE / "physics_parameters.csv", index=False)
    config = {
        "version": "physics_v1",
        "source": "scripts/physics_feasibility.py + scripts/build_physics_config.py",
        "fitting_period": PERIOD,
        "tanks": tanks,
        "actuator_flow": relations,
    }
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    print(pd.DataFrame(rows)[["constraint", "horizon_s", "cv_r2", "included"]].to_string())
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
