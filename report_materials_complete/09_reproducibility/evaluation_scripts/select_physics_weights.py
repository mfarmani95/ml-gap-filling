"""Choose the physics-loss weights from training-only pilot gradient diagnostics (fixed rule).

  PYTHONPATH=src .venv/bin/python scripts/select_physics_weights.py

Rule (stated before any full run): for each physics term, take the median per-step gradient
norm (w.r.t. all model parameters) of the unweighted term and of the supervised objective
L_base over pilot steps 1,000-3,000 (seed 0, tiny weights 0.001 so the terms are
differentiable but do not steer training). Set lambda = 0.5 * median(|grad L_base|) /
median(|grad L_term|), i.e. physics gradients about half the supervised gradient, rounded
DOWN to the grid {1, 3} x 10^k. lambda_mass comes from the S4 pilot and is used for both S4
and S2B (E1, E2, E4), so E1 vs E4 compares graphs under the same physics weight; the S2B pilot
is reported as a check. lambda_act comes from the S4 pilot (E2 only). Validation data are not
used.
Writes reports/swat/physics-phase-20261123/physics_weights.json.
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PILOTS = ROOT / "runs/pilots"
OUT = ROOT / "reports/swat/physics-phase-20261123/physics_weights.json"
RATIO = 0.5
STEPS = (1000, 3000)


def grad_norms(run):
    rows = []
    for line in (PILOTS / run / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "grad_norms" in r and STEPS[0] <= r["step"] <= STEPS[1]:
            rows.append(r["grad_norms"])
    return {k: float(np.median([r[k] for r in rows if k in r])) for k in ("base", "mass", "act")
            if any(k in r for r in rows)} | {"steps": len(rows)}  # fmt: skip


def round_down(x):
    k = math.floor(math.log10(x))
    for m in (3, 1):
        if m * 10**k <= x:
            return m * 10**k
    return 10**k


def main():
    s4 = grad_norms("grad-S4-massact")
    s2b = grad_norms("grad-S2B-mass")
    raw_mass = RATIO * s4["base"] / s4["mass"]
    raw_act = RATIO * s4["base"] / s4["act"]
    out = {
        "rule": "lambda = 0.5 * median|grad L_base| / median|grad L_term| over pilot steps "
        "1000-3000, rounded down to {1,3}x10^k; lambda_mass from S4 used for S4 and S2B",
        "pilot_S4": s4,
        "pilot_S2B": s2b,
        "lambda_mass_raw": raw_mass,
        "lambda_act_raw": raw_act,
        "lambda_mass": round_down(raw_mass),
        "lambda_act": round_down(raw_act),
        "S2B_check_lambda_mass_raw": RATIO * s2b["base"] / s2b["mass"],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
