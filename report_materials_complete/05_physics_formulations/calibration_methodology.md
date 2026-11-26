# Calibration methodology

## 1. Data and principle

- **Training period only:** the 84 h of the 2015 normal-v1 recording. No validation, test, 2020, 2023 or attack data was read.
- **Units:** levels in mm and flows in m³/h are **assumed** from the commonly listed SWaT units. They are not documented in our sources, and no tank dimensions are documented either. α is therefore an *effective* conversion coefficient. Its implied areas of 1.39–1.48 m² are plausible but unverified.
- **Fixed before training.** Coefficients were fitted once, frozen into `configs/physics_v1.json` (sha1 `aa8b659a…`), and never changed during GNN training. They are registered as buffers, not parameters.

## 2. Tank balances (`scripts/physics_feasibility.py`)

- **Windows:** every 60 s, for H = 60, 300 and 900 s; about 5,000 per horizon.
- **Models, fitted with a robust Huber estimator and α ≥ 0:**
  - persistence (ΔL = 0);
  - shared α;
  - shared α + b;
  - separate α_in and α_out + b (a diagnostic only).
- **Cross-validation:** leave one block out over six contiguous 14 h blocks. No window crosses a block boundary.
- **Null tests:**
  - flows circularly shifted by ≥ 3 h (5 draws);
  - another tank's flows.
- **Lag scan:** −60 to +120 s in 5 s steps, at 300 s. The CV-best lag is used: 5, 10 and 20 s.
- **Mode diagnostics:** windows classified by actuator state (inflow on/off, outflow on/off, backwash, valve transit).
- **Structural checks:** the T401 gating by MV302; the ungated balance is reported for transparency.

## 3. Actuator responses

- **Analysis:** event-aligned step responses (−60 … +600 s; for the 31 s backwash pulses, −20 … +80 s).
- **Model:** a first-order model with delay, fitted by grid search (d 0–60 s, τ 1–90 s) on training folds and scored on the held-out fold.
- **Comparison:** against a static model and the mean.

## 4. Pre-stated inclusion rules (`scripts/build_physics_config.py`)

- **Tank balance, per horizon, all required:**
  - CV R² ≥ 0.95;
  - α fold range ≤ 5%;
  - CV R² at least 0.5 above every null;
  - |α_in − α_out| / α ≤ 10%.
- **Actuator–flow, all required:**
  - first-order CV R² ≥ 0.95;
  - at least as good as the static model;
  - the same d and τ in every fold.

**Outcome:** all 9 tank-horizon constraints and all 4 actuator relations were included (`physics_parameters.csv`, column `included`).

## 5. Loss weights (`scripts/select_physics_weights.py`, `physics_weights.json`)

The rule was fixed before any full run:

$$\lambda = 0.5\cdot\frac{\operatorname{median}\,\lVert\nabla\mathcal L_{\text{base}}\rVert}{\operatorname{median}\,\lVert\nabla\mathcal L_{\text{term}}\rVert}$$

- **The medians:** of per-step gradient norms over steps 1,000–3,000 of a training-only pilot. The pilot uses seed 0 and tiny weights of 0.001, so the terms are differentiable without steering training. Validation was not used.
- **Rounding:** down to {1, 3} × 10^k.

| Pilot | ‖∇L_base‖ | ‖∇L_mass‖ | ‖∇L_act‖ | Raw λ_mass | Raw λ_act |
|---|---|---|---|---|---|
| S4 | 0.212 | 27.1 | 46.1 | 0.0039 → **0.003** | 0.0023 → **0.001** |
| S2B (check) | 0.215 | 34.4 | 40.8 | 0.0031 (→ 0.003) | — |

- λ_mass = 0.003 is used for **both** S4 and S2B, so the S4 + mass vs S2B + mass comparison has matched physics.
- The weights are the same for all five seeds.
- Pilot logs are in `../09_reproducibility/run_manifests/pilots/`.

## 6. Reuse check

The phase 3 runs v2-on-S4 and v2-on-S2B were reused as seed 0 of the no-physics scenarios. The new code reproduced their first 200 training steps (identical windows and masks) to about 1e-5 relative, with identical graph hashes (`run_manifests/pilots/reuse-check-*`).
