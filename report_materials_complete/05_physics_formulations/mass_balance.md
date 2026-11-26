# Tank mass balance

## Equation (as implemented)

For tank T, a window start t and a horizon H (with 1 s steps):

$$
\Delta L_T(t,H)=L_T(t+H)-L_T(t)\;\approx\;\alpha_T\sum_{\tau=t-d_T}^{t+H-1-d_T}\big[g_T(\tau)\,Q^{\text{in}}_T(\tau)-Q^{\text{out}}_T(\tau)\big]+b_T\,H
$$

$$
r_T(t,H)=\Delta L^*_T(t,H)-\alpha_T\sum\big[g_TQ^{\text{in}*}_T-Q^{\text{out}*}_T\big]-b_TH,\qquad
z=r/s_{T,H},\qquad
\mathcal L_{\text{mass}}=\operatorname{mean}_{(T,H)}\ \operatorname{mean}_{\text{valid }t}\ \mathrm{Huber}_{\delta=1}(z)
$$

Starred quantities come from the reconstructed trajectory X*, in engineering units after undoing the training scaler.

## Parameters (fixed; `fitted_parameters/physics_v1.json`)

| Tank | Level L | Inflow Qin | Outflow Qout | Gate g | Lag d | α (mm per m³/h·s) | Implied area | b (mm/s) | s at 60 / 300 / 900 s (mm) |
|---|---|---|---|---|---|---|---|---|---|
| T101 | LIT101 | FIT101 | FIT201 | 1 | 5 s | 0.19571 | 1.42 m² | −0.00240 | 1.77 / 2.09 / 2.12 |
| T301 | LIT301 | FIT201 | FIT301 | 1 | 10 s | 0.19943 | 1.39 m² | +0.00225 | 1.37 / 1.62 / 1.85 |
| T401 | LIT401 | FIT301 | FIT401 | MV302 open (code 2) | 20 s | 0.18809 | 1.48 m² | −0.01435 | 1.22 / 1.35 / 1.57 |

- **α** is the mean of the per-horizon fits.
- **Implied area** = 1000 / (3600·α), and assumes mm and m³/h.
- **s** is the held-out residual RMSE of the recorded data.

## Validity and skipping rules

- **Horizons and stride:** 60, 300 and 900 s, with window starts every H/4 seconds.
- **Which windows count:** only windows that contain at least one **hidden** entry of the tank's level, inflow or outflow. The others have no gradient anyway.
- **T401:** the window counts only if **MV302 is visible over the whole flow interval**, because the gate needs the observed valve state. During a stage 3 outage, which hides MV302, the T401 term is skipped.
- **Weighting:** each (tank, horizon) pair gets equal weight in the mean, so the many overlapping windows of one pair cannot dominate. Per-pair values are logged as `parts` in `log.jsonl`.
- **Modes:** no operating-mode exclusion was necessary, because every mode had a residual RMSE of 0.9–2.8 mm.

## Why the MV302 gate (T401)

The equation as documented, FIT301 in and FIT401 out, leaves a 300 s residual of 6.3 mm, with a 99th percentile of 22 mm.

MV302 closes about every 30 min while P302 keeps running. FIT301 then still reads about 2.2 m³/h, but the water goes to drain rather than into T401 (4,797 s of the training period).

Counting FIT301 as T401 inflow only while MV302 is open reduces the residual to 1.35 mm (99th percentile 3.6 mm). This gate is **inferred from the data**; the documents do not state it.

## Evidence (training period, six 14 h blocks, held-out)

| Tank | R² at 60 / 300 / 900 s | α fold range | Separate α_in vs α_out | Best null R² |
|---|---|---|---|---|
| T101 | 0.987 / 0.9992 / 0.9998 | ≤ ±0.04% | 0.1951 vs 0.1963 | ≤ 0.01 |
| T301 | 0.983 / 0.9988 / 0.9997 | ≤ ±0.05% | 0.1996 vs 0.1991 | ≤ 0 |
| T401 | 0.984 / 0.9990 / 0.9997 | ≤ ±0.07% | 0.1883 vs 0.2013 (weakly identified: FIT401 is nearly constant) | 0.18–0.45 |

- **The nulls:** flows circularly shifted by ≥ 3 h, and another tank's flows.
- **Persistence (ΔL = 0)** has a residual RMSE of 42–73 mm at 300 s.
- **Sources:** `feasibility_results/tank_fits.csv`, `tank_lag_scan.csv`, `tank_modes.csv`.
- **Figures:** `../08_figures/physics_figures/F01_tank_balance_diagnostics` and `feasibility/f1–f5`.

## Unresolved terms

b_T is one constant per tank. Expressed as a flow (b/α) it is:

| Tank | b/α (m³/h) | Share of throughput |
|---|---|---|
| T101 | −0.012 | < 0.5% |
| T301 | +0.011 | < 0.5% |
| T401 | −0.076 | ≈ 4.5% of FIT401 |

The T401 term may be an unmeasured draw or a FIT401 calibration offset; the data cannot tell. It is fixed, so it cannot absorb arbitrary errors.

## Implementation references

- `physics_loss_implementation_physics.py` → `PhysicsLoss.mass_residuals`, `mass_loss`.
- Tests in `tests/test_physics.py`:
  - zero residual for consistent synthetic tanks (with and without lag);
  - the expected penalty for a controlled violation;
  - inflow/outflow signs;
  - visible entries taken from observations;
  - gradients only at hidden entries;
  - no trainable parameters;
  - excluded windows;
  - finiteness.
