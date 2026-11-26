# Physics formulations: overview

The physics phase (phase 5, 23–26 Nov 2026) added **soft physical penalties to the training objective** of the unchanged GNN v2. Nothing else changed: the graph, inputs, masks, architecture and evaluation are the same.

| Component | Document | Code | Parameters |
|---|---|---|---|
| tank mass balance (T101, T301, T401) | [`mass_balance.md`](mass_balance.md) | `physics_loss_implementation_physics.py` (copy of `src/swat_gapfill/gnn/physics.py`) | `fitted_parameters/physics_v1.json`, `physics_parameters.csv` |
| actuator → flow dynamics (4 relations) | [`actuator_dynamics.md`](actuator_dynamics.md) | same | same |
| how the parameters and weights were fixed | [`calibration_methodology.md`](calibration_methodology.md) | `09_reproducibility/evaluation_scripts/physics_feasibility.py`, `build_physics_config.py`, `select_physics_weights.py` | `fitted_parameters/physics_weights.json` |
| feasibility evidence | `feasibility_results/` (CSV tables and the original report) | | |

**Schematic:** [`../08_figures/physics_figures/M03_physics_loss_schematic.png`](../08_figures/physics_figures/M03_physics_loss_schematic.png).

## Implemented objective (verified against every saved config)

$$
\mathcal L=\underbrace{\mathrm{MSE}+0.1\,\mathrm{NLL}}_{\mathcal L_{\text{base}}\ \text{(hidden scored sensors)}}
+\lambda_m\,\mathcal L_{\text{mass}}+\lambda_a\,\mathcal L_{\text{act}}
$$

| Scenario | λ_m | λ_a | Configs checked |
|---|---|---|---|
| S4, S2B (E0, E3) | 0 | 0 | 10 runs |
| S4 + mass (E1), S2B + mass (E4) | 0.003 | 0 | 10 runs |
| S4 + mass + actuator (E2) | 0.003 | 0.001 | 5 runs |

The weights were checked in `../09_reproducibility/configuration_snapshots/runs/*/config.json` and in `verify_package.py`.

## Key properties

- **Reconstructed trajectory.** Residuals are computed on X* = observed value where visible, model prediction where hidden. Hidden ground truth **never** enters a physical residual. It appears only in the supervised term, as in the baseline.
- **Fixed coefficients.** α, b, the lags, q_on/q_off, τ and the residual scales are **fixed buffers**, fitted on the 2015 training period before any model training. They are never optimised.
- **Soft, approximate penalties.** The method is **not exactly mass-conserving**. On validation, the reconstructions of the physics models still have a tank-balance residual of about 2.9 mm MAE, against 1.26 mm for the recorded data.
- **No inference-time effect.** At inference the physics terms do nothing. The online model stays strictly causal.
- **Units.** All units (mm, m³/h) are *assumed*, and the tank areas are *inferred*; see the calibration document.
