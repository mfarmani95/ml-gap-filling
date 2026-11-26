# Physics-guided SWaT GNN: five-seed controlled experiment (E0–E4)

**Scope.**
- **Data:** the 2015 normal-v1 training period for fitting; the 18 h validation period for all results. The **2015 test period was not opened.** No attack, 2020 or 2023 data was used.
- **Model:** GNN v2 is unchanged; only the training objective differs.
- **Mode:** online (strictly causal) reconstruction.
- **Seeds:** 5 per scenario, 25 model–seed runs.

Everything below was implemented and executed unless marked as a proposal.

## 1. What was implemented

| Step | Status | Where |
|---|---|---|
| Phase A physics feasibility audit (training data only) | done | [`physics_feasibility_report.md`](physics_feasibility_report.md), `feasibility/`, [`physics_parameters.csv`](physics_parameters.csv) |
| Frozen physics parameters | done | `configs/physics_v1.json` (sha1 `aa8b659a…`) |
| Mass-balance and actuator–flow losses on the reconstructed trajectory, fixed coefficients | done | `src/swat_gapfill/gnn/physics.py`; 12 tests in `tests/test_physics.py` (full suite: 119 pass) |
| Loss weights from a pre-stated training-only gradient rule | done | [`physics_weights.json`](physics_weights.json): **λ_mass = 0.003** and **λ_act = 0.001**, fixed for all seeds and both graphs |
| 25 training runs (5 scenarios × 5 seeds) | done | [`experiment_manifest.csv`](experiment_manifest.csv) |
| Reconstruction evaluation (evaluation v3) and physical-consistency evaluation | done | `runs/eval_v3/<run>/`, `runs/eval_physics/<run>/` |
| Analysis, tables and figures | done | this folder, `figures/` |

**The physical formulations** (details in the feasibility report):
- **Mass balance, per tank:** ΔL = α · Σ(g · Qin − Qout) + b · H, over 60, 300 and 900 s windows, with a fitted flow-to-level lag. The residual is divided by the training residual RMSE and passed through a Huber loss. Each (tank, horizon) pair has equal weight.

  | Tank | α | Lag | g (inflow gate) |
  |---|---|---|---|
  | T101 | 0.1957 | 5 s | 1 |
  | T301 | 0.1994 | 10 s | 1 |
  | T401 | 0.1881 | 20 s | MV302 open |

  The units (mm, m³/h) are assumed, so α is an effective conversion fitted on training data. On held-out training blocks the balance explains R² = 0.98–0.9998 of level changes.
- **Actuator–flow:** a first-order response with delay to the observed actuator-group state.

  | Flow | Driven by | Delay | Time constant τ |
  |---|---|---|---|
  | FIT101 | MV101 | 0 s | 10 s |
  | FIT201 | P101 + MV201 | 5 s | 5 s |
  | FIT301 | P302 | 5 s | 5 s |
  | FIT601 | P602 (backwash group) | 5 s | 5 s |

  Penalties apply only to hidden flow seconds whose governing actuators are visible over the response history.
- **The losses use** the reconstruction X* (observations where visible, predictions where hidden). Ground truth never enters the physical residual. The coefficients are buffers, never trained parameters.

**Assumptions:**
- the units noted above;
- the T401 inflow gate (UF output goes to drain while MV302 is closed), found in the audit;
- a constant unresolved rate b per tank (T401: about 4.5% of FIT401; T101 and T301 < 0.5%);
- actuator groups treated as one state.

**Protocol notes:**
- **Reused seed 0.** E0 seed 0 (`v2-on-S4`) and E3 seed 0 (`v2-on-S2B`) are the round-3 runs. The current code reproduced their first training steps to about 1e-5, with identical graph hashes, configuration, windows and masks.
- **Out-of-memory retries.**
  - Five runs (E0 seed 4, E3 seeds 1–4) ran out of GPU memory at step 0 because of over-subscribed GPUs. They were retrained from scratch with the same settings and seeds; the failed attempts are kept in `runs/failed/`.
  - Six runs that had finished training lost their evaluation to the same problem. They were re-evaluated from their saved checkpoints.
  - No training setting was changed.
- **Code version.** The runs record four commits (`11bf4cb`, `723f87e`, `0c78222`, `c905b15`). These differ only in queue and analysis scripts; `src/`, `train_gnn.py`, the configs and the graph files are identical (verified with `git diff`).
- **Checkpoints** are selected by validation quick-subset MAE, as in all earlier rounds.

## 2. Five-seed results

All values are on the validation period, as mean ± SD over 5 seeds. **Primary** = online macro nRMSE over the 11 level and flow sensors × the 4 long-gap scenarios.

| Scenario | Primary nRMSE | Primary nMAE | Overall nRMSE | Mass residual MAE (mm) | Mass residual RMSE (mm) | Change corr. (L+F, long) | Coverage90 | Width90 |
|---|---|---|---|---|---|---|---|---|
| E0: S4 | 0.2763 ± 0.0047 | 0.1678 | 0.1788 ± 0.0029 | 3.21 ± 0.05 | 11.1 | 0.504 | 0.900 | 0.508 |
| **E1: S4 + mass** | **0.2653 ± 0.0062** | **0.1626** | **0.1743 ± 0.0028** | 2.93 ± 0.08 | 10.6 | **0.525** | 0.901 | 0.506 |
| E2: S4 + mass + actuator | 0.2688 ± 0.0075 | 0.1652 | 0.1758 ± 0.0022 | **2.87 ± 0.12** | **10.2** | 0.523 | 0.897 | 0.503 |
| E3: S2B | 0.3024 ± 0.0060 | 0.1770 | 0.1796 ± 0.0035 | 3.49 ± 0.12 | 10.8 | 0.494 | 0.899 | 0.489 |
| E4: S2B + mass | 0.3006 ± 0.0121 | 0.1754 | 0.1778 ± 0.0053 | 3.27 ± 0.12 | 10.9 | 0.500 | 0.895 | 0.476 |
| recorded data (reference) | — | — | — | **1.26** | 1.64 | — | — | — |

Individual seeds (primary nRMSE):

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|
| E0 | 0.2745 | 0.2745 | 0.2842 | 0.2765 | 0.2717 |
| E1 | 0.2675 | 0.2602 | 0.2621 | 0.2753 | 0.2614 |
| E2 | 0.2735 | 0.2656 | 0.2778 | 0.2690 | 0.2581 |
| E3 | 0.2923 | 0.3062 | 0.3023 | 0.3075 | 0.3039 |
| E4 | 0.2953 | 0.2889 | 0.3203 | 0.3031 | 0.2951 |

All metrics for every seed are in `seed_results.csv`.

The single-seed S2B result reported on 19 Nov (0.2923) was its most favourable seed; the five-seed mean is 0.3024.

![F1](figures/F1_model_comparison.png)

## 3. Paired contrasts (same seed IDs)

Δ = B − A in primary nRMSE; negative means B is better.
- **Per-seed** differences are listed in full in `paired_comparisons.csv`.
- **Hierarchical** = a sensitivity bootstrap that resamples seeds and the 18 hourly blocks together.
- **Block CIs** are within-seed paired bootstrap intervals over the hourly blocks.

| Contrast | Per-seed Δ | Mean Δ (rel.) | Seeds better | Hierarchical 95% | Seeds whose block CI excludes 0 |
|---|---|---|---|---|---|
| E1 − E0 (mass on S4) | −.0070, −.0143, −.0221, −.0013, −.0103 | **−0.0110 (−4.0%)** | **5/5** | [−0.0181, −0.0049] | 4 better, 1 includes 0 |
| E2 − E1 (actuator on top) | +.0060, +.0053, +.0157, −.0062, −.0033 | +0.0035 (+1.3%) | 2/5 | [−0.0033, +0.0117] | 3 worse, 1 better, 1 includes 0 |
| E2 − E0 (both) | −.0010, −.0090, −.0064, −.0075, −.0136 | −0.0075 (−2.7%) | 5/5 | [−0.0119, −0.0022] | 4 better, 1 includes 0 |
| E4 − E3 (mass on S2B) | +.0030, −.0173, +.0180, −.0043, −.0088 | −0.0019 (−0.6%) | 3/5 | [−0.0122, +0.0096] | 3 better, 2 worse |
| E1 − E4 (topology, with mass) | −.0278, −.0287, −.0582, −.0279, −.0338 | **−0.0353 (−11.7%)** | 5/5 | [−0.0507, −0.0235] | 5 better |
| E0 − E3 (topology, no physics) | −.0178, −.0317, −.0181, −.0309, −.0323 | **−0.0262 (−8.6%)** | 5/5 | [−0.0358, −0.0166] | 5 better |

**Paired physical and secondary metrics** (mean Δ, seeds better):

| Contrast | Mass residual MAE | Change corr. | Overall nRMSE | L+F nRMSE, actuators hidden |
|---|---|---|---|---|
| E1 − E0 | −0.28 mm (−8.8%), 5/5 | +0.020, 5/5 | −0.0045, 5/5 | −0.063 (−9.9%), 5/5 |
| E2 − E1 | −0.05 mm, 3/5 | −0.001, 2/5 | +0.0015, 3/5 | +0.042 (+7.4%), **0/5** |
| E4 − E3 | −0.22 mm (−6.3%), 4/5 | +0.006, 3/5 | −0.0017, 3/5 | −0.081 (−11%), 3/5 |

![F2](figures/F2_paired_effects.png)

## 4. Answers to the scientific questions

**Q1. Does mass conservation improve online reconstruction?**
- **On S4, yes, modestly and consistently.** Primary nRMSE falls by 4.0%, the improvement holds in 5 of 5 seeds, and the hierarchical interval excludes 0. Primary nMAE improves 3.1% (4 of 5 seeds) and overall nRMSE 2.5% (5 of 5).
- **Where the gain comes from:**
  - LIT401 dominates: long-gap nRMSE 0.211 → 0.156 (5 of 5 seeds).
  - FIT401: 0.280 → 0.261.
  - FIT601: 0.113 → 0.101.
  - FIT101: 0.190 → 0.178.
  - Single-sensor long gaps: 0.247 → 0.236. Stage outages: 0.305 → 0.295.
  - LIT101 and LIT301 change little (−0.005 and −0.003), and analyzers and pressures are unchanged.
- **On S2B, no consistent effect.** The change is −0.6%, 3 of 5 seeds improve, and the interval spans 0.

**Q2. Does reducing mass-balance error also improve accuracy?**
- **Partly.** On S4 both move together: residual MAE −8.8% and nRMSE −4.0%, in 5 of 5 seeds each.
- **On S2B they diverge.** The residual drops 6.3% (4 of 5 seeds) with no reliable accuracy gain. Lower physical residual is therefore not sufficient for better reconstruction.
- **Reconstructions still violate the balance much more than the measured plant does:** a mean absolute residual of 2.9–3.5 mm against 1.26 mm, and RMSE about 10–11 mm against 1.6 mm. The violations are concentrated in a tail:
  - Windows beyond 3 SD: 10–13% for the models against 0.6% for the recorded data.
  - Stage outages: residual RMSE 14 mm for T101 and T301.

  The soft penalty at λ = 0.003 reduces but does not remove these violations (F3).

**Q3. Do actuator-dynamics constraints add value?**
- **No evidence that they do.** E2 − E1 is +0.0035 (worse in 3 of 5 seeds; the interval spans 0).
- The actuator response error barely changes. For example, MV101 → FIT101 stable error is 0.092 vs 0.090 m³/h, and transfer → FIT201 is 0.048 vs 0.052.
- FIT601 is already well reconstructed through S4 connectivity (0.101 → 0.100 nRMSE).
- FIT503, which is not constrained, gets worse: 0.347 → 0.389, with no seed improving.
- E2 is more fragile when actuators are hidden: +7.4%, worse in all 5 seeds.
- One exception: LIT401 improves further, 0.156 → 0.130 (4 of 5 seeds).
- The combined E2 − E0 effect (−2.7%, 5 of 5) is smaller than mass balance alone.

**Q4. Documented or statistical topology?**
- **Topology matters more than the physics losses.** S4 beats S2B by 8.6% without physics and by 11.7% with mass balance, in 5 of 5 seeds each, with every block CI excluding 0. FIT101 shows the largest gap: 0.19 for S4 against 0.30 for S2B.
- **Mass balance helps only on S4**, so documented connectivity and the conservation loss look *complementary*. A plausible mechanism: the conservation loss is useful when the graph links each tank to its own inflow and outflow, as S4 does explicitly. This is an interpretation, not tested here.

**Q5. Are the effects consistent across seeds?**
- **Consistent:** E1 − E0, E2 − E0, E1 − E4 and E0 − E3 are 5 of 5 seeds each.
- **Inconsistent:** E2 − E1 (2 of 5) and E4 − E3 (3 of 5), whose per-seed differences have both signs with similar magnitudes.
- **Seed spread** within a scenario (SD 0.005–0.012) is comparable to the physics effects. A single-seed comparison would not have been reliable.

**Q6. What happens without actuator measurements?**
- **Every model degrades sharply** when all 26 actuators are hidden over matched 15 min gaps: level and flow nRMSE rises 2.2–2.5×. E0 goes from 0.277 to 0.635 and E3 from 0.289 to 0.713.
- **Mass balance reduces this degradation on S4:** 0.635 → 0.572, in 5 of 5 seeds.
- **Adding the actuator loss undoes part of that gain:** 0.572 → 0.614, in 0 of 5 seeds.
- A plausible reason: the actuator penalty is skipped whenever actuators are hidden, so the model learns to rely on them more. Missing actuators remain the main weakness (F6).

**Q7. Oversmoothing or other unintended behaviour?**
- **No oversmoothing from mass balance:** change correlation rises (0.504 → 0.525, 5 of 5) and interval width is unchanged (0.508 → 0.506).
- **Response timing is unchanged:** reconstructed flow responses inside gaps (time to 50%) match the recorded responses within about 1 s for MV101, the FIT201 transfer and backwash, with or without physics.
- **FIT301 switch-on is reconstructed about 5 s late in all models,** not specifically the physics ones.
- **Coverage stays at 0.90 ± 0.01 for all models.**
- **Unintended effects of the actuator loss:**
  - FIT503 worsens.
  - Robustness to missing actuators drops.

  See Q3 and Q6.

**Q8. Which constraints are physically defensible?**
- **Defensible: the three measured tank balances.** They are conservation relationships with stable coefficients and pass every null test. They are only approximate (intrinsic residual 1.2–2.1 mm), and they depend on:
  - assumed units;
  - the MV302 gate for T401, which is an operating-sequence fact found in the data rather than a documented one;
  - a small constant unresolved term for T401.
- **Empirical approximate control responses, not conservation laws: the actuator–flow relations.** They describe the 2015 operating behaviour well (held-out R² 0.99), but as constraints they added no value here.
- **Not assumed or enforced:** relations for FIT502, FIT503, PIT502 or the analyzers. These channels still have high error (FIT502 0.83, FIT503 0.35, PIT502 0.21, AIT503/AIT504 0.35–0.37 for S4), and physics does not change them.

## 5. Did explicit physics add value beyond physical graph connectivity?

**A small amount, from mass conservation only, and only on the documented graph:**
- **The gain:** 4% better primary nRMSE, 9% lower balance residual, 10% better robustness to missing actuators and slightly better dynamics, all consistent over 5 seeds.
- **The comparison:** this is about a third of the gain obtained from choosing the documented graph over the statistical one (8.6–11.7%). It does not reach the measured plant's own level of balance consistency.
- **The actuator-dynamics loss** showed no reliable benefit and some harm.

The approximate physics loss does not guarantee conservation. Reconstructions still violate the tank balance about 2.3× more than the recorded data.

## 6. Limitations

- **Validation only:** 18 h, 18 hourly blocks, overlapping windows, and 5 seeds per scenario. The intervals are approximate, and the hierarchical interval is a sensitivity analysis, not a formal test. The test period is unopened, so none of this is a final result.
- **One fixed weight per term,** chosen by a gradient-ratio rule. A different λ_mass, especially a larger one for the stage-outage tail, or a different λ_act could change the conclusions. Only one setting was tested, as specified.
- **Validation checkpoint selection:** checkpoints were chosen on validation MAE, the same for every scenario. Earlier rounds showed this inflates scores by ≤ 1.3%.
- **Unverified physics inputs:** the units and tank areas are inferred, and the T401 gate and unresolved term are data-derived.
- **Unconstrained channels:** RO, pressure and analyzer channels are untouched by physics and keep high errors.

## 7. Figures and tables

**Figures:**
- `F1_model_comparison`: model comparison.
- `F2_paired_effects`: paired effects of physics.
- `F3_consistency_vs_accuracy`: physical consistency against accuracy.
- `F4_tank_levels_median` / `_difficult`: tank levels under stage outages.
- `F5_channel_effects`: channel heatmap.
- `F6_actuator_availability`: actuator availability.
- `D6_channels_median` / `_difficult`: eight channels under single-sensor gaps.

The F4 and D6 cases follow a fixed rule: the median and the 90th-percentile case ranked by E0 seed-0 error, the same cases for every model.

**Tables:**
- `seed_results.csv`
- `scenario_summary.csv`
- `paired_comparisons.csv`
- `channel_metrics.csv`
- `gap_scenario_metrics.csv` (by scenario, duration and stage)
- `physics_residual_metrics.csv` (by tank, horizon and single-sensor vs stage outage, with the recorded reference)
- `actuator_flow_metrics.csv` (stable and transition errors, response delays)
- `actuator_availability.csv`
- `experiment_manifest.csv`
- `physics_parameters.csv`
- `physics_weights.json`

![F3](figures/F3_consistency_vs_accuracy.png)
![F4](figures/F4_tank_levels_median.png)
![F5](figures/F5_channel_effects.png)
![F6](figures/F6_actuator_availability.png)

## 8. Options for the next step (proposals only; nothing below was run)

1. **A stronger mass penalty on the stage-outage tail,** or a small λ_mass sweep on S4 with seeds. Large violations persist where whole stages are hidden.
2. **A hard constraint in the decoder** (the physics-constrained decoder held back in this phase), which would guarantee the balance on T101, T301 and T401. It should be evaluated with the same five-seed protocol.
3. **Drop or redesign the actuator-flow loss.** If it is kept, apply it with actuator dropout during training, so the model does not become more dependent on actuators.
4. **Improve robustness to missing actuators,** for example with actuator-hiding training masks. This is the largest remaining weakness for every model.
