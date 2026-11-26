# Results interpretation

Each finding is labelled:
- **[measured]:** directly in the result files;
- **[interpretation]:** a plausible explanation that was not tested;
- **[hypothesis]:** needs a new experiment.

All results are on the **2015 validation period**. The primary metric is online primary nRMSE, where lower is better.

## 1. Topology (the strongest and most robust finding)

- **[measured, 5 seeds]** S4 (documented graph) beats S2B (expanded statistical graph):

  | Comparison | S4 | S2B | Difference | Seeds better |
  |---|---|---|---|---|
  | without physics | 0.2763 ± 0.0047 | 0.3024 ± 0.0060 | −8.6% | 5/5 |
  | with mass balance | 0.2653 ± 0.0062 | 0.3006 ± 0.0121 | −11.7% | 5/5 |

  Every within-seed block interval excludes 0. Source: `07_results/paired_comparisons/physics_paired_comparisons.csv` (contrasts `E0 - E3`, `E1 - E4`).
- **[measured, single seed]** In the graph phase, every graph beats S0 (0.6004). S4 0.2745 < S2B 0.2923 ≈ S5 0.2938 < S2bw 0.3164 < S1-full 0.3311 < S2 0.3996. S2 beats its random controls (S1-random-0 0.4270, R-S2-0 0.4340), and S5 beats its capacity-matched control (R-S5-0 0.4138).
- **[measured, single seed]** **The backwash relation explains FIT601.** Adding three documented edges to S2 cuts FIT601 nRMSE from 1.17 to 0.09; removing them from S1-full raises it from 0.18 to 0.24.
- **[interpretation]** The documented edges carry the actuator → flow → level structure (pumps, valves, tank in/outflow) that the statistical selection partly missed, because of the replication-gate flaw (`03_graph_construction/graph_methods.md`).
- **[caution]** S4 also has more relation types (parameters) than S2. There is no S4-matched random control. The S5 vs R-S5-0 result suggests connectivity, not capacity, drives the gain, but that is shown for S5 only.

## 2. Mass conservation

- **[measured, 5 seeds] On S4 it helps modestly and consistently:**
  - primary −0.0110 (−4.0%), 5 of 5 seeds; hierarchical sensitivity interval [−0.018, −0.005];
  - nMAE −3.1% (4 of 5);
  - overall nRMSE −2.5% (5 of 5);
  - mass residual MAE −8.8% (5 of 5);
  - change correlation +0.020 (5 of 5).
- **[measured] Where it helps:**
  - LIT401 0.211 → 0.156 (5 of 5);
  - FIT401 0.280 → 0.261;
  - FIT601 0.113 → 0.101;
  - FIT101 0.190 → 0.178;
  - single-sensor long gaps 0.247 → 0.236;
  - stage outages 0.305 → 0.295.

  LIT101 and LIT301 change little, and the analyzers and pressures not at all. Source: `07_results/per_channel/physics_channel_metrics.csv`.
- **[measured] On S2B, no consistent accuracy effect:** −0.0019, 3 of 5 seeds, interval includes 0. The mass residual still falls 6.3% (4 of 5).
- **[interpretation]** Conservation may help only when the graph explicitly links each tank to its inflow and outflow, as S4 does. **[hypothesis]** That needs a test, for example S2B with added tank edges.

## 3. Lower residual ≠ better accuracy

- **[measured]** On S2B the residual improved without an accuracy gain (figure P03).
- **[measured]** Reconstructions still violate the balance far more than the plant does:
  - MAE 2.9–3.5 mm vs 1.26 mm recorded;
  - RMSE about 10–11 mm vs 1.6 mm;
  - violation rate (|r| > 3 s.d.) 10–13% vs 0.6%;
  - worst in stage outages (T101/T301 residual RMSE about 14 mm).

  Source: `07_results/physical_consistency/physics_physics_residual_metrics.csv`.
- **Do not claim** "mass-conserving" or "physically consistent reconstructions". The penalty is soft and the violations remain.

## 4. Actuator dynamics

- **[measured, 5 seeds] No reliable benefit:** S4 + mass + actuator vs S4 + mass: +0.0035, 2 of 5 seeds better, interval includes 0.
- **[measured] Harms:**
  - FIT503 0.347 → 0.389 (0 of 5 seeds better);
  - robustness with actuators hidden worsens by 7.4% (0 of 5).
- **[measured] One gain:** LIT401 improves further (0.156 → 0.130, 4 of 5).
- **[measured]** Actuator-response errors barely change (`07_results/actuator_responses/`). The relations were fitted on the recorded data (R² 0.99), and the models already matched those responses.
- **[interpretation]** The penalty skips hidden actuators, so the model may learn to lean on them more.

## 5. Missing actuators

- **[measured]** Hiding all 26 actuators over matched 15 min gaps raises level+flow nRMSE 2.2–2.5× for every physics-phase model:

  | Model | Actuators visible | Actuators hidden |
  |---|---|---|
  | S4 | 0.277 | 0.635 |
  | S2B | 0.289 | 0.713 |
  | S4 + mass | — | 0.572 (−10% vs S4, 5 of 5 seeds) |

- **[measured, single seed]** In the graph phase, S2 degrades only 1.24×. S4 is better with actuators visible but more actuator-dependent.
- This remains **the main weakness**. **[hypothesis]** Training with actuator-only masks could help.

## 6. Seeds and uncertainty

- **[measured]** The SD across 5 seeds is 0.005–0.012 in primary nRMSE, which is comparable to the physics effects.
- **[measured]** The single-seed S2B result (0.2923) was its best seed; the five-seed mean is 0.3024.
- Graph-phase conclusions other than S4 vs S2B rest on **one seed**. Treat their small differences as preliminary; for example, S2B vs S5 (0.2923 vs 0.2938) is not established.

## 7. Oversmoothing and dynamics

- **[measured]** Mass balance does not over-smooth: change correlation rises, and interval width is unchanged (0.508 → 0.506).
- **[measured]** Reconstructed switch responses match the recorded timing within about 1 s for MV101, the FIT201 transfer and FIT601. FIT301 switch-on is about 5 s late in all models.
- **[measured]** Coverage90 is 0.895–0.901 for all physics-phase models.

## 8. Defensible physics

| Relation | Status |
|---|---|
| T101, T301, T401 tank balances (with the MV302 gate for T401) | measured conservation relations, R² ≥ 0.98 held out; approximate (intrinsic 1.2–2.1 mm residual); units assumed |
| actuator → flow relations | empirical control responses, not laws |
| FIT502/FIT503/PIT502/analyzers | not covered by any physics; high errors remain (FIT502 ≈ 0.83, practically unobservable) |
