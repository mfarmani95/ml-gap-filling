# Limitations and caveats

1. **Validation only.** Every model number (all phases) is on the 18 h 2015 validation period. **The reserved 28 h test period has never been evaluated.** Do not call any result a test result.
2. **Few seeds.**
   - Phase 5 has 5 training seeds per scenario. Phases 1–3 have **one seed**, apart from S4 and S2B, which phase 5 replicated.
   - Five seeds capture only part of the training variability.
   - The graph-phase random controls use one rewiring each.
3. **Dependent evaluation units.**
   - The 211 windows overlap by 25 of their 30 minutes, and the 18 hourly blocks are temporally correlated.
   - The 22,178 cases are **not independent**.
   - The block bootstrap reflects validation-time variability only. The hierarchical seed × block interval is a sensitivity analysis, not a significance test.
4. **Validation-informed checkpoints.** Checkpoints were selected on the validation quick subset (MAE), the same for all models. Phase 2 measured an optimism of ≤ 1.3%.
5. **Physics coefficients are calibrated, not known.**
   - α, b, the lags and the response parameters were fitted on 2015 training data.
   - Units (mm, m³/h) are assumed and tank areas inferred (1.39–1.48 m²); there is no drawing.
   - The T401 MV302 gate and its constant outflow term (≈ 4.5% of FIT401) are data-derived.
6. **Soft constraints.** Mass balance is a penalty. Reconstructions still violate it about 2.3× more than the measured plant does. The method is **not** mass-conserving.
7. **One physics weight setting.** λ_mass = 0.003 and λ_act = 0.001, from a pre-stated gradient rule. No sweep was run, so effects at other weights are unknown.
8. **Actuator dynamics did not help reliably,** and they worsened FIT503 and robustness to missing actuators.
9. **Missing actuators.** Performance degrades 2.2–2.5× when all actuators are hidden. Training never hid actuators alone, so this test is out of distribution.
10. **Uncovered channels.** RO outlets (FIT502 noise-dominated, FIT503), PIT50x (tap locations undocumented; PIT502 isolated in every graph) and analyzers have no physics, and some have no graph neighbours.
11. **Statistical graphs used 2023.**
    - S2/S2B edge tiers used 2023 replication, so 2023 is not an independent test for those graphs.
    - The tier rule treated "untestable" as "failed".
    - S4 used no 2023 information.
12. **Mixed evidence levels.** Single-seed (phases 1–3) and five-seed (phase 5) results must be labelled separately. v1 results (evaluation v2) are not comparable with v3 numbers.
13. **Online vs offline.** Offline models see data after the gap. Never pool them with online models.
14. **Capacity.** The S4 vs S2 comparison also changes the number of relation types (parameters). There is no S4-matched random control; S5 vs R-S5-0 is the capacity check.
15. **Operational issues in phase 5.**
    - Five runs crashed out of memory at step 0 and were retrained from scratch with identical settings.
    - Six evaluations were rerun from saved checkpoints.

    No training setting changed. All are documented in `../06_experiment_catalog/experiment_registry.csv` → `notes`.
16. **Model scope.**
    - Hidden actuator states are not reconstructed.
    - There is no abstention.
    - There is no hard-constraint decoder.
    - BRITS, SAITS and GRIN were not run.
    - There is no WADI work and no attack-time analysis.
17. **Original figure artefacts.** Some copied original figures use older names, for example `on-S2`, "S1-random (rewired S2)", or E0–E4. In `08_figures/supplementary_figures/graph_phase_v3_19nov/v3_primary_endpoint`, the right panel lists each comparison twice: the main and the FIT502-excluded subset, unlabelled. Use the regenerated figures in `08_figures/main_figures/` for the report.
