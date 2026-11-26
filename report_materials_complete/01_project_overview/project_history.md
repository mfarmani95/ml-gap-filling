# Project history (what was done, in order)

All dates are 2026. Every model result is on the **2015 validation period**; the reserved 2015 test period has never been evaluated. Run folders are under `runs/` in the repository. Canonical experiment names are defined in [`../06_experiment_catalog/EXPERIMENT_NAMING_GUIDE.md`](../06_experiment_catalog/EXPERIMENT_NAMING_GUIDE.md).

## Phase 0 — data audit and edge evidence (Oct–15 Nov)

- **Data audit:** a release and sampling audit of the SWaT collection. Findings: start-up artefacts, constant actuators, minute-truncated 2023 timestamps. See `docs/data-findings.md` and `docs/dataset-differences.md`.
- **Split:** the chronological 2015 split, frozen 15 Nov (`configs/split_2015_v1.json`).
- **Edge analysis (v3):** computed on the training period only. Measures:
  - change correlation at 60/300/900 s with lag search;
  - a storage measure;
  - slow/fast decomposition;
  - partial correlation and ridge models;
  - actuator η² and switch response;
  - block stability.

  Each candidate was replicated on 2023 and 2020, which gives tiers A/B/C. Report: `docs/edge-analysis-2015-train.md`.
- **Graphs:** S2 = tiers A + C (44 edges), S2B = S2 + tier B (139 edges), with two co-switching actuator-group nodes.

## Phase 1 — first GNN (model v1), 16–17 Nov, single seed

- **Model:** 10 s patch temporal attention plus relation-aware graph attention, with a Gaussian head.
- **Runs:** 15k steps for graphs S0, S1-random-0, S1-full and S2, offline and online, plus offline→online transfer runs.
- **Evaluation:** "evaluation v2" (MAE/RMSE, 17,302 cases). Results are in `runs/<run>/val_metrics.csv`.
- **Finding:** predictions were too smooth, and the models were worse than the baselines on stage 5 and the analyzers. This motivated v2.
- **Status:** completed, but **superseded**. These runs were never re-scored with evaluation v3.

## Phase 2 — model v2, 17–18 Nov, single seed

- **Model v2:** adds per-second refinement and a carry-forward/interpolation anchor with a learned correction, trained for 40k steps.
- **Runs:** graphs S0, S1-random-0, S1-full and S2, online and offline, plus S2 online initialised from offline.
- **New metric:** the shape metric `change_corr`.
- **Report:** `docs/gnn-gapfill-report.md`.

## Phase 3 — edge audit, documented graph S4, hybrid S5 and controls, 18–19 Nov, single seed

- **Edge audit:**
  - circular-shift nulls;
  - causal gap-usefulness on blocked training folds;
  - a replication-gate flaw: "untestable in 2023" was being treated as "failed".

  Reports: `docs/graph-audit-and-s4-s5-report.md` and `reports/swat/edge-audit-2015-train/`.
- **New graphs:**
  - S4: 48 documented physical, process and control edges;
  - S5: S2 ∪ S4, 81 edges;
  - S2bw: S2 plus the backwash edges;
  - S1-full-xbw: S1-full minus those edges;
  - R-S2-0 and R-S5-0: role- and type-preserving random controls.
- **Evaluation v3:**
  - normalized RMSE primary endpoint;
  - 22,178 cases in 18 hourly blocks;
  - paired block bootstrap;
  - the actuators-hidden stress test.
- **Runs:**
  - online: S4, S5, S2B, S2bw, S1-full-xbw, R-S2-0, R-S5-0;
  - offline: S4, S5.
- **Comparison:** `reports/swat/gnn-results-v3-completed-20261119/REPORT.md`, which found S4 best online (0.2745) on a single seed.

## Phase 5 — physics-guided training, 23–26 Nov, five seeds

(There was no separately named phase 4. The `p5-` run prefix stands for this phase.)

- **Phase A, physics feasibility:** done on training data only. It fitted three tank balances (with the MV302 gate for T401) and four actuator–flow first-order responses, all frozen in `configs/physics_v1.json`.
- **Phase B, losses:** mass and actuator losses were added on the reconstructed trajectory. The weights were chosen by a pre-stated gradient rule: λ_mass = 0.003, λ_act = 0.001.
- **Phase C, the matrix:** E0–E4 × 5 seeds.

  | Scenario | Graph | Objective | Seed-0 run |
  |---|---|---|---|
  | E0 | S4 | supervised only | reused from phase 3 |
  | E1 | S4 | + mass | new |
  | E2 | S4 | + mass + actuator | new |
  | E3 | S2B | supervised only | reused from phase 3 |
  | E4 | S2B | + mass | new |

  Five runs were retrained after out-of-memory crashes, and six were re-evaluated from their saved checkpoints.
- **Phase D/E:** reconstruction and physical-consistency evaluation, then paired analysis. Report: `reports/swat/physics-phase-20261123/final_report.md`.

## What is NOT done

- The test period has not been evaluated.
- There are no five-seed replicates of the graph-phase scenarios other than S4 and S2B.
- No λ sweep was run.
- There is no hard-constraint decoder.
- No BRITS, SAITS or GRIN baselines were run.
- No WADI work and no attack-time analysis were done.

See [`../10_report_handoff/MISSING_MATERIALS.md`](../10_report_handoff/MISSING_MATERIALS.md).
