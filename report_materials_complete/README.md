# SWaT capstone: report-materials and reproducibility package

**What this is.** It is everything needed to understand, cite, redraw and extend the GNN experiments of the capstone project *Physics-Guided Graph Neural Networks for Missing Sensor Reconstruction in Water Treatment Systems* (SWaT, INFO 698, Fall 2026). It is a **handoff package, not a manuscript.**
- **Scope:** all completed phases (first GNN, model v2, graph-topology experiments, physics-guided experiments).
- **Built:** 26 Nov 2026, by `scripts/build_report_materials.py` plus hand-written documentation.
- **Originals:** results under `runs/` and `reports/` in the repository are untouched. This folder holds copies and recomputations.

**Important constraints:**
- **Validation only.** Every model number is on the **2015 validation period** (18 h). The reserved test period has never been evaluated.
- **Data restrictions.** No raw SWaT data is included. `07_results/reconstruction_traces/` contains recorded values for 22 short validation windows. Keep this package inside the iTrust-approved project, as the repository is.
- **Start with** [`10_report_handoff/GUIDE_FOR_JAWAD.md`](10_report_handoff/GUIDE_FOR_JAWAD.md).

## Research objective (one paragraph)

Reconstruct missing SWaT sensor values **online** (causally), especially tank levels and flows during long or whole-stage outages. Two questions were tested:
- **Topology:** does encoding plant structure as a graph improve that reconstruction?
- **Physics:** do approximate physical constraints improve it further?

**Primary endpoint:** online normalized RMSE over the 11 level and flow sensors × 4 long-gap scenarios (5 and 15 min single-sensor gaps, 5 and 15 min whole-stage outages).

## Phases completed

| Phase | Dates (2026) | What | Seeds | Mode | Evaluation |
|---|---|---|---|---|---|
| 0 | Oct–15 Nov | data audit, split, edge evidence (S2, S2B) | — | — | training-period statistics |
| 1 | 16–17 Nov | first GNN (v1): S0, S1-random-0, S1-full, S2; transfer runs | 1 | online + offline | v2 (17,302 cases) only |
| 2 | 17–18 Nov | GNN v2 (per-second refinement, anchor): S0, S1-random-0, S1-full, S2; S2-init-off | 1 | online + offline | v2 + v3 |
| 3 | 18–19 Nov | edge audit; S4 (documented), S5 (hybrid), S2B; controls R-S2-0, R-S5-0; backwash tests S2bw, S1-full-xbw | 1 | online (+ offline S4, S5) | v3 (22,178 cases) |
| 5 | 23–26 Nov | physics feasibility; mass and actuator losses; S4 / S4+mass / S4+mass+act / S2B / S2B+mass | **5** | online | v3 + physical consistency |

There was no separate phase 4.

**In total:**
- **51 trained runs** across 31 GNN experiment configurations, plus 4 baselines.
- **45 v3 evaluation exports** and **27 physics evaluation exports**.
- **27 regenerated figures**, plus **62 original figures**.

## Current experiment names

These are canonical names; the historical aliases are in [`06_experiment_catalog/EXPERIMENT_NAMING_GUIDE.md`](06_experiment_catalog/EXPERIMENT_NAMING_GUIDE.md).

| Canonical | Alias | Meaning |
|---|---|---|
| `v2-on-S4` | E0 | documented graph, supervised loss (5 seeds) |
| `v2-on-S4+mass` | E1 | + mass-balance loss (5 seeds) |
| `v2-on-S4+mass+act` | E2 | + mass + actuator-dynamics losses (5 seeds) |
| `v2-on-S2B` | E3 | expanded statistical graph (5 seeds) |
| `v2-on-S2B+mass` | E4 | + mass-balance loss (5 seeds) |
| `v2-on-<graph>`, `v2-off-<graph>` | — | graph phase, single seed (S0, S1-random-0, R-S2-0, S1-full, S1-full-xbw, S2, S2bw, S2B, S4, S5, R-S5-0) |
| `v1-on/off-<graph>` | `S2-seed0`, `on-S2-seed0`, … | first model, superseded |

**Online:** every `-on-` experiment, including all physics experiments and all primary-endpoint results.

**Offline:**
- `v2-off-S0`, `v2-off-S1-random-0`, `v2-off-S1-full`, `v2-off-S2`, `v2-off-S4`, `v2-off-S5`;
- `v1-off-*`;
- the `baseline-linear` and `baseline-locf` baselines.

**Five seeds:** the 5 physics experiments only. **Everything else is single seed.**

## Where to find …

| You need | Go to |
|---|---|
| the research questions and history | [`01_project_overview/research_questions.md`](01_project_overview/research_questions.md), [`project_history.md`](01_project_overview/project_history.md) |
| how SWaT works (stages, tags, what is documented vs inferred) | [`01_project_overview/swat_physical_process.md`](01_project_overview/swat_physical_process.md) |
| the data, split and masks | [`01_project_overview/data_description.md`](01_project_overview/data_description.md), [`02_experimental_protocol/`](02_experimental_protocol/) (incl. `evaluation_case_manifest_v3.csv.gz`) |
| metric definitions (primary nRMSE!) | [`02_experimental_protocol/evaluation_metrics.md`](02_experimental_protocol/evaluation_metrics.md) |
| graph configurations and edge lists | [`03_graph_construction/`](03_graph_construction/): `graph_methods.md`, `graph_comparison.md`, `edge_lists/<graph>_edges.csv` |
| the GNN architecture | [`04_model_architecture/gnn_architecture.md`](04_model_architecture/gnn_architecture.md) (diagram `08_figures/main_figures/M02`) |
| physical equations | [`05_physics_formulations/mass_balance.md`](05_physics_formulations/mass_balance.md), [`actuator_dynamics.md`](05_physics_formulations/actuator_dynamics.md) |
| calibration results | [`05_physics_formulations/calibration_methodology.md`](05_physics_formulations/calibration_methodology.md), `fitted_parameters/`, `feasibility_results/` |
| every run and its provenance | [`06_experiment_catalog/experiment_registry.csv`](06_experiment_catalog/experiment_registry.csv), [`experiment_descriptions.md`](06_experiment_catalog/experiment_descriptions.md) |
| **the primary metric of every run** | [`07_results/master_results/run_metrics_v3.csv`](07_results/master_results/run_metrics_v3.csv) |
| **the five-seed results** | [`07_results/per_seed/physics_seed_results.csv`](07_results/per_seed/physics_seed_results.csv), [`master_results/physics_scenario_summary.csv`](07_results/master_results/physics_scenario_summary.csv) |
| per-channel results | [`07_results/per_channel/`](07_results/per_channel/) |
| paired comparisons | [`07_results/paired_comparisons/`](07_results/paired_comparisons/) |
| physical-consistency results | [`07_results/physical_consistency/`](07_results/physical_consistency/) |
| guidance on all result files | [`07_results/README.md`](07_results/README.md) |
| finished figures | [`08_figures/`](08_figures/), listed in [`10_report_handoff/FIGURE_AND_TABLE_INVENTORY.md`](10_report_handoff/FIGURE_AND_TABLE_INVENTORY.md) |
| how to regenerate the figures | [`09_reproducibility/figure_generation.md`](09_reproducibility/figure_generation.md) |
| code versions, checkpoints, environment | [`09_reproducibility/code_versions.md`](09_reproducibility/code_versions.md), `run_manifests/checkpoint_manifest.csv`, `dependencies/` |
| the numerical checks | [`09_reproducibility/verification_report.md`](09_reproducibility/verification_report.md) |
| what to claim and what not to | [`10_report_handoff/RESULTS_INTERPRETATION.md`](10_report_handoff/RESULTS_INTERPRETATION.md), [`LIMITATIONS_AND_CAVEATS.md`](10_report_handoff/LIMITATIONS_AND_CAVEATS.md) |
| adding the LSTM and Transformer | [`10_report_handoff/LSTM_TRANSFORMER_INTEGRATION.md`](10_report_handoff/LSTM_TRANSFORMER_INTEGRATION.md) |
| what is missing | [`10_report_handoff/MISSING_MATERIALS.md`](10_report_handoff/MISSING_MATERIALS.md), [`COMPLETENESS_AUDIT.md`](COMPLETENESS_AUDIT.md) |
| every file | [`MASTER_FILE_INDEX.md`](MASTER_FILE_INDEX.md) |

## Quick start

```bash
cd report_materials_complete
python 09_reproducibility/verify_package.py --run-figures   # all checks + regenerate all figures
```

## Still to be added

The LSTM and Transformer results (Jawad) are **not** included; nothing was estimated for them. Add them with `10_report_handoff/combine_external_models.py`.

## Do not claim

- test-period performance;
- statistical significance from the hierarchical or block intervals;
- exact mass conservation;
- a benefit of the actuator-dynamics loss;
- multi-seed certainty for single-seed graph-phase results;
- that 2023 is an independent test for S2 or S2B;
- equivalence of online and offline numbers.

## Structure notes

- **Architecture diagram:** it lives in `08_figures/main_figures/M02` rather than a separate `04_model_architecture/architecture_figures/` folder, to avoid duplicating figures.
- **Plotting scripts:** the one package script is in `08_figures/plotting_scripts/`; the repository scripts that produced the original figures are copied to `09_reproducibility/evaluation_scripts/`.
