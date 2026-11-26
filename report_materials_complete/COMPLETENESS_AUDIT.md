# Completeness audit

Status legend: **Complete** / **Partial** / **Unavailable** / **N/A**.
- **Automated checks:** `09_reproducibility/verification_report.md`.
- **Missing items in detail:** `10_report_handoff/MISSING_MATERIALS.md`.

| Category | Status | Where | Notes / what is missing |
|---|---|---|---|
| Physical-process documentation | Complete | `01_project_overview/swat_physical_process.md`, M01 | Documented vs inferred relations separated. Tank geometry and sensor units are **unavailable** in all sources (assumed). |
| Data description | Complete | `01_project_overview/data_description.md` | Raw data deliberately not included. |
| Masking scenarios | Complete | `02_experimental_protocol/gap_scenarios.md`, `evaluation_case_manifest_v3.csv.gz` | All 22,178 cases plus the point-mask rule; counts reconciled (17,302 / 2,166 / 22,178 / 21,967 / 1,044 / 22). |
| Graph configurations | Complete | `03_graph_construction/` | All 11 graphs actually used. |
| Graph edge lists | Complete | `03_graph_construction/edge_lists/` | Random controls regenerated deterministically; hashes match the run logs (phases 3 and 5). Phase 1–2 runs have no recorded hash. |
| Architecture | Complete | `04_model_architecture/gnn_architecture.md`, M02, `model.py` | |
| Training configurations | Complete | `09_reproducibility/configuration_snapshots/runs/*/config.json`, queue JSONs | All 51 runs. |
| Physics equations | Complete | `05_physics_formulations/` | Checked against `physics.py` and the configs. |
| Physics calibration | Complete | `05_physics_formulations/feasibility_results/`, F01–F02 | Original scatter and step-response images need the raw data to regenerate. |
| All completed experiment names | Complete | `06_experiment_catalog/experiment_naming_dictionary.csv`, naming guide | 35 experiments; E0–E4 and all old run-folder names mapped. |
| All completed run manifests | Complete | `06_experiment_catalog/experiment_registry.csv`, `09_reproducibility/run_manifests/` | Failed OOM attempts and pilots included. |
| Per-seed results | Complete | `07_results/per_seed/physics_seed_results.csv`, `master_results/run_metrics_v3.csv` | |
| Per-channel results | Complete | `07_results/per_channel/` | Every v3 run × scenario × channel. |
| Per-scenario results | Complete | `07_results/per_gap_scenario/`, `per_stage/` | |
| Per-case results | Partial | `07_results/raw_evaluation_exports/eval_v3/*/sums.csv.gz` | Sums per scenario × hour block × channel, enough for every metric and bootstrap. No per-case file (would need an evaluation change). |
| Physical-consistency results | Complete | `07_results/physical_consistency/`, `raw_evaluation_exports/eval_physics/` | Recorded-data reference included. |
| Robustness results | Complete | `07_results/robustness/` | Actuators hidden vs visible; stage outages in the per-scenario tables. No λ sensitivity (not run). |
| Reconstruction traces | Partial | `07_results/reconstruction_traces/` | 22 example windows × 9 models (seed 0). Full traces are not packaged (data terms); regenerable from the checkpoints. |
| Main figures | Complete | `08_figures/main_figures/`, `physics_figures/`, `topology_figures/`, `reconstruction_examples/` | 27 regenerated, PDF + SVG + PNG. |
| Supplementary figures | Complete | `08_figures/supplementary_figures/`, `*/edge_*`, `feasibility/` | 62 originals; some use historical names (see the limitations, item 17). |
| Plotting scripts | Complete | `08_figures/plotting_scripts/make_figures.py`; originals in `09_reproducibility/evaluation_scripts/` | Original scripts need the repository and data. |
| Figure-generation commands | Complete | `09_reproducibility/figure_generation.md` | |
| Dependency information | Complete | `09_reproducibility/dependencies/` | |
| Code/version provenance | Partial | `09_reproducibility/code_versions.md` | Per-run commits exist only for phase 5. Earlier runs predate commit logging. |
| Checkpoints | Partial | `09_reproducibility/run_manifests/checkpoint_manifest.csv` | 41 v2/phase-5 checkpoints in GitHub (`runs/*/best.pt`); 10 v1 checkpoints local only. |
| LSTM/Transformer integration specification | Complete (spec); results Unavailable | `10_report_handoff/LSTM_TRANSFORMER_INTEGRATION.md`, template, `combine_external_models.py` | Jawad's results are external and not yet provided. |
| Test-period results | N/A by design | — | Reserved until the design is frozen. |
| Data-driven baselines from the proposal (BRITS, SAITS, GRIN) | Unavailable | — | Never run. |

**Overall:** all completed experiments are represented, and every reported number can be recomputed from packaged files. The package is **not** 100% complete:
- the LSTM and Transformer results;
- the v1 checkpoints in GitHub;
- per-case predictions for all cases;
- per-run commits for phases 1–3.
