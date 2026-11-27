# Physics-Guided Graph Neural Networks for Industrial Sensor Reconstruction

**Causal time-series reconstruction · Graph neural networks · Physics-informed machine learning**

An end-to-end PyTorch research system for reconstructing missing measurements in a six-stage industrial water-treatment process. It combines temporal modeling, graph attention over plant equipment, and calibrated physical constraints to estimate sensor values when individual channels—or an entire subsystem—become unavailable.

**Technology:** `Python` · `PyTorch` · `Graph Attention` · `Time-Series Modeling` · `Physics-Guided Learning` · `Experiment Tracking` · `Automated Testing`

**Validated outcome:** A calibrated mass-balance loss reduced the primary online reconstruction nRMSE by **4.0%** over the documented-graph baseline, improving in all **five matched training seeds**. The documented graph also outperformed the broader statistical graph under matched configurations.

[Architecture](#architecture-data-process-graph-and-physical-constraints) · [Evaluation results](#measured-validation-results) · [Reproduce figures](#reproduce-figures-and-inspect-the-evidence) · [Project files](#repository-structure)

> **Research status:** Completed GNN validation experiments; not a deployed monitoring or safety-control system. The reserved test period remains unopened. This repository is **private** because the SWaT recordings and derived traces are access-restricted.

## Project at a glance

| Scope | Engineering and experimental evidence |
| --- | --- |
| **51 trained GNN runs** | Architecture iterations, graph ablations and controlled physics experiments |
| **53-node process graph** | 25 sensor channels, 26 actuators and two actuator groups across six treatment stages |
| **25 controlled physics runs** | Five configurations × five training seeds, using fixed evaluation protocols |
| **27 reproducible figures** | Recreated from packaged numerical outputs, without raw process data or a GPU |

## The problem

In industrial systems, a missing measurement is not always an isolated data-quality issue: multiple sensors can fail together, and a live estimator cannot inspect measurements that have not happened yet. This project focuses on **online, causal reconstruction** during 5- and 15-minute gaps, including correlated whole-stage outages. Offline reconstruction is evaluated separately.

The key design question is whether a model can exploit **how the process actually operates**—pumps, valves, flow paths and tank storage—rather than treating sensor streams as unrelated features.

## Architecture: data, process graph and physical constraints

![Temporal GNN architecture for online sensor reconstruction](report_materials_complete/08_figures/main_figures/M02_gnn_v2_architecture.png)

The implemented pipeline combines four engineering elements:

1. **Process-aware data engineering:** audited 1 Hz sensor/actuator histories, chronological data partitions, train-only normalization, and repeatable gap masks.
2. **Spatiotemporal GNN:** temporal attention over 10-second patches, typed graph connections, per-second refinement and a causal baseline anchor; the model predicts both estimates and uncertainty.
3. **Physical regularization:** calibrated tank inflow/outflow balance and actuator-to-flow response residuals computed on the reconstructed trajectory, without inserting hidden ground truth.
4. **Reproducible evaluation:** graph controls, matching seeds, channel-level diagnostics, paired comparisons, and regenerable figures with documented configuration provenance.

The process representation includes six SWaT stages: raw-water storage, chemical dosing, ultrafiltration, dechlorination, reverse osmosis, and permeate/backwash handling. [View the plant-process schematic](report_materials_complete/08_figures/main_figures/M01_swat_process.png) and [documented physical relationships](report_materials_complete/01_project_overview/swat_physical_process.md).

### Example: reconstructing a missing tank-level signal

![Tank-level reconstruction examples under process-stage outages](report_materials_complete/08_figures/reconstruction_examples/P04a_tank_levels_median.png)

These are **illustrative validation windows** using the same missing-data cases for the compared models; they are not a claim of test-set or live-plant performance. [See the figure catalogue](report_materials_complete/08_figures/FIGURE_CATALOG.csv) for the source predictions, masking rules and scenario details.

## Measured validation results

The latest controlled study evaluates five GNN configurations, with **five training seeds per configuration**. The primary endpoint is macro **online normalized RMSE (nRMSE)** over 11 level/flow sensors and four long-gap scenarios (5- and 15-minute single-sensor and whole-stage outages); lower is better. Values are mean ± standard deviation across seeds.

| GNN configuration | Documented/statistical graph | Physics penalty | Primary online nRMSE |
| --- | --- | --- | ---: |
| `v2-on-S4` | Documented (S4) | None | 0.2763 ± 0.0047 |
| **`v2-on-S4+mass`** | **Documented (S4)** | **Tank mass balance** | **0.2653 ± 0.0062** |
| `v2-on-S4+mass+act` | Documented (S4) | Mass balance + actuator response | 0.2688 ± 0.0075 |
| `v2-on-S2B` | Statistical (S2B) | None | 0.3024 ± 0.0060 |
| `v2-on-S2B+mass` | Statistical (S2B) | Tank mass balance | 0.3006 ± 0.0121 |

![Primary online nRMSE for the five-seed physics experiments](report_materials_complete/08_figures/main_figures/P01_physics_model_comparison.png)

In these validation experiments:

- **Documented connectivity was consistently useful:** S4 outperformed S2B with and without the mass penalty (5/5 matched seeds in each comparison).
- **Tank mass balance improved S4:** primary nRMSE decreased by approximately **4.0%** compared with S4 without physics (5/5 seeds), while mean tank-balance residual MAE decreased by **8.8%**.
- **The actuator-response penalty did not add reliable accuracy:** its incremental change over S4 + mass was unfavorable on average, with mixed seed-level outcomes and weaker robustness to missing actuators.
- **Physical consistency remains approximate:** the soft mass penalty reduces residuals but does not guarantee conservation.

These are **validation findings**, not independent final-test results or proof of deployment reliability. Earlier graph-family comparisons (S0, S1, S2, S2B, S4, S5, random controls) were primarily **single-seed** ablations and should not be interpreted as five-seed comparisons. [See the evidence and limitations](report_materials_complete/10_report_handoff/RESULTS_INTERPRETATION.md).

## Data and evaluation protocol

The primary study uses the SWaT 2015 normal-operation recording at 1 Hz and preserves chronological boundaries:

| Partition | Duration | Purpose |
| --- | ---: | --- |
| Training | 84 h | Fit scaling, graph evidence, physical coefficients, and model weights |
| Validation | 18 h | Checkpoint selection and all results currently reported |
| Reserved test | 28 h | Not evaluated |

Six evaluation conditions cover random missing points, single-sensor blocks of **60/300/900 seconds**, and full-stage outages of **300/900 seconds**. Whole-stage outages hide relevant actuator signals as well as sensors. Online models cannot read future values; offline models can and are scored separately. Scores use training-period standard deviations, with 23 sensors scored overall (AIT401 and FIT504 excluded from scoring because they are nearly constant).

See the [gap-scenario definitions](report_materials_complete/02_experimental_protocol/gap_scenarios.md), [metric definitions](report_materials_complete/02_experimental_protocol/evaluation_metrics.md), and [experiment registry](report_materials_complete/06_experiment_catalog/experiment_registry.csv). The statistical edge audit used cross-recording evidence for selection; 2023 data are **not** an independent external test for those selected graphs.

## Reproduce figures and inspect the evidence

The [complete report-materials package](report_materials_complete/README.md) contains the experiment registry, graph edge lists, calibrated physics formulations, evaluation tables, per-seed and per-channel metrics, reconstruction examples, figure-generation code, and a file-by-file index. It covers all completed GNN phases—not just the five physics configurations.

**Regenerate the 27 packaged figures** using only NumPy, pandas, and Matplotlib; raw SWaT data and a GPU are not needed:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib
cd report_materials_complete
python 09_reproducibility/verify_package.py --run-figures
```

This verifies the package and regenerates the figures from packaged derived data. Some original feasibility and exploratory graphics require separately authorized training data to regenerate; their existing image exports are retained.

Useful entry points:

| Resource | Description |
| --- | --- |
| [Report-materials index](report_materials_complete/README.md) | Complete experimental record and file navigation |
| [Graph topology methods](report_materials_complete/03_graph_construction/graph_methods.md) | Statistical, documented, hybrid, and control graph construction |
| [Physics formulations](report_materials_complete/05_physics_formulations/physics_overview.md) | Tank balances, actuator dynamics, calibration and limits |
| [Results interpretation](report_materials_complete/10_report_handoff/RESULTS_INTERPRETATION.md) | Supported findings and unresolved hypotheses |
| [Figure catalogue](report_materials_complete/08_figures/FIGURE_CATALOG.csv) | Every regenerated figure and its source data |
| [Reproduction guide](report_materials_complete/09_reproducibility/figure_generation.md) | Commands, inputs, formats and figure IDs |

Additional [graph-topology results](report_materials_complete/08_figures/main_figures/G01_graph_phase_primary_endpoint.png) and [paired physics effects](report_materials_complete/08_figures/main_figures/P02_physics_paired_effects.png) are available as high-resolution PDF and editable SVG exports.

## Install the research package

Python **3.9+** is supported by the declared dependencies. Install the package and development tools from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

To audit a **locally available, authorized** SWaT download without changing source files:

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib \
  swat-analyze --data-dir Data/raw/SWaT --output-dir reports/swat
```

Alternatively, run `PYTHONPATH=src python -m swat_gapfill.analysis` after installing dependencies. Audit reports, hashes, figures and tables are generated under the specified output directory. See [data preparation and access](Data/README.md) before running data-dependent commands.

For exact reproduction of the historical Python 3.9 analysis environment, `requirements-dev.lock` is provided. The source tree also includes separate scripts for split preparation, graph construction, GNN training, physics calibration, evaluation and result visualization; their validated settings and run provenance are indexed in the [reproducibility materials](report_materials_complete/09_reproducibility/).

## Repository structure

| Path | Purpose |
| --- | --- |
| [`src/swat_gapfill/`](src/swat_gapfill/) | Data handling, graph analysis, and model implementations |
| [`scripts/`](scripts/) | Training, audit, evaluation, export, and plotting entry points |
| [`configs/`](configs/) | Chronological split, graph, channel and training configurations |
| [`report_materials_complete/`](report_materials_complete/) | Curated results, physics methods, graph definitions, figures, and reproducibility files |
| [`docs/`](docs/) | Detailed design decisions, historical audits, and technical reports |
| [`Data/README.md`](Data/README.md) | Dataset provenance, access restrictions, local inputs and controlled derived exports |
| [`tests/`](tests/) | Synthetic-fixture tests that do not require restricted datasets |

<details>
<summary><strong>Historical data and graph-analysis workflows</strong></summary>

The repository retains earlier research pipelines for provenance. These **do not replace** the completed 2015 v3 graph/physics evaluation protocol.

```bash
# Deduplication and chronological data preparation
MPLCONFIGDIR=/tmp/swat-matplotlib PYTHONPATH=src python -m swat_gapfill.prepare

# Early graph construction and conservative topology profile
MPLCONFIGDIR=/tmp/swat-matplotlib PYTHONPATH=src python -m swat_gapfill.graph
MPLCONFIGDIR=/tmp/swat-matplotlib PYTHONPATH=src python -m swat_gapfill.graph --profile conservative

# Release audit and broad collection preparation
MPLCONFIGDIR=/tmp/swat-matplotlib python scripts/audit_swat_releases.py
MPLCONFIGDIR=/tmp/swat-matplotlib python scripts/compare_swat_releases.py
MPLCONFIGDIR=/tmp/swat-matplotlib python scripts/build_swat_collection.py

# Later train-period split and edge-evidence workflow
PYTHONPATH=src python scripts/make_split_2015.py
OPENBLAS_NUM_THREADS=8 PYTHONPATH=src python scripts/analyze_edges_2015_train.py
PYTHONPATH=src python scripts/summarize_edge_candidates.py
```

For historical design and interpretation, see [graph design](docs/graph-design.md), [physical variables](docs/physical-variables.md), [documented connections](docs/connection-evidence.md), [2015 graph evidence](docs/official-2015-graph-report.md), [train-period edge audit](docs/edge-analysis-2015-train.md), and the [November graph results](docs/graph-audit-and-s4-s5-report.md). The earlier prototypes used different node/constraint representations; their counts should not be substituted for the final 53-node GNN study.

</details>

## Quality assurance and contribution

```bash
ruff check .
ruff format --check .
pytest -q
python -m build
```

CI checks linting, formatting, synthetic-data tests and package builds without requiring restricted SWaT recordings. See [contributing](CONTRIBUTING.md) and [repository setup](docs/repository.md). This is a research prototype, with **no deployment service or release automation**.

## Data access, limitations and responsible use

- **Restricted data:** SWaT recordings are provided under iTrust/SUTD dataset-access terms. This private repository contains approved processed measurements and limited evaluation traces. Do **not** make it public, distribute its datasets, or share access outside the authorized project; review [Data/README.md](Data/README.md) before sharing.
- **Not safety-critical software:** outputs are intended for research on sensor reconstruction, not for automated plant control, incident response or certified operational decisions.
- **Evaluation scope:** the 2015 test period is reserved. LSTM/Transformer comparison outputs are not yet included in the GNN materials. Cross-year generalization, attack detection and a hard-constrained physics decoder have not been established by this study.
- **Physical assumptions:** calibrated tank balances rely on assumed units and inferred operating relationships. Soft penalties reduce, but do not eliminate, physical residuals.
- **Licensing:** no public code license has been selected; repository access does not imply permission to redistribute code or data.

For additional details, see the [complete experimental limitations](report_materials_complete/10_report_handoff/LIMITATIONS_AND_CAVEATS.md).
