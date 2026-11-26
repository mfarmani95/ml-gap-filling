# Guide for Jawad

Hi Jawad. This folder is everything from the GNN side of the project that you need for the report. It holds **materials, not a manuscript**. Every number here is on the **2015 validation period**; we have not opened the test period.

## Read in this order (about 1 hour)

1. [`../README.md`](../README.md): the map of the package.
2. [`../01_project_overview/research_questions.md`](../01_project_overview/research_questions.md) and [`project_history.md`](../01_project_overview/project_history.md): what we asked and what we did, phase by phase.
3. [`../06_experiment_catalog/EXPERIMENT_NAMING_GUIDE.md`](../06_experiment_catalog/EXPERIMENT_NAMING_GUIDE.md): **important.** E0–E4, `p5-…` folders and old figure labels all map to canonical names such as `v2-on-S4+mass`.
4. [`../02_experimental_protocol/gap_scenarios.md`](../02_experimental_protocol/gap_scenarios.md) and [`evaluation_metrics.md`](../02_experimental_protocol/evaluation_metrics.md): the six masking scenarios and the primary metric. You need these to make the LSTM and Transformer comparable.
5. [`../01_project_overview/swat_physical_process.md`](../01_project_overview/swat_physical_process.md), [`../03_graph_construction/graph_methods.md`](../03_graph_construction/graph_methods.md) and [`../05_physics_formulations/physics_overview.md`](../05_physics_formulations/physics_overview.md): methods.
6. [`RESULTS_INTERPRETATION.md`](RESULTS_INTERPRETATION.md) and [`LIMITATIONS_AND_CAVEATS.md`](LIMITATIONS_AND_CAVEATS.md): what we can and cannot claim.
7. [`LSTM_TRANSFORMER_INTEGRATION.md`](LSTM_TRANSFORMER_INTEGRATION.md): how to add your two models.

## The results in five lines

1. The documented physical graph **S4** is the best GNN online: primary nRMSE 0.2763 ± 0.0047 over 5 seeds. It beats the statistical graph S2B (0.3024 ± 0.0060) in 5 of 5 seeds.
2. A **mass-balance loss** improves S4 by 4% (0.2653 ± 0.0062, 5 of 5 seeds), mostly on LIT401, but does not reliably help S2B.
3. An **actuator-dynamics loss** adds nothing reliable and hurts robustness when actuators are missing.
4. All models **degrade 2.2–2.5× when actuators are hidden**, and they still violate the tank balance about 2.3× more than the real plant.
5. The graph-phase findings (controls, S5, backwash edges) come from **one seed each**.

## Figures for the report

The regenerated, consistently named figures are in `../08_figures/main_figures/`, `topology_figures/`, `physics_figures/` and `reconstruction_examples/`. Suggested picks:

| Purpose | Figure |
|---|---|
| plant | M01 |
| model | M02, M03 |
| graphs | T03 (S4), T02 (S2B), T05 |
| graph results | G01 (single seed, say so), G04 |
| physics results | P01, P02, P03, P06, P04a |
| calibration | F01, F02 |

Every figure is listed with its data source in [`FIGURE_AND_TABLE_INVENTORY.md`](FIGURE_AND_TABLE_INVENTORY.md).

**To redraw:**

```bash
cd report_materials_complete && python 08_figures/plotting_scripts/make_figures.py
```

## Adding your LSTM and Transformer

1. Evaluate them on **exactly** our cases: `../02_experimental_protocol/evaluation_case_manifest_v3.csv.gz`, with the training-std normalization, in online and/or offline mode stated explicitly.
2. Write one CSV per model and seed in the format of `external_results_template.csv`, into `10_report_handoff/external_results/`.
3. Run `python 10_report_handoff/combine_external_models.py 10_report_handoff/external_results/*.csv`. It checks compatibility and builds the combined table and figure.

If your masks or split differ, the script tells you. Then report your models separately, rather than forcing a comparison.

## What not to claim

- test-set performance;
- statistical significance from the hierarchical intervals;
- exact mass conservation;
- that the actuator loss helps;
- five-seed certainty for graph-phase single-seed results;
- independence of 2023 for S2/S2B.

The full list is in `LIMITATIONS_AND_CAVEATS.md`.
