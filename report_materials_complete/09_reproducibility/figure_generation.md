# Regenerating the figures

All commands run from the **package root** (`report_materials_complete/`). They need Python ≥ 3.9 with numpy, pandas and matplotlib; no GPU, raw SWaT data or training environment is required.

```bash
cd report_materials_complete
python -m pip install numpy pandas matplotlib       # if needed
python 08_figures/plotting_scripts/make_figures.py  # all 27 figures (~1-2 min)
python 08_figures/plotting_scripts/make_figures.py P01 P02 G01   # selected IDs
python 09_reproducibility/verify_package.py --run-figures         # checks + regeneration
```

The outputs go to `08_figures/{main_figures, topology_figures, physics_figures, reconstruction_examples}/<ID>_<name>.{pdf,svg,png}`. The catalogue `08_figures/FIGURE_CATALOG.csv` records, for each figure, its inputs, metric, mode, number of seeds and evidence level.

| ID | Figure | Inputs (packaged) | Regenerable from the package |
|---|---|---|---|
| M01 | SWaT process schematic | none | yes |
| M02 | GNN v2 architecture schematic | none | yes |
| M03 | physics-loss schematic | none | yes |
| T01–T04 | topology of S2, S2B (+ mass-loss channels), S4 (+ mass-loss channels), S5 | `03_graph_construction/edge_lists/*.csv`, `graph_definitions/nodes_shared_by_all_graphs.csv`, `graph_statistics/graph_summary.csv` | yes |
| T05 | adjacency comparison (8 graphs) | edge lists | yes |
| T06 | stage connectivity and degree | edge lists, `graph_statistics/*_degree.csv` | yes |
| T07 | neighbours per scored sensor | `graph_definitions/graph-s4-physical/graph_tables/target_coverage.csv` | yes |
| G01 | graph-phase primary endpoint + paired bootstrap (single seed) | `07_results/master_results/run_metrics_v3.csv`, `paired_comparisons/graphphase_paired_bootstrap.csv` | yes |
| G02 | online vs offline | `run_metrics_v3.csv` | yes |
| G03 | error by gap scenario | `run_metrics_v3.csv` | yes |
| G04 | channel heatmap (single seed) | `per_channel/channel_scenario_metrics_v3.csv.gz` | yes |
| G05 | actuators visible vs hidden (graphs) | `run_metrics_v3.csv` | yes |
| P01 | five-seed model comparison | `per_seed/physics_seed_results.csv` | yes |
| P02 | paired effects | `paired_comparisons/physics_paired_comparisons.csv` | yes |
| P03 | consistency vs accuracy | `per_seed/physics_seed_results.csv` | yes |
| P04a/b | tank levels in stage outages (median / difficult case) | `reconstruction_traces/traces.csv.gz`, `trace_cases.csv` | yes |
| P05 | channel effects | `per_channel/physics_channel_metrics.csv` | yes |
| P06 | actuator availability | `robustness/physics_actuator_availability.csv` | yes |
| P07 | residual by tank and outage type | `physical_consistency/physics_physics_residual_metrics.csv` | yes |
| P08a/b | eight channels, single-sensor gaps | traces | yes |
| F01 | tank-balance diagnostics (lag, models, modes) | `05_physics_formulations/feasibility_results/tank_*.csv` | yes |
| F02 | actuator-response diagnostics | `feasibility_results/actuator_*.csv` | yes |

**Selection rule for the example traces (P04, P08).** For each channel, the median and the 90th-percentile `block900` case are taken by the error of S4 (E0) seed 0. For the tanks, the same rule is applied to `stage900` outages of stages 1, 3 and 4. All models are shown on the same cases. This is fixed in `scripts/plot_physics_timeseries.py` and `scripts/export_report_traces.py`.

## Figures that need the original environment

These are original images, shipped as PNG/PDF/SVG in `08_figures/physics_figures/feasibility/` and `08_figures/supplementary_figures/`:
- **Feasibility scatter (f1), residual histograms (f2) and step-response curves (f4):** they need the raw 2015 training rows. Regenerate with `PYTHONPATH=src python scripts/physics_feasibility.py` in the repository.
- **Original round-1/2 prediction figures (`p_*`), the graph-phase figures of 18–19 Nov, and the edge-analysis figures:** they need the repository and data. The scripts are in `09_reproducibility/evaluation_scripts/` (`plot_results.py`, `plot_predictions.py`, `compare_graphs_v3.py`, `report_completed_graphs.py`, `plot_graphs_v3.py`, `summarize_edge_audit.py`) and `scripts/plot_edge_evidence.py` in the repository.

## Modifying a figure

- **Colours:** set once at the top of `make_figures.py` (`EXP`, `GRAPH_COLOR`).
- **Labels:** come from the canonical names; see the naming guide.
- **Other metrics:** to plot one of the other columns of `run_metrics_v3.csv`, change the column name in the relevant function.
- **Adding the LSTM and Transformer:** use `10_report_handoff/combine_external_models.py`, which writes `combined_results.csv` and the combined figures.

**Note on example cases.** The median and 90th-percentile cases are chosen by ranking seed-0 S4 errors that are computed on the GPU in bf16. Near-tied cases can swap rank between inference runs (non-deterministic GPU arithmetic), so P04 and P08 can show different windows from the original phase figure `five_seed_original/F4_*`, although the rule is the same. The packaged `07_results/reconstruction_traces/trace_cases.csv` fixes the cases used in this package.
