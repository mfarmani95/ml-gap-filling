# Figure and table inventory

## A. Regenerated figures (use these in the report)

Produced by `08_figures/plotting_scripts/make_figures.py` from packaged files only; PDF + SVG + PNG each. "evidence" states single-seed / five-seed / schematic.

| ID | File | Inputs | Metric | Mode | Seeds | Evidence |
|---|---|---|---|---|---|---|
| F01 | `08_figures/physics_figures/F01_tank_balance_diagnostics.[pdf|svg|png]` | feasibility_results/tank_fits.csv, tank_lag_scan.csv, tank_modes.csv | held-out R² / RMSE | - | - | training-period calibration |
| F02 | `08_figures/physics_figures/F02_actuator_flow_diagnostics.[pdf|svg|png]` | feasibility_results/actuator_response.csv, actuator_model_cv.csv | response times; held-out R² | - | - | training-period calibration |
| G01 | `08_figures/main_figures/G01_graph_phase_primary_endpoint.[pdf|svg|png]` | run_metrics_v3.csv; graphphase_paired_bootstrap.csv | primary nRMSE | online | 1 per graph | single-seed |
| G02 | `08_figures/main_figures/G02_online_vs_offline.[pdf|svg|png]` | run_metrics_v3.csv | primary nRMSE | online and offline | 1 | single-seed |
| G03 | `08_figures/main_figures/G03_gap_scenarios.[pdf|svg|png]` | run_metrics_v3.csv | nRMSE per scenario (all 23 scored sensors) | online | 1 | single-seed |
| G04 | `08_figures/main_figures/G04_channel_heatmap.[pdf|svg|png]` | per_channel/channel_scenario_metrics_v3.csv.gz | nRMSE mean of 4 long-gap scenarios | online | 1 | single-seed |
| G05 | `08_figures/main_figures/G05_actuator_availability_graphs.[pdf|svg|png]` | run_metrics_v3.csv (block900_even / block900_noact) | level+flow nRMSE | online | 1 | single-seed |
| M01 | `08_figures/main_figures/M01_swat_process.[pdf|svg|png]` | none (schematic) | - | - | - | schematic |
| M02 | `08_figures/main_figures/M02_gnn_v2_architecture.[pdf|svg|png]` | none (schematic of model.py) | - | - | - | schematic |
| M03 | `08_figures/physics_figures/M03_physics_loss_schematic.[pdf|svg|png]` | 05_physics_formulations/fitted_parameters/physics_v1.json | - | online | - | schematic |
| P01 | `08_figures/main_figures/P01_physics_model_comparison.[pdf|svg|png]` | per_seed/physics_seed_results.csv | primary nRMSE | online | 5 | five-seed |
| P02 | `08_figures/main_figures/P02_physics_paired_effects.[pdf|svg|png]` | paired_comparisons/physics_paired_comparisons.csv | Δ primary nRMSE | online | 5 paired | five-seed |
| P03 | `08_figures/main_figures/P03_consistency_vs_accuracy.[pdf|svg|png]` | per_seed/physics_seed_results.csv | mass residual MAE; primary nRMSE | online | 5 | five-seed |
| P04a | `08_figures/reconstruction_examples/P04a_tank_levels_median.[pdf|svg|png]` | reconstruction_traces/traces.csv.gz | - | online | seed 0 | example (seed 0) |
| P04b | `08_figures/reconstruction_examples/P04b_tank_levels_difficult.[pdf|svg|png]` | reconstruction_traces/traces.csv.gz | - | online | seed 0 | example (seed 0) |
| P05 | `08_figures/main_figures/P05_physics_channel_effects.[pdf|svg|png]` | per_channel/physics_channel_metrics.csv | nRMSE mean of 4 long-gap scenarios | online | 5 (mean) | five-seed |
| P06 | `08_figures/main_figures/P06_physics_actuator_availability.[pdf|svg|png]` | robustness/physics_actuator_availability.csv | level+flow nRMSE | online | 5 | five-seed |
| P07 | `08_figures/physics_figures/P07_residual_by_tank.[pdf|svg|png]` | physical_consistency/physics_physics_residual_metrics.csv | mass residual MAE (mm) | online | 5 (mean) | five-seed |
| P08a | `08_figures/reconstruction_examples/P08a_channels_median.[pdf|svg|png]` | reconstruction_traces/traces.csv.gz | - | online | seed 0 | example (seed 0) |
| P08b | `08_figures/reconstruction_examples/P08b_channels_difficult.[pdf|svg|png]` | reconstruction_traces/traces.csv.gz | - | online | seed 0 | example (seed 0) |
| T01 | `08_figures/topology_figures/T01_topology_S2.[pdf|svg|png]` | 03_graph_construction/edge_lists/S2_edges.csv | - | - | - | graph definition |
| T02 | `08_figures/topology_figures/T02_topology_S2B.[pdf|svg|png]` | 03_graph_construction/edge_lists/S2B_edges.csv | - | - | - | graph definition |
| T03 | `08_figures/topology_figures/T03_topology_S4.[pdf|svg|png]` | 03_graph_construction/edge_lists/S4_edges.csv | - | - | - | graph definition |
| T04 | `08_figures/topology_figures/T04_topology_S5.[pdf|svg|png]` | 03_graph_construction/edge_lists/S5_edges.csv | - | - | - | graph definition |
| T05 | `08_figures/topology_figures/T05_adjacency_comparison.[pdf|svg|png]` | 03_graph_construction/edge_lists/*.csv | - | - | - | graph definition |
| T06 | `08_figures/topology_figures/T06_stage_connectivity_and_degree.[pdf|svg|png]` | 03_graph_construction/edge_lists, graph_statistics | - | - | - | graph definition |
| T07 | `08_figures/topology_figures/T07_neighbour_counts.[pdf|svg|png]` | 03_graph_construction/graph_definitions/graph-s4-physical/graph_tables/target_coverage.csv | - | - | - | graph definition |

All are validation-period results (no test data). Error bars: P01/P06 = SD over 5 seeds; P02 = hierarchical seed×hour-block sensitivity interval (2,000 draws); G01 right = paired hour-block bootstrap (4,000 draws, validation-time variability only).

## B. Original figures copied from the phases (supplementary; may use historical names)

| Group | Folder | Figures |
|---|---|---|
| 18 Nov partial v3 figures (superseded) | `08_figures/supplementary_figures/graph_phase_v3_18nov/` | v3_channel_heatmap, v3_primary_endpoint |
| 19 Nov completed graph phase | `08_figures/supplementary_figures/graph_phase_v3_19nov/` | actuators_and_backwash, gap_scenarios, v3_channel_heatmap, v3_primary_endpoint |
| S4/S5 graphs | `08_figures/topology_figures/s4_s5_graphs/` | g1_s4_graph, g2_s5_graph, g3_stage_connectivity_degree, g4_target_coverage |
| edge audit | `08_figures/topology_figures/edge_audit/` | a1_null_vs_strength, a2_strength_vs_gain, a3_set_gain_900 |
| edge evidence (v3 analysis) | `08_figures/topology_figures/edge_analysis/` | fig1_startup_artefact, fig2_storage_relation, fig3_selection_map, fig4_actuator_groups, fig5_coverage, fig6_not_replicated, fig7_threshold_sensitivity, fig8_s2_graph |
| five-seed physics figures as generated in the phase | `08_figures/physics_figures/five_seed_original/` | D6_channels_difficult, D6_channels_median, F1_model_comparison, F2_paired_effects, F3_consistency_vs_accuracy, F4_tank_levels_difficult, F4_tank_levels_median, F5_channel_effects, F6_actuator_availability |
| physics feasibility | `08_figures/physics_figures/feasibility/` | f1_tank_balance_scatter, f2_tank_residuals, f3_tank_lag_scan, f4_actuator_step_responses, f5_tank_residual_by_mode |
| round 1-2 figures (eval v2, single seed) | `08_figures/supplementary_figures/rounds_1_2_original/` | p_offline_single_sensor_val, p_offline_single_sensor_val_v2, p_online_single_sensor_val, p_online_single_sensor_val_v2, p_online_stage1_outage_val, p_online_stage1_outage_val_v2, p_online_stage3_outage_val, p_online_stage3_outage_val_v2, p_online_stage4_outage_val, p_online_stage4_outage_val_v2, p_online_stage5_outage_val, p_online_stage5_outage_val_v2, r1_training_curves, r2_gap_scenarios, r3_graph_scenarios, r4_summary, r5_gap_length, r6_channel_types, r7_sensor_heatmap, r8_interval_coverage, v2_1_training_curves, v2_4_summary, v2_5_gap_length, v2_6_channel_types, v2_7_sensor_heatmap, v2_8_interval_coverage, v2_9_v1_vs_v2 |

## C. Main tables

| Table | Content | Level |
|---|---|---|
| `07_results/master_results/run_metrics_v3.csv` | one row per evaluated run/baseline: primary nRMSE/nMAE, overall, per-scenario nRMSE/nMAE, coverage/width, change_corr, actuators visible/hidden, FIT502-excluded sensitivity | per run (45 exports) |
| `07_results/per_seed/physics_seed_results.csv` | phase-5 metrics per scenario × seed incl. mass residuals | per seed (25) |
| `07_results/master_results/physics_scenario_summary.csv` | mean, SD, median, min, max per physics scenario | per scenario |
| `07_results/paired_comparisons/physics_paired_comparisons.csv` | per-seed paired differences, mean, SD, relative %, seeds improved, block and hierarchical intervals | per contrast × metric |
| `07_results/paired_comparisons/graphphase_paired_bootstrap.csv` | graph-phase paired block bootstrap (single seed) for 15 questions × 8 subsets | per contrast |
| `07_results/per_channel/channel_scenario_metrics_v3.csv.gz` | nRMSE, nMAE, coverage, width, change_corr, RMSE in units per run × scenario × channel | per channel (all v3 runs) |
| `07_results/per_channel/physics_channel_metrics.csv` | long-gap metrics per scenario × seed × channel (single-sensor vs stage) | per channel × seed |
| `07_results/per_gap_scenario/gap_scenario_metrics_v3.csv`, `physics_gap_scenario_metrics.csv` | per gap scenario (and per stage) | per scenario |
| `07_results/per_stage/stage_scenario_metrics_v3.csv` | per run × scenario × process stage | per stage |
| `07_results/physical_consistency/physics_physics_residual_metrics.csv` | mass residual MAE/RMSE/bias/violation rate by tank, horizon, outage type, incl. recorded reference | per tank × horizon |
| `07_results/actuator_responses/physics_actuator_flow_metrics.csv` | actuator-response and reconstruction errors (stable/transition), response delays | per relation |
| `07_results/robustness/physics_actuator_availability.csv`, `graphphase_actuator_availability.csv` | actuators visible vs hidden | per run |
| `07_results/master_results/all_runs_eval_v2_val_metrics.csv`, `round1_eval_v2_metrics.csv` | evaluation-v2 metrics of every run (only source for v1) | per scenario × channel |
| `07_results/raw_evaluation_exports/` | the original sums/cells/summary of every evaluation (v3, physics, v2 baselines) | raw |
| `07_results/reconstruction_traces/` | 22 example windows × 9 models (seed 0), recorded + predicted + σ + mask | per second |
| `06_experiment_catalog/experiment_registry.csv` | every run with provenance | per run |
| `03_graph_construction/graph_statistics/graph_summary.csv` | per-graph structure | per graph |
| `05_physics_formulations/fitted_parameters/physics_parameters.csv` | calibrated physics parameters, units, validity | per constraint |
