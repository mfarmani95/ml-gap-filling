# Results (validation period only)

## Which file answers which question

| Question | File | Key columns |
|---|---|---|
| Primary metric of every run | `master_results/run_metrics_v3.csv` | `experiment`, `run_folder`, `seed`, `mode`, `primary_nrmse`, `primary_nmae`, `overall_nrmse`, `nrmse_<scenario>`, `coverage90_long`, `change_corr_levelflow_long`, `levelflow_actuators_visible_nrmse` / `_hidden_nrmse`, `primary_nrmse_without_FIT502` (sensitivity) |
| Five-seed physics results, one row per seed | `per_seed/physics_seed_results.csv` | `experiment` (canonical), `scenario` (E0–E4 alias), `seed`, all metrics incl. `mass_mae_mm`, `mass_rmse_mm`, `mass_violation_rate_3s`, `mass_mae_recorded_mm` |
| Physics mean / SD / median / range | `master_results/physics_scenario_summary.csv` | two header rows: statistic × metric; index = E0–E4 |
| Paired contrasts (physics) | `paired_comparisons/physics_paired_comparisons.csv` | `contrast` (e.g. `E1 - E0` = S4+mass − S4), `metric`, `diff_seed0..4`, `mean_diff`, `sd_diff`, `relative_pct`, `n_seeds_improved`, `block_ci_seed*`, `hierarchical_ci_low/high` |
| Paired contrasts (graph phase, single seed) | `paired_comparisons/graphphase_paired_bootstrap.csv` | `question`, `A`, `B`, `subset`, `a`, `b`, `diff`, `ci_low`, `ci_high`, `p_b_better` |
| Per channel × scenario, every v3 run | `per_channel/channel_scenario_metrics_v3.csv.gz` | `experiment`, `run_folder`, `seed`, `mode`, `scenario`, `node`, `stage`, `nrmse`, `nmae`, `coverage90`, `width90`, `change_corr`, `rmse_units` |
| Per channel, physics, long gaps | `per_channel/physics_channel_metrics.csv` | `nrmse_long`, `nrmse_single_long`, `nrmse_stage_outage` per seed |
| Per gap scenario | `per_gap_scenario/gap_scenario_metrics_v3.csv` (long format), `physics_gap_scenario_metrics.csv` (incl. per stage) | |
| Per process stage | `per_stage/stage_scenario_metrics_v3.csv` | `stage`, `scenario`, `nrmse`, `nmae` |
| Physical consistency | `physical_consistency/physics_physics_residual_metrics.csv` | `gap_group` (single-sensor / stage outages / all), `tank`, `horizon_s`, `mae_mm`, `rmse_mm`, `bias_mm`, `violation_rate_3s`, `mae_recorded_mm`; `scenario` = E0–E4 or `recorded` |
| Actuator responses | `actuator_responses/physics_actuator_flow_metrics.csv` | `relation`, `phase` (stable / transition / delay_on / delay_off), `response_rmse`, `recon_rmse`, `t50_*` |
| Actuator stress test | `robustness/physics_actuator_availability.csv`, `robustness/graphphase_actuator_availability.csv` | visible vs hidden nRMSE, ratio |
| Evaluation v2 (all runs, incl. v1) | `master_results/all_runs_eval_v2_val_metrics.csv` | `scenario`, `node`, `mae`, `rmse`, … |
| Raw sums | `raw_evaluation_exports/eval_v3/<run>/sums.csv.gz` | per `scenario × block (hour 0–17) × node`: `count`, `abs`, `sq`, `covered`, `width`, `n2…spt` (shape moments) |
| Raw physics exports | `raw_evaluation_exports/eval_physics/<run>/` | `mass.csv.gz` (per scenario × block × tank × horizon), `actuator.csv`, `delays.csv`, `summary.json` |
| Example traces | `reconstruction_traces/traces.csv.gz` (+ `trace_cases.csv`, `trace_actuators.csv.gz`) | `case_id`, `channel`, `model`, `run`, `t_s`, `timestamp`, `hidden`, `recorded`, `pred_mean`, `pred_std` (engineering units) |

## Rules

- **Mode.** Online and offline results are separated by the `mode` column. Never average across modes.
- **Seeds.**
  - `v2-on-S4` and `v2-on-S2B` each have 5 rows: seed 0 from phase 3, seeds 1–4 from phase 5.
  - Graph-phase comparisons use seed 0 only.
  - Physics-phase statistics use all 5.
- **Round-1 (v1) runs** appear only in the evaluation-v2 tables.
- **Units.** All errors are in training-std units unless the column says `units` or `mm`.
- **Validation only.** No file contains test-period results.
- **Traces** contain recorded SWaT values for 22 thirty-minute validation windows. Keep them within the approved project (see `../01_project_overview/data_description.md`).

## Cross-check values (all verified by `09_reproducibility/verify_package.py`)

| Experiment | Online primary nRMSE, 5-seed mean (SD) |
|---|---|
| S4 (E0) | 0.2763 (0.0047) |
| S4+mass (E1) | 0.2653 (0.0062) |
| S4+mass+act (E2) | 0.2688 (0.0075) |
| S2B (E3) | 0.3024 (0.0060) |
| S2B+mass (E4) | 0.3006 (0.0121) |
