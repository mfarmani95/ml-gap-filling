# Evaluation protocol

| Evaluation | Script | Cases | Output | Used for |
|---|---|---|---|---|
| v2 (end of training) | `train_gnn.py` → `evaluate()` | 17,302 | `runs/<run>/val_metrics.csv`, `val_summary.csv` | phases 1–2; the only scoring of round-1 v1 runs |
| v3 | `scripts/evaluate_v3.py` | 22,178 | `runs/eval_v3/<run>/{sums.csv.gz, cells.csv, summary.json}` | all phase 2/3/5 comparisons, primary nRMSE, bootstrap |
| physics consistency | `scripts/evaluate_physics.py` | 21,967 | `runs/eval_physics/<run>/{mass.csv.gz, actuator.csv, delays.csv, summary.json}` | phase 5 physical metrics; also the recorded and carry-forward references |

All three evaluations:
- use the checkpoint `runs/<run>/best.pt`;
- take the mode (online or offline) from the run's config;
- use the identical fixed cases (seed 123);
- read the **validation period only**.

Baselines are scored with the same code:
- `baseline_mean`;
- `baseline_locf_causal` (carry-forward, online);
- `baseline_locf` (carry-forward with back-fill);
- `baseline_linear` (interpolation, offline).

## Authoritative numbers

- **Reconstruction:** `07_results/master_results/run_metrics_v3.csv`, recomputed from the raw sums. It matches every `summary.json` and the phase reports; check with `09_reproducibility/verify_package.py`.
- **Physics phase:** `07_results/per_seed/physics_seed_results.csv` and `07_results/paired_comparisons/physics_paired_comparisons.csv`, produced by `scripts/analyze_physics_phase.py`.

The test period was never read by any of these scripts.
