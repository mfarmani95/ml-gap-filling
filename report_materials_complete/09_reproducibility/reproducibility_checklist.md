# Reproducibility checklist

| Step | Command / file | Requires |
|---|---|---|
| Verify the package | `python 09_reproducibility/verify_package.py --run-figures` → `verification_report.md` | package only |
| Redraw all figures | `python 08_figures/plotting_scripts/make_figures.py` | package only |
| Recompute any metric from raw sums | `07_results/raw_evaluation_exports/eval_v3/<run>/sums.csv.gz` (per-cell nRMSE = sqrt(Σsq/Σcount); see `02_experimental_protocol/evaluation_metrics.md`) | package only |
| Paired block bootstrap for a new pair | `swat_gapfill.gnn.stats.paired_block_bootstrap(sums_a, sums_b, ...)` (repository) | repository |
| Combine external models | `python 10_report_handoff/combine_external_models.py <files>` | package only |
| Re-evaluate a checkpoint (v3) | `CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/evaluate_v3.py <run>` | repository, data, GPU |
| Physical-consistency evaluation | `... scripts/evaluate_physics.py <run>` | same |
| Re-export traces | `... scripts/export_report_traces.py <outdir>` | same |
| Recompute physics calibration | `PYTHONPATH=src python scripts/physics_feasibility.py && python scripts/build_physics_config.py` | repository, data (CPU) |
| Retrain a run | the `args` of `09_reproducibility/run_manifests/queue_*.json`, or a run's `config.json` (`scripts/train_gnn.py`) | repository, data, GPU (≈ 7–12 h) |
| Rebuild this package | `PYTHONPATH=src python scripts/build_report_materials.py` (then `make_figures.py`); the hand-written Markdown is not regenerated | repository |

**Determinism.**
- **Fixed:** evaluation cases (seed 123), training seeds and the physics parameters.
- **Not bitwise reproducible:** GPU training (floating-point atomics); a retrained run reproduces the original closely but not exactly.
- **Exact:** the evaluation of a given checkpoint.
