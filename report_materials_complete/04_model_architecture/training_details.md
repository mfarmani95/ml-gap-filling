# Training details

The full protocol is in [`../02_experimental_protocol/training_protocol.md`](../02_experimental_protocol/training_protocol.md). Per-run facts are in `../06_experiment_catalog/experiment_registry.csv`:
- parameters;
- best step;
- training minutes;
- code commit;
- graph hash;
- λ values.

Exact arguments are in `../09_reproducibility/configuration_snapshots/runs/<run>/config.json`.

`log.jsonl` (in the same snapshot folder) holds:
- **training loss and MSE/MAE every 100 steps:** for physics runs also `total`, `mass`, `act`, and per-tank/per-relation `parts`;
- **quick validation MAE every 1,000 steps,** with the best step so far.

Training curves can be redrawn from these logs. The original figures are `../08_figures/supplementary_figures/rounds_1_2_original/r1_training_curves` (v1) and `v2_1_training_curves` (v2).

**Command used** (`runs/queue_*.json` hold the exact queued jobs):

```bash
CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=src python scripts/train_gnn.py --name <run> --graph <graph> \
  --online --steps 40000 --batch 16 --eval-batch 16 --seed <s> \
  [--physics-config configs/physics_v1.json --lambda-mass 0.003 [--lambda-act 0.001]]
```

**Overwrite guard.** `train_gnn.py` refuses to write into a folder that already holds `result.json` or `best.pt`, so historical results cannot be overwritten.
