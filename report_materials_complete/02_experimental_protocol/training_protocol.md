# Training protocol

The script is `scripts/train_gnn.py` (copy in `09_reproducibility/evaluation_scripts/`). Each run's exact arguments are in `09_reproducibility/configuration_snapshots/runs/<run>/config.json`.

| Setting | Model v1 (phase 1) | Model v2 (phases 2, 3, 5) |
|---|---|---|
| steps | 15,000 | 40,000 |
| batch (windows of 1,800 s) | 32 offline / 16 online | 16 |
| optimizer | AdamW (weight decay 1e-4), one-cycle LR (peak 1e-3, 5% warm-up) | same |
| precision | bf16 autocast; gradient clipping at 1.0 | same |
| width / heads / blocks | 64 / 4 / 3 | 64 / 4 / 3; 1 refinement layer; conv kernel 11 |
| loss | MSE + 0.1·Gaussian NLL (detached mean) on hidden scored sensors | same; phase 5 adds physics terms |
| checkpoint selection | best quick-subset validation MAE (2,166 cases, every 1,000 steps) | same |
| seeds | 0 | 0 (phases 2, 3); 0–4 (phase 5) |
| GPUs | RTX 6000 Ada (48 GB), several runs per GPU | same; GPUs 4–7 in phase 5 |

## Physics phase additions

- **Arguments:** `--physics-config configs/physics_v1.json --lambda-mass 0.003 [--lambda-act 0.001]`.
- **Baselines:** E0 and E3 seeds 1–4 also pass the physics config with zero weights. The losses are then computed only as no-gradient diagnostics, and training is unchanged.
- **Recorded in each run's metadata:** the code commit and the physics-config hash.

## Checkpoint selection caveat

Selection uses validation information: the quick-subset MAE. The proposal intended early stopping within the training period. The effect measured in phase 2 is ≤ 1.3% (best vs final step), and the same rule applies to every model. It is listed in the limitations.

## Training times

From `result.json` → `train_minutes`: about 7–12 h per v2 run, with 2–5 runs sharing a GPU.
