# Data

**Access terms.** SWaT is provided by iTrust (SUTD) under a dataset request agreement
(https://www.sutd.edu.sg/itrust/request-for-datasets/). The files below are kept in this
**private** repository only for project members covered by that approval. Do not make the
repository public, fork it publicly, or pass these files on to anyone outside the approved
project. If repository access is ever widened, remove `Data/processed/` and `Data/shared/`
first.

Only what the models and analyses use is included. Raw downloads (`Data/raw/`), the other
recordings of the collection and all attack data stay local.

## What is included

| Path | Content | Used by |
|---|---|---|
| `processed/swat_collection_v1/recordings/fb7bb0a9c10f86ad-dbc6f9.npz` | SWaT 2015 normal v1 recording, 495,000 rows at 1 s (exact processed values, float64) | all code (`load_plant`) |
| `processed/swat_collection_v1/manifest.json` | channel list and recording metadata for the collection | all code |
| `processed/swat_split_2015_v1/` | chronological split: `split_summary.json`, per-row `split_manifest.csv.gz` | all code |
| `shared/swat2015_normal_v1.csv.gz` | the same recording as a plain table: `row`, `timestamp`, `period`, 51 channels in engineering units (actuators: 0 = in transit, 1, 2) | analysis by anyone |
| `shared/channels.csv` | channel kind, stage, scored flag, training mean and std (the model scaler) | analysis |
| `shared/prediction_cases.csv` | 1,044 validation gap cases covered by the prediction files | analysis |
| `shared/predictions/<run>.csv.gz` | model outputs on those cases: `case_id`, `row`, `node`, `pred_mean`, `pred_std` (engineering units) | analysis |

SHA-256:
- `fb7bb0a9c10f86ad-dbc6f9.npz`: `bc201935ab1e8b0b808f239ce09f7e623e6d60ae3e31337889a54ac5fb2a97eb`
- `swat2015_normal_v1.csv.gz`: `8d023a9046bb31d53a12ea8320597f195663fc9b6663714ffc25aa1d8fa24767`

Source of the local download: https://www.kaggle.com/datasets/vishala28/swat-dataset-secure-water-treatment-system
(the terms of the iTrust release apply). The data audit records file hashes and temporal
coverage; filenames are not evidence of provenance.

- The CSV is generated from the npz by `scripts/export_shared_data.py data`. Its values pass
  through the float32 model scaler, so they match the npz to about 1e-6 relative.

## Periods (from `configs/split_2015_v1.json`)

| period | rows | hours | use |
|---|---|---|---|
| warmup | 0–19,800 | 5.5 | excluded |
| train | 19,800–322,200 | 84 | fitting, edge analysis |
| buffer | 322,200–325,800 | 1 | excluded |
| val | 325,800–390,600 | 18 | model selection, all reported results |
| buffer | 390,600–394,200 | 1 | excluded |
| test | 394,200–495,000 | 28 | **reserved**: do not use for analysis or tuning until the design is frozen |

The test rows are included only because the code expects the full recording. Please do not
look at model errors on them.

## Prediction files

- Cases: validation period, non-overlapping 30 min windows (every 6th window of the
  evaluation set, seed 123). `block900` hides one scored sensor for 15 min, for every scored
  sensor. `stage900` hides every sensor and actuator of one stage for 15 min. Only the hidden
  scored-sensor seconds are written.
- Join to `swat2015_normal_v1.csv.gz` on `row` and the column named `node` to get the
  recorded value. `scripts/example_shared_analysis.py` shows the join, nRMSE per channel and
  a plot.
- Runs: `v2-on-*` are online (causal) models and `v2-off-*` offline models. The suffix is the
  graph (S0, S1-random-0, S1-full, S2, ...). `baseline_locf_causal` (carry forward) and
  `baseline_linear` (interpolation) have an empty `pred_std`.
- Metrics over the full validation set (all windows, all scenarios) are in
  `runs/eval_v3/<run>/` (`cells.csv`, `summary.json`, and `sums.csv.gz` for bootstrap); see
  `runs/README.md`.

To regenerate: `scripts/export_shared_data.py data` and
`scripts/export_shared_data.py predictions RUN ...` (GPU; checkpoints in `runs/<run>/best.pt`).
