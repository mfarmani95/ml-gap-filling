# One unsplit SWaT dataset for GNN gap filling

All 59 unique audited SWaT recordings are collected in one dataset:

`Data/processed/swat_collection_v1/dataset.csv.gz`

It contains **2,140,899 rows and 63 device variables across releases**. This includes
overlapping versions, explicitly identified in the recording metadata. Three
byte-identical source copies are aliases rather than additional recordings.

**No train, validation or test split has been assigned.** No scaler, categorical
vocabulary, temporal window length or artificial evaluation gaps have been fitted
or selected. We will decide those after reviewing the complete dataset.

## Reading the unified dataset

```python
import pandas as pd

path = "Data/processed/swat_collection_v1/dataset.csv.gz"
# Reading chunks avoids loading the complete table into memory.
for chunk in pd.read_csv(path, chunksize=100_000):
    print(chunk.shape)
```

Every row includes:

- `recording_id` and `row_id`: a unique pair identifying its source and local row order.
- `timestamp`: the parsed original timestamp, retaining source-specific time conventions.
- The 63 device columns: numeric sensor measurements and categorical actuator states.
  Channels absent from a release remain missing. Boolean status codes stay `true`/`false`;
  they are not assumed equivalent to numerical codes in another release.
- `regime` and `recording_status`: recording-level descriptions such as normal,
  mixed normal/attack, overlapping reference, or annotation/timestamp review.
  These are source descriptions, not train/test assignments or per-row attack labels.
- `time_valid` and recording-local `segment_id`: timing quality and discontinuity markers.

Rows are grouped by source recording, preserving original row order. The table is
not a continuous time series across files. Do not create time windows across
recording boundaries. Repeated timestamps and overlapping releases remain visible
for review; no global timestamp deduplication or resampling is applied.

## Provenance, masks and auxiliary data

`manifest.json` and `recording_manifest.csv` identify original paths, SHA-256 hashes,
schemas, recording descriptions, time quality and overlap notes. Each recording has
an NPZ in `recordings/`, using the same channel order declared in the manifest:

- `values`: original numeric device measurements as float64.
- `observed`: valid numeric or recognized categorical observations. A boolean
  actuator can be observed even when its numeric representation is NaN.
- `categorical`: actuator state strings in `categorical_channels` order.
- `channel_present`: distinguishes an absent channel column from a missing reading.
- `timestamp_ns`, `time_valid`, `delta_seconds`, `segment_id`: timing information.

The 1.5-second discontinuity threshold is a quality indicator inherited from the
one-second audit; coarse recordings need their own temporal interpretation later.
CSV auxiliary alarms, process states, speeds and annotations remain in row-aligned
compressed sidecars. Excel auxiliary fields and attack row labels currently remain
in their original workbooks, referenced by path and hash. The unified device table
does not yet materialize those Excel annotations.

Raw data and the earlier Kaggle pilot remain separate. This collection covers SWaT;
WADI requires its own schema, physical graph and validation.

## Why retain both 2015 normal versions?

The supplied `Physical/readme.txt` describes v0's first 30 minutes as maintenance
tank drainage. The audit confirms that removing v0's first 1,800 rows yields exactly
v1 for timestamps and all 51 measurements. Both remain in this dataset: v1 is the
canonical normal representation and v0 is an overlapping reference containing the
additional maintenance period. Neither is assigned to a training or test set.
Any eventual selection must avoid counting the overlapping measurements twice.

See the [official release descriptions](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)
and local `reports/manual_data/swat_full/COMPARISON.md` for release differences.
The 2017 daily exports overlap All.xlsx; July 2019 original/v2 device measurements
also overlap. December 2023 retains its minute-precision repeated timestamps for
review rather than inventing seconds. Unknown operating conditions remain unresolved.

## Decisions deferred until modelling

We will decide which recordings and regimes to include, how to handle overlaps,
which temporal sampling profiles to use, and how to split the selected observations.
Normalization and categorical vocabularies must then be fitted on the chosen training
portion only. Artificial gaps and temporal windows will be generated afterward.

For the GNN, variables are nodes with temporal histories. Channel-specific scaling
will handle numerical scales; categorical embeddings will represent actuator states;
a temporal encoder will learn time patterns and produce comparable latent features.
The graph will exchange those features over evidence-backed connections. All 51
original channels are present in official 2015 normal data, but the earlier graph
still reflects the Kaggle pilot and requires a separate availability update.

## Rebuilding and checking

Run from the repository root after the full release audit:

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/build_swat_collection.py
.venv/bin/python scripts/validate_swat_collection.py
```

The builder creates the unified table, recording arrays, sidecars and manifests.
It removes its previous generated `training_2015_v1/` artifacts. The validator checks
array shapes, observation masks, channel availability, unified row identifiers and
counts, and that split assignments and fitted preprocessing are absent. Results
are written to `VALIDATION.json`.

For measured time steps, the exact missing/additional device sets and per-release
quality differences, see [verified dataset differences](dataset-differences.md).

For Pearson/Spearman correlations, temporal lag analysis, actuator associations and
cross-recording similarity, see [relationship analysis](relationship-analysis.md).

For the full all-pairs audit, 51 variable dossiers and interactive explorer, see
[comprehensive relationship analysis](comprehensive-relationship-analysis.md).

The [conservative graph reassessment](conservative-graph-reassessment.md) explains
which former graph gaps are resolved by complete data and which still require
physical routing and mass-balance verification.
