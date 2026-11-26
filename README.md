# ML gap filling for SWaT

Research workspace for sensor gap filling with temporal and graph models. The current
implementation trains online/offline temporal GNNs and compares statistical, documented,
hybrid and controlled graph variants on a training-only graph design and chronological
2015 split. Read the [completed graph audit and results](docs/graph-audit-and-s4-s5-report.md)
for the November 2026 runs. The final test period remains reserved.

## Setup and analysis

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
MPLCONFIGDIR=/tmp/swat-matplotlib swat-analyze --data-dir Data/raw/SWaT --output-dir reports/swat
```

Alternatively run `PYTHONPATH=src python -m swat_gapfill.analysis` after installing dependencies.
Read the generated `reports/swat/REPORT.md`, plots and CSV tables. All outputs remain local.
Input files are never modified. Audit hashes identify the exact download; original datasets
and derived traces are excluded from Git. See [data access](Data/README.md).

## Research design

Use sensor and actuator channels as graph nodes, with time-varying readings as features.
Keep process, control and statistical edges distinct. See [graph design](docs/graph-design.md)
for evidence, provisional connections and the leakage-aware evaluation plan.
Offline models can see observations after gaps; online models cannot. Test offline-to-online
transfer against an online model trained from scratch.

## Development

```bash
ruff check .
ruff format --check .
pytest -q
python -m build
```

CI checks formatting, lint, synthetic-data tests and package builds. No dataset credentials
are required for CI. See [contributing](CONTRIBUTING.md) and [repository setup](docs/repository.md).
There is no deployment service or release automation yet. No code license has been chosen.

`requirements-dev.lock` records the exact Python 3.9 analysis environment used locally.
For replay on Python 3.9, install it with `python -m pip install -r requirements-dev.lock`.
CI also checks compatibility with newer Python versions using the declared dependency ranges.

## Deduplication and period preparation

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib PYTHONPATH=src python -m swat_gapfill.prepare
```

This preserves raw files, removes exact duplicate rows, rejects conflicting timestamps,
sorts chronologically and partitions at the configurable December 2015 attack-run start
(`--attack-start '2015-12-28 10:00:00'`). It exports local CSVs in `Data/processed/SWaT/`
and channel availability, plots, hashes and a recommendation in
`reports/swat/preparation/PREPARATION.md`. No missing readings are interpolated.
Use `normal_period_split_manifest.csv` for the restricted normal-period pilot, subject to
provenance and warm-up review. The earlier mixed-period exploratory split does not define
the pilot experiment. Windows must stay inside both a continuous segment and one split.

See the [physical variable dictionary and process map](docs/physical-variables.md) before choosing graph edges. `configs/channel_dictionary.csv` records meanings and evidence for all 51 channels.

The [evidence-backed connection catalogue](docs/connection-evidence.md) records proposed variable relationships, equipment paths, availability and deferred physics constraints.

## Build the spatial graph

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib PYTHONPATH=src python -m swat_gapfill.graph
MPLCONFIGDIR=/tmp/swat-matplotlib PYTHONPATH=src python -m swat_gapfill.graph --profile conservative --output-dir reports/swat/graph-conservative
```

Read `reports/swat/graph/GRAPH.md`, the graph figure, adjacency map and provenance-rich JSON.
The default topology profile has 44 measured-variable nodes and four latent constraint-context
nodes. Typed reverse messages support reconstruction without reversing physical influence.
Candidate constraint groups preserve inflow/outflow membership; numerical physics losses
are disabled. See [graph construction](docs/graph-construction.md).

## Official SWaT release comparison

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/audit_swat_releases.py
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/compare_swat_releases.py
```

The first command scans unique local SWaT CSV/Excel histories, retaining per-file diagnostic
caches keyed by source hash. The second compares schemas and overlapping measurements.
Read `reports/manual_data/swat_full/COMPARISON.md`. These commands audit sources; they do
not create an approved clean training dataset or regenerate the Kaggle-derived graph.
Caches include local sensor values and remain excluded from Git with all other reports.

## Comprehensive official collection for GNN imputation

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/build_swat_collection.py
```

Builds one unsplit `Data/processed/swat_collection_v1/dataset.csv.gz` containing all
audited SWaT recordings, with provenance, categorical context and timing quality.
No train/test assignment or preprocessing is fitted. Read
[dataset design and usage](docs/comprehensive-dataset.md) for overlaps, masks and
decisions deferred until modelling.

The [relationship analysis](docs/relationship-analysis.md) compares the original
2015 variables using correlation, lagged changes, actuator states and temporal stability,
with per-recording comparisons across releases. It leaves the collection unsplit.

The [comprehensive variable audit](docs/comprehensive-relationship-analysis.md)
adds all 1,275 pairs, 51 variable dossiers, a printable PDF, an interactive explorer,
dense lag scans, nonlinear/conditional checks and cross-release replication.

## Official 2015 graph for gap filling

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/build_official_swat_graph.py
```

This builds separate documentary, hybrid and projected comparison graphs under
`reports/swat/graph-official-2015/`. The primary hybrid covers all 51 channels plus
four balance contexts, with 39 documentary relationships and nine statistical pairs.
Read the [standalone graph and evidence report](docs/official-2015-graph-report.md)
for every connection, selection criteria, sources, limitations and next steps.
The collection remains unsplit; statistical edges are exploratory and numerical
conservation losses remain disabled. The earlier graph artifacts remain historical.

## Current graph workflow: data first, knowledge second (v2)

The current design exports an analysis-selected graph first, then adds separately
typed documentary connections. See the [data-first graph report](docs/data-first-graph-report.md)
for cosine analysis, exact thresholds, per-pair decisions and sensitivity checks.
The v1 variants above remain historical comparisons.

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_cosine.py
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/build_data_first_swat_graph.py
```

## Current: training-only candidate edges (v3)

The agreed chronological split of 2015 normal v1 (warm-up excluded; 84 h train, 18 h
validation, 28 h test) is in `configs/split_2015_v1.json`. Candidate edges are recomputed
on the training period only and replicated on 2023/2020 recordings. See the
[edge analysis v3 report](docs/edge-analysis-2015-train.md); it supersedes the v2 statistics.
Graph scenarios, models, training runs and results so far:
[GNN gap-filling report](docs/gnn-gapfill-report.md).

```bash
PYTHONPATH=src .venv/bin/python scripts/make_split_2015.py
OPENBLAS_NUM_THREADS=8 PYTHONPATH=src .venv/bin/python scripts/analyze_edges_2015_train.py
PYTHONPATH=src .venv/bin/python scripts/summarize_edge_candidates.py
```
