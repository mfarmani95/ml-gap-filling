# ML gap filling for SWaT

Research workspace for sensor gap filling with temporal and graph models. The current
implementation audits downloaded CSVs and produces exploratory plots; it does not yet
train a GNN. Start with the data audit before fixing graph topology or training splits.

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
