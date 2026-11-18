# Relationships among the original 2015 SWaT variables

All 25 original sensor columns exist in every audited SWaT recording. Of the full
51-channel sensor/actuator set, only P603 is absent, in the two June 29, 2020 files.
Observation quality, units, regimes and time spacing still need release-specific handling.

The initial reference analysis uses **all of official 2015 normal v1**, without
training/test assignments. It provides:

- Pearson and Spearman sensor correlation matrices.
- Correlations of consecutive one-second changes, to complement value correlations.
- Lagged correlations on both values and changes at 0, 1, 5, 10, 30, 60, 120 and
  300 seconds. A positive lag means source(t) is compared with target(t+lag).
- Sensor autocorrelations to inspect temporal persistence.
- Categorical actuator–sensor associations using eta squared, rather than treating
  pump/valve codes as continuous numerical quantities.
- Six-hour stability checks and selected correlations conditioned on P501 state.
- Per-recording correlation matrices and similarity of their sensor relationship
  structures to 2015. This does not align readings from different years in time.

Run from the repository root:

```bash
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_relationships.py
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_swat_relationships.py
```

Read `reports/swat/relationships/RELATIONSHIPS.md`, which embeds the plots and
records the key findings. Supporting CSVs preserve pair counts, tested lags, signed
correlations and block-level variability. `provenance.json` identifies the exact
reference source and parameters. PNG and SVG plots are available locally.

Initial lagged-change candidates include DPIT301 → FIT301 at 1 second, FIT201 →
AIT203 at 10 seconds, and AIT203 → AIT202 at 5 seconds. These are strongest lags
**among the tested grid**, not confirmed physical delays or causal directions.
Six-hour checks support reviewing them as statistical graph-edge candidates.

Operating states matter: FIT501–PIT501 whole-record Pearson correlation is positive
(+0.931), but conditioning on P501 state code 2 gives a negative association (−0.862).
State-conditioned analysis is therefore useful before choosing edge signs or physics
constraints. Constant actuator channels remain context nodes with unidentifiable
state-change effects in this recording.

The analysis does not modify graph edges or the unsplit dataset. Review statistical
candidates alongside the connection evidence and equipment paths. A strong correlation
can arise from shared control or operating regimes, and a weak correlation does not
prove that variables are physically disconnected. Other releases' lag analyses are
not computed in this pass; timestamp/sampling differences must be handled first.

All-recording EDA is for investigation. After deciding a split, any statistics used
to fit graph edges, preprocessing or a model must be recomputed on its training data.

The [comprehensive follow-up](comprehensive-relationship-analysis.md) extends this
initial analysis to all 1,275 variable pairs, dense lags, nonlinear/state effects,
per-variable dossiers and cross-release replication.
