# Comprehensive variable relationship analysis

The detailed audit uses all of official 2015 normal v1 as an exploratory reference.
The dataset remains unsplit; no graph edges are changed.

Generated local deliverables:

- `reports/swat/relationships/comprehensive/COMPREHENSIVE.md`: methods, findings,
  sensitivities, replication, physical-context diagnostics and graph-review implications.
- `VARIABLE_INDEX.md` and `variables/<channel>.md`: a dossier for each of all 51 variables.
- `VARIABLE_PROFILES.pdf`: 51 printable profile pages, with distributions/state
  occupancy, timelines, strongest candidate neighbors and physical-context notes.
- `all_1275_pair_catalogue.csv`: every unordered pair, with type-appropriate statistics,
  evidence IDs, source confidence, uncertainty and descriptive review flags.
- `relationship_explorer.html`: open locally in a browser to select a variable,
  filter pairs, sort individual metrics, inspect evidence and view dense lag curves.
  It is self-contained and contains derived statistics rather than raw measurements.
- `VALIDATION.json` and `provenance.json`: numerical checks, source hashes and parameters.

## Analysis coverage

All 300 sensor–sensor pairs, 650 sensor–actuator pairs and 325 actuator–actuator
pairs are included. The 11 constant reference actuators make 495 pairs unidentifiable
from state changes in this recording. Undefined is distinct from a zero association.
Documentary physical relationships are preserved for those channels.

The audit includes Pearson, Spearman, first-difference correlation, nonlinear
normalized information with circular-shift negative controls, actuator eta squared,
co-actuator Cramér's V, additive state-adjusted correlations and regularized partial
correlations at three shrinkage choices. State-conditioned tables and a tail-clipping
sensitivity check expose operating-regime effects. The clipping is an analysis view;
original values are retained.

Dense sensor lag scans cover every second from 0 to 300 seconds, both directions,
with exact overlap normalization. Six-hour checks assess selected changing-signal
candidates. An additional minute-mean view explores lags up to one hour. Nonlinear
scores are checked for sensitivity to 6/12/24 bins and 1/10/30-second strides on
60 selected sensor-involving pairs.

Actuator transition studies record isolated same-actuator windows, repeated-event
support and co-switching of other actuators. Fixed 2015 lags are checked across
other recording representations only within exact one-second runs. Incompatible
or insufficient timing remains unassessable rather than being silently resampled.
Tank boundary-proxy diagnostics remain hypotheses: no mass-balance equality is
validated, and numerical physics losses stay disabled.

## Reproduce

Run the initial relationship scripts first if their outputs do not exist:

```bash
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_relationships.py
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_swat_relationships.py
```

Then run:

```bash
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_comprehensive.py
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_swat_comprehensive.py
OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/validate_swat_comprehensive.py
node scripts/validate_swat_explorer.js
```

Node is optional for the explorer smoke test; the analysis itself uses the existing
Python dependencies. The explorer runs in a browser without Node or a server.
Use `report_swat_comprehensive.py --refresh-text` to refresh tables, dossiers and
explorer while reusing existing figure/PDF assets.

## Interpretation

Statistical information paths, equipment adjacency and causal physical influence
are different claims. Compare the dossier's statistical candidates with the physical
catalogue and its verification requirements. Large coefficients from a single actuator
transition can be weaker evidence than moderate relationships repeated across many
operating cycles. Full-reference exploratory fits cannot later be reused as held-out
model-fitting statistics: recompute any learned graph/preprocessing on the eventual
training portion.

Read the [plot reading guide](plot-reading-guide.md) for the meaning of every figure,
including high/low scores, gray cells, lag signs, event bands and conservation limitations.
