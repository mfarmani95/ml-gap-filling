# Candidate-edge analysis v3: training period only

This replaces the statistics behind the v2 data-first graph
([data-first-graph-report.md](data-first-graph-report.md)). v2 used the whole 2015
normal recording, left actuators out, rejected pairs whose sign flipped, and used hard
thresholds that left 34 of 51 nodes without neighbours. v3 fixes the split first,
measures what gap filling needs, and checks every candidate on a later recording.
It produces **ranked candidates, not a final graph**. The graph scenarios and their
top-k or thresholds are chosen later on the validation period.

## Data and split

The decision: the gap-filler targets the 2015 plant. Later years are generalisation tests.

| Period | From | To | Hours | Use |
|---|---|---|---|---|
| Warm-up | 22 Dec 16:30 | 22 Dec 22:00 | 5.5 | excluded |
| Train | 22 Dec 22:00 | 26 Dec 10:00 | 84 | all statistics in this report |
| Buffer | 26 Dec 10:00 | 26 Dec 11:00 | 1 | excluded |
| Validation | 26 Dec 11:00 | 27 Dec 05:00 | 18 | model and graph selection |
| Buffer | 27 Dec 05:00 | 27 Dec 06:00 | 1 | excluded |
| Test | 27 Dec 06:00 | 28 Dec 10:00 | 28 | final evaluation only |

The policy is in `configs/split_2015_v1.json`. The per-row manifest is in
`Data/processed/swat_split_2015_v1/`.

Replication uses December 2023 (about 105 h) and 22 June 2020 (4 h). The 2023
timestamps are truncated to the minute. The rows are 60 consecutive one-second readings
per minute: changes across a minute boundary match changes within a minute (ratio about 1.0
for every sensor), and every minute step is exactly 60 s. So the timestamps are rebuilt as
minute + row position. In 2023 values are often held for 5–15 rows, unlike 2015.

## What the data showed before any edge work

1. **The start-up distorts whole-recording statistics.** P402, UV401 and P501 switch
   on once (about 16:55 on 22 Dec) and then never change. The RO-stage η² of about 0.97 in v2
   came only from that start-up. After warm-up, **14 actuators are constant**: P102, P201,
   P202, P204, P206, P401, P402, P403, P404, UV401, P501, P502, P601, P603. P301 switches
   twice. The 2015 training data cannot teach any actuator→RO edge.
2. **The RO "sign reversals" were the start-up step.** FIT501–PIT501 has Pearson +0.93 over
   the whole recording but −0.94 after warm-up. FIT501–FIT503 goes from +0.96 to −0.96. After
   warm-up these relationships are steady and they replicate in 2023.
3. **Actuators switch in groups** (share of switches within ±10 s):
   - P101 ↔ MV201: 1.00. P101 ↔ P203: 0.99. P205 joins at 0.73–0.88.
   - P602 ↔ MV301: 1.00. MV303 joins at 0.5.
   - MV302 ↔ MV304, and MV302 ↔ P302: 0.5 each.

   Effects within a group cannot be attributed to one device.
4. **Channels without usable variation:** AIT401 reads 0, then is constant at 148.8 after
   about 12:00 on 23 Dec. FIT504 has a standard deviation of about 0.002. Neither is scored as
   a target. AIT401 is also left out as a feature, because its single jump made held-out
   predictions explode.
5. **Drift:** AIT402 and AIT502 decline all week, and AIT203 steps from about 466 to 330
   around 11:00 on 23 Dec. The test period partly extrapolates for these.

## Measures

All measures use training rows only. Gap length G is 60, 300 or 900 s.

| Family | Measure | What it captures |
|---|---|---|
| Dynamic | correlation of G-second changes, best lag within ±300 s | neighbours moving together over a gap |
| Storage | correlation of one channel's G-second change with the other's **mean** during the gap | tank level ↔ flow (integral form) and level-driven control. Increment correlation misses these. |
| Slow/fast | correlation of the 1 h moving-mean part and of the residual | shared drift versus real fast coupling |
| Conditional | partial correlation of 300 s changes; leave-one-6h-block-out ridge, R² lost when a neighbour is dropped | what a neighbour adds given all the others |
| Actuator, level | η² of the sensor by actuator state | state explains the sensor level |
| Actuator, switch | mean sensor response within 900 s after each transition type, consistency across events | timing of a sensor's response to a switch |
| Stability | 300 s change correlation per 6 h block (14 blocks) | repeatability within training |
| Replication | the same measure on 2023 and 2020 | survives the later plant configuration |

Ridge results with all neighbours available (offline, 300 s gaps): tank levels R² ≈ 0.999,
DPIT301 0.97, FIT301 0.96, PIT501/503 0.90, AIT402/502 0.86. At the other end FIT502 has
0.01, FIT503 0.02 and AIT202 0.04. Importance of a single neighbour is small for the tanks
because their neighbours are redundant: FIT301 and DPIT301 correlate at 0.98. Leave-one-out
importance is therefore not used to rank neighbours. Redundancy is useful under correlated
outages.

## Provisional tiers

Strength is the larger of dynamic and storage strength for sensor pairs. For actuator–sensor
pairs it is the larger of √η² and switch response.

- **A**: strength ≥ 0.5, and the 2023 value has the same sign and at least half the strength.
- **B**: strength ≥ 0.5, but not replicated in 2023. Evidence from switch response alone
  never goes above B, whatever its strength: it is confounded by co-switching groups and by
  signals locked to the tank fill cycle.
- **C**: strength 0.3–0.5 and replicated.

These thresholds are review settings, not tuned values.

**Result: 34 A edges (24 sensor–sensor, 10 actuator–sensor), 127 B edges, 12 C edges.**
Files: `tiered_*.csv`, `per_target_summary.csv`.

![Selection map](../reports/swat/edge-analysis-2015-train/figures/fig3_selection_map.png)

### Tier A sensor–sensor (24)

| Group | Pairs | Evidence |
|---|---|---|
| Stage 1–4 water path | FIT101–LIT101, FIT101–FIT201, FIT201–LIT301, FIT201–FIT301, FIT201–DPIT301, FIT301–LIT301, DPIT301–LIT301, FIT301–LIT401, DPIT301–LIT401, FIT201–LIT401, LIT301–LIT401, LIT101–LIT301, LIT101–FIT301, LIT101–DPIT301, FIT101–FIT301, FIT101–DPIT301 | mostly storage form, e.g. LIT401 change vs FIT301 mean: 0.99 |
| UF membrane | DPIT301–FIT301 | dynamic 0.98, lag 0 |
| RO feed and pressure | FIT401–FIT501, FIT401–PIT501, FIT401–PIT503, FIT501–PIT501, FIT501–PIT503, PIT501–PIT503 | dynamic 0.65–0.97, lag 0 |
| Dechlorination/RO ORP | AIT402–AIT502 | dynamic 0.97, lag 8 s |

Five A pairs match documented storage or transport relationships: C042, C044, C045, C046
and C066. LIT101–LIT301 is consistent with the documented control loop LIT301→P101
(C005), which drains T101.

### Tier A actuator–sensor (10)

MV101→FIT101 (η² 0.99), P101/MV201/P203→FIT201 (0.98–0.99; one co-switching group),
P205→FIT201 (0.64), P205→LIT101 (0.32), MV302→DPIT301 (0.98), MV302→FIT301 (0.92),
MV302→FIT201 (0.30) and MV302→LIT301 (0.28). Each keeps at least half its η² in 2023
(MV302→LIT301 rises to 0.69). MV101→FIT101, P203→FIT201, P205→FIT201 and MV302→DPIT301 are documented (C001,
C012, C013, C052).

### Notable B: strong in 2015 but absent in 2023

The fast components of AIT402 and AIT502 track LIT101, LIT401, FIT101 and FIT201 at
|r| = 0.85–0.92 in training, and at about 0.0 in 2023. Whether this is a sampling artefact or
a 2015-only coupling, it should not be a primary edge. LIT101–LIT401 (v2 edge D001) is
also B.

## Coverage per target and what it means for the graph

| Situation | Targets |
|---|---|
| Well covered: A edges, several to other stages | FIT101, LIT101, FIT201, DPIT301, FIT301, LIT301, LIT401, FIT401 |
| A edges within the RO cluster only | FIT501, PIT501, PIT503 (a single link FIT401 reaches stage 4) |
| A only to one analyzer partner | AIT402 ↔ AIT502 |
| No A edge, only B or C | AIT201, AIT202, AIT203, AIT501, AIT503, AIT504, FIT601 |
| No candidate at all | FIT502, FIT503, PIT502 |

Implications:

- **The stage 1–4 water path is well identified from data alone.** Tank storage relations
  are the strongest evidence in the plant, which supports the K1–K3 tank-balance contexts and
  later physics losses.
- **If stage 5 goes down entirely,** FIT501/PIT501/PIT503 lose all A neighbours except
  FIT401. RO permeate and reject (FIT502, FIT503) and PIT502 have no data support. They
  must rely on documented RO topology, or be reported as unobservable and abstained on.
- **Most analyzers (AIT20x, AIT50x) have no replicated partner.** Their edges must come
  from documents (dosing control C010–C017, C059–C064), or they stay mostly temporal. This
  matches the proposal's expectation that physics helps less for quality sensors.
- **The 14 constant actuators** can only get documentary edges. They carry no learnable
  variation in this split.

![Coverage per target](../reports/swat/edge-analysis-2015-train/figures/fig5_coverage.png)

## S2: the data-driven graph scenario

Agreed rules: **S2 = tiers A + C**, i.e. strength ≥ 0.3 and replicated in 2023, with
switch-response-only evidence excluded. **S2B = S2 + tier B**, a variant that tests whether
2015-only relations help. Co-switching actuators get **one group node**.

**Actuator groups.** A group is formed when ≥ 90% of each member's switches have a switch of
the other within ±10 s, in both directions:

- `AG_transfer` = {P101, MV201, P203}: co-switching 0.98–1.00.
- `AG_backwash` = {MV301, P602}: co-switching 1.00.

P205 (0.72–0.88) and MV303 (0.5) stay separate. Members connect to their group node by a
membership edge. Actuator evidence for any member attaches to the group node: the data
cannot say which member acts. Valve state 0 is "in transit", so every valve open/close
appears as two switches.

**Node set**, shared by all scenarios: the 51 channels plus the 2 group nodes. Every
scenario is therefore trained on the same inputs, and only the edges differ.

| Scenario | Evidence edges | Group membership | Messages incl. reverse | Scored targets without neighbours |
|---|---|---|---|---|
| S2 | 44 (32 A, 12 C; the three transfer-group A edges to FIT201 merge into one) | 5 | 98 | AIT201, AIT504, FIT502, FIT503, FIT601, PIT502 |
| S2B | 139 | 5 | 288 | FIT502, FIT503, PIT502 |

Exports are in `reports/swat/graph-s2-data/{S2,S2B}/`:

- `nodes.csv`
- `edges.csv`, with tier, strength, evidence type, lag, members used, and documentary overlap
- `graph_arrays.npz`, with an `edge_index` holding forward and reverse-inference messages,
  relation ids and the target mask
- `summary.json`

![S2 graph](../reports/swat/edge-analysis-2015-train/figures/fig8_s2_graph.png)

## Figures

All figures are in `reports/swat/edge-analysis-2015-train/figures/` as PNG, SVG and PDF.

| Figure | What it shows |
|---|---|
| fig1_startup_artefact | RO actuators switch once at start-up; FIT501–PIT501 is r = +0.93 overall but −0.94 after warm-up |
| fig2_storage_relation | LIT401 change vs FIT301: r = −0.14 as change-vs-change, +0.98 as change-vs-mean (2023: +0.99) |
| fig3_selection_map | every candidate's 2015 strength vs its 2023 replication, with the S2 selection region |
| fig4_actuator_groups | co-switching matrix that defines the two actuator groups |
| fig5_coverage | A/C/B neighbour counts per target sensor |
| fig6_not_replicated | LIT101–AIT502: r = −0.74 in 2015, −0.02 in 2023 (why B stays out of S2) |
| fig7_threshold_sensitivity | edge count and isolated targets across strength and replication cutoffs |
| fig8_s2_graph | the S2 graph by stage, coloured by evidence type |

![Start-up artefact](../reports/swat/edge-analysis-2015-train/figures/fig1_startup_artefact.png)

![Storage relation](../reports/swat/edge-analysis-2015-train/figures/fig2_storage_relation.png)

![Actuator groups](../reports/swat/edge-analysis-2015-train/figures/fig4_actuator_groups.png)

![Not replicated](../reports/swat/edge-analysis-2015-train/figures/fig6_not_replicated.png)

![Threshold sensitivity](../reports/swat/edge-analysis-2015-train/figures/fig7_threshold_sensitivity.png)

## Comparison with the v2 selected pairs

| v2 pair | v3 |
|---|---|
| PIT501–PIT503, AIT402–AIT502, FIT401–FIT501, LIT301–LIT401 | A |
| AIT203–FIT201 | C |
| LIT101–LIT401, AIT202–AIT203, DPIT301–AIT503, AIT503–FIT601 | B (not replicated) |
| AIT201–FIT201, FIT301–FIT601 | below threshold |

## Limitations

- Correlation is not causation. Storage-form correlations also capture control loops,
  which are useful for reconstruction but are not pipes.
- Lags at the ±300 s search boundary mean "slow". The storage measure is what carries those
  relationships.
- The ridge model is offline (contemporaneous neighbours). A causal variant is left for
  the online model.
- The 2023 replication covers a later plant configuration with several operating modes.
  Failing replication can mean the plant changed rather than the 2015 relationship being
  false. Tier B is therefore "review", not "reject".
- Switch-response strengths are normalised by each sensor's 900 s change scale. They are
  inflated for slow, quantised analyzers.

## Reproduce

```bash
PYTHONPATH=src .venv/bin/python scripts/make_split_2015.py
OPENBLAS_NUM_THREADS=8 PYTHONPATH=src .venv/bin/python scripts/analyze_edges_2015_train.py   # ~9 min
PYTHONPATH=src .venv/bin/python scripts/summarize_edge_candidates.py
PYTHONPATH=src .venv/bin/python scripts/build_s2_graph.py
PYTHONPATH=src MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/plot_edge_evidence.py
```

Outputs are in `reports/swat/edge-analysis-2015-train/`: the full candidate tables, tiered
tables, ridge results, per-target summary, comparison with v2, and `provenance.json`.
The functions are in `src/swat_gapfill/edge_analysis.py` and `split.py`, tested in
`tests/test_edge_analysis.py`.
