# Constructed graph and model interface

**Historical Kaggle graph snapshot:** the seven formerly unavailable channels are
now observed in the official 2015 data. The graph artifacts and counts below have
not been migrated. Read the [complete-data reassessment](conservative-graph-reassessment.md)
for what is resolved and which physical questions remain open.

The spatial graph is a directed typed multigraph. Each physical/control catalogue relation
produces a forward message and a separately typed reverse-inference message. Both retain
one evidence connection ID, documentary direction, operating condition and evidence basis.
Reverse information flow never asserts reversed hydraulic flow. Parallel relation types
are retained rather than collapsed into a binary or averaged adjacency.

## Nodes and profiles

The graph has 44 observed variable nodes (24 sensor targets and 20 actuator context channels).
Eight actuators are constant in training; they remain context, not reconstruction targets.
Seven entirely unavailable channels are excluded but recorded in graph.json. The canonical
51-channel dictionary is unchanged. Availability and training variation are frozen in
`configs/graph_nodes.csv`; changing datasets requires regenerating and reviewing this registry.

- `conservative`: the 29 documentary pilot relationships, after availability and typo filters.
- `topology`: those relationships plus 12 projected storage, quality-transport and RO-coupling
  relationships. They are marked as projections, not verified physical edges.

Both profiles add four context nodes and typed membership messages for candidate constraints:
T101, T301, T401 and RO. Level, inflow and outflow memberships have separate relation types.
A context node has no measured value, no reconstruction target and no invented sensor history.
In a future model it receives learned representations of its members and returns a learned
summary, with masks and node types carried through aggregation. It is not a calibrated state.
Self messages preserve every variable/context representation.

The topology profile contains 48 total nodes and 154 directed typed messages; conservative
has 48 nodes and 130 messages. These counts include reverse inference, context membership
and self messages; they are not pipe counts.

## Physics preserved as structure, not enforced as an equation

The JSON preserves candidate inflows, outflows, level measurements, unmeasured paths and
verification requirements. Every numerical constraint has `loss_enabled=false`. Learned
context exchange does not guarantee mass conservation. Enable a residual only after implementing
and testing its verified units, scale/geometry, delays, routing and masking behavior.
For T101, recycled-water inflow and maintenance drainage cannot silently disappear from a
balance. The RO factor includes unresolved recirculation in its metadata rather than assuming
an inlet=product+reject equality.

Operating conditions remain metadata, not executable gates. A static edge indicates a possible
relationship across modes, not a promise that it is active at every timestamp. Future mode-aware
gating must distinguish observed actuator states from missing or reconstructed states.

Unresolved pressure taps, FIT504, AIT401, P502 and P603 receive no invented physical edges.
P603 is present as constant context but has no resolved purpose. The exported temporal-only
list identifies variable nodes with no non-self spatial messages. They can use temporal
encoding; evidence-backed spatial connectivity is intentionally incomplete.

## Temporal and attention interface

Each variable supplies normalized readings/state embeddings, observation masks, elapsed time
since observation and positional/time encodings. Hide evaluation targets before constructing
any input feature. Attention-based temporal encoders produce variable representations.
Context nodes aggregate these representations through typed membership edges.
Graph attention weights incoming messages by destination, with relation-specific projections
or embeddings and missingness-aware gating. Attention weights are learned relevance, not
physical coefficients or evidence of causation. Neither temporal encoding nor attention is
implemented by the graph builder itself.

Offline windows may include observed values after a gap. Online representations, including
all neighbor and factor summaries, must use past/current data only. Reverse spatial inference
is compatible with online prediction; future temporal information is not.

## Artifacts and reproducibility

`graph.json` preserves nodes, messages, selected/excluded evidence, constraint groups,
relation IDs and hashes of every configuration input. `nodes.csv` and `message_edges.csv`
provide inspectable flat tables. `graph_arrays.npz` provides NumPy arrays with integer
`edge_index` (source row, destination row), integer `edge_type`, sensor target mask, node
names and relation names; load with `allow_pickle=False`. Preserve the JSON alongside these
arrays because arrays alone omit operating conditions and provenance.

The plotted adjacency uses destination rows and source columns and shows multiplicity.
The diagram omits reverse messages and self edges for readability. It is not a piping diagram.

Run the two graph profiles on identical masks and time splits. Compare temporal-only,
conservative, topology and later verified-physics-loss variants. This distinguishes the
benefit of information exchange, topology hypotheses and actual physical regularization.

## Grouped visualization

`graph_grouped` arranges nodes in process-stage circles with a central balance-context group. Group links summarize catalogue relationships and membership counts, not physical flow direction. `stage_details` shows individual within-stage relationships. Red node borders denote temporal-only channels. PNG, SVG and PDF exports are generated together; the underlying graph is unchanged.

## Official 2015 graph (current exploratory design)

The separately exported [official-2015 graph report](official-2015-graph-report.md)
replaces the historical availability assumptions for this release. Its primary hybrid
has 51 variable nodes, four context nodes, 39 documentary relationships and nine
statistical pairs (175 directed typed messages). It includes a documentary baseline
and an explicitly projected comparison variant. Numerical physics remains disabled;
full-reference statistical discovery is exploratory until a split is decided.

```bash
.venv/bin/python scripts/build_official_swat_graph.py
```

See `reports/swat/graph-official-2015/REPORT.md`, the per-variant arrays/JSON/figures,
and the complete statistical selection audit. Historical artifacts are preserved.

## Current workflow: data-first v2

The [data-first graph report](data-first-graph-report.md) now defines the current
construction order: analysis-selected sensor pairs first, then documentary control
and process relationships and candidate balance contexts. The data-only intermediate
is exported separately. Cosine preprocessing and every threshold are explicit;
centered cosine is Pearson, not an independent confirmation. The policy is in
`configs/data_first_graph_policy.json`, with a 25-configuration threshold sensitivity
report and an audit of all 1,275 channel pairs. The earlier v1 graphs remain preserved.
