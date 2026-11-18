# Graph design for gap filling

Start with one node per recorded channel: continuous sensor readings and categorical
pump/valve/UV states. Each time step is a snapshot of the same graph; the entire dataset
is a sequence of snapshots. An attack event is an annotation, not a node or input feature.
Neither timestamps nor Normal/Attack labels become plant nodes. Pump-only graphs omit
the measurements we want to reconstruct.

Node features: normalized value, observed/missing mask, time since last observation,
channel type and stage. Use learned categorical embeddings for actuator states after
confirming their meanings; do not interpolate state codes as continuous physical quantities.
Sensor reconstruction is the initial target; actuators provide context. Retain constant
actuators in the metadata even if they provide no learnable variation in this dataset.

## Edge layers

1. Documented process influence: flow through a valve, pump-driven transfer, storage,
   or chemical influence. These are directed influences, not necessarily a pipe between devices.
2. Documented control influence: a level measurement used to switch a pump. Keep this
   distinct from hydraulic direction; control can act upstream.
3. Statistical candidates: correlations or learned dependencies fitted on training only.
   These require ablation and do not establish causation.
4. Self edges and temporal connections: preserve each channel's history. Online temporal
   edges must point from past to present; offline processing can use both directions.

Shared stage membership is a coarse prior, not proof that every pair is connected.
Compare no spatial graph, a stage-membership graph, documented topology, a training-only
statistical graph, and their combination using identical masks and model capacity where feasible.

## Process evidence and provisional influences

The original testbed paper describes the path raw-water storage → chemical dosing →
UF feed storage and ultrafiltration → RO feed storage and UV → reverse osmosis →
permeate/backwash storage. Stage 6 returns water for UF membrane cleaning.
It also explicitly states that PLC1 uses LIT301 to decide whether to start P101.
Source: Mathur and Tippenhauer, Figure 2 and Section II:
https://research.scy-phy.net/swat.pdf

Additional documented dependencies involving P101/P102, MV201 and LIT301, and
FIT501 with P401/P402, appear in the design study:
https://link.springer.com/article/10.1186/s42400-021-00069-7

Provisional stage-1 influences for review: MV101 → FIT101, FIT101 → LIT101,
LIT101 → P101 (control), P101 → FIT201, FIT201 → LIT301, LIT301 → P101 (control).
These are an initial influence sketch, not a certified P&ID, and the full 51-node
physical edge list must be verified against the dataset's documentation, including redundant
pumps, bypasses and backwash paths. The CSV alone cannot supply this information.

```mermaid
flowchart LR
    MV101 --> FIT101
    FIT101 --> LIT101
    LIT101 -. control hypothesis .-> P101
    P101 --> FIT201
    FIT201 --> LIT301
    LIT301 -. documented control .-> P101
```

## Evaluation design

First resolve provenance: normal-labeled rows in an attack run are not the original clean
normal run. Never use windows across real timestamp gaps, duplicate timestamps or splits.
Fit scalers and statistical edges on training only. Exclude labels from model inputs.
Artificial masks need known observed targets: isolated points, 10/60/300/900-second blocks,
multiple sensors, and stage-wide sensor outages. Include an experiment hiding actuator
context, but evaluate categorical recovery separately if it becomes a target.

Compare causal carry-forward and temporal-only models online; use interpolation and a
bidirectional temporal model offline. Report per-sensor MAE/RMSE and normalized error using
training scales, by gap duration and outage type. Do not pool raw errors across incompatible
units. Fit physical coefficients on clean training data; test tank balance only where units,
flows and delays are documented. A level-change/flow correlation is not a conservation law.
Offline pretraining followed by causal fine-tuning is an experiment, not an assumed benefit.

## Physical variable reference

See [physical-variables.md](physical-variables.md) and `configs/channel_dictionary.csv` for per-channel meanings, source conflicts and unresolved connections. A final graph must not silently treat unresolved connections as verified edges.

See [connection-evidence.md](connection-evidence.md) for the source-backed relationship catalogue and unresolved mappings before selecting adjacency.
