# Findings from the downloaded Kaggle release

Local input: `Data/raw/SWaT/normal.csv`; file hashes and exact counts are recorded in
`reports/swat/audit.json`. Raw files have not been altered.

- 51 plant channels: 25 continuous sensors and 26 actuators.
- 1,387,098 normal-labeled rows; 495,000 are exact duplicate records.
- 892,098 distinct normal-labeled records remain after exact deduplication.
- The file order has two backward time jumps and 39 continuous blocks.
- One block is 496,800 seconds from 2015-12-22 16:00 to 2015-12-28 09:59:59.
  A second, 495,000-row block repeats almost all of that block.
- Earlier file rows are normal-labeled portions of December 28–January 2, with removed
  attack intervals. They must not be treated as an uninterrupted normal experiment.
- Seven channels have 991,800 missing entries each (6,942,600 total missing numeric cells).
  These channels are MV101, AIT201, MV201, P201, P202, P204 and MV303. This is structured missingness,
  not random missingness. Those unavailable readings cannot become scored mask targets.
- Eight channels are constant across their observed values: P202, P204, P206, P401,
  P404, P502, P601 and P603. Correlations for these are undefined.
- `merged.csv` repeats the normal and attack records after numeric dtype normalization;
  it is not an additional independent dataset.

## Decision before model training

Do not train directly on this download. Obtain the official normal-operation file and
P&ID/control documentation, or explicitly document a restricted study on the usable observed
channels. The existing normal-period block can be examined, but missing actuator context
limits a pump-aware graph. Normal-labeled attack-period samples can contain physical recovery.

The generated split is exploratory only: it removes exact duplicates, sorts by time and
uses 70/15/15 elapsed-time boundaries. It is not yet an approved experimental split.
Correlations use up to 50,000 seeded training samples; first differences are calculated at
full resolution before sampling and exclude timestamp discontinuities. Stage overview plots
use separate line segments across discontinuities. These analyses suggest relationships;
they do not identify a complete physical graph.

Recommended initial graph: one node per plant channel, sensor values as reconstruction
outputs, actuator states as context. Keep documented process edges, documented control edges
and learned statistical edges distinguishable. See `graph-design.md` for examples and sources.

## Follow-up preparation

The executable preparation workflow is `python -m swat_gapfill.prepare`.
It removes 495,000 exact repeats and partitions the sorted records at
2015-12-28 10:00:00. The normal-period candidate contains 496,800 rows;
the attack-period normal-labeled partition contains 395,298 rows.
See `reports/swat/preparation/PREPARATION.md` for the period-specific analysis.

Within normal-period training, 24 sensor channels and 20 actuator channels are observed.
All 24 observed sensors vary; 12 actuators vary and eight are constant in training.
The seven unavailable channels are MV101, AIT201, MV201, P201, P202, P204 and MV303.
Use 24 observed sensors as pilot targets. Keep the 51-channel schema for compatibility,
but do not pretend unavailable nodes have known target values. A 44-observed-node pilot
is possible; a full actuator-aware graph still requires the missing original measurements.
The new normal-period split supersedes the earlier mixed-period exploratory split.
