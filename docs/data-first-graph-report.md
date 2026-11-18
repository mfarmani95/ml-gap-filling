# SWaT graph v2: analysis first, background knowledge second

## Purpose and scope

The goal is to reconstruct missing sensor measurements using each variable's temporal history and information from other variables. SWaT is a water-treatment testbed with six stages: raw-water storage, chemical dosing, ultrafiltration, dechlorination/UV, reverse osmosis (RO), and return/backwash. FIT means flow, LIT tank level, PIT pressure, DPIT differential pressure, AIT a water-quality analyzer, P pump, MV motorized valve. Actuator numbers are categorical state codes, not measured flow rates.

This graph uses the original 51 channels (25 continuous sensors and 26 actuators), with the official 2015 normal v1 recording as its statistical reference: 495,000 uninterrupted one-second observations. It is not a graph over rows/events; one variable is one node. Timestamps and Normal/Attack labels are not nodes. Other releases are retained in the collection but are not pooled into these similarity estimates. No train/test split is introduced.

**The construction order is now explicit:** (1) build and export a data-only graph from statistical analysis; (2) add separately typed documentary relationships and candidate balance contexts. Documents do not select stage-1 pairs. A weak measured correlation does not erase a documented control relationship added at stage 2. The earlier documentary-first v1 graph remains preserved as a historical comparison.

## Implemented stages and exact counts

| stage | nodes | statistical_pairs | documentary_relations | messages | components | temporal_only | validated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| data_only | 51 | 11 | 0 | 73 | 40 | 34 | True |
| data_plus_knowledge | 55 | 11 | 39 | 179 | 12 | 10 | True |

The data-only intermediate contains 51 measured-variable nodes, self-messages and analysis-selected sensor pairs. Actuators remain present even when no stage-1 statistical edge is selected for them. The augmented graph adds four unmeasured balance-context nodes and 39 qualitative documentary dependencies. Each selected pair contributes two inference messages. Contexts add 24 membership messages, and the four new context nodes each get a self-message. Counts refer to model information exchange, not pipe counts.

## Variable inventory and physical meaning

This is the current source-backed dictionary; release-specific details still need verification. AIT analyzers measure different properties, not interchangeable chemistry variables. The spatial flags mean at least one non-self message exists at that stage, not that a physical connection is proved.

| channel | stage | kind | physical_meaning | reference_unique | data_spatial | augmented_spatial |
| --- | --- | --- | --- | --- | --- | --- |
| FIT101 | 1 | sensor | Raw-water inlet flow measurement | 2773 | False | True |
| LIT101 | 1 | sensor | Water level in raw-water tank T101 | 9590 | True | True |
| MV101 | 1 | actuator | Valve regulating raw-water inflow to T101 | 3 | False | True |
| P101 | 1 | actuator | Raw-water transfer pumps: T101 through chemical dosing toward T301 | 2 | False | True |
| P102 | 1 | actuator | Raw-water transfer pumps: T101 through chemical dosing toward T301 | 1 | False | True |
| AIT201 | 2 | sensor | Conductivity measurement associated with dissolved salts; not direct NaCl concentration | 504 | True | True |
| AIT202 | 2 | sensor | pH measurement associated with acid dosing | 1656 | True | True |
| AIT203 | 2 | sensor | Oxidation-reduction potential (ORP), associated with oxidizing chemical dosing | 5520 | True | True |
| FIT201 | 2 | sensor | Flow along the transfer/dosing line toward T301 | 2870 | True | True |
| MV201 | 2 | actuator | Valve controlling admission of water to UF feed tank T301 | 3 | False | True |
| P201 | 2 | actuator | NaCl dosing pump pair | 1 | False | True |
| P202 | 2 | actuator | NaCl dosing pump pair | 1 | False | True |
| P203 | 2 | actuator | HCl dosing pump pair | 2 | False | True |
| P204 | 2 | actuator | HCl dosing pump pair | 1 | False | False |
| P205 | 2 | actuator | NaOCl dosing pump pair | 2 | False | True |
| P206 | 2 | actuator | NaOCl dosing pump pair | 1 | False | False |
| DPIT301 | 3 | sensor | Pressure difference across UF membrane: hydraulic resistance/fouling indicator | 4854 | True | True |
| FIT301 | 3 | sensor | Flow measurement in UF subsystem | 6220 | True | True |
| LIT301 | 3 | sensor | Water level in UF feed tank T301 | 9090 | True | True |
| MV301 | 3 | actuator | Valve used in UF backwash sequence | 3 | False | True |
| MV302 | 3 | actuator | Valve on UF outlet path toward dechlorination | 3 | False | True |
| MV303 | 3 | actuator | Valve controlling UF backwash path | 3 | False | True |
| MV304 | 3 | actuator | Valve controlling UF backwash drain | 3 | False | False |
| P301 | 3 | actuator | UF feed/transfer pumps moving water from T301 through UF toward T401 | 2 | False | True |
| P302 | 3 | actuator | UF feed/transfer pumps moving water from T301 through UF toward T401 | 2 | False | True |
| AIT401 | 4 | sensor | Water-hardness analyzer associated with RO feed stage | 37 | False | False |
| AIT402 | 4 | sensor | ORP-related dechlorination quality analyzer | 2026 | True | True |
| FIT401 | 4 | sensor | Flow measurement in RO feed/dechlorination line | 661 | True | True |
| LIT401 | 4 | sensor | Water level in RO feed tank T401 | 10604 | True | True |
| P401 | 4 | actuator | RO feed pumps supplying UV/dechlorination and downstream RO | 1 | False | True |
| P402 | 4 | actuator | RO feed pumps supplying UV/dechlorination and downstream RO | 2 | False | True |
| P403 | 4 | actuator | Sodium bisulfite chemical dosing pump pair for dechlorination | 1 | False | True |
| P404 | 4 | actuator | Sodium bisulfite chemical dosing pump pair for dechlorination | 1 | False | True |
| UV401 | 4 | actuator | Operating state of ultraviolet dechlorination unit | 2 | False | True |
| AIT501 | 5 | sensor | pH of RO feed water | 756 | False | False |
| AIT502 | 5 | sensor | ORP of RO feed water; chemical-quality proxy, not salt concentration | 1986 | True | True |
| AIT503 | 5 | sensor | Conductivity of RO feed water | 753 | True | True |
| AIT504 | 5 | sensor | Conductivity of RO permeate/product water | 264 | False | False |
| FIT501 | 5 | sensor | RO inlet flow measurement | 643 | True | True |
| FIT502 | 5 | sensor | RO permeate/product flow measurement | 1094 | False | True |
| FIT503 | 5 | sensor | RO reject/concentrate flow measurement | 264 | False | True |
| FIT504 | 5 | sensor | RO-associated flow measurement; precise recirculation branch pending tag sheet | 202 | False | False |
| P501 | 5 | actuator | RO booster pump subsystem; individual pair arrangement needs tag sheet | 2 | False | True |
| P502 | 5 | actuator | RO booster pump subsystem; individual pair arrangement needs tag sheet | 1 | False | False |
| PIT501 | 5 | sensor | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | 880 | True | True |
| PIT502 | 5 | sensor | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | 89 | False | False |
| PIT503 | 5 | sensor | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | 782 | True | True |
| FIT601 | 6 | sensor | Backwash subsystem flow measurement | 3533 | True | True |
| P601 | 6 | actuator | Transfer from permeate storage back toward raw-water storage | 1 | False | True |
| P602 | 6 | actuator | Pump delivering stored backwash water to clean UF membranes | 2 | False | True |
| P603 | 6 | actuator | Stage-6 pump-state channel; implemented function not established | 1 | False | False |

## Cosine analysis: definition, preprocessing and interpretation

For two channel histories x and y, cosine = Σ(x·y)/(sqrt(Σx²)·sqrt(Σy²)). It compares orientation of time-series vectors. +1 means aligned, −1 opposed, and 0 orthogonal. This is not a learned embedding similarity. Cross-channel units do not require concatenating channels into a shared physical unit: multiplicative scaling cancels, but additive offsets do not.

Four matrices were calculated for all **300 continuous-sensor pairs**:

1. **Raw level cosine:** original readings. Reported for diagnosis only; excluded from selection because positive offsets can inflate similarity.
2. **Centered level cosine:** subtract each sensor's mean, then cosine. This is exactly Pearson correlation, so it adds no independent vote beyond Pearson. Z-scoring each sensor gives the same cosine.
3. **Raw change cosine:** cosine of one-second increments x(t)−x(t−1), with no extra centering. This removes baseline levels but can miss delayed effects.
4. **Centered change cosine:** centered increments. This equals first-difference Pearson correlation. At a nonzero lag, separately centering the overlapping change vectors gives the dense lagged-change correlation already used in our analysis.

A concrete offset example in this recording is **AIT202 / PIT501**: raw cosine is 0.998, but centered cosine is -0.002. The raw alignment largely disappears after removing offsets; raw cosine alone would therefore be misleading as a connection rule.

![Raw cosine](../reports/swat/relationships/comprehensive/cosine/raw_level_cosine.png)

![Centered cosine](../reports/swat/relationships/comprehensive/cosine/centered_level_cosine.png)

![Change cosine](../reports/swat/relationships/comprehensive/cosine/raw_change_cosine.png)

Centered cosine is recomputed after **local centering within each six-hour block**. There are 23 usable blocks; the last partial block is retained because it exceeds 3,600 samples. The analysis independently verifies the centered-cosine/Pearson identities to numerical precision. Constant/zero-energy centered vectors are undefined, not zero. No missing values are imputed. Arbitrary categorical actuator codes are not fed into a cosine calculation.

## Stage 1: precisely when do we select a data connection?

Two alternative evidence routes are allowed. A pair is included if **the lag rule OR the centered-level cosine rule passes every check**. If both pass, there is one pair carrying both evidence flags, not duplicated edges or a larger weight. Absolute scores allow both positive and negative associations; the sign is retained as evidence, not discarded or treated as negative similarity failure.

| Check | Lagged-change route | Centered-level cosine route |
| --- | --- | --- |
| Full-recording strength | absolute best lagged-change r ≥ 0.15 | absolute centered cosine ≥ 0.80 |
| Typical six-hour strength | absolute block median r ≥ 0.15 | absolute block median centered cosine ≥ 0.80 |
| Valid blocks | ≥ 10 | ≥ 10 |
| Sign agreement with full recording | ≥ 80% of valid blocks | ≥ 90% of valid blocks |
| Lag search | 0–300 s in both orientations; reject peak at 300 s | zero lag only |
| Existing actuator-conditioned sign-reversal flags | must be zero | must be zero |
| Raw cosine | does not select an edge | does not select an edge |

Lagged-change analysis compares Δx(t) with Δy(t+k), using only their overlap. Every whole-second lag up to 300 seconds is searched in both directions, and maximum absolute correlation chooses a candidate orientation and lag. **Stability is now recomputed for all 300 sensor pairs**, rather than inheriting the earlier strongest-pair shortlist. Within each six-hour block, the selected full-period lag is held fixed and both overlapping change vectors are locally centered. This checks repeatability of that selected lag, not independent discovery of the same peak in every block.

The state sign-reversal flags come from the previous actuator-conditioned **reading-level** correlation analysis. They are a conservative confounding warning; they do not directly establish a reversal of the lagged-change effect. A zero flag means no reversal was detected under those tests, not all conceivable modes have been checked. Strong flagged pairs are deferred for a state-aware graph rather than declared physically disconnected.

### Why these cutoffs, and what do they justify?

The 0.15 change cutoff retains modest repeatable incremental relationships that are weaker than operating-level correlations. It continues the previous EDA screen; it is a design choice, not a universal statistical significance threshold. The stricter 0.80 level cutoff limits additions based only on similar slow operating patterns. For two unit vectors it corresponds to an angle of about 36.9° for positive alignment (or strong opposite alignment when negative). Neither cutoff establishes causality or hydraulic adjacency.

Ten blocks require recurrence across multiple windows; 80%/90% sign agreement reduces reliance on an association whose sign frequently changes. Local centering and state flags help expose regime effects, but cannot eliminate shared controllers, slow trends or common causes. The block thresholds are deliberately inspectable and configurable in configs/data_first_graph_policy.json. They are **provisional hypotheses**, not tuned optimum values, p-values, probabilities or physical coefficients. Time autocorrelation means the 495,000 rows cannot be treated as that many independent experiments.

The threshold sensitivity below varies the change block-median cutoff from 0.10 to 0.30 and the full/block level-cosine cutoff from 0.60 to 0.95. Other criteria stay fixed, including the full lag-strength minimum 0.15 and sign/state checks. It measures graph sparsity sensitivity, not gap-filling performance. Thresholds should ultimately be selected on training/validation gaps, then assessed on held-out data.

![Threshold sensitivity](../reports/swat/graph-data-first-2015-v2/threshold_sensitivity.png)

| lag_block_threshold | cosine_threshold | lag_pairs | cosine_pairs | union_pairs |
| --- | --- | --- | --- | --- |
| 0.1 | 0.8 | 10 | 3 | 11 |
| 0.15 | 0.6 | 9 | 3 | 11 |
| 0.15 | 0.7 | 9 | 3 | 11 |
| 0.15 | 0.8 | 9 | 3 | 11 |
| 0.15 | 0.9 | 9 | 2 | 10 |
| 0.15 | 0.95 | 9 | 2 | 10 |
| 0.2 | 0.8 | 5 | 3 | 7 |
| 0.25 | 0.8 | 4 | 3 | 6 |
| 0.3 | 0.8 | 3 | 3 | 5 |

## Every stage-1 selected pair

| ID | pair | lag_rule | cosine_rule | lag_s | change_r | lag_block_median | centered_cosine | cosine_block_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D001 | LIT101 ↔ LIT401 | True | False | 0 | -0.211 | -0.240 | -0.163 | -0.746 |
| D002 | AIT201 ↔ FIT201 | True | False | 2 | 0.174 | 0.169 | 0.003 | -0.027 |
| D003 | AIT202 ↔ AIT203 | True | False | 6 | -0.349 | -0.273 | 0.365 | -0.925 |
| D004 | AIT203 ↔ FIT201 | True | False | 8 | 0.398 | 0.581 | 0.129 | 0.941 |
| D005 | DPIT301 ↔ AIT503 | True | False | 266 | -0.177 | -0.172 | 0.053 | 0.104 |
| D006 | FIT301 ↔ FIT601 | True | False | 19 | -0.356 | -0.347 | -0.212 | -0.201 |
| D007 | LIT301 ↔ LIT401 | True | False | 298 | 0.153 | 0.159 | 0.672 | 0.415 |
| D008 | AIT402 ↔ AIT502 | False | True | 185 | 0.026 | 0.016 | 0.980 | 0.957 |
| D009 | FIT401 ↔ FIT501 | False | True | 0 | 0.414 | 0.119 | 1.000 | 0.822 |
| D010 | AIT503 ↔ FIT601 | True | False | 252 | 0.183 | 0.181 | -0.040 | -0.116 |
| D011 | PIT501 ↔ PIT503 | True | True | 0 | 0.664 | 0.356 | 0.999 | 0.991 |

The cosine route selects 3 pairs before overlap with the lag route. A zero-lag pair has no temporal ordering. A lag-only interpretation uses the lag_source/lag_target fields in data_pair_selection_audit.csv; a cosine-only edge does not inherit a direction or delay from a failed lag candidate. The table shows candidate lag diagnostics even when lag_rule is false. Messages retain the appropriate statistical_level or statistical_change relation type.

The two directions let observed values help reconstruct either endpoint; they do not imply reciprocal physical causation. No score is used as a fixed attention weight. The future temporal encoder must control what timestamps are accessible; a reverse spatial message never authorizes future data in online inference.

Other comprehensive analyses provide diagnostics rather than extra independent votes: Spearman ranks/dendrograms, regularized partial correlation, nonlinear information with shifted controls, conditional analysis, actuator Cramér's V/eta-squared, transitions and cross-release comparisons. Their metrics remain in the pair audit. In particular, shifted-control information is not a mandatory gate in v2; some selected change relationships may have weak nonlinear level evidence. There is no rule saying that passing any one of every available analysis is sufficient.

**Categorical limitation:** stage 1 currently selects continuous-sensor pairs only. State associations and transition profiles are retained for review, but we have not invented universal comparable cosine scores or unvalidated actuator thresholds. All 26 actuator nodes are retained. Stage-2 documentary edges supply supported control context; a later empirical actuator rule should specify state occupancy, event counts and co-switch treatment before use.

## Stage 2: background knowledge adds other connection types

Documents add qualitative control/process dependencies independently of statistical strength. For example, tank-level participation in a valve command is a control edge; a valve-to-flow relationship concerns process response. These may aid reconstruction even if an actuator was constant in this recording or an interlock rarely fired. Documents can also corroborate a data-selected pair; such overlap is reported below, while distinct relation types and evidence IDs are retained.

We retain 39 explicit dependencies whose endpoints are observed and whose catalogue row has no flagged source-expression typo. Ten of these were previously blocked by missing channels: C001, C002, C007, C010, C011, C014–C017 and C053. Five ambiguous expressions (C018–C021, C039) remain excluded. The other 26 catalogue rows are inferred physical projections and remain hypotheses; **v2 does not automatically add them to force connectivity**.

Source registry:

| source_id | title | url | scope | limitation |
| --- | --- | --- | --- | --- |
| S1 | Mathur and Tippenhauer: SWaT testbed (2016) | https://research.scy-phy.net/swat.pdf | Figure 2; Section II | Overview; incomplete tag coverage; units and thresholds require independent checking |
| S2 | SUTD invariant-generation disclosure US20200311283A1 | https://patents.google.com/patent/US20200311283A1/en | Tables 5 and 6; component descriptions | Some published expressions have obvious transcription errors; use qualitative dependencies only; validate 2015 PLC logic |
| S3 | Finding Causally Different Tests for an Industrial Control System (ICSE 2023) | https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf | Figure 2; Section II discussion of UF interventions | Depicts a later configuration with additional tags; verify compatibility with December 2015 |
| S4 | iTrust SWaT physical process | https://www.sutd.edu.sg/itrust/swat/ | Physical process description and block diagram link | Current architecture, not a complete 2015 P&ID |

The included edges primarily draw explicit dependencies from S2 and S3. S1/S4 give process context rather than independently verifying every included pair. Earlier/later published configurations are not guaranteed to match December 2015. Source claims are used qualitatively; exact PLC thresholds, state codes and executable gates remain unverified where noted.

| connection_id | source_channel | target_channel | relationship | source_id | source_locator | data_pair_overlap |
| --- | --- | --- | --- | --- | --- | --- |
| C001 | MV101 | FIT101 | actuator_flow | S2 | Table 5, rows 1-2 | False |
| C002 | LIT101 | MV101 | control | S2 | Table 6, row 1 | False |
| C003 | LIT101 | P101 | control | S2 | Table 6, row 3 | False |
| C004 | LIT101 | P102 | control | S2 | Table 6, row 3 | False |
| C005 | LIT301 | P101 | control | S2 | Table 6, rows 3 and 5 | False |
| C006 | LIT301 | P102 | control | S2 | Table 6, rows 3 and 5 | False |
| C007 | LIT301 | MV201 | control | S2 | Table 6, row 7 | False |
| C010 | FIT201 | P201 | control | S2 | Table 6, row 10 | False |
| C011 | FIT201 | P202 | control | S2 | Table 6, row 10 | False |
| C012 | FIT201 | P203 | control | S2 | Table 5, row 7 | False |
| C013 | FIT201 | P205 | control | S2 | Table 5, row 7 | False |
| C014 | AIT201 | P201 | control | S2 | Table 6, row 11 | False |
| C015 | AIT201 | P202 | control | S2 | Table 6, row 11 | False |
| C016 | AIT503 | P201 | control | S2 | Table 6, row 13 | False |
| C017 | AIT503 | P202 | control | S2 | Table 6, row 13 | False |
| C022 | LIT301 | P301 | control | S2 | Table 5, row 9; Table 6, row 21 | False |
| C023 | LIT301 | P302 | control | S2 | Table 5, row 9; Table 6, row 21 | False |
| C024 | LIT401 | P301 | control | S2 | Table 6, row 21 | False |
| C025 | LIT401 | P302 | control | S2 | Table 6, row 21 | False |
| C026 | P301 | FIT301 | actuator_flow | S2 | Table 5, row 8 | False |
| C028 | LIT401 | P401 | control | S2 | Table 6, row 23 | False |
| C029 | LIT401 | P402 | control | S2 | Table 6, row 23 | False |
| C030 | P401 | FIT401 | actuator_flow | S2 | Table 6, row 25 | False |
| C031 | P402 | FIT401 | actuator_flow | S2 | Table 6, row 25 | False |
| C032 | FIT401 | UV401 | control | S2 | Table 6, row 25 | False |
| C033 | FIT401 | P403 | control | S2 | Table 6, rows 27 and 29 | False |
| C034 | FIT401 | P404 | control | S2 | Table 6, rows 27 and 29 | False |
| C035 | AIT402 | P403 | control | S2 | Table 6, rows 27 and 29 | False |
| C036 | AIT402 | P404 | control | S2 | Table 6, rows 27 and 29 | False |
| C037 | UV401 | P501 | control | S2 | Table 6, row 33 | False |
| C038 | FIT401 | P501 | control | S2 | Table 6, row 35 | False |
| C040 | LIT101 | P601 | control | S2 | Table 6, row 37 | False |
| C041 | AIT202 | P601 | control | S2 | Table 6, rows 37 and 40 | False |
| C049 | P301 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | False |
| C050 | P302 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | False |
| C051 | MV301 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | False |
| C052 | MV302 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | False |
| C053 | MV303 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | False |
| C054 | P602 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | False |

Each documentary row produces forward and separately labeled reverse-inference messages. Full URLs, conditions and verification requirements are retained in knowledge_additions.csv and graph.json. An overlap is additional provenance/relation semantics, not an independent statistical confirmation. Whether these extra message types improve prediction must be tested.

Candidate balance membership is explicit:

| context | equipment | members | unresolved_paths | needed |
| --- | --- | --- | --- | --- |
| factor:K1 | T101 | LIT101 (level); FIT101 (inflow); FIT201 (outflow) | P601 return; maintenance drain | Tank geometry/learned scale; units; return measurement and maintenance exclusion |
| factor:K2 | T301 | LIT301 (level); FIT201 (inflow); FIT301 (outflow) | mode-dependent branches | Confirm FIT301 is valid tank-outflow proxy in selected mode; units and storage scale |
| factor:K3 | T401 | LIT401 (level); FIT301 (inflow); FIT401 (outflow) | UF branches/backwash | Confirm net UF inflow; units; geometry/scale and delay |
| factor:K4 | RO | FIT501 (inflow); FIT502 (outflow); FIT503 (outflow) | FIT504 unresolved recirculation | Resolve all meter boundaries and bypass/recirculation; no flow-sum equality yet |

Four additional context nodes group level/inflow/outflow channels for T101, T301, T401 and RO. They are architectural representations of candidate balance groups, with no measured history or target value. They preserve unmeasured-path warnings. All numerical physics losses stay disabled: a context connection does not implement mass conservation.

## Current connectivity, physics limits and work remaining

Final temporal-only variables: **P204, P206, MV304, AIT401, AIT501, AIT504, FIT504, P502, PIT502, P603**. They have self/history information but no spatial neighbors under these rules. The final weakly connected components are:

1. AIT201, AIT202, AIT203, AIT402, AIT502, AIT503, DPIT301, FIT101, FIT201, FIT301, FIT401, FIT501, FIT502, FIT503, FIT601, LIT101, LIT301, LIT401, MV101, MV201, MV301, MV302, MV303, P101, P102, P201, P202, P203, P205, P301, P302, P401, P402, P403, P404, P501, P601, P602, UV401, factor:K1, factor:K2, factor:K3, factor:K4
2. PIT501, PIT503
3. AIT401
4. AIT501
5. AIT504
6. FIT504
7. MV304
8. P204
9. P206
10. P502
11. P603
12. PIT502

Graph disconnection is an evidence/selection limitation, not evidence that the plant is physically disconnected. Specific unresolved items remain pressure-tap locations (including PIT502), FIT504 recirculation/bypass boundaries, AIT401 sampling location, P502 duty arrangement, P603 role, and exact backwash routing/MV304 ports. Constant pumps provide no switching-effect evidence. Documents and process diagrams must resolve locations; cosine cannot locate a pressure tap.

For tank physics, A(h)·dh/dt = ΣQin − ΣQout + Qunmeasured,net requires geometry, calibration, compatible units, verified boundaries and mode logic. Pump codes are not flow rates. FIT504's RO boundary and recycle/return paths remain unresolved. Numerical conservation penalties remain off until one control volume at a time is calibrated and validated.

Next steps:

1. Review threshold sensitivity and the complete per-pair pass/fail reasons. Decide whether a weaker or denser statistical graph is worth comparing; do not claim the current thresholds are optimal.
2. Verify release-specific tag locations, chemical assignments, ambiguous PLC expressions, pressure/flow bridges and balance boundaries. Record source locators for every promoted relationship.
3. Decide the split and artificial-gap scenarios later. Recompute scaling/means, similarities and graph selection using training data only. This EDA used the full reference, so evaluating those same design decisions on a purported untouched test subset without redesign would overstate independence.
4. Implement a temporal encoder with per-channel scaling, categorical embeddings, observation masks and elapsed-time information; temporal attention alone does not fix differing physical units. Then implement relation-aware graph attention and explicit offline/online temporal masking.
5. Compare temporal-only, data-only, data-plus-knowledge and eventually verified-physics variants under identical gaps. Use per-sensor error, gap length, multi-sensor gaps, regime changes and mode-dependent behavior. Cosine/attention scores are not causal strengths.

## Figures, audit files and reproduction

![Data-only graph](../reports/swat/graph-data-first-2015-v2/data_only/graph_grouped.png)

![Data plus knowledge](../reports/swat/graph-data-first-2015-v2/data_plus_knowledge/graph_grouped.png)

Blue edges represent documentary relationships, green statistical relationships, purple candidate context membership. Mixed bundles are gray. Numbers count displayed cross-group relationships, not strength or water flow. Within-stage connections are in stage_details.pdf. Reverse-inference/self messages are omitted from drawings, retained in exports. Red outlines identify temporal-only variables.

- data_pair_selection_audit.csv: all 300 sensor pairs with raw/centered/change cosine, lag/stability evidence, both rule decisions and every failed check.
- all_1275_pair_decisions.csv: full catalogue, including an explicit categorical-not-selected explanation where this version has no rule.
- selected_data_relationships.csv: exact stage-1 pair ledger, with both evidence flags on overlaps.
- knowledge_additions.csv: all stage-2 documentary rows, citations, conditions and data-pair overlap.
- deferred_catalogue_relationships.csv: every omitted catalogue relationship and verification notes.
- threshold_sensitivity.csv and figures: 25 configurations; diagnostic, not trained performance.
- data_only/ and data_plus_knowledge/: graph.json, nodes.csv, message_edges.csv, named_neighbors.csv, graph_arrays.npz, adjacency and grouped/detail plots (PNG/SVG/PDF). Arrays contain source/destination indices, relation IDs and a 25-sensor output mask; keep JSON for evidence and conditions. This mask is not an evaluation gap mask.
- validation.json: export checks and unchanged historical artifact hashes.

Reproduce, after the prior audit and comprehensive artifacts exist:

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_cosine.py
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/build_data_first_swat_graph.py
```

These scripts do not split data, interpolate missing readings, fit a model or enable a numerical physics loss. Historical v1 graphs remain available for comparison.
