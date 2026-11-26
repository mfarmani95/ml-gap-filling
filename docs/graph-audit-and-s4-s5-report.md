# SWaT graph construction audit, physical graph S4, hybrid graph S5 and controlled reconstruction experiments

Status: 18–19 Nov 2026. This phase covers the graph methodology and the reconstruction comparison only. No physics-informed loss and no attack detection were implemented.

**Data used.**
- Every statistic and every fitted value comes from the 2015 normal-v1 **training** period (84 h).
- The **validation** period (18 h) is used to score the prespecified model comparisons.
- The 2015 **test** period was not read. No attack data was used.
- The 2023 recording had already been used for edge replication in v3. It was not used again here.

Companion documents:
- [edge-analysis-2015-train.md](edge-analysis-2015-train.md): the v3 edge analysis audited here.
- [gnn-gapfill-report.md](gnn-gapfill-report.md): rounds 1–2 of the GNN.

> **Completed 19 November 2026.** All new graph jobs and validation-v3 comparisons are complete. Sections C and D report results and limitations; the final test remains unopened.

<!-- SUMMARY -->

## A. Edge methodology

### A1. What the v3 analysis did correctly

- **Clean statistics.** The warm-up start-up transient is excluded, and every statistic uses the training period only. This removed the start-up artefacts that had produced false RO sign reversals (v3 §1).
- **Gap-relevant measures.** Changes over the gap length (60, 300, 900 s) are used rather than raw levels. The storage form (change of one channel against the mean of another) captures the integral tank–flow relations that change-on-change correlation misses.
- **Actuators included.** Co-switching groups were recognised instead of attributing a shared effect to one device.
- **Effect sizes, not p-values.** With 302,400 strongly autocorrelated rows, any test would call everything significant.
- **Repeatability and replication were checked.** Stability over 14 six-hour blocks, plus replication on a later recording.

These choices remain sound. The audit found five gaps that could change the graph or our conclusions. Each was tested with a dedicated analysis on training data only.

### A2. Gaps found and what the additional analyses showed

**Gap 1 — association is not usefulness for causal reconstruction.** The tiers rank how strongly two channels co-vary. What the model needs is whether a visible source improves an **online** reconstruction of a hidden target, beyond the target's own pre-gap state.

New analysis: [`scripts/audit_edges_2015_train.py`](../scripts/audit_edges_2015_train.py) (`gain`), with the module [`edge_usefulness.py`](../src/swat_gapfill/edge_usefulness.py).
- **Target:** for every target, source and gap length (5 and 15 min), the target's change since its last visible value, x(t) − x(t0−1), at every 10 s inside the gap.
- **Self model:** gap horizon plus the target's pre-gap 60 s slope.
- **Source features:** the source's change since t0−1 and its running integral, for sensors; for actuators, the same two features of the on/open indicator. Only rows up to t are used.
- **Validation:** leave-one-block-out over 6 contiguous 14 h training blocks. Gaps never cross a block boundary.
- **Gain** = 1 − MSE(self + source) / MSE(self), pooled over held-out blocks.
- **Neighbour sets:** the same linear test for the neighbour sets of each graph, and for size-matched random sets. A "stage" version removes every source in the target's stage.

Results (`reports/swat/edge-audit-2015-train/summary_*.csv`, figures `a2`, `a3`):
- **Strength predicts usefulness, but loosely.** Spearman ρ between v3 strength and gain is 0.65 (5 min) and 0.67 (15 min). The strength of a useful pair (gain ≥ 0.05) exceeds that of a non-useful pair 88% of the time (AUC).
- **Most S2 pairs help:** 66 of 80 at 15 min, median gain 0.39. Pairs in neither S2 nor S4 have a median gain of 0.01. However, many useful pairs are in neither graph: 308 useful pairs at 15 min, of which only 66 are in S2 and 43 in S4. Most of the rest are tier-B pairs locked to the operating cycle (see Gap 2).
- **Documented neighbours win for level and flow when one sensor is missing.** In the 15 min single-sensor case, the median gain over the 11 level and flow targets is 0.96 with S4 neighbours, against 0.73 with S2 neighbours. S4 wins on:
  - FIT201: 0.96 vs 0.73, via MV201, P101 and the documented LIT101 balance;
  - FIT601: 0.72 vs 0.00, via the backwash pump and valves;
  - LIT101 and LIT301.

  S2 wins on FIT401 and FIT501, through the RO pressure and flow couplings that the documents do not resolve.
- **The picture reverses when a whole stage is missing.** S4 loses its advantage, because documented neighbours are mostly within the same stage. FIT101's documented neighbours (MV101, LIT101) are both in stage 1, so its gain falls to 0.00, against 0.54 for S2. The median over level and flow targets is S4 0.41, S2 0.47, S2B 0.65 and S5 0.54.
- **More sources can hurt.** Using all channels, or all sensors, gives a negative held-out gain for several targets, as low as −2.2. Drifting analyzers make a linear model extrapolate badly in one held-out block; AIT203, for example, steps from about 466 to 330. The GNN can learn to down-weight such inputs, but this shows that "connect everything" is not free.
- **FIT502, FIT503 and PIT502 cannot be reconstructed from any channel.** The best single-source gain is 0.01–0.04. FIT502 is dominated by fast noise: the std of its 300 s change (0.019) exceeds its own std (0.017), and only 38% of its variance is slow. These channels are practically unobservable at 1 s from the rest of the plant in 2015.

**Gap 2 — search inflation, autocorrelation and shared operating cycles.** Each v3 strength is a maximum over three horizons, 601 lags and two storage forms, computed on strongly autocorrelated, cyclic series. A fixed threshold of 0.3 or 0.5 does not account for that search.

New analysis (`null`): the same strength computed after circularly shifting one channel by at least 3 h. This keeps each series' autocorrelation and destroys real alignment. There are 19 draws per pair, for all 300 sensor pairs and all 275 actuator–sensor pairs (η²). Figure `a1`.
- **All 76 sensor candidates (A, B, C) exceed the maximum of their own null,** and all 12 actuator A/C edges do too. No S2 edge is a pure search artefact.
- **The null is strongly pair-dependent.** Its maximum ranges from about 0.07 to 0.62 (median 0.18). For 66 of the 300 pairs it exceeds 0.3, and for 14 it exceeds 0.5. Those are the stage 1–4 tank and flow pairs, which share the roughly hourly fill cycle: a shifted copy re-aligns with another cycle.
- **The 0.3/0.5 thresholds are therefore loose for the hydraulic chain and strict for the RO cluster.** For example, FIT301–LIT301 has strength 0.66 against a null maximum of 0.58; FIT501–PIT501 has 0.72 against 0.08. A margin over a pair-specific null would be a more defensible threshold.
- **123 non-candidate pairs (strength < 0.3) also beat their null.** Weak but non-random relations exist outside the graph. The fully connected model can use them.

**Interpretation of the associations.** Classified using the documents and the usefulness test:

| Class | Examples | Evidence |
|---|---|---|
| physical storage or transport | FIT101→LIT101, FIT201→LIT301, FIT301→LIT301/LIT401, FIT401→FIT501, FIT501→FIT502/FIT503 | documented, and in S2 or tier B |
| controller feedback | LIT101→P101, LIT301→P101/MV201, LIT401→P302, DPIT301→P602 | documented; the data show threshold switching, with peak responses at the search boundary |
| shared operating cycle (indirect) | LIT101↔LIT401, LIT101↔AIT402/AIT502, the fast parts of AIT402/AIT502 ↔ the tank levels | tier B; fail 2023 replication; high gain in 2015 (0.6–0.7) |
| indirect through a common driver | FIT101–FIT201 and FIT101–FIT301 (storage form across T101 and T301), MV302→FIT201 | S2-only; both ends follow the same transfer cycle |
| undocumented physical coupling | DPIT301–FIT301 (same UF stream), PIT501–PIT503–FIT501 (RO pressure–flow) | S2-only; tap locations not documented |

**Gap 3 — the replication gate treats "untestable" as "failed", and the switch-response cap fires on the wrong condition.** Tier A requires a 2023 value with at least half the 2015 strength. When a channel does not vary in 2023, replication is impossible, and v3 counted that as a failure. Separately, the rule "switch-response evidence is capped at B" was applied whenever switch response was the *larger* of the two actuator measures, even when the state-level η² alone qualified.

Audit (`summary_demoted_actuator_edges.csv`): 18 actuator–sensor pairs have √η² ≥ 0.5 but tier B. They include exactly the relations S2 lacks:

| Pair | η² (2015 train) | 2023 | 2020 | Documented |
|---|---|---|---|---|
| P302→FIT301 | 0.96 | untestable | untestable | C027, S3 Table II |
| P302→DPIT301 | 0.93 | untestable | untestable | C050, S3 Table II |
| MV301→FIT601 | 0.75 | untestable | replicated (0.77) | S3 Table II |
| P602→FIT601 | 0.64 | untestable | replicated (0.63) | C056, S3 Table II |
| MV303→FIT601 | 0.37 | untestable | replicated (0.36) | S3 Table II |

In 2015 P302 is the duty pump: P301 switches only twice. No later recording can confirm or refute these relations, but the documents and on-testbed tests support them. This flaw, not a lack of evidence, is why S2 has no edge into FIT601 and none from P302. 23 actuator B edges are untestable in 2023, and 6 of them replicate in 2020.

**Gap 4 — lag window and delays.** 16 of the 76 sensor candidates have their best 300 s change lag at the ±300 s search boundary. Examples: FIT101–FIT201, LIT101–LIT301/FIT301/DPIT301, LIT301–LIT401, FIT201–LIT401. For storage relations the change-on-change "lag" is not a transport delay: a level integrates a flow, so the cross-correlation is broad and periodic with the fill cycle. Actuator→level peak responses also sit at the 900 s horizon. Consequences:
- **No numerical delay is claimed** for storage or control edges in S4. `delay_evidence` reads "no delay estimate (… at the search boundary)" where that applies.
- **Data-estimated delays are recorded only where the peak is inside the window.** For example: MV101→FIT101 26 s, P101→FIT201 27 s, MV302→FIT301 41 s, P602/MV301/MV303→FIT601 31–32 s, AIT402→AIT502 8 s.
- **For online reconstruction, the useful form of a storage edge is the running integral of the visible source, not a lagged copy.** The usefulness test uses that form. A wider lag search would only find the cycle period, so it was not added.

**Gap 5 — 2023 is no longer an independent test.** 2023 replication decided A versus B for every candidate, so 2023 helped build S2. A later "generalisation to 2023" result for S2 or S5 would be optimistic. It would also be confounded with the 2023 plant configuration, where several 2015 actuators do not vary. Recommendations:
- Describe 2023 as a selection-contaminated replication set.
- Report S4, which uses no 2023 information, as the cleanest external comparison.
- Keep the 4 h 2020 recording, which was not used for any tier decision, for an external check on a fixed graph.

### A3. Actuator groups

The two groups are AG_transfer = {P101, MV201, P203} and AG_backwash = {MV301, P602}. Their members co-switch ≥ 98% within ±10 s in both directions. A group node is appropriate as a *place to attach evidence that cannot be attributed to one member*.

- **No leakage.** Group nodes have no measurement: they are never visible, have value 0 and state "missing". A test checks that their inputs are identical whatever the members' values or masks (`test_group_nodes_carry_no_member_information`). Information reaches a group node only by message passing from members that are visible at that second.
- **Documented edges attach to devices.** In S4 the edges attach to the actual devices (for example P101→FIT201 and P602→FIT601), and the group nodes are kept for compatibility. This duplicates some paths in S5 (a member edge and a group edge to the same target), which is harmless for attention.
- **Not merged across stages.** P205 (co-switching 0.72–0.88) and MV303 (0.5) are correctly not merged. Members of AG_transfer sit in stages 1 and 2. In a stage 1 outage, the visible stage 2 members still carry the shared timing, which is legitimate information.

## B. Graph construction

### B1. Node set and inputs

All scenarios use the same 53 nodes (51 channels and 2 group nodes), the same inputs and the same masks; only the edges differ. A test checks that the node tables are identical.

- **AIT401** is an **input** in every model and is **not scored**. It is excluded only from the v3 ridge and partial-correlation features and from the usefulness sources, because its single 0 → 148.8 jump dominates held-out blocks. This resolves the apparent inconsistency between the two earlier reports.
- **FIT504** (almost constant) is likewise an input but not scored.

### B2. S4: documented physical, process and control graph

Built by [`scripts/build_physical_graph.py`](../scripts/build_physical_graph.py) from:
- `configs/connection_evidence.csv`: 70 catalogued relations with sources S1–S4 (Mathur & Tippenhauer 2016; the SUTD invariant patent; ICSE 2023; iTrust);
- **S3 Table II**: 31 on-testbed intervention tests (actuator settings that drove a sensor high or low; later configuration, MV50x valves dropped);
- **S3 Figure 2**: the stage 4–5 series path FIT401 → UV/dechlorination → cartridge filter → FIT501, with no tank between them.

Duplicates were merged, giving 90 documented directed relations. A relation is included when both endpoints are nodes and vary in 2015 training; an actuator needs at least 10 switches, the same rule as S2. **48 are included; 42 are excluded**, all because an endpoint is constant. The excluded endpoints are P102, P201/P202/P204/P206, P301 (2 switches), P401/P402, P403/P404, UV401, P501 and P601.

The complete record per relation is in `reports/swat/graph-s4-physical/s4_documented_edges.csv`. It holds source, target, relation type, interpretation, physical direction, expected sign, operating condition, documentation and locator, documentary confidence, statistical tier, strength and lag, delay evidence, the S2 overlap, and the inclusion decision with its reason.

| S4 relation type | Edges | Meaning | Examples |
|---|---|---|---|
| `tank_storage` | 6 | inflow raises / outflow lowers the level (integral) | FIT101→LIT101 (+), FIT201→LIT101 (−), FIT201→LIT301 (+), FIT301→LIT301 (−), FIT301→LIT401 (+), FIT401→LIT401 (−) |
| `physical_transport` | 7 | same stream downstream, or a flow split | FIT401→FIT501, FIT501→FIT502, FIT501→FIT503, AIT202→AIT501, AIT402→AIT502, AIT201→AIT503, AIT503→AIT504 |
| `actuator_to_sensor` | 24 | pump or valve state drives a flow, pressure, level or analyzer | MV101→FIT101/LIT101, P101/MV201→FIT201/LIT101/LIT301, P302/MV302→FIT301/DPIT301/LIT301/LIT401, P602/MV301/MV303→FIT601 and →DPIT301, P203→AIT202, P205→AIT203 |
| `control` | 11 | PLC logic: a sensor reading switches an actuator | LIT101→MV101/P101, LIT301→P101/MV201/P302, LIT401→P302, FIT201→P203/P205, AIT202→P203, AIT203→P205, DPIT301→P602 |
| `group_membership` | 5 | representation (same as S2) | |

- **Direction.** Physical or control direction is source → target. The model receives a forward message (target ← source) and, under a separate `_rev` relation with its own weights, a reverse inference message. For example, LIT101 is informed by the state of P101. This does not imply that P101 causes LIT101 through the control edge.
- **Expected signs** are recorded where justified: storage ±, actuator on/open → flow +, acid → pH −, oxidant → ORP +, bisulfite → ORP −. Control edges are threshold relations (hysteresis), with no linear sign.
- **Operating-mode restrictions** come from the catalogue: transfer, filtration, backwash and RO production modes, plus interlocks absent from the data. The S3 tests are compound settings in a later configuration.
- **Statistical support of the included S4 edges:** 14 are tier A, 28 tier B and 6 below C. Most documented relations are strong in 2015 training but became B through the replication gate (Gap 3) or the switch cap.

**Key physical relations recovered that S2 lacks:**
- the backwash chain P602/MV301/MV303 → FIT601, and P602/MV301/MV303 → DPIT301;
- the duty pump P302 → FIT301, DPIT301, LIT301 and LIT401;
- the RO flow split FIT501 → FIT502/FIT503;
- the T101 outflow balance FIT201 → LIT101;
- the controller edges into the transfer and UF pumps.

**Unresolved and unobservable channels:**
- **PIT501/PIT502/PIT503:** pressure-tap locations are not given in any inspected source; S3 Figure 2 shows no PIT. No S4 edge was invented. PIT501 and PIT503 keep their S2 edges in S5. **PIT502 has no neighbour in S2/S4/S5**, and no channel helps reconstruct it (gain ≤ 0.04).
- **FIT502 and FIT503:** documented only through FIT501. Their reconstruction gain from any source is about 0.01, so they are practically unobservable at 1 s (FIT502 is noise-dominated).
- **FIT504, P502, P603 and MV304:** roles or paths are not established. MV304 switches 584 times but has no documented edge.
- **14 constant actuators** cannot be informative in 2015. Their documented relations are listed but excluded.

### B3. S5 and the other scenarios

| Scenario | Evidence edges | Relation types | Parameters (online v2) | Purpose |
|---|---|---|---|---|
| S0 | 0 | self only | 0.27 M | time encoder only |
| S1-random-0 | 44 (S2 rewired) | S2 types; roles **not** preserved | 0.53 M | old random control |
| R-S2-0 | 44 | S2 types, per-relation in/out degree and node roles preserved | 0.53 M | role- and type-preserving random control for S2 |
| S1-full | 2,756 directed | one `full` type | 0.31 M | fully connected |
| S1-full-xbw | S1-full minus the 8 backwash↔FIT601 messages | one type | 0.31 M | edge-removal test |
| S2 | 44 | 3 statistical + membership | 0.53 M | replicated statistical graph |
| S2bw | S2 + P602/MV301/MV303→FIT601 | S2 + `actuator_to_sensor` | 0.60 M | single-hypothesis edge addition |
| S2B | 139 | 4 statistical + membership | 0.60 M | statistical graph with tier B |
| S4 | 48 | 4 documented + membership | 0.60 M | documented graph |
| S5 | 81 (32 statistical only, 34 documented only, 15 both) | 4 documented + 3 statistical + membership | 0.80 M | hybrid, provenance kept per edge |
| R-S5-0 | 81 | S5 types, roles and degrees preserved | 0.80 M | capacity-matched random control for S5 |

**Building S5.** S5 is the union of S2 and S4, after expanding group nodes to their members. A pair present in both keeps its documented type, with provenance "both". S2 edges that attach to group nodes are kept as they are (`reports/swat/graph-s4-physical/S5/edges.csv`: `provenance`, `documentation`, `stat_tier`).

**Random controls.** R-<graph>-<seed> swaps targets between edges of the same relation type. Membership edges are fixed, there are no self-loops, and no new duplicate pair is created. Each node keeps its per-relation in- and out-degree, and an actuator→sensor edge stays actuator→sensor. Small relation types limit the swaps: in R-S5-0, 19 of 81 evidence edges keep their original endpoints. The old S1-random preserved only the total degree and could connect actuator to actuator.

**Parameter counts** grow with the number of relation types, not edges. S1-full has the *fewest* graph parameters. Capacity is controlled by R-S5-0, which has exactly S5's parameter count.

**Figures** (in `reports/swat/graph-s4-physical/figures/`):
- `g1_s4_graph`: S4 by stage, coloured by relation type, with arrows in the physical direction;
- `g2_s5_graph`: S5 coloured by provenance;
- `g3_stage_connectivity_degree`: stage-to-stage edge counts and degree distributions with density (S2 0.036, S2B 0.104, S4 0.038, S5 0.062);
- `g4_target_coverage`: neighbours per scored sensor, with the share from other stages.

Tables in `graph_tables/`:
- `s2_s4_overlap.csv`: 14 shared pairs, 34 added by S4;
- `s2_only_edges.csv`: 32;
- `target_coverage.csv`;
- `stage_connectivity.csv`;
- `degree_by_node.csv`.

![S4](../reports/swat/graph-s4-physical/figures/g1_s4_graph.png)

![S5](../reports/swat/graph-s4-physical/figures/g2_s5_graph.png)

![Structure](../reports/swat/graph-s4-physical/figures/g3_stage_connectivity_degree.png)

<!-- RESULTS -->

## C. Completed reconstruction results — 19 November 2026

All nine new jobs finished 40,000 steps and have complete validation-v3 exports.
The [full report and reproducibility audit](../reports/swat/gnn-results-v3-completed-20261119/REPORT.md)
compares 18 trained models plus two compatible baselines. No test observations,
attack data or new external recording measurements were read. No model was
trained or re-evaluated for this analysis: raw validation sums were reaggregated.

The prespecified primary endpoint is macro nRMSE over 11 level/flow sensors and
5/15-minute single-sensor/stage gaps, scaled by training standard deviations.
All 20 exports have identical scenario/hour/channel counts: 22,178 validation
cases, 23 scored sensors and 18 hourly blocks. Each checkpoint's saved attention
mask matches the reconstructed graph; new jobs also match their saved graph
hashes. Export files lack inference-time weight hashes, so current checkpoint
hashes are snapshots, not retrospective proof of historical inference bytes.

| run | primary_nrmse | overall_nrmse | change_corr_levelflow_long |
| --- | --- | --- | --- |
| v2-on-S0 | 0.6004 | 0.3180 | 0.1838 |
| v2-on-S2 | 0.3996 | 0.2268 | 0.4139 |
| v2-on-S2bw | 0.3164 | 0.1997 | 0.4960 |
| v2-on-S2B | 0.2923 | 0.1749 | 0.4992 |
| v2-on-S4 | 0.2745 | 0.1766 | 0.5127 |
| v2-on-R-S5-0 | 0.4138 | 0.2260 | 0.3801 |
| v2-on-S5 | 0.2938 | 0.1870 | 0.4928 |
| v2-on-S1-full | 0.3311 | 0.1946 | 0.4686 |

**S4 wins the online primary endpoint**, 31.3% below S2 and 17.1% below fully
connected. S2B wins overall online nRMSE (0.1749 vs S4 0.1766). S5 improves on
S2 but is worse than S4 on the online primary endpoint. Distinguish these goals.

Paired 95% hourly-block intervals, difference B−A:

| Contrast | Primary nRMSE difference | 95% interval |
|---|---:|---|
| S4 − S2 | −0.1251 | [−0.1386, −0.1111] |
| S5 − S2 | −0.1058 | [−0.1148, −0.0961] |
| S5 − S4 | +0.0193 | [+0.0113, +0.0272] |
| S5 − R-S5 | −0.1201 | [−0.1590, −0.0727] |
| S2B − S2 | −0.1073 | [−0.1182, −0.0955] |

The intervals resample 18 validation-time blocks (4,000 paired draws). They do
not cover training-seed or rewiring variability. Windows overlap, many contrasts
are reported without multiplicity adjustment, and validation also selects the
checkpoint. These are conditional development results, not final held-out scores.
Some best checkpoints are near/at 40,000 steps; equal budgets do not establish
equal convergence.

### C1. The targeted backwash hypothesis

FIT601 long-gap nRMSE falls 1.1659→0.0900 when backwash edges are added to S2;
S4/S5 reach about 0.095. Removing eight corresponding messages from fully
connected raises FIT601 nRMSE 0.1759→0.2434 and primary error 0.3311→0.3409.
The removal fixes parameter count; the addition introduces a relation type and
extra parameters, so it is not an isolated edge-only capacity control.

Benefits are not universal: FIT503 does not improve, and FIT502/PIT502 remain
weakly reconstructable in this recording/resolution. PIT502 lacks evidence
neighbors in S2/S4/S5, but dense/randomized graphs can connect it without
necessarily supplying useful information.

### C2. Missing actuators change the ranking

On matched 15-minute gap cases, hiding all actuator states raises level/flow
nRMSE 0.2699→0.5918 for S4, versus 0.4002→0.4960 for S2. Hidden-actuator S5
is 0.5597, nearly tied with fully connected 0.5606; that conditional interval
crosses zero. Documentary paths help when their source states are available,
but this advantage is not robust to simultaneous actuator outages. Such outage
training has not been performed here.

### C3. Offline and uncertainty

Offline S4/S5 primary errors are nearly tied (0.2643/0.2654); S5 has lowest
offline overall nRMSE (0.1531). This descriptive near-tie is not an equivalence
test. Online S4 level/flow change correlation is 0.513 versus S2 0.414.
Long-gap nominal 90% coverage is S4 0.907 and S5 0.879; per-channel and outage
coverage must be inspected before claiming calibration.

## D. Recommendations after completion

1. Retain S4 as the online primary candidate, S2B as the statistical expansion,
   and S5 as an offline/overall comparator. No numerical physics loss was used.
2. Replicate training seeds and role-preserving rewirings; add an S4-matched
   capacity control. One graph realization cannot establish a general result.
3. Keep the backwash addition/removal as the clearest engineering hypothesis.
   More statistical edges or the union graph are not automatically better.
4. Study missing actuators and interval coverage explicitly. Outage training,
   relation gating and sensor-only paths are future options, not implemented
   improvements in these runs.
5. Freeze selection before opening the 2015 test. A fixed-graph 2020 check is
   more independent than 2023, which already influenced S2 selection.

![Completed primary comparison](../reports/swat/gnn-results-v3-completed-20261119/figures/v3_primary_endpoint.png)

![Actuator and backwash results](../reports/swat/gnn-results-v3-completed-20261119/figures/actuators_and_backwash.png)

