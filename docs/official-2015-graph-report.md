> Historical v1 design. The current workflow is documented in the [data-first v2 report](data-first-graph-report.md): statistical graph first, then background knowledge, including cosine analysis and explicit thresholds.

# SWaT gap-filling graph: construction, evidence and remaining work

This report describes an implemented, reproducible **exploratory graph for reconstructing missing sensor readings**. It introduces the dataset, enumerates every connection and distinguishes documented process relationships from statistical information paths. The primary artifact is `hybrid/graph.json`; the arrays are `hybrid/graph_arrays.npz`. This is a graph design, not a trained or evaluated gap-filling model.

## 1. Dataset and research objective

SWaT is a six-stage water-treatment testbed: raw-water storage, chemical dosing, ultrafiltration, dechlorination/UV, reverse osmosis (RO), and return/backwash operations. Instruments record flow (FIT), tank level (LIT), pressure (PIT), differential pressure (DPIT), and water-quality analyzer readings (AIT). P tags are pumps, MV tags are motorized valves, and UV401 is a UV unit. Numeric actuator codes represent categories, not continuous flow rates.

The graph covers the original **51 channels: 25 continuous sensor targets and 26 actuator context channels**. Reference observations are official **2015 normal v1**, 495,000 samples at one-second intervals. Timestamp and Normal/Attack labels are not process nodes. The wider multi-release collection remains intact; this graph is specifically scoped to these 51 channels and this reference audit. It does not assert all releases have identical topology or units.

Gap filling means using a channel's observed history and relevant neighboring channels to reconstruct hidden measurements. Later evaluation must hide known observations and compare reconstruction with their withheld true values. Real missing values have no direct ground truth. No train/test split, synthetic gaps, normalization fit, model training or performance claim is introduced here.

## 2. Progress from the historical graph

The older Kaggle-derived conservative graph had 44 variable nodes, four context nodes, 29 catalogue relationships and 130 typed messages. Its omitted channels were MV101, MV201, MV303, AIT201, P201, P202 and P204. All are observed in official 2015 v1. Ten documentary relationships blocked by their unavailable endpoints are now restored; documentary relations increase from 29 to 39.

P201, P202 and P204 are present but constant. Eleven actuators in total are constant in this recording: P102, P201, P202, P204, P206, P401, P403, P404, P502, P601, P603. A constant actuator may carry operating context and retain a published connection, but this recording cannot identify the effect of switching it.

## 3. Implemented graph variants

| variant | variables | contexts | catalogue_relations | statistical_pairs | typed_messages | components | temporal_only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| documentary | 51 | 4 | 39 | 0 | 157 | 17 | 15 |
| hybrid | 51 | 4 | 39 | 9 | 175 | 14 | 11 |
| exploratory | 51 | 4 | 52 | 9 | 201 | 11 | 8 |

**Documentary** is the official-data baseline: 39 explicit documentary relationships. **Hybrid** is the primary exploratory graph: documentary plus the statistically screened sensor pairs listed below. **Exploratory** adds the historical builder's storage, quality-transport, membrane-quality and RO coupling projections, now with all endpoints available. These orange projected edges are physical hypotheses, not newly verified facts. Their complete evidence rows are exported in exploratory/selected_catalogue_relationships.csv. Actuator-flow and chemical-response projections remain excluded by this comparison profile.

All variants contain 55 nodes. Relationship counts differ from message counts: each selected pair contributes a forward message and a separately typed reverse-inference message; four context groups contribute 24 membership messages; all 55 nodes retain self-messages. Parallel messages of different relation types are preserved. Counts are not counts of pipes.

## 4. Nodes and physical meanings

| channel | stage | kind | reference_unique | physical_meaning | spatial_status |
| --- | --- | --- | --- | --- | --- |
| FIT101 | 1 | sensor | 2773 | Raw-water inlet flow measurement | has spatial neighbors |
| LIT101 | 1 | sensor | 9590 | Water level in raw-water tank T101 | has spatial neighbors |
| MV101 | 1 | actuator | 3 | Valve regulating raw-water inflow to T101 | has spatial neighbors |
| P101 | 1 | actuator | 2 | Raw-water transfer pumps: T101 through chemical dosing toward T301 | has spatial neighbors |
| P102 | 1 | actuator | 1 | Raw-water transfer pumps: T101 through chemical dosing toward T301 | has spatial neighbors |
| AIT201 | 2 | sensor | 504 | Conductivity measurement associated with dissolved salts; not direct NaCl concentration | has spatial neighbors |
| AIT202 | 2 | sensor | 1656 | pH measurement associated with acid dosing | has spatial neighbors |
| AIT203 | 2 | sensor | 5520 | Oxidation-reduction potential (ORP), associated with oxidizing chemical dosing | has spatial neighbors |
| FIT201 | 2 | sensor | 2870 | Flow along the transfer/dosing line toward T301 | has spatial neighbors |
| MV201 | 2 | actuator | 3 | Valve controlling admission of water to UF feed tank T301 | has spatial neighbors |
| P201 | 2 | actuator | 1 | NaCl dosing pump pair | has spatial neighbors |
| P202 | 2 | actuator | 1 | NaCl dosing pump pair | has spatial neighbors |
| P203 | 2 | actuator | 2 | HCl dosing pump pair | has spatial neighbors |
| P204 | 2 | actuator | 1 | HCl dosing pump pair | temporal only |
| P205 | 2 | actuator | 2 | NaOCl dosing pump pair | has spatial neighbors |
| P206 | 2 | actuator | 1 | NaOCl dosing pump pair | temporal only |
| DPIT301 | 3 | sensor | 4854 | Pressure difference across UF membrane: hydraulic resistance/fouling indicator | has spatial neighbors |
| FIT301 | 3 | sensor | 6220 | Flow measurement in UF subsystem | has spatial neighbors |
| LIT301 | 3 | sensor | 9090 | Water level in UF feed tank T301 | has spatial neighbors |
| MV301 | 3 | actuator | 3 | Valve used in UF backwash sequence | has spatial neighbors |
| MV302 | 3 | actuator | 3 | Valve on UF outlet path toward dechlorination | has spatial neighbors |
| MV303 | 3 | actuator | 3 | Valve controlling UF backwash path | has spatial neighbors |
| MV304 | 3 | actuator | 3 | Valve controlling UF backwash drain | temporal only |
| P301 | 3 | actuator | 2 | UF feed/transfer pumps moving water from T301 through UF toward T401 | has spatial neighbors |
| P302 | 3 | actuator | 2 | UF feed/transfer pumps moving water from T301 through UF toward T401 | has spatial neighbors |
| AIT401 | 4 | sensor | 37 | Water-hardness analyzer associated with RO feed stage | temporal only |
| AIT402 | 4 | sensor | 2026 | ORP-related dechlorination quality analyzer | has spatial neighbors |
| FIT401 | 4 | sensor | 661 | Flow measurement in RO feed/dechlorination line | has spatial neighbors |
| LIT401 | 4 | sensor | 10604 | Water level in RO feed tank T401 | has spatial neighbors |
| P401 | 4 | actuator | 1 | RO feed pumps supplying UV/dechlorination and downstream RO | has spatial neighbors |
| P402 | 4 | actuator | 2 | RO feed pumps supplying UV/dechlorination and downstream RO | has spatial neighbors |
| P403 | 4 | actuator | 1 | Sodium bisulfite chemical dosing pump pair for dechlorination | has spatial neighbors |
| P404 | 4 | actuator | 1 | Sodium bisulfite chemical dosing pump pair for dechlorination | has spatial neighbors |
| UV401 | 4 | actuator | 2 | Operating state of ultraviolet dechlorination unit | has spatial neighbors |
| AIT501 | 5 | sensor | 756 | pH of RO feed water | temporal only |
| AIT502 | 5 | sensor | 1986 | ORP of RO feed water; chemical-quality proxy, not salt concentration | temporal only |
| AIT503 | 5 | sensor | 753 | Conductivity of RO feed water | has spatial neighbors |
| AIT504 | 5 | sensor | 264 | Conductivity of RO permeate/product water | temporal only |
| FIT501 | 5 | sensor | 643 | RO inlet flow measurement | has spatial neighbors |
| FIT502 | 5 | sensor | 1094 | RO permeate/product flow measurement | has spatial neighbors |
| FIT503 | 5 | sensor | 264 | RO reject/concentrate flow measurement | has spatial neighbors |
| FIT504 | 5 | sensor | 202 | RO-associated flow measurement; precise recirculation branch pending tag sheet | temporal only |
| P501 | 5 | actuator | 2 | RO booster pump subsystem; individual pair arrangement needs tag sheet | has spatial neighbors |
| P502 | 5 | actuator | 1 | RO booster pump subsystem; individual pair arrangement needs tag sheet | temporal only |
| PIT501 | 5 | sensor | 880 | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | has spatial neighbors |
| PIT502 | 5 | sensor | 89 | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | temporal only |
| PIT503 | 5 | sensor | 782 | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | has spatial neighbors |
| FIT601 | 6 | sensor | 3533 | Backwash subsystem flow measurement | has spatial neighbors |
| P601 | 6 | actuator | 1 | Transfer from permeate storage back toward raw-water storage | has spatial neighbors |
| P602 | 6 | actuator | 2 | Pump delivering stored backwash water to clean UF membranes | has spatial neighbors |
| P603 | 6 | actuator | 1 | Stage-6 pump-state channel; implemented function not established | temporal only |

The four additional nodes, factor:K1 through factor:K4, summarize candidate T101, T301, T401 and RO balance groups. They have no instrument reading and are not reconstruction targets. They receive member representations and return context; this will require an actual model implementation.

## 5. Documentary edge provenance: every included catalogue relationship

An explicit dependency means a cited document identifies a relationship. It can be a PLC control dependency, an interlock or a reported hydraulic influence; it need not be a pipe. For instance, LIT101→MV101 expresses a level-dependent valve decision, while MV101→FIT101 expresses valve/flow dependence. Downstream-to-upstream quality feedback is a control relationship rather than reversed water transport.

The source registry is reproduced below. The original published documents were catalogued earlier; this build uses that reviewed catalogue, not a fresh verification of 2015 PLC code. Published configuration differences and source qualifications remain attached to each edge.

| source_id | title | url | scope | limitation |
| --- | --- | --- | --- | --- |
| S1 | Mathur and Tippenhauer: SWaT testbed (2016) | https://research.scy-phy.net/swat.pdf | Figure 2; Section II | Overview; incomplete tag coverage; units and thresholds require independent checking |
| S2 | SUTD invariant-generation disclosure US20200311283A1 | https://patents.google.com/patent/US20200311283A1/en | Tables 5 and 6; component descriptions | Some published expressions have obvious transcription errors; use qualitative dependencies only; validate 2015 PLC logic |
| S3 | Finding Causally Different Tests for an Industrial Control System (ICSE 2023) | https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf | Figure 2; Section II discussion of UF interventions | Depicts a later configuration with additional tags; verify compatibility with December 2015 |
| S4 | iTrust SWaT physical process | https://www.sutd.edu.sg/itrust/swat/ | Physical process description and block diagram link | Current architecture, not a complete 2015 P&ID |

| connection_id | source_channel | target_channel | relationship | source_id | source_locator | operating_condition |
| --- | --- | --- | --- | --- | --- | --- |
| C001 | MV101 | FIT101 | actuator_flow | S2 | Table 5, rows 1-2 | Water supply available; valve path open; allow transition delay |
| C002 | LIT101 | MV101 | control | S2 | Table 6, row 1 | Relevant normal operating mode; confirm release-specific logic |
| C003 | LIT101 | P101 | control | S2 | Table 6, row 3 | Relevant normal operating mode; confirm release-specific logic |
| C004 | LIT101 | P102 | control | S2 | Table 6, row 3 | Relevant normal operating mode; confirm release-specific logic |
| C005 | LIT301 | P101 | control | S2 | Table 6, rows 3 and 5 | Relevant normal operating mode; confirm release-specific logic |
| C006 | LIT301 | P102 | control | S2 | Table 6, rows 3 and 5 | Relevant normal operating mode; confirm release-specific logic |
| C007 | LIT301 | MV201 | control | S2 | Table 6, row 7 | Relevant normal operating mode; confirm release-specific logic |
| C010 | FIT201 | P201 | control | S2 | Table 6, row 10 | Relevant normal operating mode; confirm release-specific logic |
| C011 | FIT201 | P202 | control | S2 | Table 6, row 10 | Relevant normal operating mode; confirm release-specific logic |
| C012 | FIT201 | P203 | control | S2 | Table 5, row 7 | Relevant normal operating mode; confirm release-specific logic |
| C013 | FIT201 | P205 | control | S2 | Table 5, row 7 | Relevant normal operating mode; confirm release-specific logic |
| C014 | AIT201 | P201 | control | S2 | Table 6, row 11 | Relevant normal operating mode; confirm release-specific logic |
| C015 | AIT201 | P202 | control | S2 | Table 6, row 11 | Relevant normal operating mode; confirm release-specific logic |
| C016 | AIT503 | P201 | control | S2 | Table 6, row 13 | Relevant normal operating mode; confirm release-specific logic |
| C017 | AIT503 | P202 | control | S2 | Table 6, row 13 | Relevant normal operating mode; confirm release-specific logic |
| C022 | LIT301 | P301 | control | S2 | Table 5, row 9; Table 6, row 21 | Relevant normal operating mode; confirm release-specific logic |
| C023 | LIT301 | P302 | control | S2 | Table 5, row 9; Table 6, row 21 | Relevant normal operating mode; confirm release-specific logic |
| C024 | LIT401 | P301 | control | S2 | Table 6, row 21 | Relevant normal operating mode; confirm release-specific logic |
| C025 | LIT401 | P302 | control | S2 | Table 6, row 21 | Relevant normal operating mode; confirm release-specific logic |
| C026 | P301 | FIT301 | actuator_flow | S2 | Table 5, row 8 | Relevant normal operating mode; confirm release-specific logic |
| C028 | LIT401 | P401 | control | S2 | Table 6, row 23 | Relevant normal operating mode; confirm release-specific logic |
| C029 | LIT401 | P402 | control | S2 | Table 6, row 23 | Relevant normal operating mode; confirm release-specific logic |
| C030 | P401 | FIT401 | actuator_flow | S2 | Table 6, row 25 | Relevant normal operating mode; confirm release-specific logic |
| C031 | P402 | FIT401 | actuator_flow | S2 | Table 6, row 25 | Relevant normal operating mode; confirm release-specific logic |
| C032 | FIT401 | UV401 | control | S2 | Table 6, row 25 | Relevant normal operating mode; confirm release-specific logic |
| C033 | FIT401 | P403 | control | S2 | Table 6, rows 27 and 29 | Relevant normal operating mode; confirm release-specific logic |
| C034 | FIT401 | P404 | control | S2 | Table 6, rows 27 and 29 | Relevant normal operating mode; confirm release-specific logic |
| C035 | AIT402 | P403 | control | S2 | Table 6, rows 27 and 29 | Includes additional tank-level interlock absent from this CSV; qualitative dependency only |
| C036 | AIT402 | P404 | control | S2 | Table 6, rows 27 and 29 | Includes additional tank-level interlock absent from this CSV; qualitative dependency only |
| C037 | UV401 | P501 | control | S2 | Table 6, row 33 | Relevant normal operating mode; confirm release-specific logic |
| C038 | FIT401 | P501 | control | S2 | Table 6, row 35 | Relevant normal operating mode; confirm release-specific logic |
| C040 | LIT101 | P601 | control | S2 | Table 6, row 37 | Relevant normal operating mode; confirm release-specific logic |
| C041 | AIT202 | P601 | control | S2 | Table 6, rows 37 and 40 | Additional storage-level condition absent from CSV; verify exact interlocks |
| C049 | P301 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | Filtering/backwash configuration; cited interventions are compound, not independent causal tests |
| C050 | P302 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | Filtering/backwash configuration; cited interventions are compound, not independent causal tests |
| C051 | MV301 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | Filtering/backwash configuration; cited interventions are compound, not independent causal tests |
| C052 | MV302 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | Filtering/backwash configuration; cited interventions are compound, not independent causal tests |
| C053 | MV303 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | Filtering/backwash configuration; cited interventions are compound, not independent causal tests |
| C054 | P602 | DPIT301 | hydraulic_coupling | S3 | Section II, paragraph following Figure 2 | Filtering/backwash configuration; cited interventions are compound, not independent causal tests |

For each row, the forward message uses `<relationship>:catalogue`; the reverse uses `<relationship>:reverse_inference`. Both retain the evidence ID and documentary physical direction. Reverse inference lets a measured response help reconstruct an upstream variable; it does not reverse hydraulic flow. Full URLs, qualitative effects and verification notes are preserved in graph.json and selected_catalogue_relationships.csv.

## 6. Statistical additions: analysis, policy and exact edges

Inputs are the comprehensive 1,275-pair catalogue, which covers all unordered pairs among 51 channels. Statistical additions are limited to continuous-sensor pairs. First differences are Δx(t)=x(t)−x(t−1). The dense analysis calculates corr(Δx(t),Δy(t+k)) at every integer lag from zero to 300 seconds in both directions. It selects maximum absolute change correlation, retaining its sign and earlier/later orientation. FFT computation uses overlapping samples and overlap-specific moments, rather than circular wrapping.

Stability is assessed at the selected full-period lag in six-hour blocks. The underlying EDA stability screen was performed only on selected strong pairs, so unassessed pairs are not proven unrelated. The graph requires: the existing stable_change_association flag; at least ten valid blocks; at least 80% agreement in correlation sign; absolute block-median correlation at least 0.15; no optimum at the 300-second boundary; and zero flagged state-conditional sign reversals. These are explicit exploratory design thresholds, not optimized predictive hyperparameters or significance tests. No top-k edges are added to force connectivity. The sign-reversal screen comes from actuator-state-conditioned reading-level correlations; it is a cautionary flag, not a direct test of whether the selected lagged-change relationship reverses.

| ID | earlier | later | lag_s | change_r | block_median_r | valid_blocks | flags |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S001 | LIT101 | LIT401 | 0.0 | -0.211 | -0.240 | 23.0 | stable_change_association;information_above_shift_control_by_005 |
| S002 | AIT201 | FIT201 | 2.0 | 0.174 | 0.169 | 23.0 | stable_change_association |
| S003 | AIT203 | AIT202 | 6.0 | -0.349 | -0.273 | 23.0 | stable_change_association;information_above_shift_control_by_005 |
| S004 | FIT201 | AIT203 | 8.0 | 0.398 | 0.581 | 23.0 | stable_change_association;information_above_shift_control_by_005 |
| S005 | DPIT301 | AIT503 | 266.0 | -0.177 | -0.172 | 23.0 | stable_change_association |
| S006 | FIT301 | FIT601 | 19.0 | -0.356 | -0.347 | 23.0 | stable_change_association |
| S007 | LIT401 | LIT301 | 298.0 | 0.153 | 0.159 | 23.0 | stable_change_association;information_above_shift_control_by_005 |
| S008 | FIT601 | AIT503 | 252.0 | 0.183 | 0.181 | 23.0 | stable_change_association |
| S009 | PIT501 | PIT503 | 0.0 | 0.664 | 0.356 | 23.0 | stable_change_association;information_above_shift_control_by_005 |

The earlier/later columns describe the selected lag association, not causal direction. At zero lag neither channel is earlier. Each pair gets `statistical_change:lag_association` and `statistical_change:reverse_inference` messages. The numerical lag and correlations remain provenance metadata, not hard time shifts or fixed GNN weights. Online models must never read future observations through reverse messages.

Other analyses—Spearman similarity/dendrograms, nonlinear information and shifted controls, regularized partial correlation, actuator-state conditioning, transition-response profiles and cross-release replication—provide interpretation and caveats. **They do not independently select additional edges in this version.** In particular, dendrogram proximity alone is not an edge rule; a large actuator-event response may reflect coordinated switching.

State-dependent candidates such as DPIT301/FIT601 and several RO flow/pressure pairs are deferred by this static policy even when their aggregate correlations are strong. They remain visible in statistical_selection_audit.csv. Zero flagged sign reversals means no reversal was found by the implemented checks, not invariance under every possible operating condition. Six-hour blocks within one recording are not independent external validation. Full-period EDA has influenced these choices; after the split decision, statistical discovery must be repeated within the training data, or evaluation must explicitly be labeled transductive/exploratory.

## 7. Balance contexts and physics readiness

- **K1 (T101):** LIT101 as candidate level; FIT101 as candidate inflow; FIT201 as candidate outflow. Unresolved paths: P601 return, maintenance drain. Required: Tank geometry/learned scale; units; return measurement and maintenance exclusion.
- **K2 (T301):** LIT301 as candidate level; FIT201 as candidate inflow; FIT301 as candidate outflow. Unresolved paths: mode-dependent branches. Required: Confirm FIT301 is valid tank-outflow proxy in selected mode; units and storage scale.
- **K3 (T401):** LIT401 as candidate level; FIT301 as candidate inflow; FIT401 as candidate outflow. Unresolved paths: UF branches/backwash. Required: Confirm net UF inflow; units; geometry/scale and delay.
- **K4 (RO):** FIT501 as candidate inflow; FIT502 as candidate outflow; FIT503 as candidate outflow. Unresolved paths: FIT504 unresolved recirculation. Required: Resolve all meter boundaries and bypass/recirculation; no flow-sum equality yet.

For a tank, the candidate law is A(h)·dh/dt = ΣQin − ΣQout + Qunmeasured,net. Before enabling a numerical residual, verify level calibration, geometry, compatible volume/time units, flowmeter boundaries, time alignment and production/backwash routing. P601's pump code is not a measured return flow. The RO inlet/product/reject equality is not established while FIT504 and recirculation boundaries remain unresolved.

Every exported message and group has loss_enabled=false. Structure preserves candidate physical context; learned aggregation does not guarantee conservation. No verified numerical physics penalty has been implemented.

## 8. Connectivity and remaining limitations

Primary graph weakly connected components (self loops excluded):

1. AIT201, AIT202, AIT203, AIT402, AIT503, DPIT301, FIT101, FIT201, FIT301, FIT401, FIT601, LIT101, LIT301, LIT401, MV101, MV201, MV301, MV302, MV303, P101, P102, P201, P202, P203, P205, P301, P302, P401, P402, P403, P404, P501, P601, P602, UV401, factor:K1, factor:K2, factor:K3
2. FIT501, FIT502, FIT503, factor:K4
3. PIT501, PIT503
4. AIT401
5. AIT501
6. AIT502
7. AIT504
8. FIT504
9. MV304
10. P204
11. P206
12. P502
13. P603
14. PIT502

Temporal-only variables: **P204, P206, MV304, AIT401, AIT501, AIT502, AIT504, FIT504, P502, PIT502, P603**. They retain history/self representation but cannot receive spatial messages in this version. These are limitations of the edge evidence, not proof of physical independence. A pressure-only pair can be statistically connected internally while still lacking a verified bridge to the RO flow group.

The following omitted catalogue rows explain outstanding work; they have not been silently promoted to make the graph connected.

| ID | source | target | relationship | reason | verification_needed |
| --- | --- | --- | --- | --- | --- |
| C008 | P101 | FIT201 | actuator_flow | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C009 | P102 | FIT201 | actuator_flow | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C018 | AIT202 | P203 | control | Published expression ambiguity | Source contains P20 typo; pair identified by companion P204 and Figure 2 of S3; review before model use |
| C019 | AIT202 | P204 | control | Published expression ambiguity | Source contains P20 typo; pair identified by companion P204 and Figure 2 of S3; review before model use |
| C020 | AIT203 | P205 | control | Published expression ambiguity | Source contains P20 typo; pair identified by companion P206 and Figure 2 of S3; review before model use |
| C021 | AIT203 | P206 | control | Published expression ambiguity | Source contains P20 typo; pair identified by companion P206 and Figure 2 of S3; review before model use |
| C027 | P302 | FIT301 | actuator_flow | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C039 | P401 | P501 | control | Published expression ambiguity | Compound published expression is malformed; verify actual PLC logic |
| C042 | FIT101 | LIT101 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C043 | FIT201 | LIT101 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C044 | FIT201 | LIT301 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C045 | FIT301 | LIT301 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C046 | FIT301 | LIT401 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C047 | FIT401 | LIT401 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C048 | P601 | LIT101 | storage | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C055 | DPIT301 | P602 | control | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C056 | P602 | FIT601 | actuator_flow | Physical projection; excluded from primary graph | FIT601 position absent from inspected diagram; need flowmeter-to-path mapping |
| C057 | P201 | AIT201 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C058 | P202 | AIT201 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C059 | P203 | AIT202 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C060 | P204 | AIT202 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C061 | P205 | AIT203 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C062 | P206 | AIT203 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C063 | P403 | AIT402 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C064 | P404 | AIT402 | chemical_response | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C065 | AIT202 | AIT501 | quality_transport | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C066 | AIT402 | AIT502 | quality_transport | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C067 | AIT201 | AIT503 | quality_transport | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C068 | AIT503 | AIT504 | membrane_quality | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C069 | FIT501 | FIT502 | hydraulic_coupling | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |
| C070 | FIT501 | FIT503 | hydraulic_coupling | Physical projection; excluded from primary graph | Verify release-specific routing; units; state codes and delay before enforcement |

Additional priorities outside those rows: verify the P501–FIT501 pump/meter bridge; PIT501/PIT502/PIT503 pressure-tap locations; FIT504 bypass/recirculation boundary; AIT401 sample location; FIT601 and MV304 backwash routing; P502 duty/standby arrangement; and P603's implemented role. A diagram's list of devices on one path does not justify connecting every pair.

## 9. What to work on next

1. Verify 2015 P&ID/tag sheets and the five ambiguous source expressions (C018–C021, C039). Review chemical labels, actuator state codes and interlocks against the original release.
2. Resolve the specific bridges and measurement boundaries above. Promote a physical hypothesis only with a recorded source or explicit engineering assumption.
3. Define gap scenarios and chronological evaluation splits later; retain the current unsplit collection. Re-estimate statistical edges, lags and normalization using training data only.
4. Implement per-variable temporal encoders, continuous-value scaling and categorical actuator embeddings. Different units require scaling/appropriate embeddings; temporal attention alone does not solve unit differences. Carry observation masks and elapsed time since observation. Hide target values before computing any features.
5. Implement relation-aware message passing/attention. Operating conditions are metadata today, not executable gates; future mode gating must handle missing actuator states. Offline smoothing may use observations after a gap; online inference must be causal across all node and context computations.
6. Compare temporal-only, documentary, hybrid and exploratory graphs under identical artificial gaps. Measure per-sensor reconstruction error, different gap lengths and correlated/multi-sensor outages. Report whether added edges help rather than assuming connectivity guarantees improvement.
7. Calibrate and test one verified control volume before enabling any conservation loss. Keep unresolved flows explicit.

## 10. Reading the figures and exported files

![Primary grouped graph](../reports/swat/graph-official-2015/hybrid/graph_grouped.png)

Stage circles organize variables; the center contains balance contexts. Blue edges are documentary, green statistical, orange projected (in the exploratory variant), purple balance membership. Gray inter-group bundles contain mixed relation types. Their numbers count displayed relationship/membership links, not pipes, strengths or delays. Within-circle edges appear in stage_details. Red node outlines mark temporal-only variables. Reverse inference and self-messages are omitted from these drawings but retained in the arrays. These visualizations are message graphs, not P&IDs.

![Primary stage detail](../reports/swat/graph-official-2015/hybrid/stage_details.png)

`neighbor_connections.csv` lists every non-self incoming message by variable name and evidence ID. Each variant's `message_edges.csv` maps integer source/destination node IDs to `nodes.csv`. `graph_arrays.npz` has source-row/destination-row edge_index, relation IDs and a 25-sensor target mask; load with allow_pickle=False and keep graph.json alongside it. A target mask identifies candidate sensor outputs, not an evaluation missingness mask. `selected_statistical_relationships.csv` contains all analysis metrics; statistical_selection_audit.csv explains all 1,275 selection decisions. `excluded_catalogue_relationships.csv` covers primary documentary exclusions. Input hashes and policy are stored in graph.json, and validation.json records structural checks.

Reproduce from the repository root:

```bash
.venv/bin/python scripts/build_official_swat_graph.py
```

The historical graphs/configurations remain unchanged. This script consumes the earlier official-data audit and comprehensive relationship analysis, so those artifacts must exist first. This graph is not yet packaged as a self-contained training dataset or a trained model.
