# How the graphs were built

Every graph uses the **same 53 nodes**: the 51 recorded channels plus the 2 actuator-group nodes (`graph_definitions/nodes_shared_by_all_graphs.csv`). Graphs differ only in edges and edge types. Inputs, masks and the model are identical.

## How the model uses edges (`src/swat_gapfill/gnn/model.py`, `RelationalAttention`)

- **Edge relations.** Each edge (source → target) of relation type r produces two directed relations:
  - `r`: the target receives from the source;
  - `r_rev`: the source receives from the target.

  The two directions have separate key and value matrices. A self relation is always present.
- **Attention.** Each receiver applies one softmax over all its incoming messages, across all relation types.
- **Cost.** More relation types mean more parameters. Edge count changes computation, not parameters. S1-full has a single `full` relation, so it has *fewer* graph parameters than S2.
- **Direction.** The edge direction is the documented physical or control direction (S4) or the analysis direction (S2/S2B). The reverse message is an inference path, **not** a claim of reverse causation.

## Edge evidence (phase 0, training period only)

- **Script:** `scripts/analyze_edges_2015_train.py`. **Report:** `docs/edge-analysis-2015-train.md`.
- **Candidate pairs:** sensor–sensor and actuator–sensor.
- **Measures:**
  - correlation of 60/300/900 s changes (lag search ±300 s);
  - a *storage* measure: the change of one channel against the window mean of the other, for tank–flow integrals;
  - slow/fast correlation;
  - partial correlation and blocked ridge models;
  - η² of actuator state;
  - switch-event response;
  - stability across 6 h blocks.
- **Replication:** each pair was re-measured on 2023 December, with 2020 as a check.
- **Tiers:**

  | Tier | Rule |
  |---|---|
  | A | strength ≥ 0.5, and 2023 replicates with the same sign and ≥ half the strength |
  | B | strong but not replicated, or switch-response-only evidence (capped at B) |
  | C | 0.3–0.5 and replicated |

- **Groups:** actuators co-switching ≥ 90% within ±10 s in both directions become one group node: AG_transfer {P101, MV201, P203} and AG_backwash {MV301, P602}.

## The graphs

| Graph | Built by | How edges were chosen | Edge semantics | Hypothesis tested |
|---|---|---|---|---|
| **S0** | `load_relations("S0")` | none (self only) | — | time encoder alone: does any graph help? |
| **S1-full** | `load_relations("S1-full")` | every ordered pair (2,756) | one `full` relation | can the model find relations without prior structure? |
| **S1-random-0** | degree-preserving double-edge swaps of S2 (seed 0) | keeps each node's total degree and edge labels; **may connect any roles** | S2 types on random pairs | do S2's *specific* pairs matter? (old control) |
| **R-S2-0** | `role_preserving_rewire(S2, seed 0)` | swaps targets within each relation type; keeps per-relation in/out degree and node roles; membership fixed | S2 types | stricter control for S2 |
| **S2** | `scripts/build_s2_graph.py` | tiers A + C: 44 evidence edges + 5 memberships | `statistical_storage`, `statistical_dynamic`, `statistical_state_level`, `group_membership` | replicated data-driven graph |
| **S2B** | same | S2 + tier B: 139 evidence edges | adds `statistical_switch_response` | do strong 2015-only relations help? |
| **S4** | `scripts/build_physical_graph.py` | 48 documented relations (catalogue S1–S4 plus ICSE Table II plus S3 Fig. 2 transport) with both endpoints varying in 2015 training; 42 documented relations excluded (constant endpoints) | `tank_storage`, `physical_transport`, `actuator_to_sensor`, `control`, `group_membership` | does documented process knowledge beat statistics? |
| **S5** | same | union S2 ∪ S4 (81): 15 in both, 34 documented only, 32 statistical only; provenance per edge | S4 types plus S2 statistical types | does the hybrid add to either? |
| **R-S5-0** | `role_preserving_rewire(S5, seed 0)` | as R-S2-0, same parameter count as S5 | S5 types | is S5's gain capacity or connectivity? |
| **S2bw** | `build_physical_graph.py` | S2 + the 3 documented backwash edges into FIT601 (P602, MV301, MV303) | adds `actuator_to_sensor` | single-hypothesis edge addition (FIT601) |
| **S1-full-xbw** | `load_relations("S1-full-xbw")` | S1-full minus the 8 messages between FIT601 and {MV301, MV303, P602, AG_backwash} | `full` | single-hypothesis edge removal |

## Phase 3 edge audit (`docs/graph-audit-and-s4-s5-report.md`, `reports/swat/edge-audit-2015-train/`)

- **Circular-shift nulls.** All S2 edges beat a null built from circularly shifted series. The null varies about 8-fold between pairs (≈0.07–0.62), so the fixed 0.3/0.5 thresholds are not equally strict for every pair.
- **Causal gap usefulness.** On blocked training folds, strength predicts usefulness with Spearman ≈ 0.65. Documented S4 neighbours give the best linear single-sensor reconstruction for level and flow.
- **A flaw in the tier rule.** It treated "untestable in 2023" as "failed". That demoted P302→FIT301 and P602/MV301/MV303→FIT601 to tier B, which is why S2 lacks them.
- **Lags.** 16 of the 76 candidate lags sit at the ±300 s search boundary. Storage relations are integrals, not delays.

## Physics variants do not change the graph

S4 + mass, S4 + mass + actuator and S2B + mass use **exactly** the S4 or S2B edges; the graph hash in their run logs is identical. Physics changes only the training objective. See `../08_figures/topology_figures/T03_topology_S4.png` and `T02_topology_S2B.png`: the dashed circles there mark the channels the mass loss touches. They are not edges.

## Files

- `edge_lists/<graph>_edges.csv`: every graph's edges, generated with the same code the model uses. Random controls are regenerated deterministically from their seed.
- `graph_statistics/graph_summary.csv` and `<graph>_degree.csv`:
  - node, edge and message counts;
  - relation types;
  - density;
  - cross-stage edges;
  - targets without neighbours;
  - the graph hash, which matches the run logs.
- `graph_definitions/`:
  - the builders' original outputs, including S4's full documented-edge record `graph-s4-physical/s4_documented_edges.csv` (sign, delay, sources, statistical tier, inclusion reason) and the overlap, coverage and stage tables;
  - the source catalogue (`connection_evidence.csv` and others).
