# Graph comparison

Source: `graph_statistics/graph_summary.csv`. A group node is placed in the stage of its first member. Message counts include the reverse direction.

| Graph | Evidence edges | Membership | Messages | Relation types | Cross-stage edges | Scored targets with no neighbour | Runs that used it |
|---|---|---|---|---|---|---|---|
| S0 | 0 | 0 | 0 | self only | 0 | all 23 | v1-on/off-S0, v2-on/off-S0 |
| S1-random-0 | 44 | 5 | 98 | S2 types | 38 | AIT201 AIT504 FIT502 FIT503 FIT601 PIT502 | v1-on/off, v2-on/off |
| R-S2-0 | 44 | 5 | 98 | S2 types | 38 | same as S2 | v2-on-R-S2-0 |
| S1-full | 2,756 (ordered pairs) | 0 | 2,756 | full | 2,274 | none | v1-on/off, v2-on/off |
| S1-full-xbw | 2,748 | 0 | 2,748 | full | 2,268 | none | v2-on-S1-full-xbw |
| S2 | 44 | 5 | 98 | storage, dynamic, state-level, membership | 27 | AIT201 AIT504 FIT502 FIT503 FIT601 PIT502 | v1, v2 (on/off), v2-on-S2-init-off |
| S2bw | 47 | 5 | 104 | S2 + actuator→sensor | 29 | AIT201 AIT504 FIT502 FIT503 PIT502 | v2-on-S2bw |
| S2B | 139 | 5 | 288 | S2 + switch-response | 102 | FIT502 FIT503 PIT502 | v2-on-S2B (seed 0) + phase 5 (E3, E4: 5 seeds each) |
| S4 | 48 | 5 | 106 | tank storage, transport, actuator→sensor, control, membership | 20 | PIT501 PIT502 PIT503 | v2-on/off-S4 (seed 0) + phase 5 (E0, E1, E2: 5 seeds each) |
| S5 | 81 | 5 | 172 | S4 types + S2 types | 43 | PIT502 | v2-on/off-S5 |
| R-S5-0 | 81 | 5 | 172 | S5 types | 60 | PIT502 | v2-on-R-S5-0 |

## Parameter counts (online GNN v2)

From `run_metrics` and `result.json`:

| Graph(s) | Parameters |
|---|---|
| S0 | 272,210 |
| S1-full | 304,978 |
| S2, S1-random-0, R-S2-0 | 534,354 |
| S2B, S4, S2bw | 599,890 |
| S5, R-S5-0 | 796,498 |

## Documented (S4) vs statistical (S2) edges

`graph_definitions/graph-s4-physical/graph_tables/s2_s4_overlap.csv` lists the overlap:
- **14 node pairs are in both graphs.**
- **34 are added by S4,** including the backwash chain into FIT601, P302→FIT301/DPIT301/LIT301/LIT401, the RO flow split FIT501→FIT502/FIT503, and the control edges.
- **32 are S2 only:** mostly cycle-locked and indirect associations, the RO pressure–flow coupling, and the analyzer chains. See `s2_only_edges.csv`.

## Figures

All are in `../08_figures/topology_figures/`:
- `T01`–`T04`: topology plots of S2, S2B, S4 and S5;
- `T05`: adjacency matrices of 8 graphs;
- `T06`: stage connectivity and degree distributions;
- `T07`: neighbours per scored sensor;
- `edge_analysis/` and `edge_audit/`: the original evidence figures, including the selection map and null tests;
- `s4_s5_graphs/`: the original S4 and S5 drawings.
