# The SWaT physical process (2015 configuration, as used in this project)

**Diagram:** [`../08_figures/main_figures/M01_swat_process.png`](../08_figures/main_figures/M01_swat_process.png). It is a schematic, not a P&ID.

## Sources

| ID | Source | What we used |
|---|---|---|
| S1 | Mathur & Tippenhauer (2016), *SWaT: a water treatment testbed*, Fig. 2 and §II | stage overview, tags |
| S2 | SUTD invariant patent US20200311283A1, Tables 5–6 | PLC/control dependencies, qualitative only |
| S3 | *Finding Causally Different Tests for an Industrial Control System* (ICSE 2023; https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf), Fig. 2 and Table II | equipment order; on-testbed intervention tests (later configuration) |
| S4 | iTrust SWaT web page | process description |

- **Machine-readable catalogue:** `03_graph_construction/graph_definitions/connection_evidence.csv` (70 relations) and `connection_sources.csv`.
- **Channel dictionary:** `channel_dictionary.csv` in the same folder.
- **Unresolved connections:** `unresolved_connections.csv`.

**Do not add connectivity that is not in these files.**

## Naming convention

| Prefix | Meaning | Type in the model |
|---|---|---|
| LIT | level indicator transmitter (tank level, assumed mm) | sensor (continuous) |
| FIT | flow indicator transmitter (assumed m³/h) | sensor |
| AIT | analyzer (conductivity, pH, ORP, hardness) | sensor |
| PIT | pressure transmitter | sensor |
| DPIT | differential pressure (across the UF membrane) | sensor |
| P | pump; state 1 = off, 2 = on | actuator (categorical) |
| MV | motorised valve; 1 = closed, 2 = open, 0 = in transit (valve travel, median 7–9 s) | actuator |
| UV | UV dechlorinator on/off | actuator |
| AG_* | actuator-group node, added by us for co-switching devices; it carries no measurement | group node |

The first digit of a tag is its stage. It does **not** encode a pipe connection.

**Model nodes:** 51 recorded channels (25 sensors, 26 actuators) plus 2 group nodes, for 53 in total.
- **Scored targets:** 23 sensors.
- **Inputs but never scored:** AIT401 (constant after one jump) and FIT504 (almost constant).

## Stages

`*` marks an actuator with fewer than 10 switches in the 2015 training period. Such an actuator is effectively constant and carries no learnable relation.

### Stage 1 — raw-water storage
- **Equipment:** tank T101 (LIT101); inlet valve MV101 with inlet flow FIT101; transfer pumps P101 and P102*.
- **Documented control (S2):** LIT101 → MV101 (refill); LIT101 → P101 (low-level inhibit); LIT301 → P101 (T301 requests water).
- **Flow path:** raw water → MV101/FIT101 → T101 → P101 → stage 2.
- **In our graph (S4):** MV101→FIT101, MV101→LIT101, FIT101→LIT101 (storage), FIT201→LIT101 (outflow), P101→LIT101, LIT101→MV101/P101 (control).
- **In our physics:** the T101 balance (FIT101 in, FIT201 out) and the MV101 → FIT101 response.

### Stage 2 — chemical dosing
- **Equipment:** FIT201 (transfer flow towards T301), inlet valve MV201 to T301. Analyzers AIT201 (conductivity, NaCl), AIT202 (pH, HCl), AIT203 (ORP, NaOCl). Dosing pumps P201*/P202* (NaCl), P203/P204* (HCl), P205/P206* (NaOCl).
- **Documented:** FIT201 → dosing pumps (low-flow inhibit); AIT202 → P203; AIT203 → P205; P203 → AIT202; P205 → AIT203.
- **Group node:** P101, MV201 and P203 switch together (≥ 98% within ±10 s), giving `AG_transfer`. Their individual effects are **not identifiable** from the data.
- **In our physics:** the transfer-group response {P101 on and MV201 open} → FIT201. FIT201 is the T101 outflow and the T301 inflow.

### Stage 3 — ultrafiltration (UF)
- **Equipment:** tank T301 (LIT301); UF feed pumps P301* and P302 (P302 is the duty pump in 2015); FIT301; DPIT301 across the membrane; valves MV301, MV302, MV303, MV304.
- **Documented:** LIT301/LIT401 → P302 (level interlocks); P302 → FIT301; MV302 → FIT301/DPIT301; the backwash chain P602, MV301, MV303 → DPIT301 (S3 Table II); DPIT301 → P602 (backwash request).
- **Important distinction for the mass balance (found in the training data, not in the documents):**
  - **P302 drives FIT301.** While P302 runs, FIT301 reads about 2.2 m³/h *whether MV302 is open or closed*; with P302 off, it reads about 0.
  - **MV302 decides where that water goes.** With MV302 open it flows into T401. With MV302 closed (it closes about every 30 min during the UF flush/backwash sequence) the UF output goes to drain, and T401 does not receive it.

  This is why the T401 balance counts FIT301 as inflow **only while MV302 is open**, while the actuator–flow model for FIT301 uses P302 alone.
- **Group node:** P602 and MV301 co-switch (1.00), giving `AG_backwash`. MV303 co-switches with them but is outside the group; it has its own S4 edges.

### Stage 4 — dechlorination
- **Equipment:** tank T401 (LIT401); feed pumps P401*/P402*; FIT401; UV401*; bisulfite dosing P403*/P404*; AIT401 (hardness; unscored) and AIT402 (ORP).
- **Order (S3 Fig. 2):** T401 → P401/P402 → FIT401 → UV/dechlorination → cartridge filter → RO feed, with **no tank between FIT401 and FIT501**. This supports the S4 transport edge FIT401→FIT501.
- **Caveat:** FIT401 is almost constant in 2015 (1.70 ± 0.009 m³/h).
- **In our physics:** the T401 balance (inflow FIT301·[MV302 open], outflow FIT401).

### Stage 5 — reverse osmosis (RO)
- **Equipment:** AIT501–AIT504 (pH, ORP, feed and permeate conductivity), FIT501 (RO feed), FIT502 (permeate), FIT503 (reject), FIT504 (unknown branch), PIT501–PIT503, pumps P501*/P502*.
- **Documented:** FIT501 → FIT502/FIT503 (flow split); AIT503 → AIT504 (membrane); quality transport from stages 2 and 4 (AIT202→AIT501, AIT402→AIT502, AIT201→AIT503).
- **Unresolved:** the PIT tap locations are not documented anywhere we inspected. There is no documented edge for PIT50x, and PIT502 has no neighbour in any graph.
- **Practically unobservable:** FIT502 is dominated by fast noise; FIT503 and PIT502 are not predictable from any channel.

### Stage 6 — permeate handling and backwash
- **Equipment:** the permeate tank with return pump P601* (to T101); the backwash tank with P602 (UF backwash); FIT601 (backwash flow); P603* (role unknown).
- **Documented (S3 Table II):** P602 on with MV301 and MV303 open drives FIT601 high. Pulses last about 31 s and occur about hourly.
- **In our physics:** the backwash-group response P602 → FIT601 (delay 5 s, τ 5 s).

## Documented versus inferred relations

| Kind | Where recorded | Examples |
|---|---|---|
| documented (S1–S4) | `connection_evidence.csv`; S4 edges (`03_graph_construction/edge_lists/S4_edges.csv`, column `documentation`) | FIT101→LIT101, P302→FIT301, LIT301→P101 |
| on-testbed intervention (S3 Table II) | S4 edges with documentation "S3: Table II" | P602/MV301/MV303 → FIT601 |
| inferred from 2015 training data | S2/S2B edges (`statistical_*`); the physics parameters | LIT101–LIT301 storage form; the MV302 gate; α, b, lags, τ |
| unresolved | `unresolved_connections.csv` | PIT50x taps, FIT504, P502, P603, MV304 path |
