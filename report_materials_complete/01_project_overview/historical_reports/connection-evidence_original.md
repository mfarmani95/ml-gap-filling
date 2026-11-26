# Evidence-backed SWaT connection table

This is a reviewable relationship catalogue, not a finalized adjacency matrix or calibrated hydraulic model. Each row proposes a relationship between recorded channels; equipment paths and multi-variable constraints are recorded separately.

Total: **70 relationships**, **29 conservative pilot candidates** with observed endpoints and explicit documentary support. All numerical physics losses remain disabled.

## Reading the table

`explicit_dependency` means a cited source identifies the relationship. `physical_projection` means we infer a variable-level relationship from equipment topology or mechanism. Documentary confidence is qualitative and is not model confidence or proof of release compatibility.
`pilot_candidate=true` is a review filter, not approval or an empirical finding. It requires available normal-period endpoints, explicit support and no flagged expression typo. Constant endpoints remain candidates but their training variation is reported. No test/attack statistics select or weight edges.
Physical arrow direction describes influence/control. GNN message direction remains undecided; reverse reconstruction edges can be added with a separate relation label, without claiming reversed water flow. Coupled relationships have no single causal direction.
Operating conditions are qualifiers, not executable gates: several valve states and interlocks are unavailable. No numerical delays, pressure signs, threshold values or actuator-code meanings are assumed.
All sources describe published configurations; release-specific 2015 verification remains required. Pressure/flow coupling is not inferred solely from sharing a stage or sensor type.

## Sources

| ID | Source | Locator | Limitation |
|---|---|---|---|
| S1 | [Mathur and Tippenhauer: SWaT testbed (2016)](https://research.scy-phy.net/swat.pdf) | Figure 2; Section II | Overview; incomplete tag coverage; units and thresholds require independent checking |
| S2 | [SUTD invariant-generation disclosure US20200311283A1](https://patents.google.com/patent/US20200311283A1/en) | Tables 5 and 6; component descriptions | Some published expressions have obvious transcription errors; use qualitative dependencies only; validate 2015 PLC logic |
| S3 | [Finding Causally Different Tests for an Industrial Control System (ICSE 2023)](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) | Figure 2; Section II discussion of UF interventions | Depicts a later configuration with additional tags; verify compatibility with December 2015 |
| S4 | [iTrust SWaT physical process](https://www.sutd.edu.sg/itrust/swat/) | Physical process description and block diagram link | Current architecture, not a complete 2015 P&ID |

## Equipment paths

| ID | Upstream → downstream | Associated channels | Mode / unresolved details |
|---|---|---|---|
| R01 | Raw-water supply → T101 | MV101;FIT101 | Supply/inlet mode; Other returns and drains need mapping |
| R02 | T101 → Chemical dosing and T301 | P101;P102;FIT201;MV201 | Transfer mode; Chemical additions and sensor positions |
| R03 | T301 → UF and T401 | P301;P302;FIT301;MV302 | Filtration mode; Backwash branches change boundaries |
| R04 | T401 → UV and RO inlet | P401;P402;FIT401;UV401 | Feed/dechlorination mode; Dosing line and downstream pump boundary |
| R05 | RO inlet → RO membrane | P501;FIT501 | RO production mode; P502 arrangement and recirculation |
| R06 | RO membrane → Permeate storage | FIT502;AIT504 | Permeate production; Tank identifier varies across publications |
| R07 | RO membrane → Reject/backwash storage | FIT503 | Reject production; Tank identifier varies across publications |
| R08 | Backwash storage → UF membrane cleaning path | P602;MV301;MV303;MV304 | Backwash/drain sequence; Individual valve ports not resolved by overview |
| R09 | Permeate storage → T101 | P601 | Return/recycle mode; All gating conditions not in CSV |

Path IDs are internal references, not invented official pipe identifiers. A listed channel may observe or actuate a path without being physically installed in series with every other listed channel.

## Actuator Flow

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C001 | MV101 → FIT101 | T101 inlet | S2, Table 5, rows 1-2; explicit_dependency | Water supply available; valve path open; allow transition delay | unavailable / variable | false |
| C008 | P101 → FIT201 | T101 to T301 transfer | S3, Figure 2; physical_projection | Transfer path and MV201 permit flow; selected pump is active | variable / variable | false |
| C009 | P102 → FIT201 | T101 to T301 transfer | S3, Figure 2; physical_projection | Transfer path and MV201 permit flow; selected pump is active | constant / variable | false |
| C026 | P301 → FIT301 | UF feed | S2, Table 5, row 8; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C027 | P302 → FIT301 | UF feed | S3, Figure 2; physical_projection | Relevant normal operating mode; confirm release-specific logic | variable / variable | false |
| C030 | P401 → FIT401 | RO feed | S2, Table 6, row 25; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | constant / variable | true |
| C031 | P402 → FIT401 | RO feed | S2, Table 6, row 25; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C056 | P602 → FIT601 | UF backwash path | S3, Figure 2 and UF discussion; physical_projection | Relevant normal operating mode; confirm release-specific logic | variable / variable | false |

## Control

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C002 | LIT101 → MV101 | T101 | S2, Table 6, row 1; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C003 | LIT101 → P101 | T101 outlet | S2, Table 6, row 3; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C004 | LIT101 → P102 | T101 outlet | S2, Table 6, row 3; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | true |
| C005 | LIT301 → P101 | T101 to T301 transfer | S2, Table 6, rows 3 and 5; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C006 | LIT301 → P102 | T101 to T301 transfer | S2, Table 6, rows 3 and 5; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | true |
| C007 | LIT301 → MV201 | T301 inlet | S2, Table 6, row 7; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C010 | FIT201 → P201 | Stage 2 dosing | S2, Table 6, row 10; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C011 | FIT201 → P202 | Stage 2 dosing | S2, Table 6, row 10; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C012 | FIT201 → P203 | Stage 2 dosing | S2, Table 5, row 7; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C013 | FIT201 → P205 | Stage 2 dosing | S2, Table 5, row 7; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C014 | AIT201 → P201 | Stage 2 salt dosing | S2, Table 6, row 11; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | unavailable / unavailable | false |
| C015 | AIT201 → P202 | Stage 2 salt dosing | S2, Table 6, row 11; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | unavailable / unavailable | false |
| C016 | AIT503 → P201 | Stage 5 feedback to stage 2 | S2, Table 6, row 13; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C017 | AIT503 → P202 | Stage 5 feedback to stage 2 | S2, Table 6, row 13; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C018 | AIT202 → P203 | Stage 2 acid dosing | S2, Table 6, row 15; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | false |
| C019 | AIT202 → P204 | Stage 2 acid dosing | S2, Table 6, row 15; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / unavailable | false |
| C020 | AIT203 → P205 | Stage 2 oxidant dosing | S2, Table 6, row 17; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | false |
| C021 | AIT203 → P206 | Stage 2 oxidant dosing | S2, Table 6, row 17; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | false |
| C022 | LIT301 → P301 | T301 outlet | S2, Table 5, row 9; Table 6, row 21; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C023 | LIT301 → P302 | T301 outlet | S2, Table 5, row 9; Table 6, row 21; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C024 | LIT401 → P301 | T301 to T401 transfer | S2, Table 6, row 21; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C025 | LIT401 → P302 | T301 to T401 transfer | S2, Table 6, row 21; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C028 | LIT401 → P401 | T401 outlet | S2, Table 6, row 23; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | true |
| C029 | LIT401 → P402 | T401 outlet | S2, Table 6, row 23; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C032 | FIT401 → UV401 | UV unit | S2, Table 6, row 25; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C033 | FIT401 → P403 | Dechlorination dosing | S2, Table 6, rows 27 and 29; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | true |
| C034 | FIT401 → P404 | Dechlorination dosing | S2, Table 6, rows 27 and 29; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | true |
| C035 | AIT402 → P403 | Dechlorination dosing | S2, Table 6, rows 27 and 29; explicit_dependency | Includes additional tank-level interlock absent from this CSV; qualitative dependency only | variable / constant | true |
| C036 | AIT402 → P404 | Dechlorination dosing | S2, Table 6, rows 27 and 29; explicit_dependency | Includes additional tank-level interlock absent from this CSV; qualitative dependency only | variable / constant | true |
| C037 | UV401 → P501 | RO inlet | S2, Table 6, row 33; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C038 | FIT401 → P501 | RO inlet | S2, Table 6, row 35; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / variable | true |
| C039 | P401 → P501 | RO inlet | S2, Table 6, row 31; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | constant / variable | false |
| C040 | LIT101 → P601 | Permeate return to T101 | S2, Table 6, row 37; explicit_dependency | Relevant normal operating mode; confirm release-specific logic | variable / constant | true |
| C041 | AIT202 → P601 | Permeate return | S2, Table 6, rows 37 and 40; explicit_dependency | Additional storage-level condition absent from CSV; verify exact interlocks | variable / constant | true |
| C055 | DPIT301 → P602 | UF membrane cleaning | S1, Section II, backwash description; physical_projection | Timer and other sequence interlocks also apply; exact pump-command chain unverified | variable / variable | false |

## Storage

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C042 | FIT101 → LIT101 | T101 | S3, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | variable / variable | false |
| C043 | FIT201 → LIT101 | T101 | S1, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | variable / variable | false |
| C044 | FIT201 → LIT301 | T301 | S1, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | variable / variable | false |
| C045 | FIT301 → LIT301 | T301 | S3, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | variable / variable | false |
| C046 | FIT301 → LIT401 | T401 | S3, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | variable / variable | false |
| C047 | FIT401 → LIT401 | T401 | S1, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | variable / variable | false |
| C048 | P601 → LIT101 | T101 return | S3, Figure 2; physical_projection | Correct flowmeter boundary; branch routing and unmeasured returns accounted for; not maintenance drain | constant / variable | false |

## Hydraulic Coupling

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C049 | P301 → DPIT301 | UF membrane | S3, Section II, paragraph following Figure 2; explicit_dependency | Filtering/backwash configuration; cited interventions are compound, not independent causal tests | variable / variable | true |
| C050 | P302 → DPIT301 | UF membrane | S3, Section II, paragraph following Figure 2; explicit_dependency | Filtering/backwash configuration; cited interventions are compound, not independent causal tests | variable / variable | true |
| C051 | MV301 → DPIT301 | UF membrane | S3, Section II, paragraph following Figure 2; explicit_dependency | Filtering/backwash configuration; cited interventions are compound, not independent causal tests | variable / variable | true |
| C052 | MV302 → DPIT301 | UF membrane | S3, Section II, paragraph following Figure 2; explicit_dependency | Filtering/backwash configuration; cited interventions are compound, not independent causal tests | variable / variable | true |
| C053 | MV303 → DPIT301 | UF membrane | S3, Section II, paragraph following Figure 2; explicit_dependency | Filtering/backwash configuration; cited interventions are compound, not independent causal tests | unavailable / variable | false |
| C054 | P602 → DPIT301 | UF membrane | S3, Section II, paragraph following Figure 2; explicit_dependency | Filtering/backwash configuration; cited interventions are compound, not independent causal tests | variable / variable | true |
| C069 | FIT501 → FIT502 | RO flow split | S3, Figure 2; physical_projection | Consistent control-volume boundaries; resolve recirculation and storage before numerical balance | variable / variable | false |
| C070 | FIT501 → FIT503 | RO flow split | S3, Figure 2; physical_projection | Consistent control-volume boundaries; resolve recirculation and storage before numerical balance | variable / variable | false |

## Chemical Response

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C057 | P201 → AIT201 | Stage 2 salt dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | unavailable / unavailable | false |
| C058 | P202 → AIT201 | Stage 2 salt dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | unavailable / unavailable | false |
| C059 | P203 → AIT202 | Stage 2 acid dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | variable / variable | false |
| C060 | P204 → AIT202 | Stage 2 acid dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | unavailable / variable | false |
| C061 | P205 → AIT203 | Stage 2 oxidant dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | variable / variable | false |
| C062 | P206 → AIT203 | Stage 2 oxidant dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | constant / variable | false |
| C063 | P403 → AIT402 | Dechlorination dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | constant / variable | false |
| C064 | P404 → AIT402 | Dechlorination dosing | S3, Figure 2; physical_projection | Transport/mixing delay and water chemistry; verify chemical/tag assignment in 2015 release | constant / variable | false |

## Quality Transport

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C065 | AIT202 → AIT501 | Upstream to RO feed | S1, Figure 2; Section II; physical_projection | Same transported property; intermediate treatment and mixing can change it; not equality | variable / variable | false |
| C066 | AIT402 → AIT502 | Upstream to RO feed | S1, Figure 2; Section II; physical_projection | Same transported property; intermediate treatment and mixing can change it; not equality | variable / variable | false |
| C067 | AIT201 → AIT503 | Upstream to RO feed | S1, Figure 2; Section II; physical_projection | Same transported property; intermediate treatment and mixing can change it; not equality | unavailable / variable | false |

## Membrane Quality

| ID | Source → target | Equipment | Evidence / locator | Condition | Normal availability | Pilot candidate |
|---|---|---|---|---|---|---|
| C068 | AIT503 → AIT504 | RO membrane | S1, Figure 2; physical_projection | Membrane operating state and salt rejection; no fixed conductivity ratio assumed | variable / variable | false |

## Unresolved connections

| Channels | Issue | Needed evidence |
|---|---|---|
| PIT501;PIT502;PIT503 | Pressure-tap locations not verified; no all-pressure or pressure-to-all graph edges | 2015 P&ID with feed/product/reject taps and membrane boundaries |
| FIT504 | Recirculation branch and relation to other flowmeters unknown | Meter location and signed RO control-volume diagram |
| P502 | Later schematic shows pump pair; 2015 arrangement not established | 2015 pump/valve arrangement and duty selection |
| P603 | Implemented physical role unknown | 2015 tag dictionary and PLC configuration |
| AIT401 | Hardness measurement known; direct flow/pressure relationship not established | Analyzer sampling location and treatment/quality model |
| MV304 | Drain role known; exact path and tank effect unresolved | UF valve-port diagram and backwash sequence |
| FIT601 | Backwash flow role known; exact meter boundary unresolved | Backwash P&ID |
| P201;P202;P203;P204;P205;P206 | Chemical labels differ in older diagrams; some invariant text has typos | 2015 chemical tank labels and PLC tag sheet |

## Constraint groups

Tank and RO balances involve several channels simultaneously; they are not equivalent to individual pairwise graph edges. `configs/physical_constraint_candidates.json` records the participating signals and unmeasured paths. Every group is `not_ready` for numerical enforcement.
T101 requires explicit handling of recycled water and the maintenance-drain period. T301 and T401 require verification of flowmeter boundaries during filtering versus backwash. RO requires resolving FIT504 and recirculation before assuming inlet flow equals permeate plus reject.

## Next graph-design decision

Review the pilot candidates, verify release compatibility, then choose directed or typed bidirectional message passing. Keep projected physical relationships as a separate expansion experiment. Self-history/self edges are architectural choices, not documentary pipe connections. Isolated unresolved channels may still use temporal encoding and separately learned statistical edges; this catalogue does not fabricate physical edges to force connectivity.

## Files

- `configs/connection_evidence.csv`: full relationship table, including effect, evidence, confidence, training variation and verification notes.
- `configs/connection_sources.csv`: source registry.
- `configs/equipment_paths.csv`: equipment-level path catalogue.
- `configs/unresolved_connections.csv`: gaps in available evidence.
- `configs/physical_constraint_candidates.json`: deferred multi-variable physics constraints.
