# Mentor discussion: incomplete SWaT graph connections

**Historical Kaggle graph snapshot:** the seven formerly unavailable channels are
now observed in the official 2015 data. The graph artifacts and counts below have
not been migrated. Read the [complete-data reassessment](conservative-graph-reassessment.md)
for what is resolved and which physical questions remain open.

This note describes the current topology profile, not proof that the physical plant has disconnected devices. It separates missing data, unresolved evidence, and intentional graph-profile exclusions. No graph edges were changed by this review.

## Seven excluded variable nodes

Entirely unavailable in the prepared normal period: **MV101, AIT201, MV201, P201, P202, P204, MV303**. The original 51-channel schema is retained as metadata, but these seven are absent from the computational graph. Their absence removes otherwise useful inlet-valve, dosing and backwash relationships.
Question: can we obtain the original December 2015 historian files with these channels intact, and confirm whether the missingness is a Kaggle conversion artifact? We cannot score their imputation without recorded ground truth.

## Eleven retained nodes without spatial neighbors

| Channel(s) | Current reason | Specific mentor question |
|---|---|---|
| AIT203; P206 | ORP/dosing control expressions contain a truncated pump tag; chemical-response projections were deliberately excluded by the graph profile. P206 is constant in training. | Confirm AIT203 feedback to P205/P206, chemical assignment, interlocks and mixing delay. Can the qualitative response edges be included despite uncertain thresholds? |
| MV304 | Drain role identified, but the exact branch and affected measurement set were not mapped. | Which UF ports/drain does MV304 control, in which sequence, and which flow/pressure/level channels respond? |
| AIT401 | Hardness role identified; sampling location and useful direct dependencies unresolved. | Where is its sampling point, and which incoming stream or treatment affects hardness? Is it an actively informative channel in this release? |
| FIT504 | Exact recirculation meter boundary unresolved. | Where is the meter, and does its flow lie inside or cross the RO inlet/product/reject control volume? |
| P502 | Later diagram shows an RO pump pair, but the 2015 arrangement was not verified. Constant in training. | Is P502 a standby/parallel pump to P501, and does it share FIT501 and the pressure taps? |
| PIT501; PIT502; PIT503 | Feed/product/reject pressure-tap assignments were not verified against the release. | Label each tap relative to pump, cartridge filter and RO membrane; confirm pressure units and which flow branch each constrains. |
| FIT601 | Backwash flow role known, exact meter position unresolved; candidate P602→FIT601 was excluded. | Does it directly measure P602 delivery? Which valves, drains and operating modes affect that measurement? |
| P603 | Implemented role unverified; constant in training. | Is it implemented, unused, reserved or faulty in December 2015? Should it be removed from the model? |

These nodes have self messages only and can use temporal encoding once the model exists. A temporal-only tag does not mean the physical variable is independent.

## Relationships omitted by implementation policy

Our default topology profile adds storage, quality-transport and RO-coupling projections, but excludes all projected actuator-flow, chemical-response and control relationships. This is a modeling choice, not evidence that these mechanisms are absent.
Examples that are candidates for review and possible inclusion:
- P101/P102 → FIT201: transfer-pump/flow projections.
- P302 → FIT301: companion UF pump/flow projection.
- P203 → AIT202 and P205/P206 → AIT203: dosing-response projections.
- P403/P404 → AIT402: dechlorination-response projections.
- DPIT301 → P602: backwash-trigger projection, with sequencing/interlocks unresolved.
- P602 → FIT601: backwash pump/flow projection, with meter location unresolved.

Question: should qualitatively supported relationships be included as tagged projected edges, while withholding numerical physical penalties until calibrated? This could improve coverage without asserting exact equations.

## All 29 catalogue relationships absent from the topology profile

| ID | Connection | Reason category | Detail |
|---|---|---|---|
| C001 | MV101 → FIT101 | unavailable endpoint | MV101 |
| C002 | LIT101 → MV101 | unavailable endpoint | MV101 |
| C007 | LIT301 → MV201 | unavailable endpoint | MV201 |
| C008 | P101 → FIT201 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C009 | P102 → FIT201 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C010 | FIT201 → P201 | unavailable endpoint | P201 |
| C011 | FIT201 → P202 | unavailable endpoint | P202 |
| C014 | AIT201 → P201 | unavailable endpoint | AIT201; P201 |
| C015 | AIT201 → P202 | unavailable endpoint | AIT201; P202 |
| C016 | AIT503 → P201 | unavailable endpoint | P201 |
| C017 | AIT503 → P202 | unavailable endpoint | P202 |
| C018 | AIT202 → P203 | ambiguous source expression | Source contains P20 typo; pair identified by companion P204 and Figure 2 of S3; review before model use |
| C019 | AIT202 → P204 | unavailable endpoint | P204 |
| C020 | AIT203 → P205 | ambiguous source expression | Source contains P20 typo; pair identified by companion P206 and Figure 2 of S3; review before model use |
| C021 | AIT203 → P206 | ambiguous source expression | Source contains P20 typo; pair identified by companion P206 and Figure 2 of S3; review before model use |
| C027 | P302 → FIT301 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C039 | P401 → P501 | ambiguous source expression | Compound published expression is malformed; verify actual PLC logic |
| C053 | MV303 → DPIT301 | unavailable endpoint | MV303 |
| C055 | DPIT301 → P602 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C056 | P602 → FIT601 | projection excluded by profile | FIT601 position absent from inspected diagram; need flowmeter-to-path mapping |
| C057 | P201 → AIT201 | unavailable endpoint | P201; AIT201 |
| C058 | P202 → AIT201 | unavailable endpoint | P202; AIT201 |
| C059 | P203 → AIT202 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C060 | P204 → AIT202 | unavailable endpoint | P204 |
| C061 | P205 → AIT203 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C062 | P206 → AIT203 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C063 | P403 → AIT402 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C064 | P404 → AIT402 | projection excluded by profile | Verify release-specific routing; units; state codes and delay before enforcement |
| C067 | AIT201 → AIT503 | unavailable endpoint | AIT201 |

## Four candidate constraints remain uncalibrated

| Group | Candidate variables | Missing information |
|---|---|---|
| T101 / K1 | LIT101, FIT101, FIT201 | Recycled inflow P601, maintenance drain, meter boundaries, units and geometry/scale |
| T301 / K2 | LIT301, FIT201, FIT301 | Whether FIT301 is a valid tank-outflow proxy across modes; units/geometry |
| T401 / K3 | LIT401, FIT301, FIT401 | Net UF inflow, backwash branches, units/geometry and timing |
| RO / K4 | FIT501, FIT502, FIT503 | FIT504 recirculation, bypasses, signed boundaries and storage |

All four context groups exchange learned representations in the proposed model interface; no balance residual is currently enforced. Membership is a physical hypothesis, not a validated conservation equation.

## Scope and source compatibility

The catalogue covers 70 proposed pairs, not every relationship in the plant. AIT402-to-stage-2 dosing feedback, detailed valve sequences, downstream chemistry feedback and other possible dependencies require a systematic PLC/P&ID review. A pair absent from the catalogue is not established to be absent physically.
The ICSE 2023 figure includes additional tags and a later configuration. Use the December 2015 release P&ID, channel dictionary and PLC logic to resolve conflicts. Published invariant expressions contain transcription errors; do not copy their thresholds or Boolean operators into executable constraints without verification.

## Suggested meeting priorities

1. Obtain complete December 2015 data plus P&ID, sensor units, state-code legend and PLC logic.
2. Map RO pressure taps and FIT504 recirculation so pressure/flow nodes can be connected defensibly.
3. Confirm chemical-pump assignments and ORP/pH feedback; decide whether to include qualitative projected edges.
4. Confirm backwash valve routing, FIT601 location and P603 implementation.
5. Identify complete tank control volumes and operating modes where approximate balances are valid.
