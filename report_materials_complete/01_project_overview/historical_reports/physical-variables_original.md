# Physical meaning of SWaT channels

Each CSV column is a recorded device tag. A sensor reports a physical measurement; an actuator tag reports an operating state. Pump tags are not measurements of pumped volume or speed. Stage IDs describe control grouping and do not prove direct hydraulic adjacency.

## Naming and interpretation

| Prefix | Meaning | Quantity |
|---|---|---|
| FIT | Flow indicator/transmitter | Volume per time |
| LIT | Level indicator/transmitter | Water height in a tank |
| PIT | Pressure indicator/transmitter | Pressure at a tap |
| DPIT | Differential-pressure indicator/transmitter | Pressure drop between taps |
| AIT | Analyzer indicator/transmitter | Tag-specific water chemistry |
| MV | Motorized valve | Discrete operating state |
| P | Pump | Discrete operating state |
| UV | Ultraviolet unit | Discrete operating state |

In these tags, the first digit normally indicates the stage: LIT301 is a level channel in stage 3. It does not encode a pipe connection. Timestamp and Normal/Attack are metadata, not devices. Keep engineering units and state-code mappings unresolved until checked against release-specific documentation; CSV magnitudes alone are insufficient.

## Water path

```mermaid
flowchart LR
  A["P1: raw-water tank T101"] --> B["P2: chemical dosing"]
  B --> C["P3: T301 and ultrafiltration"]
  C --> D["P4: T401 and dechlorination"]
  D --> E["P5: reverse osmosis"]
  E --> F["Permeate: treated-water storage"]
  E --> G["Reject/backwash-water storage"]
  G --> H["P602: UF backwash"]
  H --> C
  F --> I["P601: water return"]
  I --> A
```

This is a process overview, not a complete piping diagram. UF backwash includes valve sequencing and drains; RO includes recirculation and branches. Tank identifiers differ between publications, so downstream tank names are used instead of mixing release-specific tag numbers.

## Stage 1: Raw-water storage and supply

| Variable | Physical meaning | Evidence / qualification |
|---|---|---|
| FIT101 | Raw-water inlet flow measurement | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| LIT101 | Water level in raw-water tank T101 | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| MV101 | Valve regulating raw-water inflow to T101 | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| P101 | Raw-water transfer pumps: T101 through chemical dosing toward T301 | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P102 | Raw-water transfer pumps: T101 through chemical dosing toward T301 | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |

## Stage 2: Chemical dosing

| Variable | Physical meaning | Evidence / qualification |
|---|---|---|
| AIT201 | Conductivity measurement associated with dissolved salts; not direct NaCl concentration | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| AIT202 | pH measurement associated with acid dosing | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| AIT203 | Oxidation-reduction potential (ORP), associated with oxidizing chemical dosing | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| FIT201 | Flow along the transfer/dosing line toward T301 | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| MV201 | Valve controlling admission of water to UF feed tank T301 | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| P201 | NaCl dosing pump pair | [Table 4 and ICSE diagram agree; older schematic chemical order conflicts](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |
| P202 | NaCl dosing pump pair | [Table 4 and ICSE diagram agree; older schematic chemical order conflicts](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |
| P203 | HCl dosing pump pair | [Table 4 and invariant descriptions agree; older schematic chemical order conflicts](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |
| P204 | HCl dosing pump pair | [Table 4 and invariant descriptions agree; older schematic chemical order conflicts](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |
| P205 | NaOCl dosing pump pair | [Table 4 and invariant descriptions agree; older schematic chemical order conflicts](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |
| P206 | NaOCl dosing pump pair | [Table 4 and invariant descriptions agree; older schematic chemical order conflicts](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |

## Stage 3: Ultrafiltration (UF)

| Variable | Physical meaning | Evidence / qualification |
|---|---|---|
| DPIT301 | Pressure difference across UF membrane: hydraulic resistance/fouling indicator | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| FIT301 | Flow measurement in UF subsystem | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| LIT301 | Water level in UF feed tank T301 | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| MV301 | Valve used in UF backwash sequence | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| MV302 | Valve on UF outlet path toward dechlorination | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| MV303 | Valve controlling UF backwash path | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| MV304 | Valve controlling UF backwash drain | [documented role; release-specific details need checking](https://patents.google.com/patent/US20200311283A1/en) |
| P301 | UF feed/transfer pumps moving water from T301 through UF toward T401 | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P302 | UF feed/transfer pumps moving water from T301 through UF toward T401 | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |

## Stage 4: RO feed and dechlorination

| Variable | Physical meaning | Evidence / qualification |
|---|---|---|
| AIT401 | Water-hardness analyzer associated with RO feed stage | [documented role; release-specific details need checking](https://digitum.um.es/bitstreams/2c1dabdb-9ce6-454c-895f-cf79d6ce8759/download) |
| AIT402 | ORP-related dechlorination quality analyzer | [Function supported by dosing/control description; verify tag-sheet units](https://patents.google.com/patent/US20200311283A1/en) |
| FIT401 | Flow measurement in RO feed/dechlorination line | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| LIT401 | Water level in RO feed tank T401 | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| P401 | RO feed pumps supplying UV/dechlorination and downstream RO | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P402 | RO feed pumps supplying UV/dechlorination and downstream RO | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P403 | Sodium bisulfite chemical dosing pump pair for dechlorination | [Verify chemical spelling against release; literature also says bisulfate](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P404 | Sodium bisulfite chemical dosing pump pair for dechlorination | [Verify chemical spelling against release; literature also says bisulfate](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| UV401 | Operating state of ultraviolet dechlorination unit | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |

## Stage 5: Reverse osmosis (RO)

| Variable | Physical meaning | Evidence / qualification |
|---|---|---|
| AIT501 | pH of RO feed water | [documented role; release-specific details need checking](https://www.researchgate.net/publication/356188464_Machine_Learning_for_Automated_Industrial_IoT_Attack_Detection_An_Efficiency-Complexity_Trade-off) |
| AIT502 | ORP of RO feed water; chemical-quality proxy, not salt concentration | [Table 3 confirms ORP; its NaCl wording conflicts with text and chemistry](https://www.researchgate.net/publication/356188464_Machine_Learning_for_Automated_Industrial_IoT_Attack_Detection_An_Efficiency-Complexity_Trade-off) |
| AIT503 | Conductivity of RO feed water | [documented role; release-specific details need checking](https://www.researchgate.net/publication/356188464_Machine_Learning_for_Automated_Industrial_IoT_Attack_Detection_An_Efficiency-Complexity_Trade-off) |
| AIT504 | Conductivity of RO permeate/product water | [documented role; release-specific details need checking](https://www.researchgate.net/publication/356188464_Machine_Learning_for_Automated_Industrial_IoT_Attack_Detection_An_Efficiency-Complexity_Trade-off) |
| FIT501 | RO inlet flow measurement | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| FIT502 | RO permeate/product flow measurement | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| FIT503 | RO reject/concentrate flow measurement | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| FIT504 | RO-associated flow measurement; precise recirculation branch pending tag sheet | [Branch not established in inspected primary diagram; do not assign a physical edge yet](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P501 | RO booster pump subsystem; individual pair arrangement needs tag sheet | [P501 explicitly shown; P502 role inferred from channel/stage, verify redundancy](https://research.scy-phy.net/swat.pdf) |
| P502 | RO booster pump subsystem; individual pair arrangement needs tag sheet | [P501 explicitly shown; P502 role inferred from channel/stage, verify redundancy](https://research.scy-phy.net/swat.pdf) |
| PIT501 | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | [Sensor type and stage are clear; exact tap locations not verified in inspected sources](https://research.scy-phy.net/swat.pdf) |
| PIT502 | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | [Sensor type and stage are clear; exact tap locations not verified in inspected sources](https://research.scy-phy.net/swat.pdf) |
| PIT503 | RO pressure measurements; precise feed/product/reject assignments pending tag sheet | [Sensor type and stage are clear; exact tap locations not verified in inspected sources](https://research.scy-phy.net/swat.pdf) |

## Stage 6: Water transfer and UF backwash

| Variable | Physical meaning | Evidence / qualification |
|---|---|---|
| FIT601 | Backwash subsystem flow measurement | [Verify exact flowmeter location in release P&ID](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P601 | Transfer from permeate storage back toward raw-water storage | [documented role; release-specific details need checking](https://cposkitt.github.io/files/publications/causal_fuzzing_icse23.pdf) |
| P602 | Pump delivering stored backwash water to clean UF membranes | [documented role; release-specific details need checking](https://research.scy-phy.net/swat.pdf) |
| P603 | Stage-6 pump-state channel; implemented function not established | [Unresolved: do not invent an edge from its name or constant recorded value](https://research.scy-phy.net/swat.pdf) |

## How the relationships help gap filling

Consider T301: FIT201 describes upstream supply, LIT301 its stored water height, and P301/P302 govern downstream transfer. These are connected by tank storage dynamics, subject to valve states and unmeasured flows. A rough relationship is A × change in height / change in time = inflow − outflow. Tank area, flow units and valve routing must be known before turning it into a quantitative loss.
LIT301 also feeds upstream pump control: the original testbed paper explicitly describes its use by PLC1 to decide whether to start P101. Thus P101 influences downstream tank level physically, while that tank level influences P101 through control logic. The two edge directions have different meanings.
For chemical channels, dose changes are transported and mixed before analyzer responses appear. pH is nonlinear and conductivity/ORP are proxies; do not impose a simple linear chemical concentration balance on those readings.

## Evidence conflicts and remaining work

Older overview schematics place chemical names over pump symbols in a different order from Table 4 of SUSAN and the ICSE process diagram. Use NaCl→P201/P202, HCl→P203/P204, NaOCl→P205/P206 as a documented working mapping; validate against the December 2015 control/tag sheet before fixing chemical edges.
The Kaggle description lists chemical analyzer properties collectively; it does not reliably map each property to a tag. In particular, AIT201 is conductivity and AIT202 is pH. The physical property must not be confused with the chemical whose dosing affects it.
Unresolved details include FIT504 branch location, the three RO pressure-tap assignments, P502 arrangement, P603 purpose, exact state codes, units and mode-dependent valve paths. These entries are deliberately flagged in the machine-readable dictionary.
For this download, MV101, AIT201, MV201, P201, P202, P204 and MV303 are unavailable throughout the prepared normal period. They still exist physically, but cannot serve as known reconstruction targets in that partition.

## Graph interpretation

Keep a device-influence graph separate from the physical pipe network. Sensors observe tanks and streams; pipes connect equipment. A graph edge between two CSV channels may represent a shared stream, a conservation dependency or controller logic, not a literal pipe between sensors. Start with documented influences and add learned statistical candidates as a separate edge type.

The companion file `configs/channel_dictionary.csv` covers all 51 channels and records the evidence URL and unresolved details for each.

See [connection-evidence.md](connection-evidence.md) for the source-backed relationship catalogue and unresolved mappings before selecting adjacency.
