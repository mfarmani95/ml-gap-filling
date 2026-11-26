"""Build S4 (documented physical/process/control graph) and S5 (S2 union S4).

  PYTHONPATH=src .venv/bin/python scripts/build_physical_graph.py

Inputs (all repository files; nothing from validation/test is read):
  configs/connection_evidence.csv     documented relationship catalogue (sources S1-S4)
  configs/unresolved_connections.csv  channels whose physical role/taps are not established
  S3 Table II (ICSE 2023)             on-testbed intervention tests, entered below by hand
  reports/swat/edge-analysis-2015-train/tiered_*.csv   statistical evidence (training only)
  reports/swat/graph-s2-data/S2/      node set (shared by all scenarios) and S2 edges

Writes reports/swat/graph-s4-physical/:
  s4_documented_edges.csv   every documented relationship, with type, interpretation,
                            direction, expected sign, delay evidence, sources, statistical
                            evidence, mode restrictions and the inclusion decision
  S4/, S5/                  nodes.csv, edges.csv, summary.json (same format as S2)
  graph_tables/             overlap, coverage, stage connectivity, degree tables

Physical direction (source -> target) is recorded per edge. The model receives a forward
message (target <- source) and, under a separate ``_rev`` relation with its own weights,
a reverse inference message. The reverse message does not imply reverse causation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_gapfill.gnn.data import load_plant

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/swat/graph-s4-physical"
EVIDENCE = ROOT / "configs/connection_evidence.csv"
UNRESOLVED = ROOT / "configs/unresolved_connections.csv"
TIERS = ROOT / "reports/swat/edge-analysis-2015-train"
S2 = ROOT / "reports/swat/graph-s2-data/S2"
ICSE = "S3"
ICSE_TABLE = "Table II (causal capability sets of successful on-testbed tests)"
ICSE_FIG = "Figure 2 (stage overview; later configuration)"

# S3 Table II: actuator settings that drove a sensor to a high/low state on the testbed.
# (actuator, sensor, state that raises the sensor, goal rows). Later configuration: MV50x
# valves in that table do not exist in the 2015 recording and are omitted.
INTERVENTIONS = [
    ("MV101", "FIT101", "open", "FIT101 High/Low"),
    ("MV201", "FIT201", "open", "FIT201 High/Low"),
    ("P101", "FIT201", "on", "FIT201 High/Low"),
    ("P102", "FIT201", "on", "FIT201 High/Low"),
    ("P602", "FIT601", "on", "FIT601 High/Low (with MV301, MV303 open)"),
    ("MV301", "FIT601", "open", "FIT601 High (with MV303 open, P602 on)"),
    ("MV303", "FIT601", "open", "FIT601 High (with MV301 open, P602 on)"),
    ("MV302", "FIT301", "open", "FIT301 Low (MV302 close)"),
    ("P301", "FIT301", "on", "FIT301 Low (P301, P302 off)"),
    ("P302", "FIT301", "on", "FIT301 Low (P301, P302 off)"),
    ("MV302", "DPIT301", "open", "DPIT301 Low (MV302 close)"),
    ("P301", "DPIT301", "on", "DPIT301 Low (P301, P302 off)"),
    ("P302", "DPIT301", "on", "DPIT301 Low (P301, P302 off)"),
    ("MV301", "DPIT301", "closed", "DPIT301 Low (MV301, MV303 open, P602 on = backwash)"),
    ("MV303", "DPIT301", "closed", "DPIT301 Low (MV301, MV303 open, P602 on = backwash)"),
    ("P602", "DPIT301", "off", "DPIT301 Low (MV301, MV303 open, P602 on = backwash)"),
    ("MV101", "LIT101", "open", "LIT101 High/Low"),
    ("P101", "LIT101", "off", "LIT101 High/Low"),
    ("P102", "LIT101", "off", "LIT101 High/Low"),
    ("MV201", "LIT101", "closed", "LIT101 High (MV201 close)"),
    ("MV201", "LIT301", "open", "LIT301 High/Low"),
    ("P101", "LIT301", "on", "LIT301 High"),
    ("P102", "LIT301", "on", "LIT301 High"),
    ("P301", "LIT301", "off", "LIT301 High/Low"),
    ("P302", "LIT301", "off", "LIT301 High/Low"),
    ("MV302", "LIT301", "closed", "LIT301 High/Low"),
    ("MV302", "LIT401", "open", "LIT401 High/Low"),
    ("P301", "LIT401", "on", "LIT401 High/Low"),
    ("P302", "LIT401", "on", "LIT401 High/Low"),
    ("P401", "LIT401", "off", "LIT401 Low"),
    ("P402", "LIT401", "off", "LIT401 Low"),
]

# Stage 4-5 series path from S3 Figure 2: T401 -> P401/P402 -> FIT401 -> UV/dechlorination ->
# cartridge filter -> FIT501 -> P501/P502 -> RO, with no storage tank between FIT401 and FIT501.
TRANSPORT_EXTRA = [
    (
        "FIT401",
        "FIT501",
        "same water stream in series (UV, dechlorination mixer, cartridge filter); no tank between",
        "+",
    ),
]

TYPE_OF = {
    "storage": "tank_storage",
    "control": "control",
    "actuator_flow": "actuator_to_sensor",
    "chemical_response": "actuator_to_sensor",
    "quality_transport": "physical_transport",
    "membrane_quality": "physical_transport",
}

SIGN = {
    "increase_when_open": "+ (open raises flow)",
    "increase_if_path_open": "+ (on raises flow when the path is open)",
    "inflow_increases_storage": "+ integral (inflow raises level)",
    "outflow_decreases_storage": "- integral (outflow lowers level)",
    "return_increases_storage": "+ integral",
    "coupled_mass_balance": "+ (split of feed; ratio may vary)",
    "pH_response": "- (acid lowers pH)",
    "conductivity_response": "+ (salt raises conductivity)",
    "delayed_modified_response": "+ delayed (same property downstream; modified by treatment)",
    "separation_dependent": "+ (permeate conductivity follows feed; depends on rejection)",
    "mode_dependent": "mode-dependent",
    "low_level_inhibit": "threshold: low source level stops target",
    "low_level_request": "threshold: low source level starts target",
    "high_level_inhibit": "threshold: high source level stops target",
    "threshold_switching": "threshold (hysteresis)",
    "low_flow_inhibit": "threshold: low flow stops target",
    "quality_interlock": "threshold (quality interlock)",
    "high_value_inhibit": "threshold: high value stops target",
    "level_interlock": "threshold (level interlock)",
    "unit_interlock": "interlock",
    "upstream_pump_interlock": "interlock",
    "backwash_request": "threshold: high DP requests backwash",
}
ORP_SIGN = {"P205": "+ (oxidant raises ORP)", "P206": "+ (oxidant raises ORP)"}  # else bisulfite


def statistical_lookup():
    ss = pd.read_csv(TIERS / "tiered_sensor_sensor.csv")
    acts = pd.read_csv(TIERS / "tiered_actuator_sensor.csv")
    raw = pd.read_csv(TIERS / "actuator_sensor_candidates.csv")
    sensor = {}
    for r in ss.itertuples():
        info = {
            "tier": r.tier if isinstance(r.tier, str) else "below_C",
            "strength": r.strength,
            "evidence": r.evidence,
            "lag_s": r.inc300_lag,
            "sign": np.sign(r.inc300_r) if np.isfinite(r.inc300_r) else np.nan,
        }
        sensor[frozenset((r.a, r.b))] = info
    actuator = {}
    lag = {(r.a, r.b): r.event_peak_lag_s for r in raw.itertuples()}
    for r in acts.itertuples():
        actuator[(r.a, r.b)] = {
            "tier": r.tier if isinstance(r.tier, str) else "below_C",
            "strength": r.strength,
            "evidence": r.evidence,
            "lag_s": lag.get((r.a, r.b), np.nan),
            "sign": np.nan,
        }
    return sensor, actuator


def stat_for(source, target, kinds, sensor_stats, actuator_stats):
    if kinds[source] == "sensor" and kinds[target] == "sensor":
        return sensor_stats.get(frozenset((source, target)))
    if kinds[source] == "actuator" and kinds[target] == "sensor":
        return actuator_stats.get((source, target))
    if kinds[source] == "sensor" and kinds[target] == "actuator":
        return actuator_stats.get((target, source))
    return None


def documented_table(kinds, varies, unresolved):
    cat = pd.read_csv(EVIDENCE)
    rows = []
    for r in cat.itertuples():
        relation = TYPE_OF.get(r.relationship)
        if r.relationship == "hydraulic_coupling":
            relation = (
                "physical_transport"
                if r.target_channel.startswith("FIT")
                else ("actuator_to_sensor")
            )
        sign = SIGN.get(r.qualitative_effect, r.qualitative_effect)
        if r.qualitative_effect == "ORP_response":
            sign = ORP_SIGN.get(r.source_channel, "- (bisulfite lowers ORP)")
        rows.append(
            {
                "doc_id": r.connection_id,
                "source": r.source_channel,
                "target": r.target_channel,
                "relation": relation,
                "catalogue_relationship": r.relationship,
                "interpretation": f"{r.equipment}: {r.relationship.replace('_', ' ')}",
                "physical_direction": "source -> target"
                if r.relationship != "hydraulic_coupling" or relation != "physical_transport"
                else "source -> target (flow split; coupled)",
                "expected_sign": sign,
                "operating_condition": r.operating_condition,
                "documentation": f"{r.source_id}: {r.source_locator} ({r.evidence_basis})",
                "documentary_confidence": r.confidence,
            }
        )
    for act, sen, state, goal in INTERVENTIONS:
        raises = state in ("open", "on")
        level = sen.startswith("LIT")
        rows.append(
            {
                "doc_id": "T2-" + f"{act}-{sen}",
                "source": act,
                "target": sen,
                "relation": "actuator_to_sensor",
                "catalogue_relationship": "intervention_test",
                "interpretation": (
                    f"{act} {'drives' if not level else 'changes storage of'} {sen} "
                    f"(on-testbed test: {goal})"
                ),
                "physical_direction": "source -> target",
                "expected_sign": f"{'+' if raises else '-'} ({act} {state} raises {sen}"
                + (", integral: rate of level change)" if level else ")"),
                "operating_condition": "Compound settings in a later configuration; "
                "verify for December 2015",
                "documentation": f"{ICSE}: {ICSE_TABLE}; goal {goal} (experimental_test)",
                "documentary_confidence": "high_experimental_later_config",
            }
        )
    for s, t, why, sign in TRANSPORT_EXTRA:
        rows.append(
            {
                "doc_id": f"F2-{s}-{t}",
                "source": s,
                "target": t,
                "relation": "physical_transport",
                "catalogue_relationship": "series_path",
                "interpretation": why,
                "physical_direction": "source -> target",
                "expected_sign": sign,
                "operating_condition": "RO production mode",
                "documentation": f"{ICSE}: {ICSE_FIG} (physical_projection)",
                "documentary_confidence": "medium_inference",
            }
        )
    table = pd.DataFrame(rows)
    # merge duplicates of the same directed pair (catalogue + intervention test)
    agg = {
        "doc_id": lambda v: ";".join(v),
        "relation": "first",
        "catalogue_relationship": lambda v: ";".join(dict.fromkeys(v)),
        "interpretation": lambda v: " | ".join(dict.fromkeys(v)),
        "physical_direction": "first",
        "expected_sign": lambda v: " | ".join(dict.fromkeys(v)),
        "operating_condition": lambda v: " | ".join(dict.fromkeys(v)),
        "documentation": lambda v: " | ".join(dict.fromkeys(v)),
        "documentary_confidence": lambda v: ";".join(dict.fromkeys(v)),
    }
    table = table.groupby(["source", "target"], as_index=False, sort=False).agg(agg)
    unresolved_channels = set()
    for chans in unresolved.channels:
        unresolved_channels |= set(chans.split(";"))
    reasons = []
    for r in table.itertuples():
        why = []
        for c in (r.source, r.target):
            if c not in kinds:
                why.append(f"{c} not a node")
            elif not varies[c]:
                why.append(f"{c} constant or < 10 switches in 2015 training")
        reasons.append("; ".join(why))
    table["included"] = [not w for w in reasons]
    table["exclusion_reason"] = reasons
    table["endpoint_unresolved"] = [
        ";".join(c for c in (r.source, r.target) if c in unresolved_channels)
        for r in table.itertuples()
    ]
    return table


def degree_table(edges, nodes, kinds):
    deg = {n: 0 for n in nodes}
    for s, t in zip(edges.source, edges.target):
        deg[s] += 1
        deg[t] += 1
    return pd.Series(deg)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph_tables").mkdir(exist_ok=True)
    plant = load_plant()
    node_table = pd.read_csv(S2 / "nodes.csv")
    nodes = list(node_table.node)
    kinds = dict(zip(node_table.node, node_table.kind))
    start, stop = plant.periods["train"]
    # same rule as S2 (build_s2_graph.py): sensors vary; actuators need >= 10 switches
    varies = dict(zip(node_table.node, node_table.varies_in_train.astype(bool)))
    groups = {
        r.node: r.members.split()
        for r in node_table.itertuples()
        if r.kind == "actuator_group" and isinstance(r.members, str)
    }
    member_of = {m: g for g, ms in groups.items() for m in ms}
    unresolved = pd.read_csv(UNRESOLVED)
    sensor_stats, actuator_stats = statistical_lookup()
    doc = documented_table(kinds, varies, unresolved)

    s2 = pd.read_csv(S2 / "edges.csv")
    s2_pairs = {}
    for e in s2.itertuples():
        if e.relation == "group_membership":
            continue
        for a in groups.get(e.source, [e.source]):
            for b in groups.get(e.target, [e.target]):
                s2_pairs[frozenset((a, b))] = e.edge_id
    stats = [
        stat_for(r.source, r.target, kinds, sensor_stats, actuator_stats) for r in doc.itertuples()
    ]
    doc["stat_tier"] = [s["tier"] if s else "none" for s in stats]
    doc["stat_strength"] = [s["strength"] if s else np.nan for s in stats]
    doc["stat_evidence"] = [s["evidence"] if s else "" for s in stats]
    doc["stat_lag_s"] = [s["lag_s"] if s else np.nan for s in stats]

    def delay_text(s, r):
        if not s or not np.isfinite(s["lag_s"]):
            return "not documented; not estimated"
        actuator_pair = "actuator" in (kinds.get(r.source), kinds.get(r.target))
        limit = 900 if actuator_pair else 300  # response horizon / lag search limit
        what = "peak switch response" if actuator_pair else "best lag of 300 s changes"
        if abs(s["lag_s"]) >= 0.95 * limit:
            return f"no delay estimate ({what} at the {limit} s search boundary)"
        return f"data-estimated {abs(s['lag_s']):.0f} s ({what}; not documented)"

    doc["delay_evidence"] = [delay_text(s, r) for s, r in zip(stats, doc.itertuples())]
    doc["in_S2"] = [s2_pairs.get(frozenset((r.source, r.target)), "") for r in doc.itertuples()]
    doc.insert(0, "edge_id", [f"S4-{k + 1:03d}" for k in range(len(doc))])
    doc.to_csv(OUT / "s4_documented_edges.csv", index=False)

    membership = s2[s2.relation == "group_membership"]
    s4_core = doc[doc.included]
    s4 = pd.DataFrame(
        {
            "edge_id": s4_core.edge_id,
            "source": s4_core.source,
            "target": s4_core.target,
            "relation": s4_core.relation,
            "provenance": "documented",
            "documentation": s4_core.documentation,
            "stat_tier": s4_core.stat_tier,
            "strength": s4_core.stat_strength,
        }
    )
    memb = pd.DataFrame(
        {
            "edge_id": membership.edge_id,
            "source": membership.source,
            "target": membership.target,
            "relation": "group_membership",
            "provenance": "representation",
            "documentation": "co-switching group (training data)",
            "stat_tier": "",
            "strength": np.nan,
        }
    )
    s4 = pd.concat([s4, memb], ignore_index=True)

    # S5 = S2 union S4 (pairs compared after expanding group nodes to members)
    s4_pairs = {frozenset((r.source, r.target)): r.edge_id for r in s4_core.itertuples()}
    rows = [r._asdict() for r in s4.drop(columns=[]).itertuples(index=False)]
    for r in rows:
        if r["relation"] != "group_membership":
            r["provenance"] = (
                "both" if frozenset((r["source"], r["target"])) in s2_pairs else "documented"
            )
    for e in s2.itertuples():
        if e.relation == "group_membership":
            continue
        expanded = {
            frozenset((a, b))
            for a in groups.get(e.source, [e.source])
            for b in groups.get(e.target, [e.target])
        }
        if expanded & set(s4_pairs) and e.source not in groups and e.target not in groups:
            continue  # same pair already present with its documented type
        rows.append(
            {
                "edge_id": e.edge_id,
                "source": e.source,
                "target": e.target,
                "relation": e.relation,
                "provenance": "both" if expanded & set(s4_pairs) else "statistical",
                "documentation": e.documentary if isinstance(e.documentary, str) else "",
                "stat_tier": e.tier,
                "strength": e.strength,
            }
        )
    s5 = pd.DataFrame(rows)

    # S2bw: S2 plus only the documented backwash edges into FIT601 (single-hypothesis test
    # of why the fully connected graph wins on FIT601)
    bw = s4[(s4.target == "FIT601") & (s4.relation != "group_membership")]
    s2bw = pd.concat(
        [
            s2.assign(provenance="statistical").rename(columns={"documentary": "documentation"}),
            bw.assign(provenance="documented"),
        ],
        ignore_index=True,
    )[["edge_id", "source", "target", "relation", "provenance", "documentation", "strength"]]
    d = OUT / "S2bw"
    d.mkdir(exist_ok=True)
    node_table.to_csv(d / "nodes.csv", index=False)
    s2bw.to_csv(d / "edges.csv", index=False)

    stage = dict(zip(node_table.node, node_table.stage))
    scored = [r.node for r in node_table.itertuples() if r.kind == "sensor" and r.target]
    summaries = {}
    for name, edges in (("S4", s4), ("S5", s5)):
        d = OUT / name
        d.mkdir(exist_ok=True)
        node_table.to_csv(d / "nodes.csv", index=False)
        edges.to_csv(d / "edges.csv", index=False)
        evidence = edges[edges.relation != "group_membership"]
        touched = set(evidence.source) | set(evidence.target)
        # a target "has a neighbour" if it touches an evidence edge directly or via its group
        covered = {n for n in scored if n in touched or member_of.get(n) in touched}
        summaries[name] = {
            "scenario": name,
            "nodes": len(nodes),
            "evidence_edges": int(len(evidence)),
            "membership_edges": int((edges.relation == "group_membership").sum()),
            "messages_including_reverse": int(2 * len(edges)),
            "edges_by_relation": evidence.relation.value_counts().to_dict(),
            "edges_by_provenance": evidence.provenance.value_counts().to_dict(),
            "targets_without_neighbours": sorted(set(scored) - covered),
            "nodes_without_neighbours": sorted(
                n for n in nodes if n not in set(edges.source) | set(edges.target)
            ),
            "density_undirected": round(2 * len(edges) / (len(nodes) * (len(nodes) - 1)), 4),
        }
        (d / "summary.json").write_text(json.dumps(summaries[name], indent=2) + "\n")

    # ---- comparison tables
    graphs = {"S2": s2, "S2B": pd.read_csv(S2.parent / "S2B/edges.csv"), "S4": s4, "S5": s5}
    deg = pd.DataFrame({g: degree_table(e, nodes, kinds) for g, e in graphs.items()})
    deg.insert(0, "kind", [kinds[n] for n in deg.index])
    deg.insert(1, "stage", [stage[n] for n in deg.index])
    deg.to_csv(OUT / "graph_tables/degree_by_node.csv", index_label="node")
    stage_rows = []
    for g, e in graphs.items():
        e = e[e.relation != "group_membership"]
        m = np.zeros((6, 6), dtype=int)
        for s, t in zip(e.source, e.target):
            for a in groups.get(s, [s]):
                for b in groups.get(t, [t]):
                    i, j = sorted((stage[a] - 1, stage[b] - 1))
                    m[i, j] += 1
        for i in range(6):
            for j in range(i, 6):
                if m[i, j]:
                    stage_rows.append(
                        {"graph": g, "stage_a": i + 1, "stage_b": j + 1, "edges": m[i, j]}
                    )
    pd.DataFrame(stage_rows).to_csv(OUT / "graph_tables/stage_connectivity.csv", index=False)
    cov = []
    for n in scored:
        row = {"target": n, "stage": stage[n]}
        for g, e in graphs.items():
            e = e[e.relation != "group_membership"]
            nb = set()
            for s, t in zip(e.source, e.target):
                ss, tt = groups.get(s, [s]), groups.get(t, [t])
                if n in ss:
                    nb |= set(tt)
                if n in tt:
                    nb |= set(ss)
            nb.discard(n)
            row[f"{g}_neighbours"] = len(nb)
            row[f"{g}_other_stage"] = sum(stage[c] != stage[n] for c in nb)
            row[f"{g}_list"] = " ".join(sorted(nb))
        cov.append(row)
    pd.DataFrame(cov).to_csv(OUT / "graph_tables/target_coverage.csv", index=False)
    overlap = doc[doc.included][
        ["edge_id", "source", "target", "relation", "stat_tier", "in_S2", "documentation"]
    ].assign(status=lambda t: np.where(t.in_S2 != "", "in S2 and S4", "added by S4"))
    overlap.to_csv(OUT / "graph_tables/s2_s4_overlap.csv", index=False)
    s2_only = [
        e
        for e in s2.itertuples()
        if e.relation != "group_membership"
        and not (
            {
                frozenset((a, b))
                for a in groups.get(e.source, [e.source])
                for b in groups.get(e.target, [e.target])
            }
            & set(s4_pairs)
        )
    ]
    pd.DataFrame([e._asdict() for e in s2_only]).drop(columns="Index").to_csv(
        OUT / "graph_tables/s2_only_edges.csv", index=False
    )
    print(json.dumps(summaries, indent=2))
    print("documented rows", len(doc), "included", int(doc.included.sum()))
    print("S4 vs S2:", overlap.status.value_counts().to_dict(), "S2-only", len(s2_only))


if __name__ == "__main__":
    main()
