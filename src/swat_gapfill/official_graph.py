"""Dataset-specific, evidence-traceable 2015 graph; no split or model fitting."""

import csv
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from swat_gapfill.analysis import file_hash
from swat_gapfill.graph import build_graph, read_csv

POLICY = {
    "name": "official-2015-eda-v1",
    "statistical_min_valid_blocks": 10,
    "statistical_min_sign_agreement": 0.8,
    "statistical_min_abs_block_median_r": 0.15,
    "statistical_max_flagged_state_sign_reversals": 0,
    "boundary_peak_allowed": False,
    "fitted_edge_weights": False,
    "scope": "Full-reference exploratory design; re-estimate statistical edges after split decision",
}


def dump_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(row, key):
    return float(row.get(key) or "nan")


def statistical_decision(row):
    """Transparent exploratory filter; absence of flags does not establish causality."""
    if row["pair_type"] != "sensor_sensor":
        return "not a continuous-sensor pair"
    if "stable_change_association" not in row.get("review_flags", "").split(";"):
        return "does not meet existing changing-signal stability screen"
    if not number(row, "lag_stability_valid_blocks") >= POLICY["statistical_min_valid_blocks"]:
        return "fewer than ten valid six-hour blocks"
    if not number(row, "lag_stability_sign_agreement") >= POLICY["statistical_min_sign_agreement"]:
        return "insufficient block sign agreement"
    if (
        not abs(number(row, "lag_stability_median_r"))
        >= POLICY["statistical_min_abs_block_median_r"]
    ):
        return "weak typical-block change correlation"
    if row["lag_search_boundary"].lower() == "true":
        return "lag optimum at search boundary"
    if number(row, "conditional_sign_reversals") != 0:
        return "flagged or unassessed operating-state sign reversal"
    return "selected"


def build_official_graph(config_dir, review_dir, catalogue_path, profile="hybrid"):
    if profile not in {"documentary", "hybrid", "exploratory"}:
        raise ValueError("Unknown official graph profile")
    evidence = read_csv(config_dir / "connection_evidence.csv")
    registry = read_csv(config_dir / "graph_nodes.csv")
    observed_rows = read_csv(review_dir / "all_51_node_reviews.csv")
    observed = {r["channel"]: r for r in observed_rows}
    channels = {r["channel"] for r in registry}
    if len(observed_rows) != len(channels) or set(observed) != channels:
        raise ValueError("Official observation registry must cover every channel exactly once")
    for row in registry:
        reference = observed[row["channel"]]
        if int(reference["observed_reference"]) <= 0:
            raise ValueError("Official graph requires observed reference channels")
        row["normal_status"] = "constant" if int(reference["reference_unique"]) == 1 else "variable"
        row["training_unique"] = reference["reference_unique"]
    registry_lookup = {r["channel"]: r for r in registry}
    for row in evidence:
        ambiguous = any(
            w in row["verification_needed"].lower() for w in ["typo", "malformed", "truncated"]
        )
        row["pilot_candidate"] = str(
            row["evidence_basis"] == "explicit_dependency" and not ambiguous
        ).lower()
        for side in ["source", "target"]:
            node = registry_lookup[row[f"{side}_channel"]]
            row[f"{side}_normal_status"] = node["normal_status"]
            row[f"{side}_training_unique"] = node["training_unique"]
    # Adapt the historical builder privately; do not mutate its frozen configurations.
    with tempfile.TemporaryDirectory(prefix="swat-official-graph-") as directory:
        snapshot = Path(directory)
        for filename in ["channel_dictionary.csv", "physical_constraint_candidates.json"]:
            shutil.copyfile(config_dir / filename, snapshot / filename)
        dump_csv(snapshot / "graph_nodes.csv", registry)
        dump_csv(snapshot / "connection_evidence.csv", evidence)
        graph = build_graph(snapshot, "topology" if profile == "exploratory" else "conservative")
    graph["profile"] = f"official-2015-{profile}-eda-v1"
    graph["design_policy"] = POLICY
    graph["reference"] = {
        "release": "2015 normal v1",
        "rows": 495000,
        "step_seconds": 1,
        "split": None,
    }
    for node in graph["nodes"]:
        node["reference_unique"] = node.pop("training_unique")
        node["observed_reference"] = (
            int(observed[node["name"]]["observed_reference"]) if node["name"] in observed else 0
        )
    for row in graph["selected_relationships"]:
        for side in ["source", "target"]:
            row[f"{side}_reference_unique"] = row.pop(f"{side}_training_unique")
    catalogue = read_csv(catalogue_path)
    decisions = []
    statistical = []
    lookup = {n["name"]: n["node_id"] for n in graph["nodes"]}
    seen = set()
    for row in catalogue:
        decision = statistical_decision(row)
        decisions.append({**row, "graph_decision": decision})
        if decision != "selected" or profile == "documentary":
            continue
        source, target = row["lag_source"], row["lag_target"]
        key = tuple(sorted((source, target)))
        if key in seen or source not in lookup or target not in lookup or source == target:
            raise ValueError("Duplicate or invalid statistical endpoints")
        seen.add(key)
        identifier = f"S{len(statistical) + 1:03}"
        statistical.append({"connection_id": identifier, **row})
        for a, b, direction in [
            (source, target, "lag_association"),
            (target, source, "reverse_inference"),
        ]:
            graph["message_edges"].append(
                {
                    "source": lookup[a],
                    "target": lookup[b],
                    "relation": f"statistical_change:{direction}",
                    "connection_id": identifier,
                    "basis": "statistical",
                    "physical_direction": "not_established",
                    "condition": "Exploratory stable association; runtime gating not implemented",
                    "factor_role": "",
                    "loss_enabled": False,
                }
            )
    graph["statistical_relationships"] = statistical
    names = sorted({e["relation"] for e in graph["message_edges"]})
    graph["relation_types"] = {name: i for i, name in enumerate(names)}
    for edge in graph["message_edges"]:
        edge["relation_id"] = graph["relation_types"][edge["relation"]]
    degree = Counter(e["source"] for e in graph["message_edges"] if e["source"] != e["target"])
    graph["temporally_only_channels"] = [
        n["name"]
        for n in graph["nodes"]
        if n["node_type"] != "constraint_context" and degree[n["node_id"]] == 0
    ]
    graph["semantics"]["statistical"] = (
        "Lag is association metadata, not a hard delay, physical direction, or fixed edge weight; reverse messages add no future observations"
    )
    graph["input_hashes"] = {
        str(p): file_hash(p)
        for p in [
            config_dir / "connection_evidence.csv",
            config_dir / "channel_dictionary.csv",
            config_dir / "graph_nodes.csv",
            config_dir / "physical_constraint_candidates.json",
            review_dir / "all_51_node_reviews.csv",
            catalogue_path,
        ]
    }
    return graph, decisions


def validate_graph(graph):
    """Check structural integrity and that provenance survives every message."""
    nodes = graph["nodes"]
    assert len(nodes) == 55 and len({n["name"] for n in nodes}) == 55
    assert sum(n["reconstruction_target"] for n in nodes) == 25
    assert all(not e["loss_enabled"] for e in graph["message_edges"])
    assert all(not g["loss_enabled"] for g in graph["constraint_groups"])
    provenance = {
        r["connection_id"]
        for r in graph["selected_relationships"] + graph["statistical_relationships"]
    }
    provenance |= {g["constraint_id"] for g in graph["constraint_groups"]}
    for edge in graph["message_edges"]:
        assert 0 <= edge["source"] < 55 and 0 <= edge["target"] < 55
        assert edge["relation_id"] == graph["relation_types"][edge["relation"]]
        assert edge["relation"] == "self" or edge["connection_id"] in provenance
    assert {e["source"] for e in graph["message_edges"] if e["relation"] == "self"} == set(
        range(55)
    )
    return {"nodes": len(nodes), "messages": len(graph["message_edges"]), "validated": True}
