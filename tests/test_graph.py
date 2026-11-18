import csv
import shutil
from pathlib import Path

import pytest

from swat_gapfill.graph import build_graph

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_graph_has_observed_channels_and_separate_factor_nodes():
    graph = build_graph(CONFIGS)
    variables = [n for n in graph["nodes"] if n["node_type"] != "constraint_context"]
    assert len(variables) == 44
    assert sum(n["reconstruction_target"] for n in variables) == 24
    assert len(graph["constraint_groups"]) == 4
    assert not any(n["name"] == "AIT201" for n in variables)
    assert all(
        not n["reconstruction_target"]
        for n in graph["nodes"]
        if n["node_type"] == "constraint_context"
    )


def test_reverse_messages_preserve_provenance_and_physical_direction():
    graph = build_graph(CONFIGS)
    edge = next(
        e
        for e in graph["message_edges"]
        if e["connection_id"] == "C003" and e["relation"].endswith(":catalogue")
    )
    reverse = next(
        e
        for e in graph["message_edges"]
        if e["connection_id"] == "C003" and e["relation"].endswith(":reverse_inference")
    )
    assert (edge["source"], edge["target"]) == (reverse["target"], reverse["source"])
    assert edge["physical_direction"] == reverse["physical_direction"] == "source_to_target"
    assert edge["relation_id"] != reverse["relation_id"]


def test_physics_groups_preserve_roles_and_remain_disabled():
    graph = build_graph(CONFIGS)
    tank = next(g for g in graph["constraint_groups"] if g["constraint_id"] == "K2")
    assert {(m["channel"], m["role"]) for m in tank["members"]} == {
        ("LIT301", "level"),
        ("FIT201", "inflow"),
        ("FIT301", "outflow"),
    }
    assert tank["status"] == "not_ready" and not tank["loss_enabled"]
    assert all(not e["loss_enabled"] for e in graph["message_edges"])


def test_profiles_are_deterministic_and_keep_uncertain_pressure_channels_temporal():
    conservative = build_graph(CONFIGS, "conservative")
    topology = build_graph(CONFIGS, "topology")
    assert topology == build_graph(CONFIGS, "topology")
    assert {r["connection_id"] for r in conservative["selected_relationships"]} < {
        r["connection_id"] for r in topology["selected_relationships"]
    }
    assert {"PIT501", "PIT502", "PIT503", "FIT504"} <= set(topology["temporally_only_channels"])
    assert all(r["pilot_candidate"] == "true" for r in conservative["selected_relationships"])


def test_every_node_retains_self_message_and_edges_stay_in_bounds():
    graph = build_graph(CONFIGS)
    count = len(graph["nodes"])
    assert {e["source"] for e in graph["message_edges"] if e["relation"] == "self"} == set(
        range(count)
    )
    assert all(
        0 <= e["source"] < count and 0 <= e["target"] < count for e in graph["message_edges"]
    )


def test_unknown_channel_is_rejected(tmp_path):
    shutil.copytree(CONFIGS, tmp_path / "configs")
    path = tmp_path / "configs" / "connection_evidence.csv"
    with path.open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    rows[0]["source_channel"] = "NOT_A_CHANNEL"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Unknown channel"):
        build_graph(tmp_path / "configs")
