"""Build an evidence-traceable message graph with deferred physical factor groups."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swat_gapfill.analysis import file_hash


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def build_graph(config_dir, profile="topology"):
    if profile not in {"conservative", "topology"}:
        raise ValueError("Unknown graph profile")
    dictionary = read_csv(config_dir / "channel_dictionary.csv")
    evidence = read_csv(config_dir / "connection_evidence.csv")
    constraints = json.loads((config_dir / "physical_constraint_candidates.json").read_text())
    channels = [r["channel"] for r in dictionary]
    if len(set(channels)) != len(channels):
        raise ValueError("Duplicate channel definitions")
    # Availability and training variation are frozen audit metadata, not learned test statistics.
    availability = {}
    for row in evidence:
        for side in ["source", "target"]:
            tag = row[f"{side}_channel"]
            if tag not in channels:
                raise ValueError(f"Unknown channel: {tag}")
            state = (row[f"{side}_normal_status"], int(row[f"{side}_training_unique"]))
            if tag in availability and availability[tag] != state:
                raise ValueError(f"Inconsistent availability metadata: {tag}")
            availability[tag] = state
    # Unresolved nodes may not occur in evidence rows: obtain their frozen normal/training
    # availability from an explicit node registry rather than guessing from their name.
    registry = read_csv(config_dir / "graph_nodes.csv")
    if {r["channel"] for r in registry} != set(channels):
        raise ValueError("Node registry must cover every channel exactly once")
    if len(registry) != len(channels):
        raise ValueError("Duplicate node registry entries")
    registry = {r["channel"]: r for r in registry}
    for tag, state in availability.items():
        r = registry[tag]
        if state != (r["normal_status"], int(r["training_unique"])):
            raise ValueError(f"Node/evidence metadata disagree: {tag}")
    nodes = []
    excluded_nodes = []
    for tag in channels:
        r = registry[tag]
        if r["normal_status"] == "unavailable":
            excluded_nodes.append({"channel": tag, "reason": "no observed normal-period values"})
            continue
        nodes.append(
            {
                "node_id": len(nodes),
                "name": tag,
                "node_type": r["kind"],
                "stage": int(r["stage"]),
                "training_unique": int(r["training_unique"]),
                "reconstruction_target": r["kind"] == "sensor" and int(r["training_unique"]) > 1,
            }
        )
    lookup = {r["name"]: r["node_id"] for r in nodes}
    links = []
    excluded = []
    selected = []
    seen = set()
    for row in evidence:
        key = (row["source_channel"], row["target_channel"], row["relationship"])
        if key in seen:
            raise ValueError(f"Duplicate relationship: {key}")
        seen.add(key)
        endpoints = row["source_channel"] in lookup and row["target_channel"] in lookup
        documented = row["pilot_candidate"] == "true"
        projected = (
            profile == "topology"
            and row["evidence_basis"] == "physical_projection"
            and row["relationship"]
            in {"storage", "quality_transport", "membrane_quality", "hydraulic_coupling"}
        )
        # Unresolved pressure tags have no catalogue edges and cannot be promoted by sensor type.
        if not endpoints or not (documented or projected):
            excluded.append(
                {
                    "connection_id": row["connection_id"],
                    "reason": "unavailable endpoint"
                    if not endpoints
                    else "outside profile or requires verification",
                }
            )
            continue
        selected.append(dict(row))
        basis = "documented" if documented else "projected"
        for source, target, direction in [
            (row["source_channel"], row["target_channel"], "catalogue"),
            (row["target_channel"], row["source_channel"], "reverse_inference"),
        ]:
            links.append(
                {
                    "source": lookup[source],
                    "target": lookup[target],
                    "relation": f"{row['relationship']}:{direction}",
                    "connection_id": row["connection_id"],
                    "basis": basis,
                    "physical_direction": row["physical_direction"],
                    "condition": row["operating_condition"],
                    "factor_role": "",
                    "loss_enabled": False,
                }
            )
    groups = []
    for constraint in constraints:
        if constraint["status"] != "not_ready":
            raise ValueError(
                "Reviewed implementation is required before enabling numerical physics"
            )
        group = dict(constraint)
        factor_name = "factor:" + constraint["constraint_id"]
        factor_id = len(nodes)
        nodes.append(
            {
                "node_id": factor_id,
                "name": factor_name,
                "node_type": "constraint_context",
                "stage": 0,
                "training_unique": 0,
                "reconstruction_target": False,
            }
        )
        members = []
        roles = [
            ("level", [constraint["level"]] if "level" in constraint else []),
            ("inflow", constraint.get("candidate_inflows", [])),
            ("outflow", constraint.get("candidate_outflows", [])),
        ]
        for role, tags in roles:
            for tag in tags:
                if tag not in channels:
                    raise ValueError(f"Unknown constraint channel: {tag}")
                if tag not in lookup:
                    continue
                members.append({"channel": tag, "node_id": lookup[tag], "role": role})
                for source, target, direction in [
                    (lookup[tag], factor_id, "to_context"),
                    (factor_id, lookup[tag], "from_context"),
                ]:
                    links.append(
                        {
                            "source": source,
                            "target": target,
                            "relation": f"factor:{role}:{direction}",
                            "connection_id": constraint["constraint_id"],
                            "basis": "candidate_constraint",
                            "physical_direction": "joint_relationship",
                            "condition": "Boundary/routing unresolved; message context only",
                            "factor_role": role,
                            "loss_enabled": False,
                        }
                    )
        group.update(
            {
                "factor_node_id": factor_id,
                "members": members,
                "loss_enabled": False,
                "meaning": "Learned group context; no conservation equality is enforced",
            }
        )
        groups.append(group)
    for node in nodes:
        links.append(
            {
                "source": node["node_id"],
                "target": node["node_id"],
                "relation": "self",
                "connection_id": "",
                "basis": "architecture",
                "physical_direction": "not_applicable",
                "condition": "Preserve node representation; temporal encoding supplied separately",
                "factor_role": "",
                "loss_enabled": False,
            }
        )
    relation_names = sorted({r["relation"] for r in links})
    relation_lookup = {name: i for i, name in enumerate(relation_names)}
    for link in links:
        link["relation_id"] = relation_lookup[link["relation"]]
    degree = Counter(link["source"] for link in links if link["source"] != link["target"])
    isolated = [
        node["name"]
        for node in nodes
        if node["node_type"] != "constraint_context" and degree[node["node_id"]] == 0
    ]
    return {
        "profile": profile,
        "nodes": nodes,
        "message_edges": links,
        "selected_relationships": selected,
        "constraint_groups": groups,
        "relation_types": relation_lookup,
        "excluded_nodes": excluded_nodes,
        "excluded_relationships": excluded,
        "temporally_only_channels": isolated,
        "semantics": {
            "edge_index": "row 0 source; row 1 destination; multigraph retains typed parallel edges",
            "reverse_edges": "Information exchange only; never reverse a physical water path",
            "factor_nodes": "Learned context shared by candidate constraint members; physics loss disabled",
            "time": "Static spatial graph; temporal attention uses time encodings and observed-value masks",
            "online": "Future time steps must be blocked in both temporal features and cross-node summaries",
            "attention": "Normalize incoming messages per destination; preserve relation types, missingness and provenance; no physical coefficient is inferred from attention",
        },
        "input_hashes": {
            p.name: file_hash(p)
            for p in [
                config_dir / x
                for x in [
                    "channel_dictionary.csv",
                    "connection_evidence.csv",
                    "physical_constraint_candidates.json",
                    "graph_nodes.csv",
                ]
            ]
        },
    }


def write_graph(graph, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "graph.json").write_text(json.dumps(graph, indent=2) + "\n")
    for name, rows in [("nodes", graph["nodes"]), ("message_edges", graph["message_edges"])]:
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    edges = graph["message_edges"]
    np.savez_compressed(
        out / "graph_arrays.npz",
        edge_index=np.array([[r["source"], r["target"]] for r in edges], dtype=np.int64).T,
        edge_type=np.array([r["relation_id"] for r in edges], dtype=np.int64),
        target_mask=np.array([r["reconstruction_target"] for r in graph["nodes"]], dtype=bool),
        node_names=np.array([r["name"] for r in graph["nodes"]]),
        relation_names=np.array(list(graph["relation_types"])),
    )
    nodes = graph["nodes"]
    count = len(nodes)
    adjacency = np.zeros((count, count), dtype=int)
    for link in edges:
        adjacency[link["target"], link["source"]] += 1
    fig, ax = plt.subplots(figsize=(14, 12))
    picture = ax.imshow(adjacency, cmap="Blues", interpolation="nearest")
    names = [r["name"] for r in nodes]
    ax.set_xticks(range(count))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(count))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("Source")
    ax.set_ylabel("Destination")
    ax.set_title(f"{graph['profile']}: typed message multiplicity (not physical flow)")
    fig.colorbar(picture, ax=ax, label="Number of relation types")
    fig.tight_layout()
    fig.savefig(out / "adjacency.png", dpi=150)
    plt.close(fig)
    # Place variable nodes in stage columns; context factors form a separate final column.
    positions = {}
    for stage in range(7):
        group = [r for r in nodes if r["stage"] == stage]
        for i, node in enumerate(group):
            positions[node["node_id"]] = (7 if stage == 0 else stage, i - (len(group) - 1) / 2)
    fig, ax = plt.subplots(figsize=(17, 12))
    for link in edges:
        if (
            link["source"] == link["target"]
            or "reverse_inference" in link["relation"]
            or "from_context" in link["relation"]
        ):
            continue
        a, b = positions[link["source"]], positions[link["target"]]
        color = {
            "documented": "#3972a0",
            "projected": "#d78623",
            "candidate_constraint": "#9856a4",
            "statistical": "#08916f",
        }.get(link["basis"], "gray")
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "alpha": 0.35,
                "lw": 0.8,
                "linestyle": "--" if link["basis"] != "documented" else "-",
            },
        )
    for node in nodes:
        x, y = positions[node["node_id"]]
        color = {"sensor": "#d7eafa", "actuator": "#dcefd6", "constraint_context": "#edddf5"}[
            node["node_type"]
        ]
        ax.text(
            x,
            y,
            node["name"],
            ha="center",
            va="center",
            fontsize=8,
            bbox={"facecolor": color, "edgecolor": "gray", "boxstyle": "round,pad=.3"},
        )
    for stage in range(1, 8):
        ax.text(
            stage,
            6.8,
            f"Stage {stage}" if stage < 7 else "Constraint context",
            ha="center",
            fontsize=10,
        )
    ax.set_xlim(0.5, 7.5)
    ax.set_ylim(-7, 7)
    ax.axis("off")
    ax.set_title(
        "Variable/context graph: blue documented; orange projected; green statistical; purple context\nReverse inference messages and self edges omitted; arrows are not a piping diagram"
    )
    fig.tight_layout()
    fig.savefig(out / "graph.png", dpi=150)
    plt.close(fig)
    from swat_gapfill.graph_plot import plot_grouped

    plot_grouped(graph, out)
    variable_count = sum(r["node_type"] != "constraint_context" for r in nodes)
    lines = [
        "# Constructed SWaT graph",
        "",
        f"Profile: **{graph['profile']}**.",
        f"{variable_count} variable nodes + {count - variable_count} constraint-context nodes; {len(graph['selected_relationships'])} selected catalogue relationships; {len(edges)} directed typed messages including reverse inference, factor membership and self edges.",
        "",
        f"Temporal-only channels: {', '.join(graph['temporally_only_channels'])}.",
        "",
        "Numerical physical losses are disabled. Candidate factors preserve level/inflow/outflow membership, additional-path warnings and verification requirements; they do not guarantee conservation.",
        "The topology profile adds projected storage, transport and RO coupling to conservative documentary candidates. These projections are hypotheses and should be compared with the conservative profile. Runtime mode gating and attention are not implemented by this static graph builder.",
        "",
        "![Grouped overview](graph_grouped.png)",
        "",
        "![Within-stage detail](stage_details.png)",
        "",
        "SVG and PDF versions of both grouped views are available in this directory.",
        "",
        "![Original graph](graph.png)",
        "",
        "![Adjacency](adjacency.png)",
    ]
    (out / "GRAPH.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/swat/graph"))
    parser.add_argument("--profile", choices=["conservative", "topology"], default="topology")
    args = parser.parse_args()
    graph = build_graph(args.config_dir, args.profile)
    write_graph(graph, args.output_dir)
    print(
        json.dumps(
            {
                k: len(graph[k])
                for k in ["nodes", "message_edges", "selected_relationships", "constraint_groups"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
