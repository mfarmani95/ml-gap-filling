"""Arrays, scaling and graph relations for training on the 2015 split.

Everything fitted (scaling, state vocabulary) uses the training period only.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
COLLECTION = ROOT / "Data/processed/swat_collection_v1"
SPLIT = ROOT / "Data/processed/swat_split_2015_v1/split_summary.json"
GRAPHS = ROOT / "reports/swat/graph-s2-data"
GRAPH_DIRS = {
    "S2": GRAPHS,
    "S2B": GRAPHS,
    "S4": ROOT / "reports/swat/graph-s4-physical",
    "S5": ROOT / "reports/swat/graph-s4-physical",
    "S2bw": ROOT / "reports/swat/graph-s4-physical",
}
UNSCORED = ("AIT401", "FIT504")
MISSING_STATE = 3  # actuator codes are 0 (in transit), 1, 2; 3 = not visible


@dataclass
class Plant:
    nodes: list  # 51 channels + actuator group nodes (no measurements)
    kinds: list  # sensor / actuator / actuator_group
    stages: np.ndarray
    scored: np.ndarray  # bool per node: sensor reconstruction target
    sensor: np.ndarray  # bool per node
    actuator: np.ndarray  # bool per node
    values: np.ndarray  # (rows, nodes) scaled sensors, raw codes for actuators, 0 for groups
    present: np.ndarray  # (rows, nodes) bool: a measurement exists
    mean: np.ndarray
    scale: np.ndarray
    periods: dict  # name -> (row_start, row_stop)


def load_plant():
    manifest = json.loads((COLLECTION / "manifest.json").read_text())
    channels = manifest["channels"][:51]
    split = json.loads(SPLIT.read_text())
    periods = {p["name"]: (p["row_start"], p["row_stop"]) for p in split["periods"]}
    raw = np.load(ROOT / split["recording"])["values"][:, :51]
    node_table = pd.read_csv(GRAPHS / "S2/nodes.csv")
    if list(node_table.node[:51]) != channels:
        raise ValueError("Graph node order must start with the 51 channels in manifest order")
    nodes = list(node_table.node)
    kinds = list(node_table.kind)
    sensor = np.array([k == "sensor" for k in kinds])
    actuator = np.array([k == "actuator" for k in kinds])
    values = np.zeros((len(raw), len(nodes)), dtype=np.float32)
    present = np.zeros((len(raw), len(nodes)), dtype=bool)
    values[:, :51] = raw
    present[:, :51] = np.isfinite(raw)
    start, stop = periods["train"]
    mean = np.zeros(len(nodes), dtype=np.float32)
    scale = np.ones(len(nodes), dtype=np.float32)
    for j in np.flatnonzero(sensor):
        column = raw[start:stop, j]
        mean[j] = column.mean()
        scale[j] = max(column.std(), 1e-6)
    values[:, sensor] = (values[:, sensor] - mean[sensor]) / scale[sensor]
    states = values[:, actuator]
    if np.any((states < 0) | (states > 2) | (states != np.round(states))):
        raise ValueError("Unexpected actuator state code")
    scored = sensor & ~np.isin(nodes, UNSCORED)
    return Plant(
        nodes=nodes,
        kinds=kinds,
        stages=node_table.stage.to_numpy(),
        scored=scored,
        sensor=sensor,
        actuator=actuator,
        values=np.nan_to_num(values),
        present=present,
        mean=mean,
        scale=scale,
        periods=periods,
    )


def _edges_to_relations(edges, nodes):
    index = {n: k for k, n in enumerate(nodes)}
    names = sorted(edges.relation.unique())
    relations = {}
    for name in names:
        part = edges[edges.relation == name]
        forward = np.zeros((len(nodes), len(nodes)), dtype=bool)
        for s, t in zip(part.source, part.target):
            forward[index[t], index[s]] = True  # row = receiver, column = sender
        relations[name] = forward
        relations[name + "_rev"] = forward.T.copy()
    return relations


def _degree_preserving_rewire(edges, rng, swaps_per_edge=20):
    """Double-edge swaps on the undirected edge list; keeps each edge's relation label and
    every node's degree, removes the specific pairing. No self-loops or duplicates."""
    pairs = [tuple(p) for p in edges[["source", "target"]].to_numpy()]
    existing = {frozenset(p) for p in pairs}
    for _ in range(swaps_per_edge * len(pairs)):
        i, j = rng.choice(len(pairs), 2, replace=False)
        (a, b), (c, d) = pairs[i], pairs[j]
        if rng.random() < 0.5:
            c, d = d, c
        new1, new2 = frozenset((a, d)), frozenset((c, b))
        if a == d or c == b or new1 == new2 or new1 in existing or new2 in existing:
            continue
        existing -= {frozenset((a, b)), frozenset((c, d))}
        existing |= {new1, new2}
        pairs[i], pairs[j] = (a, d), (c, b)
    out = edges.copy()
    out[["source", "target"]] = pairs
    return out


def role_preserving_rewire(edges, rng, swaps_per_edge=50):
    """Random control that keeps everything except *which* nodes are paired.

    Within each relation type (group membership is left fixed), pairs of edges swap their
    targets: every node keeps its in- and out-degree per relation, every edge keeps its
    type, and sources/targets keep their roles (e.g. actuator -> sensor stays actuator ->
    sensor). No self-loops, and a swap never creates a node pair that already exists."""
    from collections import Counter

    out = edges.copy().reset_index(drop=True)
    pairs = Counter(frozenset(p) for p in out[["source", "target"]].to_numpy())
    groups = out[out.relation != "group_membership"].groupby("relation").groups
    for _relation, index in groups.items():
        index = np.asarray(index)
        if len(index) < 2:
            continue
        for _ in range(swaps_per_edge * len(index)):
            i, j = rng.choice(index, 2, replace=False)
            a, b = out.at[i, "source"], out.at[i, "target"]
            c, d = out.at[j, "source"], out.at[j, "target"]
            new1, new2 = frozenset((a, d)), frozenset((c, b))
            if a == d or c == b or new1 == new2 or pairs[new1] or pairs[new2]:
                continue
            pairs[frozenset((a, b))] -= 1
            pairs[frozenset((c, d))] -= 1
            pairs[new1] += 1
            pairs[new2] += 1
            out.at[i, "target"], out.at[j, "target"] = d, b
    return out


def graph_edges(graph):
    """Edge table of a named graph: S2, S2B, S4, S5 or R-<graph>-<seed> (random control)."""
    if graph.startswith("R-"):
        _, base, seed = graph.split("-")
        return role_preserving_rewire(graph_edges(base), np.random.default_rng(int(seed)))
    if graph not in GRAPH_DIRS:
        raise ValueError(f"Unknown graph {graph}")
    return pd.read_csv(GRAPH_DIRS[graph] / graph / "edges.csv")


def load_relations(graph, nodes):
    """Relation name -> (N, N) bool receiver-by-sender adjacency (no self loops)."""
    if graph == "S0":
        return {}
    if graph in ("S1-full", "S1-full-xbw"):
        full = ~np.eye(len(nodes), dtype=bool)
        if graph == "S1-full-xbw":  # edge removal: no backwash actuator <-> FIT601 messages
            k = nodes.index("FIT601")
            for name in ("MV301", "MV303", "P602", "AG_backwash"):
                j = nodes.index(name)
                full[k, j] = full[j, k] = False
        return {"full": full}
    if graph.startswith("S1-random"):
        seed = int(graph.split("-")[-1]) if graph.count("-") == 2 else 0
        edges = pd.read_csv(GRAPHS / "S2/edges.csv")
        return _edges_to_relations(
            _degree_preserving_rewire(edges, np.random.default_rng(seed)), nodes
        )
    return _edges_to_relations(graph_edges(graph), nodes)


def relation_tensor(relations, n_nodes):
    """Stack relations after an always-on self relation: (R+1, N, N) bool."""
    self_loop = np.eye(n_nodes, dtype=bool)[None]
    stacked = [self_loop] + [m[None] for m in relations.values()]
    return torch.from_numpy(np.concatenate(stacked))
