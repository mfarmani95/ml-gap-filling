"""Build the data-driven graph scenario S2 from the training-only tiered candidates.

S2  = tier A + C edges (the agreed primary data graph).
S2B = S2 + tier B edges (variant to test whether non-replicated 2015 relations help).

Node set (shared by every scenario): all 51 channels, plus one node per co-switching
actuator group. Group members link to their group node; actuator evidence for a member
of a group attaches to the group node, because the data cannot separate members.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_gapfill.edge_analysis import co_switch_groups, co_switch_matrix, transitions

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "Data/processed/swat_collection_v1"
SPLIT = ROOT / "Data/processed/swat_split_2015_v1/split_summary.json"
EVIDENCE = ROOT / "reports/swat/edge-analysis-2015-train"
OUT = ROOT / "reports/swat/graph-s2-data"
CO_SWITCH_WINDOW = 10
GROUP_SHARE = 0.9
GROUP_NAMES = {("MV201", "P101", "P203"): "AG_transfer", ("MV301", "P602"): "AG_backwash"}
UNSCORED = {"AIT401", "FIT504"}


def stage(tag):
    digits = "".join(ch for ch in tag if ch.isdigit())
    return int(digits[0]) if digits else 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((COLLECTION / "manifest.json").read_text())
    channels, continuous = manifest["channels"][:51], manifest["continuous"][:51]
    split = json.loads(SPLIT.read_text())
    train = next(p for p in split["periods"] if p["name"] == "train")
    values = np.load(ROOT / split["recording"])["values"][train["row_start"] : train["row_stop"]]
    frame = pd.DataFrame(values[:, :51], columns=channels)
    actuators = [c for c, f in zip(channels, continuous) if not f]
    switches = {a: transitions(frame[a].to_numpy())[0] for a in actuators}
    varying = {a: rows for a, rows in switches.items() if len(rows) >= 10}
    names, share = co_switch_matrix(varying, CO_SWITCH_WINDOW)
    pd.DataFrame(share, index=names, columns=names).to_csv(OUT / "co_switch_share.csv")
    groups = {}
    for members in co_switch_groups(varying, CO_SWITCH_WINDOW, GROUP_SHARE):
        key = tuple(sorted(members))
        groups[GROUP_NAMES.get(key, "AG_" + "_".join(key))] = list(key)
    member_of = {m: g for g, members in groups.items() for m in members}

    nodes = [
        {
            "node": c,
            "kind": "sensor" if f else "actuator",
            "stage": stage(c),
            "target": bool(f) and c not in UNSCORED,
            "varies_in_train": bool(f) or c in varying,
            "group": member_of.get(c, ""),
        }
        for c, f in zip(channels, continuous)
    ]
    for g, members in groups.items():
        nodes.append(
            {
                "node": g,
                "kind": "actuator_group",
                "stage": stage(members[0]),
                "target": False,
                "varies_in_train": True,
                "group": "",
                "members": " ".join(members),
            }
        )
    nodes = pd.DataFrame(nodes)

    ss = pd.read_csv(EVIDENCE / "tiered_sensor_sensor.csv")
    acts = pd.read_csv(EVIDENCE / "tiered_actuator_sensor.csv")
    rows = []
    for r in ss[ss.tier != ""].itertuples():
        rows.append(
            {
                "source": r.a,
                "target": r.b,
                "relation": f"statistical_{r.evidence}",
                "tier": r.tier,
                "strength": r.strength,
                "lag_s": r.inc300_lag if r.evidence == "dynamic" else np.nan,
                "replicated_2023": r.replicated_2023,
                "via": "",
                "documentary": r.documentary if isinstance(r.documentary, str) else "",
            }
        )
    grouped = {}
    for r in acts[acts.tier != ""].itertuples():
        source = member_of.get(r.a, r.a)
        key = (source, r.b)
        candidate = {
            "source": source,
            "target": r.b,
            "relation": f"statistical_{r.evidence}",
            "tier": r.tier,
            "strength": r.strength,
            "lag_s": np.nan,
            "replicated_2023": r.replicated_2023,
            "via": r.a if source != r.a else "",
            "documentary": r.documentary if isinstance(r.documentary, str) else "",
        }
        best = grouped.get(key)
        if best is None or (candidate["tier"], -candidate["strength"]) < (
            best["tier"],
            -best["strength"],
        ):
            if best is not None and best["via"]:
                candidate["via"] = " ".join(sorted({best["via"], candidate["via"]} - {""}))
            grouped[key] = candidate
        elif candidate["via"]:
            best["via"] = " ".join(sorted({best["via"], candidate["via"]} - {""}))
    rows += list(grouped.values())
    for g, members in groups.items():
        for m in members:
            rows.append(
                {
                    "source": m,
                    "target": g,
                    "relation": "group_membership",
                    "tier": "group",
                    "strength": np.nan,
                    "lag_s": np.nan,
                    "replicated_2023": True,
                    "via": "",
                    "documentary": "",
                }
            )
    edges = pd.DataFrame(rows)

    for name, tiers in {"S2": {"A", "C", "group"}, "S2B": {"A", "B", "C", "group"}}.items():
        chosen = edges[edges.tier.isin(tiers)].reset_index(drop=True)
        chosen.insert(0, "edge_id", [f"{name}-{k + 1:03d}" for k in range(len(chosen))])
        directory = OUT / name
        directory.mkdir(exist_ok=True)
        chosen.to_csv(directory / "edges.csv", index=False)
        nodes.to_csv(directory / "nodes.csv", index=False)
        evidence_edges = chosen[chosen.relation != "group_membership"]
        linked = set(evidence_edges.source) | set(evidence_edges.target)
        for g, members in groups.items():
            if g in linked:
                linked |= set(members)
        index = {n: k for k, n in enumerate(nodes.node)}
        relation_ids = {r: k for k, r in enumerate(sorted(chosen.relation.unique()))}
        # each undirected edge yields a forward and a reverse-inference message
        src = np.r_[chosen.source.map(index), chosen.target.map(index)].astype(int)
        dst = np.r_[chosen.target.map(index), chosen.source.map(index)].astype(int)
        rel = np.r_[chosen.relation.map(relation_ids), chosen.relation.map(relation_ids)]
        reverse = np.r_[np.zeros(len(chosen), bool), np.ones(len(chosen), bool)]
        np.savez(
            directory / "graph_arrays.npz",
            node_names=nodes.node.to_numpy(str),
            edge_index=np.vstack([src, dst]),
            edge_relation=rel,
            edge_is_reverse=reverse,
            target_mask=nodes.target.to_numpy(bool),
        )
        targets = nodes[nodes.target].node
        summary = {
            "scenario": name,
            "tiers": sorted(tiers - {"group"}),
            "nodes": len(nodes),
            "groups": groups,
            "evidence_edges": int(len(evidence_edges)),
            "membership_edges": int((chosen.relation == "group_membership").sum()),
            "messages_including_reverse": int(2 * len(chosen)),
            "relations": relation_ids,
            "targets_without_neighbours": sorted(set(targets) - linked),
            "nodes_without_neighbours": sorted(set(nodes.node) - linked),
        }
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"{name}: {summary['evidence_edges']} evidence edges, "
            f"{len(summary['targets_without_neighbours'])} targets without neighbours: "
            f"{summary['targets_without_neighbours']}"
        )


if __name__ == "__main__":
    main()
