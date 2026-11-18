"""Two-stage graph: analysis first, then separately typed documentary knowledge."""

from collections import Counter
from copy import deepcopy

import numpy as np


def finite_at_least(value, threshold):
    return np.isfinite(value) and value >= threshold


def select_pair(row, policy):
    """Return two explicit decisions; no background knowledge enters this rule."""
    lag_rules, cosine_rules = policy["lag"], policy["cosine_level"]
    state_ok = (
        np.isfinite(row["conditional_sign_reversals"])
        and row["conditional_sign_reversals"] <= policy["max_flagged_state_sign_reversals"]
    )
    lag_tests = {
        "full change correlation below threshold or undefined": finite_at_least(
            abs(row["best_change_r"]), lag_rules["min_abs_full_change_r"]
        ),
        "typical-block change correlation below threshold or undefined": finite_at_least(
            abs(row["lag_block_median"]), lag_rules["min_abs_block_median"]
        ),
        "too few valid lag blocks": finite_at_least(
            row["lag_valid_blocks"], lag_rules["min_valid_blocks"]
        ),
        "insufficient lag sign stability": finite_at_least(
            row["lag_sign_agreement"], lag_rules["min_sign_agreement"]
        ),
        "lag search boundary": lag_rules["allow_search_boundary"] or not row["lag_search_boundary"],
        "flagged or unassessed state sign reversal": state_ok,
    }
    cosine_tests = {
        "full centered cosine below threshold or undefined": finite_at_least(
            abs(row["centered_level_cosine"]), cosine_rules["min_abs_full_centered_cosine"]
        ),
        "typical-block centered cosine below threshold or undefined": finite_at_least(
            abs(row["cosine_block_median"]), cosine_rules["min_abs_block_median"]
        ),
        "too few valid cosine blocks": finite_at_least(
            row["cosine_valid_blocks"], cosine_rules["min_valid_blocks"]
        ),
        "insufficient cosine sign stability": finite_at_least(
            row["cosine_sign_agreement"], cosine_rules["min_sign_agreement"]
        ),
        "flagged or unassessed state sign reversal": state_ok,
    }
    return {
        "lag_selected": all(lag_tests.values()),
        "cosine_selected": all(cosine_tests.values()),
        "lag_reasons": "; ".join(k for k, ok in lag_tests.items() if not ok) or "selected",
        "cosine_reasons": "; ".join(k for k, ok in cosine_tests.items() if not ok) or "selected",
    }


def finalize(graph):
    names = sorted({edge["relation"] for edge in graph["message_edges"]})
    graph["relation_types"] = {name: i for i, name in enumerate(names)}
    for edge in graph["message_edges"]:
        edge["relation_id"] = graph["relation_types"][edge["relation"]]
    degree = Counter(e["source"] for e in graph["message_edges"] if e["source"] != e["target"])
    graph["temporally_only_channels"] = [
        n["name"]
        for n in graph["nodes"]
        if n["node_type"] != "constraint_context" and degree[n["node_id"]] == 0
    ]
    return graph


def build_data_first(documentary, pair_rows, policy):
    """Export an actual data-only intermediate before augmenting with knowledge."""
    data = deepcopy(documentary)
    data["profile"] = "official-2015-data-first-v2"
    data["nodes"] = [n for n in data["nodes"] if n["node_type"] != "constraint_context"]
    data["constraint_groups"] = []
    data["selected_relationships"] = []
    data["excluded_relationships"] = []
    data["message_edges"] = [
        e
        for e in data["message_edges"]
        if e["relation"] == "self" and e["source"] < len(data["nodes"])
    ]
    data["design_policy"] = deepcopy(policy)
    data["statistical_relationships"] = []
    data["construction_order"] = ["analysis-selected sensor relationships", "self representation"]
    data["semantics"]["factor_nodes"] = (
        "No balance or documentary context in the data-only intermediate"
    )
    audit = []
    lookup = {n["name"]: n["node_id"] for n in data["nodes"]}
    seen = set()
    for row in pair_rows:
        key = tuple(sorted((row["source"], row["target"])))
        if key in seen or row["source"] == row["target"]:
            raise ValueError("Duplicate or self sensor pair")
        seen.add(key)
        decision = select_pair(row, policy)
        audit.append(
            {**row, **decision, "selected": decision["lag_selected"] or decision["cosine_selected"]}
        )
        if not audit[-1]["selected"]:
            continue
        identifier = f"D{len(data['statistical_relationships']) + 1:03}"
        relationship = {"connection_id": identifier, **audit[-1]}
        data["statistical_relationships"].append(relationship)
        # One pair, with both evidence flags if both rules pass: no double vote/weight.
        if decision["lag_selected"]:
            source, target, relation = row["lag_source"], row["lag_target"], "statistical_change"
        else:
            source, target, relation = row["source"], row["target"], "statistical_level"
        for a, b, direction in [
            (source, target, "association"),
            (target, source, "reverse_inference"),
        ]:
            data["message_edges"].append(
                {
                    "source": lookup[a],
                    "target": lookup[b],
                    "relation": f"{relation}:{direction}",
                    "connection_id": identifier,
                    "basis": "statistical",
                    "physical_direction": "not_established",
                    "condition": "Full-reference exploratory association; no fixed weight or executable mode gate",
                    "factor_role": "",
                    "loss_enabled": False,
                }
            )
    data["semantics"]["statistical"] = (
        "Centered cosine equals Pearson; evidence flags are not independent votes. Lags are metadata, not causal arrows or hard temporal shifts."
    )
    data = finalize(data)
    augmented = deepcopy(data)
    augmented["profile"] = "official-2015-data-plus-knowledge-v2"
    augmented["nodes"] = deepcopy(documentary["nodes"])
    augmented["constraint_groups"] = deepcopy(documentary["constraint_groups"])
    augmented["selected_relationships"] = deepcopy(documentary["selected_relationships"])
    augmented["excluded_relationships"] = deepcopy(documentary["excluded_relationships"])
    augmented["semantics"]["factor_nodes"] = documentary["semantics"]["factor_nodes"]
    augmented["message_edges"] += [
        deepcopy(e)
        for e in documentary["message_edges"]
        if e["relation"] != "self" or e["source"] >= len(data["nodes"])
    ]
    augmented["construction_order"] += [
        "39 explicit documentary dependencies with provenance",
        "four candidate balance contexts; losses disabled",
    ]
    return data, finalize(augmented), audit
