"""Reassess the historical conservative graph without changing it or its configs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from swat_gapfill.analysis import file_hash

OLD = Path("reports/swat/graph-conservative")
EDA = Path("reports/swat/relationships/comprehensive")
OUT = Path("reports/swat/graph-review-2015")


def components(nodes, connections):
    """Undirected reachability for typed spatial messages, excluding self loops."""
    adjacency = {name: set() for name in nodes}
    for a, b in connections:
        if a != b:
            adjacency[a].add(b)
            adjacency[b].add(a)
    remaining = set(nodes)
    result = []
    while remaining:
        stack = [min(remaining)]
        remaining.remove(stack[0])
        found = []
        while stack:
            node = stack.pop()
            found.append(node)
            for neighbor in sorted(adjacency[node] & remaining):
                remaining.remove(neighbor)
                stack.append(neighbor)
        result.append(sorted(found))
    return sorted(result, key=lambda group: (-len(group), group)), adjacency


def ambiguous_source(row):
    text = row["verification_needed"].lower()
    return any(word in text for word in ["typo", "malformed", "truncated"])


def classify(row, selected_ids, observed):
    """Availability restoration does not resolve source ambiguity or projections."""
    if row["connection_id"] in selected_ids:
        return "retained_historical_relationship"
    if not (observed[row["source_channel"]] and observed[row["target_channel"]]):
        return "still_unavailable_endpoint"
    if ambiguous_source(row):
        return "source_expression_requires_review"
    if row["evidence_basis"] == "explicit_dependency":
        return "documentary_restoration_candidate"
    return "projection_requires_separate_review"


def table(frame):
    if not len(frame):
        return "None."
    header = (
        "| "
        + " | ".join(frame.columns)
        + " |\n| "
        + " | ".join(["---"] * len(frame.columns))
        + " |"
    )
    lines = [header]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for item in row:
            if pd.isna(item):
                cells.append("—")
            elif isinstance(item, float):
                cells.append(f"{item:.3f}")
            else:
                cells.append(str(item).replace("|", ";").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [
        OLD / "graph.json",
        Path("configs/graph_nodes.csv"),
        Path("configs/connection_evidence.csv"),
        Path("configs/physical_constraint_candidates.json"),
    ]
    before = {str(path): file_hash(path) for path in protected}
    original = json.loads((OLD / "graph.json").read_text())
    profile = pd.read_csv(EDA / "variable_profiles.csv").set_index("channel")
    evidence = pd.read_csv("configs/connection_evidence.csv", dtype=str, keep_default_na=False)
    constraints = json.loads(Path("configs/physical_constraint_candidates.json").read_text())
    pairs = pd.read_csv(EDA / "all_1275_pair_catalogue.csv")
    observed = (profile.observed > 0).to_dict()
    selected_ids = {r["connection_id"] for r in original["selected_relationships"]}
    old_variables = {n["name"] for n in original["nodes"] if n["node_type"] != "constraint_context"}
    recovered = sorted(set(profile.index) - old_variables)
    recovered_frame = profile.loc[
        recovered, ["kind", "observed", "unique_values", "constant", "physical_meaning"]
    ].reset_index()
    recovered_frame.to_csv(OUT / "recovered_nodes.csv", index=False)
    reviewed = evidence.copy()
    reviewed["review_category"] = reviewed.apply(
        lambda r: classify(r, selected_ids, observed), axis=1
    )
    reviewed["historical_selected"] = reviewed.connection_id.isin(selected_ids)
    reviewed["historical_missing_endpoint"] = reviewed.apply(
        lambda r: r.source_channel not in old_variables or r.target_channel not in old_variables,
        axis=1,
    )
    reviewed["all_reference_endpoints_observed"] = reviewed.apply(
        lambda r: observed[r.source_channel] and observed[r.target_channel], axis=1
    )
    reviewed["source_reference_constant"] = reviewed.source_channel.map(profile.constant)
    reviewed["target_reference_constant"] = reviewed.target_channel.map(profile.constant)
    reviewed.to_csv(OUT / "all_70_relationship_reviews.csv", index=False)
    restoration = reviewed[reviewed.review_category == "documentary_restoration_candidate"]
    restored_ids = set(restoration.connection_id)
    candidate = reviewed[reviewed.connection_id.isin(selected_ids | restored_ids)]
    candidate.to_csv(OUT / "availability_only_counterfactual_relationships.csv", index=False)
    old_lookup = {n["node_id"]: n["name"] for n in original["nodes"]}
    old_connections = [
        (old_lookup[e["source"]], old_lookup[e["target"]]) for e in original["message_edges"]
    ]
    old_components, old_adj = components(list(old_lookup.values()), old_connections)
    new_names = list(profile.index) + ["factor:" + c["constraint_id"] for c in constraints]
    proposed_connections = list(zip(candidate.source_channel, candidate.target_channel))
    membership_messages = 0
    mass_rows = []
    for constraint in constraints:
        old_group = next(
            g
            for g in original["constraint_groups"]
            if g["constraint_id"] == constraint["constraint_id"]
        )
        members = [constraint["level"]] if "level" in constraint else []
        members += constraint["candidate_inflows"] + constraint["candidate_outflows"]
        for channel in members:
            proposed_connections.append((channel, "factor:" + constraint["constraint_id"]))
            membership_messages += 2
        mass_rows.append(
            {
                "constraint_id": constraint["constraint_id"],
                "equipment": constraint["equipment"],
                "members": ";".join(members),
                "all_members_in_historical_graph": all(tag in old_variables for tag in members),
                "all_members_observed_now": all(observed[tag] for tag in members),
                "historical_loss_enabled": old_group["loss_enabled"],
                "reviewed_loss_enabled": False,
                "unmeasured_or_additional_paths": ";".join(constraint["additional_paths"]),
                "verification_needed": constraint["needed"],
            }
        )
    mass = pd.DataFrame(mass_rows)
    mass.to_csv(OUT / "mass_balance_readiness.csv", index=False)
    new_components, new_adj = components(new_names, proposed_connections)
    old_temporal = {tag for tag in old_variables if not old_adj[tag]}
    new_temporal = {tag for tag in profile.index if not new_adj[tag]}
    component_id = {tag: i for i, group in enumerate(new_components) for tag in group}
    component_rows = []
    for version, groups in [
        ("historical", old_components),
        ("availability_only_counterfactual", new_components),
    ]:
        for i, group in enumerate(groups):
            component_rows.append(
                {
                    "version": version,
                    "component_id": i,
                    "nodes": len(group),
                    "members": ";".join(group),
                }
            )
    pd.DataFrame(component_rows).to_csv(OUT / "connected_components.csv", index=False)
    node_rows = []
    for tag in profile.index:
        node_rows.append(
            {
                "channel": tag,
                "kind": profile.loc[tag, "kind"],
                "observed_reference": int(profile.loc[tag, "observed"]),
                "reference_unique": int(profile.loc[tag, "unique_values"]),
                "constant_reference": bool(profile.loc[tag, "constant"]),
                "was_excluded": tag in recovered,
                "historical_temporal_only": tag in old_temporal,
                "counterfactual_temporal_only": tag in new_temporal,
                "counterfactual_component": component_id[tag],
                "counterfactual_neighbors": ";".join(sorted(new_adj[tag])),
            }
        )
    nodes = pd.DataFrame(node_rows)
    nodes.to_csv(OUT / "all_51_node_reviews.csv", index=False)
    nodes[nodes.historical_temporal_only | nodes.counterfactual_temporal_only].to_csv(
        OUT / "temporal_only_node_reviews.csv", index=False
    )
    # Catalogue path membership is weaker than verified pairwise physical adjacency.
    paths = pd.read_csv("configs/equipment_paths.csv", keep_default_na=False)
    path_rows = []
    for row in paths.to_dict("records"):
        tags = row["associated_channels"].split(";")
        row["counterfactual_components"] = ";".join(
            map(str, sorted({component_id[t] for t in tags}))
        )
        row["path_channels_span_components"] = len({component_id[t] for t in tags}) > 1
        path_rows.append(row)
    paths = pd.DataFrame(path_rows)
    paths.to_csv(OUT / "equipment_path_coverage.csv", index=False)
    stat = pairs[pairs.pair_type == "sensor_sensor"].copy()
    stat = stat[stat.review_flags.str.contains("stable_change_association", na=False)]
    stat["crosses_counterfactual_components"] = stat.apply(
        lambda r: component_id[r.source] != component_id[r.target], axis=1
    )
    stat["touches_temporal_only_node"] = stat.apply(
        lambda r: r.source in new_temporal or r.target in new_temporal, axis=1
    )
    stat = stat[stat.crosses_counterfactual_components | stat.touches_temporal_only_node]
    stat["strength"] = stat.lag_stability_median_r.abs()
    stat = stat.sort_values("strength", ascending=False)
    stat.to_csv(OUT / "statistical_connectivity_review_candidates.csv", index=False)
    typed_messages = len(new_names) + membership_messages + 2 * len(candidate)
    summary = {
        "historical": {
            "variable_nodes": len(old_variables),
            "context_nodes": 4,
            "catalogue_relationships": len(selected_ids),
            "typed_messages": len(original["message_edges"]),
            "components": len(old_components),
            "temporal_only": sorted(old_temporal),
        },
        "availability_only_counterfactual": {
            "variable_nodes": len(profile),
            "context_nodes": 4,
            "catalogue_relationships": len(candidate),
            "typed_messages": typed_messages,
            "components": len(new_components),
            "temporal_only": sorted(new_temporal),
        },
        "restorable_documentary_ids": sorted(restored_ids),
        "review_category_counts": reviewed.review_category.value_counts().to_dict(),
        "recovered_variables": recovered,
        "mass_loss_enabled": False,
        "counterfactual_scope": "Bookkeeping for availability restoration only; not exported as a model graph. Statistics remain full-reference EDA.",
        "input_hashes": before,
    }
    assert len(recovered) == 7 and len(restoration) == 10 and len(candidate) == 39
    assert selected_ids <= set(candidate.connection_id)
    assert len(profile) == 51 and typed_messages == 157
    assert all(mass.all_members_in_historical_graph) and all(mass.all_members_observed_now)
    assert all(not value for value in mass.reviewed_loss_enabled)
    assert {str(path): file_hash(path) for path in protected} == before
    summary["validation"] = "passed; historical graph/configuration hashes unchanged"
    (OUT / "review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, title, groups in [
        (axes[0], "Historical conservative", old_components),
        (axes[1], "Availability-only counterfactual", new_components),
    ]:
        ax.bar(range(len(groups)), [len(g) for g in groups])
        ax.set(
            title=title,
            xlabel="Computational component (size-sorted)",
            ylabel="Variables + context nodes",
        )
        ax.set_xticks(range(len(groups)))
        ax.set_ylim(0, 40)
    fig.suptitle("Restoring data availability alone does not close the graph's connectivity gaps")
    fig.tight_layout()
    fig.savefig(OUT / "component_comparison.png", dpi=170)
    plt.close(fig)
    write_report(
        summary,
        reviewed,
        restoration,
        recovered_frame,
        mass,
        nodes,
        paths,
        stat,
        old_components,
        new_components,
    )
    print(json.dumps(summary, indent=2))


def write_report(
    summary,
    reviewed,
    restoration,
    recovered,
    mass,
    nodes,
    paths,
    statistical,
    old_components,
    new_components,
):
    before, after = summary["historical"], summary["availability_only_counterfactual"]
    ambiguous = reviewed[reviewed.review_category == "source_expression_requires_review"]
    transitions = pd.DataFrame(
        [
            {
                "item": "Variable nodes",
                "historical": before["variable_nodes"],
                "availability_only": after["variable_nodes"],
            },
            {"item": "Context nodes", "historical": 4, "availability_only": 4},
            {
                "item": "Selected catalogue relations",
                "historical": before["catalogue_relationships"],
                "availability_only": after["catalogue_relationships"],
            },
            {
                "item": "Directed typed messages, including self",
                "historical": before["typed_messages"],
                "availability_only": after["typed_messages"],
            },
            {
                "item": "Computational connected components",
                "historical": before["components"],
                "availability_only": after["components"],
            },
            {
                "item": "Temporal-only variable nodes",
                "historical": len(before["temporal_only"]),
                "availability_only": len(after["temporal_only"]),
            },
        ]
    )
    text = f"""# Reassessment of the historical conservative SWaT graph

Reference graph: `reports/swat/graph-conservative/graph.json`.
Reference data for availability/statistical review: complete official **2015 normal v1**.
This is an investigation and availability-only counterfactual. **No graph, source
configuration, dataset split or numerical physics loss was changed.** Historical
configuration and graph hashes were checked unchanged.

## What the complete data resolves

The historical graph is a Kaggle-derived snapshot: **44 variable nodes**, 4 proposed
constraint-context nodes, 29 catalogue relationships and 130 directed typed messages.
All seven excluded channels now have 495,000 observations in official normal v1:

{table(recovered[["channel", "kind", "observed", "unique_values", "constant"]])}

Missing observations and uncertain physical connections are separate issues. P201,
P202 and P204 are observed but constant in this reference. They can remain categorical
context, but state-change effects cannot be learned from this recording alone.

## Availability-only counterfactual

For this review only, retain the historical 29 relationships and identify explicit
documentary dependencies blocked by unavailable endpoints, excluding source-expression
ambiguities. This produces **10 restoration candidates**:

{table(restoration[["connection_id", "source_channel", "target_channel", "relationship", "confidence"]])}

These are candidates for the same qualitative message semantics as the existing
conservative graph, not verified executable PLC thresholds or physical equations.
Published direction, operating conditions and outstanding release checks still apply.
The old `pilot_candidate=false` sometimes encoded data unavailability; it must not
be interpreted as a permanent judgment about a physical relationship.

{table(transitions)}

The 157-message figure counts 39 forward + 39 reverse-inference messages, 24 context
membership messages and 55 self messages. It is not a pipe count. It is a counterfactual
bookkeeping result, not a newly exported `graph_arrays.npz` or a final graph.

There are 15 historical missing-endpoint catalogue rows: ten clean documentary
candidates, one ambiguous documentary expression and four projected hypotheses.
Data recovery does not automatically promote all 15.

## Important connectivity gap beyond missing data

The historical graph has a {len(old_components[0])}-node main component, a separate
RO component (`FIT501`, `FIT502`, `FIT503`, `factor:K4`), and 15 temporal-only nodes.
The availability-only counterfactual expands the main component to {len(new_components[0])}
nodes, **but the RO component remains separate and the component count stays 17**.

A graph object can have disconnected components. Message passing cannot exchange
information across them unless an additional graph/global mechanism is explicitly
provided. This is a computational limitation of the current edge set, not evidence
that the water-treatment plant has physically disconnected stages.

![Component comparison](component_comparison.png)

The equipment-path catalogue highlights hypotheses that span these computational
components, even though it does not establish every pairwise edge:

{table(paths[paths.path_channels_span_components][["path_id", "associated_channels", "condition", "uncertainty"]])}

In particular, **R05 associates P501 with FIT501**, but the pair has no explicit edge
in the 70-row connection catalogue. Verifying that pump/meter relationship is a
specific priority for connecting the RO group to upstream context. R06's FIT502/AIT504
association and R08's backwash membership including MV304 need pairwise mapping too.
A path's device list is not a license to connect all its devices to each other.

## Remaining temporal-only nodes

After availability-only restoration:
**{", ".join(after["temporal_only"])}**.

AIT503 gains documentary paths through recovered P201/P202. Newly included P204
remains temporal-only because its control expression is ambiguous and its chemical
response is a projection. Thus restoring seven channels does not necessarily lower
the orphan count. Every variable can still receive self/temporal encoding; an orphan
is not evidence of physical independence.

Review priorities:

| Channels | What remains unresolved |
| --- | --- |
| AIT203, P204, P206 | Truncated dosing-control expressions; chemical assignments and responses; P204/P206 constant state effects |
| MV304 | Exact UF/backwash valve ports and affected measurement paths; MV303 recovery alone does not resolve MV304 |
| AIT401 | Analyzer sampling location, stream association and useful dependencies |
| AIT501, AIT502, AIT504 | Quality transport/separation projections excluded from conservative policy; original 2015 configuration needs verification |
| FIT504 | Recirculation/bypass meter boundary; do not assume it is a net RO outlet |
| P502 | 2015 standby/parallel arrangement; constant reference state |
| PIT501, PIT502, PIT503 | Actual pressure-tap positions, units and hydraulic branches |
| FIT601 | Meter placement and proposed P602 delivery/backwash relationship |
| P603 | Actual implemented/unused/standby role; constant reference state; absent from two 2020 exports does not establish its physical role |

## Source ambiguities and projections are still open

Five explicit documentary entries require source-expression review:

{table(ambiguous[["connection_id", "source_channel", "target_channel", "verification_needed"]])}

The remaining 26 catalogue projections cover storage, actuator/flow response,
chemistry, quality transport and RO coupling. Their exclusion is an evidence/profile
choice, not an absent-column problem. Review them as explicitly typed hypotheses;
do not promote all projections just to make the graph connected.

## What the new statistical analysis adds

The following selected stable changing-signal candidates cross availability-only
components or touch a remaining temporal-only variable:

{table(statistical[["lag_source", "lag_target", "best_change_lag_seconds", "best_change_r", "lag_stability_median_r", "review_flags"]].head(14))}

These support a separate statistical-information relation type in a future graph,
subject to eventual training-only estimation and conditional/state checks. They do
not identify pipe connections or prove a causal/transport direction. Examples:

- DPIT301/FIT301 → FIT601 at roughly 21/19 seconds are specific hypotheses for
  reviewing stage-6 information exchange, not a located flowmeter or verified return path.
- FIT201 → AIT203 and AIT203 → AIT202 support reviewing the previously isolated
  ORP sensor; they do not resolve ambiguous pump IDs in the documentary source.
- PIT501/PIT503 co-vary, but linking only those two creates a pressure-only component.
  A bridge to flow/process context still needs separate support. Flow–pressure signs
  are operating-state-dependent; full-period correlations can be misleading.

See the [full relationship audit](../relationships/comprehensive/COMPREHENSIVE.md)
and variable dossiers for nonlinear, state-conditioned, event and cross-release results.
No weights or final statistical edges are learned by this review.

## Mass conservation: missing variables were not the principal blocker

All four original groups already had their listed measurement members:

{table(mass[["constraint_id", "equipment", "members", "all_members_in_historical_graph", "all_members_observed_now", "reviewed_loss_enabled"]])}

Their context nodes preserve an inflow/outflow hypothesis. They **do not implement or
enforce conservation**. More complete measurements do not supply missing tank geometry,
unit conversions, control-volume boundaries, additional flows, time alignment or mode logic.

For a tank, the candidate physical equation is

`A(h) * dh/dt = sum(Q_in) - sum(Q_out) + Q_unmeasured_net`.

It needs a calibrated level measurement and compatible volume/time units. An actuator
state is not a flow rate: **P601 cannot be inserted as a numerical inflow term** merely
because its state is now observed. If a branch is unmeasured, establish a verified
zero-flow mode, obtain a meter/validated estimate, or model the unknown term explicitly
with its limitations. Do not silently set it to zero.

| Group | Investigation required before any numerical penalty |
| --- | --- |
| T101 | Level calibration/geometry; FIT101/FIT201 boundaries and units; recycled P601 return and drainage paths; valid operating modes |
| T301 | Confirm FIT301 represents tank outflow in each selected mode; valve/pump sequences, branches, calibration and units |
| T401 | UF production/backwash routing; actual net inflow and outflow; branch/storage changes and timestamp alignment |
| RO | FIT501/FIT502/FIT503 meter boundaries, bypass/recirculation and possible accumulation; FIT504 inside versus outside the control volume |

The full analysis found candidate tank net-flow/level-change correlations of about
0.634, 0.584 and 0.513. Those are boundary diagnostics, **not mass-balance validation**.
RO inlet = permeate + reject is not established while routing/recirculation remains open.
Quality measurements and pressure measurements require their own measurement/transport
relations; they are not additional volume-flow terms in a tank balance.

## Recommended next implementation sequence

1. Keep this historical graph as the baseline. Create a separately named official-2015
   graph with all 51 variable nodes and explicit observation/state masks.
2. Separate data availability from edge-evidence eligibility. The current builder
   cross-checks duplicate old availability/training metadata in `graph_nodes.csv` and
   `connection_evidence.csv`; changing the node registry alone will fail that consistency
   check. Regenerate both consistently or introduce a dataset-specific availability input.
   Because no split exists, use reference observation/variation metadata rather than
   claiming these are training-only statistics.
3. Review the ten restored documentary candidates and resolve the five source ambiguities.
   Inspect R05's missing pump/meter bridge and remaining measurement locations.
4. Add vetted statistical information edges as a separate relation type. They belong
   to the same typed graph, not necessarily a separate graph, and must stay distinguishable
   from physical influence and reverse-inference messages. Avoid blanket pressure-to-all
   or same-stage fully connected physical edges.
5. Preserve the four context factors, but keep numerical conservation losses disabled.
   Enable one verified control volume at a time after unit, geometry, boundary and masking
   checks. State-dependent gating must handle missing actuator states explicitly.
6. Once data selection/splits are decided, compare temporal-only, documentary, statistical
   augmentation and verified-physics variants under the same gap conditions. No split is
   selected here, and full-recording EDA must not be reused as held-out fitting input.

## Artifacts and scope

- `all_70_relationship_reviews.csv`: source evidence, old availability blockage and review category.
- `recovered_nodes.csv`, `all_51_node_reviews.csv`, `temporal_only_node_reviews.csv`.
- `connected_components.csv`, `equipment_path_coverage.csv`.
- `statistical_connectivity_review_candidates.csv`, `mass_balance_readiness.csv`.
- `availability_only_counterfactual_relationships.csv`: audit bookkeeping, not a model graph.
- `review_summary.json`: counts, source hashes and validation result.

Reproduce: `.venv/bin/python scripts/reassess_conservative_graph.py`.
"""
    (OUT / "REVIEW.md").write_text(text)


if __name__ == "__main__":
    main()
