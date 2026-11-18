"""Construct and report unsplit official-2015 documentary and EDA graph variants."""

import argparse
import json
from pathlib import Path

from swat_gapfill.graph import read_csv, write_graph
from swat_gapfill.official_graph import build_official_graph, dump_csv, validate_graph


def table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(str(row.get(c, "")).replace("|", ";").replace("\n", " ") for c in columns)
            + " |"
        )
    return "\n".join(lines)


def components(graph):
    adjacent = {n["node_id"]: set() for n in graph["nodes"]}
    for edge in graph["message_edges"]:
        if edge["source"] != edge["target"]:
            adjacent[edge["source"]].add(edge["target"])
            adjacent[edge["target"]].add(edge["source"])
    remaining = set(adjacent)
    result = []
    while remaining:
        stack = [min(remaining)]
        remaining.remove(stack[0])
        group = []
        while stack:
            node = stack.pop()
            group.append(graph["nodes"][node]["name"])
            for target in sorted(adjacent[node] & remaining):
                remaining.remove(target)
                stack.append(target)
        result.append(sorted(group))
    return sorted(result, key=lambda g: (-len(g), g))


def report(graphs, out, configs):
    graph = graphs["hybrid"]
    dictionary = {r["channel"]: r for r in read_csv(configs / "channel_dictionary.csv")}
    sources = read_csv(configs / "connection_sources.csv")
    all_evidence = read_csv(configs / "connection_evidence.csv")
    selected = {r["connection_id"] for r in graph["selected_relationships"]}
    nodes = [
        {
            "channel": n["name"],
            "stage": n["stage"],
            "kind": n["node_type"],
            "reference_unique": n["reference_unique"],
            "physical_meaning": dictionary[n["name"]]["physical_meaning"],
            "spatial_status": "temporal only"
            if n["name"] in graph["temporally_only_channels"]
            else "has spatial neighbors",
        }
        for n in graph["nodes"]
        if n["name"] in dictionary
    ]
    relations = graph["selected_relationships"]
    stats = [
        {
            "ID": r["connection_id"],
            "earlier": r["lag_source"],
            "later": r["lag_target"],
            "lag_s": r["best_change_lag_seconds"],
            "change_r": f"{float(r['best_change_r']):.3f}",
            "block_median_r": f"{float(r['lag_stability_median_r']):.3f}",
            "valid_blocks": r["lag_stability_valid_blocks"],
            "flags": r["review_flags"],
        }
        for r in graph["statistical_relationships"]
    ]
    summary = [
        {
            "variant": key,
            "variables": 51,
            "contexts": 4,
            "catalogue_relations": len(g["selected_relationships"]),
            "statistical_pairs": len(g["statistical_relationships"]),
            "typed_messages": len(g["message_edges"]),
            "components": len(components(g)),
            "temporal_only": len(g["temporally_only_channels"]),
        }
        for key, g in graphs.items()
    ]
    excluded = []
    for r in all_evidence:
        if r["connection_id"] not in selected:
            reason = (
                "Published expression ambiguity"
                if any(
                    w in r["verification_needed"].lower()
                    for w in ["typo", "malformed", "truncated"]
                )
                else "Physical projection; excluded from primary graph"
            )
            excluded.append(
                {
                    "ID": r["connection_id"],
                    "source": r["source_channel"],
                    "target": r["target_channel"],
                    "relationship": r["relationship"],
                    "reason": reason,
                    "verification_needed": r["verification_needed"],
                }
            )
    neighbor_rows = []
    for n in graph["nodes"]:
        for edge in graph["message_edges"]:
            if edge["target"] == n["node_id"] and edge["source"] != edge["target"]:
                neighbor_rows.append(
                    {
                        "destination": n["name"],
                        "receives_from": graph["nodes"][edge["source"]]["name"],
                        "relation": edge["relation"],
                        "evidence_id": edge["connection_id"],
                    }
                )
    dump_csv(out / "neighbor_connections.csv", neighbor_rows)
    dump_csv(out / "excluded_catalogue_relationships.csv", excluded)
    dump_csv(out / "variant_comparison.csv", summary)
    dump_csv(out / "variable_inventory.csv", nodes)
    content = f"""# SWaT gap-filling graph: construction, evidence and remaining work

This report describes an implemented, reproducible **exploratory graph for reconstructing missing sensor readings**. It introduces the dataset, enumerates every connection and distinguishes documented process relationships from statistical information paths. The primary artifact is `hybrid/graph.json`; the arrays are `hybrid/graph_arrays.npz`. This is a graph design, not a trained or evaluated gap-filling model.

## 1. Dataset and research objective

SWaT is a six-stage water-treatment testbed: raw-water storage, chemical dosing, ultrafiltration, dechlorination/UV, reverse osmosis (RO), and return/backwash operations. Instruments record flow (FIT), tank level (LIT), pressure (PIT), differential pressure (DPIT), and water-quality analyzer readings (AIT). P tags are pumps, MV tags are motorized valves, and UV401 is a UV unit. Numeric actuator codes represent categories, not continuous flow rates.

The graph covers the original **51 channels: 25 continuous sensor targets and 26 actuator context channels**. Reference observations are official **2015 normal v1**, 495,000 samples at one-second intervals. Timestamp and Normal/Attack labels are not process nodes. The wider multi-release collection remains intact; this graph is specifically scoped to these 51 channels and this reference audit. It does not assert all releases have identical topology or units.

Gap filling means using a channel's observed history and relevant neighboring channels to reconstruct hidden measurements. Later evaluation must hide known observations and compare reconstruction with their withheld true values. Real missing values have no direct ground truth. No train/test split, synthetic gaps, normalization fit, model training or performance claim is introduced here.

## 2. Progress from the historical graph

The older Kaggle-derived conservative graph had 44 variable nodes, four context nodes, 29 catalogue relationships and 130 typed messages. Its omitted channels were MV101, MV201, MV303, AIT201, P201, P202 and P204. All are observed in official 2015 v1. Ten documentary relationships blocked by their unavailable endpoints are now restored; documentary relations increase from 29 to 39.

P201, P202 and P204 are present but constant. Eleven actuators in total are constant in this recording: {", ".join(n["channel"] for n in nodes if n["kind"] == "actuator" and n["reference_unique"] == 1)}. A constant actuator may carry operating context and retain a published connection, but this recording cannot identify the effect of switching it.

## 3. Implemented graph variants

{table(summary, list(summary[0]))}

**Documentary** is the official-data baseline: 39 explicit documentary relationships. **Hybrid** is the primary exploratory graph: documentary plus the statistically screened sensor pairs listed below. **Exploratory** adds the historical builder's storage, quality-transport, membrane-quality and RO coupling projections, now with all endpoints available. These orange projected edges are physical hypotheses, not newly verified facts. Their complete evidence rows are exported in exploratory/selected_catalogue_relationships.csv. Actuator-flow and chemical-response projections remain excluded by this comparison profile.

All variants contain 55 nodes. Relationship counts differ from message counts: each selected pair contributes a forward message and a separately typed reverse-inference message; four context groups contribute 24 membership messages; all 55 nodes retain self-messages. Parallel messages of different relation types are preserved. Counts are not counts of pipes.

## 4. Nodes and physical meanings

{table(nodes, list(nodes[0]))}

The four additional nodes, factor:K1 through factor:K4, summarize candidate T101, T301, T401 and RO balance groups. They have no instrument reading and are not reconstruction targets. They receive member representations and return context; this will require an actual model implementation.

## 5. Documentary edge provenance: every included catalogue relationship

An explicit dependency means a cited document identifies a relationship. It can be a PLC control dependency, an interlock or a reported hydraulic influence; it need not be a pipe. For instance, LIT101→MV101 expresses a level-dependent valve decision, while MV101→FIT101 expresses valve/flow dependence. Downstream-to-upstream quality feedback is a control relationship rather than reversed water transport.

The source registry is reproduced below. The original published documents were catalogued earlier; this build uses that reviewed catalogue, not a fresh verification of 2015 PLC code. Published configuration differences and source qualifications remain attached to each edge.

{table(sources, list(sources[0]))}

{table(relations, ["connection_id", "source_channel", "target_channel", "relationship", "source_id", "source_locator", "operating_condition"])}

For each row, the forward message uses `<relationship>:catalogue`; the reverse uses `<relationship>:reverse_inference`. Both retain the evidence ID and documentary physical direction. Reverse inference lets a measured response help reconstruct an upstream variable; it does not reverse hydraulic flow. Full URLs, qualitative effects and verification notes are preserved in graph.json and selected_catalogue_relationships.csv.

## 6. Statistical additions: analysis, policy and exact edges

Inputs are the comprehensive 1,275-pair catalogue, which covers all unordered pairs among 51 channels. Statistical additions are limited to continuous-sensor pairs. First differences are Δx(t)=x(t)−x(t−1). The dense analysis calculates corr(Δx(t),Δy(t+k)) at every integer lag from zero to 300 seconds in both directions. It selects maximum absolute change correlation, retaining its sign and earlier/later orientation. FFT computation uses overlapping samples and overlap-specific moments, rather than circular wrapping.

Stability is assessed at the selected full-period lag in six-hour blocks. The underlying EDA stability screen was performed only on selected strong pairs, so unassessed pairs are not proven unrelated. The graph requires: the existing stable_change_association flag; at least ten valid blocks; at least 80% agreement in correlation sign; absolute block-median correlation at least 0.15; no optimum at the 300-second boundary; and zero flagged state-conditional sign reversals. These are explicit exploratory design thresholds, not optimized predictive hyperparameters or significance tests. No top-k edges are added to force connectivity. The sign-reversal screen comes from actuator-state-conditioned reading-level correlations; it is a cautionary flag, not a direct test of whether the selected lagged-change relationship reverses.

{table(stats, list(stats[0]))}

The earlier/later columns describe the selected lag association, not causal direction. At zero lag neither channel is earlier. Each pair gets `statistical_change:lag_association` and `statistical_change:reverse_inference` messages. The numerical lag and correlations remain provenance metadata, not hard time shifts or fixed GNN weights. Online models must never read future observations through reverse messages.

Other analyses—Spearman similarity/dendrograms, nonlinear information and shifted controls, regularized partial correlation, actuator-state conditioning, transition-response profiles and cross-release replication—provide interpretation and caveats. **They do not independently select additional edges in this version.** In particular, dendrogram proximity alone is not an edge rule; a large actuator-event response may reflect coordinated switching.

State-dependent candidates such as DPIT301/FIT601 and several RO flow/pressure pairs are deferred by this static policy even when their aggregate correlations are strong. They remain visible in statistical_selection_audit.csv. Zero flagged sign reversals means no reversal was found by the implemented checks, not invariance under every possible operating condition. Six-hour blocks within one recording are not independent external validation. Full-period EDA has influenced these choices; after the split decision, statistical discovery must be repeated within the training data, or evaluation must explicitly be labeled transductive/exploratory.

## 7. Balance contexts and physics readiness

"""
    for g in graph["constraint_groups"]:
        content += (
            f"- **{g['constraint_id']} ({g['equipment']}):** "
            + "; ".join(f"{m['channel']} as candidate {m['role']}" for m in g["members"])
            + f". Unresolved paths: {', '.join(g.get('additional_paths', []))}. Required: {g['needed']}.\n"
        )
    content += """
For a tank, the candidate law is A(h)·dh/dt = ΣQin − ΣQout + Qunmeasured,net. Before enabling a numerical residual, verify level calibration, geometry, compatible volume/time units, flowmeter boundaries, time alignment and production/backwash routing. P601's pump code is not a measured return flow. The RO inlet/product/reject equality is not established while FIT504 and recirculation boundaries remain unresolved.

Every exported message and group has loss_enabled=false. Structure preserves candidate physical context; learned aggregation does not guarantee conservation. No verified numerical physics penalty has been implemented.

## 8. Connectivity and remaining limitations

Primary graph weakly connected components (self loops excluded):

"""
    for i, group in enumerate(components(graph), 1):
        content += f"{i}. {', '.join(group)}\n"
    content += f"""
Temporal-only variables: **{", ".join(graph["temporally_only_channels"])}**. They retain history/self representation but cannot receive spatial messages in this version. These are limitations of the edge evidence, not proof of physical independence. A pressure-only pair can be statistically connected internally while still lacking a verified bridge to the RO flow group.

The following omitted catalogue rows explain outstanding work; they have not been silently promoted to make the graph connected.

{table(excluded, ["ID", "source", "target", "relationship", "reason", "verification_needed"])}

Additional priorities outside those rows: verify the P501–FIT501 pump/meter bridge; PIT501/PIT502/PIT503 pressure-tap locations; FIT504 bypass/recirculation boundary; AIT401 sample location; FIT601 and MV304 backwash routing; P502 duty/standby arrangement; and P603's implemented role. A diagram's list of devices on one path does not justify connecting every pair.

## 9. What to work on next

1. Verify 2015 P&ID/tag sheets and the five ambiguous source expressions (C018–C021, C039). Review chemical labels, actuator state codes and interlocks against the original release.
2. Resolve the specific bridges and measurement boundaries above. Promote a physical hypothesis only with a recorded source or explicit engineering assumption.
3. Define gap scenarios and chronological evaluation splits later; retain the current unsplit collection. Re-estimate statistical edges, lags and normalization using training data only.
4. Implement per-variable temporal encoders, continuous-value scaling and categorical actuator embeddings. Different units require scaling/appropriate embeddings; temporal attention alone does not solve unit differences. Carry observation masks and elapsed time since observation. Hide target values before computing any features.
5. Implement relation-aware message passing/attention. Operating conditions are metadata today, not executable gates; future mode gating must handle missing actuator states. Offline smoothing may use observations after a gap; online inference must be causal across all node and context computations.
6. Compare temporal-only, documentary, hybrid and exploratory graphs under identical artificial gaps. Measure per-sensor reconstruction error, different gap lengths and correlated/multi-sensor outages. Report whether added edges help rather than assuming connectivity guarantees improvement.
7. Calibrate and test one verified control volume before enabling any conservation loss. Keep unresolved flows explicit.

## 10. Reading the figures and exported files

![Primary grouped graph](hybrid/graph_grouped.png)

Stage circles organize variables; the center contains balance contexts. Blue edges are documentary, green statistical, orange projected (in the exploratory variant), purple balance membership. Gray inter-group bundles contain mixed relation types. Their numbers count displayed relationship/membership links, not pipes, strengths or delays. Within-circle edges appear in stage_details. Red node outlines mark temporal-only variables. Reverse inference and self-messages are omitted from these drawings but retained in the arrays. These visualizations are message graphs, not P&IDs.

![Primary stage detail](hybrid/stage_details.png)

`neighbor_connections.csv` lists every non-self incoming message by variable name and evidence ID. Each variant's `message_edges.csv` maps integer source/destination node IDs to `nodes.csv`. `graph_arrays.npz` has source-row/destination-row edge_index, relation IDs and a 25-sensor target mask; load with allow_pickle=False and keep graph.json alongside it. A target mask identifies candidate sensor outputs, not an evaluation missingness mask. `selected_statistical_relationships.csv` contains all analysis metrics; statistical_selection_audit.csv explains all 1,275 selection decisions. `excluded_catalogue_relationships.csv` covers primary documentary exclusions. Input hashes and policy are stored in graph.json, and validation.json records structural checks.

Reproduce from the repository root:

```bash
.venv/bin/python scripts/build_official_swat_graph.py
```

The historical graphs/configurations remain unchanged. This script consumes the earlier official-data audit and comprehensive relationship analysis, so those artifacts must exist first. This graph is not yet packaged as a self-contained training dataset or a trained model.
"""
    (out / "REPORT.md").write_text(content)
    Path("docs/official-2015-graph-report.md").write_text(
        content.replace("](hybrid/", "](../reports/swat/graph-official-2015/hybrid/")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/swat/graph-official-2015"))
    args = parser.parse_args()
    configs = Path("configs")
    review = Path("reports/swat/graph-review-2015")
    catalogue = Path("reports/swat/relationships/comprehensive/all_1275_pair_catalogue.csv")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graphs = {}
    validation = {}
    for profile in ["documentary", "hybrid", "exploratory"]:
        graph, decisions = build_official_graph(configs, review, catalogue, profile)
        validation[profile] = validate_graph(graph)
        directory = args.output_dir / profile
        write_graph(graph, directory)
        (directory / "GRAPH.md").write_text(
            f"# {graph['profile']}\n\n"
            "51 variable nodes + 4 balance-context nodes. "
            f"{len(graph['selected_relationships'])} catalogue relationships + "
            f"{len(graph['statistical_relationships'])} statistical pairs; "
            f"{len(graph['message_edges'])} directed typed messages.\n\n"
            "[Full construction and evidence report](../REPORT.md). "
            "No split or model fitting; numerical conservation losses disabled.\n\n"
            "![Grouped graph](graph_grouped.png)\n\n"
            "![Within-stage connections](stage_details.png)\n"
        )
        dump_csv(
            directory / "selected_catalogue_relationships.csv", graph["selected_relationships"]
        )
        if graph["statistical_relationships"]:
            dump_csv(
                directory / "selected_statistical_relationships.csv",
                graph["statistical_relationships"],
            )
        if profile == "hybrid":
            dump_csv(args.output_dir / "statistical_selection_audit.csv", decisions)
        graphs[profile] = graph
    report(graphs, args.output_dir, configs)
    (args.output_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
