"""Build analysis-first SWaT graphs, then add traceable documentary knowledge."""

import json
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill.analysis import file_hash
from swat_gapfill.data_first_graph import build_data_first, select_pair
from swat_gapfill.graph import read_csv, write_graph
from swat_gapfill.official_graph import build_official_graph, dump_csv

EDA = Path("reports/swat/relationships/comprehensive")
COSINE = EDA / "cosine"
OUT = Path("reports/swat/graph-data-first-2015-v2")
POLICY_PATH = Path("configs/data_first_graph_policy.json")


def table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(str(row.get(c, "")).replace("|", ";").replace("\n", " ") for c in columns)
            + " |"
        )
    return "\n".join(lines)


def describe(graph):
    adjacency = {n["node_id"]: set() for n in graph["nodes"]}
    for e in graph["message_edges"]:
        if e["source"] != e["target"]:
            adjacency[e["source"]].add(e["target"])
            adjacency[e["target"]].add(e["source"])
    remaining, components = set(adjacency), []
    while remaining:
        stack = [min(remaining)]
        remaining.remove(stack[0])
        group = []
        while stack:
            node = stack.pop()
            group.append(graph["nodes"][node]["name"])
            for neighbor in sorted(adjacency[node] & remaining):
                remaining.remove(neighbor)
                stack.append(neighbor)
        components.append(sorted(group))
    return sorted(components, key=lambda group: (-len(group), group))


def validate(graph, directory):
    nodes, edges = graph["nodes"], graph["message_edges"]
    assert len({n["name"] for n in nodes}) == len(nodes)
    assert sum(n["reconstruction_target"] for n in nodes) == 25
    assert all(not e["loss_enabled"] for e in edges)
    provenance = {
        r["connection_id"]
        for r in graph["selected_relationships"] + graph["statistical_relationships"]
    }
    provenance |= {g["constraint_id"] for g in graph["constraint_groups"]}
    for edge in edges:
        assert 0 <= edge["source"] < len(nodes) and 0 <= edge["target"] < len(nodes)
        assert edge["relation"] == "self" or edge["connection_id"] in provenance
    with np.load(directory / "graph_arrays.npz", allow_pickle=False) as arrays:
        assert arrays["edge_index"].tolist() == [
            [e["source"] for e in edges],
            [e["target"] for e in edges],
        ]
        assert arrays["edge_type"].tolist() == [e["relation_id"] for e in edges]
        assert arrays["target_mask"].sum() == 25
    assert {e["source"] for e in edges if e["relation"] == "self"} == set(range(len(nodes)))
    return {
        "nodes": len(nodes),
        "statistical_pairs": len(graph["statistical_relationships"]),
        "documentary_relations": len(graph["selected_relationships"]),
        "messages": len(edges),
        "components": len(describe(graph)),
        "temporal_only": len(graph["temporally_only_channels"]),
        "validated": True,
    }


def sensitivity(rows, policy):
    results = []
    for lag_cutoff in [0.10, 0.15, 0.20, 0.25, 0.30]:
        for cosine_cutoff in [0.60, 0.70, 0.80, 0.90, 0.95]:
            alternate = deepcopy(policy)
            alternate["lag"]["min_abs_block_median"] = lag_cutoff
            alternate["cosine_level"]["min_abs_full_centered_cosine"] = cosine_cutoff
            alternate["cosine_level"]["min_abs_block_median"] = cosine_cutoff
            decisions = [select_pair(row, alternate) for row in rows]
            results.append(
                {
                    "lag_block_threshold": lag_cutoff,
                    "cosine_threshold": cosine_cutoff,
                    "lag_pairs": sum(d["lag_selected"] for d in decisions),
                    "cosine_pairs": sum(d["cosine_selected"] for d in decisions),
                    "union_pairs": sum(
                        d["lag_selected"] or d["cosine_selected"] for d in decisions
                    ),
                }
            )
    dump_csv(OUT / "threshold_sensitivity.csv", results)
    matrix = pd.DataFrame(results).pivot(
        index="lag_block_threshold", columns="cosine_threshold", values="union_pairs"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix.to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, str(matrix.iloc[i, j]), ha="center", va="center")
    ax.set_xlabel("Centered-level cosine: full and block-median cutoff")
    ax.set_ylabel("Lagged-change block-median cutoff")
    ax.set_title("Selected sensor pairs: threshold sensitivity (other checks fixed)")
    fig.colorbar(im, ax=ax, label="Pair count")
    fig.tight_layout()
    for extension in ["png", "svg", "pdf"]:
        fig.savefig(OUT / f"threshold_sensitivity.{extension}", dpi=170)
    plt.close(fig)
    return results


def make_report(data, augmented, audit, policy, results, validation):
    selected = [
        {
            "ID": r["connection_id"],
            "pair": f"{r['source']} ↔ {r['target']}",
            "lag_rule": r["lag_selected"],
            "cosine_rule": r["cosine_selected"],
            "lag_s": int(r["best_change_lag_seconds"]),
            "change_r": f"{r['best_change_r']:.3f}",
            "lag_block_median": f"{r['lag_block_median']:.3f}",
            "centered_cosine": f"{r['centered_level_cosine']:.3f}",
            "cosine_block_median": f"{r['cosine_block_median']:.3f}",
        }
        for r in data["statistical_relationships"]
    ]
    pairs = {tuple(sorted((r["source"], r["target"]))) for r in data["statistical_relationships"]}
    additions = [
        {
            **r,
            "data_pair_overlap": tuple(sorted((r["source_channel"], r["target_channel"]))) in pairs,
        }
        for r in augmented["selected_relationships"]
    ]
    source_rows = read_csv(Path("configs/connection_sources.csv"))
    summaries = [{"stage": key, **value} for key, value in validation.items()]
    cosine_selected = [r for r in audit if r["cosine_selected"]]
    raw_example = max(audit, key=lambda r: r["raw_level_cosine"] - abs(r["centered_level_cosine"]))
    dictionary = {
        r["channel"]: r["physical_meaning"]
        for r in read_csv(Path("configs/channel_dictionary.csv"))
    }
    inventory = [
        {
            "channel": n["name"],
            "stage": n["stage"],
            "kind": n["node_type"],
            "physical_meaning": dictionary[n["name"]],
            "reference_unique": n["reference_unique"],
            "data_spatial": n["name"] not in data["temporally_only_channels"],
            "augmented_spatial": n["name"] not in augmented["temporally_only_channels"],
        }
        for n in data["nodes"]
    ]
    dump_csv(OUT / "variable_inventory.csv", inventory)
    context_rows = [
        {
            "context": "factor:" + g["constraint_id"],
            "equipment": g["equipment"],
            "members": "; ".join(m["channel"] + " (" + m["role"] + ")" for m in g["members"]),
            "unresolved_paths": "; ".join(g.get("additional_paths", [])),
            "needed": g["needed"],
        }
        for g in augmented["constraint_groups"]
    ]
    content = f"""# SWaT graph v2: analysis first, background knowledge second

## Purpose and scope

The goal is to reconstruct missing sensor measurements using each variable's temporal history and information from other variables. SWaT is a water-treatment testbed with six stages: raw-water storage, chemical dosing, ultrafiltration, dechlorination/UV, reverse osmosis (RO), and return/backwash. FIT means flow, LIT tank level, PIT pressure, DPIT differential pressure, AIT a water-quality analyzer, P pump, MV motorized valve. Actuator numbers are categorical state codes, not measured flow rates.

This graph uses the original 51 channels (25 continuous sensors and 26 actuators), with the official 2015 normal v1 recording as its statistical reference: 495,000 uninterrupted one-second observations. It is not a graph over rows/events; one variable is one node. Timestamps and Normal/Attack labels are not nodes. Other releases are retained in the collection but are not pooled into these similarity estimates. No train/test split is introduced.

**The construction order is now explicit:** (1) build and export a data-only graph from statistical analysis; (2) add separately typed documentary relationships and candidate balance contexts. Documents do not select stage-1 pairs. A weak measured correlation does not erase a documented control relationship added at stage 2. The earlier documentary-first v1 graph remains preserved as a historical comparison.

## Implemented stages and exact counts

{table(summaries, list(summaries[0]))}

The data-only intermediate contains 51 measured-variable nodes, self-messages and analysis-selected sensor pairs. Actuators remain present even when no stage-1 statistical edge is selected for them. The augmented graph adds four unmeasured balance-context nodes and 39 qualitative documentary dependencies. Each selected pair contributes two inference messages. Contexts add 24 membership messages, and the four new context nodes each get a self-message. Counts refer to model information exchange, not pipe counts.

## Variable inventory and physical meaning

This is the current source-backed dictionary; release-specific details still need verification. AIT analyzers measure different properties, not interchangeable chemistry variables. The spatial flags mean at least one non-self message exists at that stage, not that a physical connection is proved.

{table(inventory, list(inventory[0]))}

## Cosine analysis: definition, preprocessing and interpretation

For two channel histories x and y, cosine = Σ(x·y)/(sqrt(Σx²)·sqrt(Σy²)). It compares orientation of time-series vectors. +1 means aligned, −1 opposed, and 0 orthogonal. This is not a learned embedding similarity. Cross-channel units do not require concatenating channels into a shared physical unit: multiplicative scaling cancels, but additive offsets do not.

Four matrices were calculated for all **300 continuous-sensor pairs**:

1. **Raw level cosine:** original readings. Reported for diagnosis only; excluded from selection because positive offsets can inflate similarity.
2. **Centered level cosine:** subtract each sensor's mean, then cosine. This is exactly Pearson correlation, so it adds no independent vote beyond Pearson. Z-scoring each sensor gives the same cosine.
3. **Raw change cosine:** cosine of one-second increments x(t)−x(t−1), with no extra centering. This removes baseline levels but can miss delayed effects.
4. **Centered change cosine:** centered increments. This equals first-difference Pearson correlation. At a nonzero lag, separately centering the overlapping change vectors gives the dense lagged-change correlation already used in our analysis.

A concrete offset example in this recording is **{raw_example["source"]} / {raw_example["target"]}**: raw cosine is {raw_example["raw_level_cosine"]:.3f}, but centered cosine is {raw_example["centered_level_cosine"]:.3f}. The raw alignment largely disappears after removing offsets; raw cosine alone would therefore be misleading as a connection rule.

![Raw cosine](../relationships/comprehensive/cosine/raw_level_cosine.png)

![Centered cosine](../relationships/comprehensive/cosine/centered_level_cosine.png)

![Change cosine](../relationships/comprehensive/cosine/raw_change_cosine.png)

Centered cosine is recomputed after **local centering within each six-hour block**. There are 23 usable blocks; the last partial block is retained because it exceeds 3,600 samples. The analysis independently verifies the centered-cosine/Pearson identities to numerical precision. Constant/zero-energy centered vectors are undefined, not zero. No missing values are imputed. Arbitrary categorical actuator codes are not fed into a cosine calculation.

## Stage 1: precisely when do we select a data connection?

Two alternative evidence routes are allowed. A pair is included if **the lag rule OR the centered-level cosine rule passes every check**. If both pass, there is one pair carrying both evidence flags, not duplicated edges or a larger weight. Absolute scores allow both positive and negative associations; the sign is retained as evidence, not discarded or treated as negative similarity failure.

| Check | Lagged-change route | Centered-level cosine route |
| --- | --- | --- |
| Full-recording strength | absolute best lagged-change r ≥ 0.15 | absolute centered cosine ≥ 0.80 |
| Typical six-hour strength | absolute block median r ≥ 0.15 | absolute block median centered cosine ≥ 0.80 |
| Valid blocks | ≥ 10 | ≥ 10 |
| Sign agreement with full recording | ≥ 80% of valid blocks | ≥ 90% of valid blocks |
| Lag search | 0–300 s in both orientations; reject peak at 300 s | zero lag only |
| Existing actuator-conditioned sign-reversal flags | must be zero | must be zero |
| Raw cosine | does not select an edge | does not select an edge |

Lagged-change analysis compares Δx(t) with Δy(t+k), using only their overlap. Every whole-second lag up to 300 seconds is searched in both directions, and maximum absolute correlation chooses a candidate orientation and lag. **Stability is now recomputed for all 300 sensor pairs**, rather than inheriting the earlier strongest-pair shortlist. Within each six-hour block, the selected full-period lag is held fixed and both overlapping change vectors are locally centered. This checks repeatability of that selected lag, not independent discovery of the same peak in every block.

The state sign-reversal flags come from the previous actuator-conditioned **reading-level** correlation analysis. They are a conservative confounding warning; they do not directly establish a reversal of the lagged-change effect. A zero flag means no reversal was detected under those tests, not all conceivable modes have been checked. Strong flagged pairs are deferred for a state-aware graph rather than declared physically disconnected.

### Why these cutoffs, and what do they justify?

The 0.15 change cutoff retains modest repeatable incremental relationships that are weaker than operating-level correlations. It continues the previous EDA screen; it is a design choice, not a universal statistical significance threshold. The stricter 0.80 level cutoff limits additions based only on similar slow operating patterns. For two unit vectors it corresponds to an angle of about 36.9° for positive alignment (or strong opposite alignment when negative). Neither cutoff establishes causality or hydraulic adjacency.

Ten blocks require recurrence across multiple windows; 80%/90% sign agreement reduces reliance on an association whose sign frequently changes. Local centering and state flags help expose regime effects, but cannot eliminate shared controllers, slow trends or common causes. The block thresholds are deliberately inspectable and configurable in configs/data_first_graph_policy.json. They are **provisional hypotheses**, not tuned optimum values, p-values, probabilities or physical coefficients. Time autocorrelation means the 495,000 rows cannot be treated as that many independent experiments.

The threshold sensitivity below varies the change block-median cutoff from 0.10 to 0.30 and the full/block level-cosine cutoff from 0.60 to 0.95. Other criteria stay fixed, including the full lag-strength minimum 0.15 and sign/state checks. It measures graph sparsity sensitivity, not gap-filling performance. Thresholds should ultimately be selected on training/validation gaps, then assessed on held-out data.

![Threshold sensitivity](threshold_sensitivity.png)

{table([r for r in results if r["cosine_threshold"] == 0.8 or r["lag_block_threshold"] == 0.15], ["lag_block_threshold", "cosine_threshold", "lag_pairs", "cosine_pairs", "union_pairs"])}

## Every stage-1 selected pair

{table(selected, list(selected[0]))}

The cosine route selects {len(cosine_selected)} pairs before overlap with the lag route. A zero-lag pair has no temporal ordering. A lag-only interpretation uses the lag_source/lag_target fields in data_pair_selection_audit.csv; a cosine-only edge does not inherit a direction or delay from a failed lag candidate. The table shows candidate lag diagnostics even when lag_rule is false. Messages retain the appropriate statistical_level or statistical_change relation type.

The two directions let observed values help reconstruct either endpoint; they do not imply reciprocal physical causation. No score is used as a fixed attention weight. The future temporal encoder must control what timestamps are accessible; a reverse spatial message never authorizes future data in online inference.

Other comprehensive analyses provide diagnostics rather than extra independent votes: Spearman ranks/dendrograms, regularized partial correlation, nonlinear information with shifted controls, conditional analysis, actuator Cramér's V/eta-squared, transitions and cross-release comparisons. Their metrics remain in the pair audit. In particular, shifted-control information is not a mandatory gate in v2; some selected change relationships may have weak nonlinear level evidence. There is no rule saying that passing any one of every available analysis is sufficient.

**Categorical limitation:** stage 1 currently selects continuous-sensor pairs only. State associations and transition profiles are retained for review, but we have not invented universal comparable cosine scores or unvalidated actuator thresholds. All 26 actuator nodes are retained. Stage-2 documentary edges supply supported control context; a later empirical actuator rule should specify state occupancy, event counts and co-switch treatment before use.

## Stage 2: background knowledge adds other connection types

Documents add qualitative control/process dependencies independently of statistical strength. For example, tank-level participation in a valve command is a control edge; a valve-to-flow relationship concerns process response. These may aid reconstruction even if an actuator was constant in this recording or an interlock rarely fired. Documents can also corroborate a data-selected pair; such overlap is reported below, while distinct relation types and evidence IDs are retained.

We retain 39 explicit dependencies whose endpoints are observed and whose catalogue row has no flagged source-expression typo. Ten of these were previously blocked by missing channels: C001, C002, C007, C010, C011, C014–C017 and C053. Five ambiguous expressions (C018–C021, C039) remain excluded. The other 26 catalogue rows are inferred physical projections and remain hypotheses; **v2 does not automatically add them to force connectivity**.

Source registry:

{table(source_rows, list(source_rows[0]))}

The included edges primarily draw explicit dependencies from S2 and S3. S1/S4 give process context rather than independently verifying every included pair. Earlier/later published configurations are not guaranteed to match December 2015. Source claims are used qualitatively; exact PLC thresholds, state codes and executable gates remain unverified where noted.

{table(additions, ["connection_id", "source_channel", "target_channel", "relationship", "source_id", "source_locator", "data_pair_overlap"])}

Each documentary row produces forward and separately labeled reverse-inference messages. Full URLs, conditions and verification requirements are retained in knowledge_additions.csv and graph.json. An overlap is additional provenance/relation semantics, not an independent statistical confirmation. Whether these extra message types improve prediction must be tested.

Candidate balance membership is explicit:

{table(context_rows, list(context_rows[0]))}

Four additional context nodes group level/inflow/outflow channels for T101, T301, T401 and RO. They are architectural representations of candidate balance groups, with no measured history or target value. They preserve unmeasured-path warnings. All numerical physics losses stay disabled: a context connection does not implement mass conservation.

## Current connectivity, physics limits and work remaining

Final temporal-only variables: **{", ".join(augmented["temporally_only_channels"])}**. They have self/history information but no spatial neighbors under these rules. The final weakly connected components are:

"""
    for i, group in enumerate(describe(augmented), 1):
        content += f"{i}. {', '.join(group)}\n"
    content += """
Graph disconnection is an evidence/selection limitation, not evidence that the plant is physically disconnected. Specific unresolved items remain pressure-tap locations (including PIT502), FIT504 recirculation/bypass boundaries, AIT401 sampling location, P502 duty arrangement, P603 role, and exact backwash routing/MV304 ports. Constant pumps provide no switching-effect evidence. Documents and process diagrams must resolve locations; cosine cannot locate a pressure tap.

For tank physics, A(h)·dh/dt = ΣQin − ΣQout + Qunmeasured,net requires geometry, calibration, compatible units, verified boundaries and mode logic. Pump codes are not flow rates. FIT504's RO boundary and recycle/return paths remain unresolved. Numerical conservation penalties remain off until one control volume at a time is calibrated and validated.

Next steps:

1. Review threshold sensitivity and the complete per-pair pass/fail reasons. Decide whether a weaker or denser statistical graph is worth comparing; do not claim the current thresholds are optimal.
2. Verify release-specific tag locations, chemical assignments, ambiguous PLC expressions, pressure/flow bridges and balance boundaries. Record source locators for every promoted relationship.
3. Decide the split and artificial-gap scenarios later. Recompute scaling/means, similarities and graph selection using training data only. This EDA used the full reference, so evaluating those same design decisions on a purported untouched test subset without redesign would overstate independence.
4. Implement a temporal encoder with per-channel scaling, categorical embeddings, observation masks and elapsed-time information; temporal attention alone does not fix differing physical units. Then implement relation-aware graph attention and explicit offline/online temporal masking.
5. Compare temporal-only, data-only, data-plus-knowledge and eventually verified-physics variants under identical gaps. Use per-sensor error, gap length, multi-sensor gaps, regime changes and mode-dependent behavior. Cosine/attention scores are not causal strengths.

## Figures, audit files and reproduction

![Data-only graph](data_only/graph_grouped.png)

![Data plus knowledge](data_plus_knowledge/graph_grouped.png)

Blue edges represent documentary relationships, green statistical relationships, purple candidate context membership. Mixed bundles are gray. Numbers count displayed cross-group relationships, not strength or water flow. Within-stage connections are in stage_details.pdf. Reverse-inference/self messages are omitted from drawings, retained in exports. Red outlines identify temporal-only variables.

- data_pair_selection_audit.csv: all 300 sensor pairs with raw/centered/change cosine, lag/stability evidence, both rule decisions and every failed check.
- all_1275_pair_decisions.csv: full catalogue, including an explicit categorical-not-selected explanation where this version has no rule.
- selected_data_relationships.csv: exact stage-1 pair ledger, with both evidence flags on overlaps.
- knowledge_additions.csv: all stage-2 documentary rows, citations, conditions and data-pair overlap.
- deferred_catalogue_relationships.csv: every omitted catalogue relationship and verification notes.
- threshold_sensitivity.csv and figures: 25 configurations; diagnostic, not trained performance.
- data_only/ and data_plus_knowledge/: graph.json, nodes.csv, message_edges.csv, named_neighbors.csv, graph_arrays.npz, adjacency and grouped/detail plots (PNG/SVG/PDF). Arrays contain source/destination indices, relation IDs and a 25-sensor output mask; keep JSON for evidence and conditions. This mask is not an evaluation gap mask.
- validation.json: export checks and unchanged historical artifact hashes.

Reproduce, after the prior audit and comprehensive artifacts exist:

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_cosine.py
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/build_data_first_swat_graph.py
```

These scripts do not split data, interpolate missing readings, fit a model or enable a numerical physics loss. Historical v1 graphs remain available for comparison.
"""
    (OUT / "REPORT.md").write_text(content)
    doc = content.replace("](../relationships/", "](../reports/swat/relationships/")
    for name in ["data_only", "data_plus_knowledge"]:
        doc = doc.replace(f"]({name}/", f"](../reports/swat/graph-data-first-2015-v2/{name}/")
    doc = doc.replace(
        "](threshold_sensitivity.png)",
        "](../reports/swat/graph-data-first-2015-v2/threshold_sensitivity.png)",
    )
    Path("docs/data-first-graph-report.md").write_text(doc)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [
        Path("configs/connection_evidence.csv"),
        Path("configs/graph_nodes.csv"),
        Path("reports/swat/graph-conservative/graph.json"),
        Path("reports/swat/graph-official-2015/hybrid/graph.json"),
    ]
    before = {str(p): file_hash(p) for p in protected}
    policy = json.loads(POLICY_PATH.read_text())
    catalogue_path = EDA / "all_1275_pair_catalogue.csv"
    catalogue = pd.read_csv(catalogue_path)
    cosine = pd.read_csv(COSINE / "all_300_sensor_pairs.csv")
    stability = pd.read_csv(COSINE / "all_pair_lag_stability.csv")
    sensors = (
        catalogue[catalogue.pair_type.eq("sensor_sensor")]
        .merge(cosine, on=["source", "target"], validate="one_to_one")
        .merge(stability, on=["source", "target"], validate="one_to_one")
    )
    assert len(sensors) == 300
    rows = sensors.to_dict("records")
    documentary, _ = build_official_graph(
        Path("configs"), Path("reports/swat/graph-review-2015"), catalogue_path, "documentary"
    )
    data, augmented, audit = build_data_first(documentary, rows, policy)
    additional_inputs = [
        POLICY_PATH,
        COSINE / "all_300_sensor_pairs.csv",
        COSINE / "all_pair_lag_stability.csv",
        COSINE / "provenance.json",
        Path("configs/connection_sources.csv"),
        Path(__file__),
        Path("src/swat_gapfill/data_first_graph.py"),
        Path("src/swat_gapfill/graph_plot.py"),
    ]
    for graph in [data, augmented]:
        graph["input_hashes"].update({str(p): file_hash(p) for p in additional_inputs})
    results = sensitivity(rows, policy)
    dump_csv(OUT / "data_pair_selection_audit.csv", audit)
    dump_csv(OUT / "selected_data_relationships.csv", data["statistical_relationships"])
    audit_frame = pd.DataFrame(audit)
    all_pairs = catalogue.merge(
        audit_frame[["source", "target", "selected", "lag_reasons", "cosine_reasons"]],
        on=["source", "target"],
        how="left",
        validate="one_to_one",
    )
    all_pairs["selection_scope"] = np.where(
        all_pairs.pair_type.eq("sensor_sensor"),
        "continuous-sensor rule assessed",
        "no categorical edge-selection rule in v2; not evidence of no relationship",
    )
    all_pairs.to_csv(OUT / "all_1275_pair_decisions.csv", index=False)
    selected_pairs = {
        tuple(sorted((r["source"], r["target"]))) for r in data["statistical_relationships"]
    }
    additions = [
        {
            **r,
            "data_pair_overlap": tuple(sorted((r["source_channel"], r["target_channel"])))
            in selected_pairs,
        }
        for r in augmented["selected_relationships"]
    ]
    dump_csv(OUT / "knowledge_additions.csv", additions)
    selected_ids = {r["connection_id"] for r in additions}
    deferred = [
        {
            **r,
            "deferral_reason": "source ambiguity"
            if any(
                w in r["verification_needed"].lower() for w in ["typo", "malformed", "truncated"]
            )
            else "physical projection not promoted",
        }
        for r in read_csv(Path("configs/connection_evidence.csv"))
        if r["connection_id"] not in selected_ids
    ]
    dump_csv(OUT / "deferred_catalogue_relationships.csv", deferred)
    validation = {}
    for key, graph in [("data_only", data), ("data_plus_knowledge", augmented)]:
        directory = OUT / key
        # Strict JSON: unassessed auxiliary metrics are null, never NaN tokens.
        graph = json.loads(json.dumps(graph), parse_constant=lambda _: None)
        json.dumps(graph, allow_nan=False)
        write_graph(graph, directory)
        (directory / "GRAPH.md").write_text(
            f"# {graph['profile']}\n\n[Full data-first construction report](../REPORT.md).\n\n![Grouped graph](graph_grouped.png)\n"
        )
        neighbors = [
            {
                "source": graph["nodes"][e["source"]]["name"],
                "destination": graph["nodes"][e["target"]]["name"],
                **{k: v for k, v in e.items() if k not in {"source", "target"}},
            }
            for e in graph["message_edges"]
        ]
        dump_csv(directory / "named_neighbors.csv", neighbors)
        validation[key] = validate(graph, directory)
    assert before == {str(p): file_hash(p) for p in protected}
    (OUT / "validation.json").write_text(
        json.dumps(
            {"graphs": validation, "protected_unchanged": before, "decisions": len(audit)}, indent=2
        )
        + "\n"
    )
    make_report(data, augmented, audit, policy, results, validation)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
