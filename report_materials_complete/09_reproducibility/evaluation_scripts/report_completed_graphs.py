"""Validate and explain the completed SWaT validation-only graph comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from compare_graphs_v3 import EVAL, LEVEL_FLOW, OFFLINE, ONLINE, ROOT, label

from swat_gapfill.gnn.data import load_relations
from swat_gapfill.gnn.stats import LONG, endpoint


def table(frame):
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(
                "—"
                if pd.isna(v)
                else f"{v:.4f}"
                if isinstance(v, float)
                else str(v).replace("|", ";")
                for v in row
            )
            + " |"
        )
    return "\n".join(lines)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(directory):
    nodes_path = ROOT / "reports/swat/graph-s2-data/S2/nodes.csv"
    nodes = pd.read_csv(nodes_path).node.tolist()
    hashes = {str(nodes_path.relative_to(ROOT)): digest(nodes_path)}
    counts = None
    rows = []
    for run in ONLINE + OFFLINE:
        source = EVAL / run
        sums = pd.read_csv(source / "sums.csv.gz")
        summary = json.loads((source / "summary.json").read_text())
        index = ["scenario", "block", "node"]
        if sums.duplicated(index).any():
            raise ValueError(f"Duplicate error-sum cells: {run}")
        support = sums.set_index(index)["count"].sort_index()
        if counts is None:
            counts = support
        pd.testing.assert_series_equal(counts, support, check_names=False)
        assert sums.node.nunique() == 23 and sums.block.nunique() == 18
        assert set(sums.node) == set(nodes) - set(
            pd.read_csv(nodes_path).query("kind != 'sensor' or target == False").node
        )
        assert set(sums.block) == set(range(18))
        assert np.isfinite(sums[["count", "abs", "sq"]]).all().all()
        expected = endpoint(sums, LEVEL_FLOW, LONG)
        np.testing.assert_allclose(expected, summary["primary_nrmse_levelflow_long"], rtol=1e-12)
        row = {
            "run": run,
            "cases": summary["cases"],
            "hour_blocks": 18,
            "scored_sensors": 23,
            "recomputed_primary_nrmse": expected,
        }
        paths = [source / "sums.csv.gz", source / "summary.json"]
        if not run.startswith("baseline"):
            run_dir = ROOT / "runs" / run
            config = json.loads((run_dir / "config.json").read_text())
            result = json.loads((run_dir / "result.json").read_text())
            assert summary["config"] == config
            relations = load_relations(config["graph"], nodes)
            graph_hash = hashlib.sha1(
                json.dumps({k: np.flatnonzero(v).tolist() for k, v in relations.items()}).encode()
            ).hexdigest()
            if "edges_sha1" in result:
                assert graph_hash == result["edges_sha1"], run
            checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            allowed = [value for key, value in checkpoint.items() if key.endswith(".allowed")]
            expected_mask = np.stack([np.eye(len(nodes), dtype=bool)] + list(relations.values()))
            assert allowed, run
            for value in allowed:
                np.testing.assert_array_equal(value.numpy(), expected_mask, err_msg=run)
            row["checkpoint_graph_mask_verified"] = True
            row["historical_graph_digest_recorded"] = "edges_sha1" in result
            log = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
            assert max(r.get("step", 0) for r in log) == config["steps"] == 40000
            assert config["seed"] == 0 and config["batch"] == 16 and config["model"] == "v2"
            row.update(
                graph=config["graph"],
                parameters=result["parameters"],
                best_step=result["best_step"],
                train_minutes=result["train_minutes"],
                graph_sha1=graph_hash,
            )
            paths += [run_dir / f for f in ["config.json", "result.json", "best.pt", "log.jsonl"]]
        for path in paths:
            hashes[str(path.relative_to(ROOT))] = digest(path)
        rows.append(row)
    for path in [
        ROOT / "configs/split_2015_v1.json",
        Path(__file__).resolve(),
        ROOT / "scripts/compare_graphs_v3.py",
        ROOT / "src/swat_gapfill/gnn/stats.py",
    ]:
        hashes[str(path.relative_to(ROOT))] = digest(path)
    pd.DataFrame(rows).to_csv(directory / "run_audit.csv", index=False)
    (directory / "provenance.json").write_text(
        json.dumps(
            {
                "source_sha256": hashes,
                "period": "validation only",
                "test_measurements_read": False,
                "support_check": "Identical scenario/hour/channel sample counts for all 20 evaluations",
                "checkpoint_link_limit": "Exports lack inference-time checkpoint hashes; analysis snapshots current best.pt, graph/config agreement and completed training logs. Historical inference identity cannot be cryptographically reconstructed.",
                "bootstrap": "4000 paired draws of 18 hourly blocks; conditional on one training seed; no multiplicity adjustment",
            },
            indent=2,
        )
        + "\n"
    )
    return pd.DataFrame(rows)


def extra_figures(runs, channels, directory):
    models = [r for r in ONLINE if not r.startswith("baseline") and "from-offline" not in r]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    columns = ["even_levelflow_nrmse", "noact_levelflow_nrmse"]
    for j, column in enumerate(columns):
        axes[0].bar(
            x + (j - 0.5) * 0.36,
            runs.loc[models, column],
            width=0.36,
            label=["Actuators visible", "Actuators hidden"][j],
        )
    axes[0].set_xticks(x, [label(r) for r in models], rotation=50, ha="right")
    axes[0].set_ylabel("Level/flow nRMSE, paired 15-minute gaps")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Same cases: dependence on actuator availability")
    chosen = [
        "v2-on-S2",
        "v2-on-S2bw",
        "v2-on-S4",
        "v2-on-S5",
        "v2-on-S1-full",
        "v2-on-S1-full-xbw",
    ]
    axes[1].bar(range(len(chosen)), channels.loc["FIT601", chosen])
    axes[1].set_xticks(range(len(chosen)), [label(r) for r in chosen], rotation=40, ha="right")
    axes[1].set_ylabel("FIT601 long-gap nRMSE")
    axes[1].set_title("Targeted backwash-edge hypothesis")
    fig.tight_layout()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(directory / "figures" / f"actuators_and_backwash.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    choose = ["v2-on-S2", "v2-on-S2B", "v2-on-S4", "v2-on-S5", "v2-on-S1-full"]
    for ax, scenarios, title in zip(
        axes,
        [("block60", "block300", "block900"), ("stage300", "stage900")],
        ["Single-sensor gaps", "Whole-stage gaps"],
    ):
        for run in choose:
            ax.plot(
                range(len(scenarios)),
                [runs.loc[run, "nrmse_" + s] for s in scenarios],
                marker="o",
                label=label(run),
            )
        ax.set_xticks(
            range(len(scenarios)),
            [s.replace("block", "").replace("stage", "") + " s" for s in scenarios],
        )
        ax.set_title(title)
        ax.set_ylabel("All-scored-sensor macro nRMSE")
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(directory / "figures" / f"gap_scenarios.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.analysis_dir
    if (out / "REPORT.md").exists():
        raise FileExistsError("Preserving existing completed report")
    audit_frame = audit(out)
    runs = pd.read_csv(out / "run_table.csv").set_index("run")
    channels = pd.read_csv(out / "channel_table.csv").set_index("node")
    boot = pd.read_csv(out / "paired_bootstrap.csv")
    metadata = audit_frame.set_index("run")
    for key in ["parameters", "best_step", "train_minutes"]:
        runs[key] = metadata[key]
    runs.to_csv(out / "run_table_with_metadata.csv")
    primary = boot[boot.subset.eq("primary: level+flow, long gaps")]
    narrow = boot[boot.subset.eq("primary without FIT502 (sensitivity)")]
    noact = runs[["even_levelflow_nrmse", "noact_levelflow_nrmse"]].copy()
    noact["ratio_hidden_visible"] = noact.noact_levelflow_nrmse / noact.even_levelflow_nrmse
    noact.to_csv(out / "actuator_availability.csv")
    extra_figures(runs, channels, out)
    cols = [
        "primary_nrmse",
        "primary_nmae",
        "overall_nrmse",
        "change_corr_levelflow_long",
        "coverage90_long",
        "parameters",
    ]
    online = runs.loc[ONLINE, cols].reset_index()
    offline = runs.loc[OFFLINE, cols].reset_index()
    selected_channels = channels.loc[
        ["FIT601", "FIT201", "FIT301", "FIT502", "FIT503", "PIT502"],
        [
            "v2-on-S2",
            "v2-on-S2bw",
            "v2-on-S2B",
            "v2-on-S4",
            "v2-on-S5",
            "v2-on-S1-full",
            "v2-on-S1-full-xbw",
        ],
    ].reset_index()
    report = f"""# Completed SWaT graph scenarios — validation analysis, 19 November 2026

## Main results

**Documented graph S4 is the strongest online model on the prespecified primary endpoint.** nRMSE is 0.2745, versus S2 0.3996 (31.3% lower), fully connected 0.3311 (17.1% lower), S2B 0.2923 and hybrid S5 0.2938. The S4−S2 paired hourly-block interval is −0.1386 to −0.1111. These results reverse the earlier round's conclusion that fully connected is best: the missing documented connections matter.

**The hybrid improves on S2 but adding every statistical edge is not automatically beneficial.** S5 is 26.5% lower than S2, yet 7.0% higher than S4 on the primary online endpoint. Its difference from S4 is +0.0193, interval +0.0113 to +0.0272. S2B also recovers much of the gap to S4, supporting the audit finding that the original replication/switch gate removed useful relations. No graph should be declared universally superior from one validation recording/seed.

**The backwash hypothesis is strongly supported within this run.** FIT601 long-gap nRMSE drops from 1.1659 in S2 to 0.0900 in S2bw (92.3% lower). S4/S5 reach about 0.095. Removing the eight backwash/FIT601 messages from fully connected raises FIT601 error from 0.1759 to 0.2434 and primary error from 0.3311 to 0.3409. The latter removal comparison holds model parameter count fixed. S2bw adds a relation type and parameters, so its addition test is not an isolated edge-only intervention.

**Correct connections outperform matched random connectivity.** S2 beats role/type-preserving R-S2 (0.3996 vs 0.4340); S5 beats capacity-matched R-S5 (0.2938 vs 0.4138, 29.0% lower). The latter interval is −0.1590 to −0.0727. This controls parameter count more directly than comparing S4 against the smaller fully connected model. It is one rewiring seed, not a distribution over random graphs; R-S5 retains 19 of its original 81 evidence edges.

**Actuator visibility is a major limitation.** On paired 15-minute-gap cases S4 rises from 0.2699 with actuators visible to 0.5918 hidden (2.19×). S2 goes from 0.4002 to 0.4960 (1.24×). With actuators hidden, S2 has lower error than S4; S5 is 0.5597, nearly tied with fully connected 0.5606, with an interval crossing zero. These models were not trained specifically for simultaneous actuator outages; this is an availability stress test, not evidence that actuator edges are inherently harmful.

**Offline differs from online.** S4 and S5 have almost identical offline primary nRMSE (0.2643/0.2654), while S5 has the best offline overall nRMSE (0.1531 vs S4 0.1580). That descriptive near-tie is not a tested equivalence claim. Do not pool offline and online outcomes: only offline is allowed future observations.

## What the new scenarios test

All use the same 53 nodes (51 recorded channels plus two actuator-group nodes), value/state/visibility features, train-fitted scaling and gap cases. AIT401 and FIT504 remain inputs but are not scored. Twenty validation exports cover 18 trained models plus online carry-forward and offline linear interpolation baselines. Nine new trained models are S4/S5 online and offline, online S2B, role/type-preserving R-S2/R-S5, S2 plus backwash edges, and fully connected minus backwash edges. All trained models finish 40,000 steps, batch16, seed0 with the same v2 temporal architecture; parameter count varies with relation types. Configs, final logs and best-checkpoint snapshots were checked. Every checkpoint's saved attention mask matches the currently reconstructed graph, including legacy runs without a recorded graph digest; the new runs also match their saved graph digests.

- **S0:** temporal-only, no cross-node messages.
- **S2:** 44 evidence edges from training-only statistical analysis; storage/dynamic/state relationships and co-switch group memberships.
- **S2B:** 139 evidence edges, adding weaker/unreplicated tier-B candidates.
- **S4:** 48 included documented physical/process/control relationships, plus the same group memberships. Sources and qualifying exclusions are detailed in docs/graph-audit-and-s4-s5-report.md. This is topology/process knowledge, not a numerical physics loss.
- **S5:** 81 evidence edges, union of statistical and documentary evidence with provenance/types retained. Counts include memberships as defined by the graph builder; forward/reverse computational messages are a different count.
- **R-S2/R-S5:** preserve roles, relation types and per-relation degrees; control which endpoints are paired while holding capacity fixed.
- **S2bw/S1-full-xbw:** targeted backwash addition/removal tests.

No new training or inference was needed here. Existing validation-v3 sufficient statistics were reaggregated, with source hashes saved. Validation exports do not contain an inference-time checkpoint hash; current checkpoint hashes and matching checkpoint graph masks/config/logs are an audit snapshot, not retrospective cryptographic proof of which bytes produced an old export. Existing results are preserved in their original directory.

## Data, endpoint and uncertainty

2015 normal-v1: startup excluded; chronological 84h training, 18h validation, 28h test with one-hour buffers. Only existing **validation** exports were read for performance. No 2015 test observations, attacks or external recording measurements were opened. Graph source tables reflect their prior training/replication analyses; 2023 influenced S2 selection and is not an independent generalization test.

The primary endpoint is the macro mean of per-cell nRMSE over 11 level/flow sensors × four gap scenarios: 5/15-minute single-sensor gaps and 5/15-minute stage outages. Each cell first pools squared error/count across cases and takes its square root; then cells receive equal weight. Errors are normalized by each sensor's training standard deviation. This is neither raw engineering-unit RMSE nor a pooled RMSE across all sensors. Secondary overall nRMSE gives equal weight to the six main gap scenarios across all 23 scored sensors.

The same scenario/hour/channel counts match across all 20 evaluations: 22,178 cases and 18 hourly blocks per export. Paired bootstrap resamples those same hour blocks for both models (4,000 draws, fixed seed1). Intervals reflect validation-time variability **conditional on one trained seed and one rewiring**, not training-seed variability. Windows overlap, 18 blocks are few, and many contrasts/subsets are reported without multiplicity adjustment. Bootstrap fractions are not classical p-values. Selected checkpoints and this study both use validation, so these are development results, not final held-out performance.

## Online results

{table(online)}

![Primary ranking and paired differences](figures/v3_primary_endpoint.png)

## Prespecified paired primary contrasts

Difference is B−A; negative means B has lower nRMSE.

{table(primary[["question", "a", "b", "diff", "ci_low", "ci_high"]])}

Excluding noise-dominated FIT502 does not change the principal S4/S5 versus S2 results:

{table(narrow[["question", "a", "b", "diff", "ci_low", "ci_high"]])}

## Offline results

{table(offline)}

Online-to-offline initialization also does not help the online S2 primary endpoint: 0.4019 transferred versus 0.3996 from scratch in this seed. This is descriptive; no new prespecified transfer bootstrap is added.

## Which sensors benefit, and where?

{table(selected_channels)}

![Per-sensor errors](figures/v3_channel_heatmap.png)

![Gap scenarios](figures/gap_scenarios.png)

FIT601 is the clearest recovered connection. FIT201 also improves with documented context (0.0713→0.0542 S2→S4). Benefits are not universal: S4 FIT301 remains above fully connected (0.3401 vs 0.3011), and FIT503 worsens (0.3599 vs S2 0.3293). FIT502 stays near 0.82–0.84 across good graphs, consistent with its weak reconstructability; adding a documented FIT501→FIT502 edge does not create missing information. PIT502 likewise gains little (roughly 0.21–0.22). These are limits in this data/resolution, not physical independence claims.

Stage-outage primary-subset nRMSE is S2 0.4159, S4 0.3096, S5 0.3264, fully connected 0.3470. S4 beats S2 in both single-sensor and whole-stage outages, so the earlier linear usefulness test's stage ranking does not directly predict the nonlinear GNN ranking. It screened candidate information, not guaranteed final model performance.

## Actuator-availability stress test

{table(noact.loc[ONLINE].reset_index())}

![Actuator visibility and backwash](figures/actuators_and_backwash.png)

Use the paired even-window visible-actuator cases as the reference, not all block900 cases. The hidden version masks all 26 actuator channels over the same gap. Each model still sees legitimate pre-gap history. Conditional intervals for the no-actuator differences are in paired_bootstrap.csv. All graph models remain better than the temporal-only S0 in this stress test, but documented-edge models lose their main advantage.

## Shape and uncertainty

S4 improves level/flow change correlation from S2's 0.414 to 0.513. This supports improved dynamics, not just a lower point error. Long-gap 90% interval coverage across scored sensors is S4 0.907, S2 0.895 and S5 0.879. Under actuator hiding S4 coverage averaged across scored channels drops to about 0.80 (see channel_scenario.csv for exact per-case aggregation). Average near-90% coverage is not proof of calibration for each channel, gap type or operating regime. Offline S5 coverage is 0.922, which may reflect conservative intervals; compare widths and stratified coverage.

## Conclusions and next work

1. Keep S4 as the strongest **online primary-endpoint** candidate, S2B as a useful statistical expansion and S5 as an offline/overall comparator. Do not claim physics-informed training: no numerical conservation residual was used.
2. Replicate S4, S2B, S5, fully connected and the role-preserving controls across training seeds/rewirings before choosing a final graph. S4's contrast against S2 also changes capacity; a dedicated S4-matched random/control would help.
3. Treat backwash connectivity as a supported engineering hypothesis; keep the parameter-matched removal result alongside the addition result. Avoid declaring all documentary edges beneficial from one aggregate score.
4. Evaluate missing actuator states deliberately: training with actuator outages, relation gating or separate sensor-only paths are candidate remedies, not implemented changes here.
5. Inspect per-channel confidence intervals/coverage and physical units, especially noisy RO outlets and analyzers. Do not remove difficult targets merely to improve the headline; FIT502 exclusion is a labeled sensitivity.
6. Freeze graph/model selection before opening the held-out 2015 test. A fixed-graph 2020 check is more independent than 2023, which helped select S2; no external evaluation is performed here.

## Reproduction and files

```bash
OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/compare_graphs_v3.py --require-complete --output-dir <new-directory>
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_completed_graphs.py --analysis-dir <new-directory>
```

run_table_with_metadata.csv contains errors, relation-dependent parameter counts, best steps and training times. paired_bootstrap.csv holds all prespecified subsets. channel_scenario.csv and channel_table.csv preserve channel detail. actuator_availability.csv uses matched cases. run_audit.csv and provenance.json record support checks, training/config/graph agreement and file digests. The audit reads graph tables and validation statistics, never test measurements. The original round-2 report and original gnn-results-v3 tables remain historical snapshots.
"""
    (out / "REPORT.md").write_text(report)
    print("Validated and reported", len(runs), "evaluations:", out / "REPORT.md")


if __name__ == "__main__":
    main()
