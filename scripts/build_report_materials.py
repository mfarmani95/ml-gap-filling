"""Assemble report_materials_complete/ from the repository (copies only; originals untouched).

  PYTHONPATH=src .venv/bin/python scripts/build_report_materials.py

Collects graph definitions, run registry, naming dictionary, results at every available level,
configuration snapshots, checkpoint checksums, dependency snapshot and existing figures. Master
metrics are recomputed from the raw evaluation sums (runs/eval_v3/*/sums.csv.gz), which are
the authoritative source; the hand-written Markdown documentation lives in the package itself.
Validation-period results only; the 2015 test period and raw SWaT files are never copied.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from swat_gapfill.gnn.data import (
    _degree_preserving_rewire,
    graph_edges,
    load_plant,
    load_relations,
)
from swat_gapfill.gnn.stats import LONG, cell_metrics, endpoint

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "report_materials_complete"
RUNS = ROOT / "runs"
REP = ROOT / "reports/swat"
MAIN = ("point", "block60", "block300", "block900", "stage300", "stage900")
LEVEL_FLOW = ["LIT101", "LIT301", "LIT401", "FIT101", "FIT201", "FIT301", "FIT401",
              "FIT501", "FIT502", "FIT503", "FIT601"]  # fmt: skip
GRAPHS = [
    "S0",
    "S1-random-0",
    "R-S2-0",
    "S1-full",
    "S1-full-xbw",
    "S2",
    "S2bw",
    "S2B",
    "S4",
    "S5",
    "R-S5-0",
]

# ------------------------------------------------------------------ naming

PHYS = {  # physics-phase scenario -> (graph, physics, canonical experiment)
    "E0": ("S4", "none", "v2-on-S4"),
    "E1": ("S4", "mass", "v2-on-S4+mass"),
    "E2": ("S4", "mass+actuator", "v2-on-S4+mass+act"),
    "E3": ("S2B", "none", "v2-on-S2B"),
    "E4": ("S2B", "mass", "v2-on-S2B+mass"),
}
DISPLAY = {
    "v2-on-S4": "S4", "v2-on-S4+mass": "S4 + mass", "v2-on-S4+mass+act": "S4 + mass + actuator",
    "v2-on-S2B": "S2B", "v2-on-S2B+mass": "S2B + mass",
}  # fmt: skip


def canonical(run):
    """Run folder -> (canonical experiment, seed, family, phase, historical aliases)."""
    if run.startswith("p5-"):
        sid = run.split("-")[1]
        seed = int(run.rsplit("-s", 1)[1])
        exp = PHYS[sid][2]
        return (
            exp,
            seed,
            "physics-guided training",
            "phase 5: physics (Nov 23-26)",
            [sid, f"{sid} seed {seed}"],
        )
    if run in ("v2-on-S4", "v2-on-S2B"):
        sid = "E0" if run.endswith("S4") else "E3"
        return (
            run,
            0,
            "graph topology",
            "phase 3: new graphs (Nov 18-19)",
            [f"{sid} seed 0 (reused)", f"{sid}"],
        )
    if run.startswith("v2-"):
        mode = "on" if run.startswith("v2-on") else "off"
        graph = run.split("-", 2)[2]
        exp = f"v2-{mode}-{graph}"
        aliases = []
        if graph == "S2-from-offline":
            exp = "v2-on-S2-init-off"
            aliases = ["v2-on-S2-from-offline", "S2, started from offline"]
        phase = (
            "phase 3: new graphs (Nov 18-19)"
            if graph in ("S4", "S5", "S2B", "S2bw", "S1-full-xbw", "R-S2-0", "R-S5-0")
            else "phase 2: model v2 (Nov 17)"
        )
        fam = "graph control" if graph.startswith(("S1", "R-", "S0")) else "graph topology"
        return exp, 0, fam, phase, aliases
    # round 1 (model v1)
    online = run.startswith("on-")
    g = run.removeprefix("on-").removesuffix("-seed0")
    exp = f"v1-{'on' if online else 'off'}-{g.replace('-from-offline', '-init-off')}"
    return (
        exp,
        0,
        "first model (v1)",
        "phase 1: first GNN (Nov 16-17)",
        [run, g if not online else f"on-{g}"],
    )


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def edges_sha1(relations):
    return hashlib.sha1(
        json.dumps({k: np.flatnonzero(v).tolist() for k, v in relations.items()}).encode()
    ).hexdigest()


# ------------------------------------------------------------------ builders


def graphs(nodes, node_table):
    out = PKG / "03_graph_construction"
    (out / "edge_lists").mkdir(parents=True, exist_ok=True)
    (out / "graph_definitions").mkdir(exist_ok=True)
    (out / "graph_statistics").mkdir(exist_ok=True)
    node_table.to_csv(out / "graph_definitions/nodes_shared_by_all_graphs.csv", index=False)
    stage = dict(zip(node_table.node, node_table.stage))
    kind = dict(zip(node_table.node, node_table.kind))
    groups = {
        r.node: r.members.split() for r in node_table.itertuples() if r.kind == "actuator_group"
    }
    scored = [r.node for r in node_table.itertuples() if r.kind == "sensor" and r.target]
    s2 = graph_edges("S2")
    rows, hashes = [], {}
    for g in GRAPHS:
        rel = load_relations(g, nodes)
        hashes[g] = edges_sha1(rel)
        if g == "S0":
            e = pd.DataFrame(columns=["source", "target", "relation"])
        elif g in ("S1-full", "S1-full-xbw"):
            m = rel["full"]
            r_, s_ = np.nonzero(m)
            e = pd.DataFrame(
                {
                    "source": [nodes[i] for i in s_],
                    "target": [nodes[i] for i in r_],
                    "relation": "full",
                }
            )
        elif g.startswith("S1-random"):
            e = _degree_preserving_rewire(graph_edges("S2"), np.random.default_rng(0))
        else:
            e = graph_edges(g)
        e.to_csv(out / f"edge_lists/{g}_edges.csv", index=False)
        ev = e[e.relation != "group_membership"] if len(e) else e
        deg = pd.Series(0, index=nodes)
        for s, t in zip(e.source, e.target):
            deg[s] += 1
            deg[t] += 1
        touched = set()
        for s, t in zip(ev.source, ev.target):
            touched |= set(groups.get(s, [s])) | set(groups.get(t, [t]))
        cross = sum(stage[s] != stage[t] for s, t in zip(ev.source, ev.target))
        rows.append(
            {
                "graph": g,
                "nodes": len(nodes),
                "evidence_edges": len(ev) if g not in ("S1-full", "S1-full-xbw") else int(len(e)),
                "membership_edges": int((e.relation == "group_membership").sum()) if len(e) else 0,
                "directed_messages_incl_reverse": int(sum(v.sum() for v in rel.values())),
                "relation_types": " ".join(sorted(k for k in rel if not k.endswith("_rev"))) or "(self only)",
                "density_undirected": round(len(e) / (len(nodes) * (len(nodes) - 1) / 2), 4) if g not in ("S1-full", "S1-full-xbw") else round(len(e) / (len(nodes) * (len(nodes) - 1)), 4),
                "cross_stage_evidence_edges": int(cross),
                "scored_targets_without_neighbour": " ".join(sorted(set(scored) - touched)) if g not in ("S1-full", "S1-full-xbw") else "",
                "edges_sha1_as_in_run_logs": hashes[g],
            }
        )  # fmt: skip
        deg.rename("degree").to_frame().assign(kind=[kind[n] for n in nodes], stage=[stage[n] for n in nodes]).to_csv(
            out / f"graph_statistics/{g}_degree.csv", index_label="node"
        )  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "graph_statistics/graph_summary.csv", index=False)
    for src in ("graph-s2-data", "graph-s4-physical"):
        dst = out / "graph_definitions" / src
        shutil.copytree(
            REP / src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("figures")
        )
    for f in ("connection_evidence.csv", "connection_sources.csv", "equipment_paths.csv",
              "unresolved_connections.csv", "channel_dictionary.csv", "physical_constraint_candidates.json"):  # fmt: skip
        shutil.copy(ROOT / "configs" / f, out / "graph_definitions" / f)
    _ = s2
    return hashes


def registry(hashes):
    rows = []
    folders = sorted(
        p.name for p in RUNS.iterdir()
        if p.is_dir() and (p / "config.json").exists() and p.name not in ("pilots", "failed")
    )  # fmt: skip
    for run in folders:
        d = RUNS / run
        cfg = json.loads((d / "config.json").read_text())
        res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
        meta = {}
        for line in (d / "log.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "meta" in r:
                meta = r["meta"]
                break
        exp, seed, fam, phase, aliases = canonical(run)
        graph = cfg.get("graph")
        lam_m, lam_a = cfg.get("lambda_mass", 0.0), cfg.get("lambda_act", 0.0)
        physics = "mass+actuator" if lam_a else ("mass" if lam_m else "none")
        ev3 = RUNS / "eval_v3" / run / "summary.json"
        evp = RUNS / "eval_physics" / run / "summary.json"
        ev3s = json.loads(ev3.read_text()) if ev3.exists() else {}
        rows.append(
            {
                "run_folder": run,
                "experiment": exp,
                "display_name": DISPLAY.get(exp, exp),
                "seed": cfg.get("seed", seed),
                "historical_aliases": "; ".join(aliases),
                "phase": phase,
                "family": fam,
                "model": f"GNN {cfg.get('model', 'v1')}",
                "mode": "online (causal)" if cfg.get("online") else "offline",
                "graph": graph,
                "graph_edges_sha1": meta.get("edges_sha1") or res.get("edges_sha1"),
                "graph_hash_matches_current_definition": (meta.get("edges_sha1") == hashes.get(graph)) if meta.get("edges_sha1") else "not recorded (pre-hash run)",
                "physics": physics,
                "lambda_mass": lam_m,
                "lambda_act": lam_a,
                "physics_config": cfg.get("physics_config"),
                "init_from": cfg.get("init"),
                "steps": cfg.get("steps"),
                "batch": cfg.get("batch"),
                "parameters": res.get("parameters"),
                "best_step": res.get("best_step"),
                "train_minutes": res.get("train_minutes"),
                "training_status": "completed" if res else "incomplete",
                "checkpoint": f"runs/{run}/best.pt" if (d / "best.pt").exists() else "",
                "checkpoint_in_github": run.startswith(("v2-", "p5-")),
                "eval_v2_val_metrics": f"runs/{run}/val_metrics.csv" if (d / "val_metrics.csv").exists() else "",
                "eval_v3_status": "evaluated (22,178 cases)" if ev3.exists() else "not evaluated with v3",
                "eval_physics_status": "evaluated (21,967 cases)" if evp.exists() else "not evaluated",
                "primary_nrmse_v3": ev3s.get("primary_nrmse_levelflow_long"),
                "primary_nmae_v3": ev3s.get("primary_nmae_levelflow_long"),
                "overall_nrmse_v3": ev3s.get("overall_nrmse"),
                "val_overall_mae_eval_v2": res.get("val_overall_mae"),
                "code_commit": (meta.get("code") or {}).get("commit"),
                "code_dirty": (meta.get("code") or {}).get("dirty"),
                "physics_config_sha1": meta.get("physics_config_sha1"),
                "notes": NOTES.get(run, ""),
            }
        )  # fmt: skip
    for kind in ("mean", "locf_causal", "locf", "linear"):
        ev3 = RUNS / "eval_v3" / f"baseline_{kind}" / "summary.json"
        s = json.loads(ev3.read_text()) if ev3.exists() else {}
        rows.append({"run_folder": f"baselines ({kind})", "experiment": f"baseline-{kind}",
                     "display_name": {"mean": "training mean", "locf_causal": "carry forward (online)", "locf": "carry forward + back-fill", "linear": "linear interpolation (offline)"}[kind],
                     "mode": "online (causal)" if kind in ("mean", "locf_causal") else "offline", "graph": "", "physics": "none",
                     "family": "baseline", "phase": "all phases", "training_status": "no training",
                     "eval_v3_status": "evaluated (22,178 cases)" if ev3.exists() else "",
                     "primary_nrmse_v3": s.get("primary_nrmse_levelflow_long"), "primary_nmae_v3": s.get("primary_nmae_levelflow_long"),
                     "overall_nrmse_v3": s.get("overall_nrmse")})  # fmt: skip
    reg = pd.DataFrame(rows)
    out = PKG / "06_experiment_catalog"
    out.mkdir(parents=True, exist_ok=True)
    reg.to_csv(out / "experiment_registry.csv", index=False)
    reg[reg.training_status == "completed"].to_csv(out / "completed_runs.csv", index=False)
    # naming dictionary: one row per experiment
    nd = []
    for exp, part in reg.groupby("experiment", sort=False):
        r = part.iloc[0]
        nd.append(
            {
                "experiment": exp,
                "display_name": r.display_name,
                "historical_names_and_aliases": "; ".join(sorted({a for s in part.historical_aliases.dropna() for a in s.split("; ") if a})),
                "run_folders": " ".join(part.run_folder),
                "seeds": " ".join(str(int(s)) for s in sorted(part.seed.dropna())),
                "n_runs": len(part),
                "model": r.model,
                "mode": r["mode"],
                "graph": r.graph,
                "physics": r.physics,
                "lambda_mass": r.lambda_mass,
                "lambda_act": r.lambda_act,
                "training_status": "; ".join(sorted(set(part.training_status))),
                "evaluation_status": "; ".join(sorted(set(part.eval_v3_status.dropna()))),
                "results": "07_results/master_results/run_metrics_v3.csv" if "v3" in str(r.eval_v3_status) else "07_results/master_results/round1_eval_v2_metrics.csv",
                "checkpoints": " ".join(c for c in part.checkpoint.dropna() if c),
                "phase": r.phase,
                "family": r.family,
            }
        )  # fmt: skip
    nd = pd.DataFrame(nd)
    nd.to_csv(out / "experiment_naming_dictionary.csv", index=False)
    return reg, nd


NOTES = {
    "v2-on-S4": "Graph-phase run; reused unchanged as physics-phase E0 seed 0 after a step-for-step reproduction check (pilots/reuse-check-S4-s0).",
    "v2-on-S2B": "Graph-phase run; reused unchanged as physics-phase E3 seed 0 (pilots/reuse-check-S2B-s0).",
    "p5-E0-S4-s4": "Retrained after an out-of-memory crash at step 0 (failed attempt kept in runs/failed/).",
    "p5-E3-S2B-s1": "Retrained after out-of-memory crash at step 0; one restart for a queue fix (runs/failed/).",
    "p5-E3-S2B-s2": "Retrained after out-of-memory crash at step 0.",
    "p5-E3-S2B-s3": "Retrained after out-of-memory crash at step 0 (GPU 4).",
    "p5-E3-S2B-s4": "Retrained after out-of-memory crash at step 0 (GPU 5).",
    "p5-E1-S4-mass-s0": "Training completed; evaluation re-run from the saved checkpoint after an OOM during evaluation.",
    "p5-E1-S4-mass-s2": "Evaluation re-run from saved checkpoint after an OOM during evaluation.",
    "p5-E1-S4-mass-s3": "Evaluation re-run from saved checkpoint after an OOM during evaluation.",
    "p5-E2-S4-mass-act-s0": "Evaluation re-run from saved checkpoint after an OOM during evaluation.",
    "p5-E2-S4-mass-act-s4": "Evaluation re-run from saved checkpoint after an OOM during evaluation.",
    "p5-E4-S2B-mass-s0": "Evaluation re-run from saved checkpoint after an OOM during evaluation.",
    "on-S0-from-offline-seed0": "Round-1 transfer run; not re-scored with evaluation v3 (no change_corr).",
}


def results(reg):
    out = PKG / "07_results"
    for sub in ("master_results", "per_seed", "per_channel", "per_gap_scenario", "per_stage",
                "paired_comparisons", "physical_consistency", "actuator_responses", "robustness",
                "raw_evaluation_exports"):  # fmt: skip
        (out / sub).mkdir(parents=True, exist_ok=True)
    plant = load_plant()
    scale = dict(zip(plant.nodes, plant.scale))
    stage = dict(zip(plant.nodes, plant.stages))
    master, cells_all = [], []
    exp_of = dict(zip(reg.run_folder, reg.experiment))
    seed_of = dict(zip(reg.run_folder, reg.seed))
    mode_of = dict(zip(reg["run_folder"], reg["mode"]))
    for d in sorted((RUNS / "eval_v3").iterdir()):
        run = d.name
        s = pd.read_csv(d / "sums.csv.gz")
        c = cell_metrics(s, scale)
        key = run if run in exp_of else f"baselines ({run.removeprefix('baseline_')})"
        exp = exp_of.get(key, run)
        mode = mode_of.get(key, "")
        seed = seed_of.get(key, np.nan)
        c.insert(0, "experiment", exp)
        c.insert(1, "run_folder", run)
        c.insert(2, "seed", seed)
        c.insert(3, "mode", mode)
        c["stage"] = c.node.map(stage)
        cells_all.append(c)
        scen = c.groupby("scenario")[
            ["nrmse", "nmae", "coverage90", "width90", "change_corr"]
        ].mean()
        m = {
            "experiment": exp, "run_folder": run, "seed": seed, "mode": mode,
            "evaluation": "v3 (validation, 22,178 cases, 18 hourly blocks)",
            "primary_nrmse": endpoint(s, LEVEL_FLOW, LONG, "nrmse"),
            "primary_nmae": endpoint(s, LEVEL_FLOW, LONG, "nmae"),
            "primary_nrmse_without_FIT502": endpoint(s, [n for n in LEVEL_FLOW if n != "FIT502"], LONG, "nrmse"),
            "overall_nrmse": scen.loc[list(MAIN), "nrmse"].mean(),
            "overall_nmae": scen.loc[list(MAIN), "nmae"].mean(),
            "levelflow_actuators_visible_nrmse": endpoint(s, LEVEL_FLOW, ("block900_even",)),
            "levelflow_actuators_hidden_nrmse": endpoint(s, LEVEL_FLOW, ("block900_noact",)),
            "change_corr_levelflow_long": c[c.scenario.isin(LONG) & c.node.isin(LEVEL_FLOW)].change_corr.mean(),
            "coverage90_long": c[c.scenario.isin(LONG)].coverage90.mean(),
            "width90_long": c[c.scenario.isin(LONG)].width90.mean(),
            **{f"nrmse_{k}": v for k, v in scen.nrmse.items()},
            **{f"nmae_{k}": v for k, v in scen.nmae.items()},
        }  # fmt: skip
        master.append(m)
        shutil.copytree(d, out / "raw_evaluation_exports" / "eval_v3" / run, dirs_exist_ok=True)
    master = pd.DataFrame(master)
    master.to_csv(out / "master_results/run_metrics_v3.csv", index=False)
    cells = pd.concat(cells_all, ignore_index=True)
    cells.to_csv(
        out / "per_channel/channel_scenario_metrics_v3.csv.gz", index=False, compression="gzip"
    )
    stg = (
        cells[cells.scenario.isin(MAIN)]
        .groupby(["experiment", "run_folder", "seed", "mode", "scenario", "stage"])[
            ["nrmse", "nmae", "coverage90"]
        ]
        .mean()
        .reset_index()
    )
    stg.to_csv(out / "per_stage/stage_scenario_metrics_v3.csv", index=False)
    gap = master.melt(id_vars=["experiment", "run_folder", "seed", "mode"],
                      value_vars=[c for c in master.columns if c.startswith(("nrmse_", "nmae_"))])  # fmt: skip
    gap[["metric", "gap_scenario"]] = gap.variable.str.split("_", n=1, expand=True)
    gap.drop(columns="variable").to_csv(
        out / "per_gap_scenario/gap_scenario_metrics_v3.csv", index=False
    )
    # round-1/2 evaluation v2 tables
    r1 = []
    for run in reg.run_folder:
        f = RUNS / run / "val_metrics.csv"
        if f.exists():
            t = pd.read_csv(f).assign(run_folder=run, experiment=exp_of[run], mode=mode_of[run])
            r1.append(t)
    pd.concat(r1).to_csv(out / "master_results/all_runs_eval_v2_val_metrics.csv", index=False)
    r1s = pd.concat(r1)
    summ = (
        r1s[r1s.scenario.isin(MAIN)]
        .groupby(["experiment", "run_folder", "mode", "scenario"])[["mae", "rmse"]]
        .mean()
        .reset_index()
    )
    summ.to_csv(out / "master_results/round1_eval_v2_metrics.csv", index=False)
    # physics phase
    phys = REP / "physics-phase-20261123"
    for f, sub in [("seed_results.csv", "per_seed"), ("scenario_summary.csv", "master_results"),
                   ("paired_comparisons.csv", "paired_comparisons"), ("channel_metrics.csv", "per_channel"),
                   ("gap_scenario_metrics.csv", "per_gap_scenario"), ("physics_residual_metrics.csv", "physical_consistency"),
                   ("actuator_flow_metrics.csv", "actuator_responses"), ("actuator_availability.csv", "robustness"),
                   ("experiment_manifest.csv", "master_results")]:  # fmt: skip
        t = pd.read_csv(
            phys / f,
            header=[0, 1] if f == "scenario_summary.csv" else 0,
            index_col=0 if f == "scenario_summary.csv" else None,
        )
        if "scenario" in t.columns:
            t.insert(
                0,
                "experiment",
                t.scenario.map({k: v[2] for k, v in PHYS.items()}).fillna(t.scenario),
            )
        target = out / sub / f"physics_{f}"
        t.to_csv(target)
    shutil.copytree(
        RUNS / "eval_physics", out / "raw_evaluation_exports" / "eval_physics", dirs_exist_ok=True
    )
    # graph phase (19 Nov) tables
    g = REP / "gnn-results-v3-completed-20261119"
    for f, sub in [("paired_bootstrap.csv", "paired_comparisons"), ("actuator_availability.csv", "robustness"),
                   ("run_table_with_metadata.csv", "master_results"), ("channel_table.csv", "per_channel")]:  # fmt: skip
        shutil.copy(g / f, out / sub / f"graphphase_{f}")
    shutil.copytree(
        RUNS / "baselines", out / "raw_evaluation_exports" / "baselines_eval_v2", dirs_exist_ok=True
    )
    return master


def snapshots(reg):
    out = PKG / "09_reproducibility"
    (out / "configuration_snapshots/runs").mkdir(parents=True, exist_ok=True)
    (out / "run_manifests").mkdir(exist_ok=True)
    (out / "dependencies").mkdir(exist_ok=True)
    rows = []
    for run in reg.run_folder:
        d = RUNS / run
        if not d.exists():
            continue
        dst = out / "configuration_snapshots/runs" / run
        dst.mkdir(exist_ok=True)
        for f in ("config.json", "result.json", "log.jsonl"):
            if (d / f).exists():
                shutil.copy(d / f, dst / f)
        if (d / "best.pt").exists():
            rows.append({"artifact": f"runs/{run}/best.pt", "purpose": "checkpoint used for all reported metrics",
                         "size_bytes": (d / "best.pt").stat().st_size, "sha256": sha256(d / "best.pt"),
                         "in_github": run.startswith(("v2-", "p5-")),
                         "retrieval": "in the repository at this path" if run.startswith(("v2-", "p5-")) else
                         "local only on the training server (/scr/farmani/SWAT); round-1 v1 checkpoints were never pushed"})  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "run_manifests/checkpoint_manifest.csv", index=False)
    for f in RUNS.glob("queue_*.json"):
        shutil.copy(f, out / "run_manifests" / f.name)
    for d in (RUNS / "pilots").iterdir():
        dst = out / "run_manifests/pilots" / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "log.jsonl"):
            if (d / f).exists():
                shutil.copy(d / f, dst / f)
    for d in (RUNS / "failed").iterdir():
        dst = out / "run_manifests/failed_attempts" / d.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            shutil.copy(f, dst / f.name)
    for f in ("split_2015_v1.json", "physics_v1.json", "data_first_graph_policy.json"):
        shutil.copy(ROOT / "configs" / f, out / "configuration_snapshots" / f)
    shutil.copy(
        REP / "physics-phase-20261123/physics_weights.json",
        out / "configuration_snapshots/physics_weights.json",
    )
    shutil.copy(ROOT / "pyproject.toml", out / "dependencies/pyproject.toml")
    shutil.copy(ROOT / "requirements-dev.lock", out / "dependencies/requirements-dev.lock")
    freeze = subprocess.run(["uv", "pip", "freeze", "--python", str(ROOT / ".venv/bin/python")],
                            capture_output=True, text=True).stdout  # fmt: skip
    (out / "dependencies/environment_freeze.txt").write_text(freeze)
    commits = reg.groupby(
        reg.code_commit.fillna("not recorded (runs before 2026-11-23)")
    ).run_folder.apply(lambda s: " ".join(s))
    commits.to_csv(out / "run_manifests/runs_by_code_commit.csv")
    for f in ("evaluate_v3.py", "evaluate_physics.py", "analyze_physics_phase.py", "compare_graphs_v3.py",
              "report_completed_graphs.py", "physics_feasibility.py", "build_physics_config.py",
              "select_physics_weights.py", "train_gnn.py", "run_queue.py", "physics_manifest.py",
              "plot_physics_timeseries.py", "export_report_traces.py", "build_report_materials.py",
              "build_physical_graph.py", "build_s2_graph.py", "audit_edges_2015_train.py",
              "summarize_edge_audit.py", "plot_graphs_v3.py", "plot_results.py", "plot_predictions.py"):  # fmt: skip
        (out / "evaluation_scripts").mkdir(exist_ok=True)
        shutil.copy(ROOT / "scripts" / f, out / "evaluation_scripts" / f)


FIGURE_SOURCES = [  # (source dir, package subfolder, what)
    ("reports/swat/edge-analysis-2015-train/figures", "08_figures/topology_figures/edge_analysis", "edge evidence (v3 analysis)"),
    ("reports/swat/edge-audit-2015-train/figures", "08_figures/topology_figures/edge_audit", "edge audit"),
    ("reports/swat/graph-s4-physical/figures", "08_figures/topology_figures/s4_s5_graphs", "S4/S5 graphs"),
    ("reports/swat/gnn-results/figures", "08_figures/supplementary_figures/rounds_1_2_original", "round 1-2 figures (eval v2, single seed)"),
    ("reports/swat/gnn-results-v3/figures", "08_figures/supplementary_figures/graph_phase_v3_18nov", "18 Nov partial v3 figures (superseded)"),
    ("reports/swat/gnn-results-v3-completed-20261119/figures", "08_figures/supplementary_figures/graph_phase_v3_19nov", "19 Nov completed graph phase"),
    ("reports/swat/physics-phase-20261123/feasibility/figures", "08_figures/physics_figures/feasibility", "physics feasibility"),
    ("reports/swat/physics-phase-20261123/figures", "08_figures/physics_figures/five_seed_original", "five-seed physics figures as generated in the phase"),
]  # fmt: skip


def figures():
    inv = []
    for src, dst, what in FIGURE_SOURCES:
        s, d = ROOT / src, PKG / dst
        d.mkdir(parents=True, exist_ok=True)
        for f in sorted(s.glob("*")):
            if f.suffix in (".png", ".pdf", ".svg"):
                shutil.copy(f, d / f.name)
                if f.suffix == ".png":
                    inv.append(
                        {
                            "figure": f.stem,
                            "package_path": f"{dst}/{f.stem}.[png|pdf|svg]",
                            "origin": src,
                            "group": what,
                        }
                    )
    pd.DataFrame(inv).to_csv(PKG / "08_figures/copied_figure_inventory.csv", index=False)


def physics_materials():
    out = PKG / "05_physics_formulations"
    (out / "fitted_parameters").mkdir(parents=True, exist_ok=True)
    (out / "feasibility_results").mkdir(exist_ok=True)
    p = REP / "physics-phase-20261123"
    shutil.copy(p / "physics_parameters.csv", out / "fitted_parameters/physics_parameters.csv")
    shutil.copy(ROOT / "configs/physics_v1.json", out / "fitted_parameters/physics_v1.json")
    shutil.copy(p / "physics_weights.json", out / "fitted_parameters/physics_weights.json")
    for f in (p / "feasibility").glob("*.csv"):
        shutil.copy(f, out / "feasibility_results" / f.name)
    shutil.copy(
        p / "physics_feasibility_report.md",
        out / "feasibility_results/physics_feasibility_report_original.md",
    )
    shutil.copy(
        ROOT / "src/swat_gapfill/gnn/physics.py", out / "physics_loss_implementation_physics.py"
    )


def main():
    PKG.mkdir(exist_ok=True)
    plant = load_plant()
    node_table = pd.read_csv(REP / "graph-s2-data/S2/nodes.csv")
    hashes = graphs(plant.nodes, node_table)
    reg, _ = registry(hashes)
    results(reg)
    snapshots(reg)
    figures()
    physics_materials()
    (PKG / "04_model_architecture/model_configurations").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        ROOT / "src/swat_gapfill/gnn/model.py",
        PKG / "04_model_architecture/model_configurations/model.py",
    )
    shutil.copy(
        ROOT / "src/swat_gapfill/gnn/masking.py",
        PKG / "04_model_architecture/model_configurations/masking.py",
    )
    print("registry rows", len(reg), "experiments", reg.experiment.nunique())


if __name__ == "__main__":
    main()
