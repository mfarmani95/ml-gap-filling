"""Experiment manifest for the physics phase (E0-E4 x seeds 0-4).

  PYTHONPATH=src .venv/bin/python scripts/physics_manifest.py
Writes reports/swat/physics-phase-20261123/experiment_manifest.csv with, per scenario and
seed: run folder, graph, physics weights, status, GPU, best step, checkpoint, code commit,
physics-config hash, graph hash, and whether the run was reused from an earlier round.
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports/swat/physics-phase-20261123/experiment_manifest.csv"
SEEDS = range(5)
SCENARIOS = {
    "E0": ("S4", "none", lambda s: "v2-on-S4" if s == 0 else f"p5-E0-S4-s{s}"),
    "E1": ("S4", "mass", lambda s: f"p5-E1-S4-mass-s{s}"),
    "E2": ("S4", "mass+actuator", lambda s: f"p5-E2-S4-mass-act-s{s}"),
    "E3": ("S2B", "none", lambda s: "v2-on-S2B" if s == 0 else f"p5-E3-S2B-s{s}"),
    "E4": ("S2B", "mass", lambda s: f"p5-E4-S2B-mass-s{s}"),
}


def gpu_of(name):
    for log in sorted((RUNS / "logs").glob("queue-physics*.log")) + sorted(
        (RUNS / "logs").glob("queue-v2-round3*.log")
    ):
        m = re.search(rf"started {re.escape(name)} on GPU (\d)", log.read_text())
        if m:
            return int(m.group(1))
    return None


def main():
    rows = []
    for sid, (graph, physics, namer) in SCENARIOS.items():
        for seed in SEEDS:
            name = namer(seed)
            d = RUNS / name
            cfg = (
                json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
            )
            meta, last_step = {}, 0
            if (d / "log.jsonl").exists():
                for line in (d / "log.jsonl").read_text().splitlines():
                    r = json.loads(line)
                    meta = r.get("meta", meta)
                    last_step = max(last_step, r.get("step", 0))
            result = (
                json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
            )
            evaluated = (RUNS / "eval_v3" / name / "summary.json").exists()
            phys_eval = (RUNS / "eval_physics" / name / "summary.json").exists()
            status = (
                "evaluated" if evaluated and phys_eval
                else "trained" if result
                else f"training (step {last_step})" if cfg
                else "queued"
            )  # fmt: skip
            rows.append(
                {
                    "scenario": sid,
                    "graph": graph,
                    "physics": physics,
                    "seed": seed,
                    "run": name,
                    "reused_from_round3": name in ("v2-on-S4", "v2-on-S2B"),
                    "lambda_mass": cfg.get("lambda_mass", 0.0),
                    "lambda_act": cfg.get("lambda_act", 0.0),
                    "steps": cfg.get("steps"),
                    "batch": cfg.get("batch"),
                    "status": status,
                    "gpu": gpu_of(name),
                    "best_step": result.get("best_step"),
                    "checkpoint": f"runs/{name}/best.pt" if (d / "best.pt").exists() else "",
                    "output_dir": f"runs/{name}",
                    "code_commit": (meta.get("code") or {}).get("commit"),
                    "code_dirty": (meta.get("code") or {}).get("dirty"),
                    "physics_config_sha1": meta.get("physics_config_sha1"),
                    "edges_sha1": meta.get("edges_sha1"),
                    "parameters": meta.get("parameters"),
                }
            )
    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table[["scenario", "seed", "run", "status", "gpu", "best_step"]].to_string())


if __name__ == "__main__":
    main()
