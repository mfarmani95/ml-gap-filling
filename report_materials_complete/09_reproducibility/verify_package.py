"""Automated consistency checks for report_materials_complete (packaged files only).

Run from the package root:   python 09_reproducibility/verify_package.py [--run-figures]
Exits non-zero if any check fails; writes 09_reproducibility/verification_report.md.
"""

import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
R = PKG / "07_results"
LONG = ("block300", "block900", "stage300", "stage900")
LF = [
    "LIT101",
    "LIT301",
    "LIT401",
    "FIT101",
    "FIT201",
    "FIT301",
    "FIT401",
    "FIT501",
    "FIT502",
    "FIT503",
    "FIT601",
]
PHYS = ["v2-on-S4", "v2-on-S4+mass", "v2-on-S4+mass+act", "v2-on-S2B", "v2-on-S2B+mass"]
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


def primary(sums):
    p = (
        sums[sums.scenario.isin(LONG) & sums.node.isin(LF)]
        .groupby(["scenario", "node"])[["count", "sq"]]
        .sum()
    )
    return float(np.sqrt(p.sq / p["count"]).mean())


def main():
    reg = pd.read_csv(PKG / "06_experiment_catalog/experiment_registry.csv")
    master = pd.read_csv(R / "master_results/run_metrics_v3.csv")
    seeds = pd.read_csv(R / "per_seed/physics_seed_results.csv")
    con = pd.read_csv(R / "paired_comparisons/physics_paired_comparisons.csv")

    # 1 five seeds per physics scenario
    for e in PHYS:
        s = sorted(seeds[seeds.experiment == e].seed.tolist())
        check(f"five seeds for {e}", s == [0, 1, 2, 3, 4], str(s))
    # 2 manifest contains completed runs
    m = pd.read_csv(R / "master_results/physics_experiment_manifest.csv")
    check(
        "physics manifest: 25 runs evaluated",
        (m.status == "evaluated").sum() == 25,
        f"{(m.status == 'evaluated').sum()} evaluated",
    )
    # 3 primary reproducible from raw sums, and equal to summary.json and seed table
    bad = []
    for d in sorted((R / "raw_evaluation_exports/eval_v3").iterdir()):
        sums = pd.read_csv(d / "sums.csv.gz")
        p = primary(sums)
        s = json.loads((d / "summary.json").read_text())["primary_nrmse_levelflow_long"]
        mm = master[master.run_folder == d.name].primary_nrmse.iloc[0]
        if not (abs(p - s) < 1e-9 and abs(p - mm) < 1e-9):
            bad.append(d.name)
    check(
        "primary nRMSE recomputed from sums == summary.json == run_metrics_v3",
        not bad,
        ", ".join(bad) or f"{len(list((R / 'raw_evaluation_exports/eval_v3').iterdir()))} exports",
    )
    j = seeds.merge(
        master[["run_folder", "primary_nrmse"]],
        left_on="run",
        right_on="run_folder",
        suffixes=("", "_m"),
    )
    check(
        "physics seed table == run_metrics_v3",
        np.allclose(j.primary_nrmse, j.primary_nrmse_m),
        f"{len(j)} runs",
    )
    # 4 mean/SD agree with cross-check values
    expect = {
        "v2-on-S4": 0.2763,
        "v2-on-S4+mass": 0.2653,
        "v2-on-S4+mass+act": 0.2688,
        "v2-on-S2B": 0.3024,
        "v2-on-S2B+mass": 0.3006,
    }
    got = seeds.groupby("experiment").primary_nrmse.mean().round(4)
    check(
        "five-seed means match the cross-check values",
        all(abs(got[k] - v) < 5e-5 for k, v in expect.items()),
        got.to_dict(),
    )
    summ = pd.read_csv(
        R / "master_results/physics_scenario_summary.csv", header=[0, 1], index_col=0
    )
    sd = seeds.groupby("experiment").primary_nrmse.std(ddof=1)
    ok = all(
        abs(summ[("sd", "primary_nrmse")].loc[k] - sd[e]) < 1e-9
        for k, e in zip(["E0", "E1", "E2", "E3", "E4"], PHYS)
    )
    check("SD in scenario summary == recomputed sample SD", ok)
    # 5 paired differences use matching seeds
    idx = seeds.set_index(["scenario", "seed"]).primary_nrmse
    ok = True
    for r in con[con.metric == "primary_nrmse"].itertuples():
        b, a = r.contrast.split(" - ")
        for s in range(5):
            ok &= abs(getattr(r, f"diff_seed{s}") - (idx[(b, s)] - idx[(a, s)])) < 1e-12
    check("paired differences = same-seed differences", ok)
    # 7/10 modes and physics settings vs configs
    snap = PKG / "09_reproducibility/configuration_snapshots/runs"
    bad = []
    for r in reg[reg.training_status == "completed"].itertuples():
        cfg = json.loads((snap / r.run_folder / "config.json").read_text())
        mode = "online (causal)" if cfg.get("online") else "offline"
        lam = (cfg.get("lambda_mass", 0.0), cfg.get("lambda_act", 0.0))
        exp_lam = {"none": (0, 0), "mass": (0.003, 0), "mass+actuator": (0.003, 0.001)}[r.physics]
        if mode != r.mode or not np.allclose(lam, exp_lam) or cfg["graph"] != r.graph:
            bad.append(r.run_folder)
        if r.experiment.endswith("+mass") and lam != (0.003, 0.0):
            bad.append(r.run_folder)
    check("mode, graph and λ in registry match every config.json", not bad, ", ".join(bad))
    check(
        "every '-on-' experiment is online and '-off-' offline",
        all(
            (("-on-" in e) == (m_ == "online (causal)"))
            for e, m_ in zip(reg.experiment, reg["mode"])
            if e.startswith("v")
        ),
    )
    # 9 graph names and hashes
    gs = pd.read_csv(PKG / "03_graph_construction/graph_statistics/graph_summary.csv").set_index(
        "graph"
    )
    h = reg[reg.graph_edges_sha1.notna()]
    ok = all(
        gs.loc[g, "edges_sha1_as_in_run_logs"] == s for g, s in zip(h.graph, h.graph_edges_sha1)
    )
    check(
        "graph hashes in run logs == packaged edge lists", ok, f"{len(h)} runs with recorded hashes"
    )
    check(
        "every registry graph has an edge list",
        all(
            (PKG / f"03_graph_construction/edge_lists/{g}_edges.csv").exists()
            for g in reg.graph.dropna().unique()
        ),
    )
    # 8 no test period
    blocks = pd.read_csv(R / "raw_evaluation_exports/eval_v3/v2-on-S4/sums.csv.gz").block.unique()
    check("evaluation blocks are the 18 validation hours only", sorted(blocks) == list(range(18)))
    tr = pd.read_csv(R / "reconstruction_traces/trace_cases.csv")
    check(
        "trace windows lie in the validation rows 325,800-390,600",
        tr.window_start_row.between(325800, 390600 - 1800).all(),
    )
    # 14 case counts
    sm = json.loads((R / "raw_evaluation_exports/eval_v3/v2-on-S4/summary.json").read_text())
    check("evaluation v3 case count = 22,178", sm["cases"] == 22178, str(sm["cases"]))
    rs = json.loads(
        (PKG / "09_reproducibility/configuration_snapshots/runs/v2-on-S2/result.json").read_text()
    )
    check(
        "end-of-training case counts = 17,302 / quick 2,166",
        rs["val_cases"] == 17302 and rs["quick_cases"] == 2166,
    )
    # 13 CSVs readable
    bad = []
    for f in PKG.rglob("*.csv*"):
        try:
            pd.read_csv(f, nrows=5)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{f.relative_to(PKG)}: {exc}")
    check("all CSV files readable", not bad, "; ".join(bad[:5]))
    # 11 referenced files exist (relative links in Markdown)
    missing = []
    for md in PKG.rglob("*.md"):
        if md.name.endswith("_original.md"):  # verbatim copies keep their original relative links
            continue
        for link in re.findall(r"\]\(([^)#:]+)\)", md.read_text()):
            target = (md.parent / link).resolve()
            if not target.exists() and not link.startswith("http"):
                missing.append(f"{md.relative_to(PKG)} -> {link}")
    check("all relative Markdown links resolve", not missing, "; ".join(missing[:8]))
    # 12 figure script runs on packaged data only
    if "--run-figures" in sys.argv:
        r = subprocess.run(
            [sys.executable, str(PKG / "08_figures/plotting_scripts/make_figures.py")],
            cwd=PKG,
            capture_output=True,
            text=True,
        )
        check("make_figures.py regenerates all figures", r.returncode == 0, r.stderr[-300:])
    # no raw data / secrets
    big = [
        str(f.relative_to(PKG)) for f in PKG.rglob("*") if f.is_file() and f.stat().st_size > 50e6
    ]
    check("no file > 50 MB", not big, ", ".join(big))
    raw = [
        str(f.relative_to(PKG))
        for f in PKG.rglob("*")
        if (f.suffix in (".npz", ".xlsx") and f.name != "graph_arrays.npz")
        or "SWaT_Dataset" in f.name
    ]
    check(
        "no raw SWaT files (.npz/.xlsx/SWaT_Dataset*; graph_arrays.npz are graph definitions)",
        not raw,
        ", ".join(raw),
    )
    secret = []
    for f in PKG.rglob("*"):
        if f.is_file() and f.suffix in (".md", ".py", ".json", ".csv", ".txt"):
            t = f.read_text(errors="ignore")
            if re.search(
                r"gh[pousr]_[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH) PRIVATE|@gmail\.com",
                t,
            ):
                secret.append(str(f.relative_to(PKG)))
    check("no credentials, keys or personal e-mail addresses", not secret, ", ".join(secret))
    _ = gzip
    lines = [
        "# Verification report",
        "",
        "Generated by `09_reproducibility/verify_package.py`.",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    lines += [
        f"| {n} | {'PASS' if ok else '**FAIL**'} | {str(d)[:200].replace('|', '/')} |"
        for n, ok, d in results
    ]
    (PKG / "09_reproducibility/verification_report.md").write_text("\n".join(lines) + "\n")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
