"""Phase D/E analysis of the physics experiment matrix E0-E4 x seeds 0-4 (validation only).

  PYTHONPATH=src .venv/bin/python scripts/analyze_physics_phase.py

Reads runs/eval_v3/<run>/ (sums.csv.gz, cells.csv) and runs/eval_physics/<run>/ and writes to
reports/swat/physics-phase-20261123/:
  seed_results.csv, scenario_summary.csv, paired_comparisons.csv, channel_metrics.csv,
  gap_scenario_metrics.csv, physics_residual_metrics.csv, actuator_flow_metrics.csv,
  actuator_availability.csv, figures/F1-F3, F5, F6.
Incomplete runs are listed and skipped (never silently combined).
Uncertainty: per-seed paired block bootstrap over the 18 hourly validation blocks, the spread
of paired differences across the 5 seeds, and a clearly labelled hierarchical sensitivity
bootstrap (seeds and blocks resampled together). Overlapping windows are never treated as
independent observations.
"""

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill import plotstyle as ps
from swat_gapfill.gnn.stats import (
    LONG,
    _cube,
    _metric,
    endpoint,
    paired_block_bootstrap,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/swat/physics-phase-20261123"
EV3 = ROOT / "runs/eval_v3"
EVP = ROOT / "runs/eval_physics"
MAIN = ("point", "block60", "block300", "block900", "stage300", "stage900")
LEVEL_FLOW = ["LIT101", "LIT301", "LIT401", "FIT101", "FIT201", "FIT301", "FIT401",
              "FIT501", "FIT502", "FIT503", "FIT601"]  # fmt: skip
SEEDS = range(5)
LABEL = {
    "E0": "E0: S4",
    "E1": "E1: S4 + mass",
    "E2": "E2: S4 + mass + actuator",
    "E3": "E3: S2B",
    "E4": "E4: S2B + mass",
}
COLOR = {"E0": ps.BLUE, "E1": ps.AQUA, "E2": ps.VIOLET, "E3": ps.ORANGE, "E4": ps.YELLOW}
CONTRASTS = [  # (B, A, meaning): difference B - A, negative nRMSE = B better
    ("E1", "E0", "adding mass conservation to S4"),
    ("E2", "E1", "adding actuator dynamics to mass-constrained S4"),
    ("E2", "E0", "combined physics vs unregularized S4"),
    ("E4", "E3", "adding mass conservation to S2B"),
    ("E1", "E4", "documented vs statistical topology, both with mass"),
    ("E0", "E3", "documented vs statistical topology, no physics"),
]


def manifest():
    spec = importlib.util.spec_from_file_location("man", ROOT / "scripts/physics_manifest.py")
    man = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(man)
    return {(sid, s): namer(s) for sid, (_, _, namer) in man.SCENARIOS.items() for s in SEEDS}


def stage_of(node):
    return int("".join(c for c in node if c.isdigit())[0])


def load(runs):
    data, missing = {}, []
    for (sid, seed), run in runs.items():
        ok = (EV3 / run / "sums.csv.gz").exists() and (EVP / run / "summary.json").exists()
        if not ok:
            missing.append(run)
            continue
        data[(sid, seed)] = {
            "run": run,
            "sums": pd.read_csv(EV3 / run / "sums.csv.gz"),
            "cells": pd.read_csv(EV3 / run / "cells.csv"),
            "phys": json.loads((EVP / run / "summary.json").read_text()),
            "mass": pd.read_csv(EVP / run / "mass.csv.gz"),
            "act": pd.read_csv(EVP / run / "actuator.csv") if (EVP / run / "actuator.csv").stat().st_size > 1 else pd.DataFrame(),
            "delays": pd.read_csv(EVP / run / "delays.csv") if (EVP / run / "delays.csv").stat().st_size > 1 else pd.DataFrame(),
        }  # fmt: skip
    return data, missing


def mass_stat(mass, scenarios=None, tank=None, horizon=None):
    m = mass
    if scenarios is not None:
        m = m[m.scenario.isin(scenarios)]
    if tank is not None:
        m = m[m.tank == tank]
    if horizon is not None:
        m = m[m.horizon_s == horizon]
    n = m.n.sum()
    if n == 0:
        return {}
    return {
        "mae_mm": m.sum_abs.sum() / n,
        "rmse_mm": float(np.sqrt(m.sum_sq.sum() / n)),
        "bias_mm": m["sum"].sum() / n,
        "violation_rate_3s": m.n_gt_3s.sum() / n,
        "p99_abs_mm_max_block": float(m.p99_abs.max()),
        "mae_recorded_mm": m.sum_abs_recorded.sum() / n,
        "rmse_recorded_mm": float(np.sqrt(m.sum_sq_recorded.sum() / n)),
        "windows": int(n),
    }


def seed_table(data):
    rows = []
    for (sid, seed), d in sorted(data.items()):
        s, cells = d["sums"], d["cells"]
        scen = cells.groupby("scenario")[
            ["nrmse", "nmae", "coverage90", "width90", "change_corr"]
        ].mean()
        long_lf = cells[cells.scenario.isin(LONG) & cells.node.isin(LEVEL_FLOW)]
        main = [x for x in MAIN]
        ms = mass_stat(d["mass"], main)
        rows.append(
            {
                "scenario": sid,
                "seed": seed,
                "run": d["run"],
                "primary_nrmse": endpoint(s, LEVEL_FLOW, LONG, "nrmse"),
                "primary_nmae": endpoint(s, LEVEL_FLOW, LONG, "nmae"),
                "overall_nrmse": scen.loc[main, "nrmse"].mean(),
                "overall_nmae": scen.loc[main, "nmae"].mean(),
                "change_corr_levelflow_long": long_lf.change_corr.mean(),
                "change_corr_all_long": cells[cells.scenario.isin(LONG)].change_corr.mean(),
                "coverage90_long": cells[cells.scenario.isin(LONG)].coverage90.mean(),
                "width90_long": cells[cells.scenario.isin(LONG)].width90.mean(),
                "mass_mae_mm": ms.get("mae_mm"),
                "mass_rmse_mm": ms.get("rmse_mm"),
                "mass_bias_mm": ms.get("bias_mm"),
                "mass_violation_rate_3s": ms.get("violation_rate_3s"),
                "mass_mae_recorded_mm": ms.get("mae_recorded_mm"),
                "noact_levelflow_nrmse": endpoint(s, LEVEL_FLOW, ("block900_noact",)),
                "even_levelflow_nrmse": endpoint(s, LEVEL_FLOW, ("block900_even",)),
            }
        )
    return pd.DataFrame(rows)


def summarize(seeds):
    cols = [c for c in seeds.columns if c not in ("scenario", "seed", "run")]
    g = seeds.groupby("scenario")[cols]
    out = pd.concat(
        {"mean": g.mean(), "sd": g.std(ddof=1), "median": g.median(), "min": g.min(), "max": g.max(), "n_seeds": g.count()},
        axis=1,
    )  # fmt: skip
    return out


def hierarchical(data, b, a, nodes, scen, draws=2000, seed=0):
    """Sensitivity: resample seeds (paired) and hour blocks together; mean B - A."""
    pairs = [s for s in SEEDS if (b, s) in data and (a, s) in data]
    if len(pairs) < 2:
        return np.nan, np.nan
    cubes = []
    for s in pairs:
        _, _, cb = _cube(data[(b, s)]["sums"], nodes, scen)
        _, _, ca = _cube(data[(a, s)]["sums"], nodes, scen)
        cubes.append((cb, ca))
    rng = np.random.default_rng(seed)
    n_blocks = cubes[0][0].shape[0]
    diffs = []
    for _ in range(draws):
        pick_s = rng.integers(0, len(pairs), len(pairs))
        pick_b = rng.integers(0, n_blocks, n_blocks)
        w = np.bincount(pick_b, minlength=n_blocks).astype(float)
        vals = [
            _metric(np.einsum("b,bcs->cs", w, cubes[i][0]), "nrmse") - _metric(np.einsum("b,bcs->cs", w, cubes[i][1]), "nrmse")
            for i in pick_s
        ]  # fmt: skip
        diffs.append(np.mean(vals))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def contrasts(seeds, data):
    rows = []
    metrics = ["primary_nrmse", "primary_nmae", "overall_nrmse", "mass_mae_mm", "mass_rmse_mm",
               "change_corr_levelflow_long", "coverage90_long", "noact_levelflow_nrmse"]  # fmt: skip
    idx = seeds.set_index(["scenario", "seed"])
    for b, a, meaning in CONTRASTS:
        for metric in metrics:
            per = {}
            for s in SEEDS:
                if (b, s) in idx.index and (a, s) in idx.index:
                    per[s] = idx.loc[(b, s), metric] - idx.loc[(a, s), metric]
            if not per:
                continue
            v = np.array(list(per.values()))
            base = np.mean([idx.loc[(a, s), metric] for s in per])
            better = (v < 0) if metric not in ("change_corr_levelflow_long",) else (v > 0)
            row = {
                "contrast": f"{b} - {a}",
                "meaning": meaning,
                "metric": metric,
                **{f"diff_seed{s}": per.get(s, np.nan) for s in SEEDS},
                "n_pairs": len(v),
                "mean_diff": v.mean(),
                "sd_diff": v.std(ddof=1) if len(v) > 1 else np.nan,
                "relative_pct": 100 * v.mean() / base if base else np.nan,
                "n_seeds_improved": int(better.sum()) if metric != "coverage90_long" else np.nan,
            }
            if metric == "primary_nrmse":
                cis = []
                for s in per:
                    r = paired_block_bootstrap(
                        data[(a, s)]["sums"],
                        data[(b, s)]["sums"],
                        LEVEL_FLOW,
                        LONG,
                        "nrmse",
                        draws=2000,
                        seed=1,
                    )
                    cis.append(f"{r['ci_low']:+.4f}..{r['ci_high']:+.4f}")
                    row[f"block_ci_seed{s}"] = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
                lo, hi = hierarchical(data, b, a, LEVEL_FLOW, LONG)
                row["hierarchical_ci_low"], row["hierarchical_ci_high"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def channel_tables(data):
    rows, gap_rows = [], []
    for (sid, seed), d in data.items():
        c = d["cells"]
        for node, part in c[c.scenario.isin(LONG)].groupby("node"):
            rows.append({"scenario": sid, "seed": seed, "node": node, "stage": stage_of(node),
                         "nrmse_long": part.nrmse.mean(), "nmae_long": part.nmae.mean(),
                         "nrmse_single_long": part[part.scenario.str.startswith("block")].nrmse.mean(),
                         "nrmse_stage_outage": part[part.scenario.str.startswith("stage")].nrmse.mean(),
                         "change_corr_long": part.change_corr.mean(), "coverage90_long": part.coverage90.mean()})  # fmt: skip
        for scen, part in c.groupby("scenario"):
            lf = part[part.node.isin(LEVEL_FLOW)]
            gap_rows.append({"scenario": sid, "seed": seed, "gap_scenario": scen,
                             "nrmse_all": part.nrmse.mean(), "nmae_all": part.nmae.mean(),
                             "nrmse_levelflow": lf.nrmse.mean(), "nmae_levelflow": lf.nmae.mean(),
                             "coverage90": part.coverage90.mean(), "width90": part.width90.mean(),
                             "change_corr": part.change_corr.mean()})  # fmt: skip
            for st, sp in part.assign(stage=part.node.map(stage_of)).groupby("stage"):
                gap_rows.append({"scenario": sid, "seed": seed, "gap_scenario": scen, "stage": st,
                                 "nrmse_all": sp.nrmse.mean(), "nmae_all": sp.nmae.mean()})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(gap_rows)


def physics_tables(data, reference):
    rows = []
    groups = {"single-sensor gaps": ("block60", "block300", "block900"), "stage outages": ("stage300", "stage900"),
              "all main": MAIN}  # fmt: skip
    for key, d in list(data.items()) + [(("recorded", -1), reference)]:
        if d is None:
            continue
        sid, seed = key
        for gname, scen in groups.items():
            for tank in ("T101", "T301", "T401", None):
                for h in (60, 300, 900, None):
                    st = mass_stat(d["mass"], scen, tank, h)
                    if st:
                        rows.append({"scenario": sid, "seed": seed, "gap_group": gname, "tank": tank or "all",
                                     "horizon_s": h or "all", **st})  # fmt: skip
    return pd.DataFrame(rows)


def actuator_tables(data):
    rows = []
    for (sid, seed), d in data.items():
        a = d["act"]
        if len(a):
            a = a[a.scenario.isin(MAIN)]
            for (rel, phase), part in a.groupby(["relation", "phase"]):
                n = part.n.sum()
                rows.append({"scenario": sid, "seed": seed, "relation": rel, "phase": phase, "seconds": int(n),
                             "response_rmse": float(np.sqrt(part.sum_sq_response.sum() / n)),
                             "recon_rmse": float(np.sqrt(part.sum_sq_recon.sum() / n)),
                             "recorded_vs_physics_rmse": float(np.sqrt(part.sum_sq_recorded_vs_physics.sum() / n))})  # fmt: skip
        dl = d["delays"]
        if len(dl):
            dl = dl.dropna()
            for (rel, direction), part in dl.groupby(["relation", "direction"]):
                rows.append({"scenario": sid, "seed": seed, "relation": rel, "phase": f"delay_{direction}",
                             "seconds": len(part),
                             "t50_recorded_median": part.t50_recorded.median(),
                             "t50_reconstructed_median": part.t50_reconstructed.median(),
                             "delay_error_mean": (part.t50_reconstructed - part.t50_recorded).mean()})  # fmt: skip
    return pd.DataFrame(rows)


def availability(seeds):
    t = seeds[["scenario", "seed", "even_levelflow_nrmse", "noact_levelflow_nrmse"]].copy()
    t["ratio_hidden_over_visible"] = t.noact_levelflow_nrmse / t.even_levelflow_nrmse
    return t


def figures(seeds, con, chan, phys):
    out = OUT / "figures"
    ps.apply()
    order = [s for s in LABEL if s in set(seeds.scenario)]
    # F1
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, sid in enumerate(order):
        v = seeds[seeds.scenario == sid].primary_nrmse
        ax.scatter(
            np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)),
            v,
            color=COLOR[sid],
            s=40,
            zorder=3,
        )
        ax.errorbar(
            i + 0.3,
            v.mean(),
            yerr=v.std(ddof=1) if len(v) > 1 else 0,
            fmt="D",
            color=ps.INK,
            capsize=4,
        )
        ax.text(i + 0.38, v.mean(), f"{v.mean():.4f}", va="center", fontsize=8)
    ax.set_xticks(range(len(order)), [LABEL[s] for s in order], rotation=15)
    ax.set_ylabel("primary nRMSE (online, level+flow, long gaps)")
    ax.set_title("Model comparison: every seed (dots), mean ± SD (diamond)")
    ps.caption(fig, "Validation period; 5 training seeds per scenario. Lower is better.", y=-0.08)
    ps.save(fig, out, "F1_model_comparison")
    # F2
    sel = con[
        (con.metric == "primary_nrmse")
        & con.contrast.isin(["E1 - E0", "E2 - E1", "E2 - E0", "E4 - E3"])
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, r in enumerate(sel.itertuples()):
        vals = [getattr(r, f"diff_seed{s}") for s in SEEDS]
        ax.scatter(np.full(5, i) + np.linspace(-0.1, 0.1, 5), vals, color=ps.BLUE, s=35, zorder=3)
        ax.scatter(i + 0.25, r.mean_diff, marker="D", color=ps.INK)
        if np.isfinite(r.hierarchical_ci_low):
            ax.plot(
                [i + 0.25, i + 0.25],
                [r.hierarchical_ci_low, r.hierarchical_ci_high],
                color=ps.INK,
                lw=1.5,
            )
    ax.axhline(0, color=ps.INK2, lw=1)
    ax.set_xticks(
        range(len(sel)),
        [
            f"{r.contrast}\n({int(r.n_seeds_improved)}/{r.n_pairs} seeds better)"
            for r in sel.itertuples()
        ],
    )
    ax.set_ylabel("paired difference in primary nRMSE (< 0: physics helps)")
    ax.set_title("Paired effects of physics, per seed")
    ps.caption(fig, "Dots: same-seed differences. Diamond and line: mean and hierarchical (seed + hour-block) "
               "sensitivity interval; 5 seeds and 18 blocks limit certainty.", y=-0.1)  # fmt: skip
    ps.save(fig, out, "F2_paired_effects")
    # F3
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for sid in order:
        p = seeds[seeds.scenario == sid]
        ax.scatter(p.mass_mae_mm, p.primary_nrmse, color=COLOR[sid], s=40, label=LABEL[sid])
    rec = seeds.mass_mae_recorded_mm.dropna()
    if len(rec):
        ax.axvline(rec.iloc[0], color=ps.INK2, ls="--", lw=1)
        ax.text(rec.iloc[0], ax.get_ylim()[1], " recorded data", va="top", fontsize=8)
    ax.set_xlabel("tank-balance residual of the reconstruction, MAE (mm)")
    ax.set_ylabel("primary nRMSE")
    ax.legend(fontsize=8)
    ax.set_title("Physical consistency vs predictive accuracy")
    ps.save(fig, out, "F3_consistency_vs_accuracy")
    # F5 channel heatmap
    mean = chan.groupby(["scenario", "node"]).nrmse_long.mean().unstack("scenario")
    mean = mean[[s for s in order if s in mean.columns]]
    mean = mean.loc[sorted(mean.index, key=lambda n: (stage_of(n), n))]
    base = {"E1": "E0", "E2": "E0", "E4": "E3"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1, 0.8]})
    im = axes[0].imshow(
        mean.to_numpy(),
        cmap="Blues",
        aspect="auto",
        vmin=0,
        vmax=min(1.0, np.nanmax(mean.to_numpy())),
    )
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            axes[0].text(j, i, f"{mean.iloc[i, j]:.3f}", ha="center", va="center", fontsize=7)
    axes[0].set_xticks(
        range(mean.shape[1]), [LABEL[c] for c in mean.columns], rotation=30, ha="right"
    )
    axes[0].set_yticks(range(mean.shape[0]), mean.index)
    axes[0].set_title("Long-gap nRMSE per channel (mean of seeds)")
    axes[0].grid(False)
    rel = pd.DataFrame(
        {f"{k}−{v}": (mean[k] - mean[v]) for k, v in base.items() if k in mean and v in mean}
    )
    lim = np.nanmax(np.abs(rel.to_numpy())) if rel.size else 1
    axes[1].imshow(rel.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-lim, vmax=lim)
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            axes[1].text(j, i, f"{rel.iloc[i, j]:+.3f}", ha="center", va="center", fontsize=7)
    axes[1].set_xticks(range(rel.shape[1]), rel.columns)
    axes[1].set_yticks([])
    axes[1].set_title("Change vs matched baseline (blue = better)")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[0], shrink=0.5)
    ps.save(fig, out, "F5_channel_effects")
    # F6
    av = availability(seeds)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, sid in enumerate(order):
        p = av[av.scenario == sid]
        ax.bar(
            i - 0.18,
            p.even_levelflow_nrmse.mean(),
            0.35,
            color=COLOR[sid],
            alpha=0.5,
            yerr=p.even_levelflow_nrmse.std(ddof=1),
        )
        ax.bar(
            i + 0.18,
            p.noact_levelflow_nrmse.mean(),
            0.35,
            color=COLOR[sid],
            yerr=p.noact_levelflow_nrmse.std(ddof=1),
        )
        ax.text(
            i,
            p.noact_levelflow_nrmse.mean() * 1.02,
            f"×{p.ratio_hidden_over_visible.mean():.2f}",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(len(order)), [LABEL[s] for s in order], rotation=15)
    ax.set_ylabel("level+flow nRMSE, matched 15 min gaps")
    ax.set_title("Actuators visible (light) vs all 26 actuators hidden (dark)")
    ps.save(fig, out, "F6_actuator_availability")


def main():
    runs = manifest()
    data, missing = load(runs)
    reference = None
    if (EVP / "recorded" / "mass.csv.gz").exists():
        reference = {"mass": pd.read_csv(EVP / "recorded" / "mass.csv.gz")}
    seeds = seed_table(data)
    seeds.to_csv(OUT / "seed_results.csv", index=False)
    summary = summarize(seeds)
    summary.to_csv(OUT / "scenario_summary.csv")
    con = contrasts(seeds, data)
    con.to_csv(OUT / "paired_comparisons.csv", index=False)
    chan, gaps = channel_tables(data)
    chan.to_csv(OUT / "channel_metrics.csv", index=False)
    gaps.to_csv(OUT / "gap_scenario_metrics.csv", index=False)
    physics_tables(data, reference).to_csv(OUT / "physics_residual_metrics.csv", index=False)
    actuator_tables(data).to_csv(OUT / "actuator_flow_metrics.csv", index=False)
    availability(seeds).to_csv(OUT / "actuator_availability.csv", index=False)
    figures(seeds, con, chan, None)
    (OUT / "analysis_status.json").write_text(
        json.dumps({"complete_runs": len(data), "missing_runs": missing}, indent=2) + "\n"
    )
    pd.set_option("display.width", 250)
    print("missing:", missing)
    print(
        summary.xs("mean", axis=1, level=0)[
            [
                "primary_nrmse",
                "overall_nrmse",
                "mass_mae_mm",
                "change_corr_levelflow_long",
                "coverage90_long",
            ]
        ].round(4)
    )
    print(
        con[con.metric == "primary_nrmse"][
            [
                "contrast",
                "n_pairs",
                "mean_diff",
                "sd_diff",
                "relative_pct",
                "n_seeds_improved",
                "hierarchical_ci_low",
                "hierarchical_ci_high",
            ]
        ].round(4)
    )


if __name__ == "__main__":
    main()
