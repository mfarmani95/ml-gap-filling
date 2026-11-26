"""Summaries and figures for the edge-methodology audit (training-period outputs only).

  PYTHONPATH=src .venv/bin/python scripts/summarize_edge_audit.py
Reads reports/swat/edge-audit-2015-train/{null_*,pair_gain,set_gain}.csv and the v3 tables;
writes summary_*.csv, audit_summary.json and figures/a1-a4 in the same folder.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from swat_gapfill import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "reports/swat/edge-audit-2015-train"
V3 = ROOT / "reports/swat/edge-analysis-2015-train"
S2 = ROOT / "reports/swat/graph-s2-data/S2/edges.csv"
S4 = ROOT / "reports/swat/graph-s4-physical/S4/edges.csv"
GROUPS = {"AG_transfer": ["P101", "MV201", "P203"], "AG_backwash": ["MV301", "P602"]}
USEFUL = 0.05  # pooled held-out MSE reduction counted as "useful" for the AUC summary


def expanded_pairs(path):
    e = pd.read_csv(path)
    e = e[e.relation != "group_membership"]
    out = set()
    for s, t in zip(e.source, e.target):
        for a in GROUPS.get(s, [s]):
            for b in GROUPS.get(t, [t]):
                out.add(frozenset((a, b)))
    return out


def replication_audit():
    ss = pd.read_csv(V3 / "sensor_sensor_candidates.csv")
    tiered_ss = pd.read_csv(V3 / "tiered_sensor_sensor.csv")
    acts = pd.read_csv(V3 / "actuator_sensor_candidates.csv")
    tiered_a = pd.read_csv(V3 / "tiered_actuator_sensor.csv")
    a = acts.merge(tiered_a[["a", "b", "tier", "evidence", "strength"]], on=["a", "b"])
    a["rep2023"] = np.where(
        a.rep_2023_dec_eta_squared.isna(),
        "untestable",
        np.where(a.rep_2023_dec_eta_squared >= 0.5 * a.eta_squared, "replicated", "failed"),
    )
    a["rep2020"] = np.where(
        a.rep_2020_jun22a_eta_squared.isna(),
        "untestable",
        np.where(a.rep_2020_jun22a_eta_squared >= 0.5 * a.eta_squared, "replicated", "failed"),
    )
    a["state_level_alone"] = np.sqrt(a.eta_squared.fillna(0))
    strong_b = a[(a.tier == "B") & (a.state_level_alone >= 0.5)]
    s = ss.merge(tiered_ss[["a", "b", "tier", "strength"]], on=["a", "b"])
    s["rep2023"] = np.where(s.rep_2023_dec_inc300_r.isna(), "untestable", "testable")
    boundary = tiered_ss[tiered_ss.tier.isin(["A", "B", "C"])]
    return {
        "actuator_B_with_state_level_ge_0.5": strong_b[
            ["a", "b", "eta_squared", "rep2023", "rep2020", "evidence", "documentary"]
        ],
        "counts": {
            "actuator_candidates_A_B_C": int(a.tier.isin(["A", "B", "C"]).sum()),
            "actuator_B_untestable_2023": int(
                ((a.tier == "B") & (a.rep2023 == "untestable")).sum()
            ),
            "actuator_B_untestable_2023_but_replicated_2020": int(
                ((a.tier == "B") & (a.rep2023 == "untestable") & (a.rep2020 == "replicated")).sum()
            ),
            "actuator_B_state_level_alone_ge_0.5": int(len(strong_b)),
            "sensor_candidates_untestable_2023": int(
                (s.tier.isin(["A", "B", "C"]) & (s.rep2023 == "untestable")).sum()
            ),
            "sensor_candidates_lag_at_boundary": int(boundary.lag_at_search_boundary.sum()),
            "sensor_candidates": int(len(boundary)),
        },
    }


def main():
    ps.apply()
    out = {}
    # ---- search-inflation null
    ns = pd.read_csv(A / "null_sensor_pairs.csv")
    na = pd.read_csv(A / "null_actuator_pairs.csv").dropna(subset=["eta_squared"])
    ns["candidate"] = ns.tier.isin(["A", "B", "C"])
    out["null_sensor"] = {
        "pairs": int(len(ns)),
        "null_max_quantiles": ns.null_max.quantile([0.1, 0.5, 0.9, 1]).round(3).to_dict(),
        "candidates_exceeding_null_max": int((ns.candidate & ns.exceeds_all_null).sum()),
        "candidates": int(ns.candidate.sum()),
        "non_candidates_exceeding_null_max": int((~ns.candidate & ns.exceeds_all_null).sum()),
        "pairs_null_max_above_0.3": int((ns.null_max > 0.3).sum()),
        "pairs_null_max_above_0.5": int((ns.null_max > 0.5).sum()),
    }
    out["null_actuator"] = {
        "pairs": int(len(na)),
        "A_C_exceeding": int((na.tier.isin(["A", "C"]) & na.exceeds_all_null).sum()),
        "A_C": int(na.tier.isin(["A", "C"]).sum()),
        "null_max_median": float(na.null_max.median()),
    }
    rep = replication_audit()
    out["replication"] = rep["counts"]
    rep["actuator_B_with_state_level_ge_0.5"].to_csv(
        A / "summary_demoted_actuator_edges.csv", index=False
    )

    # ---- usefulness
    pg = pd.read_csv(A / "pair_gain.csv")
    sg = pd.read_csv(A / "set_gain.csv")
    s2, s4 = expanded_pairs(S2), expanded_pairs(S4)
    pg["pair"] = [frozenset(p) for p in zip(pg.source, pg.target)]
    pg["in_S2"] = pg.pair.map(lambda p: p in s2)
    pg["in_S4"] = pg.pair.map(lambda p: p in s4)
    strength = {}
    for path in ("tiered_sensor_sensor.csv", "tiered_actuator_sensor.csv"):
        t = pd.read_csv(V3 / path)
        for r in t.itertuples():
            strength[frozenset((r.a, r.b))] = (
                r.strength,
                r.tier if isinstance(r.tier, str) else "-",
            )
    pg["v3_strength"] = pg.pair.map(lambda p: strength.get(p, (np.nan, "-"))[0])
    pg["v3_tier"] = pg.pair.map(lambda p: strength.get(p, (np.nan, "-"))[1])
    pg.drop(columns="pair").to_csv(A / "summary_pair_gain.csv", index=False)
    use = {}
    for gap, part in pg.groupby("gap_s"):
        ok = part.dropna(subset=["v3_strength"])
        rho = spearmanr(ok.v3_strength, ok.gain).statistic
        useful = ok.gain >= USEFUL
        auc = (
            float(
                (
                    ok.v3_strength[useful].to_numpy()[:, None]
                    > ok.v3_strength[~useful].to_numpy()[None]
                ).mean()
            )
            if useful.any() and (~useful).any()
            else np.nan
        )
        use[int(gap)] = {
            "spearman_strength_vs_gain": float(rho),
            "auc_strength_for_gain_ge_0.05": auc,
            "useful_pairs": int(useful.sum()),
            "useful_pairs_in_S2": int((useful & ok.in_S2).sum()),
            "useful_pairs_in_S4": int((useful & ok.in_S4).sum()),
            "S2_pairs": int(ok.in_S2.sum()),
            "S2_pairs_useful": int((useful & ok.in_S2).sum()),
            "median_gain_S2": float(part[part.in_S2].gain.median()),
            "median_gain_S4_only": float(part[part.in_S4 & ~part.in_S2].gain.median()),
            "median_gain_other": float(part[~part.in_S2 & ~part.in_S4].gain.median()),
        }
    out["usefulness"] = use
    # best non-S2 sources per target (gap 900): candidates S1-full can exploit and S2 lacks
    top = (
        pg[(pg.gap_s == 900) & ~pg.in_S2]
        .sort_values("gain", ascending=False)
        .groupby("target")
        .head(3)
        .sort_values(["target", "gain"], ascending=[True, False])
    )
    top[["target", "source", "gain", "gain_min_fold", "in_S4", "v3_tier", "v3_strength"]].to_csv(
        A / "summary_top_missing_sources.csv", index=False
    )
    # set gains
    sg["family"] = sg.set.str.replace(r"random\d+-of-", "random-of-", regex=True).str.replace(
        r"-\d+$", "", regex=True
    )
    fam = sg.groupby(["gap_s", "outage", "target", "family"]).agg(
        gain=("gain", "mean"), nrmse=("nrmse", "mean"), n=("n_sources", "mean")
    )
    fam.reset_index().to_csv(A / "summary_set_gain.csv", index=False)
    piv = fam.gain.unstack("family")
    overview = piv.groupby(["gap_s", "outage"]).median().round(3)
    overview.to_csv(A / "summary_set_gain_overview.csv")
    out["set_gain_median_over_targets"] = {
        f"{g}/{o}": row.dropna().to_dict() for (g, o), row in overview.iterrows()
    }
    (A / "audit_summary.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=2, default=float))
    figures(ns, pg, fam)


def figures(ns, pg, fam):
    OUT = A / "figures"
    # a1: observed strength vs pair-specific null
    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = {"A": ps.BLUE, "B": ps.ORANGE, "C": ps.AQUA}
    other = ~ns.tier.isin(["A", "B", "C"])
    ax.scatter(
        ns.null_max[other],
        ns.audit_strength[other],
        s=10,
        color=ps.LIGHT_GRAY,
        label="not a candidate",
    )
    for t, c in colors.items():
        m = ns.tier == t
        ax.scatter(ns.null_max[m], ns.audit_strength[m], s=22, color=c, label=f"tier {t}")
    ax.plot([0, 1], [0, 1], color=ps.INK2, lw=1, ls="--")
    for y in (0.3, 0.5):
        ax.axhline(y, color=ps.GRAY, lw=0.8, ls=":")
    ax.set_xlabel("pair-specific null: max of 19 circular shifts (≥ 3 h)")
    ax.set_ylabel("observed strength (v3 search: lags ±300 s, 3 horizons, storage)")
    ax.set_title("Search inflation: strength vs its own null")
    ax.legend(fontsize=7)
    ps.caption(
        fig,
        "Points above the dashed line beat every shifted copy. The null ranges from ≈0.1 (RO) to ≈0.6 "
        "(tank cycle pairs): a fixed 0.3 / 0.5 threshold is not equally strict for all pairs.",
        y=-0.04,
    )
    ps.save(fig, OUT, "a1_null_vs_strength")

    # a2: strength vs causal usefulness
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, gap in zip(axes, (300, 900)):
        part = pg[pg.gap_s == gap]
        for flag, color, name in (
            ((~part.in_S2) & (~part.in_S4), ps.LIGHT_GRAY, "neither"),
            (part.in_S4 & ~part.in_S2, ps.VIOLET, "S4 only"),
            (part.in_S2 & ~part.in_S4, ps.BLUE, "S2 only"),
            (part.in_S2 & part.in_S4, ps.AQUA, "S2 and S4"),
        ):
            ax.scatter(
                part.v3_strength[flag],
                part.gain[flag].clip(lower=-0.05),
                s=14,
                color=color,
                label=name,
            )
        ax.axhline(USEFUL, color=ps.GRAY, lw=0.8, ls=":")
        ax.set_xlabel("v3 edge strength")
        ax.set_title(f"{gap // 60} min gaps: does a strong edge help reconstruction?")
    axes[0].set_ylabel("held-out MSE reduction vs target-only (causal)")
    axes[0].legend(fontsize=7)
    ps.caption(
        fig,
        "Each point: one source used to reconstruct one hidden target online (linear model, leave-one-"
        "14 h-block-out within training). Gains below −0.05 are drawn at −0.05.",
        y=-0.04,
    )
    ps.save(fig, OUT, "a2_strength_vs_gain")

    # a3: set gains per target
    for gap in (900,):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
        fams = ["random-of-S2", "S2", "S2-3hop", "S2B", "S4", "S5", "S5-3hop", "all"]
        colors3 = [ps.GRAY, ps.BLUE, "#86b6ef", ps.ORANGE, ps.VIOLET, ps.AQUA, "#8fd9bd", ps.INK]
        for ax, outage in zip(axes, ("single", "stage")):
            part = fam.loc[(gap, outage)].gain.unstack("family")
            targets = list(part.index)
            w = 0.8 / len(fams)
            for k, (f, c) in enumerate(zip(fams, colors3)):
                if f in part:
                    ax.bar(
                        np.arange(len(targets)) + (k - len(fams) / 2) * w,
                        part[f].clip(lower=-0.1),
                        w,
                        color=c,
                        label=f,
                    )
            ax.set_xticks(range(len(targets)), targets, rotation=60, ha="right", fontsize=7)
            ax.set_title(
                f"{'one sensor hidden' if outage == 'single' else 'whole stage hidden'} (15 min)"
            )
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("held-out MSE reduction vs target-only")
        axes[1].legend(fontsize=7, ncol=2)
        ps.caption(
            fig,
            "Linear causal reconstruction from neighbour sets (all of a set's sources visible; stage: "
            "sources in the hidden stage removed). random-of-S2 = random sources, same count as S2 "
            "(mean of 5). 3hop = neighbours within 3 hops, the receptive field of the 3-layer GNN.",
            y=-0.06,
        )
        ps.save(fig, OUT, f"a3_set_gain_{gap}")


if __name__ == "__main__":
    main()
