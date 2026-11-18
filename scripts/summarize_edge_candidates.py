"""Tier the training-only candidate edges and summarize them per target sensor.

Reads reports/swat/edge-analysis-2015-train/*.csv. Thresholds are provisional review
settings, not a final graph; the graph's top-k / thresholds are to be tuned on validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/swat/edge-analysis-2015-train"
OLD = ROOT / "reports/swat/graph-data-first-2015-v2/selected_data_relationships.csv"
HORIZONS = [60, 300, 900]
REP = "2023_dec"
STRONG, MODERATE, REPLICATE_SHARE = 0.5, 0.3, 0.5
UNSCORED = {"AIT401", "FIT504"}


def replicated(train, rep):
    return (
        np.isfinite(rep)
        & (np.sign(rep) == np.sign(train))
        & (np.abs(rep) >= REPLICATE_SHARE * np.abs(train))
    )


def tier(strength, rep_ok):
    if strength >= STRONG:
        return "A" if rep_ok else "B"
    if strength >= MODERATE and rep_ok:
        return "C"
    return ""


def sensor_pairs():
    p = pd.read_csv(OUT / "sensor_sensor_candidates.csv")
    dynamic_cols = [f"inc{g}_r" for g in HORIZONS]
    p["dynamic_strength"] = p[dynamic_cols].abs().max(axis=1)
    p["dynamic_rep"] = replicated(p.inc300_r, p[f"rep_{REP}_inc300_r"])
    storage = []
    for r in p.itertuples():
        best = (0.0, "", np.nan)
        for g in HORIZONS:
            for side in ("change_a_vs_mean_b", "change_b_vs_mean_a"):
                v = getattr(r, f"integral{g}_{side}")
                if np.isfinite(v) and abs(v) > abs(best[0]):
                    best = (v, f"{g}:{side}", getattr(r, f"rep_{REP}_integral{g}_{side}"))
        storage.append(best)
    p["storage_r"] = [s[0] for s in storage]
    p["storage_form"] = [s[1] for s in storage]
    p["storage_rep_r"] = [s[2] for s in storage]
    p["storage_strength"] = p.storage_r.abs()
    p["storage_rep"] = replicated(p.storage_r, p.storage_rep_r)
    use_storage = p.storage_strength > p.dynamic_strength
    p["evidence"] = np.where(use_storage, "storage", "dynamic")
    p["strength"] = np.where(use_storage, p.storage_strength, p.dynamic_strength)
    p["replicated_2023"] = np.where(use_storage, p.storage_rep, p.dynamic_rep)
    p["lag_at_search_boundary"] = p.inc300_lag.abs() == 300
    p["slow_only"] = (p.slow_corr.abs() >= STRONG) & (p.strength < MODERATE)
    p["tier"] = [tier(s, r) for s, r in zip(p.strength, p.replicated_2023)]
    p.loc[p.a.isin(UNSCORED) | p.b.isin(UNSCORED), "tier"] = ""
    return p


def actuator_pairs():
    a = pd.read_csv(OUT / "actuator_sensor_candidates.csv")
    a = a[a.actuator_switches >= 10].copy()
    eta_strength = np.sqrt(a.eta_squared.fillna(0))
    event_strength = np.where(
        a.event_consistency.fillna(0) >= 0.8, np.clip(a.event_effect_z.abs().fillna(0) / 2, 0, 1), 0
    )
    a["evidence"] = np.where(eta_strength >= event_strength, "state_level", "switch_response")
    a["strength"] = np.maximum(eta_strength, event_strength)
    rep_eta = a[f"rep_{REP}_eta_squared"]
    a["replicated_2023"] = np.where(
        a.evidence == "state_level",
        rep_eta >= REPLICATE_SHARE * a.eta_squared,
        np.isfinite(rep_eta) & (rep_eta > 0.05),  # switch effects: only a weak check available
    )
    a["tier"] = [tier(s, r) for s, r in zip(a.strength, a.replicated_2023)]
    # Switch responses are confounded by co-switching groups and by signals phase-locked to
    # the tank fill cycle; on their own they never enter tiers A or C.
    # Switch-only evidence is capped at B, whatever its strength.
    a.loc[(a.evidence == "switch_response") & a.tier.isin(["A", "C"]), "tier"] = "B"
    a.loc[a.b.isin(UNSCORED), "tier"] = ""
    return a


def main():
    sp, ap = sensor_pairs(), actuator_pairs()
    keep = [
        "a",
        "b",
        "pair_type",
        "same_stage",
        "evidence",
        "strength",
        "replicated_2023",
        "tier",
        "documentary",
    ]
    sp_out = sp[
        keep
        + [
            "inc300_r",
            "inc300_lag",
            "storage_r",
            "storage_form",
            "storage_rep_r",
            "rep_2023_dec_inc300_r",
            "slow_corr",
            "fast_corr",
            "partial_inc300",
            "lag_at_search_boundary",
            "slow_only",
        ]
    ]
    ap_out = ap[
        keep
        + [
            "eta_squared",
            "rep_2023_dec_eta_squared",
            "event_transition",
            "event_effect_z",
            "event_peak_lag_s",
            "event_consistency",
            "co_switch_partners",
        ]
    ]
    sp_out.to_csv(OUT / "tiered_sensor_sensor.csv", index=False)
    ap_out.to_csv(OUT / "tiered_actuator_sensor.csv", index=False)

    edges = pd.concat([sp_out[keep], ap_out[keep]], ignore_index=True)
    edges = edges[edges.tier != ""]
    sensors = sorted(set(sp.a) | set(sp.b), key=lambda t: (t[-3:], t))
    rows = []
    for target in sensors:
        mine = edges[(edges.a == target) | (edges.b == target)].copy()
        mine["neighbour"] = np.where(mine.a == target, mine.b, mine.a)
        mine = mine.sort_values(["tier", "strength"], ascending=[True, False])
        rows.append(
            {
                "target": target,
                "scored": target not in UNSCORED,
                "A": int((mine.tier == "A").sum()),
                "B": int((mine.tier == "B").sum()),
                "C": int((mine.tier == "C").sum()),
                "A_cross_stage": int(((mine.tier == "A") & ~mine.same_stage).sum()),
                "top": "; ".join(
                    f"{n}[{t}{'' if s else '*'} {v:.2f} {e}]"
                    for n, t, s, v, e in zip(
                        mine.neighbour, mine.tier, mine.same_stage, mine.strength, mine.evidence
                    )
                ),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "per_target_summary.csv", index=False)

    old = pd.read_csv(OLD)
    lookup = {frozenset((r.a, r.b)): r for r in sp.itertuples()}
    comparison = []
    for r in old.itertuples():
        a, b = r.source, r.target
        row = lookup[frozenset((a, b))]
        comparison.append(
            {
                "pair": f"{a}-{b}",
                "new_tier": row.tier or "none",
                "evidence": row.evidence,
                "strength": round(row.strength, 2),
                "replicated_2023": bool(row.replicated_2023),
            }
        )
    pd.DataFrame(comparison).to_csv(OUT / "old_v2_pairs_comparison.csv", index=False)
    print(edges.tier.value_counts().to_string())
    print(edges.groupby(["pair_type", "tier"]).size().to_string())


if __name__ == "__main__":
    main()
