"""Validate external (LSTM/Transformer) result tables and combine them with the GNN results.

Run from the package root:
    python 10_report_handoff/combine_external_models.py 10_report_handoff/external_results/*.csv

Never fabricates values: invalid or incompatible files are reported and excluded; the figure
is drawn only when at least one external file validates. See LSTM_TRANSFORMER_INTEGRATION.md.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "10_report_handoff/combined"
SPLIT, MASK, NORM = "swat2015_normal_v1_split_2015-11-15", "v3_val_seed123_w1800_s300", "train_std"
MAIN = ["point", "block60", "block300", "block900", "stage300", "stage900"]
LONG = ["block300", "block900", "stage300", "stage900"]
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
REQUIRED = ["model", "model_version", "mode", "architecture", "parameters", "train_steps_or_epochs", "seed",
            "split_id", "mask_id", "normalization", "gap_scenario", "channel", "n_hidden_seconds",
            "sum_sq_norm_error", "sum_abs_norm_error"]  # fmt: skip


def reference_counts():
    """Hidden scored seconds per (scenario, channel), from our packaged evaluation sums."""
    s = pd.read_csv(
        PKG / "07_results/raw_evaluation_exports/eval_v3/baseline_locf_causal/sums.csv.gz"
    )
    return s.groupby(["scenario", "node"])["count"].sum()


def metrics(t):
    t = t.assign(
        nrmse=np.sqrt(t.sum_sq_norm_error / t.n_hidden_seconds),
        nmae=t.sum_abs_norm_error / t.n_hidden_seconds,
    )
    main = t[t.gap_scenario.isin(MAIN)]
    prim = t[t.gap_scenario.isin(LONG) & t.channel.isin(LF)]
    return {
        "primary_nrmse": prim.nrmse.mean(),
        "primary_nmae": prim.nmae.mean(),
        "overall_nrmse": main.groupby("gap_scenario").nrmse.mean().mean(),
        "overall_nmae": main.groupby("gap_scenario").nmae.mean().mean(),
    }


def validate(path, ref):
    t = pd.read_csv(path)
    errors = [f"missing column {c}" for c in REQUIRED if c not in t.columns]
    if errors:
        return None, errors
    if (t.model == "EXAMPLE_ONLY_DO_NOT_USE").any():
        errors.append("template example row present")
    for col, val in (("split_id", SPLIT), ("mask_id", MASK), ("normalization", NORM)):
        if set(t[col].astype(str)) != {val}:
            errors.append(f"{col} must be '{val}' (got {sorted(set(t[col].astype(str)))})")
    if not set(t["mode"]) <= {"online", "offline"} or t["mode"].nunique() != 1:
        errors.append("mode must be a single value: online or offline")
    for (scen, ch), n in t.set_index(["gap_scenario", "channel"]).n_hidden_seconds.items():
        if (scen, ch) not in ref.index:
            errors.append(f"unknown cell {scen}/{ch}")
        elif pd.isna(n) or int(n) != int(ref[(scen, ch)]):
            errors.append(
                f"{scen}/{ch}: n_hidden_seconds {n} != {ref[(scen, ch)]} (different masks?)"
            )
    missing = [
        (s, c)
        for s in MAIN
        for c in ref.loc[s].index
        if not ((t.gap_scenario == s) & (t.channel == c)).any()
    ]
    if missing:
        errors.append(
            f"{len(missing)} required (scenario, channel) cells missing, e.g. {missing[:3]}"
        )
    return t, errors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = reference_counts()
    rows, report = [], []
    for f in sys.argv[1:]:
        t, err = validate(f, ref)
        report.append(
            f"{f}: {'OK' if not err else 'REJECTED'}" + "".join(f"\n  - {e}" for e in err[:20])
        )
        if t is None or err:
            continue
        r = t.iloc[0]
        rows.append({"source": "external", "model": r.model, "mode": r["mode"], "seed": r.seed,
                     "parameters": r.parameters, **metrics(t)})  # fmt: skip
    print("\n".join(report) or "no files given")
    ours = pd.read_csv(PKG / "07_results/master_results/run_metrics_v3.csv")
    ours = ours[ours.run_folder.notna()]
    agg = []
    for (exp, mode), g in ours.groupby(["experiment", "mode"], dropna=False):
        mode_txt = str(mode)
        if mode_txt == "nan":  # baselines
            mode_txt = "online" if exp in ("baseline-locf_causal", "baseline-mean") else "offline"
        agg.append(
            {
                "source": "this project (GNN)" if str(exp).startswith("v") else "baseline",
                "model": exp,
                "mode": "online" if mode_txt.startswith("online") else "offline",
                "seed": ",".join(str(int(x)) for x in g.seed.dropna()) or "-",
                "n_seeds": len(g),
                "primary_nrmse": g.primary_nrmse.mean(),
                "primary_nrmse_sd": g.primary_nrmse.std(ddof=1) if len(g) > 1 else np.nan,
                "primary_nmae": g.primary_nmae.mean(),
                "overall_nrmse": g.overall_nrmse.mean(),
                "overall_nmae": g.overall_nmae.mean(),
            }
        )
    ext = pd.DataFrame(rows)
    if len(ext):
        ext = ext.groupby(["model", "mode"]).agg(source=("source", "first"), seed=("seed", lambda s: ",".join(map(str, s))),
                                                 n_seeds=("seed", "size"), primary_nrmse=("primary_nrmse", "mean"),
                                                 primary_nrmse_sd=("primary_nrmse", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan),
                                                 primary_nmae=("primary_nmae", "mean"), overall_nrmse=("overall_nrmse", "mean"),
                                                 overall_nmae=("overall_nmae", "mean")).reset_index()  # fmt: skip
    combined = pd.concat([pd.DataFrame(agg), ext], ignore_index=True)
    combined.to_csv(OUT / "combined_results.csv", index=False)
    (OUT / "validation_log.txt").write_text("\n".join(report) + "\n")
    if not len(ext):
        print("No valid external results: combined figure NOT drawn (by design).")
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for mode in ("online", "offline"):
        c = combined[(combined["mode"] == mode)].sort_values("primary_nrmse")
        if not (c.source == "external").any():
            continue
        fig, ax = plt.subplots(figsize=(9, 0.35 * len(c) + 1.5))
        for y, r in enumerate(c.itertuples()):
            color = (
                "#eb6834"
                if r.source == "external"
                else ("#2a78d6" if r.source.startswith("this") else "#8a8984")
            )
            ax.scatter(r.primary_nrmse, y, color=color)
            if np.isfinite(r.primary_nrmse_sd):
                ax.errorbar(r.primary_nrmse, y, xerr=r.primary_nrmse_sd, color=color, capsize=3)
        ax.set_yticks(
            range(len(c)), [f"{m} (n={n})" for m, n in zip(c.model, c.n_seeds)], fontsize=7
        )
        ax.set_xlabel("primary nRMSE (validation; error bars = SD over seeds when n > 1)")
        ax.set_title(f"{mode}: GNN, baselines and external models on identical cases")
        fig.savefig(OUT / f"combined_primary_{mode}.png", dpi=200, bbox_inches="tight")
        fig.savefig(OUT / f"combined_primary_{mode}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
