"""Deduplicate and partition normal-labeled data without inventing missing measurements."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill.analysis import (
    channel_metadata,
    contiguous_segments,
    file_hash,
    load_csv,
    save_plot,
    split_by_time,
)

DEFAULT_BOUNDARY = "2015-12-28 10:00:00"


def partition(frame, boundary):
    if frame.Timestamp.isna().any():
        raise ValueError("Invalid timestamps must be resolved before preparation")
    if not frame["Normal/Attack"].eq("normal").all():
        raise ValueError("Expected only normal-labeled input rows")
    clean = frame.drop_duplicates().sort_values("Timestamp", kind="stable").reset_index(drop=True)
    if clean.Timestamp.duplicated().any():
        raise ValueError("Conflicting records at the same timestamp; do not silently discard them")
    return clean, {
        "normal_period": clean.loc[clean.Timestamp < boundary].copy(),
        "attack_period_normal_labels": clean.loc[clean.Timestamp >= boundary].copy(),
    }


def prepare(source, output, report, boundary):
    frame = load_csv(source)
    boundary = pd.Timestamp(boundary)
    clean, periods = partition(frame, boundary)
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    meta = channel_metadata(frame.columns).set_index("channel")
    availability = []
    summary = {
        "input": str(source),
        "input_sha256": file_hash(source),
        "boundary": str(boundary),
        "boundary_basis": "December 2015 attack-run start; user-configurable, verify against official release documentation",
        "original_rows": len(frame),
        "removed_exact_duplicates": len(frame) - len(clean),
        "deduplicated_rows": len(clean),
        "duplicate_timestamps_after_deduplication": 0,
        "missing_value_policy": "Preserve unavailable values; do not interpolate or score them as artificial gaps",
        "periods": {},
    }
    clean.to_csv(
        output / "normal_deduplicated_sorted.csv", index=False, date_format="%Y-%m-%d %H:%M:%S"
    )
    for name, subset in periods.items():
        if subset.empty:
            raise ValueError(f"Empty {name}: check the period boundary")
        numeric = (
            subset[meta.index]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        # Canonical prepared files contain numeric channels and preserve unknown values as NaN.
        subset.loc[:, meta.index] = numeric
        subset.to_csv(output / f"{name}.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
        for channel in meta.index:
            observed = int(numeric[channel].notna().sum())
            unique = int(numeric[channel].nunique())
            availability.append(
                {
                    "period": name,
                    "channel": channel,
                    "kind": meta.loc[channel, "kind"],
                    "rows": len(subset),
                    "observed": observed,
                    "missing": len(subset) - observed,
                    "observed_fraction": observed / len(subset),
                    "unique_observed_values": unique,
                    "status": "unavailable"
                    if observed == 0
                    else ("constant" if unique == 1 else "variable"),
                }
            )
        segments = contiguous_segments(subset)
        blocks = (
            subset.assign(segment_id=segments)
            .groupby("segment_id", sort=False)
            .agg(
                start=("Timestamp", "first"), end=("Timestamp", "last"), rows=("Timestamp", "size")
            )
        )
        blocks.to_csv(report / f"{name}_blocks.csv")
        summary["periods"][name] = {
            "rows": len(subset),
            "start": str(subset.Timestamp.min()),
            "end": str(subset.Timestamp.max()),
            "continuous_blocks": len(blocks),
            "fully_observed_channels": numeric.columns[numeric.notna().all()].tolist(),
            "unavailable_channels": numeric.columns[numeric.isna().all()].tolist(),
        }
        if name == "normal_period":
            ordered, a, b = split_by_time(subset)
            splits = pd.DataFrame({"Timestamp": ordered.Timestamp})
            splits["split"] = np.where(
                ordered.Timestamp < a,
                "train",
                np.where(ordered.Timestamp < b, "validation", "test"),
            )
            splits["segment_id"] = segments
            splits.to_csv(output / "normal_period_split_manifest.csv", index=False)
            train = numeric.loc[splits.index[splits.split.eq("train")]]
            train_stats = pd.DataFrame({"observed": train.notna().sum(), "unique": train.nunique()})
            train_stats["kind"] = meta.kind
            train_stats.to_csv(report / "normal_period_training_channels.csv")
            summary["normal_period_split"] = {
                "method": "70/15/15 elapsed time within deduplicated normal period only",
                "train_end_exclusive": str(a),
                "validation_end_exclusive": str(b),
                "rows": {k: int(v) for k, v in splits.split.value_counts().items()},
                "variable_sensor_targets_from_training": train_stats.index[
                    (train_stats.kind == "sensor") & (train_stats.unique > 1)
                ].tolist(),
                "variable_actuator_context_from_training": train_stats.index[
                    (train_stats.kind == "actuator") & (train_stats.unique > 1)
                ].tolist(),
                "window_rule": "Windows must remain within one split and continuous segment. Online windows must not use future observations.",
            }
    table = pd.DataFrame(availability)
    table.to_csv(report / "period_channel_availability.csv", index=False)
    matrix = table.pivot(index="channel", columns="period", values="observed_fraction").reindex(
        meta.index
    )
    plt.figure(figsize=(9, 12))
    plt.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    plt.xticks(range(len(matrix.columns)), matrix.columns, rotation=15, ha="right")
    plt.yticks(range(len(matrix)), matrix.index, fontsize=8)
    plt.colorbar(label="Fraction observed")
    plt.title("Channel availability after exact deduplication")
    save_plot(report / "period_availability.png")
    # Side-by-side distributions expose differences; these are audit-only, not graph-fitting inputs.
    sensors = meta.index[meta.kind.eq("sensor")]
    fig, axes = plt.subplots(5, 5, figsize=(16, 13))
    for ax, col in zip(axes.flat, sensors):
        for name, subset in periods.items():
            vals = (
                pd.to_numeric(subset[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if len(vals):
                ax.hist(vals, bins=40, density=True, histtype="step", label=name)
        ax.set_title(col, fontsize=9)
    axes.flat[0].legend(fontsize=6)
    fig.suptitle("Period distributions: audit only, not a model-selection metric")
    save_plot(report / "period_sensor_distributions.png")
    for name in [
        "normal_deduplicated_sorted",
        "normal_period",
        "attack_period_normal_labels",
        "normal_period_split_manifest",
    ]:
        path = output / f"{name}.csv"
        summary.setdefault("outputs", {})[str(path)] = file_hash(path)
    (report / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Prepared SWaT data",
        "",
        "Exact duplicates are removed and rows sorted chronologically. Source files are unchanged.",
        f"Period boundary: **{boundary}** (configurable December 2015 attack-run start).",
        f"Rows: {len(frame):,} original → {len(clean):,} distinct; {len(frame) - len(clean):,} exact repeats removed.",
        "",
        "| Period | Rows | Continuous blocks | Fully observed channels |",
        "|---|---:|---:|---:|",
    ]
    for name, info in summary["periods"].items():
        lines.append(
            f"| {name} | {info['rows']:,} | {info['continuous_blocks']} | {len(info['fully_observed_channels'])} |"
        )
    lines += [
        "",
        "## Training recommendation",
        "",
        "Use the **normal_period** partition for initial experiments. Keep attack-period normal labels out of primary training/validation/test: they may include attack recovery and discontinuous sampling.",
        "Use the accompanying chronological split manifest; never build a window across a split or segment boundary. Fit scalers, statistical edges, imputation parameters and physical coefficients on training only.",
        "The missing channels remain missing: no ground truth is invented. Do not evaluate artificial masks on unavailable cells. Missing actuator context limits process-aware modeling; obtain the original files for a complete 51-channel experiment.",
        "Use the training channel table to identify learnable sensor targets and actuator context. Constant channels can remain graph metadata/context but are not informative accuracy benchmarks.",
        "This subset is a candidate for a restricted-channel pilot, not a validated replacement for the official complete dataset. Startup/warm-up exclusion and physical units still need verification. Full-period distribution plots are descriptive audit artifacts.",
        "",
        "## Channel availability",
        "",
        "![Availability](period_availability.png)",
        "",
        "## Sensor distributions by period",
        "",
        "![Distributions](period_sensor_distributions.png)",
        "",
        "See preparation.json for hashes, boundaries, train-only channel selection and split counts.",
    ]
    (report / "PREPARATION.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Data/raw/SWaT/normal.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Data/processed/SWaT"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/swat/preparation"))
    parser.add_argument("--attack-start", default=DEFAULT_BOUNDARY)
    args = parser.parse_args()
    prepare(args.source, args.output_dir, args.report_dir, args.attack_start)


if __name__ == "__main__":
    main()
