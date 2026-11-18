"""Analyze the original 51 channels using 2015 normal v1 as an unsplit EDA reference."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill.relationships import categorical_sensor_eta, lagged_correlation

ROOT = Path("Data/processed/swat_collection_v1")
OUT = Path("reports/swat/relationships")
LAGS = [0, 1, 5, 10, 30, 60, 120, 300]


def heatmap(frame, title, name, vmin=-1, vmax=1, cmap="coolwarm"):
    fig, ax = plt.subplots(figsize=(12, 10))
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("#d8d8d8")
    im = ax.imshow(frame.to_numpy(dtype=float), vmin=vmin, vmax=vmax, cmap=palette, aspect="auto")
    ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(frame.index)), frame.index, fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def differences(values, timestamps):
    result = np.full_like(values, np.nan)
    valid = np.diff(timestamps) == 1_000_000_000
    valid &= timestamps[:-1] >= pd.Timestamp("2000-01-01").value
    result[1:] = np.where(valid[:, None], np.diff(values, axis=0), np.nan)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    core = manifest["channels"][:51]
    sensors = [c for c, continuous in zip(core, manifest["continuous"]) if continuous]
    actuators = [c for c in core if c not in sensors]
    indices = [manifest["channels"].index(c) for c in sensors]
    reference = next(
        r for r in manifest["recordings"] if Path(r["path"]).name == "SWaT_Dataset_Normal_v1.xlsx"
    )
    with np.load(ROOT / reference["array_file"]) as data:
        values = data["values"][:, indices]
        times = data["timestamp_ns"]
        categories = data["categorical"]
    sensor_frame = pd.DataFrame(values, columns=sensors)
    diff = differences(values, times)
    matrices = {
        "pearson": sensor_frame.corr(min_periods=1000),
        "spearman": sensor_frame.corr(method="spearman", min_periods=1000),
        "difference_pearson": pd.DataFrame(diff, columns=sensors).corr(min_periods=1000),
    }
    for metric, frame in matrices.items():
        frame.to_csv(OUT / f"2015_{metric}.csv", index_label="channel")
        heatmap(frame, f"2015 normal v1: {metric.replace('_', ' ')}", f"2015_{metric}")
    states = manifest["categorical_channels"]
    eta = pd.DataFrame(index=sensors, columns=actuators, dtype=float)
    for actuator in actuators:
        eta[actuator] = categorical_sensor_eta(values, categories[:, states.index(actuator)])
    eta.to_csv(OUT / "2015_actuator_sensor_eta_squared.csv", index_label="sensor")
    heatmap(
        eta,
        "2015: sensor variance associated with actuator state (eta squared)",
        "2015_actuator_sensor_eta_squared",
        0,
        1,
        "viridis",
    )
    # Stability uses nonoverlapping six-hour blocks, not training/test assignments.
    stability = []
    for start in range(0, len(values), 21600):
        stop = min(start + 21600, len(values))
        if stop - start < 1000:
            continue
        for metric, array in [("pearson", values), ("difference_pearson", diff)]:
            corr = pd.DataFrame(array[start:stop], columns=sensors).corr(min_periods=1000)
            for i, a in enumerate(sensors):
                for j in range(i + 1, len(sensors)):
                    stability.append(
                        {
                            "block_start_row": start,
                            "block_stop_row": stop,
                            "metric": metric,
                            "source": a,
                            "target": sensors[j],
                            "r": corr.iloc[i, j],
                        }
                    )
    pd.DataFrame(stability).to_csv(OUT / "2015_six_hour_stability.csv", index=False)
    pairs = []
    for i, a in enumerate(sensors):
        for j in range(i + 1, len(sensors)):
            pairs.append(
                {
                    "source": a,
                    "target": sensors[j],
                    **{metric: frame.iloc[i, j] for metric, frame in matrices.items()},
                }
            )
    pairs = pd.DataFrame(pairs)
    pairs["absolute_difference_r"] = pairs.difference_pearson.abs()
    pairs.sort_values("absolute_difference_r", ascending=False).to_csv(
        OUT / "2015_sensor_pairs.csv", index=False
    )
    lag_rows = []
    for metric, array in [("level", values), ("difference", diff)]:
        for lag in LAGS:
            correlation, count = lagged_correlation(array, times, lag)
            for i, a in enumerate(sensors):
                for j, b in enumerate(sensors):
                    if i != j:
                        lag_rows.append(
                            {
                                "metric": metric,
                                "source": a,
                                "target": b,
                                "lag_seconds": lag,
                                "r": correlation[i, j],
                                "pairs": count[i, j],
                            }
                        )
    lag_table = pd.DataFrame(lag_rows)
    lag_table.to_csv(OUT / "2015_lag_correlations.csv", index=False)
    valid = lag_table.dropna(subset=["r"]).copy()
    valid["absolute_r"] = valid.r.abs()
    best = valid.sort_values(
        ["absolute_r", "lag_seconds"], ascending=[False, True]
    ).drop_duplicates(["metric", "source", "target"])
    best.to_csv(OUT / "2015_best_lags.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    candidates = pairs.head(6)
    for ax, row in zip(axes.flat, candidates.itertuples()):
        for metric in ["level", "difference"]:
            selection = lag_table[
                (lag_table.source == row.source)
                & (lag_table.target == row.target)
                & (lag_table.metric == metric)
            ]
            reverse = lag_table[
                (lag_table.source == row.target)
                & (lag_table.target == row.source)
                & (lag_table.metric == metric)
                & (lag_table.lag_seconds > 0)
            ].copy()
            reverse["lag_seconds"] *= -1
            curve = pd.concat([selection, reverse]).sort_values("lag_seconds")
            ax.plot(curve.lag_seconds, curve.r, marker=".", label=metric)
        ax.axvline(0, color="gray", linewidth=0.7)
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set(
            title=f"{row.source} → {row.target}",
            xlabel="Lag (s); positive = source earlier",
            ylabel="Pearson r",
            ylim=(-1.05, 1.05),
        )
        ax.legend()
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"2015_lag_examples.{ext}", dpi=180)
    plt.close(fig)
    # Compare correlation structures within each recording, not concatenated years.
    comparisons = []
    reference_triangle = matrices["pearson"].to_numpy()[np.triu_indices(len(sensors), 1)]
    for record in manifest["recordings"]:
        if record["recording_status"] == "overlap_reference":
            continue
        # Numeric diagnostic caches avoid materializing unused categorical arrays.
        cached = pd.read_pickle(
            Path("reports/manual_data/swat_full/cache") / f"{record['file_id']}.pkl"
        )
        other = cached.reindex(columns=sensors)
        corr = other.corr(min_periods=1000)
        triangle = corr.to_numpy()[np.triu_indices(len(sensors), 1)]
        finite = np.isfinite(reference_triangle) & np.isfinite(triangle)
        score = (
            np.corrcoef(reference_triangle[finite], triangle[finite])[0, 1]
            if finite.sum() >= 10 and np.std(triangle[finite]) > 0
            else np.nan
        )
        corr.to_csv(OUT / f"correlation_{record['file_id']}.csv", index_label="sensor")
        comparisons.append(
            {
                "file_id": record["file_id"],
                "file": Path(record["path"]).name,
                "regime": record["regime"],
                "rows": record["rows"],
                "shared_core_channels": record["core_channels"],
                "sensor_pairs_compared": int(finite.sum()),
                "correlation_structure_similarity_to_2015": score,
                "median_absolute_correlation_difference": np.median(
                    np.abs(triangle[finite] - reference_triangle[finite])
                )
                if finite.any()
                else np.nan,
                "timestamp_review": record["recording_status"] == "timestamp_review",
            }
        )
    comparison = pd.DataFrame(comparisons).sort_values(
        "correlation_structure_similarity_to_2015", ascending=False
    )
    comparison.to_csv(OUT / "cross_recording_similarity.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 12))
    plotted = comparison.sort_values("correlation_structure_similarity_to_2015")
    ax.barh(plotted.file, plotted.correlation_structure_similarity_to_2015)
    ax.set(
        xlabel="Correlation between sensor-pair Pearson correlation profiles",
        title="Recording-level similarity to 2015 normal v1 (descriptive)",
        xlim=(-1, 1),
    )
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "cross_recording_similarity.png", dpi=180)
    plt.close(fig)
    constants = []
    cached = pd.read_pickle(
        Path("reports/manual_data/swat_full/cache") / f"{reference['file_id']}.pkl"
    )
    for c in core:
        if cached[c].nunique() <= 1:
            constants.append(c)
    provenance = {
        "reference": reference["path"],
        "reference_sha256": reference["sha256"],
        "rows": len(values),
        "sensors": sensors,
        "actuators": actuators,
        "constant_reference_channels": constants,
        "lag_grid_seconds": LAGS,
        "lag_convention": "positive lag: source(t) versus target(t+lag)",
        "minimum_pairs": 1000,
        "split_assignment": None,
        "cross_recording_comparison": "sensor-level Pearson profiles; overlapping reference versions excluded; within-recording pairs; unequal regimes, durations and sampling limit comparability",
        "warning": "Exploratory full-recording associations, not causal evidence, significance tests, trained edges or model validation. Graph estimation must be redone on a future training portion.",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(pairs.head(12).to_string(index=False))
    print(
        "\nTop changing-signal associations:\n",
        pairs.sort_values("absolute_difference_r", ascending=False).head(12).to_string(index=False),
    )
    print("\nBest lags:\n", best.head(15).to_string(index=False))
    print("\nSimilar recordings:\n", comparison.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
