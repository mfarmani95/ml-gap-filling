"""Audit original CSVs and generate reproducible, local-only exploratory artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_csv(path):
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names after stripping whitespace")
    if "Timestamp" not in frame or "Normal/Attack" not in frame:
        raise ValueError("Expected Timestamp and Normal/Attack columns")
    frame["Timestamp"] = pd.to_datetime(
        frame["Timestamp"].astype(str).str.strip(),
        format="%d/%m/%Y %I:%M:%S %p",
        errors="coerce",
    )
    frame["Normal/Attack"] = frame["Normal/Attack"].astype(str).str.strip().str.lower()
    return frame


def channel_metadata(columns):
    rows = []
    for col in columns:
        if col in ("Timestamp", "Normal/Attack"):
            continue
        stage = int(next((s for s in col if s.isdigit()), "0"))
        actuator = col.startswith(("MV", "UV")) or (
            col.startswith("P") and not col.startswith("PIT")
        )
        rows.append(
            {
                "channel": col,
                "stage": stage,
                "kind": "actuator" if actuator else "sensor",
                "target": not actuator,
            }
        )
    return pd.DataFrame(rows)


def timing_audit(frame):
    ts = frame["Timestamp"]
    delta = ts.diff().dt.total_seconds()
    return {
        "rows": len(frame),
        "start": str(ts.min()),
        "end": str(ts.max()),
        "invalid_timestamps": int(ts.isna().sum()),
        "duplicate_timestamps": int(ts.dropna().duplicated().sum()),
        "backward_steps": int((delta < 0).sum()),
        "non_one_second_steps": int((delta.notna() & delta.ne(1)).sum()),
        "largest_gap_seconds": float(delta.max()) if delta.notna().any() else None,
        "labels": {str(k): int(v) for k, v in frame["Normal/Attack"].value_counts().items()},
    }


def contiguous_segments(frame):
    """Break at invalid, duplicate, backward or non-one-second timestamps."""
    ts = frame["Timestamp"]
    return (ts.isna() | ts.shift().isna() | ts.diff().dt.total_seconds().ne(1)).cumsum()


def split_by_time(frame):
    valid = frame.loc[frame.Timestamp.notna()].sort_values("Timestamp", kind="stable")
    if valid.empty:
        raise ValueError("No valid timestamps")
    start, end = valid.Timestamp.iloc[0], valid.Timestamp.iloc[-1]
    a, b = start + (end - start) * 0.7, start + (end - start) * 0.85
    return valid, a, b


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_availability(frame, values, plots, out):
    daily = values.notna().groupby(frame.Timestamp.dt.floor("D")).mean()
    daily.to_csv(out / "daily_observed_fraction.csv")
    plt.figure(figsize=(13, 5))
    plt.imshow(daily.T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    plt.yticks(range(len(values.columns)), values.columns, fontsize=6)
    plt.xticks(range(len(daily)), daily.index.strftime("%Y-%m-%d"), rotation=45, ha="right")
    plt.colorbar(label="Observed fraction of available file rows")
    plt.title("Structured channel availability by day; removed timestamps excluded")
    save_plot(plots / "availability.png")


def audit(root, out):
    out.mkdir(parents=True, exist_ok=True)
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    audits, timestamp_sets, row_sets = {}, {}, {}
    normal = None
    for name in ("normal", "attack", "merged"):
        path = root / f"{name}.csv"
        if not path.exists():
            continue
        frame = load_csv(path)
        info = timing_audit(frame)
        info["sha256"] = file_hash(path)
        audits[name] = info
        timestamp_sets[name] = pd.Index(frame.Timestamp.dropna().unique())
        hash_frame = frame.copy()
        for col in frame.columns:
            if col not in ("Timestamp", "Normal/Attack"):
                hash_frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
        hashes = pd.util.hash_pandas_object(hash_frame, index=False)
        row_sets[name] = pd.Index(hashes.unique())
        info["duplicate_rows"] = int(hashes.duplicated().sum())
        del hash_frame, hashes
        if name == "normal":
            normal = frame
    if normal is None:
        raise ValueError("normal.csv is required")
    overlap = {}
    for a, b in (("normal", "attack"), ("normal", "merged"), ("attack", "merged")):
        if a in audits and b in audits:
            overlap[f"{a} vs {b}"] = {
                "shared_timestamps": len(timestamp_sets[a].intersection(timestamp_sets[b])),
                "shared_unique_rows": len(row_sets[a].intersection(row_sets[b])),
            }
    (out / "audit.json").write_text(json.dumps({"files": audits, "overlap": overlap}, indent=2))
    meta = channel_metadata(normal.columns)
    meta.to_csv(out / "nodes.csv", index=False)
    channels = meta.channel.tolist()
    raw = normal[channels]
    values = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    stats = values.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    stats["missing"] = values.isna().sum()
    stats["non_numeric"] = (raw.notna() & raw.apply(pd.to_numeric, errors="coerce").isna()).sum()
    stats["unique"] = values.nunique()
    stats["zero_fraction"] = values.eq(0).sum() / len(values)
    segments = contiguous_segments(normal)
    valid_pair = segments.eq(segments.shift())
    stats["unchanged_fraction"] = values.eq(values.shift()).where(valid_pair).mean()
    stats.to_csv(out / "channel_statistics.csv")
    plot_availability(normal, values, plots, out)
    delta = normal.Timestamp.diff().dt.total_seconds()
    normal.loc[delta.ne(1) & delta.notna(), ["Timestamp"]].assign(
        gap_seconds=delta[delta.ne(1) & delta.notna()]
    ).to_csv(out / "timestamp_discontinuities.csv", index=False)
    normal.assign(segment=segments).groupby("segment", sort=False).agg(
        start=("Timestamp", "first"), end=("Timestamp", "last"), rows=("Timestamp", "size")
    ).to_csv(out / "continuous_blocks.csv")
    # Remove exact repeated rows for exploratory fitting; retain original-file audit above.
    # Conflicting values at the same timestamp must not be silently resolved.
    cleaned = normal.drop_duplicates()
    conflicting = cleaned.Timestamp.duplicated(keep=False)
    if conflicting.any():
        raise ValueError("Conflicting rows at identical timestamps; resolve provenance first")
    sorted_frame, a, b = split_by_time(cleaned)
    train_idx = sorted_frame.index[sorted_frame.Timestamp < a]
    train = values.loc[train_idx]
    split = {
        "method": "70/15/15 elapsed-time boundaries; provisional until provenance resolved",
        "train_end_exclusive": str(a),
        "validation_end_exclusive": str(b),
        "train_rows": len(train_idx),
        "validation_rows": int(
            ((sorted_frame.Timestamp >= a) & (sorted_frame.Timestamp < b)).sum()
        ),
        "test_rows": int((sorted_frame.Timestamp >= b).sum()),
    }
    (out / "split_proposal.json").write_text(json.dumps(split, indent=2))
    # Seeded sample limits quadratic correlation cost. Differences are computed at 1 Hz first.
    sampled_idx = train.sample(n=min(50000, len(train)), random_state=42).index
    corr = train.loc[sampled_idx].corr(method="spearman")
    corr.to_csv(out / "train_spearman.csv")
    diffs = train.diff().where(contiguous_segments(normal.loc[train_idx]).diff().eq(0), np.nan)
    diffcorr = diffs.loc[sampled_idx].corr(method="spearman")
    diffcorr.to_csv(out / "train_difference_spearman.csv")
    for matrix, title, filename in [
        (corr, "Training Spearman correlation", "correlation.png"),
        (diffcorr, "Training first-difference Spearman correlation", "difference_correlation.png"),
    ]:
        plt.figure(figsize=(14, 12))
        plt.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        plt.xticks(range(len(channels)), channels, rotation=90, fontsize=6)
        plt.yticks(range(len(channels)), channels, fontsize=6)
        plt.colorbar(label="Spearman rho; blank = undefined")
        plt.title(title)
        save_plot(plots / filename)
    candidates = []
    for i, source in enumerate(channels):
        for target in channels[i + 1 :]:
            r = corr.loc[source, target]
            if pd.notna(r) and abs(r) >= 0.7:
                candidates.append(
                    {
                        "source": source,
                        "target": target,
                        "rho": r,
                        "difference_rho": diffcorr.loc[source, target],
                        "status": "statistical candidate, not physical evidence",
                    }
                )
    pd.DataFrame(
        candidates, columns=["source", "target", "rho", "difference_rho", "status"]
    ).to_csv(out / "candidate_edges.csv", index=False)
    # Plot all channels, inserting NaNs at breaks to avoid drawing across removed intervals.
    for stage in sorted(meta.stage.unique()):
        cols = meta.loc[meta.stage.eq(stage), "channel"].tolist()
        fig, axes = plt.subplots(len(cols), 1, figsize=(15, max(5, len(cols) * 1.5)), sharex=True)
        step = max(1, len(normal) // 8000)
        for ax, col in zip(np.atleast_1d(axes), cols):
            series = values[col].copy()
            series.loc[~valid_pair] = np.nan
            for _, block in normal.groupby(segments, sort=False):
                idx = block.index[::step]
                ax.plot(normal.loc[idx, "Timestamp"], series.loc[idx], lw=0.5)
            ax.set_ylabel(col, rotation=0, labelpad=35, fontsize=8)
        fig.suptitle(f"Stage {stage}: sampled overview (not for fitting)")
        save_plot(plots / f"stage_{stage}.png")
    sensors = meta.loc[meta.kind.eq("sensor"), "channel"].tolist()
    fig, axes = plt.subplots(5, 5, figsize=(16, 13))
    for ax, col in zip(axes.flat, sensors):
        ax.hist(values[col].dropna(), bins=50)
        ax.set_title(col, fontsize=9)
    for ax in list(axes.flat)[len(sensors) :]:
        ax.set_visible(False)
    save_plot(plots / "sensor_distributions.png")
    actuator_rows = []
    for col in meta.loc[meta.kind.eq("actuator"), "channel"]:
        for state, count in values[col].value_counts(dropna=False).items():
            actuator_rows.append({"channel": col, "state": state, "rows": count})
    pd.DataFrame(actuator_rows).to_csv(out / "actuator_states.csv", index=False)
    plt.figure(figsize=(14, 4))
    plt.bar(channels, stats["unique"])
    plt.yscale("symlog")
    plt.xticks(rotation=90, fontsize=7)
    plt.ylabel("Distinct values")
    plt.title("Channel variability and constant channels")
    save_plot(plots / "variability.png")
    # Conditional distributions use training only; numeric state codes are not assumed ON/OFF.
    pairs = [("P101", "FIT201"), ("MV101", "FIT101"), ("P301", "FIT301"), ("P401", "FIT401")]
    conditional = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (act, sensor) in zip(axes.flat, pairs):
        groups = []
        labels = []
        for state, group in train.groupby(act):
            x = group[sensor].dropna()
            if len(x):
                groups.append(x.to_numpy()[:: max(1, len(x) // 10000)])
                labels.append(str(state))
                conditional.append(
                    {
                        "actuator": act,
                        "sensor": sensor,
                        "state": state,
                        "count": len(x),
                        "mean": x.mean(),
                        "median": x.median(),
                    }
                )
        if groups:
            ax.boxplot(groups, tick_labels=labels, showfliers=False)
        ax.set_title(f"{sensor} by {act} state")
        ax.set_xlabel("Recorded state code")
    save_plot(plots / "pump_flow.png")
    pd.DataFrame(conditional).to_csv(out / "pump_flow_training.csv", index=False)
    # Lag relationships computed inside continuous training segments; x(t-lag) predicts y(t).
    lag_rows = []
    train_segments = contiguous_segments(normal.loc[train_idx])
    for source, target in [("FIT101", "LIT101"), ("FIT201", "LIT301"), ("FIT301", "LIT401")]:
        target_diff = train[target].diff().where(train_segments.eq(train_segments.shift()))
        for lag in [0, 1, 5, 10, 30, 60]:
            x = train[source].shift(lag)
            x = x.where(train_segments.eq(train_segments.shift(lag)))
            good = x.notna() & target_diff.notna()
            rho = x[good].corr(target_diff[good], method="spearman") if good.sum() > 2 else np.nan
            lag_rows.append(
                {
                    "source": source,
                    "target_level_difference": target,
                    "lag_seconds": lag,
                    "rho": rho,
                    "pairs": int(good.sum()),
                }
            )
    lagdf = pd.DataFrame(lag_rows)
    lagdf.to_csv(out / "lag_relationships.csv", index=False)
    plt.figure(figsize=(8, 4))
    for (source, target), g in lagdf.groupby(["source", "target_level_difference"]):
        plt.plot(g.lag_seconds, g.rho, marker="o", label=f"{source} → Δ{target}")
    plt.legend()
    plt.xlabel("Past-source lag (seconds)")
    plt.ylabel("Spearman rho")
    plt.title("Training-only exploratory lag relationships; not a mass balance")
    save_plot(plots / "lags.png")
    constants = stats.index[stats["unique"].le(1)].tolist()
    report = [
        "# SWaT local data audit",
        "",
        "> Follow-up: [deduplicated period analysis and training recommendation](preparation/PREPARATION.md). When available, the normal-period split there supersedes the mixed-period exploratory split below.",
        "",
        "Generated from original files without modifying them.",
        "",
        "## Coverage and provenance",
        "",
        "```json",
        json.dumps(audits, indent=2),
        "```",
        "",
        "## Overlap",
        "",
        "```json",
        json.dumps(overlap, indent=2),
        "```",
        "",
        f"Channels: {len(meta)}; sensors: {len(sensors)}; actuators: {len(meta) - len(sensors)}.",
        f"Constant channels: {constants}.",
        f"Missing/nonfinite numeric cells: {int(values.isna().sum().sum())}.",
        "",
        "## Interpretation",
        "",
        "Compare dates against the official seven-day normal run. If normal.csv contains normal-labeled rows from an attack run, it is not a clean continuous normal experiment. Removed attack intervals leave discontinuities and may leave physical recovery periods.",
        "Do not concatenate across timestamp breaks or create windows across split boundaries. Existing breaks are not synthetic missingness with known truth.",
        "Constant channels have undefined correlations; do not replace these with strong edges. High raw correlations may be driven by shared regimes; compare first differences and pump-conditioned distributions.",
        "Training-only candidate correlations are hypotheses, not causal or hydraulic connections. Lag scans are exploratory and autocorrelation prevents treating these as independent statistical tests.",
        "The split is provisional. Exact duplicate rows are removed for training-only relationships. Correlations use up to 50,000 seeded training samples; differences are calculated at full resolution before sampling. Original-file statistics retain duplicates. Full-file plots and test distributions are audit artifacts, not inputs to graph or hyperparameter fitting.",
        "",
        "## Outputs",
        "",
        "See plots/ for six stage traces, sensor distributions, channel variability, raw and differenced correlations, actuator-conditioned flows and lag relationships. Tables preserve full-resolution statistics; overview traces are subsampled.",
        "Complete P&ID verification, actuator code meanings, units, recovery exclusions and a clean normal-data source remain prerequisites for a final physical graph and physics losses.",
    ]
    report.extend(["", "## Plot gallery", ""])
    for image in sorted(plots.glob("*.png")):
        report.extend(
            [
                f"### {image.stem.replace(chr(95), chr(32))}",
                "",
                f"![{image.stem}](plots/{image.name})",
                "",
            ]
        )
    (out / "REPORT.md").write_text("\n".join(report) + "\n")
    print(
        json.dumps({"files": audits, "overlap": overlap, "constant_channels": constants}, indent=2)
    )


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Data/raw/SWaT"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/swat"))
    args = parser.parse_args()
    audit(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
