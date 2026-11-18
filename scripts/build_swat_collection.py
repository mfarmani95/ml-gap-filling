"""Build one unsplit, provenance-preserving SWaT dataset.

Run from repository root after scripts/audit_swat_releases.py. Source files remain
immutable. Audit numeric caches are checked against current source hashes; CSV
categorical observations and auxiliary fields are reread rather than coerced away.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from audit_swat_releases import CANON, digest, read_csv

AUDIT = Path("reports/manual_data/swat_full")
SOURCE = "https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/"


def policy(record):
    name = Path(record["path"]).name
    if name == "SWaT_Dataset_Normal_v1.xlsx":
        return (
            "normal",
            "canonical_normal_recording",
            "Maintenance drainage removed; canonical 2015 normal",
        )
    if name == "SWaT_Dataset_Normal_v0.xlsx":
        return (
            "maintenance_then_normal",
            "overlap_reference",
            "First 1800 rows maintenance; remainder identical to v1",
        )
    if name == "SWaT_Dataset_Attack_v0.xlsx":
        return (
            "normal_and_attack",
            "attack_or_mixed_recording",
            "Mixed recording; row labels remain in original workbook",
        )
    if name.startswith("DataNew"):
        return "normal", "overlap_reference", "Daily representation overlaps All.xlsx"
    if name == "All.xlsx":
        return (
            "normal",
            "normal_recording",
            "Coarse irregular sampling; separate temporal profile required",
        )
    if "Jul 19" in name:
        return (
            "normal_and_attack",
            "attack_or_mixed_recording" if "v2" in name else "overlap_reference",
            "Prefer v2; device values identical, categorical auxiliary encodings corrected",
        )
    if "June2020" in name:
        return (
            "normal",
            "normal_recording",
            "Check units and operating regime before pooling; preserve absent channels and bad-input masks",
        )
    if "Dec2019" in name or "Nov-2022" in name:
        return (
            "attack_experiment",
            "attack_or_mixed_recording",
            "Do not assume every row is attack or normal",
        )
    if "2023" in name:
        return (
            "normal_multiple_regimes",
            "timestamp_review",
            "Minute precision with 60 rows per timestamp; retain row order; closed-loop/crossover regimes",
        )
    return (
        "unresolved",
        "annotation_review",
        "Needs release-specific labels, timestamp and operating-regime review",
    )


def raw_csv(record):
    frame = read_csv(Path(record["path"]))[0][1]
    frame = frame.replace(r"^\s*$", np.nan, regex=True).dropna(how="all")
    time = record["time_column"]
    secondary = (
        frame[time].astype(str).str.strip().str.lower().isin(["timestamp", "time", "t_stamp"])
    )
    return frame.loc[~secondary].reset_index(drop=True)


def finalize_collection(output, collection):
    """Materialize one table without assigning splits or fitting preprocessing."""
    for record in collection["recordings"]:
        regime, status, reason = policy(record)
        record.update(regime=regime, recording_status=status, reason=reason)
        record.pop("use", None)
    collection.update(
        version=2, split_assignment=None, preprocessing_fitted=False, dataset_file="dataset.csv.gz"
    )
    channels = collection["channels"]
    # Recording boundaries and local row IDs remain explicit in the unified table.
    temporary = output / "dataset.csv.gz.tmp"
    with gzip.open(temporary, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        for number, record in enumerate(collection["recordings"]):
            with np.load(output / record["array_file"], allow_pickle=False) as data:
                frame = pd.DataFrame(data["values"], columns=channels)
                for j, tag in enumerate(collection["categorical_channels"]):
                    states = data["categorical"][:, j]
                    frame[tag] = pd.Series(states).replace("", pd.NA)
                frame.insert(0, "timestamp", pd.to_datetime(data["timestamp_ns"]))
                frame.insert(0, "row_id", np.arange(len(frame)))
                frame.insert(0, "recording_id", record["file_id"])
                frame["regime"] = record["regime"]
                frame["recording_status"] = record["recording_status"]
                frame["time_valid"] = data["time_valid"]
                frame["segment_id"] = data["segment_id"]
                frame.to_csv(stream, index=False, header=number == 0, chunksize=10000)
    temporary.replace(output / "dataset.csv.gz")
    # Remove only the previous builder's known generated split artifacts.
    previous = output / "training_2015_v1"
    for name in [
        "truth.npy",
        "observed.npy",
        "timestamp_ns.npy",
        "metadata.json",
        "train_window_starts.npy",
        "validation_window_starts.npy",
        "test_window_starts.npy",
        "evaluation_gaps.csv",
        "node_availability.csv",
    ]:
        (previous / name).unlink(missing_ok=True)
    if previous.exists() and not any(previous.iterdir()):
        previous.rmdir()
    (output / "VALIDATION.json").unlink(missing_ok=True)
    (output / "manifest.json").write_text(json.dumps(collection, indent=2) + "\n")
    fields = ["file_id", "path", "rows", "regime", "recording_status", "reason", "array_file"]
    pd.DataFrame([{k: r[k] for k in fields} for r in collection["recordings"]]).to_csv(
        output / "recording_manifest.csv", index=False
    )
    return collection


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "recordings").mkdir(exist_ok=True)
    audit = json.loads((AUDIT / "audit.json").read_text())
    records = audit["recordings"]
    channels = CANON + sorted(
        {c for r in records for c in r["core_name_map"].values()} - set(CANON)
    )
    continuous = np.array(
        [
            not c.startswith(("MV", "UV")) and not (c.startswith("P") and c[1:].isdigit())
            for c in channels
        ]
    )
    category_indices = np.flatnonzero(~continuous)
    category_slots = {j: k for k, j in enumerate(category_indices)}
    manifest = []
    for record in records:
        key = record["file_id"]
        source_hash = digest(Path(record["path"]))
        if not source_hash.startswith(key.split("-")[0]):
            raise ValueError(f"Source changed since audit: {record['path']}")
        cache_path = AUDIT / "cache" / f"{key}.pkl"
        frame = pd.read_pickle(cache_path)
        if len(frame) != record["rows"]:
            raise ValueError(f"Audit row mismatch: {key}")
        values = frame.reindex(columns=channels).to_numpy(dtype=np.float64)
        present = np.array([c in frame for c in channels])
        categorical = np.full((len(values), len(category_indices)), "", dtype="<U8")
        for j in category_indices:
            valid = np.isfinite(values[:, j])
            categorical[valid, category_slots[j]] = np.char.mod("%.15g", values[valid, j])
        auxiliary_file = None
        if Path(record["path"]).suffix.lower() == ".csv":
            raw = raw_csv(record)
            if len(raw) != len(frame):
                raise ValueError(f"Raw/cache row mismatch: {key}")
            for header, tag in record["core_name_map"].items():
                j = channels.index(tag)
                if continuous[j]:
                    continue
                text = raw[header].astype("string").str.strip()
                boolean = text.str.lower().isin(["true", "false"])
                categorical[boolean.to_numpy(), category_slots[j]] = (
                    text[boolean].str.lower().to_numpy(dtype=str)
                )
            if record["extra_columns"]:
                auxiliary_file = f"recordings/{key}.auxiliary.csv.gz"
                raw[record["extra_columns"]].to_csv(
                    output / auxiliary_file, index_label="row_id", compression="gzip"
                )
        observed = np.isfinite(values)
        observed[:, ~continuous] = categorical != ""
        timestamp = frame["Timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
        delta = np.r_[np.nan, np.diff(timestamp).astype(float) / 1e9]
        valid_time = timestamp >= pd.Timestamp("2000-01-01").value
        boundary = np.r_[
            True, (~valid_time[1:]) | (~valid_time[:-1]) | (delta[1:] <= 0) | (delta[1:] > 1.5)
        ]
        segment = np.cumsum(boundary).astype(np.int32) - 1
        np.savez_compressed(
            output / "recordings" / f"{key}.npz",
            values=values,
            observed=observed,
            categorical=categorical,
            timestamp_ns=timestamp,
            time_valid=valid_time,
            delta_seconds=delta,
            segment_id=segment,
            channel_present=present,
        )
        manifest.append(
            {
                **record,
                "sha256": source_hash,
                "numeric_cache_sha256": digest(cache_path),
                "array_file": f"recordings/{key}.npz",
                "auxiliary_file": auxiliary_file,
                "observed_cells": int(observed.sum()),
                "source_reference": SOURCE,
            }
        )
        print(f"{len(manifest)}/{len(records)} {Path(record['path']).name}", flush=True)
    collection = {
        "channels": channels,
        "continuous": continuous.tolist(),
        "categorical_channels": [c for c, v in zip(channels, continuous) if not v],
        "recordings": manifest,
        "byte_identical_aliases": audit["byte_identical_files"],
        "notes": "WADI excluded. No resampling, interpolation or silent deduplication. Per-file timestamp basis is preserved. Auxiliary Excel fields and attack row labels remain in original sources. No split, normalization, windowing or artificial gaps assigned.",
    }
    return finalize_collection(output, collection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("Data/processed/swat_collection_v1"))
    args = parser.parse_args()
    build(args.output)
