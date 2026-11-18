"""Measure exported timestamp steps and schema coverage, without choosing splits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("Data/processed/swat_collection_v1")
OUT = Path("reports/manual_data/swat_full")


def main():
    collection = json.loads((ROOT / "manifest.json").read_text())
    channels = collection["channels"]
    core = channels[:51]
    records = []
    distributions = []
    coverage = []
    for record in collection["recordings"]:
        key = record["file_id"]
        frame = pd.read_pickle(OUT / "cache" / f"{key}.pkl")
        time = frame["Timestamp"]
        valid = time.notna() & (time >= pd.Timestamp("2000-01-01"))
        # Require two adjacent valid observations; never bridge sentinel rows.
        delta = time.diff().dt.total_seconds()
        usable = delta[valid & valid.shift(fill_value=False)]
        positive = usable[usable > 0]
        with np.load(ROOT / record["array_file"], allow_pickle=False) as data:
            present = data["channel_present"]
            observed_counts = data["observed"].sum(axis=0)
        for j, tag in enumerate(channels):
            coverage.append(
                {
                    "file_id": key,
                    "file": Path(record["path"]).name,
                    "channel": tag,
                    "column_present": bool(present[j]),
                    "observed_rows": int(observed_counts[j]),
                    "missing_or_invalid_rows": record["rows"] - int(observed_counts[j]),
                }
            )
        modes = usable.round(6).value_counts()
        for step, count in modes.items():
            distributions.append(
                {
                    "file_id": key,
                    "file": Path(record["path"]).name,
                    "step_seconds_rounded_6dp": step,
                    "count": int(count),
                }
            )
        records.append(
            {
                "file_id": key,
                "file": Path(record["path"]).name,
                "path": record["path"],
                "rows": record["rows"],
                "core_columns": sum(c in frame for c in core),
                "device_columns": int(present.sum()),
                "missing_core_columns": ";".join(c for c in core if c not in frame),
                "extra_device_columns": ";".join(
                    c for c in frame if c != "Timestamp" and c not in core
                ),
                "valid_time_start": str(time[valid].min()),
                "valid_time_end": str(time[valid].max()),
                "invalid_or_pre2000_times": int((~valid).sum()),
                "positive_step_median_seconds": positive.median(),
                "minimum_positive_step_seconds": positive.min(),
                "maximum_positive_step_seconds": positive.max(),
                "zero_steps": int((usable == 0).sum()),
                "backward_steps": int((usable < 0).sum()),
                "steps_over_1_5_seconds": int((usable > 1.5).sum()),
                "most_frequent_step_seconds": modes.index[0] if len(modes) else None,
                "most_frequent_step_count": int(modes.iloc[0]) if len(modes) else 0,
                "missing_or_invalid_present_core_cells": int(
                    sum(
                        record["rows"] - observed_counts[j]
                        for j, c in enumerate(channels)
                        if c in core and present[j]
                    )
                ),
                "entirely_unobserved_present_columns": ";".join(
                    c for j, c in enumerate(channels) if present[j] and observed_counts[j] == 0
                ),
            }
        )
    pd.DataFrame(records).to_csv(OUT / "sampling_and_schema.csv", index=False)
    pd.DataFrame(distributions).to_csv(OUT / "timestamp_step_distribution.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "observed_channel_coverage.csv", index=False)
    result = pd.DataFrame(records)
    print(
        result[
            [
                "file",
                "core_columns",
                "device_columns",
                "positive_step_median_seconds",
                "maximum_positive_step_seconds",
                "invalid_or_pre2000_times",
                "missing_or_invalid_present_core_cells",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
