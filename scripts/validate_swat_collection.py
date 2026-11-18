"""Validate generated local arrays without requiring access to external services."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def validate(root):
    manifest = json.loads((root / "manifest.json").read_text())
    continuous = np.array(manifest["continuous"])
    total = 0
    for record in manifest["recordings"]:
        with np.load(root / record["array_file"], allow_pickle=False) as data:
            values, observed = data["values"], data["observed"]
            assert values.shape == observed.shape == (record["rows"], len(continuous))
            np.testing.assert_array_equal(
                observed[:, continuous], np.isfinite(values[:, continuous])
            )
            np.testing.assert_array_equal(observed[:, ~continuous], data["categorical"] != "")
            assert not observed[:, ~data["channel_present"]].any()
            assert len(data["timestamp_ns"]) == len(values)
            assert int(observed.sum()) == record["observed_cells"]
            total += len(values)
    assert manifest["split_assignment"] is None
    assert manifest["preprocessing_fitted"] is False
    assert not (root / "training_2015_v1").exists()
    header = pd.read_csv(root / manifest["dataset_file"], nrows=0).columns
    assert set(manifest["channels"]).issubset(header)
    assert not {"split", "train", "test", "validation"}.intersection(header)
    counts = {r["file_id"]: 0 for r in manifest["recordings"]}
    for chunk in pd.read_csv(
        root / manifest["dataset_file"], usecols=["recording_id", "row_id"], chunksize=100000
    ):
        for key, group in chunk.groupby("recording_id", sort=False):
            np.testing.assert_array_equal(
                group["row_id"], np.arange(counts[key], counts[key] + len(group))
            )
            counts[key] += len(group)
    assert counts == {r["file_id"]: r["rows"] for r in manifest["recordings"]}
    result = {
        "recordings": len(manifest["recordings"]),
        "stored_rows_including_overlap_references": total,
        "device_channels_union": len(continuous),
        "unified_rows": sum(counts.values()),
        "split_assignment": None,
        "preprocessing_fitted": False,
        "validation": "passed",
    }
    (root / "VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    validate(Path("Data/processed/swat_collection_v1"))
