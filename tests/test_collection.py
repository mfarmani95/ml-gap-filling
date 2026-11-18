"""The collection builder preserves raw values and defers modelling decisions."""

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def test_builder_exports_one_unsplit_table_and_removes_old_split_outputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    builder = importlib.import_module("build_swat_collection")
    audit = tmp_path / "audit"
    (audit / "cache").mkdir(parents=True)
    source = tmp_path / "SWaT_Dataset_Normal_v1.xlsx"
    source.write_bytes(b"source represented by the locally generated audit cache")
    key = builder.digest(source)[:16] + "-sheet"
    frame = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2015-12-22", periods=2, freq="s"),
            "FIT101": [100.0, 200.0],
            "P101": [1.0, 2.0],
        }
    )
    frame.to_pickle(audit / "cache" / f"{key}.pkl")
    (audit / "audit.json").write_text(
        json.dumps(
            {
                "recordings": [
                    {
                        "file_id": key,
                        "path": str(source),
                        "rows": 2,
                        "core_name_map": {"FIT101": "FIT101", "P101": "P101"},
                    }
                ],
                "byte_identical_files": [],
            }
        )
    )
    monkeypatch.setattr(builder, "AUDIT", audit)
    monkeypatch.setattr(builder, "CANON", ["FIT101", "P101"])
    output = tmp_path / "collection"
    old = output / "training_2015_v1"
    old.mkdir(parents=True)
    np.save(old / "train_window_starts.npy", [0])
    (old / "metadata.json").write_text('{"split_ranges": {}}')
    result = builder.build(output)
    assert result["split_assignment"] is None
    assert result["preprocessing_fitted"] is False
    assert not old.exists()
    assert result["recordings"][0]["recording_status"] == "canonical_normal_recording"
    unified = pd.read_csv(output / "dataset.csv.gz")
    np.testing.assert_array_equal(unified["FIT101"], [100.0, 200.0])
    np.testing.assert_array_equal(unified["row_id"], [0, 1])
    assert unified.recording_id.eq(key).all()
    assert not {"train", "test", "split"} & set(unified.columns)
    assert len(list((output / "recordings").glob("*.npz"))) == 1
