import json

import numpy as np
import pandas as pd
import pytest

from swat_gapfill.prepare import partition, prepare


def example():
    return pd.DataFrame(
        {
            "Timestamp": pd.date_range("2015-12-28 09:59:50", periods=20, freq="s"),
            "FIT101": np.arange(20, dtype=float),
            "LIT101": np.arange(20, dtype=float) + 500,
            "P101": [np.nan] * 10 + [2.0] * 10,
            "Normal/Attack": "normal",
        }
    )


def test_exact_dedup_sort_and_period_boundary():
    frame = example()
    source = pd.concat([frame.iloc[10:], frame.iloc[:10], frame.iloc[:5]])
    clean, periods = partition(source, pd.Timestamp("2015-12-28 10:00:00"))
    assert len(clean) == 20
    assert clean.Timestamp.is_monotonic_increasing
    assert not clean.Timestamp.duplicated().any()
    assert len(periods["normal_period"]) == 10
    assert periods["normal_period"].Timestamp.max() < pd.Timestamp("2015-12-28 10:00:00")
    assert periods["attack_period_normal_labels"].Timestamp.min() == pd.Timestamp(
        "2015-12-28 10:00:00"
    )


def test_identical_values_at_different_times_are_preserved():
    frame = example()
    frame["FIT101"] = 1
    clean, _ = partition(frame, pd.Timestamp("2015-12-28 10:00:00"))
    assert len(clean) == 20


def test_conflicting_timestamp_rejected():
    frame = example()
    conflict = frame.iloc[[0]].copy()
    conflict["FIT101"] = 999
    with pytest.raises(ValueError, match="Conflicting"):
        partition(pd.concat([frame, conflict]), pd.Timestamp("2015-12-28 10:00:00"))


def test_invalid_timestamp_and_attack_labels_rejected():
    frame = example()
    frame.loc[0, "Timestamp"] = pd.NaT
    with pytest.raises(ValueError, match="Invalid timestamps"):
        partition(frame, pd.Timestamp("2015-12-28 10:00:00"))
    frame = example()
    frame.loc[0, "Normal/Attack"] = "attack"
    with pytest.raises(ValueError, match="normal-labeled"):
        partition(frame, pd.Timestamp("2015-12-28 10:00:00"))


def test_preparation_exports_and_keeps_unknown_values(tmp_path):
    frame = example()
    frame.Timestamp = frame.Timestamp.dt.strftime("%d/%m/%Y %I:%M:%S %p")
    path = tmp_path / "normal.csv"
    pd.concat([frame, frame.iloc[:5]]).to_csv(path, index=False)
    original = path.read_bytes()
    output, report = tmp_path / "processed", tmp_path / "reports"
    prepare(path, output, report, "2015-12-28 10:00:00")
    assert path.read_bytes() == original
    manifest = pd.read_csv(output / "normal_period_split_manifest.csv")
    assert len(manifest) == 10
    assert manifest.Timestamp.is_unique
    assert set(manifest.split) == {"train", "validation", "test"}
    normal = pd.read_csv(output / "normal_period.csv")
    assert normal.P101.isna().all()
    summary = json.loads((report / "preparation.json").read_text())
    assert summary["removed_exact_duplicates"] == 5
    assert summary["periods"]["normal_period"]["unavailable_channels"] == ["P101"]
    assert summary["normal_period_split"]["variable_actuator_context_from_training"] == []
    assert (report / "period_availability.png").exists()
