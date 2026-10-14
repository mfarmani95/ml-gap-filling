import pandas as pd
import pytest

from swat_gapfill.analysis import channel_metadata, contiguous_segments, load_csv, split_by_time


def test_parse_and_normalize(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(
        " Timestamp, FIT101,Normal/Attack\n 28/12/2015 10:00:00 AM,2.0, Normal \nbad,3,Attack\n"
    )
    frame = load_csv(path)
    assert frame.Timestamp.iloc[0] == pd.Timestamp("2015-12-28 10:00:00")
    assert pd.isna(frame.Timestamp.iloc[1])
    assert frame["Normal/Attack"].tolist() == ["normal", "attack"]
    assert "FIT101" in frame


def test_missing_schema_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError, match="Expected"):
        load_csv(path)


def test_continuity_breaks_on_gaps_duplicates_and_invalid():
    ts = pd.to_datetime(
        [
            "2015-01-01 00:00:00",
            "2015-01-01 00:00:01",
            "2015-01-01 00:00:05",
            "2015-01-01 00:00:05",
            None,
        ]
    )
    segments = contiguous_segments(pd.DataFrame({"Timestamp": ts}))
    assert segments.iloc[0] == segments.iloc[1]
    assert segments.iloc[1] != segments.iloc[2]
    assert segments.iloc[2] != segments.iloc[3]
    assert segments.iloc[3] != segments.iloc[4]


def test_pressure_is_sensor_and_pump_is_actuator():
    meta = channel_metadata(["Timestamp", "Normal/Attack", "P101", "PIT501", "UV401"])
    assert meta.set_index("channel").kind.to_dict() == {
        "P101": "actuator",
        "PIT501": "sensor",
        "UV401": "actuator",
    }
    assert meta.stage.tolist() == [1, 5, 4]


def test_time_split_uses_elapsed_time_not_filtered_row_count():
    frame = pd.DataFrame({"Timestamp": pd.to_datetime(["2015-01-01", "2015-01-02", "2015-01-11"])})
    _, a, b = split_by_time(frame)
    assert a == pd.Timestamp("2015-01-08")
    assert b == pd.Timestamp("2015-01-09 12:00:00")


def test_end_to_end_audit_preserves_inputs_and_excludes_duplicate_rows(tmp_path):
    import hashlib
    import json

    import numpy as np

    from swat_gapfill.analysis import audit

    channels = [
        "FIT101",
        "LIT101",
        "MV101",
        "P101",
        "P102",
        "AIT201",
        "AIT202",
        "AIT203",
        "FIT201",
        "MV201",
        "P201",
        "P202",
        "P203",
        "P204",
        "P205",
        "P206",
        "DPIT301",
        "FIT301",
        "LIT301",
        "MV301",
        "MV302",
        "MV303",
        "MV304",
        "P301",
        "P302",
        "AIT401",
        "AIT402",
        "FIT401",
        "LIT401",
        "P401",
        "P402",
        "P403",
        "P404",
        "UV401",
        "AIT501",
        "AIT502",
        "AIT503",
        "AIT504",
        "FIT501",
        "FIT502",
        "FIT503",
        "FIT504",
        "P501",
        "P502",
        "PIT501",
        "PIT502",
        "PIT503",
        "FIT601",
        "P601",
        "P602",
        "P603",
    ]
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(120, len(channels))), columns=channels)
    meta = channel_metadata(channels).set_index("channel")
    for col in channels:
        if meta.loc[col, "kind"] == "actuator":
            frame[col] = np.tile([1, 2], 60)
    frame["P603"] = 1
    frame["Timestamp"] = pd.date_range("2015-12-22", periods=120, freq="s").strftime(
        "%d/%m/%Y %I:%M:%S %p"
    )
    frame["Normal/Attack"] = "Normal"
    source = tmp_path / "data"
    source.mkdir()
    path = source / "normal.csv"
    pd.concat([frame, frame.iloc[:10]]).to_csv(path, index=False)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path / "report"
    audit(source, out)
    result = json.loads((out / "audit.json").read_text())
    assert result["files"]["normal"]["duplicate_rows"] == 10
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    split = json.loads((out / "split_proposal.json").read_text())
    assert split["train_rows"] + split["validation_rows"] + split["test_rows"] == 120
    assert len(list((out / "plots").glob("*.png"))) == 13
    assert (out / "continuous_blocks.csv").exists()
