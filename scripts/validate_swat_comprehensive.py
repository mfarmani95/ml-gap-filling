"""Check comprehensive EDA outputs against direct calculations and source invariants."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/swat/relationships/comprehensive")
BASE = OUT.parent


def main():
    meta = json.loads((OUT / "provenance.json").read_text())
    cache = Path("reports/manual_data/swat_full/cache") / f"{meta['reference_file_id']}.pkl"
    frame = pd.read_pickle(cache)
    sensors, core = meta["sensors"], meta["channels"]
    values = frame[sensors].to_numpy()
    assert len(frame) == 495000 and len(core) == 51
    assert frame[core].notna().all().all()
    assert (frame.Timestamp.diff().dt.total_seconds().iloc[1:] == 1).all()
    profiles = pd.read_csv(OUT / "variable_profiles.csv")
    assert len(profiles) == 51 and profiles.channel.nunique() == 51
    assert profiles.constant.sum() == 11
    pairs = pd.read_csv(OUT / "all_1275_pair_catalogue.csv")
    assert len(pairs) == 1275
    assert len({frozenset([r.source, r.target]) for r in pairs.itertuples()}) == 1275
    assert pairs.identifiable_in_reference.sum() == 780
    assert pairs.pair_type.value_counts().to_dict() == {
        "actuator_sensor": 650,
        "actuator_actuator": 325,
        "sensor_sensor": 300,
    }
    evidence = pd.read_csv("configs/connection_evidence.csv")
    assert pairs.physical_catalogue_rows.sum() == len(evidence)
    evidence_keys = {frozenset([r.source_channel, r.target_channel]) for r in evidence.itertuples()}
    assert evidence_keys == {
        frozenset([r.source, r.target])
        for r in pairs[pairs.physical_catalogue_rows > 0].itertuples()
    }
    info = pd.read_csv(OUT / "nonlinear_information_all_pairs.csv")
    assert info.nmi.notna().sum() == 780
    assert info.nmi.dropna().between(0, 1).all()
    assert info.loc[~pairs.identifiable_in_reference.to_numpy(), "nmi"].isna().all()
    old_lag = pd.read_csv(BASE / "2015_lag_correlations.csv")
    largest_error = 0
    rng = np.random.default_rng(42)
    for metric, array in [("level", values), ("difference", np.diff(values, axis=0))]:
        with np.load(OUT / f"dense_lag_{metric}.npz") as data:
            cube = data["correlations"]
            assert cube.shape == (301, 25, 25)
            assert np.isfinite(cube).all() and np.abs(cube).max() <= 1
            np.testing.assert_allclose(cube[0], cube[0].T, atol=1e-10)
            for row in old_lag[old_lag.metric == metric].itertuples():
                error = abs(
                    cube[row.lag_seconds, sensors.index(row.source), sensors.index(row.target)]
                    - row.r
                )
                largest_error = max(largest_error, error)
                assert error < 1e-8
            for _ in range(12):
                i, j = rng.choice(25, size=2, replace=False)
                lag = int(rng.integers(0, 301))
                direct = np.corrcoef(array[: len(array) - lag, i], array[lag:, j])[0, 1]
                np.testing.assert_allclose(cube[lag, i, j], direct, atol=1e-8)
    dwell = pd.read_csv(OUT / "actuator_dwell_runs.csv")
    assert (dwell.groupby("channel").duration_seconds.sum() == len(frame)).all()
    transitions = pd.read_csv(OUT / "actuator_transitions.csv")
    assert len(transitions) == int(profiles.transitions.sum())
    for r in transitions.itertuples():
        assert frame[r.actuator].iloc[r.row - 1] == r.from_code
        assert frame[r.actuator].iloc[r.row] == r.to_code
    events = pd.read_csv(OUT / "transition_events.csv")
    assert events.row.ge(60).all() and (events.row + 120 < len(frame)).all()
    if "used_in_summary" in events:
        retained = (
            events[events.used_in_summary].groupby(["actuator", "from_code", "to_code"]).size()
        )
        effects = pd.read_csv(OUT / "transition_response_summary.csv")
        for r in effects.itertuples():
            assert retained.loc[r.actuator, r.from_code, r.to_code] == r.events_used
    for name in [
        "actuator_adjusted_correlation",
        "winsorized_correlation",
        "partial_correlation_0.01",
        "partial_correlation_0.05",
        "partial_correlation_0.1",
    ]:
        matrix = pd.read_csv(OUT / f"{name}.csv", index_col=0).to_numpy()
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-8)
        assert np.abs(matrix).max() <= 1 + 1e-8
    assert len(list((OUT / "variables").glob("*.md"))) == 51
    assert len(list((OUT / "variables").glob("*.png"))) == 51
    assert (OUT / "VARIABLE_PROFILES.pdf").stat().st_size > 10000
    pdf_pages = len(re.findall(rb"/Type\s*/Page\b", (OUT / "VARIABLE_PROFILES.pdf").read_bytes()))
    assert pdf_pages == 51
    sensitivity = pd.read_csv(OUT / "information_bin_stride_sensitivity.csv")
    assert len(sensitivity) == 60 * 9
    assert sensitivity.nmi.between(0, 1).all()
    for metric, array in [
        ("minute_mean_level", values.reshape(-1, 60, 25).mean(axis=1)),
        ("minute_mean_change", np.diff(values.reshape(-1, 60, 25).mean(axis=1), axis=0)),
    ]:
        with np.load(OUT / f"{metric}_lags.npz") as data:
            cube = data["correlations"]
            assert cube.shape == (61, 25, 25)
            for lag in [0, 1, 60]:
                direct = np.corrcoef(array[: len(array) - lag, 0], array[lag:, 1])[0, 1]
                np.testing.assert_allclose(cube[lag, 0, 1], direct, atol=1e-8)
    assert (OUT / "relationship_explorer.html").stat().st_size > 10000
    assert (OUT / "COMPREHENSIVE.md").exists()
    collection = json.loads(Path("Data/processed/swat_collection_v1/manifest.json").read_text())
    assert collection["split_assignment"] is None
    results = {
        "status": "passed",
        "reference_rows": len(frame),
        "variables": 51,
        "unordered_pairs": len(pairs),
        "nonconstant_identifiable_pairs": 780,
        "undefined_constant_channel_pairs": 495,
        "dense_lags": "0–300 seconds inclusive, every second",
        "dense_grid_agreement_with_previous_direct_method_max_abs_error": largest_error,
        "variable_dossiers": 51,
        "variable_figures": 51,
        "printable_profile_pages": pdf_pages,
        "information_sensitivity_settings": 9,
        "information_sensitivity_pairs": 60,
        "split_assignment": None,
        "checks": [
            "source timing and missingness",
            "pair uniqueness",
            "constant-channel treatment",
            "dense lags against prior direct-grid results and random direct correlations",
            "state runs and transitions",
            "retained event counts",
            "matrix symmetry and ranges",
            "report artifact completeness",
            "collection remains unsplit",
        ],
    }
    (OUT / "VALIDATION.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
