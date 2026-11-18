import numpy as np

from swat_gapfill.relationships import categorical_sensor_eta, eta_squared, lagged_correlation


def test_positive_lag_means_source_precedes_target():
    rng = np.random.default_rng(12)
    source = rng.normal(size=2000)
    target = np.r_[np.nan, np.nan, np.nan, source[:-3]]
    values = np.column_stack([source, target])
    times = np.datetime64("2015-01-01", "ns").astype(np.int64) + np.arange(2000) * 1_000_000_000
    corr, count = lagged_correlation(values, times, 3)
    assert corr[0, 1] > 0.999999
    assert count[0, 1] == 1997
    assert abs(corr[1, 0]) < 0.1


def test_lags_do_not_bridge_recording_gaps():
    rng = np.random.default_rng(4)
    values = rng.normal(size=(20, 2))
    times = np.datetime64("2015-01-01", "ns").astype(np.int64) + np.arange(20) * 1_000_000_000
    times[10:] += 50_000_000_000
    _, count = lagged_correlation(values, times, 3, min_pairs=1)
    np.testing.assert_array_equal(count, np.full((2, 2), 14))


def test_pairwise_missing_and_constant_values():
    x = np.column_stack([np.arange(20.0), 2 * np.arange(20.0), np.ones(20)])
    x[3, 1] = np.nan
    times = np.datetime64("2015-01-01", "ns").astype(np.int64) + np.arange(20) * 1_000_000_000
    corr, count = lagged_correlation(x, times, 0, min_pairs=5)
    assert count[0, 1] == 19
    assert np.isclose(corr[0, 1], 1)
    assert np.isnan(corr[0, 2])


def test_categorical_association_is_invariant_to_state_names():
    x = np.r_[np.zeros(10), np.ones(10)]
    a = np.array(["on"] * 10 + ["off"] * 10)
    b = np.array(["27"] * 10 + ["2"] * 10)
    assert eta_squared(x, a, min_pairs=1) == eta_squared(x, b, min_pairs=1) == 1
    assert np.isnan(eta_squared(x, np.full(20, "constant"), min_pairs=1))


def test_grouped_association_handles_missing_states_and_constant_sensors():
    states = np.array(["a", "a", "b", "b", "", "b"])
    values = np.array(
        [
            [1.0, 8.0, 4.0],
            [1.0, 8.0, 4.0],
            [3.0, np.nan, 4.0],
            [3.0, np.nan, 4.0],
            [999.0, 999.0, 999.0],
            [3.0, np.nan, 4.0],
        ]
    )
    score = categorical_sensor_eta(values, states, min_pairs=1)
    assert np.isclose(score[0], 1)
    assert np.isnan(score[1])  # Only one state has finite sensor observations.
    assert np.isnan(score[2])  # Constant observed sensor.


def test_floating_point_constant_is_unidentifiable_not_a_roundoff_correlation():
    n = 2100
    constant = np.full(n, 0.1)
    values = np.column_stack([np.arange(n, dtype=float), constant])
    times = np.datetime64("2015-01-01", "ns").astype(np.int64) + np.arange(n) * 1_000_000_000
    correlation, _ = lagged_correlation(values, times, 7)
    assert np.isnan(correlation[:, 1]).all()
    states = np.array(["a"] * 1000 + ["b"] * 1100)
    assert np.isnan(eta_squared(constant, states))
    assert np.isnan(categorical_sensor_eta(values, states)[1])
