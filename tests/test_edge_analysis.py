import numpy as np
import pandas as pd
import pytest

from swat_gapfill.dependence import dense_lag_correlations
from swat_gapfill.edge_analysis import (
    best_symmetric_lag,
    block_stability,
    blocked_ridge_importance,
    co_switch_counts,
    correlation_matrix,
    event_response,
    fixed_lag_corr,
    horizon_increments,
    rank_columns,
    slow_fast_split,
    transitions,
)
from swat_gapfill.split import assign_periods, period_rows, rebuild_minute_timestamps


def test_rank_columns_matches_pandas_average_ranks():
    x = np.array([[3.0, 1.0], [1.0, 1.0], [3.0, 2.0], [2.0, 0.0]])
    expected = pd.DataFrame(x).rank(method="average").to_numpy() - 1
    np.testing.assert_allclose(rank_columns(x), expected)


def test_correlation_matrix_constant_column_is_nan():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=200), rng.normal(size=200), np.full(200, 5.0)])
    c = correlation_matrix(x)
    np.testing.assert_allclose(c[:2, :2], np.corrcoef(x[:, :2], rowvar=False), atol=1e-12)
    assert np.isnan(c[2, 0]) and np.isnan(c[0, 2])


def test_slow_fast_separates_shared_drift_from_fast_coupling():
    rng = np.random.default_rng(1)
    t = np.arange(20000)
    drift = np.sin(t / 3000)
    a = drift + 0.1 * rng.normal(size=t.size)
    b = drift + 0.1 * rng.normal(size=t.size)  # only shared drift
    slow, fast = slow_fast_split(np.column_stack([a, b]), 301)
    assert np.corrcoef(slow.T)[0, 1] > 0.95
    assert abs(np.corrcoef(fast.T)[0, 1]) < 0.05


def test_horizon_increment_lag_recovered():
    rng = np.random.default_rng(2)
    driver = np.cumsum(rng.normal(size=6000))
    follower = np.r_[np.zeros(7), driver[:-7]] + 0.2 * rng.normal(size=6000)
    inc = horizon_increments(np.column_stack([driver, follower]), 10)
    lags, values = best_symmetric_lag(dense_lag_correlations(inc, 20))
    assert lags[0, 1] == 7 and lags[1, 0] == -7
    assert values[0, 1] > 0.9
    assert fixed_lag_corr(inc[:, 0], inc[:, 1], 7) == pytest.approx(values[0, 1], abs=1e-6)
    assert fixed_lag_corr(inc[:, 1], inc[:, 0], -7) == pytest.approx(values[0, 1], abs=1e-6)


def test_block_stability_reports_sign_agreement():
    rng = np.random.default_rng(3)
    a = rng.normal(size=4000)
    b = np.r_[a[:3000], -a[3000:]] + 0.1 * rng.normal(size=4000)
    result = block_stability(a, b, 0, 1000, min_pairs=100)
    assert result["blocks"] == 4
    assert result["sign_agreement"] == pytest.approx(0.75)


def test_event_response_and_transitions():
    states = np.array([1, 1, 2, 2, 2, 1, 1, 1, 1, 1])
    rows, before, after = transitions(states)
    np.testing.assert_array_equal(rows, [2, 5])
    np.testing.assert_array_equal(before, [1, 2])
    np.testing.assert_array_equal(after, [2, 1])
    sensor = np.arange(10, dtype=float)
    mean, windows = event_response(sensor, rows, horizon=3)
    np.testing.assert_allclose(mean, [1, 2, 3, 4])
    assert windows.shape == (2, 4)
    mean, windows = event_response(sensor, [8], horizon=3)  # leaves the segment
    assert windows.shape == (0, 4) and np.isnan(mean).all()


def test_co_switch_counts():
    assert co_switch_counts([10, 50, 100], [12, 200], window=5) == 1
    assert co_switch_counts([10], [], window=5) == 0


def test_blocked_ridge_importance_finds_informative_group():
    rng = np.random.default_rng(4)
    n = 6000
    useful, noise = rng.normal(size=n), rng.normal(size=n)
    y = 2 * useful + 0.1 * rng.normal(size=n)
    features = np.column_stack([useful, noise])
    blocks = np.repeat(np.arange(6), n // 6)
    full, loss = blocked_ridge_importance(y, features, {"useful": [0], "noise": [1]}, blocks)
    assert full > 0.99
    assert loss["useful"] > 0.9 and abs(loss["noise"]) < 0.01


def test_split_periods_contiguous_and_exclusive():
    times = pd.date_range("2015-12-22 16:30", periods=10, freq="s")
    periods = [
        {"name": "a", "start": "2015-12-22 16:30:00", "stop": "2015-12-22 16:30:04"},
        {"name": "b", "start": "2015-12-22 16:30:04", "stop": "2015-12-22 16:30:10"},
    ]
    labels = assign_periods(times, periods)
    assert period_rows(labels, "a") == (0, 4)
    assert period_rows(labels, "b") == (4, 10)


def test_rebuild_minute_timestamps():
    base = np.array([0, 0, 0, 60, 60, 60], dtype=np.int64) * 1_000_000_000
    rebuilt = rebuild_minute_timestamps(base, rows_per_minute=3)
    np.testing.assert_array_equal(np.diff(rebuilt), [20e9] * 5)
    with pytest.raises(ValueError):
        rebuild_minute_timestamps(base[:-1], rows_per_minute=3)


def test_window_means_align_with_increments():
    from swat_gapfill.edge_analysis import window_means

    x = np.arange(10, dtype=float)[:, None]
    means = window_means(x, 3)
    assert means.shape == horizon_increments(x, 3).shape
    np.testing.assert_allclose(means[:, 0], [1, 2, 3, 4, 5, 6, 7])


def test_storage_relation_seen_by_integral_not_increment():
    from swat_gapfill.edge_analysis import cross_correlation, window_means

    rng = np.random.default_rng(5)
    flow = np.repeat(rng.choice([-1.0, 1.0], size=200), 50)  # net inflow, piecewise constant
    level = np.cumsum(flow)
    x = np.column_stack([level, flow])
    inc, mean = horizon_increments(x, 20), window_means(x, 20)
    assert cross_correlation(inc, mean)[0, 1] > 0.99
    assert abs(np.corrcoef(inc[:, 0], inc[:, 1])[0, 1]) < 0.5


def test_blocked_ridge_single_group():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(600, 1))
    full, loss = blocked_ridge_importance(x[:, 0], x, {"only": [0]}, np.repeat(np.arange(3), 200))
    assert full > 0.99 and loss["only"] == pytest.approx(full)


def test_co_switch_groups_requires_both_directions():
    from swat_gapfill.edge_analysis import co_switch_groups

    switches = {
        "a": np.array([100, 200, 300]),
        "b": np.array([101, 201, 301]),  # always with a
        "c": np.array([102, 500, 600, 700, 800, 900]),  # a always near c, c rarely near a
        "d": np.array([5000]),
    }
    assert co_switch_groups(switches, window=5) == [["a", "b"]]
