import numpy as np
import pytest

from swat_gapfill.dataset import fit_scaler, mask_gap, window_starts


def test_scaler_uses_supplied_training_rows_and_keeps_categories_unscaled():
    values = np.array([[1, 1, 4], [3, 2, 4], [1000, 9, 100]])
    mean, scale = fit_scaler(values[:2], np.array([True, False, True]))
    np.testing.assert_array_equal(mean, [2, 0, 4])
    np.testing.assert_array_equal(scale, [1, 1, 1])


def test_windows_cannot_cross_split_or_timestamp_discontinuity():
    times = np.arange(20, dtype=np.int64) * 1_000_000_000
    times[7:] += 1_000_000_000
    starts = window_starts(times, 2, 15, length=4, stride=1)
    np.testing.assert_array_equal(starts, [2, 3, 7, 8, 9, 10, 11])
    assert np.all(starts + 4 <= 15)


def test_hidden_truth_cannot_leak_through_encoded_input():
    observed = np.ones((3, 2), dtype=bool)
    hidden = np.zeros_like(observed)
    hidden[1, 0] = True
    first = np.array([[1.0, 2.0], [5.0, 4.0], [6.0, 7.0]])
    second = first.copy()
    second[1, 0] = 999999
    a, visible = mask_gap(first, observed, hidden, np.zeros(2), np.ones(2))
    b, _ = mask_gap(second, observed, hidden, np.zeros(2), np.ones(2))
    np.testing.assert_array_equal(a, b)
    assert not visible[1, 0]
    assert a[1, 0] == 0


def test_naturally_missing_values_cannot_be_scored_as_artificial_truth():
    with pytest.raises(ValueError, match="ground truth"):
        mask_gap(np.array([[np.nan]]), np.array([[False]]), np.array([[True]]), 0, 1)
