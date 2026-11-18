import numpy as np
import pytest
from scipy.stats.contingency import association

from swat_gapfill.dependence import (
    cramers_v,
    dense_lag_correlations,
    normalized_mutual_information,
    regularized_partial_correlation,
)


def test_fft_lags_match_direct_correlations_in_both_directions():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 3))
    x[:, 1] = np.r_[rng.normal(size=7), x[:-7, 0]]
    x[:, 2] += 50000
    result = dense_lag_correlations(x, 25)
    for lag in [0, 1, 7, 25]:
        for i in range(3):
            for j in range(3):
                expected = np.corrcoef(x[: len(x) - lag, i], x[lag:, j])[0, 1]
                assert np.isclose(result[lag, i, j], expected, atol=1e-10)
    assert result[7, 0, 1] > 0.99999
    assert abs(result[7, 1, 0]) < 0.2


def test_fft_constants_and_missing_values():
    x = np.column_stack([np.arange(30.0), np.full(30, 0.1)])
    assert np.isnan(dense_lag_correlations(x, 5)[:, 0, 1]).all()
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        dense_lag_correlations(x, 5)


def test_information_detects_nonlinear_relation_and_ignores_category_names():
    a = np.tile(np.arange(9), 100)
    b = np.abs(a - 4)
    assert normalized_mutual_information(a, b) > 0.8
    assert np.isclose(normalized_mutual_information(a, b), normalized_mutual_information(8 - a, b))
    assert np.isclose(normalized_mutual_information(a, a), 1)
    assert np.isnan(normalized_mutual_information(a, np.zeros_like(a)))


def test_nominal_association_agrees_with_scipy():
    counts = np.array([[10, 20, 5], [30, 4, 12]])
    pairs = [(i, j) for i in range(2) for j in range(3) for _ in range(counts[i, j])]
    a, b = np.array(pairs).T
    assert np.isclose(cramers_v(a, b), association(counts, method="cramer", correction=False))
    assert np.isnan(cramers_v(a, np.zeros_like(a)))


def test_partial_association_reduces_a_shared_driver_relationship():
    rng = np.random.default_rng(5)
    common = rng.normal(size=5000)
    x = np.column_stack(
        [common + rng.normal(size=5000) * 0.2, common + rng.normal(size=5000) * 0.2, common]
    )
    partial = regularized_partial_correlation(x, 0.01)
    assert abs(partial[0, 1]) < np.corrcoef(x, rowvar=False)[0, 1] / 2


def test_information_is_undefined_for_constant_marginals_in_both_positions():
    constant = np.zeros(49500, dtype=int)
    varying = np.arange(49500) % 13
    assert np.isnan(normalized_mutual_information(constant, varying))
    assert np.isnan(normalized_mutual_information(varying, constant))
