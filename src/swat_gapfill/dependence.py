"""Descriptive dependence measures used by the comprehensive SWaT audit."""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def dense_lag_correlations(values, max_lag=300):
    """Exact overlap-normalized Pearson matrices at all nonnegative row lags.

    Input must be finite, from one continuous uniformly sampled recording.
    Output[k,i,j] compares variable i(t) with j(t+k); it has no circular wrap.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Expected a finite continuous two-dimensional recording")
    if not 0 <= max_lag < len(x) - 1:
        raise ValueError("Invalid maximum lag")
    constant = np.ptp(x, axis=0) == 0
    x = x - x.mean(axis=0)
    x[:, constant] = 0
    n, p = x.shape
    size = next_fast_len(2 * n - 1)
    spectra = rfft(x, n=size, axis=0)
    cumulative = np.vstack([np.zeros(p), np.cumsum(x, axis=0)])
    squares = np.vstack([np.zeros(p), np.cumsum(x * x, axis=0)])
    lag = np.arange(max_lag + 1)
    count = n - lag
    left_sum, right_sum = cumulative[n - lag], cumulative[n] - cumulative[lag]
    left_ss, right_ss = squares[n - lag], squares[n] - squares[lag]
    left_var = np.maximum(left_ss - left_sum * left_sum / count[:, None], 0)
    right_var = np.maximum(right_ss - right_sum * right_sum / count[:, None], 0)
    result = np.full((max_lag + 1, p, p), np.nan)
    for i in range(p):
        for j in range(i, p):
            product = irfft(spectra[:, i].conj() * spectra[:, j], n=size)
            for a, b, numerator in [(i, j, product[lag]), (j, i, product[(-lag) % size])]:
                covariance = numerator - left_sum[:, a] * right_sum[:, b] / count
                denominator = np.sqrt(left_var[:, a] * right_var[:, b])
                result[:, a, b] = np.divide(
                    covariance, denominator, out=np.full(len(lag), np.nan), where=denominator > 0
                )
    return np.clip(result, -1, 1)


def normalized_mutual_information(a, b):
    """Empirical MI / sqrt(H(a)*H(b)) for nonnegative integer category codes."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if len(a) != len(b) or not len(a) or np.any(a < 0) or np.any(b < 0):
        raise ValueError("Expected equal-length nonnegative integer codes")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    nb = int(b.max()) + 1
    joint = np.bincount(a * nb + b, minlength=(int(a.max()) + 1) * nb).reshape(-1, nb)
    joint = joint / len(a)
    pa, pb = joint.sum(axis=1), joint.sum(axis=0)
    ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
    hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
    if ha <= 0 or hb <= 0:
        return np.nan
    expected = pa[:, None] * pb[None, :]
    positive = joint > 0
    information = np.sum(joint[positive] * np.log(joint[positive] / expected[positive]))
    return float(np.clip(information / np.sqrt(ha * hb), 0, 1))


def cramers_v(a, b):
    """Nominal association without continuity correction or a significance claim."""
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    na, nb = int(a.max()) + 1, int(b.max()) + 1
    if min(na, nb) < 2:
        return np.nan
    counts = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb)
    expected = counts.sum(axis=1)[:, None] * counts.sum(axis=0)[None, :] / len(a)
    chi2 = np.sum(np.square(counts - expected) / expected)
    return float(np.sqrt(chi2 / len(a) / min(na - 1, nb - 1)))


def regularized_partial_correlation(values, shrinkage=0.05):
    """Precision-matrix partial association; shrinkage is a sensitivity parameter."""
    if not 0 < shrinkage <= 1:
        raise ValueError("Shrinkage must be in (0,1]")
    correlation = np.corrcoef(values, rowvar=False)
    precision = np.linalg.inv(
        (1 - shrinkage) * correlation + shrinkage * np.eye(correlation.shape[0])
    )
    partial = -precision / np.sqrt(np.outer(precision.diagonal(), precision.diagonal()))
    np.fill_diagonal(partial, 1)
    return partial
