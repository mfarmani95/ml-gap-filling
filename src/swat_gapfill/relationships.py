"""Descriptive associations for temporal graph design, not causal identification."""

import numpy as np


def lagged_correlation(values, timestamps_ns, lag, min_pairs=1000):
    """Correlate source(t) with target(t+lag seconds), within exact 1 Hz runs."""
    if lag < 0:
        raise ValueError("lag must be nonnegative")
    x = np.asarray(values, dtype=float)
    times = np.asarray(timestamps_ns, dtype=np.int64)
    p = x.shape[1]
    if len(x) <= lag:
        return np.full((p, p), np.nan), np.zeros((p, p), dtype=int)
    valid_time = times >= np.datetime64("2000-01-01", "ns").astype(np.int64)
    boundaries = np.r_[
        0, np.cumsum((np.diff(times) != 1_000_000_000) | ~valid_time[1:] | ~valid_time[:-1])
    ]
    rows = np.arange(len(x) - lag)
    keep = valid_time[rows] & valid_time[rows + lag] & (boundaries[rows] == boundaries[rows + lag])
    left, right = x[rows[keep]], x[rows[keep] + lag]
    # Pairwise finite observations; channel-wise centering reduces cancellation.
    a_ok, b_ok = np.isfinite(left), np.isfinite(right)
    a_count, b_count = a_ok.sum(0), b_ok.sum(0)
    a_mean = np.divide(np.where(a_ok, left, 0).sum(0), a_count, out=np.zeros(p), where=a_count > 0)
    b_mean = np.divide(np.where(b_ok, right, 0).sum(0), b_count, out=np.zeros(p), where=b_count > 0)
    a, b = np.where(a_ok, left - a_mean, 0), np.where(b_ok, right - b_mean, 0)
    am, bm = a_ok.astype(float), b_ok.astype(float)
    count = am.T @ bm
    safe = np.maximum(count, 1)
    sa, sb = a.T @ bm, am.T @ b
    covariance = a.T @ b - sa * sb / safe
    power_a, power_b = (a * a).T @ bm, am.T @ (b * b)
    variance_a = power_a - sa * sa / safe
    variance_b = power_b - sb * sb / safe
    # Roundoff must not turn a constant marginal into a measurable association.
    tolerance = 16 * np.finfo(float).eps
    stable_a = variance_a > tolerance * np.maximum(power_a, sa * sa / safe)
    stable_b = variance_b > tolerance * np.maximum(power_b, sb * sb / safe)
    denominator = np.sqrt(np.maximum(variance_a, 0) * np.maximum(variance_b, 0))
    result = np.divide(
        covariance,
        denominator,
        out=np.full((p, p), np.nan),
        where=stable_a & stable_b & (denominator > 0) & (count >= min_pairs),
    )
    return np.clip(result, -1, 1), count.astype(int)


def eta_squared(sensor, states, min_pairs=1000):
    """Fraction of sensor variance associated with categorical state membership."""
    sensor, states = np.asarray(sensor, dtype=float), np.asarray(states)
    valid = np.isfinite(sensor) & (states != "")
    sensor, states = sensor[valid], states[valid]
    if len(sensor) < min_pairs or len(np.unique(states)) < 2 or np.ptp(sensor) == 0:
        return np.nan
    total = np.square(sensor - sensor.mean()).sum()
    if total == 0:
        return np.nan
    between = sum(
        len(sensor[states == state]) * (sensor[states == state].mean() - sensor.mean()) ** 2
        for state in np.unique(states)
    )
    return float(np.clip(between / total, 0, 1))


def categorical_sensor_eta(values, states, min_pairs=1000):
    """Eta squared for many sensors, sharing one categorical grouping operation."""
    values, states = np.asarray(values, dtype=float), np.asarray(states)
    valid_state = states != ""
    levels, inverse = np.unique(states[valid_state], return_inverse=True)
    output = np.full(values.shape[1], np.nan)
    if len(levels) < 2:
        return output
    subset = values[valid_state]
    for j in range(values.shape[1]):
        finite = np.isfinite(subset[:, j])
        y, group = subset[finite, j], inverse[finite]
        if len(y) < min_pairs or np.ptp(y) == 0:
            continue
        counts = np.bincount(group, minlength=len(levels))
        if np.count_nonzero(counts) < 2:
            continue
        centered = y - y.mean()
        sums = np.bincount(group, weights=centered, minlength=len(levels))
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        total = np.square(centered).sum()
        if total > 0:
            output[j] = np.clip(np.sum(counts * np.square(means)) / total, 0, 1)
    return output
