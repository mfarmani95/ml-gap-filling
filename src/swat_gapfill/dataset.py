"""Leakage-safe preparation helpers for temporal graph imputation."""

import numpy as np


def fit_scaler(values, continuous):
    """Fit continuous channels on the supplied training rows only."""
    values = np.asarray(values, dtype=float)
    mean = np.zeros(values.shape[1])
    scale = np.ones(values.shape[1])
    for j in np.flatnonzero(continuous):
        observed = values[:, j][np.isfinite(values[:, j])]
        if not len(observed):
            raise ValueError(f"No training observations for channel {j}")
        mean[j] = observed.mean()
        scale[j] = observed.std() or 1.0
    return mean, scale


def window_starts(timestamps_ns, start, stop, length=600, stride=60):
    """Windows stay inside one split and strictly consecutive one-second data."""
    if length < 2 or stride < 1:
        raise ValueError("Window length must be >=2 and stride positive")
    times = np.asarray(timestamps_ns)
    breaks = np.r_[0, np.cumsum(np.diff(times) != 1_000_000_000)]
    candidates = np.arange(start, max(start, stop - length + 1), stride, dtype=np.int64)
    return candidates[breaks[candidates + length - 1] == breaks[candidates]]


def mask_gap(values, observed, hidden, mean, scale):
    """Hide truth before encoding; missing input values use zero plus an input mask."""
    observed = np.asarray(observed, dtype=bool)
    hidden = np.asarray(hidden, dtype=bool)
    if values.shape != observed.shape or hidden.shape != observed.shape:
        raise ValueError("Values and masks must have matching shapes")
    if np.any(hidden & ~observed):
        raise ValueError("Artificial targets must have observed ground truth")
    visible = observed & ~hidden
    encoded = (np.asarray(values, dtype=float) - mean) / scale
    return np.where(visible, encoded, 0.0).astype(np.float32), visible
