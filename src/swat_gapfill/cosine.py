"""Cosine of temporal channel vectors, with explicit centering semantics."""

import numpy as np


def cosine_matrix(values, center=False):
    """Columns are channels. Undefined zero-energy vectors produce NaN, not zero.

    Centered cosine is Pearson correlation; it is not independent evidence.
    Finite observations are required so every matrix cell shares the same window.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite time-by-channel matrix with at least two samples")
    vectors = values - values.mean(axis=0) if center else values.copy()
    norms = np.sqrt(np.sum(vectors * vectors, axis=0))
    if center:
        tolerance = 16 * np.finfo(float).eps * np.maximum(np.max(np.abs(values), axis=0), 1)
        norms[np.ptp(values, axis=0) <= tolerance] = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = vectors / norms
    return np.clip(unit.T @ unit, -1, 1)


def cosine_stability(values, block_size=21600, min_block_samples=3600):
    """Centered level cosine in six-hour blocks; retain a substantial partial block."""
    return np.array(
        [
            cosine_matrix(values[start : start + block_size], center=True)
            for start in range(0, len(values), block_size)
            if len(values[start : start + block_size]) >= min_block_samples
        ]
    )
