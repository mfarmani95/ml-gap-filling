"""Audit measures for candidate edges: search-inflation nulls and causal gap usefulness.

Both work on one continuous training segment (rows = seconds, standardized sensors).

1. ``shift_null_*``: the edge strengths of the v3 analysis take the maximum |r| over lags,
   horizons and measure forms, on strongly autocorrelated series. A circular shift of the
   source by hours keeps each series' autocorrelation but breaks any real alignment; the
   same maximum computed on shifted copies gives a pair-specific null for that search.
2. ``gap_design`` / ``fold_gain``: does a candidate source actually help reconstruct a
   hidden target *causally* during a gap, beyond the target's own pre-gap state? A small
   linear model per target is fitted on training folds and scored on a held-out
   contiguous fold (leave-one-block-out, gaps never straddle a block boundary).
"""

import numpy as np

# ---------------------------------------------------------------- search-inflation nulls


def _standardize(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else None


def lag_corr_fft(a, b, max_lag):
    """r(k) = corr(a(t), b(t+k)) for k in [-max_lag, max_lag], via FFT (global moments).

    Uses whole-series means and stds (a fast approximation of per-overlap Pearson that is
    applied identically to observed and null series)."""
    a, b = _standardize(a), _standardize(b)
    if a is None or b is None:
        return np.full(2 * max_lag + 1, np.nan)
    n = len(a)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    fa, fb = np.fft.rfft(a, size), np.fft.rfft(b, size)
    full = np.fft.irfft(np.conj(fa) * fb, size)  # full[k] = sum_t a(t) b(t+k)
    lags = np.arange(-max_lag, max_lag + 1)
    counts = n - np.abs(lags)
    return full[lags % size] / counts


def max_lag_strength(a, b, horizons, max_lag):
    """Largest |r| over horizons and lags of G-second increments (the v3 dynamic measure)."""
    best = 0.0
    for g in horizons:
        r = lag_corr_fft(a[g:] - a[:-g], b[g:] - b[:-g], max_lag)
        if np.isfinite(r).any():
            best = max(best, float(np.nanmax(np.abs(r))))
    return best


def storage_strength(a, b, horizons):
    """Largest |r| over horizons and both directions of change(x) vs window-mean(y)."""
    best = 0.0
    for g in horizons:
        ca = np.cumsum(np.r_[0, a])
        cb = np.cumsum(np.r_[0, b])
        mean_a = (ca[g:-1] - ca[: -g - 1]) / g
        mean_b = (cb[g:-1] - cb[: -g - 1]) / g
        da, db = a[g:] - a[:-g], b[g:] - b[:-g]
        for x, y in ((da, mean_b), (db, mean_a)):
            sx, sy = x.std(), y.std()
            if sx > 0 and sy > 0:
                r = np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)
                best = max(best, abs(float(r)))
    return best


def eta_squared(sensor, states):
    """Share of sensor variance explained by the categorical state (NaN if one state)."""
    codes = np.unique(states)
    if len(codes) < 2:
        return np.nan
    total = np.var(sensor) * len(sensor)
    if total <= 0:
        return np.nan
    between = sum(
        (states == c).sum() * (sensor[states == c].mean() - sensor.mean()) ** 2 for c in codes
    )
    return float(between / total)


def circular_shifts(n, count, min_shift, rng):
    return rng.integers(min_shift, n - min_shift, size=count)


# ------------------------------------------------------------- causal gap usefulness

PRE_SLOPE = 60  # seconds used for the target's own pre-gap slope


def gap_starts(n_rows, blocks, gap, step, margin=PRE_SLOPE + 1):
    """First hidden row of each gap; each gap and its pre-gap context stay in one block."""
    starts = np.arange(margin, n_rows - gap, step)
    keep = blocks[starts - margin] == blocks[starts + gap - 1]
    return starts[keep]


def gap_design(series, kind, starts, gap, horizon_step):
    """Causal features of one channel for every (gap start, horizon) sample.

    For each gap starting at row t0 (first hidden second) and horizon h = 1..gap (sampled
    every ``horizon_step`` s), the prediction time is t = t0 + h - 1. Only rows <= t are used.

    Returns dict with the target change ``y`` = x(t) - x(t0-1), the self features
    (h/G, pre-gap slope * h/G), and source features: sensor -> [x(t)-x(t0-1),
    sum_{t0..t} x / G]; actuator -> [u(t)-u(t0-1), sum_{t0..t} u / G] with u = state==2.
    """
    h = np.arange(horizon_step, gap + 1, horizon_step)
    t = starts[:, None] + h[None, :] - 1
    before = starts[:, None] - 1
    x = series.astype(float) if kind == "sensor" else (series == 2).astype(float)
    csum = np.r_[0.0, np.cumsum(x)]
    change = x[t] - x[before]
    integral = (csum[t + 1] - csum[before + 1]) / gap
    out = {
        "change": change.ravel(),
        "integral": integral.ravel(),
        "h": np.broadcast_to(h[None, :] / gap, t.shape).ravel(),
    }
    if kind == "sensor":
        slope = (x[starts - 1] - x[starts - 1 - PRE_SLOPE]) / PRE_SLOPE
        out["slope_h"] = (slope[:, None] * h[None, :]).ravel()
    return out


def ridge_fit(x, y, alpha):
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    scale = xc.std(axis=0)
    scale[scale == 0] = 1
    xs = xc / scale
    gram = xs.T @ xs + alpha * len(xs) * np.eye(xs.shape[1])
    beta = np.linalg.solve(gram, xs.T @ (y - ym))
    return beta / scale, ym - (xm / scale) @ beta


def fold_sse(x, y, fold, alpha=1e-4):
    """Leave-one-fold-out squared error per held-out fold (fold id per sample)."""
    sse, count = {}, {}
    for f in np.unique(fold):
        test = fold == f
        beta, b0 = ridge_fit(x[~test], y[~test], alpha)
        err = y[test] - (x[test] @ beta + b0)
        sse[f], count[f] = float(err @ err), int(test.sum())
    return sse, count


def gain_summary(sse_model, sse_self):
    """Pooled and per-fold relative MSE reduction vs the self model (1 = perfect)."""
    folds = sorted(sse_self)
    per = np.array([1 - sse_model[f] / sse_self[f] for f in folds])
    pooled = 1 - sum(sse_model.values()) / sum(sse_self.values())
    return float(pooled), float(per.min()), float(np.median(per))
