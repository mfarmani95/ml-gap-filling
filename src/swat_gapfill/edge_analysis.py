"""Gap-filling-oriented relationship measures for candidate graph edges.

All functions expect one continuous, uniformly sampled segment (rows = seconds) and
are meant to be applied to the training period only. None of them establishes causality
or a physical connection; they measure how much one channel informs another.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d


def rank_columns(x):
    """Average ranks per column (ties share the mean rank), for Spearman correlation."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="mergesort")
        sorted_values = x[order, j]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0) + 1]
        stops = np.r_[starts[1:], len(sorted_values)]
        ranks = np.empty(len(sorted_values))
        for a, b in zip(starts, stops):
            ranks[a:b] = (a + b - 1) / 2
        out[order, j] = ranks
    return out


def correlation_matrix(x):
    """Pearson matrix; constant columns give NaN instead of a spurious value."""
    x = np.asarray(x, dtype=float)
    centered = x - x.mean(axis=0)
    norms = np.sqrt(np.sum(centered * centered, axis=0))
    tolerance = 1e-12 * np.maximum(np.abs(x).max(axis=0), 1) * np.sqrt(len(x))
    norms[norms <= tolerance] = np.nan
    unit = centered / norms
    return np.clip(unit.T @ unit, -1, 1)


def slow_fast_split(x, window):
    """Centered moving mean (slow) and residual (fast) per column, with edge reflection."""
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    slow = uniform_filter1d(np.asarray(x, dtype=float), size=window, axis=0, mode="reflect")
    return slow, x - slow


def horizon_increments(x, horizon):
    """x(t+horizon) - x(t); row t of the output corresponds to row t of the input."""
    if horizon < 1 or horizon >= len(x):
        raise ValueError("Invalid horizon")
    x = np.asarray(x, dtype=float)
    return x[horizon:] - x[:-horizon]


def window_means(x, horizon):
    """Mean of x over rows [t, t+horizon); aligned with horizon_increments row t."""
    if horizon < 1 or horizon >= len(x):
        raise ValueError("Invalid horizon")
    x = np.asarray(x, dtype=float)
    cumulative = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
    return (cumulative[horizon:-1] - cumulative[: -horizon - 1]) / horizon


def cross_correlation(a, b):
    """Pearson of every column of a with every column of b (same rows); NaN if constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    na, nb = np.sqrt((a * a).sum(axis=0)), np.sqrt((b * b).sum(axis=0))
    na[na == 0], nb[nb == 0] = np.nan, np.nan
    return np.clip((a / na).T @ (b / nb), -1, 1)


def fixed_lag_corr(a, b, lag, min_pairs=100):
    """Pearson of a(t) with b(t+lag); negative lag means b leads. NaN-aware."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if lag >= 0:
        left, right = a[: len(a) - lag], b[lag:]
    else:
        left, right = a[-lag:], b[: len(b) + lag]
    ok = np.isfinite(left) & np.isfinite(right)
    if ok.sum() < min_pairs:
        return np.nan
    left, right = left[ok] - left[ok].mean(), right[ok] - right[ok].mean()
    denominator = np.sqrt(np.sum(left * left) * np.sum(right * right))
    if denominator <= 1e-12 * max(1.0, np.abs(left).max() * np.abs(right).max()) * len(left):
        return np.nan
    return float(np.clip(np.sum(left * right) / denominator, -1, 1))


def best_symmetric_lag(cube):
    """From dense_lag_correlations output (k, i, j: i(t) vs j(t+k)) pick, per unordered pair,
    the signed lag with largest |r|. Positive lag: i leads j. Returns lag and r matrices
    with lag[i, j] = -lag[j, i]."""
    k, p, _ = cube.shape
    lags = np.zeros((p, p), dtype=int)
    values = np.full((p, p), np.nan)
    for i in range(p):
        for j in range(i + 1, p):
            forward, backward = cube[:, i, j], cube[:, j, i]
            if np.all(np.isnan(forward)) and np.all(np.isnan(backward)):
                continue
            f, g = np.nanargmax(np.abs(forward)), np.nanargmax(np.abs(backward))
            if np.abs(forward[f]) >= np.abs(backward[g]):
                lag, r = int(f), forward[f]
            else:
                lag, r = -int(g), backward[g]
            lags[i, j], lags[j, i] = lag, -lag
            values[i, j] = values[j, i] = r
    return lags, values


def block_stability(a, b, lag, block, min_pairs=1000):
    """Fixed-lag correlation within consecutive blocks: median, min, sign agreement."""
    values = []
    for start in range(0, len(a), block):
        r = fixed_lag_corr(a[start : start + block], b[start : start + block], lag, min_pairs)
        if np.isfinite(r):
            values.append(r)
    values = np.array(values)
    if not len(values):
        return {"blocks": 0, "median": np.nan, "min_abs": np.nan, "sign_agreement": np.nan}
    reference = np.sign(np.median(values))
    return {
        "blocks": len(values),
        "median": float(np.median(values)),
        "min_abs": float(np.min(np.abs(values))),
        "sign_agreement": float(np.mean(np.sign(values) == reference)) if reference else np.nan,
    }


def transitions(states):
    """Rows where a categorical series changes, with from/to codes."""
    states = np.asarray(states)
    rows = np.flatnonzero(states[1:] != states[:-1]) + 1
    return rows, states[rows - 1], states[rows]


def event_response(sensor, event_rows, horizon, baseline=1):
    """Mean sensor change after events: x(r+k) - x(r-baseline) for k = 0..horizon.

    Events whose window leaves the segment are dropped. Returns (mean curve, per-event
    matrix). The caller standardizes by a training-period scale.
    """
    sensor = np.asarray(sensor, dtype=float)
    rows = np.asarray(event_rows)
    rows = rows[(rows - baseline >= 0) & (rows + horizon < len(sensor))]
    if not len(rows):
        return np.full(horizon + 1, np.nan), np.empty((0, horizon + 1))
    windows = sensor[rows[:, None] + np.arange(horizon + 1)] - sensor[rows - baseline][:, None]
    return windows.mean(axis=0), windows


def co_switch_counts(event_rows, other_rows, window):
    """How many events have a switch of another actuator within +/- window rows."""
    other = np.sort(np.asarray(other_rows))
    if not len(other) or not len(event_rows):
        return 0
    rows = np.asarray(event_rows)
    left = np.searchsorted(other, rows - window, side="left")
    right = np.searchsorted(other, rows + window, side="right")
    return int(np.sum(right > left))


def blocked_ridge_importance(y, features, groups, blocks, alpha=1e-3):
    """Leave-one-block-out ridge R^2 and the R^2 lost when each feature group is dropped.

    Features are standardized with training-fold statistics. ``groups`` maps a name to
    column indices. Importance is conditional on all other groups being available, so
    redundant neighbours can each show small importance.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(features, dtype=float)
    blocks = np.asarray(blocks)
    names = list(groups)

    def cv_r2(columns):
        sse = sst = 0.0
        for held in np.unique(blocks):
            train, test = blocks != held, blocks == held
            xt, yt = x[train][:, columns], y[train]
            mean, scale = xt.mean(axis=0), xt.std(axis=0)
            scale[scale == 0] = 1.0
            xt = (xt - mean) / scale
            ym = yt.mean()
            gram = xt.T @ xt + alpha * len(xt) * np.eye(len(columns))
            coef = np.linalg.solve(gram, xt.T @ (yt - ym))
            prediction = ((x[test][:, columns] - mean) / scale) @ coef + ym
            sse += np.sum((y[test] - prediction) ** 2)
            sst += np.sum((y[test] - ym) ** 2)
        return 1 - sse / sst if sst > 0 else np.nan

    all_columns = np.concatenate([np.asarray(groups[n]) for n in names])
    full = cv_r2(all_columns)
    loss = {}
    for name in names:
        rest = [np.asarray(groups[n]) for n in names if n != name]
        kept = np.concatenate(rest) if rest else np.array([], dtype=int)
        # With no features left the prediction is the training mean (R^2 about 0).
        loss[name] = full - cv_r2(kept) if len(kept) else full
    return full, loss


def co_switch_matrix(switch_rows, window):
    """share[a][b]: fraction of a's switches with a switch of b within +/- window rows."""
    names = list(switch_rows)
    share = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j and len(switch_rows[a]):
                share[i, j] = co_switch_counts(switch_rows[a], switch_rows[b], window) / len(
                    switch_rows[a]
                )
    return names, share


def co_switch_groups(switch_rows, window, minimum_share=0.9):
    """Connected components of actuators whose co-switch share is >= minimum_share both ways.

    Returns only groups with two or more members, each sorted, in input order.
    """
    names, share = co_switch_matrix(switch_rows, window)
    linked = np.fmin(share, share.T) >= minimum_share
    parent = list(range(len(names)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, j in zip(*np.nonzero(linked)):
        parent[root(i)] = root(j)
    groups = {}
    for k, name in enumerate(names):
        groups.setdefault(root(k), []).append(name)
    return [members for members in groups.values() if len(members) > 1]
