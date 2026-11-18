"""Chronological split assignment for one continuous recording."""

import json

import numpy as np
import pandas as pd


def load_policy(path):
    with open(path) as handle:
        policy = json.load(handle)
    periods = policy["periods"]
    for before, after in zip(periods[:-1], periods[1:]):
        if pd.Timestamp(before["stop"]) != pd.Timestamp(after["start"]):
            raise ValueError(f"Periods {before['name']} and {after['name']} are not contiguous")
    for period in periods:
        if pd.Timestamp(period["start"]) >= pd.Timestamp(period["stop"]):
            raise ValueError(f"Empty period {period['name']}")
    return policy


def assign_periods(timestamps, periods):
    """Label each timestamp with its period (start inclusive, stop exclusive); '' if outside."""
    times = pd.DatetimeIndex(timestamps)
    labels = np.full(len(times), "", dtype=object)
    for period in periods:
        inside = (times >= pd.Timestamp(period["start"])) & (times < pd.Timestamp(period["stop"]))
        if np.any(labels[inside] != ""):
            raise ValueError(f"Period {period['name']} overlaps another period")
        labels[inside] = period["name"]
    return labels


def period_rows(labels, name):
    """Contiguous [start, stop) row range of one period; raises if fragmented."""
    rows = np.flatnonzero(np.asarray(labels) == name)
    if not len(rows):
        raise ValueError(f"No rows for period {name}")
    if np.any(np.diff(rows) != 1):
        raise ValueError(f"Period {name} is not contiguous in row order")
    return int(rows[0]), int(rows[-1]) + 1


def rebuild_minute_timestamps(timestamps_ns, rows_per_minute=60):
    """Spread rows sharing a truncated minute timestamp over that minute, in row order.

    Valid only after verifying that each minute holds exactly ``rows_per_minute`` rows
    and changes across minute boundaries look like changes within a minute.
    """
    times = np.asarray(timestamps_ns, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(times) != 0) + 1]
    sizes = np.diff(np.r_[starts, len(times)])
    if np.any(sizes != rows_per_minute):
        raise ValueError("Every truncated minute must contain exactly rows_per_minute rows")
    step = 60_000_000_000 // rows_per_minute
    offset = np.tile(np.arange(rows_per_minute, dtype=np.int64) * step, len(starts))
    return times + offset
