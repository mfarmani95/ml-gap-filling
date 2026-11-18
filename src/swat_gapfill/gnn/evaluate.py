"""Evaluate any filler on fixed cases: errors on hidden scored sensors only.

Errors are in training-standardized units (value / training std), per scenario and node.
"""

import numpy as np
import pandas as pd
import torch

from swat_gapfill.gnn.masking import baseline_fill, build_inputs, case_mask  # noqa: F401

Z90 = 1.6448536


def window_batch(plant, starts, window, device):
    rows = np.asarray(starts)[:, None] + np.arange(window)[None, :]
    values = torch.from_numpy(plant.values[rows]).to(device)
    present = torch.from_numpy(plant.present[rows]).to(device)
    return values, present


SHAPE_LAG = 10  # seconds; shape metric compares predicted and recorded 10 s changes


class Accumulator:
    def __init__(self, nodes):
        self.nodes = nodes
        self.rows = {}
        self.shape = {}

    def add_shape(self, scenario, hidden, prediction, truth, lag=SHAPE_LAG):
        """Accumulate moments of 10 s changes where both endpoints are hidden targets."""
        both = (hidden[:, lag:] & hidden[:, :-lag]).float()
        dp = (prediction[:, lag:] - prediction[:, :-lag]) * both
        dt = (truth[:, lag:] - truth[:, :-lag]) * both
        stats = [both, dp, dt, dp * dp, dt * dt, dp * dt]
        sums = np.stack([x.sum(dim=(0, 1)).cpu().numpy() for x in stats], axis=1)
        for k in np.flatnonzero(sums[:, 0]):
            key = (scenario, self.nodes[k])
            acc = self.shape.setdefault(key, np.zeros(6))
            acc += sums[k]

    def add(self, scenario, hidden, error, std=None):
        """hidden/error: (B, T, N) on any device; std optional for interval coverage."""
        mask = hidden.float()
        count = mask.sum(dim=(0, 1)).cpu().numpy()
        abs_sum = (error.abs() * mask).sum(dim=(0, 1)).cpu().numpy()
        sq_sum = (error**2 * mask).sum(dim=(0, 1)).cpu().numpy()
        if std is not None:
            covered = ((error.abs() <= Z90 * std).float() * mask).sum(dim=(0, 1)).cpu().numpy()
            width = (2 * Z90 * std * mask).sum(dim=(0, 1)).cpu().numpy()
        else:
            covered = width = np.full_like(count, np.nan)
        for k in np.flatnonzero(count):
            key = (scenario, self.nodes[k])
            acc = self.rows.setdefault(key, np.zeros(5))
            acc += [count[k], abs_sum[k], sq_sum[k], covered[k], width[k]]

    def table(self):
        rows = []
        for (scenario, node), (n, a, s, c, w) in self.rows.items():
            rows.append(
                {
                    "scenario": scenario,
                    "node": node,
                    "count": int(n),
                    "mae": a / n,
                    "rmse": np.sqrt(s / n),
                    "coverage90": c / n,
                    "width90": w / n,
                    "change_corr": self._shape_corr((scenario, node)),
                }
            )
        return pd.DataFrame(rows)

    def _shape_corr(self, key):
        """Correlation of predicted vs recorded 10 s changes (NaN if undefined)."""
        if key not in self.shape:
            return np.nan
        n, sp, st, spp, stt, spt = self.shape[key]
        cov = spt - sp * st / n
        var_p, var_t = spp - sp * sp / n, stt - st * st / n
        if n < 3 or var_p <= 1e-12 * max(spp, 1e-30) or var_t <= 1e-12 * max(stt, 1e-30):
            return np.nan
        return float(cov / np.sqrt(var_p * var_t))


def evaluate(fill, plant, cases, window, device, batch_size=64, offline=True, anchor=False):
    """fill(features, states, values, visible) -> (mean, std or None), all (B, T, N)."""
    scored = torch.from_numpy(plant.scored).to(device)
    actuator = torch.from_numpy(plant.actuator).to(device)
    acc = Accumulator(plant.nodes)
    for scenario, group in cases.groupby("scenario", sort=False):
        group = group.reset_index(drop=True)
        for begin in range(0, len(group), batch_size):
            part = group.iloc[begin : begin + batch_size]
            values, present = window_batch(plant, part.start.to_numpy(), window, device)
            hidden = (
                torch.from_numpy(
                    np.stack(
                        [
                            case_mask(c, window, len(plant.nodes), plant.scored)
                            for c in part.itertuples()
                        ]
                    )
                ).to(device)
                & present
            )
            features, states = build_inputs(
                values, present, hidden, actuator, offline=offline, anchor=anchor
            )
            visible = present & ~hidden
            with torch.no_grad():
                mean, std = fill(features, states, values * visible, visible)
            target = hidden & scored
            acc.add(scenario, target, mean.float() - values, None if std is None else std.float())
            acc.add_shape(scenario, target, mean.float(), values)
    return acc.table()


def summarize(table):
    """Macro average over nodes per scenario, plus the mean over scenarios."""
    columns = ["mae", "rmse", "coverage90", "width90"]
    if "change_corr" in table:
        columns.append("change_corr")
    per = table.groupby("scenario")[columns].mean()
    per.loc["overall"] = per.mean()
    return per


SUM_COLUMNS = ["count", "abs", "sq", "covered", "width", "n2", "sp", "st", "spp", "stt", "spt"]


def evaluate_sums(fill, plant, cases, window, device, batch_size=16, offline=True, anchor=False):
    """Raw error sums per (scenario, block, node) for exact re-aggregation and bootstrap.

    ``cases`` needs a ``block`` column (time block of the case). Columns: count, abs, sq
    (normalized units), covered/width (90% interval), and the six moments of the 10 s
    change correlation (n2, sp, st, spp, stt, spt)."""
    scored = torch.from_numpy(plant.scored).to(device)
    actuator = torch.from_numpy(plant.actuator).to(device)
    acc = Accumulator(plant.nodes)
    for (scenario, block), group in cases.groupby(["scenario", "block"], sort=False):
        group = group.reset_index(drop=True)
        key = f"{scenario}|{block}"
        for begin in range(0, len(group), batch_size):
            part = group.iloc[begin : begin + batch_size]
            values, present = window_batch(plant, part.start.to_numpy(), window, device)
            hidden = (
                torch.from_numpy(
                    np.stack(
                        [
                            case_mask(c, window, len(plant.nodes), plant.scored)
                            for c in part.itertuples()
                        ]
                    )
                ).to(device)
                & present
            )
            features, states = build_inputs(
                values, present, hidden, actuator, offline=offline, anchor=anchor
            )
            visible = present & ~hidden
            with torch.no_grad():
                mean, std = fill(features, states, values * visible, visible)
            target = hidden & scored
            acc.add(key, target, mean.float() - values, None if std is None else std.float())
            acc.add_shape(key, target, mean.float(), values)
    rows = []
    for (key, node), sums in acc.rows.items():
        scenario, block = key.split("|")
        shape = acc.shape.get((key, node), np.zeros(6))
        rows.append([scenario, int(block), node, *sums, *shape])
    return pd.DataFrame(rows, columns=["scenario", "block", "node", *SUM_COLUMNS])
