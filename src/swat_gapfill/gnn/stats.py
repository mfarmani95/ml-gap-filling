"""Metrics from raw error sums, the proposal's primary endpoint, and block bootstrap.

Sums come from ``evaluate.evaluate_sums`` (per scenario, time block and node). Errors are
in training-std units, so RMSE here is the normalized RMSE (nRMSE) of the proposal.
"""

import numpy as np
import pandas as pd

LONG = ("block300", "block900", "stage300", "stage900")
LEVEL_FLOW_PREFIX = ("LIT", "FIT")


def cell_metrics(sums, scale=None):
    """Per (scenario, node): nRMSE, nMAE, coverage, width, change_corr (+ RMSE in units)."""
    g = sums.groupby(["scenario", "node"]).sum(numeric_only=True, min_count=1).drop(columns="block")
    out = pd.DataFrame(index=g.index)
    out["count"] = g["count"]
    out["nrmse"] = np.sqrt(g.sq / g["count"])
    out["nmae"] = g["abs"] / g["count"]
    out["coverage90"] = g.covered / g["count"]
    out["width90"] = g.width / g["count"]
    cov = g.spt - g.sp * g.st / g.n2.where(g.n2 > 0)
    var_p = g.spp - g.sp**2 / g.n2.where(g.n2 > 0)
    var_t = g.stt - g.st**2 / g.n2.where(g.n2 > 0)
    ok = (g.n2 >= 3) & (var_p > 1e-12 * g.spp.clip(lower=1e-30)) & (var_t > 1e-12)
    out["change_corr"] = (cov / np.sqrt(var_p * var_t)).where(ok)
    if scale is not None:
        out["rmse_units"] = out.nrmse * out.index.get_level_values("node").map(scale)
    return out.reset_index()


def level_flow(nodes):
    return [n for n in nodes if n.startswith(LEVEL_FLOW_PREFIX)]


def endpoint(sums, nodes=None, scenarios=LONG, metric="nrmse"):
    """Macro mean over (scenario, node) cells of nRMSE (or nMAE) on the chosen subset."""
    part = sums[sums.scenario.isin(scenarios)]
    if nodes is not None:
        part = part[part.node.isin(nodes)]
    g = part.groupby(["scenario", "node"])[["count", "abs", "sq"]].sum()
    g = g[g["count"] > 0]
    values = np.sqrt(g.sq / g["count"]) if metric == "nrmse" else g["abs"] / g["count"]
    return float(values.mean())


def _cube(sums, nodes, scenarios):
    """(blocks, cells, 3) array of count/abs/sq for fast resampling."""
    part = sums[sums.scenario.isin(scenarios)]
    if nodes is not None:
        part = part[part.node.isin(nodes)]
    part = part.assign(cell=part.scenario + "|" + part.node)
    blocks = np.sort(part.block.unique())
    cells = np.sort(part.cell.unique())
    cube = np.zeros((len(blocks), len(cells), 3))
    bi = np.searchsorted(blocks, part.block.to_numpy())
    ci = np.searchsorted(cells, part.cell.to_numpy())
    np.add.at(cube, (bi, ci), part[["count", "abs", "sq"]].to_numpy())
    return blocks, cells, cube


def _metric(cube_sum, metric):
    count = cube_sum[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.sqrt(cube_sum[..., 2] / count) if metric == "nrmse" else cube_sum[..., 1] / count
    return np.nanmean(v, axis=-1)


def paired_block_bootstrap(
    sums_a, sums_b, nodes=None, scenarios=LONG, metric="nrmse", draws=2000, seed=0
):
    """Endpoint of A, of B, and B - A with a 95% interval from resampling time blocks
    (the same resampled blocks for both models). Negative difference = B better."""
    ba, ca, cube_a = _cube(sums_a, nodes, scenarios)
    bb, cb, cube_b = _cube(sums_b, nodes, scenarios)
    if not (np.array_equal(ba, bb) and np.array_equal(ca, cb)):
        raise ValueError("Both models must be scored on the same blocks and cells")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ba), size=(draws, len(ba)))
    count = np.zeros((draws, len(ba)))
    np.add.at(count, (np.arange(draws)[:, None], pick), 1)
    a = _metric(np.einsum("db,bcs->dcs", count, cube_a), metric)
    b = _metric(np.einsum("db,bcs->dcs", count, cube_b), metric)
    point_a = _metric(cube_a.sum(0), metric)
    point_b = _metric(cube_b.sum(0), metric)
    diff = b - a
    return {
        "a": float(point_a),
        "b": float(point_b),
        "diff": float(point_b - point_a),
        "ci_low": float(np.percentile(diff, 2.5)),
        "ci_high": float(np.percentile(diff, 97.5)),
        "p_b_better": float(np.mean(diff < 0)),
        "blocks": int(len(ba)),
    }
