"""Artificial gaps: random training masks and a fixed, seeded evaluation case list.

A mask marks entries that are hidden from the model. Hidden scored-sensor entries are the
reconstruction targets. Hidden values are removed in ``build_inputs`` before the model
sees anything.
"""

import math

import numpy as np
import pandas as pd
import torch

EVAL_BLOCKS = (60, 300, 900)
EVAL_STAGE_BLOCKS = (300, 900)
POINT_RATE = 0.1
EDGE_MARGIN = 300  # evaluation gaps keep at least this much context on each side


def eval_cases(period, window, stride, scored_idx, stages, channel_stage, seed=0):
    """Deterministic evaluation cases inside one period.

    Every scored sensor gets a block gap of each length in each window, every stage gets an
    outage of each length, and each window gets one random-point case.
    """
    rng = np.random.default_rng(seed)
    start, stop = period
    rows = []
    for w in range(start, stop - window + 1, stride):
        for length in EVAL_BLOCKS:
            for node in scored_idx:
                t0 = int(rng.integers(EDGE_MARGIN, window - EDGE_MARGIN - length + 1))
                rows.append((w, f"block{length}", str(node), t0, t0 + length, 0))
        for length in EVAL_STAGE_BLOCKS:
            for stage in stages:
                members = np.flatnonzero(channel_stage == stage)
                t0 = int(rng.integers(EDGE_MARGIN, window - EDGE_MARGIN - length + 1))
                rows.append((w, f"stage{length}", " ".join(map(str, members)), t0, t0 + length, 0))
        rows.append((w, "point", "", 0, window, int(rng.integers(2**31))))
    return pd.DataFrame(rows, columns=["start", "scenario", "nodes", "t0", "t1", "point_seed"])


def case_mask(case, window, n_nodes, scored):
    mask = np.zeros((window, n_nodes), dtype=bool)
    if case.scenario == "point":
        rng = np.random.default_rng(case.point_seed)
        mask[:, scored] = rng.random((window, int(scored.sum()))) < POINT_RATE
    else:
        nodes = [int(n) for n in case.nodes.split()]
        mask[case.t0 : case.t1, nodes] = True
    return mask


def sample_train_masks(batch, window, scored, channel_stage, device, generator):
    """Random training masks mixing the evaluation families with continuous lengths.

    Families (equal probability): random points, 1-3 sensor blocks, whole-stage outage.
    Block lengths are log-uniform in [10, 900] s. Actuators in a hidden stage are hidden too.
    """
    n_nodes = len(scored)
    mask = torch.zeros(batch, window, n_nodes, dtype=torch.bool, device=device)
    scored_idx = torch.from_numpy(np.flatnonzero(scored)).to(device)
    stage_ids = sorted({int(s) for s in channel_stage if s > 0})
    families = torch.randint(0, 3, (batch,), generator=generator, device=device)
    lengths = torch.exp(
        torch.empty(batch, device=device).uniform_(math.log(10), math.log(900), generator=generator)
    ).long()
    starts = (
        torch.rand(batch, device=device, generator=generator) * (window - lengths).float()
    ).long()
    time = torch.arange(window, device=device)[None, :]
    in_block = (time >= starts[:, None]) & (time < (starts + lengths)[:, None])  # (B, T)
    stage_tensor = torch.as_tensor(channel_stage, device=device)
    for b in range(batch):
        family = int(families[b])
        if family == 0:
            rate = float(torch.empty(1, device=device).uniform_(0.05, 0.3, generator=generator))
            points = torch.rand(window, len(scored_idx), device=device, generator=generator) < rate
            mask[b][:, scored_idx] = points
        elif family == 1:
            count = int(torch.randint(1, 4, (1,), generator=generator, device=device))
            chosen = scored_idx[
                torch.randperm(len(scored_idx), generator=generator, device=device)[:count]
            ]
            mask[b][:, chosen] = in_block[b][:, None]
        else:
            stage = stage_ids[
                int(torch.randint(0, len(stage_ids), (1,), generator=generator, device=device))
            ]
            members = torch.nonzero(stage_tensor == stage).flatten()
            mask[b][:, members] = in_block[b][:, None]
    return mask


def time_since_visible(visible, reverse=False):
    """Steps since the last visible entry along time (dim 1); window length if none."""
    v = visible.flip(1) if reverse else visible
    batch, window, nodes = v.shape
    index = torch.arange(window, device=v.device)[None, :, None].expand(batch, window, nodes)
    last = torch.where(v, index, torch.full_like(index, -window)).cummax(dim=1).values
    gap = (index - last).clamp(max=window)
    return gap.flip(1) if reverse else gap


def _gather_fill(values, visible, reverse):
    """Value and index of the nearest visible entry before (or after) each step."""
    v = visible.flip(1) if reverse else visible
    x = values.flip(1) if reverse else values
    batch, window, nodes = v.shape
    index = torch.arange(window, device=v.device)[None, :, None].expand(batch, window, nodes)
    last = torch.where(v, index, torch.full_like(index, -1)).cummax(dim=1).values
    found = last >= 0
    filled = torch.gather(x, 1, last.clamp(min=0))
    if reverse:
        return filled.flip(1), (window - 1 - last).flip(1), found.flip(1)
    return filled, last, found


def baseline_fill(kind, values, visible):
    """'mean' (training mean = 0); 'locf_causal' (carry forward only, mean if nothing before);
    'locf' (carry forward, back-fill at the start); 'linear' (interpolate; offline only)."""
    if kind == "mean":
        return torch.zeros_like(values)
    before, i0, has_before = _gather_fill(values, visible, reverse=False)
    after, i1, has_after = _gather_fill(values, visible, reverse=True)
    if kind == "locf_causal":
        return torch.where(has_before, before, 0 * values)
    if kind == "locf":
        return torch.where(has_before, before, torch.where(has_after, after, 0 * values))
    t = torch.arange(values.shape[1], device=values.device)[None, :, None].float()
    span = (i1 - i0).float().clamp(min=1)
    w = ((t - i0.float()) / span).clamp(0, 1)
    both = before * (1 - w) + after * w
    one = torch.where(has_before, before, after)
    return torch.where(
        has_before & has_after, both, torch.where(has_before | has_after, one, 0 * values)
    )


def build_inputs(values, present, hidden, actuator, offline=True, anchor=False):
    """Model inputs with hidden entries removed. values/present/hidden: (B, T, N).

    Returns float features (B, T, N, 4) = [value, visible, log-time since visible,
    log-time to next visible (offline only)] and int states (B, T, N) with MISSING for
    hidden or non-actuator entries. With ``anchor=True`` a fifth feature holds the baseline
    fill from visible entries only: linear interpolation offline, carry-forward online
    (strictly causal). Actuator channels get anchor 0.
    """
    from swat_gapfill.gnn.data import MISSING_STATE

    visible = present & ~hidden
    window = values.shape[1]
    scale = math.log1p(window)
    value = torch.where(visible & ~actuator, values, torch.zeros_like(values))
    forward = torch.log1p(time_since_visible(visible).float()) / scale
    if offline:
        backward = torch.log1p(time_since_visible(visible, reverse=True).float()) / scale
    else:
        backward = torch.zeros_like(forward)
    parts = [value, visible.float(), forward, backward]
    if anchor:
        sensor_values = torch.where(visible & ~actuator, values, torch.zeros_like(values))
        sensor_visible = visible & ~actuator
        fill = baseline_fill("linear" if offline else "locf_causal", sensor_values, sensor_visible)
        parts.append(torch.where(actuator, torch.zeros_like(fill), fill))
    features = torch.stack(parts, dim=-1)
    states = torch.where(
        visible & actuator, values.long(), torch.full_like(values, MISSING_STATE, dtype=torch.long)
    )
    return features, states
