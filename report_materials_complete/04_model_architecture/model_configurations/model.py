"""Spatio-temporal imputer: per-node temporal attention + relation-aware graph attention.

Input (B, T, N): features from ``masking.build_inputs``. Time is cut into patches of
``patch`` steps; each block runs (1) self-attention over patches within each node and
(2) attention over neighbours within each patch, where each relation type has its own
key/value projections and edges outside a relation are masked. A self relation is always
present, so S0 (no edges) reduces to the same model without neighbour information.
Output: mean and log-variance per step and node (Gaussian predictive distribution).

``causal=True`` on SpatioTemporalImputer masks only *between* patches: inside a patch the
embedding still mixes later seconds. Use ``CausalImputer`` for the online (past-only) task.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class RelationalAttention(nn.Module):
    """Attention over incoming edges, softmax across all relations of a receiver.

    Two equivalent implementations: ``dense`` scores every (receiver, relation, sender)
    triple and masks absent edges; ``sparse`` scores only existing edges. The cheaper one is
    chosen from the edge count (sparse for typical graphs, dense for a fully connected one).
    """

    def __init__(self, dim, heads, relations, mode="auto"):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.register_buffer("allowed", relations.clone())  # (R, N_recv, N_send) bool
        n_rel, n = relations.shape[0], relations.shape[1]
        self.query = nn.Linear(dim, dim)
        self.key = nn.Parameter(torch.randn(n_rel, dim, dim) / math.sqrt(dim))
        self.value = nn.Parameter(torch.randn(n_rel, dim, dim) / math.sqrt(dim))
        self.out = nn.Linear(dim, dim)
        rel, dst, src = torch.nonzero(relations, as_tuple=True)  # sorted by relation
        self.register_buffer("edge_rel", rel, persistent=False)
        self.register_buffer("edge_dst", dst, persistent=False)
        self.register_buffer("edge_src", src, persistent=False)
        self.slices = [(int(r), int(a), int(b)) for r, a, b in _runs(rel)]
        if mode == "auto":
            sparse_cost = len(rel) * dim * 2  # gathered keys + values per edge
            dense_cost = n_rel * n * (2 * dim + 2 * heads * n)  # projections + scores/weights
            mode = "sparse" if sparse_cost < dense_cost else "dense"
        self.mode = mode

    def forward(self, x):  # x: (M, N, D) with M = batch * patches
        return self._sparse(x) if self.mode == "sparse" else self._dense(x)

    def _sparse(self, x):
        m, n, d = x.shape
        h, dh = self.heads, self.head_dim
        q = self.query(x).view(m, n, h, dh)
        keys, values = [], []
        for r, a, b in self.slices:
            sender = x[:, self.edge_src[a:b]]  # (M, E_r, D)
            keys.append(sender @ self.key[r])
            values.append(sender @ self.value[r])
        k = torch.cat(keys, 1).view(m, -1, h, dh)
        v = torch.cat(values, 1).view(m, -1, h, dh)
        dst = self.edge_dst
        scores = (q[:, dst] * k).sum(-1) / math.sqrt(dh)  # (M, E, H)
        peak = torch.full((m, n, h), float("-inf"), device=x.device, dtype=scores.dtype)
        peak = peak.scatter_reduce(1, dst[None, :, None].expand_as(scores), scores, "amax")
        weights = torch.exp(scores - peak[:, dst])
        total = torch.zeros((m, n, h), device=x.device, dtype=weights.dtype)
        total = total.index_add(1, dst, weights)
        weights = weights / total[:, dst]
        out = torch.zeros((m, n, h, dh), device=x.device, dtype=v.dtype)
        out = out.index_add(1, dst, weights[..., None].to(v.dtype) * v)
        return self.out(out.reshape(m, n, d))

    def _dense(self, x):
        m, n, d = x.shape
        h, dh = self.heads, self.head_dim
        q = self.query(x).view(m, n, h, dh)
        k = torch.einsum("mnd,rde->mrne", x, self.key).view(m, -1, n, h, dh)
        v = torch.einsum("mnd,rde->mrne", x, self.value).view(m, -1, n, h, dh)
        scores = torch.einsum("mihd,mrjhd->mhirj", q, k) / math.sqrt(dh)  # (M,H,Ni,R,Nj)
        allowed = self.allowed.permute(1, 0, 2)[None, None]  # (1,1,Ni,R,Nj)
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = scores.flatten(-2).softmax(-1).view_as(scores)
        out = torch.einsum("mhirj,mrjhd->mihd", weights, v).reshape(m, n, d)
        return self.out(out)


def _runs(values):
    """(value, start, stop) for each run of equal consecutive entries."""
    values = values.tolist()
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            yield values[start], start, i
            start = i


class Block(nn.Module):
    def __init__(self, dim, heads, relations, dropout):
        super().__init__()
        self.time_norm = nn.LayerNorm(dim)
        self.time_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.space_norm = nn.LayerNorm(dim)
        self.space_attn = RelationalAttention(dim, heads, relations)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, causal_mask):  # x: (B, N, P, D)
        b, n, p, d = x.shape
        t = self.time_norm(x).reshape(b * n, p, d)
        t, _ = self.time_attn(t, t, t, attn_mask=causal_mask, need_weights=False)
        x = x + self.drop(t.view(b, n, p, d))
        s = self.space_norm(x).permute(0, 2, 1, 3).reshape(b * p, n, d)
        s = self.space_attn(s).view(b, p, n, d).permute(0, 2, 1, 3)
        x = x + self.drop(s)
        return x + self.drop(self.ff(self.ff_norm(x)))


class SpatioTemporalImputer(nn.Module):
    def __init__(
        self,
        n_nodes,
        relations,
        window,
        patch=10,
        dim=64,
        heads=4,
        layers=3,
        dropout=0.1,
        n_states=4,
        causal=False,
    ):
        super().__init__()
        if window % patch:
            raise ValueError("window must be a multiple of patch")
        self.patch, self.n_patches, self.causal = patch, window // patch, causal
        self.state_embed = nn.Embedding(n_states, 4)
        self.patch_embed = nn.Linear(patch * 8, dim)
        self.node_embed = nn.Parameter(torch.randn(n_nodes, dim) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(self.n_patches, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, relations, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2 * patch)
        mask = torch.triu(torch.ones(self.n_patches, self.n_patches, dtype=torch.bool), 1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, features, states):
        b, t, n, _ = features.shape
        x = torch.cat([features, self.state_embed(states)], dim=-1)  # (B, T, N, 8)
        x = x.view(b, self.n_patches, self.patch, n, 8).permute(0, 3, 1, 2, 4)
        x = self.patch_embed(x.reshape(b, n, self.n_patches, self.patch * 8))
        x = x + self.node_embed[None, :, None] + self.time_embed[None, None]
        mask = self.causal_mask if self.causal else None
        for block in self.blocks:
            x = block(x, mask)
        out = self.head(self.norm(x)).view(b, n, self.n_patches, self.patch, 2)
        out = out.permute(0, 2, 3, 1, 4).reshape(b, t, n, 2)
        mean, log_var = out[..., 0], out[..., 1].clamp(-10, 6)
        return mean, log_var


class CausalImputer(SpatioTemporalImputer):
    """Strictly causal (online) imputer: the output at second t uses inputs at seconds <= t.

    History path: the parent's patch blocks with a causal mask, shifted by one patch so
    patch p only sees complete earlier patches (no intra-patch future). Current path: a
    per-second embedding, a causal depthwise convolution over the last ``patch`` seconds and
    one per-second graph attention step, so neighbours' readings at time t are used.
    Parameter names of the parent are kept, so offline checkpoints load into the history
    path (``load_offline``); the current path and head start fresh.
    """

    def __init__(
        self,
        n_nodes,
        relations,
        window,
        patch=10,
        dim=64,
        heads=4,
        layers=3,
        dropout=0.1,
        n_states=4,
    ):
        super().__init__(
            n_nodes,
            relations,
            window,
            patch=patch,
            dim=dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
            n_states=n_states,
            causal=True,
        )
        del self.head, self.norm  # replaced by the per-second head below
        self.start = nn.Parameter(torch.zeros(dim))
        self.local_embed = nn.Linear(8, dim)
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=patch, groups=dim)
        self.local_space_norm = nn.LayerNorm(dim)
        self.local_space = RelationalAttention(dim, heads, relations)
        self.local_ff_norm = nn.LayerNorm(dim)
        self.local_ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.out_norm = nn.LayerNorm(dim)
        self.out_head = nn.Linear(dim, 2)
        self.drop = nn.Dropout(dropout)

    def load_offline(self, state_dict):
        """Copy matching offline weights; returns (loaded, skipped) key lists."""
        own = self.state_dict()
        loaded = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(loaded, strict=False)
        return sorted(loaded), sorted(set(state_dict) - set(loaded))

    def forward(self, features, states):
        b, t, n, _ = features.shape
        p, k = self.n_patches, self.patch
        x8 = torch.cat([features, self.state_embed(states)], dim=-1)  # (B, T, N, 8)
        h = x8.view(b, p, k, n, 8).permute(0, 3, 1, 2, 4).reshape(b, n, p, k * 8)
        h = self.patch_embed(h) + self.node_embed[None, :, None] + self.time_embed[None, None]
        for block in self.blocks:
            h = block(h, self.causal_mask)
        start = self.start.expand(b, n, 1, -1)
        h = torch.cat([start, h[:, :, :-1]], dim=2)  # patch p sees only patches < p
        h = h.repeat_interleave(k, dim=2)  # (B, N, T, D)
        e = self.local_embed(x8).permute(0, 2, 1, 3) + h + self.node_embed[None, :, None]
        d = e.shape[-1]
        c = F.pad(e.reshape(b * n, t, d).transpose(1, 2), (k - 1, 0))  # left pad: causal
        e = e + self.drop(self.local_conv(c).transpose(1, 2).reshape(b, n, t, d))
        s = self.local_space_norm(e).permute(0, 2, 1, 3).reshape(b * t, n, d)
        s = self.local_space(s).view(b, t, n, d).permute(0, 2, 1, 3)
        e = e + self.drop(s)
        e = e + self.drop(self.local_ff(self.local_ff_norm(e)))
        out = self.out_head(self.out_norm(e)).permute(0, 2, 1, 3)  # (B, T, N, 2)
        return out[..., 0], out[..., 1].clamp(-10, 6)


class GapImputerV2(nn.Module):
    """v2: 10 s patch context + per-second refinement + correction to a baseline anchor.

    Inputs come from ``build_inputs(..., anchor=True)``: feature 4 is the baseline fill
    (linear interpolation offline, carry-forward online). The model outputs
    mean = anchor + correction, so an untrained model (zero-initialised head) reproduces the
    baseline. Context path: patch blocks as in v1 (causal mask and one-patch shift online).
    Refinement path, per second: embedding + context, a depthwise temporal convolution
    (left-padded online, centred offline) and ``refine_layers`` graph-attention + FFN steps,
    so a hidden sensor can follow its neighbours' readings second by second.
    Offline and online share every parameter shape, so offline weights load fully.
    """

    def __init__(
        self,
        n_nodes,
        relations,
        window,
        causal,
        patch=10,
        dim=64,
        heads=4,
        layers=3,
        dropout=0.1,
        n_states=4,
        n_features=5,
        kernel=11,
        refine_layers=1,
    ):
        super().__init__()
        if window % patch:
            raise ValueError("window must be a multiple of patch")
        self.patch, self.n_patches, self.causal, self.kernel = (
            patch,
            window // patch,
            causal,
            kernel,
        )
        width = n_features + 4
        self.state_embed = nn.Embedding(n_states, 4)
        self.patch_embed = nn.Linear(patch * width, dim)
        self.node_embed = nn.Parameter(torch.randn(n_nodes, dim) * 0.02)
        self.time_embed = nn.Parameter(torch.randn(self.n_patches, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, relations, dropout) for _ in range(layers))
        self.start = nn.Parameter(torch.zeros(dim))
        self.local_embed = nn.Linear(width, dim)
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=kernel, groups=dim)
        self.refine_space_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(refine_layers))
        self.refine_space = nn.ModuleList(
            RelationalAttention(dim, heads, relations) for _ in range(refine_layers)
        )
        self.refine_ff_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(refine_layers))
        self.refine_ff = nn.ModuleList(
            nn.Sequential(
                nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
            )
            for _ in range(refine_layers)
        )
        self.out_norm = nn.LayerNorm(dim)
        self.out_head = nn.Linear(dim, 2)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.drop = nn.Dropout(dropout)
        mask = torch.triu(torch.ones(self.n_patches, self.n_patches, dtype=torch.bool), 1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, features, states):
        b, t, n, _ = features.shape
        p, k = self.n_patches, self.patch
        anchor = features[..., 4]
        x = torch.cat([features, self.state_embed(states)], dim=-1)  # (B, T, N, W)
        w = x.shape[-1]
        h = x.view(b, p, k, n, w).permute(0, 3, 1, 2, 4).reshape(b, n, p, k * w)
        h = self.patch_embed(h) + self.node_embed[None, :, None] + self.time_embed[None, None]
        for block in self.blocks:
            h = block(h, self.causal_mask if self.causal else None)
        if self.causal:  # patch p may only use complete earlier patches
            h = torch.cat([self.start.expand(b, n, 1, -1), h[:, :, :-1]], dim=2)
        h = h.repeat_interleave(k, dim=2)  # (B, N, T, D)
        e = self.local_embed(x).permute(0, 2, 1, 3) + h + self.node_embed[None, :, None]
        d = e.shape[-1]
        pad = (self.kernel - 1, 0) if self.causal else (self.kernel // 2, self.kernel // 2)
        c = F.pad(e.reshape(b * n, t, d).transpose(1, 2), pad)
        e = e + self.drop(self.local_conv(c).transpose(1, 2).reshape(b, n, t, d))
        for norm, space, ff_norm, ff in zip(
            self.refine_space_norm, self.refine_space, self.refine_ff_norm, self.refine_ff
        ):
            s = norm(e).permute(0, 2, 1, 3).reshape(b * t, n, d)
            e = e + self.drop(space(s).view(b, t, n, d).permute(0, 2, 1, 3))
            e = e + self.drop(ff(ff_norm(e)))
        out = self.out_head(self.out_norm(e)).permute(0, 2, 1, 3)  # (B, T, N, 2)
        return anchor + out[..., 0], out[..., 1].clamp(-10, 6)


def imputation_loss(mean, log_var, target, weight, nll_weight=0.1):
    """Mean squared error on target entries plus Gaussian NLL for the variance head.

    The NLL uses a detached mean so the uncertainty head does not distort the point fit.
    """
    count = weight.sum().clamp(min=1)
    mse = ((mean - target) ** 2 * weight).sum() / count
    nll = 0.5 * (log_var + (target - mean.detach()) ** 2 * torch.exp(-log_var))
    return mse + nll_weight * (nll * weight).sum() / count, mse
