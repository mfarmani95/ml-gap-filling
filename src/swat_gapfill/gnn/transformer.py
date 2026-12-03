"""Transformer gap-filling baseline with the same interface as the LSTM and graph models.

Input is what ``masking.build_inputs`` produces: features (B, T, N, F) and actuator states
(B, T, N). Output is a mean and a log-variance per second and node, so the model plugs into
``imputation_loss``, ``evaluate`` and every run/plot script unchanged.

Design (a plain sequence model: no graph, all nodes are mixed by the input projection):

1. Every second, all nodes are concatenated and projected to one ``hidden``-wide embedding.
2. The window is cut into blocks of ``coarse`` seconds and the embeddings are averaged within a
   block, so a 1800 s window becomes 1800 / coarse tokens (180 for the default of 10). Attention
   over 1800 tokens would be slow and memory-hungry; 180 is cheap even on a CPU.
3. A pre-norm Transformer encoder runs over the block tokens. Sinusoidal positions are added
   with a small weight (``pos_scale``) so they do not drown the data in the embedding, and an
   optional depthwise convolution over neighbouring blocks (``local_kernel``) gives the
   attention the local context a recurrent model has for free. The convolution looks only at
   earlier blocks when ``causal=True``.
4. Each block's output is repeated for its seconds. With ``skip=True`` the head also sees the
   current second's own embedding (same idea as in ``lstm.py``), so same-second cross-channel
   information reaches the output directly.

Offline (``causal=False``) uses full attention, so a block may read blocks after a gap.
Online (``causal=True``) uses a causal attention mask and shifts the output by one block: the
output used for block k is the one computed at block k-1, so it depends only on seconds before
block k. Only ``skip`` carries information from the current second, which is why ``coarse > 1``
with ``causal=True`` requires ``skip=True`` (the same rule as the LSTM).

With ``n_features=5`` (anchor on) the mean is anchor + a learned correction and the output
layer starts at zero, so an untrained model reproduces the baseline fill (carry-forward online,
linear interpolation offline), exactly like ``GapImputerV2`` and the LSTM. With
``n_features=4`` the model predicts the value directly.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def sinusoidal_positions(length, width, device):
    """Standard sine/cosine position codes, shape (length, width); width must be even."""
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / width)
    )
    codes = torch.zeros(length, width, device=device)
    codes[:, 0::2] = torch.sin(pos * freq)
    codes[:, 1::2] = torch.cos(pos * freq)
    return codes


class TransformerImputer(nn.Module):
    def __init__(
        self,
        n_nodes,
        causal,
        hidden=64,
        layers=2,
        heads=4,
        dropout=0.1,
        n_states=4,
        n_features=5,
        state_dim=4,
        coarse=10,
        skip=True,
        pos_scale=1.0,
        local_kernel=1,
    ):
        super().__init__()
        if n_features not in (4, 5):
            raise ValueError("n_features is 4 (no anchor) or 5 (anchor)")
        if coarse < 1:
            raise ValueError("coarse must be >= 1")
        if hidden % 2 or hidden % heads:
            raise ValueError("hidden must be even and divisible by heads")
        if coarse > 1 and causal and not skip:
            raise ValueError("an online model with coarse > 1 needs skip=True")
        if local_kernel < 1 or (not causal and local_kernel % 2 == 0):
            raise ValueError("local_kernel must be >= 1 (and odd for an offline model)")
        self.n_nodes, self.causal = n_nodes, causal
        self.coarse, self.skip = coarse, skip
        self.pos_scale, self.local_kernel = pos_scale, local_kernel
        self.use_anchor = n_features == 5
        width = n_features + state_dim
        self.state_embed = nn.Embedding(n_states, state_dim)
        self.inp = nn.Linear(n_nodes * width, hidden)
        self.local = (
            nn.Conv1d(hidden, hidden, local_kernel, groups=hidden) if local_kernel > 1 else None
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=4 * hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False
        )
        self.drop = nn.Dropout(dropout)
        head_in = hidden * (2 if skip else 1)
        out_size = n_nodes * 2
        if skip:
            self.head = nn.Sequential(
                nn.Linear(head_in, hidden), nn.GELU(), nn.Linear(hidden, out_size)
            )
            last = self.head[-1]
        else:
            self.head = nn.Linear(head_in, out_size)
            last = self.head
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _temporal(self, e):
        """Run the encoder on (B, T, H) per-second embeddings; returns (B, T, H)."""
        b, t, h = e.shape
        c = self.coarse
        pad = (-t) % c
        if pad:
            e = torch.cat([e, e[:, -1:].expand(-1, pad, -1)], dim=1)
        blocks = e.reshape(b, -1, c, h).mean(dim=2)  # (B, K, H)
        k = blocks.shape[1]
        blocks = blocks + self.pos_scale * sinusoidal_positions(k, h, e.device).to(blocks.dtype)
        if self.local is not None:  # depthwise conv over blocks; causal = earlier blocks only
            x = blocks.transpose(1, 2)  # (B, H, K)
            left = self.local_kernel - 1 if self.causal else self.local_kernel // 2
            right = 0 if self.causal else self.local_kernel // 2
            blocks = blocks + self.local(F.pad(x, (left, right))).transpose(1, 2)
        mask = None
        if self.causal:  # True = not allowed to attend: block j may not read blocks after it
            mask = torch.ones(k, k, dtype=torch.bool, device=e.device).triu(1)
        z = self.encoder(blocks, mask=mask)  # (B, K, H)
        if self.causal and c > 1:  # block k may only use blocks before it
            z = torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], dim=1)
        return z.repeat_interleave(c, dim=1)[:, :t]

    def forward(self, features, states):
        b, t, n, _ = features.shape
        x = torch.cat([features, self.state_embed(states)], dim=-1)  # (B, T, N, W)
        e = F.gelu(self.inp(x.reshape(b, t, -1)))  # (B, T, H)
        h = self._temporal(e)
        if self.skip:
            h = torch.cat([h, e], dim=-1)
        out = self.head(self.drop(h)).view(b, t, n, 2)
        mean = out[..., 0]
        if self.use_anchor:
            mean = features[..., 4] + mean
        return mean, out[..., 1].clamp(-10, 6)
