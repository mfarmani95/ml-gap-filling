"""LSTM gap-filling baselines with the same interface as the graph models.

Input is what ``masking.build_inputs`` produces: features (B, T, N, F) and actuator states
(B, T, N). Output is a mean and a log-variance per second and node, so the model plugs into
``imputation_loss``, ``evaluate`` and every run/plot script unchanged.

Two layouts, chosen to answer different questions:

``joint``        All nodes are concatenated at each second and read by one LSTM. Cross-channel
                 information is mixed implicitly in the hidden state, with no graph. This is the
                 usual "multivariate LSTM" baseline and the fair comparison to S1-full.
``independent``  One LSTM shared by all nodes, run on each node separately (a learned node
                 embedding tells it which node it is). Nodes never exchange information, so
                 it is the recurrent counterpart of S0 (no edges).

Offline (``causal=False``) uses a bidirectional LSTM and may read the context after a gap.
Online (``causal=True``) uses a unidirectional LSTM: the output at second t depends only on
inputs at seconds <= t, provided the inputs themselves are causal (``build_inputs`` with
``offline=False``).

Two optional changes make training much cheaper and easier on a CPU:

``coarse=c``     The recurrent part runs on blocks of ``c`` seconds (inputs are averaged within a
                 block, outputs repeated), so a 1800 s window is 1800 / c LSTM steps instead of
                 1800. Per-second detail is kept by the anchor and by ``skip``.
``skip=True``    The output head also sees the current second's own embedding, so same-second
                 cross-channel information reaches the output without passing through the
                 recurrence (the head becomes a small MLP).

Online + coarse stays strictly causal: the recurrent output used for a block is the one computed
after the *previous* block, so only ``skip`` carries information from the current second. That is
why ``coarse > 1`` with ``causal=True`` requires ``skip=True``.

With ``n_features=5`` (anchor on) the mean is anchor + a learned correction and the output head
starts at zero, so an untrained model reproduces the baseline fill, exactly like
``GapImputerV2``. With ``n_features=4`` the model predicts the value directly.
"""

import torch
import torch.nn.functional as F
from torch import nn

LAYOUTS = ("joint", "independent")


class LSTMImputer(nn.Module):
    def __init__(
        self,
        n_nodes,
        causal,
        layout="joint",
        hidden=128,
        layers=2,
        dropout=0.1,
        n_states=4,
        n_features=5,
        state_dim=4,
        node_dim=16,
        coarse=1,
        skip=False,
    ):
        super().__init__()
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        if n_features not in (4, 5):
            raise ValueError("n_features is 4 (no anchor) or 5 (anchor)")
        if coarse < 1:
            raise ValueError("coarse must be >= 1")
        if coarse > 1 and causal and not skip:
            raise ValueError("an online model with coarse > 1 needs skip=True")
        self.n_nodes, self.causal, self.layout = n_nodes, causal, layout
        self.coarse, self.skip = coarse, skip
        self.use_anchor = n_features == 5
        width = n_features + state_dim
        self.state_embed = nn.Embedding(n_states, state_dim)
        directions = 1 if causal else 2
        if layout == "joint":
            self.inp = nn.Linear(n_nodes * width, hidden)
            out_size = n_nodes * 2
        else:
            self.node_embed = nn.Embedding(n_nodes, node_dim)
            self.inp = nn.Linear(width + node_dim, hidden)
            out_size = 2
        self.lstm = nn.LSTM(
            hidden,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=not causal,
        )
        self.drop = nn.Dropout(dropout)
        head_in = hidden * directions + (hidden if skip else 0)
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
        """Run the LSTM on (S, T, H) embeddings; returns (S, T, H * directions)."""
        c = self.coarse
        if c == 1:
            return self.lstm(e)[0]
        s, t, h = e.shape
        pad = (-t) % c
        if pad:
            e = torch.cat([e, e[:, -1:].expand(-1, pad, -1)], dim=1)
        blocks = e.reshape(s, -1, c, h).mean(dim=2)  # (S, K, H)
        out = self.lstm(blocks)[0]  # (S, K, H * directions)
        if self.causal:  # block k may only use blocks before it
            out = torch.cat([torch.zeros_like(out[:, :1]), out[:, :-1]], dim=1)
        return out.repeat_interleave(c, dim=1)[:, :t]

    def forward(self, features, states):
        b, t, n, _ = features.shape
        x = torch.cat([features, self.state_embed(states)], dim=-1)  # (B, T, N, W)
        if self.layout == "joint":
            e = F.gelu(self.inp(x.reshape(b, t, -1)))  # (B, T, H)
        else:
            x = x.permute(0, 2, 1, 3)  # (B, N, T, W)
            ids = torch.arange(n, device=x.device)
            node = self.node_embed(ids)[None, :, None, :].expand(b, n, t, -1)
            e = F.gelu(self.inp(torch.cat([x, node], dim=-1))).reshape(b * n, t, -1)
        h = self._temporal(e)
        if self.skip:
            h = torch.cat([h, e], dim=-1)
        out = self.head(self.drop(h))
        if self.layout == "joint":
            out = out.view(b, t, n, 2)
        else:
            out = out.view(b, n, t, 2).permute(0, 2, 1, 3)
        mean = out[..., 0]
        if self.use_anchor:
            mean = features[..., 4] + mean
        return mean, out[..., 1].clamp(-10, 6)
