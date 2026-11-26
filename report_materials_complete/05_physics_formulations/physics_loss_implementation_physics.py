"""Physics-informed training losses on the reconstructed trajectory (phase: physics v1).

Reconstructed signal X* = observed X where visible, model mean where hidden. Residuals are
computed in engineering units (training-data standardization undone) with coefficients that
were fitted on the 2015 training period (scripts/physics_feasibility.py) and are FIXED: they
are registered as buffers, never as parameters, so the optimizer cannot move them.

Mass balance, tank k, window [t, t+H]:
    r = L*(t+H) - L*(t) - alpha_k * sum_{s=t-d}^{t+H-1-d} (g(s) Qin*(s) - Qout*(s)) - b_k H
  (1 s steps; d = flow-to-level lag; g = inflow gate, e.g. MV302 open for T401)
  L_mass = mean over (tank, horizon) of mean_windows Huber(r / s_kH)
  Windows count only if they contain at least one hidden entry of the tank's channels and
  the gate actuator (if any) is visible throughout. Window starts are strided (H/4) and
  every (tank, horizon) pair has equal weight, so overlapping windows cannot dominate.

Actuator-flow (first-order response with delay to the observed actuator-group state):
    Qphys(t) = sum_j k_j Qss(u(t-d-j)),  k_j = a (1-a)^j / norm,  a = 1/tau
    Qss = q_on if all governing actuators are on/open (code 2) else q_off
  L_act = mean over relations of mean Huber((Q*(t) - Qphys(t)) / s_rel)
  on hidden flow seconds whose governing actuators are visible over the whole kernel
  history. Hidden actuators -> no penalty (no actuator reconstruction is assumed).

The losses only shape training; the model inputs are unchanged, so an online model stays
strictly causal at inference.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ON = 2  # actuator code for on/open (0 = valve in transit, 1 = off/closed)


def load_physics_config(path):
    return json.loads(Path(path).read_text())


class PhysicsLoss(nn.Module):
    def __init__(self, nodes, mean, scale, config, use_mass=True, use_act=False, huber_delta=1.0):
        super().__init__()
        index = {n: k for k, n in enumerate(nodes)}
        self.use_mass, self.use_act, self.delta = use_mass, use_act, huber_delta
        self.register_buffer("centre", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.tanks = []
        for t in config["tanks"]:
            self.tanks.append(
                {
                    "name": t["tank"],
                    "level": index[t["level"]],
                    "inflow": index[t["inflow"]],
                    "outflow": index[t["outflow"]],
                    "gate": index[t["gate"]] if t.get("gate") else None,
                    "lag": int(t["lag_s"]),
                    "horizons": {int(h): float(s) for h, s in t["scale_mm"].items()},
                }
            )
            self.register_buffer(f"alpha_{t['tank']}", torch.tensor(float(t["alpha"])))
            self.register_buffer(f"b_{t['tank']}", torch.tensor(float(t["b_per_s"])))
        self.relations = []
        for r in config.get("actuator_flow", []):
            tau = max(float(r["tau_s"]), 1.0)
            length = 1 if tau <= 1 else int(8 * tau)
            a = 1.0 / tau
            kernel = (
                torch.tensor([a * (1 - a) ** j for j in range(length)])
                if tau > 1
                else torch.ones(1)
            )
            kernel = kernel / kernel.sum()
            self.register_buffer(f"kernel_{r['name']}", kernel.flip(0).view(1, 1, -1))
            self.relations.append(
                {
                    "name": r["name"],
                    "flow": index[r["flow"]],
                    "actuators": [index[a] for a in r["actuators"]],
                    "q_on": float(r["q_on"]),
                    "q_off": float(r["q_off"]),
                    "delay": int(r["delay_s"]),
                    "length": length,
                    "scale": float(r["scale"]),
                }
            )

    # ------------------------------------------------------------------ helpers
    def reconstruct(self, mean, values, visible):
        """X* in engineering units for sensor channels (actuators keep their codes)."""
        x = torch.where(visible, values, mean)
        return x * self.scale + self.centre

    def _huber(self, z):
        return F.huber_loss(z, torch.zeros_like(z), delta=self.delta, reduction="none")

    @staticmethod
    def _window_sum(cum, start, stop):
        return cum[:, stop] - cum[:, start]

    # ------------------------------------------------------------------ mass balance
    def mass_residuals(self, phys, hidden, visible, values, stride_div=4):
        """Yields (tank, H, r, valid) with r/valid of shape (B, windows)."""
        b_, t_len, _ = phys.shape
        zero = torch.zeros(b_, 1, device=phys.device)
        for tank in self.tanks:
            alpha = getattr(self, f"alpha_{tank['name']}")
            rate = getattr(self, f"b_{tank['name']}")
            level = phys[..., tank["level"]]
            qin = phys[..., tank["inflow"]]
            if tank["gate"] is not None:
                g = tank["gate"]
                qin = qin * (values[..., g] == ON).float()
                gate_ok = visible[..., g].float()
            else:
                gate_ok = torch.ones_like(level)
            net = torch.cat([zero, torch.cumsum(qin - phys[..., tank["outflow"]], 1)], 1)
            hid = (hidden[..., tank["inflow"]] | hidden[..., tank["outflow"]]).float()
            hid_cum = torch.cat([zero, torch.cumsum(hid, 1)], 1)
            gate_cum = torch.cat([zero, torch.cumsum(gate_ok, 1)], 1)
            lag = tank["lag"]
            for h, s in tank["horizons"].items():
                stride = max(h // stride_div, 1)
                starts = torch.arange(max(lag, 0), t_len - h, stride, device=phys.device)
                if len(starts) == 0:
                    continue
                a, e = starts - lag, starts + h - lag
                dl = level[:, starts + h] - level[:, starts]
                flow = self._window_sum(net, a, e)
                r = dl - alpha * flow - rate * h
                involved = (
                    hidden[:, starts, tank["level"]]
                    | hidden[:, starts + h, tank["level"]]
                    | (self._window_sum(hid_cum, a, e) > 0)
                )
                gate_full = self._window_sum(gate_cum, a, e) >= (e - a).float()
                yield tank["name"], h, r / s, involved & gate_full

    def mass_loss(self, phys, hidden, visible, values):
        terms, parts = [], {}
        for name, h, z, valid in self.mass_residuals(phys, hidden, visible, values):
            n = valid.sum()
            if n == 0:
                continue
            term = (self._huber(z) * valid).sum() / n
            terms.append(term)
            parts[f"{name}_{h}"] = term.detach()
        if not terms:
            return phys.new_zeros(()), parts
        return torch.stack(terms).mean(), parts

    # ------------------------------------------------------------------ actuator-flow
    def actuator_prediction(self, values, visible, relation):
        """Qphys (B, T) from the observed actuator history, and where it is defined."""
        acts = relation["actuators"]
        on = torch.stack([values[..., k] == ON for k in acts], -1).all(-1).float()
        seen = torch.stack([visible[..., k] for k in acts], -1).all(-1).float()
        qss = relation["q_off"] + (relation["q_on"] - relation["q_off"]) * on
        d, length = relation["delay"], relation["length"]
        kernel = getattr(self, f"kernel_{relation['name']}")
        pad = d + length - 1
        t_len = values.shape[1]
        # out[t] = sum_m k[m] qss[t - d - m] (padding supplies the delay; kernel is flipped)
        q = F.conv1d(F.pad(qss[:, None], (pad, 0), value=relation["q_off"]), kernel)[:, 0, :t_len]
        # defined where all governing actuators were visible over [t - d - length + 1, t]
        ones = torch.ones(1, 1, d + length, device=values.device)
        hist = F.conv1d(F.pad(seen[:, None], (pad, 0)), ones)[:, 0, :t_len]
        defined = hist >= (d + length) - 0.5
        return q, defined

    def actuator_loss(self, phys, hidden, visible, values):
        terms, parts = [], {}
        for rel in self.relations:
            q_phys, defined = self.actuator_prediction(values, visible, rel)
            mask = hidden[..., rel["flow"]] & defined
            n = mask.sum()
            if n == 0:
                continue
            z = (phys[..., rel["flow"]] - q_phys) / rel["scale"]
            term = (self._huber(z) * mask).sum() / n
            terms.append(term)
            parts[rel["name"]] = term.detach()
        if not terms:
            return phys.new_zeros(()), parts
        return torch.stack(terms).mean(), parts

    # ------------------------------------------------------------------ combined
    def forward(self, mean, values, present, hidden):
        """mean/values: (B, T, N) standardized (actuators: raw codes); present/hidden bool."""
        visible = present & ~hidden
        hidden = hidden & present
        phys = self.reconstruct(mean, values, visible)
        out = {}
        zero = phys.new_zeros(())
        mass, mparts = (
            self.mass_loss(phys, hidden, visible, values) if self.use_mass else (zero, {})
        )
        act, aparts = (
            self.actuator_loss(phys, hidden, visible, values) if self.use_act else (zero, {})
        )
        out.update({f"mass/{k}": v for k, v in mparts.items()})
        out.update({f"act/{k}": v for k, v in aparts.items()})
        return mass, act, out


def physics_objective(base, mass, act, lambda_mass, lambda_act):
    """L_total = L_base + lambda_mass L_mass + lambda_act L_act.

    Terms with a zero weight are not added at all, so zero weights return the original
    objective object unchanged (no NaN/Inf can leak in from an unused term)."""
    total = base
    if lambda_mass:
        total = total + lambda_mass * mass
    if lambda_act:
        total = total + lambda_act * act
    return total
