"""Physics losses: synthetic tanks and actuator steps with known answers."""

import math

import pytest
import torch

from swat_gapfill.gnn.physics import PhysicsLoss, physics_objective

NODES = ["LIT101", "FIT101", "FIT201", "LIT401", "MV302", "MV101", "FIT301", "FIT401"]
ALPHA, RATE = 0.2, 0.0


def config(lag=0, gate=False, horizons=(60, 300)):
    tanks = [
        {
            "tank": "T101",
            "level": "LIT101",
            "inflow": "FIT101",
            "outflow": "FIT201",
            "gate": None,
            "lag_s": lag,
            "alpha": ALPHA,
            "b_per_s": RATE,
            "scale_mm": {str(h): 2.0 for h in horizons},
        }
    ]
    if gate:
        tanks.append(
            {
                "tank": "T401",
                "level": "LIT401",
                "inflow": "FIT301",
                "outflow": "FIT401",
                "gate": "MV302",
                "lag_s": 0,
                "alpha": ALPHA,
                "b_per_s": RATE,
                "scale_mm": {str(h): 2.0 for h in horizons},
            }
        )
    acts = [
        {
            "name": "MV101_FIT101",
            "flow": "FIT101",
            "actuators": ["MV101"],
            "q_on": 2.5,
            "q_off": 0.0,
            "delay_s": 5,
            "tau_s": 10,
            "scale": 0.1,
        }
    ]
    return {"tanks": tanks, "actuator_flow": acts}


def plant_arrays(t_len=1200, batch=2, lag=0, seed=0):
    """Physically consistent engineering-unit trajectories, then standardized."""
    g = torch.Generator().manual_seed(seed)
    time = torch.arange(t_len, dtype=torch.float32)
    phys = torch.zeros(batch, t_len, len(NODES))
    qin = 2.0 + 0.5 * torch.sin(time / 50.0) + 0.1 * torch.rand(batch, t_len, generator=g)
    qout = 1.5 + 0.3 * torch.cos(time / 80.0)
    phys[..., 1], phys[..., 2] = qin, qout
    net = qin - qout
    shifted = torch.cat([net[:, :1].expand(-1, lag), net[:, : t_len - lag]], 1) if lag else net
    level = 500 + ALPHA * torch.cumsum(shifted, 1)
    # level(t) must equal 500 + alpha * sum_{s < t} net(s - lag)
    level = torch.cat([torch.full((batch, 1), 500.0), level[:, :-1]], 1)
    phys[..., 0] = level
    phys[..., 3] = 800.0
    phys[..., 4] = 2  # MV302 open (actuator code)
    phys[..., 5] = 2
    phys[..., 6] = 1.0
    phys[..., 7] = 1.0
    centre = torch.tensor([600, 2, 1.5, 800, 0, 0, 1.0, 1.0])
    scale = torch.tensor([100, 1, 0.5, 50, 1, 1, 1.0, 1.0])
    actuator = torch.tensor([False, False, False, False, True, True, False, False])
    values = torch.where(actuator, phys, (phys - centre) / scale)
    return values, centre, scale, actuator


def make(lag=0, gate=False, **kw):
    values, centre, scale, actuator = plant_arrays(lag=lag)
    kw.setdefault("use_act", True)
    loss = PhysicsLoss(NODES, centre, scale, config(lag=lag, gate=gate), **kw)
    return loss, values, actuator


def hidden_block(values, channel, a=200, b=700):
    hidden = torch.zeros(values.shape, dtype=torch.bool)
    hidden[:, a:b, channel] = True
    return hidden


@pytest.mark.parametrize("lag", [0, 7])
def test_consistent_trajectory_has_near_zero_mass_residual(lag):
    loss, values, _ = make(lag=lag)
    present = torch.ones(values.shape, dtype=torch.bool)
    hidden = hidden_block(values, 0)
    mean = values.clone()  # perfect reconstruction
    mass, _, parts = loss(mean, values, present, hidden)
    assert mass.item() < 1e-6 and parts


def test_controlled_violation_gives_expected_penalty():
    loss, values, _ = make()
    present = torch.ones(values.shape, dtype=torch.bool)
    hidden = hidden_block(values, 0, 0, 1200)  # level hidden everywhere
    mean = values.clone()
    offset_mm = 6.0  # = 3 scale units: Huber(3) = 3 - 0.5 = 2.5 for windows touching a jump
    mean[:, 600:, 0] += offset_mm / 100.0  # standardized level scale is 100 mm
    phys = loss.reconstruct(mean, values, present & ~hidden)
    for name, h, z, valid in loss.mass_residuals(phys, hidden, present & ~hidden, values):
        crossing = z[valid].abs() > 1e-3
        assert torch.allclose(z[valid][crossing].abs(), torch.tensor(3.0), atol=1e-3)
    mass, _, _ = loss(mean, values, present, hidden)
    assert mass.item() > 0


def test_residual_signs_inflow_and_outflow():
    loss, values, _ = make()
    present = torch.ones(values.shape, dtype=torch.bool)
    for channel, sign in ((1, -1.0), (2, +1.0)):  # more inflow -> level change too small (r<0)
        hidden = hidden_block(values, channel)
        mean = values.clone()
        mean[:, 200:700, channel] += 0.5  # standardized flow units (scale 1 or 0.5)
        phys = loss.reconstruct(mean, values, present & ~hidden)
        for _, _, z, valid in loss.mass_residuals(phys, hidden, present & ~hidden, values):
            inside = z[valid]
            assert (torch.sign(inside[inside.abs() > 1e-4]) == sign).all()


def test_visible_entries_come_from_observations():
    loss, values, _ = make()
    present = torch.ones(values.shape, dtype=torch.bool)
    hidden = hidden_block(values, 0)
    mean = values.clone()
    tampered = mean.clone()
    tampered[~hidden] = 1e6  # predictions at visible entries must be ignored
    a = loss(mean, values, present, hidden)
    b = loss(tampered, values, present, hidden)
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])


def test_engineering_units_conversion():
    loss, values, _ = make()
    present = torch.ones(values.shape, dtype=torch.bool)
    phys = loss.reconstruct(values, values, present)
    assert torch.allclose(phys[..., 0], values[..., 0] * 100 + 600)
    assert phys[..., 0].min() > 400  # back in mm


def test_gradients_reach_hidden_values_only_and_coefficients_are_fixed():
    loss, values, _ = make(gate=True)
    assert list(loss.parameters()) == []  # alpha, b, scales are buffers
    present = torch.ones(values.shape, dtype=torch.bool)
    hidden = hidden_block(values, 0) | hidden_block(values, 1, 300, 400)
    mean = (values + 0.01 * torch.randn_like(values)).requires_grad_(True)
    mass, act, _ = loss(mean, values, present, hidden)
    (mass + act).backward()
    grad = mean.grad
    assert torch.isfinite(grad).all()
    assert grad[hidden].abs().sum() > 0
    assert grad[~hidden].abs().sum() == 0


def test_windows_without_hidden_entries_or_with_hidden_gate_are_excluded():
    loss, values, _ = make(gate=True)
    present = torch.ones(values.shape, dtype=torch.bool)
    none_hidden = torch.zeros(values.shape, dtype=torch.bool)
    mass, act, parts = loss(values.clone(), values, present, none_hidden)
    assert mass.item() == 0 and act.item() == 0 and not parts
    hidden = hidden_block(values, 3) | hidden_block(values, 4)  # LIT401 and its gate hidden
    _, _, parts = loss(values.clone(), values, present, hidden)
    assert not any(k.startswith("mass/T401") for k in parts)
    hidden = hidden_block(values, 3)  # gate visible -> T401 windows count
    _, _, parts = loss(values.clone(), values, present, hidden)
    assert any(k.startswith("mass/T401") for k in parts)


def test_actuator_step_response_delay_and_time_constant():
    loss, values, _ = make()
    rel = loss.relations[0]
    vals = values.clone()
    vals[..., 5] = 1
    vals[:, 400:, 5] = 2  # MV101 opens at t = 400
    visible = torch.ones(vals.shape, dtype=torch.bool)
    q, defined = loss.actuator_prediction(vals, visible, rel)
    assert torch.allclose(q[:, 404], torch.zeros(2))  # still off within the 5 s delay
    k = 405 + 9  # one time constant after the delay
    assert abs(q[0, k].item() / 2.5 - (1 - (1 - 0.1) ** 10)) < 0.02
    assert q[0, 405 + 80].item() == pytest.approx(2.5, rel=0.02)
    assert not defined[:, : 5 + 80 - 1].any() and defined[:, 5 + 80 :].all()


def test_missing_actuators_create_no_penalty():
    loss, values, _ = make()
    present = torch.ones(values.shape, dtype=torch.bool)
    hidden = hidden_block(values, 1) | hidden_block(values, 5, 0, 1200)  # FIT101 and MV101
    loss.use_mass = False
    mean = values.clone()
    mean[..., 1] += 5.0
    _, act, parts = loss(mean, values, present, hidden)
    assert act.item() == 0 and not any(k.startswith("act/") for k in parts)
    hidden = hidden_block(values, 1)  # MV101 visible -> penalty
    _, act, _ = loss(mean, values, present, hidden)
    assert act.item() > 0


def test_zero_weights_recover_the_original_objective():
    base = torch.tensor(1.2345, requires_grad=True)
    mass = torch.tensor(float("nan"))
    act = torch.tensor(float("inf"))
    total = physics_objective(base, mass, act, 0.0, 0.0)
    assert total is base
    total = physics_objective(base, torch.tensor(2.0), torch.tensor(3.0), 0.5, 0.1)
    assert total.item() == pytest.approx(1.2345 + 1.0 + 0.3)


def test_losses_finite_for_random_inputs():
    loss, values, _ = make(gate=True)
    present = torch.ones(values.shape, dtype=torch.bool)
    hidden = torch.rand(values.shape) < 0.3
    mean = (100 * torch.randn_like(values)).requires_grad_(True)
    mass, act, _ = loss(mean, values, present, hidden)
    (mass + act).backward()
    assert math.isfinite(mass.item()) and math.isfinite(act.item())
    assert torch.isfinite(mean.grad).all()
