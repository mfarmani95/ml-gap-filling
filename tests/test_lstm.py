import pytest
import torch

from swat_gapfill.gnn.lstm import LSTMImputer
from swat_gapfill.gnn.masking import build_inputs
from swat_gapfill.gnn.model import imputation_loss


def toy(batch=2, window=40, nodes=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    values = torch.randn(batch, window, nodes, generator=g)
    actuator = torch.tensor([False, False, False, True, True])
    values[..., actuator] = torch.randint(0, 3, (batch, window, 2), generator=g).float()
    present = torch.ones(batch, window, nodes, dtype=torch.bool)
    hidden = torch.zeros_like(present)
    hidden[:, 10:25, [0, 3]] = True
    return values, present, hidden, actuator


@pytest.mark.parametrize("layout", ["joint", "independent"])
@pytest.mark.parametrize("causal", [True, False])
def test_shapes_and_untrained_model_reproduces_anchor(layout, causal):
    values, present, hidden, actuator = toy()
    features, states = build_inputs(
        values, present, hidden, actuator, offline=not causal, anchor=True
    )
    model = LSTMImputer(5, causal=causal, layout=layout, hidden=16, layers=2).eval()
    mean, log_var = model(features, states)
    assert mean.shape == log_var.shape == values.shape
    assert torch.allclose(mean, features[..., 4])  # zero-initialised head


@pytest.mark.parametrize("layout", ["joint", "independent"])
def test_online_output_ignores_the_future(layout):
    values, present, hidden, actuator = toy()
    model = LSTMImputer(5, causal=True, layout=layout, hidden=16, layers=2).eval()
    for p in model.head.parameters():  # make the output depend on the input
        torch.nn.init.normal_(p, std=0.5)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0  # sensor readings after t = 30 change (not actuators)
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=False, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert torch.allclose(m1[:, :30], m2[:, :30], atol=1e-6)
    assert not torch.allclose(m1[:, 30:], m2[:, 30:])


def test_offline_output_uses_the_future():
    values, present, hidden, actuator = toy()
    model = LSTMImputer(5, causal=False, layout="joint", hidden=16, layers=2).eval()
    for p in model.head.parameters():
        torch.nn.init.normal_(p, std=0.5)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=True, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=True, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert not torch.allclose(m1[:, 20:30], m2[:, 20:30])


def test_independent_layout_does_not_mix_nodes():
    values, present, hidden, actuator = toy()
    model = LSTMImputer(5, causal=False, layout="independent", hidden=16, layers=1).eval()
    for p in model.head.parameters():
        torch.nn.init.normal_(p, std=0.5)
    f1, s1 = build_inputs(values, present, hidden, actuator, anchor=True)
    changed = values.clone()
    changed[..., 1] += 3.0  # a different sensor
    f2, s2 = build_inputs(changed, present, hidden, actuator, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert torch.allclose(m1[..., 0], m2[..., 0], atol=1e-6)  # node 0 unaffected
    assert not torch.allclose(m1[..., 1], m2[..., 1])


def test_no_anchor_model_trains_a_step():
    values, present, hidden, actuator = toy()
    features, states = build_inputs(values, present, hidden, actuator, anchor=False)
    model = LSTMImputer(5, causal=False, layout="joint", hidden=16, n_features=4)
    mean, log_var = model(features, states)
    weight = (hidden & torch.tensor([True, True, True, False, False])).float()
    loss, _ = imputation_loss(mean, log_var, values, weight)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("layout", ["joint", "independent"])
@pytest.mark.parametrize("causal", [True, False])
def test_coarse_skip_shapes_and_untrained_model_reproduces_anchor(layout, causal):
    values, present, hidden, actuator = toy(window=43)  # 43 is not a multiple of 5
    features, states = build_inputs(
        values, present, hidden, actuator, offline=not causal, anchor=True
    )
    model = LSTMImputer(
        5, causal=causal, layout=layout, hidden=16, layers=1, coarse=5, skip=True
    ).eval()
    mean, log_var = model(features, states)
    assert mean.shape == log_var.shape == values.shape
    assert torch.allclose(mean, features[..., 4])


@pytest.mark.parametrize("layout", ["joint", "independent"])
def test_coarse_online_output_ignores_the_future(layout):
    values, present, hidden, actuator = toy()
    model = LSTMImputer(
        5, causal=True, layout=layout, hidden=16, layers=1, coarse=5, skip=True
    ).eval()
    for p in model.head.parameters():
        torch.nn.init.normal_(p, std=0.5)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=False, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert torch.allclose(m1[:, :30], m2[:, :30], atol=1e-6)
    assert not torch.allclose(m1[:, 30:], m2[:, 30:])


def test_coarse_offline_output_uses_the_future():
    values, present, hidden, actuator = toy()
    model = LSTMImputer(5, causal=False, hidden=16, layers=1, coarse=5, skip=True).eval()
    for p in model.head.parameters():
        torch.nn.init.normal_(p, std=0.5)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=True, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=True, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert not torch.allclose(m1[:, 20:30], m2[:, 20:30])


def test_online_coarse_without_skip_is_rejected():
    with pytest.raises(ValueError):
        LSTMImputer(5, causal=True, coarse=5, skip=False)


def test_skip_model_trains_a_step():
    values, present, hidden, actuator = toy()
    features, states = build_inputs(values, present, hidden, actuator, anchor=True)
    model = LSTMImputer(5, causal=False, hidden=16, layers=1, coarse=5, skip=True)
    mean, log_var = model(features, states)
    weight = (hidden & torch.tensor([True, True, True, False, False])).float()
    loss, _ = imputation_loss(mean, log_var, values, weight)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())
