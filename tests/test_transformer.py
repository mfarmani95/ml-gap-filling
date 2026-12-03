import pytest
import torch

from swat_gapfill.gnn.masking import build_inputs
from swat_gapfill.gnn.model import imputation_loss
from swat_gapfill.gnn.transformer import TransformerImputer


def toy(batch=2, window=40, nodes=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    values = torch.randn(batch, window, nodes, generator=g)
    actuator = torch.tensor([False, False, False, True, True])
    values[..., actuator] = torch.randint(0, 3, (batch, window, 2), generator=g).float()
    present = torch.ones(batch, window, nodes, dtype=torch.bool)
    hidden = torch.zeros_like(present)
    hidden[:, 10:25, [0, 3]] = True
    return values, present, hidden, actuator


def make(causal, **kw):
    kw = {"hidden": 16, "layers": 2, "heads": 4, "dropout": 0.0, "coarse": 5, "skip": True, **kw}
    return TransformerImputer(5, causal=causal, **kw).eval()


def randomise_head(model):
    for p in model.head.parameters():
        torch.nn.init.normal_(p, std=0.5)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("coarse", [1, 5, 10])
def test_shapes_and_untrained_model_reproduces_anchor(causal, coarse):
    values, present, hidden, actuator = toy(window=43)  # 43 is not a multiple of 5 or 10
    features, states = build_inputs(
        values, present, hidden, actuator, offline=not causal, anchor=True
    )
    mean, log_var = make(causal, coarse=coarse)(features, states)
    assert mean.shape == log_var.shape == values.shape
    assert torch.allclose(mean, features[..., 4])  # zero-initialised output layer


@pytest.mark.parametrize("coarse", [1, 5])
def test_online_output_ignores_the_future(coarse):
    values, present, hidden, actuator = toy()
    model = make(True, coarse=coarse)
    randomise_head(model)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0  # sensor readings after t = 30 change (not actuators)
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=False, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert torch.allclose(m1[:, :30], m2[:, :30], atol=1e-5)
    assert not torch.allclose(m1[:, 30:], m2[:, 30:])


def test_offline_output_uses_the_future():
    values, present, hidden, actuator = toy()
    model = make(False)
    randomise_head(model)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=True, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=True, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert not torch.allclose(m1[:, 20:30], m2[:, 20:30])


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        TransformerImputer(5, causal=True, coarse=5, skip=False)  # online + coarse needs skip
    with pytest.raises(ValueError):
        TransformerImputer(5, causal=False, hidden=18, heads=4)  # not divisible by heads
    with pytest.raises(ValueError):
        TransformerImputer(5, causal=False, hidden=15, heads=3)  # odd width


@pytest.mark.parametrize("skip", [True, False])
def test_model_trains_a_step(skip):
    values, present, hidden, actuator = toy()
    features, states = build_inputs(values, present, hidden, actuator, anchor=True)
    model = TransformerImputer(5, causal=False, hidden=16, heads=4, coarse=5, skip=skip)
    mean, log_var = model(features, states)
    weight = (hidden & torch.tensor([True, True, True, False, False])).float()
    loss, _ = imputation_loss(mean, log_var, values, weight)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("kernel", [3, 5])
def test_online_with_local_conv_ignores_the_future(kernel):
    values, present, hidden, actuator = toy()
    model = make(True, coarse=5, local_kernel=kernel, pos_scale=0.1)
    randomise_head(model)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=False, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert torch.allclose(m1[:, :30], m2[:, :30], atol=1e-5)
    assert not torch.allclose(m1[:, 30:], m2[:, 30:])


def test_offline_with_local_conv_uses_the_future():
    values, present, hidden, actuator = toy()
    model = make(False, coarse=5, local_kernel=5, pos_scale=0.1)
    randomise_head(model)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=True, anchor=True)
    changed = values.clone()
    changed[:, 30:, :3] += 5.0
    f2, s2 = build_inputs(changed, present, hidden, actuator, offline=True, anchor=True)
    m1, _ = model(f1, s1)
    m2, _ = model(f2, s2)
    assert not torch.allclose(m1[:, 20:30], m2[:, 20:30])


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("kernel", [1, 3, 5])
def test_local_conv_keeps_shapes_and_untrained_anchor(causal, kernel):
    values, present, hidden, actuator = toy(window=43)
    features, states = build_inputs(
        values, present, hidden, actuator, offline=not causal, anchor=True
    )
    mean, _ = make(causal, coarse=5, local_kernel=kernel, pos_scale=0.1)(features, states)
    assert mean.shape == values.shape
    assert torch.allclose(mean, features[..., 4])


def test_even_local_kernel_is_rejected_offline_only():
    with pytest.raises(ValueError):
        TransformerImputer(5, causal=False, local_kernel=4)
    TransformerImputer(5, causal=True, local_kernel=4, coarse=5, skip=True)  # fine when causal


def test_local_conv_model_trains_a_step():
    values, present, hidden, actuator = toy()
    features, states = build_inputs(values, present, hidden, actuator, anchor=True)
    model = TransformerImputer(
        5, causal=False, hidden=16, heads=4, coarse=5, local_kernel=5, pos_scale=0.1
    )
    mean, log_var = model(features, states)
    weight = (hidden & torch.tensor([True, True, True, False, False])).float()
    loss, _ = imputation_loss(mean, log_var, values, weight)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())
