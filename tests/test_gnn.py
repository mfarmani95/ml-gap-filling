import numpy as np
import pandas as pd
import pytest
import torch

from swat_gapfill.gnn.data import MISSING_STATE, _degree_preserving_rewire, relation_tensor
from swat_gapfill.gnn.evaluate import Accumulator, baseline_fill
from swat_gapfill.gnn.masking import (
    EDGE_MARGIN,
    build_inputs,
    case_mask,
    eval_cases,
    sample_train_masks,
    time_since_visible,
)
from swat_gapfill.gnn.model import SpatioTemporalImputer, imputation_loss


def toy(batch=2, window=40, nodes=5):
    torch.manual_seed(0)
    values = torch.randn(batch, window, nodes)
    actuator = torch.tensor([False, False, False, True, True])
    values[..., actuator] = torch.randint(0, 3, (batch, window, 2)).float()
    present = torch.ones(batch, window, nodes, dtype=torch.bool)
    return values, present, actuator


def test_hidden_values_never_reach_inputs():
    values, present, actuator = toy()
    hidden = torch.zeros_like(present)
    hidden[:, 10:20, [0, 3]] = True
    f1, s1 = build_inputs(values, present, hidden, actuator)
    tampered = values.clone()
    tampered[hidden] = 1e6
    f2, s2 = build_inputs(tampered, present, hidden, actuator)
    assert torch.equal(f1, f2) and torch.equal(s1, s2)
    assert torch.all(s1[:, 10:20, 3] == MISSING_STATE)
    assert torch.all(f1[:, 10:20, 0, 1] == 0)  # visible flag off


def test_online_inputs_have_no_future_timing():
    values, present, actuator = toy()
    hidden = torch.zeros_like(present)
    hidden[:, 10:20, 0] = True
    features, _ = build_inputs(values, present, hidden, actuator, offline=False)
    assert torch.all(features[..., 3] == 0)


def test_time_since_visible():
    visible = torch.tensor([[1, 0, 0, 1, 0]], dtype=torch.bool)[..., None]
    assert time_since_visible(visible)[0, :, 0].tolist() == [0, 1, 2, 0, 1]
    assert time_since_visible(visible, reverse=True)[0, :, 0].tolist() == [0, 2, 1, 0, 5]


def test_linear_and_locf_baselines():
    values = torch.tensor([[0.0, 9, 9, 3.0]])[..., None]
    visible = torch.tensor([[1, 0, 0, 1]], dtype=torch.bool)[..., None]
    linear = baseline_fill("linear", values * visible, visible)[0, :, 0]
    assert linear.tolist() == pytest.approx([0, 1, 2, 3])
    locf = baseline_fill("locf", values * visible, visible)[0, :, 0]
    assert locf.tolist() == pytest.approx([0, 0, 0, 3])


def test_eval_cases_deterministic_and_keep_context():
    scored = np.array([True, True, False])
    stage = np.array([1, 2, 2])
    a = eval_cases((0, 4000), 1800, 600, np.flatnonzero(scored), [1, 2], stage, seed=1)
    b = eval_cases((0, 4000), 1800, 600, np.flatnonzero(scored), [1, 2], stage, seed=1)
    pd.testing.assert_frame_equal(a, b)
    blocks = a[a.scenario != "point"]
    assert (blocks.t0 >= EDGE_MARGIN).all() and (blocks.t1 <= 1800 - EDGE_MARGIN).all()
    mask = case_mask(a.iloc[0], 1800, 3, scored)
    assert mask.sum() == a.iloc[0].t1 - a.iloc[0].t0


def test_train_masks_only_touch_scored_or_stage_members():
    scored = np.array([True, True, False, False, False])
    stage = np.array([1, 1, 2, 2, 0])  # node 4 is a group node without a stage
    gen = torch.Generator().manual_seed(0)
    mask = sample_train_masks(16, 200, scored, stage, torch.device("cpu"), gen)
    assert mask.any()
    assert not mask[..., 4].any()


def test_rewire_keeps_degrees_and_labels():
    edges = pd.DataFrame(
        {
            "source": list("abcdef"),
            "target": list("bcdefa"),
            "relation": ["r1", "r1", "r2", "r2", "r3", "r3"],
        }
    )
    out = _degree_preserving_rewire(edges, np.random.default_rng(0))
    degree = lambda e: pd.concat([e.source, e.target]).value_counts().sort_index()  # noqa: E731
    pd.testing.assert_series_equal(degree(edges), degree(out))
    assert (out.relation == edges.relation).all()
    assert not (out.source == out.target).any()


def test_model_shapes_offline():
    n, window = 5, 40
    relations = relation_tensor({"r": np.ones((n, n), bool) & ~np.eye(n, dtype=bool)}, n)
    model = SpatioTemporalImputer(
        n, relations, window, patch=10, dim=16, heads=2, layers=2, dropout=0.0
    ).eval()
    values, present, actuator = toy(1, window, n)
    f, s = build_inputs(values, present, torch.zeros_like(present), actuator)
    mean, log_var = model(f, s)
    assert mean.shape == (1, window, n) and log_var.shape == (1, window, n)


@pytest.mark.parametrize("cut", [13, 20, 29])  # inside a patch, at a boundary, patch end
def test_online_model_is_strictly_causal_per_second(cut):
    from swat_gapfill.gnn.model import CausalImputer

    torch.manual_seed(0)
    n, window = 5, 40
    relations = relation_tensor({"r": np.ones((n, n), bool) & ~np.eye(n, dtype=bool)}, n)
    model = CausalImputer(
        n, relations, window, patch=10, dim=16, heads=2, layers=2, dropout=0.0
    ).eval()
    values, present, actuator = toy(1, window, n)
    f, s = build_inputs(values, present, torch.zeros_like(present), actuator, offline=False)
    mean, log_var = model(f, s)
    f2, s2 = f.clone(), s.clone()
    f2[:, cut + 1 :] = torch.randn_like(f2[:, cut + 1 :]) * 5  # change only the future
    s2[:, cut + 1 :] = 3 - s2[:, cut + 1 :]
    mean2, log_var2 = model(f2, s2)
    assert torch.allclose(mean[:, : cut + 1], mean2[:, : cut + 1], atol=1e-5)
    assert torch.allclose(log_var[:, : cut + 1], log_var2[:, : cut + 1], atol=1e-5)
    assert not torch.allclose(mean[:, cut + 1 :], mean2[:, cut + 1 :])


def test_online_uses_neighbours_at_the_same_second():
    from swat_gapfill.gnn.model import CausalImputer

    torch.manual_seed(0)
    n, window = 5, 40
    relations = relation_tensor({"r": np.ones((n, n), bool) & ~np.eye(n, dtype=bool)}, n)
    model = CausalImputer(
        n, relations, window, patch=10, dim=16, heads=2, layers=1, dropout=0.0
    ).eval()
    values, present, actuator = toy(1, window, n)
    f, s = build_inputs(values, present, torch.zeros_like(present), actuator, offline=False)
    f2 = f.clone()
    f2[:, 23, 1, 0] += 3.0  # neighbour reading at second 23 only
    assert not torch.allclose(model(f, s)[0][:, 23, 0], model(f2, s)[0][:, 23, 0])


def test_offline_weights_transfer_to_online():
    from swat_gapfill.gnn.model import CausalImputer

    n, window = 5, 40
    relations = relation_tensor({}, n)
    offline = SpatioTemporalImputer(n, relations, window, patch=10, dim=16, heads=2, layers=2)
    online = CausalImputer(n, relations, window, patch=10, dim=16, heads=2, layers=2)
    loaded, skipped = online.load_offline(offline.state_dict())
    assert "blocks.0.time_attn.in_proj_weight" in loaded and "patch_embed.weight" in loaded
    assert set(skipped) == {"head.weight", "head.bias", "norm.weight", "norm.bias"}
    assert torch.equal(online.patch_embed.weight, offline.patch_embed.weight)


def test_no_edges_means_no_neighbour_information():
    n, window = 5, 20
    model = SpatioTemporalImputer(
        n, relation_tensor({}, n), window, patch=10, dim=16, heads=2, layers=2, dropout=0.0
    ).eval()
    values, present, actuator = toy(1, window, n)
    f, s = build_inputs(values, present, torch.zeros_like(present), actuator)
    mean, _ = model(f, s)
    f2 = f.clone()
    f2[..., 1, 0] += 3.0  # change another node only
    mean2, _ = model(f2, s)
    assert torch.allclose(mean[..., 0], mean2[..., 0], atol=1e-5)


def test_loss_only_counts_weighted_entries():
    target = torch.zeros(1, 4, 2)
    mean = torch.tensor([[[1.0, 100], [1, 100], [1, 100], [1, 100]]])
    weight = torch.tensor([[[1.0, 0], [1, 0], [1, 0], [1, 0]]])
    _, mse = imputation_loss(mean, torch.zeros_like(mean), target, weight)
    assert mse.item() == pytest.approx(1.0)


def test_accumulator_macro_inputs():
    acc = Accumulator(["a", "b"])
    hidden = torch.tensor([[[True, False], [True, True]]])
    error = torch.tensor([[[1.0, 5.0], [3.0, -2.0]]])
    acc.add("s", hidden, error, std=torch.ones_like(error))
    table = acc.table().set_index("node")
    assert table.loc["a", "mae"] == pytest.approx(2.0)
    assert table.loc["b", "mae"] == pytest.approx(2.0)
    assert table.loc["a", "coverage90"] == pytest.approx(0.5)


def test_sparse_and_dense_relational_attention_agree():
    from swat_gapfill.gnn.model import RelationalAttention

    torch.manual_seed(1)
    n = 7
    rng = np.random.default_rng(0)
    rels = {f"r{k}": (rng.random((n, n)) < 0.3) & ~np.eye(n, dtype=bool) for k in range(3)}
    relations = relation_tensor(rels, n)
    dense = RelationalAttention(16, 2, relations, mode="dense")
    sparse = RelationalAttention(16, 2, relations, mode="sparse")
    sparse.load_state_dict(dense.state_dict())
    x = torch.randn(5, n, 16, requires_grad=True)
    out_d, out_s = dense(x), sparse(x)
    assert torch.allclose(out_d, out_s, atol=1e-5)
    (g_d,) = torch.autograd.grad(out_d.sum(), x)
    (g_s,) = torch.autograd.grad(out_s.sum(), x)
    assert torch.allclose(g_d, g_s, atol=1e-5)


def _v2(causal, n=5, window=40, layers=2):
    from swat_gapfill.gnn.model import GapImputerV2

    relations = relation_tensor({"r": np.ones((n, n), bool) & ~np.eye(n, dtype=bool)}, n)
    return GapImputerV2(
        n, relations, window, causal=causal, patch=10, dim=16, heads=2, layers=layers, dropout=0.0
    ).eval()


def test_v2_untrained_reproduces_the_anchor():
    values, present, actuator = toy()
    hidden = torch.zeros_like(present)
    hidden[:, 12:30, 1] = True
    for causal in (False, True):
        f, s = build_inputs(values, present, hidden, actuator, offline=not causal, anchor=True)
        mean, _ = _v2(causal)(f, s)
        assert torch.allclose(mean, f[..., 4])


def test_online_anchor_is_carry_forward_and_offline_anchor_interpolates():
    values = torch.zeros(1, 6, 1)
    values[0, :, 0] = torch.tensor([0.0, 9, 9, 9, 9, 5.0])
    present = torch.ones(1, 6, 1, dtype=torch.bool)
    hidden = torch.zeros_like(present)
    hidden[0, 1:5, 0] = True
    actuator = torch.tensor([False])
    on, _ = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    off, _ = build_inputs(values, present, hidden, actuator, offline=True, anchor=True)
    assert on[0, :5, 0, 4].tolist() == pytest.approx([0, 0, 0, 0, 0])
    assert off[0, :, 0, 4].tolist() == pytest.approx([0, 1, 2, 3, 4, 5])


@pytest.mark.parametrize("cut", [13, 20, 29])
def test_v2_online_strictly_causal(cut):
    torch.manual_seed(0)
    model = _v2(True)
    for p in model.out_head.parameters():  # make the correction non-trivial
        torch.nn.init.normal_(p, std=0.5)
    values, present, actuator = toy(1, 40, 5)
    hidden = torch.zeros_like(present)
    hidden[:, 5:35, 0] = True
    f, s = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    values2 = values.clone()
    values2[:, cut + 1 :, :3] = torch.randn_like(values2[:, cut + 1 :, :3]) * 5
    hidden2 = hidden.clone()
    hidden2[:, cut + 1 :, 0] = False  # future visibility changes too
    f2, s2 = build_inputs(values2, present, hidden2, actuator, offline=False, anchor=True)
    m1, v1 = model(f, s)
    m2, v2 = model(f2, s2)
    assert torch.allclose(m1[:, : cut + 1], m2[:, : cut + 1], atol=1e-5)
    assert torch.allclose(v1[:, : cut + 1], v2[:, : cut + 1], atol=1e-5)


def test_v2_offline_weights_load_fully_into_online():
    offline, online = _v2(False), _v2(True)
    online.load_state_dict(offline.state_dict())  # strict: every parameter shape matches


def test_shape_metric():
    acc = Accumulator(["a"])
    t = torch.arange(30.0).view(1, 30, 1)
    truth = torch.sin(t / 3)
    hidden = torch.ones(1, 30, 1, dtype=torch.bool)
    acc.add("s", hidden, truth - truth)
    acc.add_shape("s", hidden, truth * 2 + 1, truth)
    assert acc.table().change_corr.iloc[0] == pytest.approx(1.0)
    acc2 = Accumulator(["a"])
    acc2.add("s", hidden, truth - truth)
    acc2.add_shape("s", hidden, -truth, truth)
    assert acc2.table().change_corr.iloc[0] == pytest.approx(-1.0)
