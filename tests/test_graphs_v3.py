"""Graph construction (S4/S5/random controls), group-node masking, v3 metrics and audit maths."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from swat_gapfill.edge_usefulness import (
    eta_squared,
    fold_sse,
    gain_summary,
    gap_design,
    gap_starts,
    lag_corr_fft,
)
from swat_gapfill.gnn.data import graph_edges, load_relations, role_preserving_rewire
from swat_gapfill.gnn.masking import build_inputs
from swat_gapfill.gnn.stats import cell_metrics, endpoint, paired_block_bootstrap

ROOT = Path(__file__).resolve().parents[1]
S2_NODES = ROOT / "reports/swat/graph-s2-data/S2/nodes.csv"
S4_DIR = ROOT / "reports/swat/graph-s4-physical"
needs_graphs = pytest.mark.skipif(not (S4_DIR / "S5/edges.csv").exists(), reason="graphs not built")


def nodes():
    return pd.read_csv(S2_NODES)


# ------------------------------------------------------------------ graph construction


@needs_graphs
@pytest.mark.parametrize("graph", ["S4", "S5", "S2bw"])
def test_all_scenarios_share_the_node_set(graph):
    assert pd.read_csv(S4_DIR / graph / "nodes.csv").equals(nodes())


@needs_graphs
def test_s4_edges_are_documented_active_and_typed():
    s4 = graph_edges("S4")
    doc = pd.read_csv(S4_DIR / "s4_documented_edges.csv")
    evidence = s4[s4.relation != "group_membership"]
    assert set(evidence.relation) <= {
        "physical_transport",
        "tank_storage",
        "control",
        "actuator_to_sensor",
    }
    included = doc[doc.included]
    assert set(evidence.edge_id) == set(included.edge_id)
    assert included.documentation.str.len().min() > 0
    assert not included.exclusion_reason.fillna("").str.len().any()
    # no edge touches a channel that is constant in training
    table = nodes().set_index("node")
    for c in set(evidence.source) | set(evidence.target):
        if table.loc[c, "kind"] != "actuator_group":
            assert table.loc[c, "varies_in_train"], c


@needs_graphs
def test_s5_is_the_union_of_s2_and_s4():
    groups = {"AG_transfer": ["P101", "MV201", "P203"], "AG_backwash": ["MV301", "P602"]}

    def pairs(edges):
        out = set()
        for e in edges[edges.relation != "group_membership"].itertuples():
            for a in groups.get(e.source, [e.source]):
                for b in groups.get(e.target, [e.target]):
                    out.add(frozenset((a, b)))
        return out

    s2, s4, s5 = (pairs(graph_edges(g)) for g in ("S2", "S4", "S5"))
    assert s5 == s2 | s4
    s5_edges = graph_edges("S5")
    assert set(s5_edges.provenance) <= {"statistical", "documented", "both", "representation"}
    assert len(s5_edges) == len(s5_edges.drop_duplicates(["source", "target"]))


@needs_graphs
def test_role_preserving_random_control():
    edges = graph_edges("S5")
    kinds = dict(zip(nodes().node, nodes().kind))
    rand = role_preserving_rewire(edges, np.random.default_rng(0))
    assert len(rand) == len(edges)
    member = edges.relation == "group_membership"
    assert rand[member].equals(edges[member])
    for relation in edges.relation.unique():
        a, b = edges[edges.relation == relation], rand[rand.relation == relation]
        assert sorted(a.source) == sorted(b.source)  # out-degree per relation
        assert sorted(a.target) == sorted(b.target)  # in-degree per relation
        role_a = sorted(zip(a.source.map(kinds), a.target.map(kinds)))
        role_b = sorted(zip(b.source.map(kinds), b.target.map(kinds)))
        assert role_a == role_b
    assert (rand.source != rand.target).all()

    def unique_pairs(e):
        return len({frozenset(p) for p in e[["source", "target"]].to_numpy()})

    assert unique_pairs(rand) >= unique_pairs(edges)  # no new duplicate pairs
    changed = (rand.target != edges.target)[~member].mean()
    assert changed > 0.6
    assert (
        load_relations("R-S5-0", list(nodes().node)).keys()
        == load_relations("S5", list(nodes().node)).keys()
    )


def test_group_nodes_carry_no_member_information():
    """Group nodes have no measurement: their inputs cannot depend on member values/masks."""
    torch.manual_seed(0)
    b, t, n = 2, 30, 6  # nodes 0-2 sensors, 3-4 actuators, 5 a group node
    values = torch.randn(b, t, n)
    actuator = torch.tensor([False, False, False, True, True, False])
    values[..., 3:5] = torch.randint(0, 3, (b, t, 2)).float()
    values[..., 5] = 0
    present = torch.ones(b, t, n, dtype=torch.bool)
    present[..., 5] = False  # as in load_plant: groups are never measured
    hidden = torch.zeros_like(present)
    f1, s1 = build_inputs(values, present, hidden, actuator, offline=False, anchor=True)
    tampered = values.clone()
    tampered[..., 3:5] = 2 - tampered[..., 3:5]
    hidden2 = hidden.clone()
    hidden2[:, 10:20, 3:5] = True
    f2, s2 = build_inputs(tampered, present, hidden2, actuator, offline=False, anchor=True)
    assert torch.equal(f1[..., 5, :], f2[..., 5, :]) and torch.equal(s1[..., 5], s2[..., 5])
    assert torch.all(f1[..., 5, 1] == 0)  # never visible


# ------------------------------------------------------------------ v3 metrics


def toy_sums(errors):
    """errors: dict (scenario, block, node) -> array of errors."""
    rows = []
    for (s, blk, node), e in errors.items():
        e = np.asarray(e, float)
        rows.append([s, blk, node, len(e), np.abs(e).sum(), (e**2).sum(), len(e), 0] + [0] * 6)
    cols = ["scenario", "block", "node", "count", "abs", "sq", "covered", "width"]
    return pd.DataFrame(rows, columns=cols + ["n2", "sp", "st", "spp", "stt", "spt"])


def test_endpoint_is_macro_nrmse_over_scenario_and_channel():
    sums = toy_sums(
        {
            ("block300", 0, "LIT101"): [1, -1],
            ("block300", 1, "LIT101"): [3],
            ("block900", 0, "FIT101"): [2, 2],
            ("block900", 0, "AIT201"): [100],
        }
    )
    lit = np.sqrt((1 + 1 + 9) / 3)
    assert endpoint(sums, ["LIT101", "FIT101"], ("block300", "block900")) == pytest.approx(
        (lit + 2) / 2
    )
    assert endpoint(sums, ["LIT101"], ("block300",), "nmae") == pytest.approx(5 / 3)
    cells = cell_metrics(sums)
    assert cells.set_index(["scenario", "node"]).loc[("block300", "LIT101"), "nrmse"] == (
        pytest.approx(lit)
    )


def test_paired_bootstrap_zero_for_identical_models_and_sign():
    rng = np.random.default_rng(0)
    errors = {("block900", k, "LIT101"): rng.normal(size=20) for k in range(10)}
    a = toy_sums(errors)
    r = paired_block_bootstrap(a, a, ["LIT101"], ("block900",), draws=200)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
    b = toy_sums({k: 0.5 * v for k, v in errors.items()})
    r = paired_block_bootstrap(a, b, ["LIT101"], ("block900",), draws=500)
    assert r["diff"] < 0 and r["ci_high"] < 0 and r["p_b_better"] == 1


def test_noact_cases_hide_actuators_but_score_only_the_sensor():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ev3", ROOT / "scripts/evaluate_v3.py")
    ev3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev3)

    class Plant:
        pass

    p = Plant()
    p.nodes = ["S1", "S2", "A1", "A2", "G"]
    p.scored = np.array([True, True, False, False, False])
    p.actuator = np.array([False, False, True, True, False])
    p.stages = np.array([1, 2, 1, 2, 0])
    p.periods = {"val": (0, 3 * 3600)}
    cases = ev3.v3_cases(p)
    noact = cases[cases.scenario == "block900_noact"]
    even = cases[cases.scenario == "block900_even"]
    assert len(noact) == len(even) > 0
    assert (noact.t0.to_numpy() == even.t0.to_numpy()).all()
    assert all({"2", "3"} <= set(c.split()) for c in noact.nodes)
    assert cases.block.between(0, 2).all()


# ------------------------------------------------------------------ audit maths


def test_lag_corr_fft_finds_a_known_lag():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    b = np.roll(a, 7) + 0.1 * rng.normal(size=5000)  # b(t) = a(t - 7): a leads by 7
    r = lag_corr_fft(a, b, 20)
    assert np.argmax(r) - 20 == 7 and r.max() > 0.9


def test_eta_squared():
    states = np.repeat([1, 2], 50)
    assert eta_squared(states.astype(float), states) == pytest.approx(1.0)
    assert np.isnan(eta_squared(np.arange(10.0), np.ones(10)))


def test_gap_design_is_causal_and_gain_detects_a_useful_source():
    rng = np.random.default_rng(2)
    n = 20000
    flow = np.cumsum(rng.normal(size=n)) * 0.01
    level = np.cumsum(flow) * 0.01 + 0.01 * rng.normal(size=n)  # level integrates flow
    noise = rng.normal(size=n)
    blocks = np.minimum(np.arange(n) * 4 // n, 3)
    starts = gap_starts(n, blocks, 300, 100)
    d_level = gap_design(level, "sensor", starts, 300, 10)
    # causal: changing the series after the last prediction time leaves features unchanged
    later = flow.copy()
    later[starts.max() + 300 :] += 100
    d1, d2 = (
        gap_design(flow, "sensor", starts, 300, 10),
        gap_design(later, "sensor", starts, 300, 10),
    )
    assert np.allclose(d1["change"], d2["change"]) and np.allclose(d1["integral"], d2["integral"])
    fold = np.repeat(blocks[starts], 30)
    y = d_level["change"]
    base = np.column_stack([d_level["h"], d_level["slope_h"]])
    sse0, _ = fold_sse(base, y, fold)
    good, _ = fold_sse(np.column_stack([base, d1["change"], d1["integral"]]), y, fold)
    dn = gap_design(noise, "sensor", starts, 300, 10)
    bad, _ = fold_sse(np.column_stack([base, dn["change"], dn["integral"]]), y, fold)
    assert gain_summary(good, sse0)[0] > 0.3
    assert abs(gain_summary(bad, sse0)[0]) < 0.02


def test_full_graph_edge_removal_only_drops_backwash_fit601_pairs():
    names = list(nodes().node)
    full, cut = (
        load_relations("S1-full", names)["full"],
        load_relations("S1-full-xbw", names)["full"],
    )
    diff = np.argwhere(full & ~cut)
    k = names.index("FIT601")
    assert len(diff) == 8 and (cut <= full).all()
    assert all(k in pair for pair in diff)
