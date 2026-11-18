import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from swat_gapfill.cosine import cosine_matrix, cosine_stability
from swat_gapfill.data_first_graph import build_data_first, select_pair
from swat_gapfill.graph import build_graph

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "configs/data_first_graph_policy.json").read_text())


def pair(**updates):
    return {
        "source": "FIT101",
        "target": "FIT201",
        "lag_source": "FIT101",
        "lag_target": "FIT201",
        "best_change_r": 0.4,
        "lag_block_median": 0.3,
        "lag_valid_blocks": 23,
        "lag_sign_agreement": 1.0,
        "lag_search_boundary": False,
        "conditional_sign_reversals": 0.0,
        "centered_level_cosine": 0.9,
        "cosine_block_median": 0.85,
        "cosine_valid_blocks": 23,
        "cosine_sign_agreement": 1.0,
        **updates,
    }


def test_centered_cosine_is_pearson_and_raw_offsets_can_mislead():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    y = np.array([1.0, -2.0, 2.0, -2.0, 1.0])
    data = np.column_stack([x, y]) + 1000
    assert cosine_matrix(data)[0, 1] > 0.999
    assert abs(cosine_matrix(data, center=True)[0, 1]) < 1e-12
    np.testing.assert_allclose(
        cosine_matrix(data, center=True), np.corrcoef(data, rowvar=False), atol=1e-12
    )
    np.testing.assert_allclose(cosine_matrix(data), cosine_matrix(data * [2, 100]), atol=1e-12)


def test_zero_energy_is_undefined_and_blocks_use_local_centering():
    data = np.column_stack([np.ones(8), np.arange(8)])
    assert np.isnan(cosine_matrix(data, center=True)[0]).all()
    assert np.isnan(cosine_matrix(np.zeros((8, 2)))).all()
    blocks = cosine_stability(
        np.column_stack([np.arange(8), -np.arange(8)]), block_size=3, min_block_samples=2
    )
    assert blocks.shape == (3, 2, 2)
    np.testing.assert_allclose(blocks[:, 0, 1], -1)
    with pytest.raises(ValueError, match="finite"):
        cosine_matrix([[1, np.nan], [2, 3]])


def test_selection_is_or_not_double_voting_and_flags_veto():
    both = select_pair(pair(), POLICY)
    assert both["lag_selected"] and both["cosine_selected"]
    cosine_only = select_pair(pair(lag_block_median=0.01), POLICY)
    assert not cosine_only["lag_selected"] and cosine_only["cosine_selected"]
    assert not any(
        select_pair(pair(conditional_sign_reversals=1), POLICY)[key]
        for key in ["lag_selected", "cosine_selected"]
    )
    assert not select_pair(pair(lag_block_median=np.nan), POLICY)["lag_selected"]
    assert not select_pair(pair(cosine_valid_blocks=9), POLICY)["cosine_selected"]


def test_real_data_only_intermediate_has_no_documentary_or_factor_leakage():
    # Use the historical builder only as a structural template; selection uses the supplied statistics.
    template = build_graph(ROOT / "configs", "conservative")
    original = deepcopy(template)
    data, augmented, audit = build_data_first(template, [pair()], POLICY)
    assert template == original
    assert not data["constraint_groups"] and not data["selected_relationships"]
    assert all(n["node_type"] != "constraint_context" for n in data["nodes"])
    assert {e["basis"] for e in data["message_edges"]} == {"architecture", "statistical"}
    assert len(data["statistical_relationships"]) == 1
    assert sum(e["basis"] == "statistical" for e in data["message_edges"]) == 2
    assert len(augmented["constraint_groups"]) == 4
    assert augmented["selected_relationships"] == template["selected_relationships"]
    assert audit[0]["selected"]
    for graph in [data, augmented]:
        assert all(
            e["source"] < len(graph["nodes"]) and e["target"] < len(graph["nodes"])
            for e in graph["message_edges"]
        )
        assert all(not e["loss_enabled"] for e in graph["message_edges"])


def test_duplicate_pairs_cannot_create_extra_messages():
    template = build_graph(ROOT / "configs", "conservative")
    with pytest.raises(ValueError, match="Duplicate"):
        build_data_first(template, [pair(), pair()], POLICY)
