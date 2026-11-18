import csv
from pathlib import Path

import numpy as np
import pytest

from swat_gapfill.graph import read_csv, write_graph
from swat_gapfill.official_graph import (
    build_official_graph,
    dump_csv,
    statistical_decision,
    validate_graph,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def candidate(**updates):
    return {
        "source": "FIT101",
        "target": "FIT201",
        "pair_type": "sensor_sensor",
        "lag_source": "FIT101",
        "lag_target": "FIT201",
        "review_flags": "stable_change_association",
        "lag_stability_valid_blocks": "23",
        "lag_stability_sign_agreement": "1",
        "lag_stability_median_r": "0.4",
        "lag_search_boundary": "False",
        "conditional_sign_reversals": "0",
        "best_change_lag_seconds": "8",
        **updates,
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"conditional_sign_reversals": "1"},
        {"conditional_sign_reversals": ""},
        {"lag_search_boundary": "True"},
        {"lag_stability_valid_blocks": "9"},
        {"lag_stability_valid_blocks": ""},
        {"lag_stability_sign_agreement": "0.79"},
        {"lag_stability_median_r": "0.14"},
        {"review_flags": ""},
    ],
)
def test_uncertain_statistics_not_promoted(updates):
    assert statistical_decision(candidate(**updates)) != "selected"


def test_negative_association_is_eligible():
    assert statistical_decision(candidate(lag_stability_median_r="-0.4")) == "selected"


def test_official_graph_preserves_provenance_and_original_inputs(tmp_path, monkeypatch):
    review = tmp_path / "review"
    review.mkdir()
    observed = [
        {
            "channel": r["channel"],
            "observed_reference": 495000,
            "reference_unique": 10 if r["kind"] == "sensor" else 1,
        }
        for r in read_csv(CONFIGS / "graph_nodes.csv")
    ]
    dump_csv(review / "all_51_node_reviews.csv", observed)
    catalogue = tmp_path / "pairs.csv"
    dump_csv(
        catalogue,
        [
            candidate(),
            candidate(
                source="FIT301",
                target="FIT601",
                lag_source="FIT301",
                lag_target="FIT601",
                conditional_sign_reversals="1",
            ),
        ],
    )
    before = {p.name: p.read_bytes() for p in CONFIGS.glob("*.csv")}
    graph, decisions = build_official_graph(CONFIGS, review, catalogue)
    assert validate_graph(graph)["validated"]
    assert len(graph["selected_relationships"]) == 39
    assert len(graph["statistical_relationships"]) == 1
    assert len(graph["message_edges"]) == 159
    assert graph == build_official_graph(CONFIGS, review, catalogue)[0]
    assert len(decisions) == 2 and decisions[1]["graph_decision"] != "selected"
    assert not {"C018", "C019", "C020", "C021", "C039"} & {
        r["connection_id"] for r in graph["selected_relationships"]
    }
    assert all("training_unique" not in n for n in graph["nodes"])
    assert before == {p.name: p.read_bytes() for p in CONFIGS.glob("*.csv")}
    documentary, _ = build_official_graph(CONFIGS, review, catalogue, "documentary")
    assert not documentary["statistical_relationships"]
    # Check array serialization independently of the expensive plot renderer.
    import swat_gapfill.graph_plot

    monkeypatch.setattr(swat_gapfill.graph_plot, "plot_grouped", lambda *args: None)
    write_graph(graph, tmp_path / "export")
    with np.load(tmp_path / "export" / "graph_arrays.npz", allow_pickle=False) as arrays:
        assert arrays["edge_index"].shape == (2, 159)
        assert arrays["target_mask"].sum() == 25
        assert arrays["node_names"].shape == (55,)
    with (tmp_path / "export" / "message_edges.csv").open() as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == 159
