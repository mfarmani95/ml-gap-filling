"""Load trained runs (config + best checkpoint) for evaluation and plotting."""

import json
from pathlib import Path

import torch

from swat_gapfill.gnn.data import load_relations, relation_tensor
from swat_gapfill.gnn.model import CausalImputer, GapImputerV2, SpatioTemporalImputer

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"


def load_run(name, plant, device):
    directory = RUNS / name
    config = json.loads((directory / "config.json").read_text())
    relations = relation_tensor(load_relations(config["graph"], plant.nodes), len(plant.nodes))
    if config.get("model", "v1") == "v2":
        model = GapImputerV2(
            len(plant.nodes),
            relations,
            config["window"],
            causal=config.get("online", False),
            patch=config["patch"],
            dim=config["dim"],
            layers=config["layers"],
            refine_layers=config.get("refine_layers", 1),
        ).to(device)
        state = torch.load(directory / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.eval(), config
    builder = CausalImputer if config.get("online") else SpatioTemporalImputer
    model = builder(
        len(plant.nodes),
        relations,
        config["window"],
        patch=config["patch"],
        dim=config["dim"],
        layers=config["layers"],
    ).to(device)
    state = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.eval(), config


def model_fill(model):
    def fill(features, states, values, visible):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mean, log_var = model(features, states)
        return mean.float(), torch.exp(0.5 * log_var.float())

    return fill
