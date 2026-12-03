"""Load trained runs (config + best checkpoint) for evaluation and plotting."""

import json
from pathlib import Path

import torch

from swat_gapfill.gnn.data import load_relations, relation_tensor
from swat_gapfill.gnn.lstm import LSTMImputer
from swat_gapfill.gnn.model import CausalImputer, GapImputerV2, SpatioTemporalImputer
from swat_gapfill.gnn.transformer import TransformerImputer

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"


def run_uses_anchor(config):
    """Whether a run's inputs include the baseline-anchor feature (v2 and LSTM runs)."""
    if config.get("model") in ("lstm", "transformer"):
        return bool(config.get("anchor", True))
    return config.get("model", "v1") == "v2"


def load_run(name, plant, device):
    directory = RUNS / name
    config = json.loads((directory / "config.json").read_text())
    if config.get("model") == "transformer":
        model = TransformerImputer(
            len(plant.nodes),
            causal=config.get("online", False),
            hidden=config["hidden"],
            layers=config["layers"],
            heads=config["heads"],
            dropout=config.get("dropout", 0.1),
            n_features=5 if run_uses_anchor(config) else 4,
            coarse=config.get("coarse", 10),
            skip=config.get("skip", True),
        ).to(device)
        state = torch.load(directory / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.eval(), config
    if config.get("model") == "lstm":
        model = LSTMImputer(
            len(plant.nodes),
            causal=config.get("online", False),
            layout=config["layout"],
            hidden=config["hidden"],
            layers=config["layers"],
            dropout=config.get("dropout", 0.1),
            n_features=5 if run_uses_anchor(config) else 4,
            coarse=config.get("coarse", 1),
            skip=config.get("skip", False),
        ).to(device)
        state = torch.load(directory / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.eval(), config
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
