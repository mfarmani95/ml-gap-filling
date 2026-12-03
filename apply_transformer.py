"""Let load_run / run_uses_anchor handle Transformer runs.

Run from the repo root (after apply_integration.py and apply_update.py):
    python apply_transformer.py
Line endings are preserved; each edit must match exactly once, otherwise the file is left
untouched and the script says which edit failed. Safe to run twice.
"""

from pathlib import Path

path = Path("src/swat_gapfill/gnn/runs.py")
raw = path.read_bytes().decode()
crlf = "\r\n" in raw
s = raw.replace("\r\n", "\n")

if "TransformerImputer" in s:
    print("already applied:", path)
    raise SystemExit

edits = [
    (
        "from swat_gapfill.gnn.model import CausalImputer, GapImputerV2, SpatioTemporalImputer\n",
        "from swat_gapfill.gnn.model import CausalImputer, GapImputerV2, SpatioTemporalImputer\n"
        "from swat_gapfill.gnn.transformer import TransformerImputer\n",
    ),
    (
        '    if config.get("model") == "lstm":\n        return bool(config.get("anchor", True))\n',
        '    if config.get("model") in ("lstm", "transformer"):\n        return bool(config.get("anchor", True))\n',
    ),
    (
        '    if config.get("model") == "lstm":\n        model = LSTMImputer(\n',
        '    if config.get("model") == "transformer":\n'
        "        model = TransformerImputer(\n"
        "            len(plant.nodes),\n"
        '            causal=config.get("online", False),\n'
        '            hidden=config["hidden"],\n'
        '            layers=config["layers"],\n'
        '            heads=config["heads"],\n'
        '            dropout=config.get("dropout", 0.1),\n'
        "            n_features=5 if run_uses_anchor(config) else 4,\n"
        '            coarse=config.get("coarse", 10),\n'
        '            skip=config.get("skip", True),\n'
        '            pos_scale=config.get("pos_scale", 1.0),\n'
        '            local_kernel=config.get("local_kernel", 1),\n'
        "        ).to(device)\n"
        '        state = torch.load(directory / "best.pt", map_location=device, weights_only=True)\n'
        "        model.load_state_dict(state)\n"
        "        return model.eval(), config\n"
        '    if config.get("model") == "lstm":\n        model = LSTMImputer(\n',
    ),
]
for old, new in edits:
    if s.count(old) != 1:
        raise SystemExit(
            f"{path}: expected one match, found {s.count(old)} for:\n{old}\n"
            "Run apply_integration.py and apply_update.py first."
        )
    s = s.replace(old, new)
path.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode())
print("patched:", path)
