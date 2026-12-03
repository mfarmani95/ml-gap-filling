"""Teach the existing run loader and scripts about LSTM runs.

Run from the repo root:  python apply_integration.py
Each edit must match exactly once (line endings are preserved), otherwise nothing in that
file is changed and the script says which edit did not match. Safe to run twice.
"""

from pathlib import Path


def edit(path, pairs):
    p = Path(path)
    raw = p.read_bytes().decode()
    crlf = "\r\n" in raw
    s = raw.replace("\r\n", "\n")
    if all(new in s for _, new in pairs):
        print(f"already applied: {path}")
        return
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit(f"{path}: expected one match for:\n{old}\nfound {s.count(old)}")
        s = s.replace(old, new)
    p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode())
    print(f"patched: {path}")


edit(
    "src/swat_gapfill/gnn/runs.py",
    [
        (
            "from swat_gapfill.gnn.model import CausalImputer, GapImputerV2, SpatioTemporalImputer\n",
            "from swat_gapfill.gnn.lstm import LSTMImputer\n"
            "from swat_gapfill.gnn.model import CausalImputer, GapImputerV2, SpatioTemporalImputer\n",
        ),
        (
            'def load_run(name, plant, device):\n'
            '    directory = RUNS / name\n'
            '    config = json.loads((directory / "config.json").read_text())\n',
            'def run_uses_anchor(config):\n'
            '    """Whether a run\'s inputs include the baseline-anchor feature (v2 and LSTM runs)."""\n'
            '    if config.get("model") == "lstm":\n'
            '        return bool(config.get("anchor", True))\n'
            '    return config.get("model", "v1") == "v2"\n'
            '\n'
            '\n'
            'def load_run(name, plant, device):\n'
            '    directory = RUNS / name\n'
            '    config = json.loads((directory / "config.json").read_text())\n'
            '    if config.get("model") == "lstm":\n'
            '        model = LSTMImputer(\n'
            '            len(plant.nodes),\n'
            '            causal=config.get("online", False),\n'
            '            layout=config["layout"],\n'
            '            hidden=config["hidden"],\n'
            '            layers=config["layers"],\n'
            '            dropout=config.get("dropout", 0.1),\n'
            '            n_features=5 if run_uses_anchor(config) else 4,\n'
            '        ).to(device)\n'
            '        state = torch.load(directory / "best.pt", map_location=device, weights_only=True)\n'
            '        model.load_state_dict(state)\n'
            '        return model.eval(), config\n',
        ),
    ],
)
edit(
    "scripts/evaluate_v3.py",
    [
        (
            "from swat_gapfill.gnn.runs import RUNS, load_run, model_fill\n",
            "from swat_gapfill.gnn.runs import RUNS, load_run, model_fill, run_uses_anchor\n",
        ),
        (
            'offline, anchor = not online, config.get("model", "v1") == "v2"',
            "offline, anchor = not online, run_uses_anchor(config)",
        ),
    ],
)
edit(
    "scripts/reevaluate_runs.py",
    [
        (
            "from swat_gapfill.gnn.runs import RUNS, load_run, model_fill\n",
            "from swat_gapfill.gnn.runs import RUNS, load_run, model_fill, run_uses_anchor\n",
        ),
        ('anchor=config.get("model", "v1") == "v2",', "anchor=run_uses_anchor(config),"),
    ],
)
edit(
    "scripts/export_shared_data.py",
    [
        (
            "from swat_gapfill.gnn.runs import load_run\n",
            "from swat_gapfill.gnn.runs import load_run, run_uses_anchor\n",
        ),
        (
            'offline, anchor = not config.get("online"), config.get("model", "v1") == "v2"',
            'offline, anchor = not config.get("online"), run_uses_anchor(config)',
        ),
    ],
)
edit(
    "scripts/plot_predictions.py",
    [
        (
            "from swat_gapfill.gnn.runs import load_run\n",
            "from swat_gapfill.gnn.runs import load_run, run_uses_anchor\n",
        ),
        ('anchor=config.get("model", "v1") == "v2",', "anchor=run_uses_anchor(config),"),
    ],
)
