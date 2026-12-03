"""Figures comparing the LSTM runs with the simple baselines and the GNN runs.

Reads only existing result files (no model is run, no GPU or PyTorch needed, and the test
period is never read):
  runs/baselines/{linear,locf_causal}_val_summary.csv   interpolation / carry-forward
  runs/<run>/val_summary.csv                            LSTM, Transformer and GNN runs
  runs/<run>/log.jsonl                                  training curves

  PYTHONPATH=src python scripts/plot_comparison.py

Writes to reports/swat/lstm-results/ (override with --out):
  lstm_mae_by_scenario.png     MAE per gap scenario, offline and online
  lstm_change_vs_baseline.png  the same as % change versus the simple baseline
  lstm_training_curves.png     quick-check validation MAE during training
  lstm_comparison_table.csv    MAE and RMSE behind the figures
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ["point", "block60", "block300", "block900", "stage300", "stage900", "overall"]
LABELS = ["point", "1 min", "5 min", "15 min", "stage\n5 min", "stage\n15 min", "overall"]
MAGENTA, PINK = "#d6336c", "#eea3c0"  # LSTM colours: not used by any GNN run
BROWN, TAN = "#8d5a2b", "#d9b48f"  # Transformer colours
LSTM_LABEL = "LSTM (joint, 10 s blocks + skip)"
TF_LABEL = "Transformer (10 s blocks + skip)"
MODES = {
    "offline": {"baseline": "linear", "prefix": "v2-off-", "title": "Offline"},
    "online": {"baseline": "locf_causal", "prefix": "v2-on-", "title": "Online (causal)"},
}


def load_summary(path):
    if not path.exists():
        print(f"missing {path}; skipped")
        return None
    return pd.read_csv(path, index_col="scenario").reindex(SCENARIOS)


def series_for(mode, runs, lstm_run, tf_run, gnn_keys):
    """[(label, colour, summary)] in order: baseline, GNN runs, LSTM (colour follows the run)."""
    cfg = MODES[mode]
    key = f"baseline:{cfg['baseline']}"
    colour, label = ps.RUN_STYLE[key]
    out = [(label, colour, load_summary(runs / "baselines" / f"{cfg['baseline']}_val_summary.csv"))]
    for gnn in gnn_keys:
        colour, label = ps.RUN_STYLE[gnn]
        out.append(
            (label, colour, load_summary(runs / f"{cfg['prefix']}{gnn}" / "val_summary.csv"))
        )
    out.insert(2, (LSTM_LABEL, MAGENTA, load_summary(runs / lstm_run / "val_summary.csv")))
    out.insert(3, (TF_LABEL, BROWN, load_summary(runs / tf_run / "val_summary.csv")))
    return [s for s in out if s[2] is not None]


def fig_mae(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(SCENARIOS))
    for ax, (mode, series) in zip(axes, data.items(), strict=True):
        width = 0.8 / len(series)
        for i, (label, colour, df) in enumerate(series):
            ax.bar(
                x + (i - (len(series) - 1) / 2) * width, df["mae"], width, label=label, color=colour
            )
        ax.set_xticks(x, LABELS)
        ax.set_ylabel("MAE (lower is better)")
        ax.set_title(f"{MODES[mode]['title']}: MAE by gap scenario (validation period)")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_change(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(SCENARIOS))
    for ax, (mode, series) in zip(axes, data.items(), strict=True):
        base, models = series[0][2]["mae"], series[1:]
        width = 0.8 / len(models)
        for i, (label, colour, df) in enumerate(models):
            change = (df["mae"] / base - 1) * 100
            bars = ax.bar(
                x + (i - (len(models) - 1) / 2) * width, change, width, label=label, color=colour
            )
            ax.bar_label(bars, labels=[f"{v:+.0f}" for v in change], fontsize=6.5, padding=2)
        ax.axhline(0, color=ps.INK, linewidth=0.8)
        ax.set_xticks(x, LABELS)
        ax.set_ylabel(f"MAE change vs {series[0][0]} (%)")
        ax.set_title(f"{MODES[mode]['title']}: below 0 = better than {series[0][0]}")
        ax.margins(y=0.12)
        ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_curves(runs, curve_runs, out):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    drawn = False
    for name, label, colour, style in curve_runs:
        path = runs / name / "log.jsonl"
        if not path.exists():
            print(f"missing {path}; skipped")
            continue
        points = []
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if "val_quick_mae" in rec:
                points.append((rec["step"], rec["val_quick_mae"]))
        if points:
            steps, mae = zip(*points, strict=True)
            ax.plot(steps, mae, style, color=colour, marker="o", markersize=3.5, label=label)
            drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlabel("training step")
    ax.set_ylabel("quick-check validation MAE")
    ax.set_title("Validation MAE during training (2,166-case subset)")
    ax.set_ylim(top=min(ax.get_ylim()[1], 0.25))
    ax.text(
        0.99,
        0.02,
        "subset values are not comparable with the full-validation tables",
        transform=ax.transAxes,
        ha="right",
        fontsize=7,
        color=ps.INK2,
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "reports/swat/lstm-results")
    p.add_argument("--lstm-off", default="lstm-joint-off-c10-skip-seed0")
    p.add_argument("--lstm-on", default="lstm-joint-on-c10-skip-seed0")
    p.add_argument("--tf-off", default="transformer-v2-off-c10-skip-seed0")
    p.add_argument("--tf-on", default="transformer-v2-on-c10-skip-seed0")
    p.add_argument("--first-run", default="lstm-joint-off-cpu", help="the early per-second run")
    p.add_argument("--gnn", nargs="*", default=["S0", "S1-full"], help="GNN runs to show")
    args = p.parse_args()
    ps.apply()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = args.runs_dir
    data = {
        "offline": series_for("offline", runs, args.lstm_off, args.tf_off, args.gnn),
        "online": series_for("online", runs, args.lstm_on, args.tf_on, args.gnn),
    }
    fig_mae(data, args.out / "lstm_mae_by_scenario.png")
    fig_change(data, args.out / "lstm_change_vs_baseline.png")
    fig_curves(
        runs,
        [
            (args.first_run, "per-second LSTM, offline (3k steps)", PINK, "-"),
            (args.lstm_off, "10 s blocks + skip, offline", MAGENTA, "-"),
            (args.lstm_on, "10 s blocks + skip, online", MAGENTA, "--"),
            (args.tf_off, "Transformer, offline", BROWN, "-"),
            (args.tf_on, "Transformer, online", BROWN, "--"),
        ],
        args.out / "lstm_training_curves.png",
    )
    rows = [
        {
            "mode": mode,
            "model": label,
            "scenario": s,
            "mae": df.loc[s, "mae"],
            "rmse": df.loc[s, "rmse"],
        }
        for mode, series in data.items()
        for label, _, df in series
        for s in SCENARIOS
    ]
    pd.DataFrame(rows).to_csv(args.out / "lstm_comparison_table.csv", index=False)
    print("wrote figures to", args.out)


if __name__ == "__main__":
    main()
