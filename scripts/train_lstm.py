"""Train an LSTM gap filler on the 2015 training period; select on validation cases.

Same split, masks, loss, optimiser, validation cases and run-folder layout as
``train_gnn.py``, so results are directly comparable with the GNN runs. The test period is
never read.

Examples:
  # joint multivariate LSTM, offline (bidirectional), GPU
  PYTHONPATH=src python scripts/train_lstm.py --layout joint
  # online (causal) version
  PYTHONPATH=src python scripts/train_lstm.py --layout joint --online
  # channel-independent LSTM (no information between nodes; the S0 counterpart)
  PYTHONPATH=src python scripts/train_lstm.py --layout independent --hidden 64 --batch 8
  # fast CPU-friendly version: LSTM on 10 s blocks plus a skip connection
  PYTHONPATH=src python scripts/train_lstm.py --layout joint --coarse 10 --skip
  PYTHONPATH=src python scripts/train_lstm.py --layout joint --coarse 10 --skip --online
  # quick smoke test on CPU
  PYTHONPATH=src python scripts/train_lstm.py --layout joint --steps 20 --eval-every 10 \\
      --batch 4 --val-stride 3600 --name lstm-smoke
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from swat_gapfill.gnn.data import load_plant
from swat_gapfill.gnn.evaluate import evaluate, summarize, window_batch
from swat_gapfill.gnn.lstm import LAYOUTS, LSTMImputer
from swat_gapfill.gnn.masking import build_inputs, eval_cases, sample_train_masks
from swat_gapfill.gnn.model import imputation_loss

ROOT = Path(__file__).resolve().parents[1]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="joint", choices=LAYOUTS)
    p.add_argument("--name", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--window", type=int, default=1800)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--coarse", type=int, default=1, help="LSTM runs on blocks of this many seconds")
    p.add_argument(
        "--skip", action="store_true", help="head also sees the current-second embedding"
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-stride", type=int, default=300)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--online", action="store_true", help="strictly causal model (past only)")
    p.add_argument("--no-anchor", action="store_true", help="predict values directly")
    p.add_argument("--no-amp", action="store_true", help="disable bfloat16 autocast on GPU")
    p.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    return p.parse_args()


def main():
    args = parse()
    mode = "on" if args.online else "off"
    tag = (f"-c{args.coarse}" if args.coarse > 1 else "") + ("-skip" if args.skip else "")
    name = args.name or f"lstm-{args.layout}-{mode}{tag}-seed{args.seed}"
    out = ROOT / "runs" / name
    if (out / "result.json").exists() or (out / "best.pt").exists():
        raise SystemExit(f"{out} already holds a run; choose a new --name (results are kept)")
    out.mkdir(parents=True, exist_ok=True)
    anchor = not args.no_anchor
    config = {**vars(args), "model": "lstm", "graph": "none", "anchor": anchor}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    use_amp = device.type == "cuda" and not args.no_amp
    offline = not args.online
    plant = load_plant()
    model = LSTMImputer(
        len(plant.nodes),
        causal=args.online,
        layout=args.layout,
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        n_features=5 if anchor else 4,
        coarse=args.coarse,
        skip=args.skip,
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # 5% warm-up, but at least 3 steps: OneCycleLR divides by zero on very short runs
    warmup = min(0.3, max(0.05, 3 / args.steps))
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.steps, pct_start=warmup
    )
    scored_idx = np.flatnonzero(plant.scored)
    channel_stage = np.where(np.arange(len(plant.nodes)) < 51, plant.stages, 0)
    stage_ids = sorted({int(s) for s in channel_stage if s > 0})
    val_cases = eval_cases(
        plant.periods["val"],
        args.window,
        args.val_stride,
        scored_idx,
        stage_ids,
        channel_stage,
        seed=123,
    )
    # every 8th case within each scenario, so every scenario is in the quick check
    quick_cases = val_cases[val_cases.groupby("scenario").cumcount() % 8 == 0]
    actuator = torch.from_numpy(plant.actuator).to(device)
    scored = torch.from_numpy(plant.scored).to(device)
    start, stop = plant.periods["train"]
    generator = torch.Generator(device=device).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    def autocast():
        if use_amp:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def fill(features, states, values, visible):
        with autocast():
            mean, log_var = model(features, states)
        return mean.float(), torch.exp(0.5 * log_var.float())

    log = open(out / "log.jsonl", "w")  # noqa: SIM115 - kept open for the whole run
    meta = {
        "name": name,
        "model": "lstm",
        "layout": args.layout,
        "coarse": args.coarse,
        "skip": args.skip,
        "parameters": params,
        "val_cases": len(val_cases),
        "quick_cases": len(quick_cases),
        "online": args.online,
        "anchor": anchor,
        "device": str(device),
        "amp": use_amp,
        "torch": torch.__version__,
    }
    print(json.dumps(meta), flush=True)
    log.write(json.dumps({"meta": meta}) + "\n")
    best, best_step, began = float("inf"), -1, time.time()
    model.train()
    for step in range(1, args.steps + 1):
        starts = rng.integers(start, stop - args.window + 1, size=args.batch)
        values, present = window_batch(plant, starts, args.window, device)
        hidden = (
            sample_train_masks(
                args.batch, args.window, plant.scored, channel_stage, device, generator
            )
            & present
        )
        features, states = build_inputs(
            values, present, hidden, actuator, offline=offline, anchor=anchor
        )
        with autocast():
            mean, log_var = model(features, states)
        weight = (hidden & scored).float()
        loss, mse = imputation_loss(mean.float(), log_var.float(), values, weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 100 == 0:
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": loss.item(),
                        "mse": mse.item(),
                        "mae": float(
                            ((mean.float() - values).abs() * weight).sum()
                            / weight.sum().clamp(min=1)
                        ),
                        "lr": schedule.get_last_lr()[0],
                        "elapsed_s": round(time.time() - began, 1),
                    }
                )
                + "\n"
            )
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            quick = summarize(
                evaluate(
                    fill,
                    plant,
                    quick_cases,
                    args.window,
                    device,
                    offline=offline,
                    batch_size=args.eval_batch,
                    anchor=anchor,
                )
            )
            model.train()
            score = float(quick.loc["overall", "mae"])
            record = {
                "step": step,
                "val_quick_mae": score,
                "per_scenario": quick["mae"].round(4).to_dict(),
                "elapsed_s": round(time.time() - began, 1),
            }
            if score < best:
                best, best_step = score, step
                torch.save(model.state_dict(), out / "best.pt")
            record["best_step"] = best_step
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
    torch.save(model.state_dict(), out / "last.pt")  # final weights (not used for scoring)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    model.eval()
    table = evaluate(
        fill,
        plant,
        val_cases,
        args.window,
        device,
        offline=offline,
        batch_size=args.eval_batch,
        anchor=anchor,
    )
    table.to_csv(out / "val_metrics.csv", index=False)
    summary = summarize(table)
    summary.to_csv(out / "val_summary.csv")
    result = {
        **meta,
        "best_step": best_step,
        "val_overall_mae": float(summary.loc["overall", "mae"]),
        "train_minutes": round((time.time() - began) / 60, 1),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(summary.round(4).to_string(), flush=True)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
