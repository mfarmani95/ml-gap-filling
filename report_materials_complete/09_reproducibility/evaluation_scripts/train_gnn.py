"""Train one graph scenario on the 2015 training period; select on validation cases.

The test period is never read. Example (run inside tmux):
  CUDA_VISIBLE_DEVICES=6 PYTHONPATH=src .venv/bin/python scripts/train_gnn.py --graph S2
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from swat_gapfill.gnn.data import load_plant, load_relations, relation_tensor
from swat_gapfill.gnn.evaluate import evaluate, summarize, window_batch
from swat_gapfill.gnn.masking import build_inputs, eval_cases, sample_train_masks
from swat_gapfill.gnn.model import (
    CausalImputer,
    GapImputerV2,
    SpatioTemporalImputer,
    imputation_loss,
)
from swat_gapfill.gnn.physics import PhysicsLoss, load_physics_config, physics_objective

ROOT = Path(__file__).resolve().parents[1]


def code_version():
    """Git commit and whether tracked files differ from it (recorded with every run)."""
    import subprocess

    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return {"commit": head, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", required=True, help="S0, S1-full, S1-random-<seed>, S2, S2B, ...")
    p.add_argument("--name", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--window", type=int, default=1800)
    p.add_argument("--patch", type=int, default=10)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-stride", type=int, default=300)
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--online", action="store_true", help="strictly causal model (past only)")
    p.add_argument("--model", default="v2", choices=["v1", "v2"])
    p.add_argument("--refine-layers", type=int, default=1)
    p.add_argument("--init", default=None, help="offline run directory or best.pt to start from")
    p.add_argument("--physics-config", default=None, help="fixed physics parameters (JSON)")
    p.add_argument("--lambda-mass", type=float, default=0.0)
    p.add_argument("--lambda-act", type=float, default=0.0)
    p.add_argument(
        "--grad-diagnostics", action="store_true", help="log per-term gradient norms (pilots)"
    )
    return p.parse_args()


def main():
    args = parse()
    name = args.name or f"{args.graph}{'-online' if args.online else ''}-seed{args.seed}"
    out = ROOT / "runs" / name
    if (out / "result.json").exists() or (out / "best.pt").exists():
        raise SystemExit(f"{out} already holds a run; choose a new --name (results are kept)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    plant = load_plant()
    relations = load_relations(args.graph, plant.nodes)
    rel = relation_tensor(relations, len(plant.nodes))
    offline = not args.online
    anchor = args.model == "v2"
    if args.model == "v2":
        model = GapImputerV2(
            len(plant.nodes),
            rel,
            args.window,
            causal=args.online,
            patch=args.patch,
            dim=args.dim,
            layers=args.layers,
            refine_layers=args.refine_layers,
        ).to(device)
    else:
        builder = CausalImputer if args.online else SpatioTemporalImputer
        model = builder(
            len(plant.nodes), rel, args.window, patch=args.patch, dim=args.dim, layers=args.layers
        ).to(device)
    transfer = None
    if args.init:
        source = Path(args.init)
        source = source / "best.pt" if source.is_dir() else source
        state = torch.load(source, map_location=device, weights_only=True)
        if args.online and args.model == "v1":
            loaded, skipped = model.load_offline(state)
        else:
            model.load_state_dict(state)
            loaded, skipped = sorted(state), []
        transfer = {"source": str(source), "loaded": len(loaded), "skipped": skipped}
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.steps, pct_start=0.05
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

    physics = None
    if args.physics_config:
        physics = PhysicsLoss(
            plant.nodes,
            plant.mean,
            plant.scale,
            load_physics_config(args.physics_config),
            use_mass=True,
            use_act=True,
        ).to(device)
    elif args.lambda_mass or args.lambda_act:
        raise SystemExit("physics weights need --physics-config")

    def fill(features, states, values, visible):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean, log_var = model(features, states)
        return mean.float(), torch.exp(0.5 * log_var.float())

    log = open(out / "log.jsonl", "w")  # noqa: SIM115 - kept open for the whole run
    meta = {
        "name": name,
        "graph": args.graph,
        "relations": list(relations),
        "parameters": params,
        "edges_per_relation": {k: int(v.sum()) for k, v in relations.items()},
        "val_cases": len(val_cases),
        "quick_cases": len(quick_cases),
        "online": args.online,
        "transfer": transfer,
        "edges_sha1": hashlib.sha1(
            json.dumps({k: np.flatnonzero(v).tolist() for k, v in relations.items()}).encode()
        ).hexdigest(),
        "torch": torch.__version__,
        "code": code_version(),
        "physics_config_sha1": hashlib.sha1(Path(args.physics_config).read_bytes()).hexdigest()
        if args.physics_config
        else None,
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean, log_var = model(features, states)
        weight = (hidden & scored).float()
        loss, mse = imputation_loss(mean.float(), log_var.float(), values, weight)
        mass = act = None
        if physics is not None:  # draws no random numbers: sampling is unchanged
            with torch.set_grad_enabled(bool(args.lambda_mass or args.lambda_act)):
                mass, act, parts = physics(mean.float(), values, present, hidden)
        total = (
            physics_objective(loss, mass, act, args.lambda_mass, args.lambda_act)
            if physics is not None
            else loss
        )
        grad_norms = None
        if args.grad_diagnostics and physics is not None and step % 100 == 0:
            grad_norms = {}
            named = [p for p in model.parameters() if p.requires_grad]
            for key, term in (("base", loss), ("mass", mass), ("act", act)):
                if term is None or not term.requires_grad:
                    continue
                grads = torch.autograd.grad(term, named, retain_graph=True, allow_unused=True)
                grad_norms[key] = float(
                    torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None))
                )
        optimizer.zero_grad(set_to_none=True)
        total.backward()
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
                        **(
                            {
                                "total": float(total.item()),
                                "mass": float(mass.item()),
                                "act": float(act.item()),
                                "parts": {k: round(float(v), 5) for k, v in parts.items()},
                            }
                            if physics is not None
                            else {}
                        ),
                        **({"grad_norms": grad_norms} if grad_norms else {}),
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
