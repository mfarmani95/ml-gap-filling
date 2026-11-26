"""Start queued training jobs in tmux when a GPU has room and dependencies are done.

Usage (itself inside tmux): PYTHONPATH=src .venv/bin/python scripts/run_queue.py jobs.json
jobs.json: [{"name": ..., "args": "...", "need_gb": 12, "after": "runs/X/result.json",
            "eval_v3": true}, ...]
Only the GPUs in ALLOWED are used. A job is started at most once; state is logged.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = (4, 5, 6, 7)
MARGIN_GB = 2.0
SETTLE_S = 120  # let a new job allocate its memory before judging free space again


def free_gb():
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    free = {}
    for line in out.strip().splitlines():
        index, total, used = (int(v) for v in line.split(","))
        if index in ALLOWED:
            free[index] = (total - used) / 1024
    return free


def running(session):
    return (
        subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
    )


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    started = set()
    while len(started) < len(jobs):
        launched = False
        for job in jobs:
            if job["name"] in started:
                continue
            if job.get("after") and not (ROOT / job["after"]).exists():
                continue
            free = free_gb()
            gpu = max(free, key=free.get)
            if free[gpu] < job["need_gb"] + MARGIN_GB:
                continue
            session = f"swat-{job['name']}"
            if running(session):
                started.add(job["name"])
                continue
            command = (
                f"cd {ROOT} && CUDA_VISIBLE_DEVICES={gpu} PYTHONPATH=src .venv/bin/python "
                f"scripts/train_gnn.py --name {job['name']} {job['args']} "
                f"> runs/logs/{job['name']}.log 2>&1"
            )
            if job.get("eval_physics"):  # physical-consistency evaluation (same GPU)
                command += (
                    f" && CUDA_VISIBLE_DEVICES={gpu} PYTHONPATH=src .venv/bin/python "
                    f"scripts/evaluate_physics.py {job['name']} --batch 8 >> runs/logs/{job['name']}.log 2>&1"
                )
            if job.get("eval_v3"):  # score the new checkpoint with evaluation v3 (same GPU)
                command += (
                    f" && CUDA_VISIBLE_DEVICES={gpu} PYTHONPATH=src .venv/bin/python "
                    f"scripts/evaluate_v3.py {job['name']} --batch 8 >> runs/logs/{job['name']}.log 2>&1"
                )
            subprocess.run(["tmux", "new-session", "-d", "-s", session, command], check=True)
            started.add(job["name"])
            print(
                time.strftime("%H:%M:%S"),
                f"started {job['name']} on GPU {gpu} (free {free[gpu]:.1f} GB)",
                flush=True,
            )
            launched = True
            break
        time.sleep(SETTLE_S if launched else 60)
    print(time.strftime("%H:%M:%S"), "all jobs started", flush=True)


if __name__ == "__main__":
    main()
