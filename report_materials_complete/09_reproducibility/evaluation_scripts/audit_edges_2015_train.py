"""Edge-methodology audit on the 2015 training period only (no validation/test rows).

  OPENBLAS_NUM_THREADS=16 PYTHONPATH=src .venv/bin/python scripts/audit_edges_2015_train.py

Writes reports/swat/edge-audit-2015-train/:
  null_sensor_pairs.csv     observed v3 strength vs circular-shift null (search inflation)
  null_actuator_pairs.csv   eta^2 vs circular-shift null
  pair_gain.csv             causal gap usefulness of each single source for each target
  set_gain.csv              usefulness of neighbour sets (S2, S2B, S4, S5, all, random, ...)
  provenance.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from swat_gapfill.edge_usefulness import (
    circular_shifts,
    eta_squared,
    fold_sse,
    gain_summary,
    gap_design,
    gap_starts,
    max_lag_strength,
    storage_strength,
)
from swat_gapfill.gnn.data import UNSCORED, load_plant

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/swat/edge-audit-2015-train"
EDGES = ROOT / "reports/swat/edge-analysis-2015-train"
GRAPHS = {
    "S2": ROOT / "reports/swat/graph-s2-data/S2/edges.csv",
    "S2B": ROOT / "reports/swat/graph-s2-data/S2B/edges.csv",
    "S4": ROOT / "reports/swat/graph-s4-physical/S4/edges.csv",
    "S5": ROOT / "reports/swat/graph-s4-physical/S5/edges.csv",
}
HORIZONS = [60, 300, 900]
MAX_LAG = 300
SHIFTS = 19  # null draws per pair; 95th percentile = 2nd largest of 20 incl. observed
MIN_SHIFT = 3 * 3600
FOLDS = 6  # contiguous 14 h blocks of the 84 h training period
GAPS = {300: (60, 10), 900: (120, 10)}  # gap length -> (start step, horizon step) in s
RANDOM_SETS = 5
SEED = 20261118


def neighbour_sets(path, nodes, groups):
    """Undirected 1-hop neighbours per channel; group nodes expand to their members."""
    if not path.exists():
        return None
    edges = pd.read_csv(path)
    adj = {n: set() for n in nodes}
    for s, t in zip(edges.source, edges.target):
        adj.setdefault(s, set()).add(t)
        adj.setdefault(t, set()).add(s)
    out = {}
    for n in nodes:
        found = set()
        for m in adj.get(n, ()):
            found |= set(groups.get(m, [m]))
        found.discard(n)
        out[n] = found
    return out


def khop(sets, k):
    out = {}
    for n in sets:
        frontier, seen = {n}, {n}
        for _ in range(k):
            frontier = set().union(*(sets.get(m, set()) for m in frontier)) - seen
            seen |= frontier
        out[n] = seen - {n}
    return out


def main():
    began = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    plant = load_plant()
    start, stop = plant.periods["train"]
    x = plant.values[start:stop, :51].astype(float)
    nodes = plant.nodes[:51]
    stage = dict(zip(nodes, plant.stages[:51]))
    sensors = [n for k, n in enumerate(nodes) if plant.sensor[k]]
    varying = [n for k, n in enumerate(nodes) if np.unique(x[:, k]).size > 1]
    col = {n: k for k, n in enumerate(nodes)}
    rng = np.random.default_rng(SEED)
    n = len(x)
    only = sys.argv[1:]

    # ---- 1. search-inflation null for the v3 sensor-pair strength
    if not only or "null" in only:
        cand = pd.read_csv(EDGES / "tiered_sensor_sensor.csv")
        rows = []
        for r in cand.itertuples():
            a, b = x[:, col[r.a]], x[:, col[r.b]]
            obs = max(max_lag_strength(a, b, HORIZONS, MAX_LAG), storage_strength(a, b, HORIZONS))
            null = []
            for s in circular_shifts(n, SHIFTS, MIN_SHIFT, rng):
                bs = np.roll(b, s)
                null.append(
                    max(
                        max_lag_strength(a, bs, HORIZONS, MAX_LAG),
                        storage_strength(a, bs, HORIZONS),
                    )
                )
            null = np.sort(null)
            rows.append(
                {
                    "a": r.a,
                    "b": r.b,
                    "tier": r.tier,
                    "v3_strength": r.strength,
                    "audit_strength": obs,
                    "null_median": float(np.median(null)),
                    "null_max": float(null[-1]),
                    "exceeds_all_null": bool(obs > null[-1]),
                    "excess_over_null_max": obs - float(null[-1]),
                }
            )
        pd.DataFrame(rows).to_csv(OUT / "null_sensor_pairs.csv", index=False)
        print(f"null sensor pairs done {time.time() - began:.0f}s", flush=True)

        act = pd.read_csv(EDGES / "tiered_actuator_sensor.csv")
        rows = []
        for r in act.itertuples():
            states, sensor = x[:, col[r.a]].astype(int), x[:, col[r.b]]
            obs = eta_squared(sensor, states)
            null = np.sort(
                [
                    eta_squared(sensor, np.roll(states, s))
                    for s in circular_shifts(n, SHIFTS, MIN_SHIFT, rng)
                ]
            )
            rows.append(
                {
                    "a": r.a,
                    "b": r.b,
                    "tier": r.tier,
                    "evidence": r.evidence,
                    "eta_squared": obs,
                    "null_median": float(np.nanmedian(null)),
                    "null_max": float(np.nanmax(null)) if np.isfinite(null).any() else np.nan,
                    "exceeds_all_null": bool(obs > np.nanmax(null))
                    if np.isfinite(null).any()
                    else False,
                }
            )
        pd.DataFrame(rows).to_csv(OUT / "null_actuator_pairs.csv", index=False)
        print(f"null actuator pairs done {time.time() - began:.0f}s", flush=True)

    # ---- 2. causal gap usefulness on blocked training folds
    if not only or "gain" in only:
        blocks = np.minimum(np.arange(n) * FOLDS // n, FOLDS - 1)
        groups = {
            "AG_transfer": ["P101", "MV201", "P203"],
            "AG_backwash": ["MV301", "P602"],
        }
        graph_sets = {g: neighbour_sets(p, nodes, groups) for g, p in GRAPHS.items()}
        graph_sets = {g: s for g, s in graph_sets.items() if s is not None}
        for g in list(graph_sets):
            graph_sets[g + "-3hop"] = khop(graph_sets[g], 3)
        targets = [s for s in sensors if s not in UNSCORED]
        sources = [c for c in varying if c != "AIT401"]  # AIT401: single jump, no info
        pair_rows, set_rows = [], []
        for gap, (step, hstep) in GAPS.items():
            starts = gap_starts(n, blocks, gap, step)
            fold = np.repeat(blocks[starts], gap // hstep)
            design = {
                c: gap_design(
                    x[:, col[c]],
                    "sensor" if c in sensors else "actuator",
                    starts,
                    gap,
                    hstep,
                )
                for c in set(sources) | set(targets)
            }

            def source_cols(names, ds=design):
                parts = []
                for c in names:
                    parts += [ds[c]["change"], ds[c]["integral"]]
                return np.column_stack(parts) if parts else np.empty((len(fold), 0))

            for target in targets:
                d = design[target]
                y = d["change"]
                self_x = np.column_stack([d["h"], d["slope_h"]])
                sse_self, cnt = fold_sse(self_x, y, fold)
                sse_locf = {f: float((y[fold == f] ** 2).sum()) for f in sse_self}
                base = {
                    "gap_s": gap,
                    "target": target,
                    "target_stage": stage[target],
                    "self_nrmse": float(np.sqrt(sum(sse_self.values()) / sum(cnt.values()))),
                    "locf_nrmse": float(np.sqrt(sum(sse_locf.values()) / sum(cnt.values()))),
                }
                for src in sources:
                    if src == target:
                        continue
                    sse, _ = fold_sse(np.column_stack([self_x, source_cols([src])]), y, fold)
                    pooled, worst, median = gain_summary(sse, sse_self)
                    pair_rows.append(
                        {
                            **base,
                            "source": src,
                            "source_kind": "sensor" if src in sensors else "actuator",
                            "source_stage": stage[src],
                            "gain": pooled,
                            "gain_min_fold": worst,
                            "gain_median_fold": median,
                        }
                    )
                # neighbour sets: all visible (single-sensor gap) and stage outage
                everything = [s for s in sources if s != target]
                sets = {"all": everything}
                for g, nb in graph_sets.items():
                    sets[g] = sorted(c for c in nb[target] if c in sources)
                for name, members in list(sets.items()):
                    if name == "all" or name.endswith("-3hop"):
                        continue
                    for k in range(RANDOM_SETS):
                        pick = rng.choice(everything, size=len(members), replace=False)
                        sets[f"random{len(members)}-of-{name}-{k}"] = list(pick)
                sets["all-sensors"] = [s for s in everything if s in sensors]
                for name, members in sets.items():
                    for outage in ("single", "stage"):
                        use = members
                        if outage == "stage":
                            use = [c for c in members if stage[c] != stage[target]]
                        sse, _ = fold_sse(
                            np.column_stack([self_x, source_cols(use)]), y, fold, alpha=1e-3
                        )
                        pooled, worst, median = gain_summary(sse, sse_self)
                        set_rows.append(
                            {
                                **base,
                                "set": name,
                                "outage": outage,
                                "n_sources": len(use),
                                "gain": pooled,
                                "gain_min_fold": worst,
                                "nrmse": base["self_nrmse"] * np.sqrt(max(1 - pooled, 0)),
                            }
                        )
                print(f"gap {gap} {target} {time.time() - began:.0f}s", flush=True)
        pd.DataFrame(pair_rows).to_csv(OUT / "pair_gain.csv", index=False)
        pd.DataFrame(set_rows).to_csv(OUT / "set_gain.csv", index=False)

    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "rows": "2015 training period only",
                "null": {
                    "method": "circular shift of the second channel, >= 3 h",
                    "draws": SHIFTS,
                    "strength": "max(|r| of 60/300/900 s increments over lags +/-300 s, "
                    "storage change-vs-mean |r|) as in v3",
                },
                "gain": {
                    "folds": f"{FOLDS} contiguous blocks, leave-one-block-out",
                    "gaps": {
                        str(k): {"start_step": v[0], "horizon_step": v[1]} for k, v in GAPS.items()
                    },
                    "target": "x(t) - x(t0-1) within the gap, causal (rows <= t)",
                    "self_model": "h/G and pre-gap 60 s slope * h/G",
                    "source_features": "change since t0-1 and running integral / G "
                    "(actuators: indicator state==2)",
                    "gain": "1 - SSE(self+sources) / SSE(self), pooled over held-out folds",
                    "stage_outage": "sources in the target's stage removed",
                },
                "seed": SEED,
                "seconds": round(time.time() - began),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
