"""Candidate-edge analysis on the SWaT 2015 training period only (configs/split_2015_v1.json).

Outputs go to reports/swat/edge-analysis-2015-train/. Validation and test rows are never
read for statistics. Later recordings (2020, 2023) are used only to replicate the signs
and strengths of relationships found in training.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from swat_gapfill.dependence import dense_lag_correlations, regularized_partial_correlation
from swat_gapfill.edge_analysis import (
    best_symmetric_lag,
    block_stability,
    blocked_ridge_importance,
    co_switch_counts,
    correlation_matrix,
    cross_correlation,
    event_response,
    fixed_lag_corr,
    horizon_increments,
    rank_columns,
    slow_fast_split,
    transitions,
    window_means,
)
from swat_gapfill.relationships import categorical_sensor_eta
from swat_gapfill.split import rebuild_minute_timestamps

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "Data/processed/swat_collection_v1"
SPLIT = ROOT / "Data/processed/swat_split_2015_v1/split_summary.json"
OUT = ROOT / "reports/swat/edge-analysis-2015-train"

HORIZONS = [60, 300, 900]  # seconds: gap lengths over which changes are compared
MAX_LAG = 300
BLOCK = 6 * 3600
SLOW_WINDOW = 3601  # 1 h centered moving mean separates slow drift from fast dynamics
EVENT_HORIZON = 900
MIN_SWITCHES = 10
CO_SWITCH_WINDOW = 10
RIDGE_HORIZON = 300
RIDGE_STRIDE = 5
# AIT401 jumps once from 0 to 148.8; as a feature it dominates any held-out block.
UNSCORED = {"AIT401"}

REPLICATION = {
    "2023_dec": "f3e8efecb2d00f5a-dc937b",
    "2020_jun22a": "2c8615b5fd2e9e54-3d92f5",
}


def load(file_id, channels):
    data = np.load(COLLECTION / "recordings" / f"{file_id}.npz")
    return data["values"][:, : len(channels)], data["timestamp_ns"]


def stage(tag):
    return int("".join(ch for ch in tag if ch.isdigit())[0])


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((COLLECTION / "manifest.json").read_text())
    channels = manifest["channels"][:51]
    continuous = manifest["continuous"][:51]
    sensors = [c for c, f in zip(channels, continuous) if f]
    actuators = [c for c, f in zip(channels, continuous) if not f]
    split = json.loads(SPLIT.read_text())
    train = next(p for p in split["periods"] if p["name"] == "train")
    values, _ = load(split["recording"].split("/")[-1].removesuffix(".npz"), channels)
    frame = pd.DataFrame(values[train["row_start"] : train["row_stop"]], columns=channels)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Training rows contain missing values")
    s = frame[sensors].to_numpy()
    n = len(frame)
    blocks = np.arange(n) // BLOCK
    print(f"Training rows: {n} ({n / 3600:.1f} h), {len(sensors)} sensors", flush=True)

    # ---------------- per-channel profile ----------------
    profile = []
    for j, tag in enumerate(sensors):
        x = s[:, j]
        steps = np.diff(x)
        profile.append(
            {
                "channel": tag,
                "kind": "sensor",
                "stage": stage(tag),
                "std": x.std(),
                "unique": len(np.unique(x)),
                "zero_step_fraction": float(np.mean(steps == 0)),
                "std_300s_change": horizon_increments(x[:, None], 300).std(),
                "slow_share_of_variance": float(
                    slow_fast_split(x[:, None], SLOW_WINDOW)[0].var() / x.var()
                )
                if x.var() > 0
                else np.nan,
            }
        )
    switches = {}
    for tag in actuators:
        rows, _, _ = transitions(frame[tag].to_numpy())
        switches[tag] = rows
        profile.append(
            {
                "channel": tag,
                "kind": "actuator",
                "stage": stage(tag),
                "unique": frame[tag].nunique(),
                "switches": len(rows),
                "states": " ".join(str(int(v)) for v in np.unique(frame[tag])),
            }
        )
    pd.DataFrame(profile).to_csv(OUT / "channel_profile.csv", index=False)
    varying = [a for a in actuators if len(switches[a]) >= MIN_SWITCHES]
    print("Varying actuators:", varying, flush=True)

    # ---------------- sensor-sensor ----------------
    print("Level, slow/fast and partial correlations", flush=True)
    pearson = correlation_matrix(s)
    spearman = correlation_matrix(rank_columns(s))
    slow, fast = slow_fast_split(s, SLOW_WINDOW)
    slow_corr, fast_corr = correlation_matrix(slow), correlation_matrix(fast)
    inc_results = {}
    for g in HORIZONS:
        print(f"Horizon {g} s increments, lags +/-{MAX_LAG} s", flush=True)
        inc = horizon_increments(s, g)
        cube = dense_lag_correlations(inc, MAX_LAG)
        lags, best = best_symmetric_lag(cube)
        inc_results[g] = (inc, lags, best, cube[0])
    integral = {}
    for g in HORIZONS:
        # change of one channel over a gap vs the other's mean during the gap (storage form)
        inc, mean = horizon_increments(s, g), window_means(s, g)
        integral[g] = cross_correlation(inc, mean)  # [i, j]: change of i vs mean of j
    inc300 = inc_results[300][0]
    usable = [
        j for j in range(len(sensors)) if inc300[:, j].std() > 0 and sensors[j] not in UNSCORED
    ]
    partial = np.full((len(sensors), len(sensors)), np.nan)
    partial[np.ix_(usable, usable)] = regularized_partial_correlation(inc300[:, usable], 0.05)

    rows = []
    for i in range(len(sensors)):
        for j in range(i + 1, len(sensors)):
            a, b = sensors[i], sensors[j]
            row = {
                "a": a,
                "b": b,
                "pair_type": "sensor_sensor",
                "same_stage": stage(a) == stage(b),
                "pearson": pearson[i, j],
                "spearman": spearman[i, j],
                "slow_corr": slow_corr[i, j],
                "fast_corr": fast_corr[i, j],
                "partial_inc300": partial[i, j],
            }
            for g in HORIZONS:
                inc, lags, best, zero = inc_results[g]
                row[f"inc{g}_r"] = best[i, j]
                row[f"inc{g}_lag"] = lags[i, j]  # positive: a leads b
                row[f"inc{g}_r_lag0"] = zero[i, j]
                ab, ba = integral[g][i, j], integral[g][j, i]
                row[f"integral{g}_change_a_vs_mean_b"] = ab
                row[f"integral{g}_change_b_vs_mean_a"] = ba
            inc, lags, _, _ = inc_results[300]
            stab = block_stability(inc[:, i], inc[:, j], lags[i, j], BLOCK)
            row.update({f"inc300_block_{k}": v for k, v in stab.items()})
            rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs["inc_best_abs"] = pairs[[f"inc{g}_r" for g in HORIZONS]].abs().max(axis=1)
    pairs["inc_best_horizon"] = (
        pairs[[f"inc{g}_r" for g in HORIZONS]].abs().idxmax(axis=1).str.extract(r"(\d+)")[0]
    )
    integral_cols = [c for c in pairs if c.startswith("integral")]
    pairs["integral_best_abs"] = pairs[integral_cols].abs().max(axis=1)

    # ---------------- actuator-sensor ----------------
    print("Actuator eta squared and event responses", flush=True)
    scale = {t: s[:, k] for k, t in enumerate(sensors)}
    act_rows = []
    for act in actuators:
        eta = categorical_sensor_eta(s, frame[act].astype(str).to_numpy())
        ev_rows, before, after = transitions(frame[act].to_numpy())
        others = np.concatenate([switches[o] for o in actuators if o != act] or [[]])
        partners = []
        for other in actuators:
            if other == act or not len(switches[other]) or not len(ev_rows):
                continue
            share = co_switch_counts(ev_rows, switches[other], CO_SWITCH_WINDOW) / len(ev_rows)
            if share >= 0.5:
                partners.append(f"{other}:{share:.2f}")
        isolated = (
            len(ev_rows) - co_switch_counts(ev_rows, others, CO_SWITCH_WINDOW)
            if len(ev_rows)
            else 0
        )
        kinds = sorted({(int(x), int(y)) for x, y in zip(before, after)})
        for k, sensor in enumerate(sensors):
            row = {
                "a": act,
                "b": sensor,
                "pair_type": "actuator_sensor",
                "same_stage": stage(act) == stage(sensor),
                "actuator_switches": len(ev_rows),
                "isolated_switches": isolated,
                "co_switch_partners": " ".join(partners),
                "eta_squared": eta[k],
            }
            norm = horizon_increments(scale[sensor][:, None], EVENT_HORIZON).std()
            best = None
            for x, y in kinds:
                sel = ev_rows[(before == x) & (after == y)]
                if len(sel) < 3 or norm == 0:
                    continue
                mean, windows = event_response(scale[sensor], sel, EVENT_HORIZON)
                if not len(windows):
                    continue
                peak = int(np.nanargmax(np.abs(mean)))
                effect = mean[peak] / norm
                consistency = float(np.mean(np.sign(windows[:, peak]) == np.sign(mean[peak])))
                if best is None or abs(effect) > abs(best[1]):
                    best = (f"{x}->{y}", effect, peak, consistency, len(windows))
            if best:
                row.update(
                    {
                        "event_transition": best[0],
                        "event_effect_z": best[1],
                        "event_peak_lag_s": best[2],
                        "event_consistency": best[3],
                        "event_count": best[4],
                    }
                )
            act_rows.append(row)
    act_pairs = pd.DataFrame(act_rows)

    # ---------------- conditional predictive importance ----------------
    print("Blocked ridge importance (offline, 300 s gaps)", flush=True)
    g = RIDGE_HORIZON
    take = np.arange(0, n - g, RIDGE_STRIDE)
    sensor_inc = horizon_increments(s, g)[take]
    sensor_mean = window_means(s, g)[take]
    feature_columns, groups = [], {}
    for k, tag in enumerate(sensors):
        if tag in UNSCORED:
            continue
        groups[tag] = [len(feature_columns), len(feature_columns) + 1]
        feature_columns += [sensor_inc[:, k], sensor_mean[:, k]]
    for act in varying:
        codes = frame[act].to_numpy()
        groups[act] = []
        for state in np.unique(codes)[1:]:
            groups[act].append(len(feature_columns))
            feature_columns.append(
                window_means((codes == state).astype(float)[:, None], g)[take, 0]
            )
    features = np.column_stack(feature_columns)
    ridge_rows, ridge_summary = [], []
    for k, target in enumerate(sensors):
        y = sensor_inc[:, k]
        if y.std() == 0 or target in UNSCORED:
            continue
        use = {name: cols for name, cols in groups.items() if name != target}
        full, loss = blocked_ridge_importance(y, features, use, blocks[take])
        ridge_summary.append({"target": target, "cv_r2_all_neighbours": full})
        for name, value in loss.items():
            ridge_rows.append({"target": target, "neighbour": name, "r2_loss_if_dropped": value})
    ridge = pd.DataFrame(ridge_rows)
    pd.DataFrame(ridge_summary).to_csv(OUT / "ridge_summary.csv", index=False)
    ridge.to_csv(OUT / "ridge_importance.csv", index=False)

    # ---------------- replication on later recordings ----------------
    print("Replication on 2023 and 2020 recordings", flush=True)
    lag300 = {(r.a, r.b): int(r.inc300_lag) for r in pairs.itertuples()}
    for label, file_id in REPLICATION.items():
        v, ts = load(file_id, channels)
        if label.startswith("2023"):
            ts = rebuild_minute_timestamps(ts)
        rep = pd.DataFrame(v, columns=channels)
        rs = rep[sensors].to_numpy()
        finite_rows = np.isfinite(rs).all(axis=1)
        ranks = np.full_like(rs, np.nan)
        ranks[finite_rows] = rank_columns(rs[finite_rows])
        sp = correlation_matrix(ranks[finite_rows])
        inc = horizon_increments(rs, 300)
        col_sp, col_inc = f"rep_{label}_spearman", f"rep_{label}_inc300_r"
        values_sp, values_inc = [], []
        for r in pairs.itertuples():
            i, j = sensors.index(r.a), sensors.index(r.b)
            values_sp.append(sp[i, j])
            values_inc.append(fixed_lag_corr(inc[:, i], inc[:, j], lag300[(r.a, r.b)]))
        pairs[col_sp], pairs[col_inc] = values_sp, values_inc
        for g in HORIZONS:
            # rows touching a missing value (2023 has a few) are dropped for this summary
            inc_g, mean_g = horizon_increments(rs, g), window_means(rs, g)
            ok = np.isfinite(inc_g).all(axis=1) & np.isfinite(mean_g).all(axis=1)
            cc = cross_correlation(inc_g[ok], mean_g[ok])
            idx = [(sensors.index(a), sensors.index(b)) for a, b in zip(pairs.a, pairs.b)]
            pairs[f"rep_{label}_integral{g}_change_a_vs_mean_b"] = [cc[i, j] for i, j in idx]
            pairs[f"rep_{label}_integral{g}_change_b_vs_mean_a"] = [cc[j, i] for i, j in idx]
        eta_col = f"rep_{label}_eta_squared"
        eta_values = []
        cache = {}
        for r in act_pairs.itertuples():
            if r.a not in cache:
                codes = rep[r.a].to_numpy()
                ok = np.isfinite(codes)
                labels = np.where(ok, codes, -1).astype(int).astype(str)
                labels[~ok] = ""
                cache[r.a] = categorical_sensor_eta(rs, labels)
            eta_values.append(cache[r.a][sensors.index(r.b)])
        act_pairs[eta_col] = eta_values

    # ---------------- documentary overlap ----------------
    catalogue = pd.read_csv(ROOT / "configs/connection_evidence.csv")
    doc = {}
    for r in catalogue.itertuples():
        key = frozenset((r.source_channel, r.target_channel))
        doc.setdefault(key, []).append(f"{r.connection_id}:{r.relationship}:{r.evidence_basis}")
    for table in (pairs, act_pairs):
        table["documentary"] = [
            " ".join(doc.get(frozenset((a, b)), [])) for a, b in zip(table.a, table.b)
        ]
    pairs.to_csv(OUT / "sensor_sensor_candidates.csv", index=False)
    act_pairs.to_csv(OUT / "actuator_sensor_candidates.csv", index=False)

    provenance = {
        "split_summary": str(SPLIT.relative_to(ROOT)),
        "train_rows": [train["row_start"], train["row_stop"]],
        "horizons_s": HORIZONS,
        "max_lag_s": MAX_LAG,
        "block_s": BLOCK,
        "slow_window_s": SLOW_WINDOW,
        "event_horizon_s": EVENT_HORIZON,
        "min_switches_for_varying": MIN_SWITCHES,
        "co_switch_window_s": CO_SWITCH_WINDOW,
        "ridge": {
            "horizon_s": RIDGE_HORIZON,
            "stride": RIDGE_STRIDE,
            "alpha": 1e-3,
            "cv": "leave-one-6h-block-out within training",
            "features": "300 s change and 300 s mean of every other sensor (offline, lag 0; "
            "AIT401 excluded) plus time fraction in each state of varying actuators",
        },
        "replication": REPLICATION,
        "varying_actuators": varying,
        "runtime_s": round(time.time() - started, 1),
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Done in {provenance['runtime_s']} s", flush=True)


if __name__ == "__main__":
    main()
