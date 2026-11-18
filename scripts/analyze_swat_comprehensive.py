"""Comprehensive unsplit 2015 SWaT reference relationship audit.

No dataset or graph is modified. All fits are explicitly exploratory statistics.
"""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from swat_gapfill.dependence import (
    cramers_v,
    dense_lag_correlations,
    normalized_mutual_information,
    regularized_partial_correlation,
)
from swat_gapfill.relationships import lagged_correlation

ROOT = Path("Data/processed/swat_collection_v1")
BASE = Path("reports/swat/relationships")
OUT = BASE / "comprehensive"
CACHE = Path("reports/manual_data/swat_full/cache")


def save_matrix(values, names, name, title, limits=(-1, 1), cmap="coolwarm"):
    frame = pd.DataFrame(values, index=names, columns=names)
    frame.to_csv(OUT / f"{name}.csv", index_label="channel")
    fig, ax = plt.subplots(figsize=(14, 12) if len(names) > 30 else (11, 10))
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("#bfbfbf")
    im = ax.imshow(values, vmin=limits[0], vmax=limits[1], cmap=palette)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=170)
    plt.close(fig)
    return frame


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_codes(frame, actuators):
    codes = []
    runs, transitions = [], []
    for tag in actuators:
        states, encoded = np.unique(frame[tag], return_inverse=True)
        codes.append(encoded)
        boundaries = np.r_[0, np.flatnonzero(np.diff(encoded) != 0) + 1, len(encoded)]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            runs.append(
                {
                    "channel": tag,
                    "state_code": frame[tag].iloc[start],
                    "start_row": start,
                    "stop_row": stop,
                    "duration_seconds": stop - start,
                }
            )
        for row in boundaries[1:-1]:
            transitions.append(
                {
                    "actuator": tag,
                    "row": row,
                    "from_code": frame[tag].iloc[row - 1],
                    "to_code": frame[tag].iloc[row],
                }
            )
    return np.column_stack(codes), pd.DataFrame(runs), pd.DataFrame(transitions)


def variable_profiles(frame, core, sensors, runs, transitions, dictionary):
    profiles, occupancy = [], []
    for tag in core:
        v = frame[tag]
        row = {
            "channel": tag,
            "stage": int(next(c for c in tag if c.isdigit())),
            "kind": "sensor" if tag in sensors else "actuator",
            "rows": len(v),
            "observed": int(v.notna().sum()),
            "unique_values": v.nunique(),
            "constant": v.nunique() <= 1,
            "physical_meaning": dictionary.loc[tag, "physical_meaning"],
            "meaning_source": dictionary.loc[tag, "source"],
        }
        if tag in sensors:
            row.update(
                mean=v.mean(),
                std=v.std(),
                minimum=v.min(),
                maximum=v.max(),
                p01=v.quantile(0.01),
                p25=v.quantile(0.25),
                median=v.median(),
                p75=v.quantile(0.75),
                p99=v.quantile(0.99),
                skew=v.skew(),
                zero_change_fraction=float((v.diff().iloc[1:] == 0).mean()),
                median_absolute_change=float(v.diff().abs().median()),
            )
        else:
            local = runs[runs.channel == tag]
            changes = transitions[transitions.actuator == tag]
            row.update(
                transitions=len(changes),
                median_dwell_seconds=local.duration_seconds.median(),
                minimum_dwell_seconds=local.duration_seconds.min(),
                maximum_dwell_seconds=local.duration_seconds.max(),
            )
            for state, count in v.value_counts().items():
                occupancy.append(
                    {
                        "channel": tag,
                        "state_code": state,
                        "rows": count,
                        "fraction": count / len(v),
                        "rare_under_1_percent": count / len(v) < 0.01,
                    }
                )
        profiles.append(row)
    profile = pd.DataFrame(profiles)
    profile.to_csv(OUT / "variable_profiles.csv", index=False)
    pd.DataFrame(occupancy).to_csv(OUT / "actuator_state_occupancy.csv", index=False)
    runs.to_csv(OUT / "actuator_dwell_runs.csv", index=False)
    transitions.to_csv(OUT / "actuator_transitions.csv", index=False)
    return profile


def information_analysis(frame, core, sensors, actuator_codes, actuators):
    sample_rows = np.arange(0, len(frame), 10)
    codes, bins = [], []
    for tag in core:
        if tag in sensors:
            edges = np.unique(np.quantile(frame[tag], np.linspace(0, 1, 13)))
            codes.append(
                np.searchsorted(edges[1:-1], frame[tag].to_numpy()[sample_rows], side="right")
            )
            bins.append(
                {"channel": tag, "kind": "12_quantile_bins_ties_collapsed", "edges": edges.tolist()}
            )
        else:
            codes.append(actuator_codes[sample_rows, actuators.index(tag)])
            bins.append(
                {
                    "channel": tag,
                    "kind": "categorical_state",
                    "codes": sorted(frame[tag].unique().tolist()),
                }
            )
    codes = np.column_stack(codes)
    rng = np.random.default_rng(42)
    shifts = rng.choice(np.arange(60, len(codes) - 60), size=19, replace=False)
    shifted = {
        (j, int(shift)): np.roll(codes[:, j], shift) for j in range(len(core)) for shift in shifts
    }
    rows = []
    matrix = np.full((len(core), len(core)), np.nan)
    excess = matrix.copy()
    for i, a in enumerate(core):
        for j in range(i + 1, len(core)):
            observed = normalized_mutual_information(codes[:, i], codes[:, j])
            controls = (
                np.array(
                    [
                        normalized_mutual_information(codes[:, i], shifted[j, int(shift)])
                        for shift in shifts
                    ]
                )
                if np.isfinite(observed)
                else np.full(len(shifts), np.nan)
            )
            q95 = np.quantile(controls, 0.95) if np.isfinite(controls).all() else np.nan
            median = np.median(controls)
            matrix[i, j] = matrix[j, i] = observed
            excess[i, j] = excess[j, i] = observed - q95
            rows.append(
                {
                    "source": a,
                    "target": core[j],
                    "nmi": observed,
                    "shift_control_median": median,
                    "shift_control_q95": q95,
                    "excess_over_shift_q95": observed - q95,
                    "sample_rows": len(codes),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "nonlinear_information_all_pairs.csv", index=False)
    (OUT / "information_parameters.json").write_text(
        json.dumps(
            {
                "stride_rows": 10,
                "samples": len(codes),
                "quantile_bins": bins,
                "circular_shifts_in_sample_rows": shifts.tolist(),
                "seed": 42,
                "interpretation": "Descriptive negative control, not adjusted p-values or a causal test. Periodic relationships may persist under shifts.",
            },
            indent=2,
        )
        + "\n"
    )
    save_matrix(
        matrix,
        core,
        "nonlinear_information",
        "Normalized information: all 51 channels (10-second stride)",
        (0, 1),
        "viridis",
    )
    save_matrix(
        excess,
        core,
        "information_excess",
        "Information minus 95th percentile circular-shift control",
        (-0.5, 0.5),
    )
    return result


def adjusted_correlations(frame, sensors, actuator_codes, actuators):
    x = frame[sensors].to_numpy()
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    design = [np.ones(len(x))]
    design_names = ["intercept"]
    for j, tag in enumerate(actuators):
        for state in np.unique(actuator_codes[:, j])[1:]:
            design.append((actuator_codes[:, j] == state).astype(float))
            design_names.append(f"{tag}={np.unique(frame[tag])[state]:g}")
    design = np.column_stack(design)
    gram = design.T @ design
    beta = np.linalg.pinv(gram, rcond=1e-10) @ (design.T @ z)
    residual = z - design @ beta
    pd.DataFrame(beta, index=design_names, columns=sensors).to_csv(
        OUT / "state_adjustment_coefficients.csv", index_label="predictor"
    )
    pd.DataFrame(
        {
            "sensor": sensors,
            "variance_fraction_explained": 1 - residual.var(axis=0),
            "design_columns": design.shape[1],
            "design_rank": np.linalg.matrix_rank(gram),
        }
    ).to_csv(OUT / "state_adjustment_diagnostics.csv", index=False)
    adjusted = save_matrix(
        np.corrcoef(residual, rowvar=False),
        sensors,
        "actuator_adjusted_correlation",
        "Sensor correlations after additive actuator-state adjustment",
    )
    sensitivity = []
    for alpha in [0.01, 0.05, 0.1]:
        partial = regularized_partial_correlation(x, alpha)
        save_matrix(
            partial,
            sensors,
            f"partial_correlation_{alpha:g}",
            f"Partial sensor correlations: shrinkage={alpha:g}",
        )
        for i, a in enumerate(sensors):
            for j in range(i + 1, len(sensors)):
                sensitivity.append(
                    {
                        "source": a,
                        "target": sensors[j],
                        "shrinkage": alpha,
                        "partial_r": partial[i, j],
                    }
                )
    pd.DataFrame(sensitivity).to_csv(OUT / "partial_correlation_sensitivity.csv", index=False)
    clipped = (
        frame[sensors]
        .clip(lower=frame[sensors].quantile(0.005), upper=frame[sensors].quantile(0.995), axis=1)
        .corr()
    )
    save_matrix(
        clipped.to_numpy(),
        sensors,
        "winsorized_correlation",
        "Sensitivity: clip marginal 0.5–99.5% (rare states may be real)",
    )
    conditions = []
    for actuator in actuators:
        if frame[actuator].nunique() < 2:
            continue
        for state, group in frame.groupby(actuator):
            if len(group) < 1000:
                continue
            correlation = group[sensors].corr(min_periods=1000)
            for i, a in enumerate(sensors):
                for j in range(i + 1, len(sensors)):
                    conditions.append(
                        {
                            "actuator": actuator,
                            "state_code": state,
                            "rows": len(group),
                            "source": a,
                            "target": sensors[j],
                            "pearson": correlation.iloc[i, j],
                        }
                    )
    pd.DataFrame(conditions).to_csv(
        OUT / "all_state_conditioned_sensor_correlations.csv", index=False
    )
    return adjusted, clipped


def lag_analysis(frame, sensors):
    values = frame[sensors].to_numpy()
    differences = np.diff(values, axis=0)
    summaries = []
    for metric, array in [("level", values), ("difference", differences)]:
        print(f"Dense lags: {metric}, all 0–300 seconds", flush=True)
        cube = dense_lag_correlations(array, 300)
        np.savez_compressed(
            OUT / f"dense_lag_{metric}.npz",
            correlations=cube,
            channels=np.array(sensors),
            lag_seconds=np.arange(301),
            pairs=len(array) - np.arange(301),
        )
        curve_rows = []
        for i, a in enumerate(sensors):
            for j, b in enumerate(sensors):
                if i == j:
                    continue
                curve = cube[:, i, j]
                lag = int(np.nanargmax(np.abs(curve)))
                summaries.append(
                    {
                        "metric": metric,
                        "source": a,
                        "target": b,
                        "best_lag_seconds": lag,
                        "r": curve[lag],
                        "zero_lag_r": curve[0],
                        "absolute_gain_over_zero": abs(curve[lag]) - abs(curve[0]),
                        "boundary_peak": lag == 300,
                        "pairs": len(array) - lag,
                    }
                )
                for t, r in enumerate(curve):
                    curve_rows.append({"source": a, "target": b, "lag_seconds": t, "r": r})
        pd.DataFrame(curve_rows).to_csv(
            OUT / f"dense_lag_{metric}.csv.gz", index=False, compression="gzip"
        )
    best = pd.DataFrame(summaries)
    best.to_csv(OUT / "dense_best_lags.csv", index=False)
    selected = best[(best.metric == "difference") & (best.r.abs() >= 0.15)].copy()
    # Keep at most 60 unordered pairs, prioritizing changing-signal strength.
    selected["absolute_r"] = selected.r.abs()
    selected["unordered"] = selected.apply(lambda r: "|".join(sorted([r.source, r.target])), axis=1)
    selected = (
        selected.sort_values("absolute_r", ascending=False).drop_duplicates("unordered").head(60)
    )
    times = frame.Timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)[1:]
    stability = []
    for row in selected.itertuples():
        pair = differences[:, [sensors.index(row.source), sensors.index(row.target)]]
        for start in range(0, len(pair), 21600):
            stop = min(len(pair), start + 21600)
            if stop - start < 1000:
                continue
            corr, count = lagged_correlation(
                pair[start:stop], times[start:stop], row.best_lag_seconds
            )
            stability.append(
                {
                    "source": row.source,
                    "target": row.target,
                    "lag_seconds": row.best_lag_seconds,
                    "block_start_row": start + 1,
                    "r": corr[0, 1],
                    "pairs": count[0, 1],
                    "same_sign_as_full": bool(np.sign(corr[0, 1]) == np.sign(row.r))
                    if np.isfinite(corr[0, 1])
                    else np.nan,
                }
            )
    stability = pd.DataFrame(stability)
    stability.to_csv(OUT / "dense_selected_lag_stability.csv", index=False)
    aggregate = (
        stability.groupby(["source", "target", "lag_seconds"])
        .agg(
            valid_blocks=("r", "count"),
            median_r=("r", "median"),
            min_r=("r", "min"),
            max_r=("r", "max"),
            sign_agreement=("same_sign_as_full", "mean"),
        )
        .reset_index()
    )
    aggregate.to_csv(OUT / "dense_selected_lag_stability_summary.csv", index=False)
    return best, aggregate


def transition_analysis(frame, sensors, actuators, transitions):
    values = frame[sensors].to_numpy()
    scale = values.std(axis=0)
    summaries, profiles, events = [], [], []
    for (actuator, from_code, to_code), group in transitions.groupby(
        ["actuator", "from_code", "to_code"]
    ):
        same_actuator = transitions[transitions.actuator == actuator].row.to_numpy()
        valid = []
        coincident = []
        for row in group.row:
            if row < 60 or row + 120 >= len(frame):
                continue
            neighbors = same_actuator[(same_actuator >= row - 60) & (same_actuator <= row + 120)]
            if len(neighbors) != 1:
                continue
            nearby = transitions[
                (transitions.actuator != actuator)
                & (transitions.row >= row - 5)
                & (transitions.row <= row + 5)
            ]
            valid.append(row)
            coincident.append(nearby.actuator.nunique())
            events.append(
                {
                    "actuator": actuator,
                    "from_code": from_code,
                    "to_code": to_code,
                    "row": row,
                    "other_actuators_switching_within_5s": nearby.actuator.nunique(),
                    "used_in_summary": False,
                }
            )
        if not valid:
            continue
        isolated_events_available = len(valid)
        if len(valid) > 200:
            selection = np.linspace(0, len(valid) - 1, 200).astype(int)
            valid = np.array(valid)[selection].tolist()
            coincident = np.array(coincident)[selection].tolist()
        selected_rows = set(valid)
        for event in events:
            if (
                event["actuator"] == actuator
                and event["from_code"] == from_code
                and event["to_code"] == to_code
            ):
                event["used_in_summary"] = event["row"] in selected_rows
        windows = np.array([values[row - 60 : row + 121] for row in valid])
        changes = (windows - windows[:, :60].mean(axis=1)[:, None, :]) / scale
        effect = changes[:, 70:121].mean(axis=1)
        median_curve = np.median(changes, axis=0)
        low, high = np.quantile(changes, [0.25, 0.75], axis=0)
        for j, sensor in enumerate(sensors):
            summaries.append(
                {
                    "actuator": actuator,
                    "from_code": from_code,
                    "to_code": to_code,
                    "sensor": sensor,
                    "events_used": len(valid),
                    "isolated_events_available": isolated_events_available,
                    "total_transitions": len(group),
                    "median_post_10_60s_shift_sd": np.median(effect[:, j]),
                    "effect_q25": np.quantile(effect[:, j], 0.25),
                    "effect_q75": np.quantile(effect[:, j], 0.75),
                    "co_switch_fraction": float(np.mean(np.array(coincident) > 0)),
                }
            )
            for k, second in enumerate(range(-60, 121)):
                profiles.append(
                    {
                        "actuator": actuator,
                        "from_code": from_code,
                        "to_code": to_code,
                        "sensor": sensor,
                        "seconds_from_transition": second,
                        "median_shift_sd": median_curve[k, j],
                        "q25": low[k, j],
                        "q75": high[k, j],
                        "events": len(valid),
                    }
                )
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "transition_response_summary.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "transition_events.csv", index=False)
    profile = pd.DataFrame(profiles)
    profile.to_csv(OUT / "transition_response_profiles.csv.gz", index=False, compression="gzip")
    if len(summary):
        eligible = summary[summary.events_used >= 10].copy()
        eligible["strength"] = eligible.median_post_10_60s_shift_sd.abs()
        top = eligible.sort_values("strength", ascending=False).head(6)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, row in zip(axes.flat, top.itertuples()):
            curve = profile[
                (profile.actuator == row.actuator)
                & (profile.from_code == row.from_code)
                & (profile.to_code == row.to_code)
                & (profile.sensor == row.sensor)
            ]
            ax.plot(curve.seconds_from_transition, curve.median_shift_sd)
            ax.fill_between(curve.seconds_from_transition, curve.q25, curve.q75, alpha=0.2)
            ax.axvline(0, color="gray", linestyle=":")
            ax.set(
                title=f"{row.actuator} {row.from_code:g}→{row.to_code:g}: {row.sensor}\nn={row.events_used}, co-switch={row.co_switch_fraction:.0%}",
                xlabel="Seconds from actuator transition",
                ylabel="Change / full-record sensor SD",
            )
        for ax in axes.flat[len(top) :]:
            ax.axis("off")
        fig.suptitle("Observed event responses: confounded associations, not interventions")
        fig.tight_layout()
        fig.savefig(OUT / "transition_responses.png", dpi=170)
        fig.savefig(OUT / "transition_responses.svg")
        plt.close(fig)
    return summary


def cross_release_replication(manifest, sensors, best):
    selected = best[best.metric == "difference"].copy()
    selected["strength"] = selected.r.abs()
    selected["unordered"] = selected.apply(lambda r: "|".join(sorted([r.source, r.target])), axis=1)
    selected = (
        selected.sort_values("strength", ascending=False).drop_duplicates("unordered").head(30)
    )
    rows = []
    for record in manifest["recordings"]:
        if record["recording_status"] == "overlap_reference":
            continue
        cache_path = CACHE / f"{record['file_id']}.pkl"
        if digest(cache_path) != record["numeric_cache_sha256"]:
            raise ValueError(f"Cross-release cache changed: {cache_path}")
        cached = pd.read_pickle(cache_path)
        times = cached.Timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        values = cached.reindex(columns=sensors).to_numpy()
        differences = np.diff(values, axis=0)
        exact = (np.diff(times) == 1_000_000_000) & (times[:-1] >= pd.Timestamp("2000-01-01").value)
        differences[~exact] = np.nan
        for row in selected.itertuples():
            pair = differences[:, [sensors.index(row.source), sensors.index(row.target)]]
            corr, count = lagged_correlation(pair, times[1:], row.best_lag_seconds)
            rows.append(
                {
                    "file_id": record["file_id"],
                    "file": Path(record["path"]).name,
                    "regime": record["regime"],
                    "recording_status": record["recording_status"],
                    "source": row.source,
                    "target": row.target,
                    "lag_seconds": row.best_lag_seconds,
                    "reference_r": row.r,
                    "r": corr[0, 1],
                    "pairs": count[0, 1],
                    "status": "measurable"
                    if np.isfinite(corr[0, 1])
                    else "insufficient_exact_1s_pairs_or_constant",
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "cross_release_lag_replication.csv", index=False)
    return result


def physics_diagnostics(frame):
    specifications = json.loads(Path("configs/physical_constraint_candidates.json").read_text())
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, spec in zip(axes, [s for s in specifications if "level" in s]):
        level_rate = frame[spec["level"]].diff().to_numpy()[1:]
        upstream = frame[spec["candidate_inflows"]].sum(axis=1).to_numpy()[:-1]
        downstream = frame[spec["candidate_outflows"]].sum(axis=1).to_numpy()[:-1]
        net = upstream - downstream
        # This is only a boundary diagnostic; units/geometry/extra branches remain unresolved.
        r = np.corrcoef(net, level_rate)[0, 1]
        rows.append(
            {
                "constraint_id": spec["constraint_id"],
                "equipment": spec["equipment"],
                "level": spec["level"],
                "candidate_inflows": ";".join(spec["candidate_inflows"]),
                "candidate_outflows": ";".join(spec["candidate_outflows"]),
                "net_proxy_vs_next_level_change_r": r,
                "physics_loss_ready": False,
                "limitations": spec["needed"]
                + "; additional paths: "
                + ";".join(spec["additional_paths"]),
            }
        )
        ax.hexbin(net[::10], level_rate[::10], gridsize=60, bins="log", mincnt=1)
        ax.set(
            title=f"{spec['equipment']}: proxy diagnostic r={r:.3f}",
            xlabel="Candidate inflow − outflow (unverified units)",
            ylabel="Next one-second level change",
        )
    fig.suptitle("Boundary hypotheses only: no validated mass-balance equality")
    fig.tight_layout()
    fig.savefig(OUT / "tank_boundary_diagnostics.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "tank_boundary_diagnostics.csv", index=False)


def multiscale_and_information_sensitivity(frame, core, sensors, actuators, codes):
    """Longer time scales and bin/stride sensitivity complement the primary analysis."""
    minute = frame[sensors].to_numpy().reshape(-1, 60, len(sensors)).mean(axis=1)
    rows = []
    for metric, array in [
        ("minute_mean_level", minute),
        ("minute_mean_change", np.diff(minute, axis=0)),
    ]:
        cube = dense_lag_correlations(array, 60)
        np.savez_compressed(
            OUT / f"{metric}_lags.npz",
            correlations=cube,
            channels=np.array(sensors),
            lag_minutes=np.arange(61),
        )
        for i, a in enumerate(sensors):
            for j, b in enumerate(sensors):
                if i == j:
                    continue
                lag = int(np.argmax(np.abs(cube[:, i, j])))
                rows.append(
                    {
                        "metric": metric,
                        "source": a,
                        "target": b,
                        "lag_minutes": lag,
                        "r": cube[lag, i, j],
                        "zero_lag_r": cube[0, i, j],
                        "gain_over_zero": abs(cube[lag, i, j]) - abs(cube[0, i, j]),
                        "pairs": len(array) - lag,
                        "boundary_peak": lag == 60,
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "minute_scale_best_lags.csv", index=False)
    information = pd.read_csv(OUT / "nonlinear_information_all_pairs.csv")
    selection = (
        information[information.source.isin(sensors) | information.target.isin(sensors)]
        .dropna(subset=["nmi"])
        .sort_values("excess_over_shift_q95", ascending=False)
        .head(60)
    )
    sensitivity = []
    for bins in [6, 12, 24]:
        quantiles = {
            tag: np.unique(np.quantile(frame[tag], np.linspace(0, 1, bins + 1))) for tag in sensors
        }
        for stride in [1, 10, 30]:
            discretized = {}
            for tag in core:
                if tag in sensors:
                    discretized[tag] = np.searchsorted(
                        quantiles[tag][1:-1], frame[tag].to_numpy()[::stride], side="right"
                    )
                else:
                    discretized[tag] = codes[::stride, actuators.index(tag)]
            for row in selection.itertuples():
                score = normalized_mutual_information(
                    discretized[row.source], discretized[row.target]
                )
                sensitivity.append(
                    {
                        "source": row.source,
                        "target": row.target,
                        "sensor_bins": bins,
                        "stride_seconds": stride,
                        "rows": len(discretized[row.source]),
                        "nmi": score,
                    }
                )
    pd.DataFrame(sensitivity).to_csv(OUT / "information_bin_stride_sensitivity.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    reference = next(
        r for r in manifest["recordings"] if Path(r["path"]).name == "SWaT_Dataset_Normal_v1.xlsx"
    )
    if digest(Path(reference["path"])) != reference["sha256"]:
        raise ValueError("Reference source changed")
    if digest(CACHE / f"{reference['file_id']}.pkl") != reference["numeric_cache_sha256"]:
        raise ValueError("Reference diagnostic cache changed")
    frame = pd.read_pickle(CACHE / f"{reference['file_id']}.pkl")
    if not (frame.Timestamp.diff().dt.total_seconds().iloc[1:] == 1).all():
        raise ValueError("Dense reference analysis requires uninterrupted one-second data")
    core = manifest["channels"][:51]
    sensors = [c for c, numeric in zip(core, manifest["continuous"]) if numeric]
    actuators = [c for c in core if c not in sensors]
    dictionary = pd.read_csv("configs/channel_dictionary.csv").set_index("channel")
    print("Profiles and actuator transitions", flush=True)
    codes, runs, transitions = state_codes(frame, actuators)
    profile = variable_profiles(frame, core, sensors, runs, transitions, dictionary)
    print("Nonlinear information and circular-shift controls", flush=True)
    information_analysis(frame, core, sensors, codes, actuators)
    print("Partial and state-conditioned sensor associations", flush=True)
    adjusted_correlations(frame, sensors, codes, actuators)
    v = np.full((len(actuators), len(actuators)), np.nan)
    for i, a in enumerate(actuators):
        for j in range(i + 1, len(actuators)):
            if (
                profile.set_index("channel").loc[a, "constant"]
                or profile.set_index("channel").loc[actuators[j], "constant"]
            ):
                continue
            v[i, j] = v[j, i] = cramers_v(codes[:, i], codes[:, j])
    save_matrix(
        v,
        actuators,
        "actuator_cramers_v",
        "Actuator state association: Cramér's V",
        (0, 1),
        "viridis",
    )
    best, stability = lag_analysis(frame, sensors)
    print("Transition response analysis", flush=True)
    transition_analysis(frame, sensors, actuators, transitions)
    print("Cross-release replication at fixed reference lags", flush=True)
    cross_release_replication(manifest, sensors, best)
    physics_diagnostics(frame)
    print("Minute-scale lags and information sensitivity", flush=True)
    multiscale_and_information_sensitivity(frame, core, sensors, actuators, codes)
    metadata = {
        "reference": reference["path"],
        "reference_sha256": reference["sha256"],
        "reference_file_id": reference["file_id"],
        "reference_rows": len(frame),
        "channels": core,
        "sensors": sensors,
        "actuators": actuators,
        "pairs": len(core) * (len(core) - 1) // 2,
        "dense_lags_seconds": [0, 300, 1],
        "split_assignment": None,
        "minimum_pairs": 1000,
        "partial_shrinkages": [0.01, 0.05, 0.1],
        "conditional_minimum_state_rows": 1000,
        "event_window_seconds": [-60, 120],
        "event_effect_window_seconds": [10, 60],
        "event_cap_per_transition_type": 200,
        "mi_sample_stride_seconds": 10,
        "mi_shift_controls": 19,
        "mi_bins": 12,
        "additional_time_scale": "Nonoverlapping 60-second sensor means; all lags 0–60 minutes, exploratory only",
        "information_sensitivity": "Top 60 sensor-involving pairs; bins 6/12/24 and stride 1/10/30 seconds; raw NMI sensitivity, not additional shift tests",
        "statistics_scope": "Full-recording exploratory fitting; not prediction, causal identification, validation or trained graph construction.",
        "software": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "collection_manifest_sha256": digest(ROOT / "manifest.json"),
        "connection_evidence_sha256": digest(Path("configs/connection_evidence.csv")),
        "analysis_script_sha256": digest(Path(__file__)),
        "physical_evidence_note": "Use relationship/source/confidence fields only. Old Kaggle availability and training-count fields in connection_evidence.csv are stale for this reference and are ignored.",
    }
    (OUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # The pair catalogue and variable narratives are assembled by the companion reporter.
    print("Completed comprehensive numeric analysis", flush=True)


if __name__ == "__main__":
    main()
