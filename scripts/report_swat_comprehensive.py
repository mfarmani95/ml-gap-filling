"""Assemble a pair catalogue, 51 variable dossiers, plots and a local explorer."""

import argparse
import json
import textwrap
from contextlib import nullcontext

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_swat_comprehensive import BASE, CACHE, OUT
from matplotlib.backends.backend_pdf import PdfPages
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform


def table(frame, limit=None):
    if limit:
        frame = frame.head(limit)
    if not len(frame):
        return "No assessable entries for this selection."
    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if pd.isna(value):
                cells.append("—")
            elif isinstance(value, (float, np.floating)):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value).replace("|", ";").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def matrix(name, parent=OUT):
    return pd.read_csv(parent / f"{name}.csv", index_col=0)


def pair_key(a, b):
    return tuple(sorted([a, b]))


def make_catalogue(meta):
    core, sensors = meta["channels"], meta["sensors"]
    profile = pd.read_csv(OUT / "variable_profiles.csv").set_index("channel")
    information = pd.read_csv(OUT / "nonlinear_information_all_pairs.csv")
    info = {pair_key(r.source, r.target): r for r in information.itertuples()}
    evidence = pd.read_csv("configs/connection_evidence.csv").fillna("")
    physical = {}
    for row in evidence.to_dict("records"):
        physical.setdefault(pair_key(row["source_channel"], row["target_channel"]), []).append(row)
    pearson, spearman, diff = [
        matrix("2015_" + name, BASE) for name in ["pearson", "spearman", "difference_pearson"]
    ]
    eta = pd.read_csv(BASE / "2015_actuator_sensor_eta_squared.csv", index_col=0)
    v = matrix("actuator_cramers_v")
    adjusted, winsor = matrix("actuator_adjusted_correlation"), matrix("winsorized_correlation")
    partials = {a: matrix(f"partial_correlation_{a:g}") for a in [0.01, 0.05, 0.1]}
    lag = pd.read_csv(OUT / "dense_best_lags.csv")
    lag["strength"] = lag.r.abs()
    lag["pair"] = lag.apply(lambda r: pair_key(r.source, r.target), axis=1)
    best = (
        lag[lag.metric == "difference"]
        .sort_values(["strength", "best_lag_seconds"], ascending=[False, True])
        .drop_duplicates("pair")
    )
    lag_map = {r.pair: r for r in best.itertuples()}
    stable = pd.read_csv(OUT / "dense_selected_lag_stability_summary.csv")
    stable_map = {pair_key(r.source, r.target): r for r in stable.itertuples()}
    conditional = pd.read_csv(OUT / "all_state_conditioned_sensor_correlations.csv")
    reversals = {}
    for r in conditional.itertuples():
        marginal = pearson.loc[r.source, r.target]
        if (
            np.isfinite(r.pearson)
            and abs(r.pearson) >= 0.2
            and abs(marginal) >= 0.2
            and np.sign(r.pearson) != np.sign(marginal)
        ):
            reversals.setdefault(pair_key(r.source, r.target), []).append(
                f"{r.actuator}={r.state_code:g} (n={r.rows})"
            )
    rows = []
    for i, a in enumerate(core):
        for b in core[i + 1 :]:
            key = pair_key(a, b)
            statistic = info[key]
            documentary = physical.get(key, [])
            constant = bool(profile.loc[a, "constant"] or profile.loc[b, "constant"])
            row = {
                "source": a,
                "target": b,
                "pair_type": "sensor_sensor"
                if a in sensors and b in sensors
                else "actuator_actuator"
                if a not in sensors and b not in sensors
                else "actuator_sensor",
                "same_stage": bool(profile.loc[a, "stage"] == profile.loc[b, "stage"]),
                "identifiable_in_reference": not constant,
                "nmi": statistic.nmi,
                "information_excess": statistic.excess_over_shift_q95,
                "shift_control_q95": statistic.shift_control_q95,
                "physical_catalogue_rows": len(documentary),
                "evidence_ids": ";".join(d["connection_id"] for d in documentary),
                "catalogue_relationships": ";".join(
                    sorted({d["relationship"] for d in documentary})
                ),
                "catalogue_confidences": ";".join(sorted({d["confidence"] for d in documentary})),
                "catalogue_direction_notes": ";".join(
                    f"{d['connection_id']}: {d['source_channel']}→{d['target_channel']} ({d['physical_direction']})"
                    for d in documentary
                ),
                "verification_needed": ";".join(
                    sorted({d["verification_needed"] for d in documentary})
                ),
                "low_excitation_actuator": ";".join(
                    tag
                    for tag in [a, b]
                    if tag not in sensors and profile.loc[tag, "transitions"] < 10
                ),
            }
            flags = []
            if documentary:
                flags.append("physical_catalogue_candidate")
            if constant:
                flags.append("unidentifiable_constant_channel")
            if row["low_excitation_actuator"] and not constant:
                flags.append("fewer_than_10_actuator_transitions")
            if a in sensors and b in sensors:
                chosen = lag_map[key]
                row.update(
                    pearson=pearson.loc[a, b],
                    spearman=spearman.loc[a, b],
                    difference_r=diff.loc[a, b],
                    state_adjusted_r=adjusted.loc[a, b],
                    winsorized_r=winsor.loc[a, b],
                    partial_r_001=partials[0.01].loc[a, b],
                    partial_r_005=partials[0.05].loc[a, b],
                    partial_r_010=partials[0.1].loc[a, b],
                    lag_source=chosen.source,
                    lag_target=chosen.target,
                    best_change_lag_seconds=chosen.best_lag_seconds,
                    best_change_r=chosen.r,
                    lag_gain_over_zero=chosen.absolute_gain_over_zero,
                    lag_search_boundary=chosen.boundary_peak,
                    conditional_sign_reversals=len(reversals.get(key, [])),
                    sign_reversal_states=";".join(reversals.get(key, [])),
                )
                stability = stable_map.get(key)
                if stability is not None:
                    row.update(
                        lag_stability_valid_blocks=stability.valid_blocks,
                        lag_stability_median_r=stability.median_r,
                        lag_stability_min_r=stability.min_r,
                        lag_stability_max_r=stability.max_r,
                        lag_stability_sign_agreement=stability.sign_agreement,
                    )
                    if (
                        stability.valid_blocks >= 10
                        and stability.sign_agreement >= 0.8
                        and abs(stability.median_r) >= 0.15
                    ):
                        flags.append("stable_change_association")
                    if abs(stability.median_r) < 0.5 * abs(chosen.r):
                        flags.append("full_period_strength_exceeds_typical_block")
                if row["conditional_sign_reversals"]:
                    flags.append("state_conditional_sign_reversal")
                if (
                    abs(row["pearson"]) >= 0.5
                    and abs(row["winsorized_r"]) >= 0.2
                    and np.sign(row["pearson"]) != np.sign(row["winsorized_r"])
                ):
                    flags.append("rare_tail_or_regime_sign_sensitivity")
                if abs(row["pearson"]) >= 0.7 and abs(row["state_adjusted_r"]) < 0.2:
                    flags.append("weak_after_additive_state_adjustment")
            elif a in sensors or b in sensors:
                sensor, actuator = (a, b) if a in sensors else (b, a)
                row["eta_squared"] = eta.loc[sensor, actuator]
            else:
                row["cramers_v"] = v.loc[a, b]
            if (
                np.isfinite(statistic.excess_over_shift_q95)
                and statistic.excess_over_shift_q95 > 0.05
            ):
                flags.append("information_above_shift_control_by_005")
            row["review_flags"] = ";".join(flags) or "no_strong_screening_flag"
            rows.append(row)
    result = pd.DataFrame(rows)
    assert len(result) == 1275
    result.to_csv(OUT / "all_1275_pair_catalogue.csv", index=False)
    (OUT / "review_parameters.json").write_text(
        json.dumps(
            {
                "stable_change_association": {
                    "minimum_valid_blocks": 10,
                    "minimum_sign_agreement": 0.8,
                    "minimum_absolute_median_r": 0.15,
                },
                "dense_stability_selection": {
                    "minimum_full_absolute_r": 0.15,
                    "maximum_unordered_pairs": 60,
                },
                "low_actuator_excitation": "fewer than 10 state transitions",
                "conditional_sign_reversal": "marginal and conditional |r| >= 0.2, opposite signs, state rows >= 1000",
                "tail_regime_sign_sensitivity": "marginal |r| >=0.5, clipped |r| >=0.2, opposite signs",
                "weak_after_state_adjustment": "marginal |r| >=0.7, adjusted |r| <0.2",
                "full_period_strength_exceeds_typical_block": "|block median r| <0.5 * |full-reference best r|",
                "information_control_excess_flag": "NMI minus shifted-control q95 >0.05",
                "interpretation": "Descriptive screening choices, not probabilities, significance tests or automated graph decisions.",
            },
            indent=2,
        )
        + "\n"
    )
    return result, profile, evidence, lag


def overview_figures(meta, frame, catalogue):
    sensors = meta["sensors"]
    sensor_frame = frame[sensors]
    fig, axes = plt.subplots(3, 2, figsize=(15, 10))
    minutes = sensor_frame.groupby(np.arange(len(frame)) // 60).median()
    for stage, ax in enumerate(axes.flat, 1):
        members = [c for c in sensors if int(next(d for d in c if d.isdigit())) == stage]
        for tag in members:
            ax.plot(
                np.arange(len(minutes)) / 60,
                (minutes[tag] - sensor_frame[tag].mean()) / sensor_frame[tag].std(),
                label=tag,
                linewidth=0.8,
            )
        ax.set(
            title=f"Stage {stage}: minute medians, full-period standardized",
            xlabel="Hours from recording start",
            ylabel="Sensor SD units",
        )
        ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "sensor_time_overview.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(5, 5, figsize=(16, 14))
    for ax, tag in zip(axes.flat, sensors):
        ax.hist(frame[tag], bins=50, log=True)
        ax.set(title=tag, xlabel="Original export units", ylabel="Rows (log)")
    fig.tight_layout()
    fig.savefig(OUT / "sensor_distributions.png", dpi=150)
    plt.close(fig)
    spearman = matrix("2015_spearman", BASE)
    distance = np.clip(1 - spearman.abs().to_numpy(), 0, 1)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(13, 5))
    dendrogram(tree, labels=sensors, leaf_rotation=90, ax=ax, color_threshold=0)
    ax.set(
        title="Sensor grouping by |Spearman|: exploratory, not physical topology",
        ylabel="Average-linkage distance = 1 − |rho|",
    )
    fig.tight_layout()
    fig.savefig(OUT / "sensor_similarity_dendrogram.png", dpi=170)
    fig.savefig(OUT / "sensor_similarity_dendrogram.svg")
    plt.close(fig)
    membership = pd.DataFrame(tree, columns=["cluster_a", "cluster_b", "distance", "members"])
    membership.to_csv(OUT / "sensor_similarity_linkage.csv", index=False)
    rep = pd.read_csv(OUT / "cross_release_lag_replication.csv")
    rep["edge"] = rep.source + " → " + rep.target + " (" + rep.lag_seconds.astype(str) + " s)"
    available = rep[rep.status == "measurable"].file_id.unique()
    shown = rep[rep.file_id.isin(available)].pivot(index="edge", columns="file", values="r")
    fig, ax = plt.subplots(figsize=(18, 12))
    palette = plt.get_cmap("coolwarm").copy()
    palette.set_bad("#bfbfbf")
    im = ax.imshow(shown, vmin=-1, vmax=1, cmap=palette, aspect="auto")
    ax.set_xticks(range(len(shown.columns)), shown.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(shown.index)), shown.index, fontsize=7)
    ax.set_title("Fixed 2015 changing-signal lags across recordings; gray = unassessable")
    fig.colorbar(im, ax=ax, shrink=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "cross_release_lag_replication.png", dpi=180)
    plt.close(fig)
    # Focused dense curves include newly discovered stage-6 candidates.
    best = catalogue[catalogue.pair_type == "sensor_sensor"].copy()
    best["strength"] = best.lag_stability_median_r.abs()
    best = best.sort_values("strength", ascending=False).head(6)
    with np.load(OUT / "dense_lag_level.npz") as data:
        level = data["correlations"]
    with np.load(OUT / "dense_lag_difference.npz") as data:
        change = data["correlations"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, row in zip(axes.flat, best.itertuples()):
        i, j = sensors.index(row.lag_source), sensors.index(row.lag_target)
        for metric, cube in [("values", level), ("changes", change)]:
            curve = np.r_[cube[1:, j, i][::-1], cube[:, i, j]]
            ax.plot(np.arange(-300, 301), curve, label=metric)
        ax.axvline(row.best_change_lag_seconds, color="gray", linestyle=":")
        ax.set(
            title=f"{row.lag_source} → {row.lag_target}; peak {row.best_change_lag_seconds:g} s",
            xlabel="Lag (s); positive = first variable earlier",
            ylabel="Pearson r",
            ylim=(-1.05, 1.05),
        )
        ax.legend()
    fig.suptitle("Dense 1-second lag scan, ±300 seconds; exact overlapping observations")
    fig.tight_layout()
    fig.savefig(OUT / "dense_lag_candidates.png", dpi=170)
    fig.savefig(OUT / "dense_lag_candidates.svg")
    plt.close(fig)


def variable_dossiers(meta, frame, catalogue, profile, evidence, render_figures=True):
    folder = OUT / "variables"
    folder.mkdir(exist_ok=True)
    occupancy = pd.read_csv(OUT / "actuator_state_occupancy.csv")
    coverage = pd.read_csv("reports/manual_data/swat_full/observed_channel_coverage.csv")
    events = pd.read_csv(OUT / "transition_response_summary.csv")
    cards = []
    adjustment = pd.read_csv(OUT / "state_adjustment_diagnostics.csv").set_index("sensor")
    with PdfPages(OUT / "VARIABLE_PROFILES.pdf") if render_figures else nullcontext() as pdf:
        for tag in meta["channels"]:
            info = profile.loc[tag]
            neighbors = catalogue[(catalogue.source == tag) | (catalogue.target == tag)].copy()
            neighbors["other_variable"] = np.where(
                neighbors.source == tag, neighbors.target, neighbors.source
            )
            physical = evidence[
                (evidence.source_channel == tag) | (evidence.target_channel == tag)
            ].copy()
            physical["other_variable"] = np.where(
                physical.source_channel == tag, physical.target_channel, physical.source_channel
            )
            physical["citation"] = physical.apply(
                lambda r: f"[{r.source_id}]({r.source_url})", axis=1
            )
            sensor_neighbors = neighbors[neighbors.pair_type == "sensor_sensor"].copy()
            if len(sensor_neighbors):
                sensor_neighbors["strength"] = sensor_neighbors.best_change_r.abs()
                sensor_neighbors = sensor_neighbors.sort_values("strength", ascending=False)
            mixed = neighbors[neighbors.pair_type == "actuator_sensor"].sort_values(
                "eta_squared", ascending=False
            )
            nominal = neighbors[neighbors.pair_type == "actuator_actuator"].sort_values(
                "cramers_v", ascending=False
            )
            nonlinear = neighbors.sort_values("information_excess", ascending=False)
            local_coverage = coverage[coverage.channel == tag]
            present_count = int(local_coverage.column_present.sum())
            missing_recordings = int(
                ((local_coverage.missing_or_invalid_rows > 0) & local_coverage.column_present).sum()
            )
            state_table = occupancy[occupancy.channel == tag]
            if info.kind == "sensor":
                descriptive = pd.DataFrame(
                    [
                        info[
                            [
                                "minimum",
                                "p01",
                                "p25",
                                "median",
                                "p75",
                                "p99",
                                "maximum",
                                "mean",
                                "std",
                                "zero_change_fraction",
                                "median_absolute_change",
                            ]
                        ]
                    ]
                )
                behavior = (
                    "Original-unit sensor statistics (no transformation of the stored data):\n\n"
                    + table(descriptive)
                )
                behavior += f"\n\nAdditive actuator-state adjustment explains **{adjustment.loc[tag, 'variance_fraction_explained']:.1%}** of full-reference sensor variance. This is descriptive mean-state adjustment, not a causal effect or predictive score."
                primary_table = table(
                    sensor_neighbors[
                        [
                            "other_variable",
                            "pearson",
                            "difference_r",
                            "lag_source",
                            "lag_target",
                            "best_change_lag_seconds",
                            "best_change_r",
                            "lag_stability_median_r",
                            "review_flags",
                        ]
                    ].head(5)
                )
            else:
                behavior = (
                    f"Transitions: **{int(info.transitions):,}**. Median state dwell: **{info.median_dwell_seconds:g} seconds**.\n\n"
                    + table(state_table[["state_code", "rows", "fraction", "rare_under_1_percent"]])
                )
                primary_table = table(
                    nominal[
                        ["other_variable", "cramers_v", "low_excitation_actuator", "review_flags"]
                    ]
                    .dropna(subset=["cramers_v"])
                    .head(5)
                )
            if bool(info.constant):
                assessment = "**Unidentifiable state-change effects in the reference:** this channel is constant. Undefined associations do not mean it is physically disconnected. Review the documentary relations and other recordings."
            elif info.kind == "actuator" and info.transitions < 10:
                assessment = "**Limited excitation:** fewer than 10 transitions. A large association can reflect a single startup or regime change; it is not repeated evidence of an actuator effect."
            else:
                assessment = "Compare changing-signal strength, lag stability, nonlinear screening and physical evidence together. Statistical neighbors are candidate information paths, not confirmed physical adjacency."
            node_event = (
                events[events.actuator == tag]
                if info.kind == "actuator"
                else events[events.sensor == tag]
            )
            if len(node_event):
                node_event = node_event.copy()
                node_event["strength"] = node_event.median_post_10_60s_shift_sd.abs()
                event_table = table(
                    node_event.sort_values("strength", ascending=False)[
                        [
                            "actuator",
                            "from_code",
                            "to_code",
                            "sensor",
                            "events_used",
                            "median_post_10_60s_shift_sd",
                            "co_switch_fraction",
                        ]
                    ].head(5)
                )
            else:
                event_table = "No eligible isolated same-actuator event windows. This is not evidence of no physical effect."
            content = f"""# {tag}: variable dossier

[Comprehensive report](../COMPREHENSIVE.md) · [All variable profiles](../VARIABLE_INDEX.md)

**Stage {int(info.stage)} · {info.kind}.** {info.physical_meaning}

Meaning reference: [{info.meaning_source}]({info.meaning_source}). Engineering units and
release-specific calibration still need verification before numerical physics losses.

{assessment}

## Availability and behavior

- Reference observations: {int(info.observed):,}/{int(info.rows):,}; distinct values: {int(info.unique_values):,}.
- Column present in {present_count}/59 audited recording representations; {missing_recordings} present-column recordings contain missing/invalid observations. Counts include overlapping versions and are not independent experiments.

{behavior}

![{tag} profile]({tag}.png)

## Catalogue-proposed physical relations

{table(physical[["connection_id", "source_channel", "target_channel", "relationship", "physical_direction", "qualitative_effect", "operating_condition", "confidence", "citation", "source_locator", "verification_needed"]])}

These rows retain their source confidence and unresolved verification requirements.
The full source URLs and locators are in the evidence CSV. Old Kaggle availability
fields are ignored. Absence of a catalogue row means unresolved documentation, not
that a physical interaction is impossible.

## Strongest sensor-changing-signal neighbors or co-actuator associations

{primary_table}

For sensor pairs, positive lag means lag_source(t) precedes lag_target(t+lag).
For actuators, Cramér's V is unsigned state association. Shared control can produce
large scores without a direct physical link.

## Sensor–actuator state associations

{table(mixed[["other_variable", "eta_squared", "low_excitation_actuator", "review_flags"]].dropna(subset=["eta_squared"]).head(5))}

Eta squared describes differences across states; check state occupancy and event
counts before interpreting the score. It is not a signed correlation or causal effect.

## Nonlinear screening neighbors

{table(nonlinear[["other_variable", "nmi", "shift_control_q95", "information_excess", "review_flags"]].dropna(subset=["nmi"]).head(5))}

Information uses 12 quantile bins for sensors (ties collapse), categorical actuator
codes and a 10-second row stride. Excess is relative to 19 circular-shift controls;
it is not a significance threshold, corrected p-value or connection probability.

## Observed transition-response examples

{event_table}

Changes are standardized by full-reference sensor SD, relative to the 60-second
pre-event mean. Post-event effects average seconds 10–60. Windows require no other
transition of this same actuator from −60 to +120 seconds. Different actuators may
co-switch; co_switch_fraction exposes this confounding. Events are descriptive,
not independent interventions; types with one or few events are weak evidence.

## Graph review

Statistical neighbor tables show up to five examples for readability. All 50 pairs
for this variable remain in the pair catalogue/explorer; this does not select a
GNN neighbor count. Physical catalogue entries above are not truncated.

Retain supported physical context and mark statistical edges separately. Do not
remove this node based on a weak correlation, constant state or missing catalogue
entry. Full pair details and sensitivity flags are in `all_1275_pair_catalogue.csv`.
No graph has been changed, and the dataset remains unsplit.
"""
            (folder / f"{tag}.md").write_text(content)
            cards.append(
                {
                    "channel": tag,
                    "stage": int(info.stage),
                    "kind": info.kind,
                    "meaning": info.physical_meaning,
                    "constant": bool(info.constant),
                    "transitions": None if info.kind == "sensor" else int(info.transitions),
                    "present_recordings": present_count,
                }
            )
            if render_figures:
                # A printable page per variable, plus a PNG embedded in its dossier.
                fig, axes = plt.subplots(2, 2, figsize=(12, 8))
                fig.suptitle(
                    f"{tag} — stage {int(info.stage)} — {info.kind}\n"
                    + textwrap.fill(str(info.physical_meaning), 100),
                    fontsize=11,
                )
                if info.kind == "sensor":
                    axes[0, 0].hist(frame[tag], bins=50, log=True)
                    axes[0, 0].set(
                        xlabel="Original export units",
                        ylabel="Rows (log)",
                        title="Full-record distribution",
                    )
                    minute = frame[tag].groupby(np.arange(len(frame)) // 60).median()
                    axes[0, 1].plot(np.arange(len(minute)) / 60, minute, linewidth=0.7)
                    axes[0, 1].set(
                        xlabel="Hours from start",
                        ylabel="Original export units",
                        title="Minute medians for visualization",
                    )
                    top = sensor_neighbors.head(5)
                    axes[1, 0].barh(top.other_variable[::-1], top.best_change_r[::-1])
                    axes[1, 0].set(
                        title="Strongest tested changing-signal neighbors",
                        xlabel="Signed r at best lag (either direction)",
                        xlim=(-1, 1),
                    )
                else:
                    axes[0, 0].bar(state_table.state_code.astype(str), state_table.fraction)
                    axes[0, 0].set(
                        xlabel="Raw state code",
                        ylabel="Fraction of rows",
                        title=f"State occupancy; {int(info.transitions)} transitions",
                    )
                    mode = frame[tag].mode().iloc[0]
                    activity = (frame[tag] != mode).groupby(np.arange(len(frame)) // 60).mean()
                    axes[0, 1].plot(np.arange(len(activity)) / 60, activity, linewidth=0.7)
                    axes[0, 1].set(
                        xlabel="Hours from start",
                        ylabel="Fraction outside global modal state",
                        title="Minute activity (not an on/off interpretation)",
                        ylim=(-0.05, 1.05),
                    )
                    top = mixed.dropna(subset=["eta_squared"]).head(5)
                    axes[1, 0].barh(top.other_variable[::-1], top.eta_squared[::-1])
                    axes[1, 0].set(
                        title="Sensor state associations", xlabel="Eta squared", xlim=(0, 1)
                    )
                axes[1, 1].axis("off")
                notes = (
                    f"Reference: 2015 normal v1; {len(frame):,} rows\nColumn present: {present_count}/59 recording representations\n\n"
                    + textwrap.fill(assessment.replace("**", ""), 65)
                )
                notes += "\n\nPhysical catalogue neighbors:\n" + "\n".join(
                    textwrap.fill(f"{r.other_variable}: {r.relationship} ({r.confidence})", 65)
                    for r in physical.head(5).itertuples()
                )
                if len(physical) > 5:
                    notes += f"\n... plus {len(physical) - 5} more; see dossier."
                if not len(physical):
                    notes += "Unresolved in current catalogue."
                axes[1, 1].text(0, 1, notes, va="top", fontsize=8)
                fig.tight_layout(rect=(0, 0, 1, 0.94))
                fig.savefig(folder / f"{tag}.png", dpi=130)
                pdf.savefig(fig)
                plt.close(fig)
    index = "# All 51 original variable dossiers\n\nEach page has distributions/state behavior, physical evidence, statistical neighbors,\nnonlinear screening, event responses and graph-review limitations. No split is assigned.\n\n"
    for stage in range(1, 7):
        index += f"## Stage {stage}\n\n"
        for row in cards:
            if row["stage"] == stage:
                status = " — constant in reference" if row["constant"] else ""
                index += f"- [{row['channel']}](variables/{row['channel']}.md): {row['meaning']}{status}\n"
        index += "\n"
    (OUT / "VARIABLE_INDEX.md").write_text(index)
    return cards


def write_explorer(meta, catalogue, cards):
    payload = json.loads(catalogue.to_json(orient="records"))
    with np.load(OUT / "dense_lag_difference.npz") as data:
        cube = data["correlations"]
    cube = np.round(cube, 4)
    curves = np.where(np.isfinite(cube), cube, None).tolist()
    html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SWaT relationship explorer</title><style>body{font:15px system-ui;margin:28px;color:#172331;background:#f6f8fa}h1{margin-bottom:8px}section{background:white;border:1px solid #ddd;border-radius:8px;padding:18px;margin:16px 0}label{display:inline-block;margin:8px}select,input{padding:7px}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;padding:8px;border-bottom:1px solid #ddd}th{background:#eaf0f6;position:sticky;top:0}tr:hover{background:#eef5ff;cursor:pointer}.scroll{max-height:580px;overflow:auto}.muted{color:#526473}button{padding:8px;margin:5px}svg{width:100%;max-width:1000px;height:320px}#details{white-space:pre-wrap}a{color:#125a9b}</style>
<h1>SWaT: explore all 1,275 variable pairs</h1><p>2015 normal v1 · Full-recording exploratory statistics · No train/test split · Statistical association requires physical interpretation.</p>
<p><a href="COMPREHENSIVE.md">Detailed report</a> · <a href="VARIABLE_INDEX.md">51 variable dossiers</a> · <a href="VARIABLE_PROFILES.pdf">Printable profiles</a></p>
<section><label>Variable <select id="node"></select></label><label>Pair type <select id="type"><option value="">All</option><option>sensor_sensor</option><option>actuator_sensor</option><option>actuator_actuator</option></select></label>
<label>Sort by <select id="metric"><option value="information_excess">Information above shifted control</option><option value="best_change_r">Absolute lagged-change correlation</option><option value="pearson">Absolute Pearson</option><option value="state_adjusted_r">Absolute state-adjusted correlation</option><option value="eta_squared">Eta squared</option><option value="cramers_v">Cramér's V</option></select></label>
<label>Minimum score (|r| for correlations) <input id="minimum" type="number" min="0" step="0.05" placeholder="No cutoff"></label><label><input id="physical" type="checkbox">Physical catalogue rows only</label><p id="nodeinfo" class="muted"></p>
<p class="muted">Measures have different meanings. Blank = undefined or not applicable, not zero. Catalogue rows carry unresolved source requirements. Click a pair for details and a dense lag curve.</p><p id="count"></p><div class="scroll"><table><thead><tr><th>Variable A</th><th>Variable B</th><th>Type</th><th>Pearson</th><th>Change r</th><th>Best change r / lag</th><th>State-adjusted r</th><th>Eta²</th><th>V</th><th>NMI excess</th><th>Evidence</th><th>Flags</th></tr></thead><tbody id="rows"></tbody></table></div><button id="prev">Previous</button><button id="next">Next</button></section>
<section><h2>Selected pair</h2><div id="details">Choose a row.</div><svg id="curve" viewBox="0 0 1000 320" aria-label="Lagged change correlation"></svg><p class="muted">Positive lag: first named lag_source is earlier. Curve spans −300 to +300 seconds, using each second. It does not establish a physical delay or causal direction.</p></section>
<script>const DATA=__DATA__,CARDS=__CARDS__,SENSORS=__SENSORS__,CURVES=__CURVES__;let page=0;const $=id=>document.getElementById(id);const f=v=>typeof v==='number'&&Number.isFinite(v)?v.toFixed(3):'—';
$('node').innerHTML='<option value="">All variables</option>'+CARDS.map(c=>'<option>'+c.channel+'</option>').join('');
function score(r,m){const v=r[m];return typeof v==='number'&&Number.isFinite(v)?(m==='information_excess'?v:Math.abs(v)):-Infinity;}
function show(r){$('details').textContent=r.source+' ↔ '+r.target+'\n'+r.pair_type+'\nEvidence: '+(r.evidence_ids||'No current catalogue row')+'\n'+(r.catalogue_relationships||'')+'\nCatalogue directions: '+(r.catalogue_direction_notes||'Unresolved')+'\nCatalogue confidence: '+(r.catalogue_confidences||'Unresolved')+'\nRequired checks: '+(r.verification_needed||'Physical adjacency unresolved')+'\nFlags: '+r.review_flags+'\nStability median: '+f(r.lag_stability_median_r)+'; sign agreement: '+f(r.lag_stability_sign_agreement)+'\nConditional sign-reversal states: '+(r.sign_reversal_states||'None measured / not applicable');
const svg=$('curve');svg.replaceChildren();if(r.pair_type!=='sensor_sensor'){svg.innerHTML='<text x="25" y="50">Dense curves apply to sensor–sensor pairs; see dossiers for actuator events.</text>';return;}const a=SENSORS.indexOf(r.lag_source),b=SENSORS.indexOf(r.lag_target);let path='';for(let k=-300;k<=300;k++){const v=k>=0?CURVES[k][a][b]:CURVES[-k][b][a];if(v===null)continue;path+=(path?'L':'M')+(55+(k+300)*1.45)+','+(145-v*110)+' ';}svg.innerHTML='<line x1="55" y1="145" x2="925" y2="145" stroke="#bbb"/><line x1="490" y1="30" x2="490" y2="270" stroke="#bbb"/><path d="'+path+'" fill="none" stroke="#1565a8" stroke-width="2"/><text x="55" y="300">−300 s</text><text x="480" y="300">0 s</text><text x="885" y="300">+300 s</text><text x="10" y="40">+1</text><text x="10" y="260">−1</text><text x="70" y="20">'+r.lag_source+'(t) versus '+r.lag_target+'(t+lag), one-second changes</text>';}
function render(){const node=$('node').value,type=$('type').value,m=$('metric').value,min=$('minimum').value,physical=$('physical').checked;const card=CARDS.find(c=>c.channel===node);$('nodeinfo').textContent=card?card.meaning+' · '+card.kind+' · '+(card.constant?'Constant in reference':card.transitions===null?'Sensor':card.transitions+' transitions')+' · column present in '+card.present_recordings+'/59 recording representations':'';let rows=DATA.filter(r=>(!node||r.source===node||r.target===node)&&(!type||r.pair_type===type)&&(!physical||r.physical_catalogue_rows>0)&&(min===''||score(r,m)>=Number(min)));rows.sort((a,b)=>score(b,m)-score(a,m));page=Math.max(0,Math.min(page,Math.ceil(rows.length/100)-1));$('count').textContent=rows.length+' pairs; page '+(page+1)+' of '+Math.max(1,Math.ceil(rows.length/100));$('rows').replaceChildren();for(const r of rows.slice(page*100,page*100+100)){const tr=document.createElement('tr');const cells=[r.source,r.target,r.pair_type,f(r.pearson),f(r.difference_r),f(r.best_change_r)+(r.best_change_lag_seconds===null||r.best_change_lag_seconds===undefined?'':' / '+r.best_change_lag_seconds+' s'),f(r.state_adjusted_r),f(r.eta_squared),f(r.cramers_v),f(r.information_excess),r.evidence_ids||'—',r.review_flags];for(const c of cells){const td=document.createElement('td');td.textContent=c;tr.appendChild(td);}tr.onclick=()=>show(r);$('rows').appendChild(tr);}}
for(const id of ['node','type','metric','minimum','physical'])$(id).onchange=()=>{page=0;render()};$('prev').onclick=()=>{page--;render()};$('next').onclick=()=>{page++;render()};render();</script></html>"""
    html = (
        html.replace("__DATA__", json.dumps(payload, allow_nan=False))
        .replace("__CARDS__", json.dumps(cards))
        .replace("__SENSORS__", json.dumps(meta["sensors"]))
        .replace("__CURVES__", json.dumps(curves, allow_nan=False))
    )
    (OUT / "relationship_explorer.html").write_text(html)


def write_main_report(meta, catalogue, profile):
    constants = profile[profile.constant].index.tolist()
    low = profile[
        (profile.kind == "actuator") & (profile.transitions > 0) & (profile.transitions < 10)
    ]
    stable = catalogue[catalogue.review_flags.str.contains("stable_change_association")].copy()
    stable["strength"] = stable.lag_stability_median_r.abs()
    stable = stable.sort_values("strength", ascending=False)
    state_sensitive = catalogue[
        catalogue.review_flags.str.contains("state_conditional_sign_reversal")
    ].copy()
    state_sensitive["strength"] = state_sensitive.pearson.abs()
    state_sensitive = state_sensitive.sort_values("strength", ascending=False)
    info = catalogue.dropna(subset=["information_excess"]).sort_values(
        "information_excess", ascending=False
    )
    rep = pd.read_csv(OUT / "cross_release_lag_replication.csv")
    known_normal = rep[
        (rep.regime == "normal")
        & (rep.file_id != meta["reference_file_id"])
        & (rep.status == "measurable")
    ]
    physical_pairs = catalogue[catalogue.physical_catalogue_rows > 0]
    events = pd.read_csv(OUT / "transition_response_summary.csv")
    event_top = events[events.events_used >= 10].copy()
    event_top["strength"] = event_top.median_post_10_60s_shift_sd.abs()
    event_top = event_top.sort_values("strength", ascending=False)
    tanks = pd.read_csv(OUT / "tank_boundary_diagnostics.csv")
    adjustment = pd.read_csv(OUT / "state_adjustment_diagnostics.csv")
    sensitivity = pd.read_csv(OUT / "information_bin_stride_sensitivity.csv")
    sensitivity_summary = (
        sensitivity.groupby(["source", "target"]).nmi.agg(["min", "median", "max"]).reset_index()
    )
    sensitivity_summary["spread"] = sensitivity_summary["max"] - sensitivity_summary["min"]
    minute = pd.read_csv(OUT / "minute_scale_best_lags.csv")
    minute = minute[
        (minute.metric == "minute_mean_change")
        & (minute.lag_minutes > 0)
        & (minute.source.str.startswith("AIT") | minute.target.str.startswith("AIT"))
    ].copy()
    minute["strength"] = minute.r.abs()
    minute = minute.sort_values("strength", ascending=False)
    counts = (
        catalogue.groupby("pair_type")
        .agg(
            all_pairs=("source", "size"),
            identifiable=("identifiable_in_reference", "sum"),
            with_catalogue_relation=("physical_catalogue_rows", lambda x: int((x > 0).sum())),
        )
        .reset_index()
    )
    text = f"""# Comprehensive SWaT variable relationship audit

**Reference:** official 2015 normal v1, **495,000 consecutive one-second observations**.
**Coverage:** all **51 variables**, all **1,275 unordered pairs**, **25 sensor dossiers**
and **26 actuator dossiers**. Dense sensor lag curves inspect **every second from 0 to
300 seconds**, both directions, on values and on changes. Other releases are used
for separate, fixed-lag replication where timing and observed variation allow it.

The data remains unsplit. Neither the dataset nor graph configurations were modified.
All regression, binning, scaling and ranking in this audit are exploratory full-reference
statistics. Refit any such quantities used for modelling after a training split is chosen.

## Start here

1. [Variable index: all 51 dossiers](VARIABLE_INDEX.md).
2. [Interactive pair explorer](relationship_explorer.html): open locally in a browser,
   filter any variable or pair type, inspect evidence flags and full lag curves. No network
   connection or external JavaScript is needed.
3. [Printable 51-page variable profiles](VARIABLE_PROFILES.pdf).
4. [All 1,275 pairs and review flags](all_1275_pair_catalogue.csv).

## What can be called connected?

A documented equipment relation, a statistical information path and a causal physical
influence are different claims. This report cross-references the existing connection
catalogue, retaining each source confidence and required verification. Those entries
are proposed/documentary relationships, not all verified pipe segments. Statistical
associations provide candidate message paths and sensor redundancy clues, but do
not resolve undocumented ports, pressure taps, return paths or causal direction.

{table(counts)}

There are **{int(catalogue.identifiable_in_reference.sum())} variable pairs with both
channels varying**. The remaining **{int((~catalogue.identifiable_in_reference).sum())}**
include at least one constant channel and cannot identify state-change relationships
in this reference. They remain in the catalogue, with documentary context preserved.
All 25 sensor columns exist in every audited release; P603 is absent only in the two
June 29, 2020 workbooks. Other releases' column presence does not verify matching units,
calibration, state encoding or topology.

## 1. Individual variables and data behavior

- Reference constant channels: **{", ".join(constants)}**.
- Varying but poorly excited actuators (under 10 transitions): **{", ".join(low.index)}**.
- Each dossier reports distributions or state occupancy, transitions and dwell times,
  missing-observation context across recordings, and strongest candidate neighbors.
- Quantized/slow sensors can repeat values while still being observed. Constant values
  do not imply absent equipment. Rare operating states are not automatically bad data.

![Sensor behavior over time](sensor_time_overview.png)

Only this overview uses minute medians and full-period SD units for readability;
all association calculations use the resolutions declared below. Full distributions:
[sensor_distributions.png](sensor_distributions.png).

## 2. Linear, rank and nonlinear relationships

The earlier [Pearson](../2015_pearson.png), [Spearman](../2015_spearman.png) and
[first-difference](../2015_difference_pearson.png) matrices remain the baseline.
Pearson measures linear co-variation, Spearman monotonic rank association, and
first differences examine consecutive one-second changes. Their disagreements
are useful diagnostics, not a reason to choose whichever score is largest.

Nonlinear screening uses empirical normalized mutual information across **all pair
types**: sensors are placed in 12 quantile bins (duplicate boundaries collapse),
actuators retain categorical states. It uses 49,500 observations at a 10-second stride.
NMI = MI / sqrt(H(A)H(B)); constant marginals are undefined. NMI has no sign or direction.

For each pair, 19 seeded circular time shifts of at least 600 seconds provide a
negative-control distribution. The excess over its 95th percentile is a descriptive
screening score. **It is not an adjusted p-value, edge probability or causal test.**
Periodic dynamics can persist under shifts; decimation and bin counts affect sensitivity.
No iid significance tests are applied to the heavily autocorrelated raw rows.

{table(info[["source", "target", "pair_type", "nmi", "information_excess", "low_excitation_actuator"]].head(12))}

![Nonlinear information above shifted controls](information_excess.png)

Notice that P402/UV401/P501 can show very large state association while each switches
only once. This is largely evidence about one regime transition, not hundreds of
thousands of independent actuator experiments. Inspect occupancy and event support.

Additional sensitivity checks recompute raw NMI for the 60 strongest sensor-involving
screening pairs using 6/12/24 sensor bins and 1/10/30-second strides (nine settings).
These do not repeat the shift-control test and are not independent validation. The
following table shows pairs most sensitive to these choices; min/median/max summarize
settings, not confidence intervals. Full results: `information_bin_stride_sensitivity.csv`.

{table(sensitivity_summary.sort_values("spread", ascending=False).head(8))}

The [sensor grouping dendrogram](sensor_similarity_dendrogram.png) groups by
1−|Spearman| using average linkage. It is an exploratory similarity grouping,
not an equipment graph; negative and positive monotonic associations can group together.

## 3. Dense lag analysis and stability

FFT correlation is normalized using exact overlapping means and variances at each
lag; no circular wrap is used in the lag analysis. Positive lag compares source(t)
with target(t+lag). Both directions are retained. First-difference analysis uses
494,999 valid consecutive changes. Best lag selection searches the entire grid,
so a peak is a descriptive maximum with selection bias, not a confirmed transport delay.
Boundary peaks at 300 seconds are flagged; behavior beyond 300 seconds is untested.

Compared with the earlier sparse grid, **DPIT301 → FIT301 now peaks at 2 seconds**,
**FIT201 → AIT203 at 8 seconds**, and **AIT203 → AIT202 at 6 seconds**. These refine,
rather than independently validate, the earlier 1/10/5-second candidates.

Six-hour stability is calculated at the full-reference selected lag for up to 60
unordered pairs with |best changing-signal r|≥0.15. A `stable_change_association`
review flag requires at least 10 valid blocks, ≥80% sign agreement and |median r|≥0.15.
These are declared screening choices, not scientific significance thresholds.
Other sensor pairs retain the earlier six-hour zero-lag tables; lack of a dense-lag
stability entry means it was not selected for this more expensive check.

{table(stable[["lag_source", "lag_target", "best_change_lag_seconds", "best_change_r", "lag_stability_median_r", "lag_stability_min_r", "lag_stability_max_r", "lag_stability_sign_agreement"]].head(12))}

![Dense lags for stable candidates](dense_lag_candidates.png)

The stage-6 meter **FIT601** has stable negative lagged-change associations with
DPIT301/FIT301 in this reference. This is a useful hypothesis for the previously
unresolved stage-6 information paths; it does **not** identify the physical meter
location or prove a specific backwash/return pipe. Review it with the equipment map.

### Longer time scales: minute means, up to one hour

A complementary view uses 8,250 nonoverlapping 60-second sensor means and every lag
from 0 to 60 minutes. Level and successive-minute-change curves are saved in the
`minute_mean_*_lags.npz` files; all directed pair maxima are in
`minute_scale_best_lags.csv`. Original one-second data remains unchanged.

Examples involving analyzer channels:

{table(minute[["source", "target", "lag_minutes", "r", "zero_lag_r", "gain_over_zero", "boundary_peak"]].head(8))}

This view smooths rapid transitions and can alias cycles. Long-time associations may
reflect shared slow regimes; there is no block-stability or cross-release validation
of these additional peaks in this pass. A one-minute grid does not identify exact
travel times, and 60-minute boundary peaks require a wider horizon to investigate.
Do not compare strengths numerically with one-second-change correlations as though
they measured the same process bandwidth.

## 4. Operating-state and shared-driver sensitivity

Three complementary checks are provided:

1. Correlations within every sufficiently populated state of every varying actuator
   (at least 1,000 rows per state). These are descriptive strata with unequal durations.
2. Additive categorical actuator-state adjustment: standardized sensors are projected
   on an intercept and dummy variables for all varying actuator states, using a
   pseudoinverse for shared/collinear control states; residual correlations are reported.
   This adjusts a linear additive mean model only. It does not remove all feedback,
   interactions or unmeasured confounding and is not a causal adjustment proof.
3. Precision-matrix partial sensor correlations with shrinkage 0.01, 0.05 and 0.10.
   They are sensitive to multicollinearity and parameter choice; no value is selected
   by prediction performance or treated as a direct physical edge.

A separate 0.5–99.5% marginal clipping sensitivity check shows whether rare tails or
regimes dominate Pearson correlation. **Clipped values are never written back to the
dataset.** Rare states can be physically real and must not be silently removed.

{table(state_sensitive[["source", "target", "pearson", "spearman", "state_adjusted_r", "winsorized_r", "partial_r_005", "conditional_sign_reversals"]].head(12))}

The previously observed FIT501/PIT501 sign reversal is a concrete warning: whole-record
Pearson +0.931 versus −0.862 within P501 state code 2. Do not assign a universal signed
physics edge from a whole-record score. Exact state labels and row counts are retained
in `all_state_conditioned_sensor_correlations.csv`.

The additive exploratory design has {int(adjustment.design_columns.iloc[0])} columns
and rank {int(adjustment.design_rank.iloc[0])}. Sensor-level variance explained is
reported in each dossier and `state_adjustment_diagnostics.csv`; coefficients are
in `state_adjustment_coefficients.csv`. Large explained variance can be driven by
a rare operating period or one actuator transition and does not prove causation.

![Actuator-adjusted residual correlations](actuator_adjusted_correlation.png)

See all three partial-correlation matrices and `partial_correlation_sensitivity.csv`
for regularization sensitivity. A residual or partial correlation is still association.

## 5. Categorical actuator relationships and observed events

Sensor–actuator eta squared (earlier [matrix](../2015_actuator_sensor_eta_squared.png))
measures sensor variance associated with state membership. Actuator–actuator
[Cramér's V](actuator_cramers_v.png) measures unsigned nominal state association.
Large values can reflect shared commands, interlocks, feedback or a common regime.
Actuator numeric codes are not treated as continuous engineering measurements.

Transition windows span −60 to +120 seconds, with the same actuator required to have
no other transition inside the window. Responses are relative to its 60-second
pre-event sensor mean, divided by full-reference sensor SD. The summarized response
is the average at +10 to +60 seconds. At most 200 temporally spread events per
transition type are used; full transition counts and retained event rows are stored.
Other-actuator changes within ±5 seconds are reported as co-switch confounding.
Events are not independent interventions and nearby process dynamics can still overlap.

{table(event_top[["actuator", "from_code", "to_code", "sensor", "events_used", "median_post_10_60s_shift_sd", "co_switch_fraction"]].head(10))}

![Observed transition response profiles](transition_responses.png)

For a channel with no usable events or only one transition, event support is missing
or weak even if whole-record eta squared/NMI is close to one. This is documented in
its dossier rather than converted to a no-connection claim.

## 6. Replication across releases

The 30 strongest unordered 2015 changing-signal candidates are tested at their fixed
reference lag, with no lag re-selection in other recordings. Exact one-second runs
and finite pairs are required; no missing times are bridged. At least 1,000 pairs and
nonzero variation are necessary for a reported r. Overlapping reference versions are
excluded. All {rep.file_id.nunique()} canonical/reference-selected recording representations
are accounted for; {rep[rep.status == "measurable"].file_id.nunique()} have at least one
measurable selected pair, not necessarily all 30.

2017 coarse exports, 2023 minute-precision timestamps and June 22, 2020's 1.005-second
file are not reinterpreted as exact one-second sequences. Other files may have too
few valid pairs at some lags or constant sensors. Gray cells are unassessable, not zero.

![Fixed-lag replication](cross_release_lag_replication.png)

Known normal recordings other than the reference provide the following examples:

{table(known_normal[known_normal.source.eq("DPIT301") & known_normal.target.eq("FIT301")][["file", "lag_seconds", "r", "pairs"]])}

The DPIT301/FIT301 two-second association remains strong in these June 2020 normal
runs but is near zero in many 2021 recordings. Operating conditions, sampling gaps,
measurement behavior and release-specific calibration/topology need investigation;
this is not evidence that the physical link disappears. Unresolved and attack
recordings are retained with their regime labels and are not pooled as clean normal.
See also the earlier [cross-recording contemporary similarity](../cross_recording_similarity.csv).

## 7. Physics-oriented boundary diagnostics

For the three previously proposed tank contexts, candidate upstream-minus-downstream
flow proxies are compared with the next one-second level change. This is deliberately
an **unverified-boundary diagnostic**, not a validated mass balance. Units, tank geometry,
return/drain paths, mode-dependent branches and meter locations remain unresolved.
No equality is imposed and every `physics_loss_ready` flag remains false.

{table(tanks[["equipment", "level", "candidate_inflows", "candidate_outflows", "net_proxy_vs_next_level_change_r", "physics_loss_ready"]])}

![Tank boundary proxy diagnostics](tank_boundary_diagnostics.png)

The RO flow-sum candidate remains deferred because recirculation/bypass meter boundaries
are unresolved. Correlation cannot supply a missing boundary definition or unit conversion.

## 8. Pair catalogue and graph-review priorities

`all_1275_pair_catalogue.csv` merges type-appropriate statistics, dense-lag direction,
stability, nonlinear controls, state/tail sensitivity, partial correlations and the
physical evidence catalogue. **{len(physical_pairs)} unordered pairs** have one or more
catalogue rows. Read source confidence and verification requirements; the old Kaggle
availability and training-count columns are deliberately ignored.

Review in this order:

- Preserve documentary equipment/context relationships while resolving source uncertainties.
- Review stable changing-signal and replicated lag candidates as extra information paths.
- Condition message strength on actuator states where associations change sign or magnitude.
- Treat one-transition actuator associations and full-period scores much larger than
  typical six-hour blocks as weakly identified operating-regime evidence.
- Investigate nonlinear candidates with positive shift-control excess even when linear
  correlation is weak, but inspect their time profiles and physical context first.
- Keep constant/poorly excited and unresolved nodes; their effects may require other
  normal regimes or documentation. Same sensor type alone is not enough to connect all nodes.

Review flags are transparent screening annotations, not connection probabilities,
automatic edge acceptance or proof of independence. No graph edges were added or removed.

## Files and reproducibility

The interactive explorer contains aggregate statistics and dense lag curves, not raw
sensor histories. Everything is local and dataset-derived outputs remain excluded
from Git. Variable PNGs and the printable PDF support mentor discussion.

```bash
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_comprehensive.py
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_swat_comprehensive.py
```

The initial relationship analysis must have been run first. `provenance.json` records
the reference hash, parameters and scope; `VALIDATION.json` records numerical checks.
There are no train/test assignments, predictive scores, claimed causal effects or
numerical physics constraints fitted for deployment.

Method references: [SciPy cross-correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html),
[SciPy nominal association](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.contingency.association.html),
[SciPy Spearman correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).
"""
    (OUT / "COMPREHENSIVE.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-text",
        action="store_true",
        help="Reuse existing figures/PDF while refreshing tables and text",
    )
    args = parser.parse_args()
    meta = json.loads((OUT / "provenance.json").read_text())
    frame = pd.read_pickle(CACHE / f"{meta['reference_file_id']}.pkl")
    print("Assembling all 1,275 pair entries", flush=True)
    catalogue, profile, evidence, _ = make_catalogue(meta)
    print("Generating overview figures", flush=True)
    if not args.refresh_text:
        overview_figures(meta, frame, catalogue)
    print("Writing 51 dossiers, images and printable PDF", flush=True)
    cards = variable_dossiers(
        meta, frame, catalogue, profile, evidence, render_figures=not args.refresh_text
    )
    print("Writing local interactive pair explorer", flush=True)
    write_explorer(meta, catalogue, cards)
    write_main_report(meta, catalogue, profile)
    print("Completed", OUT / "COMPREHENSIVE.md", flush=True)


if __name__ == "__main__":
    main()
