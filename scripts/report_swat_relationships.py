"""Explain relationship outputs and inspect state dependence and temporal stability."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze_swat_relationships import LAGS, OUT, ROOT, differences, heatmap

from swat_gapfill.relationships import lagged_correlation


def markdown_table(frame):
    rows = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        rows.append(
            "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
        )
    return "\n".join(rows)


def main():
    provenance = json.loads((OUT / "provenance.json").read_text())
    sensors = provenance["sensors"]
    collection = json.loads((ROOT / "manifest.json").read_text())
    key = next(
        r["file_id"]
        for r in collection["recordings"]
        if r["path"] == provenance["reference"] and r["sha256"] == provenance["reference_sha256"]
    )
    cached = pd.read_pickle(f"reports/manual_data/swat_full/cache/{key}.pkl")
    values = cached[sensors].to_numpy()
    times = cached.Timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    diff = differences(values, times)
    autocorrelation = []
    for metric, array in [("level", values), ("difference", diff)]:
        for lag in LAGS:
            for j, tag in enumerate(sensors):
                a, b = array[: len(array) - lag, j], array[lag:, j]
                good = np.isfinite(a) & np.isfinite(b)
                r = np.corrcoef(a[good], b[good])[0, 1] if good.sum() >= 1000 else np.nan
                autocorrelation.append(
                    {"metric": metric, "channel": tag, "lag_seconds": lag, "r": r}
                )
    acf = pd.DataFrame(autocorrelation)
    acf.to_csv(OUT / "2015_autocorrelation.csv", index=False)
    heatmap(
        acf[acf.metric == "level"].pivot(index="channel", columns="lag_seconds", values="r"),
        "2015 normal v1: each sensor's temporal autocorrelation",
        "2015_autocorrelation",
    )
    conditional = []
    selected = [("FIT501", "PIT501"), ("FIT401", "PIT501"), ("FIT501", "PIT503")]
    for a, b in selected:
        for state, group in cached.groupby("P501"):
            conditional.append(
                {
                    "source": a,
                    "target": b,
                    "P501_state_code": state,
                    "rows": len(group),
                    "pearson": group[[a, b]].corr().iloc[0, 1],
                    "spearman": group[[a, b]].corr(method="spearman").iloc[0, 1],
                }
            )
    conditional = pd.DataFrame(conditional)
    conditional.to_csv(OUT / "2015_p501_conditional_correlations.csv", index=False)
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(13, 5))
    for state, group in cached.groupby("P501"):
        sample = group.iloc[:: max(1, len(group) // 10000)]
        ax.scatter(
            sample.FIT501,
            sample.PIT501,
            s=5,
            alpha=0.25,
            label=f"P501 code {state:g} (n={len(group):,})",
        )
    ax.set(
        xlabel="FIT501 (original exported units)",
        ylabel="PIT501 (original exported units)",
        title="Flow–pressure association depends on P501 state",
    )
    ax.legend()
    state2 = cached.loc[cached.P501 == 2]
    sample = state2.iloc[:: max(1, len(state2) // 10000)]
    zoom.scatter(sample.FIT501, sample.PIT501, s=5, alpha=0.25, color="tab:orange")
    zoom.set(
        xlabel="FIT501 (original exported units)",
        ylabel="PIT501 (original exported units)",
        title="P501 code 2: central 99% range",
        xlim=state2.FIT501.quantile([0.005, 0.995]).to_list(),
        ylim=state2.PIT501.quantile([0.005, 0.995]).to_list(),
    )
    fig.tight_layout()
    fig.savefig(OUT / "2015_flow_pressure_by_pump_state.png", dpi=180)
    fig.savefig(OUT / "2015_flow_pressure_by_pump_state.svg")
    plt.close(fig)
    chosen = [
        ("DPIT301", "FIT301", 1),
        ("FIT201", "AIT203", 10),
        ("AIT203", "AIT202", 5),
        ("PIT501", "PIT503", 0),
        ("FIT401", "FIT501", 0),
    ]
    curves = pd.read_csv(OUT / "2015_lag_correlations.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (a, b, lag) in zip(axes.flat, chosen):
        for metric in ["level", "difference"]:
            forward = curves[
                (curves.source == a) & (curves.target == b) & (curves.metric == metric)
            ]
            reverse = curves[
                (curves.source == b)
                & (curves.target == a)
                & (curves.metric == metric)
                & (curves.lag_seconds > 0)
            ].copy()
            reverse["lag_seconds"] *= -1
            curve = pd.concat([reverse, forward]).sort_values("lag_seconds")
            ax.plot(curve.lag_seconds, curve.r, marker=".", label=metric)
        ax.axvline(lag, color="gray", linestyle=":", linewidth=1)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks(
            [-300, -60, -10, 0, 10, 60, 300], ["−300", "−60", "−10", "0", "10", "60", "300"]
        )
        ax.set(
            title=f"{a} → {b}",
            xlabel="Lag (s); positive = source earlier",
            ylabel="Pearson r",
            ylim=(-1.05, 1.05),
        )
        ax.tick_params(axis="x", labelsize=8)
        ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Selected candidates: values versus one-second changes (tested lags)")
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"2015_lag_candidates.{ext}", dpi=180)
    plt.close(fig)
    blocks = []
    for a, b, lag in chosen:
        selection = diff[:, [sensors.index(a), sensors.index(b)]]
        for start in range(0, len(values), 21600):
            stop = min(start + 21600, len(values))
            if stop - start < 1000:
                continue
            corr, count = lagged_correlation(selection[start:stop], times[start:stop], lag)
            blocks.append(
                {
                    "source": a,
                    "target": b,
                    "lag_seconds": lag,
                    "block_start_row": start,
                    "block_stop_row": stop,
                    "r": corr[0, 1],
                    "pairs": count[0, 1],
                }
            )
    blocks = pd.DataFrame(blocks)
    blocks.to_csv(OUT / "2015_selected_lag_stability.csv", index=False)
    stability = (
        blocks.groupby(["source", "target", "lag_seconds"])
        .r.agg(["count", "median", "min", "max"])
        .reset_index()
    )
    stability.to_csv(OUT / "2015_selected_lag_stability_summary.csv", index=False)
    pairs = pd.read_csv(OUT / "2015_sensor_pairs.csv")
    best = pd.read_csv(OUT / "2015_best_lags.csv")
    lagged = best[(best.metric == "difference") & (best.lag_seconds > 0)].head(8)
    comparison = pd.read_csv(OUT / "cross_recording_similarity.csv")
    reference = comparison[comparison.file == "SWaT_Dataset_Normal_v1.xlsx"].iloc[0]
    cross = comparison[comparison.file != reference.file].head(8)
    report = f"""# SWaT relationships: exploratory analysis

For the expanded all-pairs audit, 51 variable dossiers, dense lag scans and interactive explorer,
read the [comprehensive follow-up](comprehensive/COMPREHENSIVE.md).

Reference: **2015 official normal v1**, all {provenance["rows"]:,} rows, with 25 continuous
sensors and 26 categorical actuators. There is no training/test split. The analysis
uses original observations without filling missing data or fitting a model.

## Variable compatibility

Every release contains the original 25 sensor columns. All 51 original sensor and
actuator columns exist except P603 in the two June 29, 2020 workbooks. Later releases
have extra devices; the cross-recording comparison uses the 25 original sensors.
Column availability does not establish equivalent units, calibration or physical routing.
See `docs/dataset-differences.md` for time steps and observation quality.

## Methods and interpretation

- Pearson: linear association between sensor values.
- Spearman: monotonic rank association, complementary to Pearson.
- First-difference Pearson: correlation between consecutive one-second changes,
  helping identify relationships beyond shared slow trends.
- Lagged Pearson on values and changes: source(t) versus target(t+lag), using
  tested lags {LAGS} seconds. Positive means the source is earlier. These are the
  strongest **tested** lags, not estimates of exact physical travel time.
- Actuator–sensor eta squared: fraction of sensor variance associated with categorical
  state membership (0–1). Constant actuators have undefined association, not zero.
- Nonoverlapping six-hour correlation blocks: descriptive temporal stability.
- Autocorrelation: each sensor's similarity to its own past, relevant to temporal context.
- Cross-recording similarity: correlation of the upper-triangle sensor Pearson profiles;
  it compares relationship structure, not time-aligned measurements from different years.

At least 1,000 observed pairs are required. Baseline lag calculations stay within exact
one-second runs, with no gap bridging or wraparound. Other releases are compared only
through contemporaneous sensor correlations in this pass; their lag analyses remain
deferred because sampling and timestamp quality differ. Overlapping reference versions
are excluded from cross-recording comparisons. No p-values or causal claims are made.

## Strong changing-signal associations

{markdown_table(pairs.head(8)[["source", "target", "pearson", "spearman", "difference_pearson"]])}

![First-difference correlations](2015_difference_pearson.png)

## Nonzero lag candidates

{markdown_table(lagged[["source", "target", "lag_seconds", "r", "pairs"]])}

The ranking searches absolute correlation over the specified grid and can favor chance
peaks. Check strength at zero lag, the full curve and temporal stability before selecting
an edge. A lag of 300 seconds is the boundary of this search, not proof that memory ends there.

![Lag curves for selected candidates](2015_lag_candidates.png)

The lag axis uses a symmetric logarithmic scale outside ±10 seconds to show short
and long lags together. Dots are tested lag values; connecting lines are visual guides.

Selected lag stability across six-hour blocks:

{markdown_table(stability)}

## Operating-state dependence: an important example

For FIT501 and PIT501, whole-record Pearson is **+0.931**, while Spearman is **−0.906**.
Conditioning on P501 state code 2 yields Pearson **−0.862** across 493,462 rows.
This shows how pooling operating conditions can change an association's sign; the
whole-record correlation must not be converted directly into a signed physical edge.
State codes are preserved without assigning new operating semantics.

{markdown_table(conditional)}

![Conditional flow–pressure relationship](2015_flow_pressure_by_pump_state.png)

Scatter points use a deterministic row-stride sample of up to approximately 10,000
per state; counts and statistics use all rows. The right panel zooms to marginal
0.5–99.5% ranges for state code 2; this cropping does not affect the statistics.

![Categorical actuator–sensor association](2015_actuator_sensor_eta_squared.png)

Constant 2015 reference channels: {", ".join(provenance["constant_reference_channels"])}.
They remain observed context nodes; this recording cannot identify effects of their
unobserved state changes. Constant-state columns appear gray in the association plot.

## Comparison with other recordings

{markdown_table(cross[["file", "rows", "sensor_pairs_compared", "correlation_structure_similarity_to_2015"]])}

Different constant sensors produce different available pair counts, and durations,
operating conditions, attack content and sampling differ. These descriptive scores are
not dataset-quality rankings or evidence that a release is suitable for training.
The 2023 score ignores timing and does not resolve its timestamp precision problem.

## Using this for the graph

Treat strong and stable associations as **statistical edge candidates**. Cross-check
them against `configs/connection_evidence.csv`, equipment paths and operating conditions.
Correlations can reflect common control, shared trends or feedback; they do not establish
a pipe connection or a physical law. Low linear correlation does not establish independence.
Keep candidate statistical edges distinguishable from documented physical edges.

The heatmaps, ranked pair tables, full lag curves, state-conditioned tables and block
stability tables support review before deciding edges. No graph configuration was changed.
If these statistics later determine learned edges, recompute them on the eventually
chosen training portion; full-recording EDA must not become held-out model-fitting input.

Reproduce from the repository root:

```bash
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/analyze_swat_relationships.py
OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_swat_relationships.py
```
"""
    (OUT / "RELATIONSHIPS.md").write_text(report)
    print(stability.to_string(index=False))
    print("Wrote", OUT / "RELATIONSHIPS.md")


if __name__ == "__main__":
    main()
