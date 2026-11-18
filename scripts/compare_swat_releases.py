"""Compare full-row audit caches without merging releases into training data."""

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/manual_data/swat_full")


def main():
    profiles = []
    for path in sorted((OUT / "profiles").glob("*.json")):
        r = json.loads(path.read_text())
        stats = pd.read_csv(OUT / "profiles" / f"{r['file_id']}_channels.csv")
        canonical = pd.read_csv("configs/channel_dictionary.csv").channel.tolist()
        r["device_channels"] = len(r["core_name_map"])
        r["core_channels"] = sum(c in canonical for c in r["core_name_map"].values())
        r["additional_device_tags"] = sorted(set(r["core_name_map"].values()) - set(canonical))
        core_stats = stats.loc[stats.channel.isin(canonical)]
        r["core_missing_cells"] = int(core_stats["missing"].sum())
        r["core_non_numeric_or_nonfinite_cells"] = int(core_stats["non_numeric_tokens"].sum())
        r["raw_core_empty_cells"] = int(
            (core_stats["missing"] - core_stats["non_numeric_tokens"]).sum()
        )
        r["time_basis"] = (
            "Explicit offsets, where present, converted to UTC; offset-free timestamps remain wall-clock values. Cross-file timezones require documentation."
        )
        path.write_text(json.dumps(r, indent=2) + "\n")
        if r.get("pre_2000_timestamps", 0):
            times = pd.read_pickle(OUT / "cache" / f"{r['file_id']}.pkl").Timestamp
            valid_times = times[times >= pd.Timestamp("2000-01-01")]
            r["plausible_process_start"] = str(valid_times.min())
            r["plausible_process_end"] = str(valid_times.max())
        else:
            r["plausible_process_start"] = r["start"]
            r["plausible_process_end"] = r["end"]
        profiles.append(r)
    profiles.sort(key=lambda r: r["path"])
    summary = pd.DataFrame(
        [
            {
                k: r[k]
                for k in [
                    "file_id",
                    "path",
                    "sheet",
                    "rows",
                    "columns",
                    "core_channels",
                    "device_channels",
                    "start",
                    "end",
                    "invalid_timestamps",
                    "duplicate_timestamps",
                    "duplicate_core_records",
                    "backward_steps",
                    "median_positive_step_seconds",
                    "gaps_over_1_5s",
                    "core_missing_cells",
                ]
            }
            for r in profiles
        ]
    )
    summary.to_csv(OUT / "file_summary.csv", index=False)
    comparisons = []
    overlaps = []
    for a, b in itertools.combinations(profiles, 2):
        tags_a = set(a["core_name_map"].values())
        tags_b = set(b["core_name_map"].values())
        item = {
            "file_a": a["file_id"],
            "file_b": b["file_id"],
            "shared_device_tags": len(tags_a & tags_b),
            "only_a_tags": ";".join(sorted(tags_a - tags_b)),
            "only_b_tags": ";".join(sorted(tags_b - tags_a)),
            "same_normalized_device_schema": tags_a == tags_b,
            "schema_equality_does_not_prove_units_or_regime_compatibility": True,
        }
        comparisons.append(item)
        if max(
            pd.Timestamp(a["plausible_process_start"]), pd.Timestamp(b["plausible_process_start"])
        ) > min(pd.Timestamp(a["plausible_process_end"]), pd.Timestamp(b["plausible_process_end"])):
            continue
        left = pd.read_pickle(OUT / "cache" / f"{a['file_id']}.pkl")
        right = pd.read_pickle(OUT / "cache" / f"{b['file_id']}.pkl")
        common = sorted(set(left.columns) & set(right.columns) - {"Timestamp"})
        # Match only unambiguous timestamps. Repeated minute timestamps cannot be
        # resolved by choosing arbitrary rows or silently averaging measurements.
        lvalid = left.Timestamp.notna() & left.Timestamp.ge(pd.Timestamp("2000-01-01"))
        rvalid = right.Timestamp.notna() & right.Timestamp.ge(pd.Timestamp("2000-01-01"))
        lt = left.loc[lvalid, "Timestamp"]
        rt = right.loc[rvalid, "Timestamp"]
        shared_all = len(pd.Index(lt.unique()).intersection(pd.Index(rt.unique())))
        matched_left = left.loc[lvalid & ~left.Timestamp.duplicated(keep=False)].set_index(
            "Timestamp"
        )
        matched_right = right.loc[rvalid & ~right.Timestamp.duplicated(keep=False)].set_index(
            "Timestamp"
        )
        timestamps = matched_left.index.intersection(matched_right.index)
        result = {
            "file_a": a["file_id"],
            "file_b": b["file_id"],
            "shared_unique_timestamp_values": shared_all,
            "unambiguous_matched_timestamps": len(timestamps),
            "compared_channels": len(common),
            "comparison": "float64 values; rtol=1e-7, atol=1e-8; paired missing counts separately",
        }
        if len(timestamps) and common:
            x = matched_left.loc[timestamps, common].to_numpy(dtype=float)
            y = matched_right.loc[timestamps, common].to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            close = np.isclose(x, y, rtol=1e-7, atol=1e-8, equal_nan=False)
            result.update(
                {
                    "both_finite_cells": int(finite.sum()),
                    "agreeing_finite_cells": int((close & finite).sum()),
                    "finite_agreement_fraction": float((close & finite).sum() / finite.sum())
                    if finite.sum()
                    else None,
                    "missingness_disagreements": int((np.isfinite(x) != np.isfinite(y)).sum()),
                    "all_matched_cells_equal_including_missing": bool(
                        np.isclose(x, y, rtol=1e-7, atol=1e-8, equal_nan=True).all()
                    ),
                }
            )
        overlaps.append(result)
    pd.DataFrame(comparisons).to_csv(OUT / "schema_comparisons.csv", index=False)
    pd.DataFrame(overlaps).to_csv(OUT / "overlap_comparisons.csv", index=False)
    allstats = pd.concat(
        [pd.read_csv(OUT / "profiles" / f"{r['file_id']}_channels.csv") for r in profiles],
        ignore_index=True,
    )
    allstats.to_csv(OUT / "channel_quality.csv", index=False)
    # Per-file coverage and duplicate timestamps, including the 2023 time-resolution issue.
    fig, axes = plt.subplots(2, 1, figsize=(18, 12))
    labels = [Path(r["path"]).name for r in profiles]
    axes[0].bar(range(len(profiles)), [r["rows"] for r in profiles])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Rows (log scale)")
    axes[1].bar(range(len(profiles)), [r["duplicate_timestamps"] / r["rows"] for r in profiles])
    axes[1].set_ylabel("Repeated timestamp fraction")
    for ax in axes:
        ax.set_xticks(range(len(profiles)))
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "coverage_and_timestamps.png", dpi=150)
    plt.close(fig)
    lines = [
        "# SWaT release comparison: full-row audit",
        "",
        f"**{len(profiles)} unique sensor-history files/worksheets scanned.** All data rows were read, including the loose March 2026 CSV, December 2023 CSV and December 2019 workbook. Byte-identical copies are scanned once. Attack tables are documentation, not sensor-history recordings.",
        "The audit does not concatenate releases, interpolate values, choose training splits or update the graph. Cached normalized values are diagnostic artifacts only.",
        "Missing numeric cells include raw blanks and values that could not be coerced to finite numbers. For example, Boolean actuator strings are valid categorical observations, not necessarily failed sensors. Inspect non_numeric_tokens before declaring a channel unavailable; no unverified state mapping is applied.",
        "",
        "## Main findings",
        "",
        "- Official 2015 Normal_v1: 495,000 rows, 51 fully populated core channels, one-second spacing, no duplicate timestamps or records. All shared values agree with v0 after its first 1,800 seconds; do not concatenate versions.",
        "- The 2017 All.xlsx and six daily CSVs represent overlapping measurements. Each daily export matches the combined workbook on its shared timestamps; use one representation. Sampling differs from the 2015 one-second grid.",
        "- The two July 2019 versions agree on normalized device readings at all 14,996 shared timestamps. Categorical-field corrections remain relevant; matching numeric values do not make the entire exports identical.",
        "- Two June 29, 2020 workbooks lack P603; other files contain the 51 original tags, often alongside additional devices. June 22 sampling is not uniformly one second in both recordings.",
        "- The 2023 export contains 60 rows per displayed minute across 6,311 minutes. Repeated displayed timestamps are not duplicate records; precise time reconstruction needs separate validation.",
        "- Attack labels in 2015 include 37 instances of A ttack as well as attack. Preserve raw labels and normalize deliberately in a later cleaning step.",
        "- Units, actuator codes, operating conditions and graph compatibility remain release-specific even when device names match. The 2026 recordings require additional collection notes before calling them clean normal data.",
        "",
        "## Reading the results",
        "",
        "Core means the 51 December 2015 device tags. Additional devices are counted separately. Names are matched conservatively: `.Pv`, `.Status`, spaces and historian prefixes are normalized; pump speeds and alarm/status metadata are not conflated with core readings.",
        "A matching tag set establishes name-level compatibility, not matching units, calibration, topology, state encoding, operating regime or physical parameters. Full-period statistics are audit outputs, not model-fitting inputs.",
        "Timestamp offsets explicitly present in strings are converted to UTC for comparison; other timestamps remain original wall-clock values. Cross-release timezone equivalence is not assumed. Column labels and workbook epoch handling are retained in each profile.",
        "",
        "## Files",
        "",
        "| ID (prefix) | File | Rows | Core / all device tags | Start → end | Missing/coerced core cells | Repeated timestamps |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for r in profiles:
        lines.append(
            f"| {r['file_id'][:8]} | {Path(r['path']).name} | {r['rows']:,} | {r['core_channels']} / {r['device_channels']} | {r['start']} → {r['end']} | {r['core_missing_cells']:,} | {r['duplicate_timestamps']:,} |"
        )
    lines += [
        "",
        "## Record-level overlaps",
        "",
        "Only shared timestamps with exactly one row per input are paired. Approximate equality uses rtol=1e-7 and atol=1e-8; missingness disagreements are reported independently. Repeated timestamps are not silently deduplicated. Comparisons use common device channels, never assume absent columns are zero.",
        "",
        "| A | B | Shared timestamp values | Unambiguous paired rows | Finite-cell agreement | Missingness mismatches |",
        "|---|---|---:|---:|---|---|",
    ]
    names = {r["file_id"]: Path(r["path"]).name for r in profiles}
    for r in overlaps:
        lines.append(
            f"| {names[r['file_a']]} | {names[r['file_b']]} | {r['shared_unique_timestamp_values']:,} | {r['unambiguous_matched_timestamps']:,} | {r.get('finite_agreement_fraction', 'not comparable')} | {r.get('missingness_disagreements', 'not comparable')} |"
        )
    lines += [
        "",
        "## Official release descriptions",
        "",
        "The iTrust page documents 2015 normal/attack data and v1 removal of 30-minute drainage; June 2017 continuous normal operation; July 2019 normal plus attacks and a v2 categorical-field correction; December 2019 malware experiments; June 2020 no-attack runs; and December 2023 clean operation with a closed-loop/crossover transition. It does not establish the operating conditions of the supplied 2026 recordings.",
        "[iTrust SWaT dataset characteristics](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)",
        "The local 2019 collection PDF specifies 12:35–14:50 (GMT+8) normal operation and subsequent attacks. Convert documented timezones explicitly before applying these boundaries to a UTC-labeled export. Local 2022 readme identifies attack recordings. A blank 2021 annotation is not sufficient evidence of a clean run.",
        "The site labels the joint 2023 release A9 while the supplied SWaT filename says A10. Preserve source filenames and provenance instead of using release numbers alone as join keys.",
        "",
        "## Data-selection recommendation",
        "",
        "Start with official December 2015 Normal_v1 after checking its audited channel availability and sampling. Keep v0 as a provenance comparison and do not concatenate the versions. Hold attack data separately. Evaluate later normal recordings as separate experiments after state/units/topology validation, rather than treating all matched names as one stationary dataset.",
        "The 2017 normal release has irregular sampling in these exports; assess whether that resolution supports the desired gap durations. The 2023 export needs a higher-precision timestamp source or a documented reconstruction method before one-second causal evaluation. Faulty/constant channels and startup regimes require separate decisions.",
        "",
        "## Artifacts",
        "",
        "- `audit.json`: full profiles, exact duplicate-file aliases and non-history/error records.",
        "- `file_summary.csv`: per-file coverage, sampling and missingness.",
        "- `channel_quality.csv`: full-row numeric availability, range, variation and coercion failures.",
        "- `schema_comparisons.csv`: every file pair, shared/missing device names.",
        "- `overlap_comparisons.csv`: timestamp and measurement overlap checks.",
        "- `profiles/`: raw header mappings, parsing notes, extra metadata, labels and per-file details.",
        "",
        "![Coverage](plots/coverage_and_timestamps.png)",
        "",
        "![Availability](plots/core_availability.png)",
    ]
    audit_path = OUT / "audit.json"
    audit_result = json.loads(audit_path.read_text())
    audit_result["recordings"] = profiles
    audit_path.write_text(json.dumps(audit_result, indent=2) + "\n")
    (OUT / "COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("Compared", len(profiles), "recordings;", len(overlaps), "overlapping date-range pairs")


if __name__ == "__main__":
    main()
