"""Cosine similarity supplement to the unsplit comprehensive SWaT audit."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swat_gapfill.analysis import file_hash
from swat_gapfill.cosine import cosine_matrix, cosine_stability

ROOT = Path("Data/processed/swat_collection_v1")
OUT = Path("reports/swat/relationships/comprehensive/cosine")


def matrix_plot(matrix, names, stem, title):
    pd.DataFrame(matrix, index=names, columns=names).to_csv(
        OUT / f"{stem}.csv", index_label="channel"
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Cosine similarity")
    fig.tight_layout()
    for extension in ["png", "svg", "pdf"]:
        fig.savefig(OUT / f"{stem}.{extension}", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reference = next(
        r for r in manifest["recordings"] if Path(r["path"]).name == "SWaT_Dataset_Normal_v1.xlsx"
    )
    cache = Path("reports/manual_data/swat_full/cache") / f"{reference['file_id']}.pkl"
    if (
        file_hash(cache) != reference["numeric_cache_sha256"]
        or file_hash(Path(reference["path"])) != reference["sha256"]
    ):
        raise ValueError("Reference source/cache hash mismatch")
    frame = pd.read_pickle(cache)
    if len(frame) != 495000 or not frame.Timestamp.diff().dt.total_seconds().iloc[1:].eq(1).all():
        raise ValueError("Expected uninterrupted 2015 normal v1")
    core = manifest["channels"][:51]
    sensors = [c for c, continuous in zip(core, manifest["continuous"]) if continuous]
    values = frame[sensors].to_numpy(dtype=float)
    matrices = {
        "raw_level_cosine": cosine_matrix(values),
        "centered_level_cosine": cosine_matrix(values, center=True),
        "raw_change_cosine": cosine_matrix(np.diff(values, axis=0)),
        "centered_change_cosine": cosine_matrix(np.diff(values, axis=0), center=True),
    }
    titles = {
        "raw_level_cosine": "Raw level cosine: positive baselines can dominate; not an edge rule",
        "centered_level_cosine": "Centered level cosine (= Pearson): shared operating-level shape",
        "raw_change_cosine": "Cosine of one-second changes: aligned increments/decrements",
        "centered_change_cosine": "Centered change cosine (= first-difference Pearson)",
    }
    for stem, matrix in matrices.items():
        matrix_plot(matrix, sensors, stem, titles[stem])
    blocks = cosine_stability(values)
    np.savez_compressed(OUT / "block_cosine.npz", cosine=blocks, sensor_names=np.array(sensors))
    rows = []
    for i, source in enumerate(sensors):
        for j in range(i + 1, len(sensors)):
            full = matrices["centered_level_cosine"][i, j]
            valid = blocks[:, i, j][np.isfinite(blocks[:, i, j])]
            rows.append(
                {
                    "source": source,
                    "target": sensors[j],
                    **{key: matrix[i, j] for key, matrix in matrices.items()},
                    "cosine_valid_blocks": len(valid),
                    "cosine_block_median": np.median(valid) if len(valid) else np.nan,
                    "cosine_block_min": np.min(valid) if len(valid) else np.nan,
                    "cosine_block_max": np.max(valid) if len(valid) else np.nan,
                    "cosine_sign_agreement": np.mean(np.sign(valid) == np.sign(full))
                    if len(valid)
                    else np.nan,
                }
            )
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "all_300_sensor_pairs.csv", index=False)
    catalogue_path = OUT.parent / "all_1275_pair_catalogue.csv"
    catalogue = pd.read_csv(catalogue_path)
    changes = np.diff(values, axis=0)
    lag_rows = []
    lag_blocks = []
    for row in catalogue[catalogue.pair_type.eq("sensor_sensor")].itertuples():
        source_index, target_index = sensors.index(row.lag_source), sensors.index(row.lag_target)
        lag = int(row.best_change_lag_seconds)
        correlations = []
        for start in range(0, len(changes), 21600):
            block = changes[start : start + 21600]
            if len(block) < 3600:
                continue
            a, b = block[:, source_index], block[:, target_index]
            if lag:
                a, b = a[:-lag], b[lag:]
            correlation = cosine_matrix(np.column_stack([a, b]), center=True)[0, 1]
            lag_blocks.append(
                {
                    "source": row.source,
                    "target": row.target,
                    "lag_source": row.lag_source,
                    "lag_target": row.lag_target,
                    "lag_seconds": lag,
                    "block_start_change_row": start,
                    "correlation": correlation,
                }
            )
            if np.isfinite(correlation):
                correlations.append(correlation)
        valid = np.array(correlations)
        lag_rows.append(
            {
                "source": row.source,
                "target": row.target,
                "lag_valid_blocks": len(valid),
                "lag_block_median": np.median(valid) if len(valid) else np.nan,
                "lag_sign_agreement": np.mean(np.sign(valid) == np.sign(row.best_change_r))
                if len(valid)
                else np.nan,
            }
        )
    pd.DataFrame(lag_rows).to_csv(OUT / "all_pair_lag_stability.csv", index=False)
    pd.DataFrame(lag_blocks).to_csv(OUT / "all_pair_lag_blocks.csv", index=False)
    error_level = float(
        np.max(np.abs(matrices["centered_level_cosine"] - np.corrcoef(values, rowvar=False)))
    )
    error_change = float(
        np.max(
            np.abs(
                matrices["centered_change_cosine"]
                - np.corrcoef(np.diff(values, axis=0), rowvar=False)
            )
        )
    )
    assert error_level < 1e-10 and error_change < 1e-10
    provenance = {
        "reference": reference,
        "rows": len(values),
        "sensors": sensors,
        "sensor_pairs": len(pairs),
        "blocks": len(blocks),
        "block_seconds": 21600,
        "min_partial_block_samples": 3600,
        "centered_cosine_pearson_max_error": error_level,
        "centered_change_cosine_pearson_max_error": error_change,
        "hashes": {
            str(p): file_hash(p)
            for p in [
                manifest_path,
                cache,
                catalogue_path,
                Path(__file__),
                Path("src/swat_gapfill/cosine.py"),
            ]
        },
        "split": None,
        "scope": "Full-reference exploratory statistics; no imputation or graph selection here",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (OUT / "COSINE.md").write_text("""# Cosine similarity: what was computed and what it means

Each of the 25 continuous sensors is a vector of 495,000 one-second readings.
Cosine(x,y) = sum(x*y)/(sqrt(sum(x²))*sqrt(sum(y²))). It measures vector orientation,
not distance in engineering units. +1 means the same direction, 0 means orthogonal,
and −1 means opposite direction. Neither similarity nor orthogonality establishes
physical connectivity or independence. These are channel histories, not learned embeddings.

## Four views

- **Raw level cosine:** original readings, without centering. Positive baselines can
  make unrelated sensors look similar. Multiplicative rescaling of either sensor
  does not change cosine, but adding an offset does. This is particularly problematic
  for cross-instrument comparisons and units with different zero points. Not used
  to select edges.
- **Centered level cosine:** subtract each sensor's full-window mean before cosine.
  This equals Pearson correlation exactly. Z-scoring each channel before cosine
  gives the same result. Strong positive/negative values identify aligned/opposed
  operating-level patterns. This adds a useful view, not independent evidence beyond Pearson.
- **Raw change cosine:** compare x(t)−x(t−1) vectors at zero lag. Removing baselines
  emphasizes matched changes; a weak result can still conceal a delayed relationship.
- **Centered change cosine:** mean-center those change vectors. This equals the
  existing zero-lag first-difference Pearson correlation. Dense lag correlation is
  the centered cosine of overlapping, individually centered change vectors at each lag.

Thus cosine must not be counted as a second independent vote confirming Pearson.
A high raw value alongside a low centered value exposes baseline-driven similarity.
High centered level but weak change similarity suggests common slow trends or regimes,
not synchronized fast responses. Near-zero zero-lag cosine does not rule out lagged,
nonlinear or actuator-conditioned relationships.

![Raw levels](raw_level_cosine.png)

![Centered levels](centered_level_cosine.png)

![Changes](raw_change_cosine.png)

## Stability and scope

Centered level cosine is recalculated within each six-hour block, subtracting local
means. The final partial block is retained only if at least 3,600 samples long.
The pair table reports valid block counts, medians, ranges and sign agreement with
the full-recording centered cosine. Local centering reduces slow baseline confounding,
but cannot eliminate common controllers, operating modes or shared causes.

All 300 continuous-sensor pairs are included. Lag stability is also recomputed for all 300 pairs at their existing selected lag, replacing the earlier limited shortlist for the data-first graph. The all_pair_lag_stability.csv and all_pair_lag_blocks.csv files retain these results. Actuator integer codes are categorical:
cosine of arbitrary codes would depend on coding conventions. The existing Cramér's V,
eta-squared and transition analyses remain the appropriate categorical context; no
pump-state cosine edges are fabricated. Zero-energy vectors are undefined (NaN), not
zero similarity. The reference sensor values are finite; no missing value is filled.

No split is created. These are exploratory statistics on the full reference; after
splitting, centering, edge selection and thresholds must be evaluated using training
observations. See the data-first graph report for an explicit threshold policy and
its sensitivity analysis; this analysis alone does not label any pair as connected.
""")
    print(
        json.dumps(
            {"pairs": len(pairs), "blocks": len(blocks), "pearson_identity_error": error_level},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
