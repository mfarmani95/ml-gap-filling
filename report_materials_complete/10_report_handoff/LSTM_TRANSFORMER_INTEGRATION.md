# Integrating the LSTM and Transformer results

**No LSTM or Transformer numbers are in this package.** Nothing here may be filled in by hand or estimated; the combined figures are created only after real result files are added.

## 1. Compatibility requirements (all must hold for a valid comparison)

| Item | Required value | How to check |
|---|---|---|
| data | SWaT 2015 normal v1, 1 s | — |
| split | train 2015-12-22 22:00 – 2015-12-26 10:00; **validation 2015-12-26 11:00 – 2015-12-27 05:00**; test unused | `02_experimental_protocol/data_splits.md` |
| normalization | errors divided by each channel's **training-period** std (`Data/shared/channels.csv` → `train_std` in the repository) | — |
| evaluation cases | exactly `02_experimental_protocol/evaluation_case_manifest_v3.csv.gz` (mask id `v3_val_seed123_w1800_s300`) | the script checks `n_hidden_seconds` per (scenario, channel) |
| hidden entries | for a block or stage case, every second in [gap_start_s, gap_stop_s) of the listed nodes. For `point`: `numpy.random.default_rng(point_seed).random((1800, 23)) < 0.1`, with columns in the scored-sensor order (FIT101 LIT101 AIT201 AIT202 AIT203 FIT201 DPIT301 FIT301 LIT301 AIT402 FIT401 LIT401 AIT501 AIT502 AIT503 AIT504 FIT501 FIT502 FIT503 PIT501 PIT502 PIT503 FIT601) | |
| stage outages | hide **sensors and actuators** of the stage; score only its scored sensors | |
| `block900_noact` | also hide all 26 actuators over the gap (optional stress test) | |
| mode | state **online (causal: only data up to each second)** or **offline**. Never compare an offline LSTM with our online GNN. | |
| scored channels | the 23 above (AIT401 and FIT504 excluded) | |

If any of these differs (other windows, gaps, normalization, or a random split), report the models **separately**. The script refuses to combine them.

## 2. File format

Copy `external_results_template.csv` to `10_report_handoff/external_results/<model>_<seed>.csv`. Use one row per (gap scenario × scored channel), with these columns:

| Column | Meaning |
|---|---|
| `model` | e.g. `LSTM`, `Transformer` |
| `model_version` | free text (commit or tag) |
| `mode` | `online` or `offline` |
| `architecture` | short description |
| `parameters` | trainable parameter count |
| `train_steps_or_epochs` | e.g. `40000 steps` or `50 epochs` |
| `seed` | integer |
| `split_id` | must be `swat2015_normal_v1_split_2015-11-15` |
| `mask_id` | must be `v3_val_seed123_w1800_s300` |
| `normalization` | must be `train_std` |
| `gap_scenario` | one of `point`, `block60`, `block300`, `block900`, `stage300`, `stage900` (optionally `block900_even`, `block900_noact`) |
| `channel` | scored sensor name |
| `n_hidden_seconds` | number of scored hidden seconds pooled in the cell |
| `sum_sq_norm_error` | Σ ((pred − true)/train_std)² over those seconds |
| `sum_abs_norm_error` | Σ \|pred − true\| / train_std |
| `change_corr` | optional (10 s change correlation, as defined in `02_experimental_protocol/evaluation_metrics.md`) |
| `coverage90`, `width90` | optional (only if the model gives intervals) |

Sums (not averages) are required, so the script can compute nRMSE exactly as we do: per-cell pooled, then macro. Per-hour-block sums (an extra `hour_block` column) are optional; they enable the paired block bootstrap.

## 3. Run the integration

From the package root:

```bash
python 10_report_handoff/combine_external_models.py 10_report_handoff/external_results/*.csv
```

The script:
1. validates the columns, ids, modes, scenarios, channels and cell counts. `n_hidden_seconds` must equal ours exactly, which is derived from the packaged sums;
2. computes primary nRMSE/nMAE and overall nRMSE/nMAE with the same macro rules;
3. writes `10_report_handoff/combined/combined_results.csv`. Our online runs appear as five-seed mean ± SD for the physics scenarios, and as single-seed for the graph phase. External models appear as single-seed or n-seed, exactly as provided; no uncertainty is invented;
4. draws `combined/combined_primary.png` **only if** at least one external file passed validation.

## 4. Reporting rules

- Online and offline go in separate tables or panels.
- A single-seed LSTM or Transformer is shown as points, without error bars. It is not given the GNN's five-seed SD.
- Under the proposal, a "beats data-driven baselines" claim needs a paired block-bootstrap interval excluding 0, on per-hour sums from the same cases.
- If the masks or splits are incompatible, say so in the report and give the numbers separately.
