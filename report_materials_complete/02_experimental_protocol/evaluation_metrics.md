# Evaluation metrics

The code is `src/swat_gapfill/gnn/stats.py` and `evaluate.py`. All errors are computed on **hidden entries of scored sensors** in normalized units: (prediction − truth) / std_train.

| Metric | Definition | Aggregation |
|---|---|---|
| per-cell nRMSE | sqrt(Σ err² / n) over all hidden seconds of one (scenario, sensor) | pooled over cases |
| per-cell nMAE | Σ\|err\| / n | pooled |
| **primary nRMSE** | mean of per-cell nRMSE over 11 level/flow sensors × {block300, block900, stage300, stage900} = 44 cells | equal weight per cell |
| primary nMAE | the same with nMAE | |
| overall nRMSE / nMAE | for each of the 6 main scenarios, the mean over the 23 scored sensors; then the mean over scenarios | |
| change_corr | correlation of predicted and recorded 10 s changes, where both ends are hidden | per cell, then mean |
| coverage90 | share of hidden truths within mean ± 1.645·σ (Gaussian head) | per cell, then mean |
| width90 | mean of 2·1.645·σ (normalized units) | per cell, then mean |
| actuators hidden/visible | level+flow nRMSE on `block900_noact` vs `block900_even`, and their ratio | primary-style macro |
| RMSE in units | nRMSE × std_train | per cell (`rmse_units` column) |

## Do not replace

The primary endpoint is **not** a pooled RMSE over all sensors and **not** MAE. Use the macro-over-cells definition above. The function is `endpoint(sums, LEVEL_FLOW, LONG, "nrmse")`.

## Sensitivity variant

The primary endpoint without FIT502 (`primary_nrmse_without_FIT502`) is reported **as a labelled sensitivity analysis only**. FIT502 is noise-dominated.

## Physical-consistency metrics (`runs/eval_physics`)

- **Mass residual (mm):** r = ΔL* − α Σ(g·Qin* − Qout*) − b·H on the reconstructed trajectory X*. It is computed for windows of 60, 300 and 900 s (stride H/4) that contain a hidden entry of the tank's channels. Reported as MAE, RMSE, bias, the share of |r| > 3·s (violation rate), and the per-block 99th percentile.
- **Recorded reference:** the same residual computed on the recorded data for the same windows. The plant itself does not satisfy the balance exactly (MAE 1.26 mm).
- **Actuator response error:** Q* − Qphys on hidden flow seconds with visible governing actuators, split into stable (≥ 60 s after a switch) and transition seconds. Also the time-to-50% of reconstructed vs recorded switch responses.

## Uncertainty and inference

- **Within-seed paired block bootstrap.** The unit is one of the 18 hourly validation blocks: a case is assigned by the hour of its gap centre. The same resampled blocks are used for both models, with 2,000–4,000 draws and a fixed seed. The intervals reflect validation-time variability only.
- **Across seeds (phase 5).** The five paired same-seed differences are reported individually, with mean, SD and the number of seeds improved.
- **Hierarchical sensitivity interval (phase 5).** This resamples seeds (paired) and hour blocks together, 2,000 draws. It is a **sensitivity analysis, not a formal significance test**.
- **Not independent.** The 22,178 cases are not independent observations: windows overlap by 25 of their 30 minutes.
