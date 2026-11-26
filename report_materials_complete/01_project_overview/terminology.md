# Terminology

| Term | Meaning in this project |
|---|---|
| **online (causal)** | The model at second t uses only inputs at seconds ≤ t (test `test_v2_online_strictly_causal`). It is the primary mode. Run names use `-on-`. |
| **offline** | The model may also use observations after the gap: time-to-next-visible, the interpolation anchor, and two-sided convolution. Run names use `-off-`. |
| **anchor** | A baseline fill given to the model as an input feature: carry-forward online, linear interpolation offline. v2 predicts anchor + correction. |
| **scored** | Hidden entries of the 23 scored sensors. Errors are computed only there. |
| **nRMSE / nMAE** | RMSE / MAE in units of each channel's *training-period* standard deviation. |
| **primary nRMSE** | The mean over 44 cells (11 level/flow sensors × 4 long-gap scenarios) of the per-cell pooled nRMSE. |
| **overall nRMSE** | The mean over the six main scenarios of the macro mean over the 23 scored sensors. |
| **change_corr** | Correlation between predicted and recorded 10 s changes inside gaps: do the ups and downs match? |
| **coverage90 / width90** | Share of hidden true values inside the predicted 90% Gaussian interval, and that interval's mean width (normalized units). |
| **evaluation v2** | Phase 1–2 scoring: 17,302 cases, MAE/RMSE/coverage/change_corr per scenario × sensor (`runs/<run>/val_metrics.csv`). |
| **evaluation v3** | Phase 3+ scoring: 22,178 cases with raw sums per scenario × hour block × sensor (`sums.csv.gz`), allowing exact re-aggregation and bootstrap. |
| **physics evaluation** | Tank-balance and actuator-response residuals of the reconstructions (`runs/eval_physics/`), on 21,967 cases. |
| **block900_even / block900_noact** | The actuator stress test. The same 2,438 single-sensor 15 min gaps are scored twice: with actuators visible, and with all 26 actuators hidden over the gap. |
| **E0–E4** | Historical physics-phase labels. See the naming guide. |
| **seed** | The training seed: it controls initialisation, training windows and masks. Evaluation cases are fixed (seed 123) and identical for every model. |
| **group node** | AG_transfer {P101, MV201, P203} or AG_backwash {MV301, P602}: a node with no measurement that links co-switching actuators. |
| **evidence edge / membership edge** | A graph edge from statistics or documents, or a link from an actuator to its group node. |
| **reverse message** | Each edge is used in both directions, with separate weights per direction. The reverse direction is an inference path, not physical causation. |
| **tier A/B/C** | v3 edge-evidence tiers (A strong and replicated, B strong but not replicated or switch-only, C moderate and replicated). |
