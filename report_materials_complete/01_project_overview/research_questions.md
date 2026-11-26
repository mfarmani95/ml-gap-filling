# Research questions

Project: *Physics-Guided Graph Neural Networks for Missing Sensor Reconstruction in Water Treatment Systems* (INFO 698 capstone, Fall 2026; SWaT testbed).

The signed proposal is `Doc/Capstone_Project_Revised_14Oct2026_signed_J.pdf` in the project workspace. It is not in this package or in GitHub.

## Prespecified primary question

> Do plant topology and approximate physical constraints, encoded in a graph neural network, improve causal online reconstruction, physical consistency and uncertainty calibration during long or correlated sensor outages, compared with purely data-driven imputers?

**Primary endpoint (proposal):** normalized RMSE of **online (causal)** reconstruction of **tank-level and flow** channels under **contiguous and correlated** outages, on held-out normal operation.

The operational form used in all evaluation-v3 results is the *primary nRMSE*:
- **Cells:** 11 level and flow sensors × 4 long-gap scenarios (5 and 15 min single-sensor gaps, 5 and 15 min whole-stage outages).
- **Per cell:** pool the squared errors over all cases, divide by the training standard deviation and take the square root.
- **Combine:** take the plain mean over the 44 cells.

See [`../02_experimental_protocol/evaluation_metrics.md`](../02_experimental_protocol/evaluation_metrics.md).

**Secondary endpoints (proposal):**
- physical-residual violation;
- prediction-interval coverage and width;
- offline gap-filling error.

## Questions actually investigated, by phase

| # | Question | Phase | Evidence level |
|---|---|---|---|
| Q-G1 | Does any graph help beyond a temporal-only model (S0)? | 1, 2, 3 | single seed |
| Q-G2 | Does *which* edges matter? (random and fully connected controls) | 1, 2, 3 | single seed |
| Q-G3 | Which statistical edge-selection rule works (S2 vs S2B)? | 3 | single seed |
| Q-G4 | Does a documented physical/process graph (S4) beat statistical graphs? Does a hybrid (S5) help? | 3; also tested with 5 seeds in phase 5 (S4 vs S2B) | single seed; 5 seeds for S4 vs S2B |
| Q-G5 | Is the fully connected graph's advantage explained by specific backwash edges (FIT601)? | 3 | single seed |
| Q-G6 | How much do the models rely on actuator observations? | 3, 5 | single seed and 5 seeds |
| Q-P1 | Which tank balances and actuator–flow relations are supported by the data? | 5 (Phase A) | training-period calibration |
| Q-P2 | Does a mass-conservation loss improve online reconstruction on S4, and on S2B? | 5 | 5 seeds |
| Q-P3 | Do actuator-dynamics losses add value after mass balance? | 5 | 5 seeds |
| Q-P4 | Does lower physical residual mean better accuracy? Does physics cause oversmoothing? | 5 | 5 seeds |

**Not yet investigated:**
- **Comparisons not run:**
  - data-driven imputers from the proposal (BRITS, SAITS, GRIN);
  - the test period;
  - WADI;
  - attack-time reconstruction and detection.
- **Methods not implemented:**
  - a physics-constrained (hard) decoder;
  - abstention.

Jawad's LSTM and Transformer are external comparisons; see [`../10_report_handoff/LSTM_TRANSFORMER_INTEGRATION.md`](../10_report_handoff/LSTM_TRANSFORMER_INTEGRATION.md).
