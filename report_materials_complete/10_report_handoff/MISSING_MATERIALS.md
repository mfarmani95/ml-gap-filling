# Missing or unavailable materials

| Item | Status | Reason | Exact source or how to obtain it |
|---|---|---|---|
| LSTM and Transformer results | **missing (external)** | trained by Jawad; not in this repository | follow `LSTM_TRANSFORMER_INTEGRATION.md` |
| Test-period results | **intentionally absent** | test reserved until the design is frozen | `scripts/evaluate_v3.py` would need an explicit test option (not implemented, by design) |
| Round-1 (v1) checkpoints in GitHub | **local only** | never pushed (gitignore covers v2 only) | `/scr/farmani/SWAT/runs/{S*-seed0,on-*-seed0}/best.pt` on the training server; checksums in `09_reproducibility/run_manifests/checkpoint_manifest.csv` |
| v1 runs under evaluation v3 | **not computed** | superseded model; only evaluation-v2 metrics exist | re-score with `scripts/evaluate_v3.py <run>` on the server (v1 checkpoints load with `runs.load_run`) |
| `on-S0-from-offline-seed0` (v1) change_corr | missing | never re-scored after the shape metric was added | as above |
| Reconstruction traces for every case | **partial** | only 22 example windows are packaged; full traces would redistribute the dataset | regenerate with `scripts/export_report_traces.py` or `scripts/export_shared_data.py predictions <run>` (checkpoints in `runs/`; 2015 data in the repository's `Data/`) |
| Per-case errors (not per cell) | **partial** | evaluation v3 stores sums per scenario × hour block × channel, which is enough for every metric and the block bootstrap | per-case export would need a small change to `evaluate_v3.py` |
| Five-seed replicates of other graphs (S2, S5, S1-full, controls) | **not run** | phase 5 replicated only S4 and S2B | new training (not authorised) |
| λ sweep, hard-constraint decoder, actuator-hiding training | **not run** | out of scope for the completed phases | — |
| BRITS, SAITS, GRIN baselines; WADI; attack-time analysis | **not run** | planned in the proposal, not implemented | — |
| Original feasibility scatter and step-response images from raw training data | included as images only | they need the raw 2015 training rows | `08_figures/physics_figures/feasibility/f1–f5`; regenerate with `scripts/physics_feasibility.py` on the server |
| Tank geometry and sensor-unit documentation | **unavailable** | not in any source we have | iTrust tag sheet or P&ID (request from iTrust) |
| The signed proposal PDF | not in the package | kept outside version control (`Doc/` is gitignored) | `/scr/farmani/SWAT/Doc/Capstone_Project_Revised_14Oct2026_signed_J.pdf` |
