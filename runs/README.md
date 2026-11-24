# Training runs and model outputs

One folder per trained model (`runs/<name>/`):

| File | Content |
|---|---|
| `config.json` | every training argument (graph, online/offline, steps, batch, seed, ...) |
| `result.json` | parameter count, relations and edge counts, best step, graph hash |
| `log.jsonl` | training loss/MSE/MAE every 100 steps; validation quick-subset MAE every 1,000 steps |
| `val_metrics.csv`, `val_summary.csv` | evaluation v2 (MAE, RMSE, coverage, width, change_corr per scenario x channel) |
| `best.pt` | checkpoint used for scoring (v2 runs only) |

Naming:
- `v2-on-<graph>` = online (causal) model v2.
- `v2-off-<graph>` = offline model v2.
- `S*-seed0` and `on-S*-seed0` = the first model (round 1); logs and metrics only.
- Graphs: S0 none; S1-random-0 degree-preserving rewiring of S2; R-<graph>-<seed> role- and
  type-preserving rewiring; S1-full fully connected; S2 statistical; S2B S2 plus tier B;
  S4 documented; S5 S2 ∪ S4; S2bw S2 plus backwash edges; S1-full-xbw S1-full minus them.
  See `docs/graph-audit-and-s4-s5-report.md`.

`eval_v3/<run>/` holds evaluation v3 on the validation period (primary metric nRMSE):
- `summary.json`: primary endpoint (online level+flow long gaps), per-scenario means.
- `cells.csv`: nRMSE, nMAE, coverage, width, change_corr and RMSE in units, per scenario x channel.
- `sums.csv.gz`: raw error sums per scenario x hour block x channel, for exact re-aggregation
  and paired block bootstrap (`swat_gapfill.gnn.stats`).

`baselines/` holds evaluation-v2 metrics of mean, carry-forward, carry-forward with
back-fill, and linear interpolation. `queue_*.json` lists the jobs of each training round.
Comparison tables and figures: `reports/swat/gnn-results/` (v2) and
`reports/swat/gnn-results-v3/` (v3).

The completed 19-Nov-2026 comparison of all validation-v3 runs is in
`reports/swat/gnn-results-v3-completed-20261119/REPORT.md`.
It preserves the earlier v3 snapshot and adds paired-bootstrap results for all
new S4/S5, tier-B, random-control and backwash experiments. It reads validation
exports only; no new training, test evaluation or physics loss is introduced.
