# Graph neural network gap filling for SWaT: scenarios, graphs, training and results

Status: 18 Nov 2026. All results are on the **validation period**, with **one seed per run**.
The test period has not been used; it stays untouched until the design is frozen.

Related, more detailed reports:
- [edge-analysis-2015-train.md](edge-analysis-2015-train.md): full edge-evidence analysis behind the graphs.
- Project proposal: `Doc/Capstone_Project_Revised_14Oct2026_signed_J.pdf`.

## 1. Summary

- **Task.** Reconstruct hidden sensor values in the SWaT water-treatment testbed. Inputs are
  the visible sensors and actuators, combined by a time encoder and a graph over the plant's
  channels. There are two modes:
  - **online (causal)**: only data up to the current second; this is the proposal's primary endpoint.
  - **offline**: data after the gap may also be used.
- **Graphs compared:**
  - S0: no edges.
  - S1-random: the S2 edges rewired at random.
  - S1-full: all pairs connected.
  - S2: edges chosen from data and replicated on a later recording.
- **Best results so far (model v2).** MAE is in units of the training standard deviation;
  lower is better.

  | | v2 | Baseline |
  |---|---|---|
  | Online, all scenarios | 0.115–0.125 | carry-forward 0.210 |
  | Online, primary endpoint (level + flow, long gaps) | 0.187–0.202 | carry-forward 0.421 |
  | Offline, all scenarios | 0.110–0.112 | linear interpolation 0.150 |

- **The graph matters a lot.** Without edges, v2 online scores 0.334 on the primary endpoint.
  With any graph it scores about 0.19–0.21.
- **S2 does not yet clearly beat a random graph with the same degree.** That needs more
  seeds; see section 8.
- **v2 follows short-term ups and downs much better than the first model.** The correlation
  of 10 s changes rises from 0.33 to 0.41 for online S2.

## 2. Data and split

**Dataset.** SWaT 2015, normal operation (v1), 1 s sampling, 495,000 rows. There are 51
channels across 6 process stages:
- 25 sensors: levels LIT, flows FIT, pressures PIT/DPIT, analyzers AIT.
- 26 actuators: pumps P and valves MV. States are 0 = in transit, 1 = off/closed and
  2 = on/open.

The split is chronological, with hour-long buffers so that no window crosses periods. The
policy is in `configs/split_2015_v1.json`.

| Period | From | To | Hours | Use |
|---|---|---|---|---|
| Warm-up | 22 Dec 16:30 | 22 Dec 22:00 | 5.5 | excluded (start-up transients) |
| Train | 22 Dec 22:00 | 26 Dec 10:00 | 84 | edge analysis, scaling, training |
| Validation | 26 Dec 11:00 | 27 Dec 05:00 | 18 | model and graph selection; all results here |
| Test | 27 Dec 06:00 | 28 Dec 10:00 | 28 | reserved for the final evaluation |

- **Scaling** (mean and std per channel) is fitted on the training period only.
- **Later recordings** are used only to check that an edge still holds: 2023, about 105 h,
  and 2020, 4 h. They are not used for training.
- **Unscored channels:** AIT401 (constant after one jump) and FIT504 (almost no variation).
  They are inputs but are not scored.

## 3. Gap scenarios: what we hide and how we score

### Evaluation scenarios

The cases are fixed and seeded (seed 123), and every model sees exactly the same gaps. The
validation period is cut into 30 min windows (1,800 s) every 5 min. In each window:

| Scenario | What is hidden | Why |
|---|---|---|
| `point` | 10% of sensor entries at random | sporadic dropouts (easy) |
| `block60` / `block300` / `block900` | one sensor for 1 / 5 / 15 min, done separately for every scored sensor | a single sensor failing |
| `stage300` / `stage900` | **all sensors and actuators of one stage** for 5 / 15 min | correlated outage, e.g. a lost PLC. Only other stages can help. |

- Every gap keeps at least 300 s of visible context on each side.
- Online models only ever use the context before the gap.

![Gap scenarios](../reports/swat/gnn-results/figures/r2_gap_scenarios.png)

*Figure: `reports/swat/gnn-results/figures/r2_gap_scenarios.png`*

### Training masks

Training masks are drawn at random for every batch. The three families are equally likely:
- random points, at a rate of 5–30%;
- 1–3 sensors in a block;
- a whole-stage outage.

Block lengths are log-uniform between 10 s and 900 s. Training therefore covers all
evaluation scenarios, with continuous gap lengths.

### Score

- **MAE** on hidden entries of scored sensors, in training-std units (comparable across
  sensors). It is averaged per sensor, then over sensors (macro), then over scenarios
  ("overall").
- **Long gaps** = block300, block900, stage300 and stage900.
- **Primary endpoint** (proposal): **online** MAE on **level and flow** sensors under long
  gaps.
- **Coverage90**: share of true values inside the predicted 90% interval (target 0.90).
- **change_corr**: correlation between the predicted and recorded 10 s changes inside gaps.
  It measures whether the model follows ups and downs, not only the level.
  - Carry-forward has no changes, so it has no value here.

### Baselines

| Baseline | Mode | Overall MAE |
|---|---|---|
| training mean | either | 1.205 |
| carry-forward (last visible value) | online | 0.210 |
| linear interpolation across the gap | offline | 0.150 |

## 4. How the graphs were designed

### 4.1 Edge evidence

All edge evidence is computed from the training period only. The full method and tables are
in [edge-analysis-2015-train.md](edge-analysis-2015-train.md). Three things in the data shaped
the design.

1. **Start-up artefact.** Several pumps switch on only once, during the warm-up. Whole-recording
   statistics therefore produced false strong edges and false sign reversals in stage 5 (the RO
   stage). The warm-up is excluded. After it, 14 actuators are constant and cannot carry
   learnable edges. *(fig1)*
2. **Storage relations.** A tank level is the integral of in-flow minus out-flow. Plain
   correlation of changes misses this, so we added a **storage measure**: the change of one
   channel against the mean of the other during the gap. This gave the strongest relations in
   the plant, e.g. the LIT401 change against the FIT301 mean, r = 0.99. *(fig2)*
3. **Actuators switch in groups.** P101, MV201 and P203 always switch together (≥ 0.98), and
   so do MV301 and P602 (1.00). The data cannot say which member acts. Each group therefore
   gets one **group node**: `AG_transfer` and `AG_backwash`. *(fig4)*

**Measures.**

| Family | Measures |
|---|---|
| Dynamic | correlation of changes over 60 / 300 / 900 s, with the best lag |
| Storage | the change-versus-mean measure above |
| Slow/fast decomposition | the slow and fast parts measured separately |
| Conditional | partial correlation; blocked ridge regression |
| Actuator → sensor | η² (sensor level explained by actuator state); switch-event response |
| Stability | consistency over 6 h blocks |
| Replication | the same measure on the 2023 recording |

**Tiers.** Strength is the strongest of the measures above.

| Tier | Rule |
|---|---|
| **A** | strength ≥ 0.5, **and** replicated in 2023 (same sign, at least half the 2015 strength) |
| **B** | strong in 2015 but not replicated. Switch-response-only evidence is capped at B, because it is confounded by groups and tank cycles. |
| **C** | strength 0.3–0.5, and replicated |

### 4.2 Graph scenarios

All scenarios share the same **53 nodes**: the 51 channels plus the 2 actuator-group nodes.
Only the edges differ, so any difference in results comes from the graph.

| Scenario | Edges | Purpose |
|---|---|---|
| **S0** | none (each node only sees its own history) | lower bound: time encoder only |
| **S1-random** | S2's edges rewired at random, keeping each node's degree and edge types | ablation: does it matter *which* edges? |
| **S1-full** | every pair (2,756 directed edges) | ablation: let the model find relations itself |
| **S2** | tiers A + C: 44 evidence edges (32 A, 12 C), plus 5 group-membership edges | data-driven graph (main scenario) |
| S2B | S2 plus tier B (139 evidence edges) | built, not trained yet |
| S4, S5 | documented physical / control relations (S4); S2 + S4 (S5) | planned; see section 8 |

**Edge types.** Each edge carries a type: `storage`, `dynamic`, `state_level` (actuator →
sensor) or `group_membership`. Each type also has a reverse message and its own attention
weights.

**S2 coverage.** Six scored sensors have no S2 neighbour: AIT201, AIT504, FIT502, FIT503,
FIT601 and PIT502.

**Graph files.**
- S2 and S2B: `reports/swat/graph-s2-data/{S2,S2B}/`, containing `nodes.csv`, `edges.csv`
  (with tier, strength, evidence and lag), `graph_arrays.npz` and `summary.json`.
- S0, S1-random and S1-full are generated in code: `src/swat_gapfill/gnn/data.py`, function
  `load_relations`.

### 4.3 Figures used for the graph design

All are in `reports/swat/edge-analysis-2015-train/figures/` (PNG, SVG and PDF).

| File | Shows |
|---|---|
| `fig1_startup_artefact` | why the warm-up is excluded |
| `fig2_storage_relation` | tank level vs flow: the storage measure |
| `fig3_selection_map` | every candidate pair: strength vs 2023 replication, with the tier regions |
| `fig4_actuator_groups` | co-switching matrix → group nodes |
| `fig5_coverage` | neighbours per target sensor, by tier |
| `fig6_not_replicated` | strong 2015 edges that vanish in 2023 (tier B) |
| `fig7_threshold_sensitivity` | how the edge count changes with the thresholds |
| `fig8_s2_graph` | the final S2 graph drawn by stage |

![Selection map](../reports/swat/edge-analysis-2015-train/figures/fig3_selection_map.png)

![S2 graph](../reports/swat/edge-analysis-2015-train/figures/fig8_s2_graph.png)

The adjacency matrices of S0, S1-random, S1-full and S2 side by side:

![Graph scenarios](../reports/swat/gnn-results/figures/r3_graph_scenarios.png)

*Figure: `reports/swat/gnn-results/figures/r3_graph_scenarios.png`*

## 5. Model

**Input per channel and second:**
- the value (0 if hidden; actuators enter as an embedded state, with an extra "missing"
  state);
- a visible flag;
- log time since the last visible value;
- log time until the next visible value (offline only);
- in v2, an **anchor**: carry-forward online, linear interpolation offline. It is computed
  from visible values only.

Hidden values are removed before the model sees anything; a unit test checks this.

**Output.** A mean and a variance per channel and second, giving the 90% interval.

**Loss.** MSE + 0.1 × Gaussian negative log-likelihood (the NLL gradient does not flow into
the mean), on hidden entries of scored sensors only.

### First model (round 1)

- **Time encoder:** the 30 min window is cut into 10 s patches, with self-attention over
  patches.
- **Graph layer:** relation-aware graph attention over the 53 nodes, with separate weights
  per edge type plus a self relation. Time and graph layers alternate (3 layers, width 64,
  4 heads).
- **Online version:** causal patch attention, the context shifted by one patch so no future
  second leaks in, plus a thin per-second causal path.

**Problem found:** predictions were too smooth. Inside a 10 s patch every second came from
the same summary, and the error was worse than the baselines for stage 5 and analyzer
sensors.

### Model v2 (round 2), the current model

v2 keeps the patch encoder for long context and adds a **per-second refinement**:
1. A short convolution over time, centred (±5 s) offline and over the past 10 s online.
2. A **graph-attention step at every second**, so a hidden sensor can follow its neighbours'
   moves second by second.
3. The output is **anchor + learned correction**. The correction layer starts at zero, so an
   untrained v2 reproduces the baseline exactly and training can only add to it.

Other changes:
- Offline and online v2 share every weight shape, so offline weights transfer completely to
  online.
- Size: 0.27 M parameters (S0) to 0.53 M (S2).

Code: `src/swat_gapfill/gnn/model.py` (`GapImputerV2`; first model: `SpatioTemporalImputer`,
`CausalImputer`).

## 6. What was trained

Training ran on GPUs 6 and 7 (48 GB each), launched from a tmux queue
(`scripts/run_queue.py`). Optimiser: AdamW with a one-cycle learning rate (peak 1e-3) and
bf16. Every 1,000 steps the model is validated on a fixed 1/8 subset of validation cases, and
the best checkpoint is kept. After training, the full validation set is scored.

Every run has its own folder, `runs/<name>/`, containing:
- `config.json` (all arguments);
- `log.jsonl` (training loss every 100 steps and validation every 1,000);
- `best.pt` (checkpoint);
- `val_metrics.csv` (per scenario × sensor);
- `val_summary.csv`;
- `result.json`.

| Round | Run folders | Mode | Steps × batch | Time per run | Best step |
|---|---|---|---|---|---|
| 1 | `S0-seed0`, `S1-random-0-seed0`, `S1-full-seed0`, `S2-seed0` | offline | 15k × 32 | 2.3–5.7 h | 14k–15k (not converged) |
| 1 | `on-S0-seed0`, `on-S1-random-0-seed0`, `on-S1-full-seed0`, `on-S2-seed0` | online | 15k × 16 | 2.2–2.7 h | 14k–15k |
| 1 | `on-S2-from-offline-seed0`, `on-S0-from-offline-seed0` | online, initialised from the offline run | 15k × 16 | 1–3 h | 14k–15k |
| 2 | `v2-off-S0`, `v2-off-S1-random-0`, `v2-off-S1-full`, `v2-off-S2` | offline | 40k × 16 | 8–12 h | 34k–40k |
| 2 | `v2-on-S0`, `v2-on-S1-random-0`, `v2-on-S1-full`, `v2-on-S2` | online | 40k × 16 | 7–11 h | 28k–40k |
| 2 | `v2-on-S2-from-offline` | online, initialised from `v2-off-S2` | 40k × 16 | 12 h | 36k |

- Baseline scores are in `runs/baselines/`.
- Queue definitions are `runs/queue_online_round1.json` and `runs/queue_v2_round2.json`.
- Logs are in `runs/logs/`.

![v2 training curves](../reports/swat/gnn-results/figures/v2_1_training_curves.png)

*Figure: `v2_1_training_curves.png`.*
- **Top:** training MSE.
- **Bottom:** validation MAE. Circles mark the kept checkpoint.

The curves flatten after about 30k steps, so v2 is trained to convergence. Round 1, in
`r1_training_curves.png`, was still improving at 15k steps.

## 7. Results (validation, single seed)

Combined tables: `reports/swat/gnn-results/scenario_table.csv`, `group_table.csv` and
`node_table.csv` (per sensor).

### 7.1 MAE by scenario (lower is better)

| Mode | Run | point | 1 min | 5 min | 15 min | stage 5 min | stage 15 min | **overall** | coverage90 |
|---|---|---|---|---|---|---|---|---|---|
| online | carry-forward | 0.031 | 0.130 | 0.199 | 0.347 | 0.201 | 0.353 | 0.210 | – |
| online | v2 S0 | 0.036 | 0.120 | 0.189 | 0.288 | 0.187 | 0.290 | 0.185 | 0.91 |
| online | v2 S1-random | 0.036 | 0.102 | 0.130 | 0.162 | 0.137 | 0.181 | 0.124 | 0.90 |
| online | v2 S1-full | 0.035 | 0.096 | 0.118 | 0.151 | 0.125 | 0.165 | **0.115** | 0.91 |
| online | v2 S2 | 0.039 | 0.101 | 0.128 | 0.162 | 0.138 | 0.181 | 0.125 | 0.91 |
| online | v2 S2 from offline | 0.036 | 0.105 | 0.133 | 0.162 | 0.143 | 0.186 | 0.127 | 0.91 |
| online | round-1 S2 | 0.066 | 0.141 | 0.161 | 0.181 | 0.170 | 0.209 | 0.155 | 0.90 |
| offline | linear interpolation | 0.020 | 0.101 | 0.145 | 0.242 | 0.146 | 0.245 | 0.150 | – |
| offline | v2 S0 | 0.023 | 0.095 | 0.135 | 0.224 | 0.133 | 0.225 | 0.139 | 0.92 |
| offline | v2 S1-random | 0.026 | 0.093 | 0.117 | 0.163 | 0.125 | 0.193 | 0.120 | 0.91 |
| offline | v2 S1-full | 0.025 | 0.090 | 0.106 | 0.157 | 0.113 | 0.168 | **0.110** | 0.91 |
| offline | v2 S2 | 0.024 | 0.097 | 0.114 | 0.146 | 0.119 | 0.170 | 0.112 | 0.90 |
| offline | round-1 S2 | 0.052 | 0.145 | 0.152 | 0.170 | 0.177 | 0.211 | 0.151 | 0.91 |

### 7.2 Primary endpoint and shape

Long gaps on level and flow sensors.

| Run (online) | MAE (lower is better) | change_corr (higher is better) |
|---|---|---|
| carry-forward | 0.421 | – |
| v2 S0 | 0.334 | 0.18 |
| v2 S1-random | 0.210 | 0.39 |
| v2 S2 | 0.202 | 0.41 |
| v2 S2 from offline | 0.202 | 0.42 |
| v2 S1-full | **0.187** | **0.47** |
| round-1 S2 | 0.217 | 0.33 |
| round-1 S1-full | 0.217 | 0.36 |

![Round 1 vs v2](../reports/swat/gnn-results/figures/v2_9_v1_vs_v2.png)

*Figure: `v2_9_v1_vs_v2.png`. Arrows go from the first model to v2 for the same graph and mode.*

### 7.3 What the results say

1. **Graph vs no graph.** Every graph roughly halves the long-gap error of S0. Online, S0
   without neighbours drifts away during long gaps; see FIT201 and DPIT301 in the time-series
   figures.
2. **v2 vs round 1.** v2 improves every graph in both modes.
   - Overall MAE drops by 20–30%.
   - change_corr rises by 0.05–0.12.
   - The anchor removed the round-1 losses to carry-forward on stage 5 pressures. For example,
     PIT501 online went from 0.247 to 0.110.
3. **S2 vs the ablations.**
   - S1-full is best overall.
   - S2 beats S1-random on the primary endpoint (0.202 vs 0.210), but **not** overall
     (0.125 vs 0.124).
   - With one seed, the differences between S2, S1-random and S1-full are not yet
     significant.
   - S1-full wins mainly on **FIT601** (0.026 vs 0.22). The backwash relation P602 → FIT601
     is not in S2, because it is a switch-response edge capped at tier B.
4. **Offline → online transfer.** It helped in round 1 (0.147 vs 0.155) but not in v2
   (0.127 vs 0.125).
5. **Still weak:**
   - FIT502 (about 0.67 for every model; it has no relation in the data).
   - AIT503 and AIT504 online, where the models are still slightly worse than carry-forward.
6. **Uncertainty.** The 90% intervals cover 0.90–0.92 of the true values, so they are well
   calibrated on average.

### 7.4 Result figures

All are in `reports/swat/gnn-results/figures/` as PNG, SVG and PDF. Prefix `r` = round 1;
`v2_` and `_v2` = model v2.

| Figure | Content |
|---|---|
| `v2_4_summary` (`r4_summary`) | overall, long-gap and primary MAE per run |
| `v2_5_gap_length` | error vs gap length, single sensor vs stage outage |
| `v2_6_channel_types` | long-gap error by level / flow / pressure / quality |
| `v2_7_sensor_heatmap` | online long-gap MAE per sensor × run |
| `v2_8_interval_coverage` | 90% interval coverage |
| `p_online_single_sensor_val_v2` | predicted vs recorded: 9 sensors, each hidden 15 min (online) |
| `p_offline_single_sensor_val_v2` | the same, offline |
| `p_online_stage{1,3,4,5}_outage_val_v2` | predicted vs recorded, whole stage hidden 15 min, with actuator states |
| `p_*_val` (no `_v2`) | the same figures for round 1 |

**How the examples were chosen.** Each time-series example is the case with the
**median** S2 error for that sensor or stage, not the best one. The v2 figures also show the
round-1 S2 prediction (light blue) for comparison.

![Online single sensor](../reports/swat/gnn-results/figures/p_online_single_sensor_val_v2.png)

![Online stage 3 outage](../reports/swat/gnn-results/figures/p_online_stage3_outage_val_v2.png)

## 8. Limitations and next steps

**Limitations:**
- Every comparison above uses **one seed and one random rewiring**, so the small differences
  between graphs are not conclusive.
- The data-only graph cannot cover sensors that have no measurable partner: FIT502, FIT503,
  PIT502, FIT601 and most analyzers.
- 14 actuators are constant in the training period.

**Planned next steps:**
1. **Seeds.** 3 seeds for S0, S1-full and S2, plus 3 different S1-random rewirings. Report
   the mean ± spread, and use paired block-bootstrap tests on per-case errors.
2. **S4 and S5.** S4 adds documented physical and control relations from the plant
   documentation, e.g. P602 → FIT601 (backwash), RO topology for FIT502/FIT503/PIT502, and
   dosing control for the analyzers. S5 = S2 + S4. Also train S2B.
3. **Physics term** (proposal). Add a tank-balance loss on the storage relations.
4. **Freeze the design.** Then run the test period once, and test generalisation on the
   2020 and 2023 recordings.

## 9. Reproduce

Run everything from the repository root, using the `.venv` environment (installed with `uv`)
and `PYTHONPATH=src`. GPU jobs set `CUDA_VISIBLE_DEVICES`.

```bash
# split and edge analysis (CPU)
.venv/bin/python scripts/make_split_2015.py
.venv/bin/python scripts/analyze_edges_2015_train.py      # ~9 min
.venv/bin/python scripts/summarize_edge_candidates.py
.venv/bin/python scripts/build_s2_graph.py
.venv/bin/python scripts/plot_edge_evidence.py

# baselines and one training run (GPU)
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/evaluate_baselines.py
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/train_gnn.py --name v2-on-S2 \
    --graph S2 --online --steps 40000 --batch 16 --eval-batch 16
#   --graph S0 | S1-full | S1-random-<seed> | S2 | S2B ; omit --online for offline
#   --init runs/<offline run> to start an online model from offline weights
# the whole round as a queue (run it inside tmux; it waits for free memory on GPU 6/7):
tmux new -s swat-queue ".venv/bin/python scripts/run_queue.py runs/queue_v2_round2.json"

# tables and figures
.venv/bin/python scripts/summarize_runs.py
.venv/bin/python scripts/plot_results.py --round 2          # --round 1 for the first model
CUDA_VISIBLE_DEVICES=6 .venv/bin/python scripts/plot_predictions.py --round 2
#   --period test --allow-test only after the design is frozen
```

Tests: `.venv/bin/python -m pytest tests` (93 tests). These include checks for leakage of
hidden values, strict online causality, the baselines, the gap generator and graph
rewiring.
