# Experiment naming guide

## Canonical scheme (used everywhere in this package)

```
<model>-<mode>-<graph>[+<physics>]        e.g.  v2-on-S4+mass
```

| Part | Values |
|---|---|
| model | `v1` (phase 1 first model), `v2` (phases 2, 3, 5) |
| mode | `on` = online, strictly causal (primary); `off` = offline, uses data after the gap |
| graph | `S0`, `S1-full`, `S1-full-xbw`, `S1-random-0`, `R-S2-0`, `S2`, `S2bw`, `S2B`, `S4`, `S5`, `R-S5-0` (see `../03_graph_construction`) |
| physics | none, `+mass`, `+mass+act` (training objective only; the graph is unchanged) |
| suffix | `-init-off` = online model initialised from the offline model of the same graph |
| baselines | `baseline-mean`, `baseline-locf_causal` (carry forward, online), `baseline-locf`, `baseline-linear` (interpolation, offline) |

**Why this scheme.** The repository has no newer "official" scheme. Run folders and evaluation exports already use `v2-on-<graph>` (for example `runs/v2-on-S4`, `runs/eval_v3/v2-on-S4`). The physics runs used folder names like `p5-E1-S4-mass-s0` and the scenario labels E0–E4 (`scripts/physics_manifest.py`, `final_report.md`).

The canonical names therefore extend the existing folder convention with the physics suffix. **E0–E4 are kept as historical aliases.**

**Display names** (figure labels) drop the model and mode when unambiguous: `S4`, `S4 + mass`, `S4 + mass + actuator`, `S2B`, `S2B + mass`. All of these are online GNN v2.

## Physics phase: old and new names

| Historical | Canonical experiment | Display | Graph | Objective | Seed 0 run folder | Seeds 1–4 run folders |
|---|---|---|---|---|---|---|
| E0 | `v2-on-S4` | S4 | S4 | supervised only | `runs/v2-on-S4` (phase 3, reused) | `runs/p5-E0-S4-s{1..4}` |
| E1 | `v2-on-S4+mass` | S4 + mass | S4 | + mass, λ_m = 0.003 | `runs/p5-E1-S4-mass-s0` | `runs/p5-E1-S4-mass-s{1..4}` |
| E2 | `v2-on-S4+mass+act` | S4 + mass + actuator | S4 | + mass 0.003 + actuator λ_a = 0.001 | `runs/p5-E2-S4-mass-act-s0` | `runs/p5-E2-S4-mass-act-s{1..4}` |
| E3 | `v2-on-S2B` | S2B | S2B | supervised only | `runs/v2-on-S2B` (phase 3, reused) | `runs/p5-E3-S2B-s{1..4}` |
| E4 | `v2-on-S2B+mass` | S2B + mass | S2B | + mass 0.003 | `runs/p5-E4-S2B-mass-s0` | `runs/p5-E4-S2B-mass-s{1..4}` |

Note: `v2-on-S4` therefore names **five** runs in phase 5. In the single-seed graph-phase tables it means seed 0 only. Always check the `seed` column.

## Other renamings and aliases

| Old name | Canonical | Where the old name appears |
|---|---|---|
| `S2-seed0`, `S0-seed0`, `S1-full-seed0`, `S1-random-0-seed0` | `v1-off-<graph>` | run folders; `reports/swat/gnn-results/*.csv` (also as "S2" etc.) |
| `on-S2-seed0` etc. | `v1-on-<graph>` | run folders; round-1 figures ("on-S2") |
| `on-S2-from-offline-seed0`, `on-S0-from-offline-seed0` | `v1-on-S2-init-off`, `v1-on-S0-init-off` | run folders |
| `v2-on-S2-from-offline`, "S2, started from offline" | `v2-on-S2-init-off` | run folder; v2 figures |
| "S1-random", "S1-random (rewired S2)" | `S1-random-0` (graph) | figures (only seed 0 was ever built) |
| "old control" / "degree-preserving random" | `S1-random-0` | 19 Nov report |
| "role/type-preserving random", "R-S2", "R-S5" | `R-S2-0`, `R-S5-0` | 19 Nov report |
| "carry forward", `locf_causal` | `baseline-locf_causal` | all |
| "linear interpolation" | `baseline-linear` | all |
| `p5-` prefix | phase 5 (physics). There was no separate phase 4 | run folders |

## Complete per-experiment table

[`experiment_naming_dictionary.csv`](experiment_naming_dictionary.csv) has one row per experiment: 35 experiments, 51 trained runs plus 4 baselines. Columns:
- the run folders and seeds;
- model, mode, graph, physics, λ;
- status;
- where the results and checkpoints are.

Every run, with its full provenance, is in [`experiment_registry.csv`](experiment_registry.csv).
