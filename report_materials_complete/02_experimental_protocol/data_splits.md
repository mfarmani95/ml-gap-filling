# Data splits

**Authoritative source:** `09_reproducibility/configuration_snapshots/split_2015_v1.json` (a copy of `configs/split_2015_v1.json`, frozen 2026-11-15). Intervals are start-inclusive and stop-exclusive. Row indices count from the first row of the recording (22 Dec 2015 16:30:00); 1 row = 1 s.

| Period | Start | Stop | Hours | Rows | Use |
|---|---|---|---|---|---|
| warm-up | 2015-12-22 16:30:00 | 2015-12-22 22:00:00 | 5.5 | 0–19,800 | excluded (start-up transients) |
| **train** | 2015-12-22 22:00:00 | 2015-12-26 10:00:00 | **84** | 19,800–322,200 | model fitting, edge analysis, scaler, physics calibration |
| buffer | 2015-12-26 10:00:00 | 2015-12-26 11:00:00 | 1 | 322,200–325,800 | excluded |
| **validation** | 2015-12-26 11:00:00 | 2015-12-27 05:00:00 | **18** | 325,800–390,600 | checkpoint selection, **all reported results** |
| buffer | 2015-12-27 05:00:00 | 2015-12-27 06:00:00 | 1 | 390,600–394,200 | excluded |
| **test (reserved)** | 2015-12-27 06:00:00 | 2015-12-28 10:00:00 | **28** | 394,200–495,000 | **never evaluated** |

## Why the warm-up is excluded

P402, UV401 and P501 switch on only once, during start-up (about 16:55 on 22 Dec), and the tanks are still filling. Whole-recording statistics including the warm-up produced false edges and false RO sign reversals (`docs/edge-analysis-2015-train.md` §1).

## Why the buffers exist

They are at least one maximum window long (1 h ≥ 30 min), so no training or evaluation window crosses a period boundary.

## How windows stay inside their period

- **Training windows:** starts are drawn uniformly in [19,800, 322,200 − 1,800].
- **Evaluation windows:** start every 300 s in [325,800, 390,600 − 1,800], giving 211 windows.
