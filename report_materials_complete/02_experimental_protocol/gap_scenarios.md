# Gap scenarios (masks)

The code is `src/swat_gapfill/gnn/masking.py` (`eval_cases`, `case_mask`, `sample_train_masks`), plus `scripts/evaluate_v3.py` (`v3_cases`) for the stress-test cases.

## Evaluation scenarios (fixed, identical for every model)

The validation period is cut into 30 min windows (1,800 s) starting every 300 s, giving **211 windows**. A random generator with **seed 123** draws every gap start, so all models see byte-identical cases. Every gap keeps ≥ 300 s of visible context on each side.

| # | Scenario | What is hidden | Represents | Cases |
|---|---|---|---|---|
| 1 | `point` | 10% of the scored-sensor entries of the window, at random | sporadic packet loss / dropouts | 211 |
| 2 | `block60` | one scored sensor for 60 s (every sensor, every window) | brief sensor or communication glitch | 4,853 |
| 3 | `block300` | one scored sensor for 5 min | sensor fault / maintenance | 4,853 |
| 4 | `block900` | one scored sensor for 15 min | longer sensor failure | 4,853 |
| 5 | `stage300` | **every sensor and actuator** of one stage (1–6) for 5 min | lost PLC / remote I/O / network segment | 1,266 |
| 6 | `stage900` | the same for 15 min | prolonged subsystem outage | 1,266 |
| — | `block900_even` | `block900` cases of every other window (identical gaps) | actuator stress test, actuators visible | 2,438 |
| — | `block900_noact` | the same gaps **plus all 26 actuator channels hidden** over the gap | missing actuator information | 2,438 |

Scenarios 5 and 6 hide the stage's actuators too. Only the stage's scored sensors are scored. The stage 6 outage hides P601, P602, P603 and FIT601.

## Case counts (all from code and run metadata; previous documents differ only in which set they describe)

| Set | Count | Where it is used | Source |
|---|---|---|---|
| six main scenarios | **17,302** = 211 × (3 × 23 + 2 × 6 + 1) | end-of-training evaluation (`val_metrics.csv`, evaluation v2) | `runs/*/result.json` → `val_cases` |
| quick checkpoint subset (every 8th case per scenario) | **2,166** | checkpoint selection every 1,000 steps | `result.json` → `quick_cases` |
| evaluation v3 = main + 2 × 2,438 | **22,178** | all v3 results, 18 hourly blocks | `runs/eval_v3/*/summary.json` → `cases` |
| physics evaluation = v3 without `point` | **21,967** | `runs/eval_physics` | `scripts/evaluate_physics.py` |
| shared prediction-trace subset | 1,044 | `Data/shared/predictions` (repository) | `Data/README.md` |
| report trace cases | 22 | `07_results/reconstruction_traces` | `trace_cases.csv` |

`09_reproducibility/verify_package.py` recomputes the counts from the packaged exports.

## Training masks (random, different every step)

`sample_train_masks` draws one of three families with equal probability for each window:
- **Random points:** at a rate drawn from 5–30%.
- **One to three random scored sensors, in one block:** contiguous.
- **A whole stage, including its actuators.**

Block lengths are log-uniform in 10–900 s. Training never hides actuators on their own, which is why the `block900_noact` test is out of distribution for every model.

## Online vs offline

| Mode | Information available at second t |
|---|---|
| online | everything visible at seconds ≤ t: values, flags, time since visible, carry-forward anchor |
| offline | everything visible in the 30 min window, including after the gap (time to next visible, interpolation anchor) |

The same fixed cases are used in both modes. Online results are never pooled with offline results.

## Seeds

| Seed | Controls | Value |
|---|---|---|
| evaluation-case seed | where every evaluation gap falls | 123 (all runs) |
| training seed (`--seed`) | initialisation, training windows and training masks | phase 5 uses 0–4; earlier phases 0 |

The physics losses use no random numbers, so for a given seed the training windows and masks are identical across E0–E4. This was checked step by step against the phase 3 runs: the losses agree to about 1e-5 for the first 200 steps.
