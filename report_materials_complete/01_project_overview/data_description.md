# Data description

| Item | Value | Source |
|---|---|---|
| Dataset | SWaT 2015 "normal v1" (A1 normal operation), iTrust/SUTD | `configs/split_2015_v1.json` → `recording_file_id fb7bb0a9c10f86ad-dbc6f9` |
| Sampling | 1 s, 495,000 rows (22 Dec 2015 16:30:00 to 28 Dec 2015 10:00:00) | split config |
| Channels | 51: 25 sensors and 26 actuators | `03_graph_construction/graph_definitions/nodes_shared_by_all_graphs.csv` |
| Graph nodes | 53: the 51 channels plus 2 actuator-group nodes (AG_transfer, AG_backwash) | same |
| Scored sensors | 23. AIT401 and FIT504 are inputs only. | `split_2015_v1.json` → `unscored_targets` |
| Level + flow sensors (primary endpoint) | 11: LIT101, LIT301, LIT401, FIT101, FIT201, FIT301, FIT401, FIT501, FIT502, FIT503, FIT601 | evaluation code (`stats.level_flow`) |
| Other recordings | 2023 December (≈105 h) and 2020 June 22 (4 h). Used **only** to replicate edge evidence in the v3 analysis; never used for training, model selection or physics calibration. | `split_2015_v1.json` → `generalisation_tests` |
| Attack data | never used | — |

## Access restrictions

SWaT is distributed by iTrust under a dataset request agreement. This package contains **no raw SWaT files**. It includes only:
- **derived evaluation statistics:** error sums, metrics, residuals;
- **a small number of reconstruction traces:** 22 thirty-minute validation windows, including the recorded values of the plotted channels. They are needed to redraw the example figures.

The repository is private and limited to approved project members, as decided on 18 Nov 2026. The processed 2015 recording itself is in `Data/processed/` and `Data/shared/` of the repository, *not* in this package; see `Data/README.md` for its terms. **If the repository or this package is ever shared more widely, remove `07_results/reconstruction_traces/` together with the repository's `Data/processed` and `Data/shared` folders.**

## Missing observations

Every channel is present at every second of the 2015 normal v1 recording; there are no native gaps. All missingness in the experiments is **artificial**, created by the masks described in [`../02_experimental_protocol/gap_scenarios.md`](../02_experimental_protocol/gap_scenarios.md). The code still carries a `present` flag, so native gaps would be handled as unobserved inputs and never scored.
