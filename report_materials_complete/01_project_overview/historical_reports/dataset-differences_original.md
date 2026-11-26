# Verified SWaT variable coverage and exported time steps

These findings measure all 59 local recording histories in the unsplit collection.
They describe exported timestamps, not independently verified acquisition rates.
Nothing has been resampled, split, normalized or imputed.

Reproduce the per-file tables:

```bash
.venv/bin/python scripts/summarize_swat_sampling.py
```

Outputs in `reports/manual_data/swat_full/`:

- `sampling_and_schema.csv`: all 59 files, channel sets, time ranges, interval extrema,
  invalid timestamps and missing/invalid observed cells.
- `timestamp_step_distribution.csv`: interval frequency distributions, rounded to
  six decimal places for readable counts; summary extrema retain parsed precision.
- `observed_channel_coverage.csv`: every recording/channel's column presence and
  observed-row count, including valid categorical actuator strings.

## Variable coverage and time steps

"Core" means the 51 original December 2015 channels. Total counts below include
additional device channels, but exclude timestamps, labels, auxiliary process states,
alarms and separate pump speed fields. A file with 87 raw columns is not a graph
with 87 measured-device nodes.

| Recording group | Core / total devices | Missing core columns | Measured timestamp intervals |
| --- | --- | --- | --- |
| 2015 normal v0 and v1 | 51 / 51 | None | Exactly 1 s |
| 2015 attack v0 | 51 / 51 | None | 1 s except one 82 s jump |
| June 2017, All.xlsx and daily files | 51 / 51 | None | First five daily files: 37.961 s; final daily file: 25.756 s. All.xlsx also has five 0.764 s joins |
| July 2019, original and v2 | 51 / 60 | None | Median 1 s; irregular, approximately 0.011–5.452 s |
| December 2019 | 51 / 60 | None | Exactly 1 s |
| June 22, 2020 (1) | 51 / 60 | None | 1.005 s except one 1 s interval |
| June 22, 2020 (2) | 51 / 60 | None | Exactly 1 s |
| Both June 29, 2020 files | 50 / 54 | P603 | Exactly 1 s |
| June–July 2021, 36 files | 51 / 63 | None | Median 1 s in each file; valid adjacent steps reach 64 s; 14 pre-2000 sentinel timestamps across files |
| November 2022, two files | 51 / 63 | None | Exactly 1 s |
| December 2023 | 51 / 63 | None | 60 rows share each minute timestamp; adjacent steps are 0 or 60 s. True per-row spacing unresolved |
| February and March 2026, three files | 51 / 63 | None | Exactly 1 s |

The 2015 attack jump is from **2015-12-31 21:00:36 to 21:01:58**. Relative to a
one-second grid, 81 intermediate timestamp positions are absent. Measurements in
the stored rows have no missing core values. A 600-row window crossing that jump
would not represent 600 consecutive seconds.

For 2021, interval statistics exclude pairs touching invalid/pre-2000 timestamps;
they do not interpret a jump from 1970 to 2021 as a physical recording gap. There
are 8,816 valid adjacent steps longer than 1.5 seconds across these files.

The 2017 spacing is unusual. These exact intervals are present in the exported
files; their correspondence to the original physical acquisition rate needs release
clarification. The 2023 table contains 6,311 distinct minute timestamps and 378,660
rows, exactly 60 rows per minute. This suggests a possible underlying one-second
sequence, but the export does not verify second-level timestamps. Do not replace
those repeats with invented seconds or deduplicate them by timestamp.

## Which additional variables exist?

The 60-device schema adds nine channels to the original 51:

`P207`, `P208`, `AIT301`, `AIT302`, `AIT303`,
`MV501`, `MV502`, `MV503`, `MV504`.

The 63-device schema adds three more:

`LIT601`, `LIT602`, `FIT602`.

The June 29, 2020 schema has the original set **except P603**, plus only
`MV501`–`MV504`, giving 54 device columns. Consequently:

- Relative to the original 51-channel graph, only those two files lack a variable.
- Relative to the complete 63-channel union, older files lack additional columns
  that were not included in their export. These are structural absences, not isolated
  missing sensor readings and not necessarily proof that equipment was absent.
- A matching device name does not establish identical units, calibration, actuator
  encoding or physical connectivity across releases.

## Missing columns versus missing observations

Column presence and individual observation quality are different. For example:

| Recording | Missing/invalid cells within present core columns |
| --- | ---: |
| 2015 normal/attack files | 0 |
| June 2017 files | 0 |
| July 2019 versions | 0 |
| December 2019 | 1 |
| June 22, 2020 files | 0 |
| June 29, 2020 (1) | 0, in addition to absent P603 |
| June 29, 2020 (2) | 50, in addition to absent P603 |
| June–July 2021 combined | 815 |
| November 10 / 11, 2022 | 0 / 3 |
| December 2023 | 51 |
| February 19 / 20, 2026 | 447 / 51 |
| March 11, 2026 | 88 |

These counts use collection observation masks. Recognized boolean actuator strings
are valid categorical observations, so counts can differ from the older numeric-only
audit. A constant channel is also observed, not missing; for instance several pumps
stay in one state throughout the 2015 normal recordings.

## Other differences relevant to later modelling

- Operating regimes differ: some recordings are normal, some contain attacks, and
  some later recordings still need annotation review. Recording-level descriptions
  must not be interpreted as per-row attack labels.
- V0/v1 normal data overlap after the 30-minute maintenance period. The 2017 daily
  files overlap All.xlsx. July 2019 original/v2 device values also match, while
  auxiliary categorical encodings differ. These are representations, not independent
  observations for a later split.
- The unified table therefore has no single global time step. Keep recording IDs,
  elapsed time and observation masks when designing the temporal GNN. Sampling
  harmonization and any decision about excluding overlapping versions remain deferred.
