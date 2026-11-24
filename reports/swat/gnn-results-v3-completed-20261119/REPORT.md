# Completed SWaT graph scenarios — validation analysis, 19 November 2026

## Main results

**Documented graph S4 is the strongest online model on the prespecified primary endpoint.** nRMSE is 0.2745, versus S2 0.3996 (31.3% lower), fully connected 0.3311 (17.1% lower), S2B 0.2923 and hybrid S5 0.2938. The S4−S2 paired hourly-block interval is −0.1386 to −0.1111. These results reverse the earlier round's conclusion that fully connected is best: the missing documented connections matter.

**The hybrid improves on S2 but adding every statistical edge is not automatically beneficial.** S5 is 26.5% lower than S2, yet 7.0% higher than S4 on the primary online endpoint. Its difference from S4 is +0.0193, interval +0.0113 to +0.0272. S2B also recovers much of the gap to S4, supporting the audit finding that the original replication/switch gate removed useful relations. No graph should be declared universally superior from one validation recording/seed.

**The backwash hypothesis is strongly supported within this run.** FIT601 long-gap nRMSE drops from 1.1659 in S2 to 0.0900 in S2bw (92.3% lower). S4/S5 reach about 0.095. Removing the eight backwash/FIT601 messages from fully connected raises FIT601 error from 0.1759 to 0.2434 and primary error from 0.3311 to 0.3409. The latter removal comparison holds model parameter count fixed. S2bw adds a relation type and parameters, so its addition test is not an isolated edge-only intervention.

**Correct connections outperform matched random connectivity.** S2 beats role/type-preserving R-S2 (0.3996 vs 0.4340); S5 beats capacity-matched R-S5 (0.2938 vs 0.4138, 29.0% lower). The latter interval is −0.1590 to −0.0727. This controls parameter count more directly than comparing S4 against the smaller fully connected model. It is one rewiring seed, not a distribution over random graphs; R-S5 retains 19 of its original 81 evidence edges.

**Actuator visibility is a major limitation.** On paired 15-minute-gap cases S4 rises from 0.2699 with actuators visible to 0.5918 hidden (2.19×). S2 goes from 0.4002 to 0.4960 (1.24×). With actuators hidden, S2 has lower error than S4; S5 is 0.5597, nearly tied with fully connected 0.5606, with an interval crossing zero. These models were not trained specifically for simultaneous actuator outages; this is an availability stress test, not evidence that actuator edges are inherently harmful.

**Offline differs from online.** S4 and S5 have almost identical offline primary nRMSE (0.2643/0.2654), while S5 has the best offline overall nRMSE (0.1531 vs S4 0.1580). That descriptive near-tie is not a tested equivalence claim. Do not pool offline and online outcomes: only offline is allowed future observations.

## What the new scenarios test

All use the same 53 nodes (51 recorded channels plus two actuator-group nodes), value/state/visibility features, train-fitted scaling and gap cases. AIT401 and FIT504 remain inputs but are not scored. Twenty validation exports cover 18 trained models plus online carry-forward and offline linear interpolation baselines. Nine new trained models are S4/S5 online and offline, online S2B, role/type-preserving R-S2/R-S5, S2 plus backwash edges, and fully connected minus backwash edges. All trained models finish 40,000 steps, batch16, seed0 with the same v2 temporal architecture; parameter count varies with relation types. Configs, final logs and best-checkpoint snapshots were checked. Every checkpoint's saved attention mask matches the currently reconstructed graph, including legacy runs without a recorded graph digest; the new runs also match their saved graph digests.

- **S0:** temporal-only, no cross-node messages.
- **S2:** 44 evidence edges from training-only statistical analysis; storage/dynamic/state relationships and co-switch group memberships.
- **S2B:** 139 evidence edges, adding weaker/unreplicated tier-B candidates.
- **S4:** 48 included documented physical/process/control relationships, plus the same group memberships. Sources and qualifying exclusions are detailed in docs/graph-audit-and-s4-s5-report.md. This is topology/process knowledge, not a numerical physics loss.
- **S5:** 81 evidence edges, union of statistical and documentary evidence with provenance/types retained. Counts include memberships as defined by the graph builder; forward/reverse computational messages are a different count.
- **R-S2/R-S5:** preserve roles, relation types and per-relation degrees; control which endpoints are paired while holding capacity fixed.
- **S2bw/S1-full-xbw:** targeted backwash addition/removal tests.

No new training or inference was needed here. Existing validation-v3 sufficient statistics were reaggregated, with source hashes saved. Validation exports do not contain an inference-time checkpoint hash; current checkpoint hashes and matching checkpoint graph masks/config/logs are an audit snapshot, not retrospective cryptographic proof of which bytes produced an old export. Existing results are preserved in their original directory.

## Data, endpoint and uncertainty

2015 normal-v1: startup excluded; chronological 84h training, 18h validation, 28h test with one-hour buffers. Only existing **validation** exports were read for performance. No 2015 test observations, attacks or external recording measurements were opened. Graph source tables reflect their prior training/replication analyses; 2023 influenced S2 selection and is not an independent generalization test.

The primary endpoint is the macro mean of per-cell nRMSE over 11 level/flow sensors × four gap scenarios: 5/15-minute single-sensor gaps and 5/15-minute stage outages. Each cell first pools squared error/count across cases and takes its square root; then cells receive equal weight. Errors are normalized by each sensor's training standard deviation. This is neither raw engineering-unit RMSE nor a pooled RMSE across all sensors. Secondary overall nRMSE gives equal weight to the six main gap scenarios across all 23 scored sensors.

The same scenario/hour/channel counts match across all 20 evaluations: 22,178 cases and 18 hourly blocks per export. Paired bootstrap resamples those same hour blocks for both models (4,000 draws, fixed seed1). Intervals reflect validation-time variability **conditional on one trained seed and one rewiring**, not training-seed variability. Windows overlap, 18 blocks are few, and many contrasts/subsets are reported without multiplicity adjustment. Bootstrap fractions are not classical p-values. Selected checkpoints and this study both use validation, so these are development results, not final held-out performance.

## Online results

| run | primary_nrmse | primary_nmae | overall_nrmse | change_corr_levelflow_long | coverage90_long | parameters |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_locf_causal | 0.8064 | 0.4207 | 0.4004 | — | — | — |
| v2-on-S0 | 0.6004 | 0.3344 | 0.3180 | 0.1838 | 0.8963 | 272210.0000 |
| v2-on-S1-random-0 | 0.4270 | 0.2101 | 0.2311 | 0.3868 | 0.8852 | 534354.0000 |
| v2-on-R-S2-0 | 0.4340 | 0.2169 | 0.2369 | 0.3309 | 0.8809 | 534354.0000 |
| v2-on-S2 | 0.3996 | 0.2019 | 0.2268 | 0.4139 | 0.8953 | 534354.0000 |
| v2-on-S2bw | 0.3164 | 0.1873 | 0.1997 | 0.4960 | 0.8746 | 599890.0000 |
| v2-on-S2B | 0.2923 | 0.1730 | 0.1749 | 0.4992 | 0.8931 | 599890.0000 |
| v2-on-S4 | 0.2745 | 0.1656 | 0.1766 | 0.5127 | 0.9073 | 599890.0000 |
| v2-on-R-S5-0 | 0.4138 | 0.2115 | 0.2260 | 0.3801 | 0.8947 | 796498.0000 |
| v2-on-S5 | 0.2938 | 0.1768 | 0.1870 | 0.4928 | 0.8785 | 796498.0000 |
| v2-on-S1-full | 0.3311 | 0.1873 | 0.1946 | 0.4686 | 0.8991 | 304978.0000 |
| v2-on-S1-full-xbw | 0.3409 | 0.1879 | 0.1995 | 0.4555 | 0.8999 | 304978.0000 |
| v2-on-S2-from-offline | 0.4019 | 0.2016 | 0.2316 | 0.4183 | 0.8915 | 534354.0000 |

![Primary ranking and paired differences](figures/v3_primary_endpoint.png)

## Prespecified paired primary contrasts

Difference is B−A; negative means B has lower nRMSE.

| question | a | b | diff | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| S2 vs carry-forward | 0.8064 | 0.3996 | -0.4068 | -0.4483 | -0.3634 |
| any graph vs none | 0.6004 | 0.3996 | -0.2008 | -0.2157 | -0.1865 |
| S2 vs fully connected | 0.3311 | 0.3996 | 0.0684 | 0.0561 | 0.0822 |
| S2 vs degree-preserving random (old control) | 0.4270 | 0.3996 | -0.0274 | -0.0388 | -0.0137 |
| S2 vs role/type-preserving random | 0.4340 | 0.3996 | -0.0344 | -0.0459 | -0.0212 |
| adding backwash edges to S2 | 0.3996 | 0.3164 | -0.0831 | -0.0921 | -0.0755 |
| removing backwash edges from S1-full | 0.3311 | 0.3409 | 0.0097 | 0.0018 | 0.0172 |
| adding tier B to S2 | 0.3996 | 0.2923 | -0.1073 | -0.1182 | -0.0955 |
| documented vs statistical | 0.3996 | 0.2745 | -0.1251 | -0.1386 | -0.1111 |
| hybrid vs statistical | 0.3996 | 0.2938 | -0.1058 | -0.1148 | -0.0961 |
| hybrid vs documented | 0.2745 | 0.2938 | 0.0193 | 0.0113 | 0.0272 |
| S5 vs its role/type-preserving random (capacity control) | 0.4138 | 0.2938 | -0.1201 | -0.1590 | -0.0727 |
| hybrid vs fully connected | 0.3311 | 0.2938 | -0.0374 | -0.0479 | -0.0250 |
| offline: hybrid vs statistical | 0.3811 | 0.2654 | -0.1157 | -0.1260 | -0.1040 |
| offline: hybrid vs fully connected | 0.3352 | 0.2654 | -0.0698 | -0.0808 | -0.0571 |

Excluding noise-dominated FIT502 does not change the principal S4/S5 versus S2 results:

| question | a | b | diff | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| S2 vs carry-forward | 0.7726 | 0.3551 | -0.4176 | -0.4628 | -0.3705 |
| any graph vs none | 0.5753 | 0.3551 | -0.2202 | -0.2365 | -0.2047 |
| S2 vs fully connected | 0.2816 | 0.3551 | 0.0734 | 0.0602 | 0.0884 |
| S2 vs degree-preserving random (old control) | 0.3861 | 0.3551 | -0.0310 | -0.0434 | -0.0158 |
| S2 vs role/type-preserving random | 0.3940 | 0.3551 | -0.0390 | -0.0516 | -0.0243 |
| adding backwash edges to S2 | 0.3551 | 0.2639 | -0.0912 | -0.1011 | -0.0828 |
| removing backwash edges from S1-full | 0.2816 | 0.2926 | 0.0110 | 0.0024 | 0.0190 |
| adding tier B to S2 | 0.3551 | 0.2374 | -0.1177 | -0.1297 | -0.1048 |
| documented vs statistical | 0.3551 | 0.2194 | -0.1357 | -0.1498 | -0.1207 |
| hybrid vs statistical | 0.3551 | 0.2408 | -0.1143 | -0.1237 | -0.1041 |
| hybrid vs documented | 0.2194 | 0.2408 | 0.0214 | 0.0126 | 0.0302 |
| S5 vs its role/type-preserving random (capacity control) | 0.3718 | 0.2408 | -0.1311 | -0.1732 | -0.0787 |
| hybrid vs fully connected | 0.2816 | 0.2408 | -0.0409 | -0.0524 | -0.0273 |
| offline: hybrid vs statistical | 0.3363 | 0.2097 | -0.1266 | -0.1379 | -0.1138 |
| offline: hybrid vs fully connected | 0.2854 | 0.2097 | -0.0757 | -0.0878 | -0.0618 |

## Offline results

| run | primary_nrmse | primary_nmae | overall_nrmse | change_corr_levelflow_long | coverage90_long | parameters |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_linear | 0.5691 | 0.2952 | 0.2801 | 0.2199 | — | — |
| v2-off-S0 | 0.4890 | 0.2646 | 0.2475 | 0.2291 | 0.8979 | 272210.0000 |
| v2-off-S1-random-0 | 0.4323 | 0.2158 | 0.2218 | 0.3147 | 0.9017 | 534354.0000 |
| v2-off-S2 | 0.3811 | 0.1927 | 0.2064 | 0.3857 | 0.8895 | 534354.0000 |
| v2-off-S4 | 0.2643 | 0.1649 | 0.1580 | 0.4872 | 0.9039 | 599890.0000 |
| v2-off-S5 | 0.2654 | 0.1609 | 0.1531 | 0.5052 | 0.9222 | 796498.0000 |
| v2-off-S1-full | 0.3352 | 0.1957 | 0.1851 | 0.3919 | 0.8958 | 304978.0000 |

Online-to-offline initialization also does not help the online S2 primary endpoint: 0.4019 transferred versus 0.3996 from scratch in this seed. This is descriptive; no new prespecified transfer bootstrap is added.

## Which sensors benefit, and where?

| node | v2-on-S2 | v2-on-S2bw | v2-on-S2B | v2-on-S4 | v2-on-S5 | v2-on-S1-full | v2-on-S1-full-xbw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FIT601 | 1.1659 | 0.0900 | 0.1866 | 0.0950 | 0.0945 | 0.1759 | 0.2434 |
| FIT201 | 0.0713 | 0.0700 | 0.0549 | 0.0542 | 0.0591 | 0.0779 | 0.1209 |
| FIT301 | 0.4108 | 0.4034 | 0.3309 | 0.3401 | 0.3567 | 0.3011 | 0.3875 |
| FIT502 | 0.8448 | 0.8419 | 0.8411 | 0.8253 | 0.8240 | 0.8266 | 0.8241 |
| FIT503 | 0.3293 | 0.3400 | 0.3343 | 0.3599 | 0.3471 | 0.3166 | 0.2925 |
| PIT502 | 0.2143 | 0.2120 | 0.2099 | 0.2120 | 0.2127 | 0.2200 | 0.2165 |

![Per-sensor errors](figures/v3_channel_heatmap.png)

![Gap scenarios](figures/gap_scenarios.png)

FIT601 is the clearest recovered connection. FIT201 also improves with documented context (0.0713→0.0542 S2→S4). Benefits are not universal: S4 FIT301 remains above fully connected (0.3401 vs 0.3011), and FIT503 worsens (0.3599 vs S2 0.3293). FIT502 stays near 0.82–0.84 across good graphs, consistent with its weak reconstructability; adding a documented FIT501→FIT502 edge does not create missing information. PIT502 likewise gains little (roughly 0.21–0.22). These are limits in this data/resolution, not physical independence claims.

Stage-outage primary-subset nRMSE is S2 0.4159, S4 0.3096, S5 0.3264, fully connected 0.3470. S4 beats S2 in both single-sensor and whole-stage outages, so the earlier linear usefulness test's stage ranking does not directly predict the nonlinear GNN ranking. It screened candidate information, not guaranteed final model performance.

## Actuator-availability stress test

| run | even_levelflow_nrmse | noact_levelflow_nrmse | ratio_hidden_visible |
| --- | --- | --- | --- |
| baseline_locf_causal | 0.9312 | 0.9312 | 1.0000 |
| v2-on-S0 | 0.6776 | 0.6776 | 1.0000 |
| v2-on-S1-random-0 | 0.4321 | 0.6224 | 1.4406 |
| v2-on-R-S2-0 | 0.4529 | 0.4943 | 1.0915 |
| v2-on-S2 | 0.4002 | 0.4960 | 1.2394 |
| v2-on-S2bw | 0.3260 | 0.5762 | 1.7674 |
| v2-on-S2B | 0.2791 | 0.5739 | 2.0566 |
| v2-on-S4 | 0.2699 | 0.5918 | 2.1932 |
| v2-on-R-S5-0 | 0.4532 | 0.6081 | 1.3416 |
| v2-on-S5 | 0.2988 | 0.5597 | 1.8732 |
| v2-on-S1-full | 0.3524 | 0.5606 | 1.5908 |
| v2-on-S1-full-xbw | 0.3713 | 0.6000 | 1.6158 |
| v2-on-S2-from-offline | 0.3893 | 0.5468 | 1.4046 |

![Actuator visibility and backwash](figures/actuators_and_backwash.png)

Use the paired even-window visible-actuator cases as the reference, not all block900 cases. The hidden version masks all 26 actuator channels over the same gap. Each model still sees legitimate pre-gap history. Conditional intervals for the no-actuator differences are in paired_bootstrap.csv. All graph models remain better than the temporal-only S0 in this stress test, but documented-edge models lose their main advantage.

## Shape and uncertainty

S4 improves level/flow change correlation from S2's 0.414 to 0.513. This supports improved dynamics, not just a lower point error. Long-gap 90% interval coverage across scored sensors is S4 0.907, S2 0.895 and S5 0.879. Under actuator hiding S4 coverage averaged across scored channels drops to about 0.80 (see channel_scenario.csv for exact per-case aggregation). Average near-90% coverage is not proof of calibration for each channel, gap type or operating regime. Offline S5 coverage is 0.922, which may reflect conservative intervals; compare widths and stratified coverage.

## Conclusions and next work

1. Keep S4 as the strongest **online primary-endpoint** candidate, S2B as a useful statistical expansion and S5 as an offline/overall comparator. Do not claim physics-informed training: no numerical conservation residual was used.
2. Replicate S4, S2B, S5, fully connected and the role-preserving controls across training seeds/rewirings before choosing a final graph. S4's contrast against S2 also changes capacity; a dedicated S4-matched random/control would help.
3. Treat backwash connectivity as a supported engineering hypothesis; keep the parameter-matched removal result alongside the addition result. Avoid declaring all documentary edges beneficial from one aggregate score.
4. Evaluate missing actuator states deliberately: training with actuator outages, relation gating or separate sensor-only paths are candidate remedies, not implemented changes here.
5. Inspect per-channel confidence intervals/coverage and physical units, especially noisy RO outlets and analyzers. Do not remove difficult targets merely to improve the headline; FIT502 exclusion is a labeled sensitivity.
6. Freeze graph/model selection before opening the held-out 2015 test. A fixed-graph 2020 check is more independent than 2023, which helped select S2; no external evaluation is performed here.

## Reproduction and files

```bash
OPENBLAS_NUM_THREADS=4 MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/compare_graphs_v3.py --require-complete --output-dir <new-directory>
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/report_completed_graphs.py --analysis-dir <new-directory>
```

run_table_with_metadata.csv contains errors, relation-dependent parameter counts, best steps and training times. paired_bootstrap.csv holds all prespecified subsets. channel_scenario.csv and channel_table.csv preserve channel detail. actuator_availability.csv uses matched cases. run_audit.csv and provenance.json record support checks, training/config/graph agreement and file digests. The audit reads graph tables and validation statistics, never test measurements. The original round-2 report and original gnn-results-v3 tables remain historical snapshots.
