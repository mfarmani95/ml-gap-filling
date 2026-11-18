# How to read every comprehensive SWaT analysis plot

This guide explains the **15 top-level PNG plots**, the 51 variable-profile PNGs,
and the printable PDF in the comprehensive folder. SVG files with the same names
show the same results in a scalable format.

The primary reference is official **2015 normal v1: 495,000 one-second rows**.
Cross-release plots are explicitly identified. No plot is a GNN evaluation, graph
edge probability, causal experiment or validated conservation equation. All data
remains unsplit. The plots answer different questions; their numbers are not
interchangeable.

## Quick map

| Plot | Main question | Numerical quantity |
| --- | --- | --- |
| `actuator_cramers_v.png` | Do actuator states have structured combinations? | Unsigned Cramér's V, 0–1 |
| `nonlinear_information.png` | Does knowing one variable reduce uncertainty about another? | Binned normalized mutual information, 0–1 |
| `information_excess.png` | Is that information larger than under time-shift controls? | Observed NMI minus shifted-control 95th percentile |
| `actuator_adjusted_correlation.png` | What sensor co-variation remains after additive actuator-state adjustment? | Signed residual Pearson r, −1–1 |
| `partial_correlation_0.01.png`, `0.05.png`, `0.1.png` | What conditional linear sensor associations remain when accounting for the others? | Regularized partial r, −1–1 |
| `winsorized_correlation.png` | How sensitive is Pearson correlation to rare tails/regimes? | Pearson r after capping marginal tails, −1–1 |
| `dense_lag_candidates.png` | Which variable tends to lead another, at which tested delay? | Pearson r versus lag, on values and changes |
| `cross_release_lag_replication.png` | Does the fixed 2015 relationship appear in other recordings? | Changing-signal Pearson r at the fixed reference lag |
| `sensor_similarity_dendrogram.png` | Which sensor histories have similar monotonic association patterns? | Average-linkage distance based on 1−|Spearman rho| |
| `sensor_time_overview.png` | How do sensors vary over the recording? | Minute medians in full-reference standard-deviation units |
| `sensor_distributions.png` | Which reading ranges are common or rare? | Histogram counts on a logarithmic vertical axis |
| `transition_responses.png` | How do sensor histories differ around actuator transitions? | Median change / full-reference sensor SD |
| `tank_boundary_diagnostics.png` | Is a candidate net-flow proxy associated with a following level change? | Original-unit flow/level-change density and Pearson r |
| `variables/<channel>.png`, `VARIABLE_PROFILES.pdf` | What do we know about one variable? | A combination of distributions, behavior, neighbors and evidence |

## Read colors and missing values correctly

**Signed-correlation heatmaps** use blue for negative, pale/near-white for near-zero,
and red for positive values. A negative association is not a weaker association:
−0.9 is stronger in magnitude than +0.2. It means the relationship has the opposite
sign. A value of +0.8 does not mean an 80% chance of a physical connection.

**Unsigned association heatmaps** use dark purple for low scores, green for
intermediate values and yellow for high values. Cramér's V and NMI cannot tell us
whether an effect increases or decreases a measurement.

**Medium gray** means undefined, unavailable or intentionally uncomputed. It is
not the low end of the color scale. In several unsigned matrices, self-comparisons
on the diagonal were deliberately left gray. A constant actuator also produces an
entire gray row/column because there is no state variation to compare.

There is no universal cutoff such as "above 0.8 means a physical edge." Inspect
variation, state/event counts, stability, operating conditions and documentary
evidence. Also distinguish zero-lag association from delayed relationships.

## 1. Actuator Cramér's V

[Open `actuator_cramers_v.png`](../reports/swat/relationships/comprehensive/actuator_cramers_v.png) ·
[Exact values](../reports/swat/relationships/comprehensive/actuator_cramers_v.csv)

**Axes:** rows and columns are the 26 actuator channels: pumps, motorized valves and
UV401. A cell compares the two devices' state codes at the same timestamps. Codes
are treated as category labels, not continuous magnitudes.

The calculation counts combinations such as "A in state 1 while B is in state 2"
and compares those observed counts with the counts expected from their marginal
state frequencies if the states were independent. The implemented measure is
`V = sqrt(chi_squared / (N * min(number_of_A_states−1, number_of_B_states−1)))`,
without a continuity correction. No p-value is used.

- **Near 1 / yellow:** state combinations are highly structured. Knowing the state
  of one actuator is informative about the state of the other in this recording.
- **Near 0 / dark purple:** little contemporaneous categorical association was
  measured. This does not exclude a delayed response, mode-dependent interaction,
  indirect connection or physical relationship that was not excited.
- **Gray:** the comparison is undefined because at least one actuator never changes,
  or it is an intentionally omitted self-comparison. These two cases must be separated.

For example, an actuator A taking state 1 only when B takes state 1, and state 2
only when B takes state 2, can give V=1. An equally deterministic opposite mapping
(A=1 with B=2, A=2 with B=1) can also give V=1. **The score has no positive/negative
sign, causal direction or implication that both devices are simultaneously on.**

Actual examples:

| Pair | V | Interpretation and support |
| --- | ---: | --- |
| P101–MV201 | 0.9974 | Very strong state association; P101 has 247 transitions and MV201 has 494 |
| P402–UV401 | 0.9990 | Very strong state association, but each has only one transition |
| MV101–P501 | 0.0151 | Little measured same-time state association in this reference |
| P602–MV304 | 0.0180 | Weak same-time state association; this alone cannot settle backwash routing |

The P402/UV401 example is particularly important: 495,000 recorded rows do not
represent 495,000 independent switching experiments. A single coordinated startup
can generate a near-perfect score. The state occupancy and transition counts provide
information the heatmap alone cannot show.

**For the graph:** a large V suggests shared operating logic or useful categorical
context to investigate. It does not identify a pipe or prove that one device commands
the other. A gray constant channel can still have a known physical role and should
not be discarded merely because its association is undefined.

Method reference: [SciPy nominal association](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.contingency.association.html).

## 2. Nonlinear information

[Open `nonlinear_information.png`](../reports/swat/relationships/comprehensive/nonlinear_information.png) ·
[Exact values](../reports/swat/relationships/comprehensive/nonlinear_information.csv)

**Axes:** all 51 variables. This includes sensor–sensor, sensor–actuator and
actuator–actuator pairs. The plot name does not mean that every highlighted
relationship is nonlinear: mutual information also detects linear dependencies.

Sensors are converted to 12 quantile bins, with duplicate boundaries collapsed;
actuators keep categorical states. The measure uses every tenth row, giving 49,500
observations, and geometric normalization: `NMI = MI / sqrt(H(A)*H(B))`.

- **High / yellow:** one variable's bin/state provides substantial information about
  the other's bin/state. Curved or state-dependent dependencies can be visible even
  when Pearson correlation is weak.
- **Low / purple:** little dependence was detected by this binning and time stride.
  Weak results can also reflect coarse bins, rare events, lagged dependence or aliasing.
- **Gray:** a constant marginal makes the score undefined, or the diagonal was omitted.

NMI is unsigned and symmetric. It provides no causal direction or physical adjacency,
and NMI=0.8 is not 80% prediction accuracy. It is not corrected for chance; finite
samples and bin choices affect it. High raw information can also come from common
trends, shared operating regimes or one coordinated transition. Read the next plot
and `information_bin_stride_sensitivity.csv` alongside it.

**For the graph:** investigate high NMI where simpler measures miss a plausible
relationship, but check temporal profiles, physical context and negative controls.
Do not use the score directly as a physical edge weight.

Normalization reference: [NMI options and interpretation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html).
The project implements its own geometric-normalized calculation; it does not use
scikit-learn's default normalization or add scikit-learn as a dependency.

## 3. Information above time-shift controls

[Open `information_excess.png`](../reports/swat/relationships/comprehensive/information_excess.png) ·
[Exact values](../reports/swat/relationships/comprehensive/information_excess.csv)

**Axes:** the same 51 variables. For each pair, the second series is circularly
shifted by 19 seeded offsets, each at least 600 seconds from zero in circular
separation. Shifting breaks the original time alignment while retaining much of
each series' temporal structure. A wrap boundary is intentional for this control;
it is not used in the ordinary lag-correlation analysis.

The plotted number is:

`observed NMI − 95th percentile of shifted-control NMI`.

- **Positive / red:** the aligned pair has more information than that control benchmark.
  Larger positive excess strengthens a time-alignment hypothesis worth investigating.
- **Near zero / pale:** the aligned pair is not clearly above the chosen control benchmark.
  Slow shared trends or persistent cycles may have similar scores under shifts.
- **Negative / blue:** shifted controls had a larger benchmark score than the aligned pair.
  **This is not inverse correlation.** Information is unsigned; negative excess does not
  mean increasing A decreases B.
- **Gray:** an undefined constant-channel comparison or omitted self-comparison.

**Display limit:** the color scale is fixed to −0.5 through +0.5. Actual scores can
lie outside that display range; in this build the largest excess is about 0.991.
All values above +0.5 share the strongest red. Use the CSV to distinguish them.

This is a descriptive negative-control comparison, **not a p-value, confidence level,
false-discovery correction or probability that an edge exists**. Nineteen shifts
provide a limited benchmark. Strong periodic dependencies can survive shifting,
and low excess does not rule out a valid physical connection.

## 4. Actuator-adjusted sensor correlation

[Open `actuator_adjusted_correlation.png`](../reports/swat/relationships/comprehensive/actuator_adjusted_correlation.png)

**Axes:** the 25 continuous sensors. Each sensor is standardized, then an exploratory
additive regression accounts for the observed actuator-state categories. The plot
correlates the residual sensor variations after those mean-state effects are removed.

- **High positive / red:** the remaining sensor deviations tend to increase together.
- **Strong negative / blue:** remaining deviations tend to move oppositely.
- **Near zero:** little remaining linear co-variation under this additive adjustment.

Compare it with the original Pearson matrix in the parent folder. If a strong original
association becomes weak, shared operating states may explain much of it. A sign change
indicates that pooling states concealed a different within-state pattern.

This is not a prediction-error matrix or the regression's R². Variance explained is
in `state_adjustment_diagnostics.csv`. The additive model does not account for every
interaction, delay, shared controller or unknown disturbance. A large residual
correlation still does not establish a direct physical connection.

**For the graph:** a state-sensitive relationship may need actuator-conditioned message
strength or separate operating-mode analysis rather than a single universal signed edge.

## 5. Three regularized partial-correlation plots

[0.01](../reports/swat/relationships/comprehensive/partial_correlation_0.01.png) ·
[0.05](../reports/swat/relationships/comprehensive/partial_correlation_0.05.png) ·
[0.10](../reports/swat/relationships/comprehensive/partial_correlation_0.1.png)

**Axes:** the 25 sensors. For a sensor pair, the measure accounts for shared linear
information with the other 23 measured sensors. It uses a regularized inverse
correlation matrix, with `R_regularized = (1−alpha)*R + alpha*I`.

The three files use alpha=0.01, 0.05 and 0.10. This is a sensitivity analysis, not
three confidence levels or three trained models. Regularization helps handle highly
similar sensor signals; changing alpha changes the estimate and is not guaranteed
to shrink every individual coefficient monotonically.

- **Large absolute value:** a conditional linear association remains in this
  regularized representation after accounting for the other sensors.
- **Near zero:** much of the original linear association may be shared with other
  measured sensors, or the remaining association may be weak under this model.
- **Positive/negative colors:** the sign of that conditional association.

Compare signs and relative prominence across the three panels. Large changes indicate
sensitivity to the regularization and correlated inputs. The diagonal is +1 by
construction; it is not evidence of a useful self-to-self graph edge.

**Important distinction:** these panels account for other sensors. The previous
actuator-adjusted panel accounts for actuator-state categories. Neither analysis
proves a direct causal relation; partial correlation can miss nonlinear/lagged
relationships and can be misleading under feedback or unmeasured influences.

## 6. Tail-capped (winsorized) correlation

[Open `winsorized_correlation.png`](../reports/swat/relationships/comprehensive/winsorized_correlation.png)

**Axes:** the 25 sensors. Each sensor's readings below its 0.5th percentile are
capped at that percentile, and readings above its 99.5th percentile are capped at
the upper threshold. Pearson correlation is then recomputed. Rows are not deleted;
these capped values are an analysis view and never overwrite the original dataset.

- **High absolute correlation that persists:** the association is less dependent on
  the extreme marginal tails under this specific sensitivity check.
- **A strong original score that weakens or flips sign:** rare values or operating
  regimes materially affected the whole-record correlation.
- **Low value:** weak linear association in the capped view; not proof of independence.

A rare startup or pump-off condition can be valid physical behavior. The capped
matrix is not automatically more correct, cleaner or more useful than the original.
Compare both, plus state-conditioned results. The plotted values remain correlations,
not the amount of clipping or an outlier probability.

## 7. Dense lag-correlation curves

[Open `dense_lag_candidates.png`](../reports/swat/relationships/comprehensive/dense_lag_candidates.png)

Each panel is one selected sensor pair. **Horizontal axis:** lag in seconds, from
−300 to +300. **Vertical axis:** Pearson correlation, −1 to +1.

- Blue line: association between original sensor values.
- Orange line: association between one-second changes, `Delta X(t)=X(t)−X(t−1)`.
- Gray vertical dotted line: the selected peak in absolute changing-signal correlation
  for the named direction over nonnegative lags.

For a panel titled `X → Y`, a positive lag k means comparing `X(t)` with `Y(t+k)`.
For the orange curve, compare `Delta X(t)` with `Delta Y(t+k)`. Negative lags show
Y earlier than X. The arrow in the title is the lag convention, not a physical pipe
or proven causal direction. A zero-lag peak does not provide temporal ordering.

- **Large positive r:** corresponding values/changes move in the same direction.
- **Large negative r:** corresponding values/changes move in opposite directions.
- **Near zero:** weak linear association at that particular lag. Another lag or
  operating condition may show a different relationship.
- **A narrow peak:** association is concentrated around a relatively specific alignment.
- **A broad peak/plateau:** delays are less precisely distinguished; persistent trends
  and operating states can maintain correlation over many lags.

Actual changing-signal examples:

| Earlier variable → later variable | Selected lag | r |
| --- | ---: | ---: |
| DPIT301 → FIT301 | 2 seconds | +0.787 |
| FIT201 → AIT203 | 8 seconds | +0.398 |
| AIT203 → AIT202 | 6 seconds | −0.349 |
| DPIT301 → FIT601 | 21 seconds | −0.410 |
| FIT301 → FIT601 | 19 seconds | −0.356 |

A positive correlation between raw values can coexist with weak change correlation,
for example when both sensors mostly track the same slow regime. Conversely,
FIT201/AIT203 has a much clearer delayed change relationship than raw level correlation.

Peaks search many candidate lags and are not independently confirmed physical travel
times. Shared control, sensor update rates and feedback can also create them. The
plot shows selected pairs; full curves for all sensor pairs are in `dense_lag_*.npz`
and `dense_lag_*.csv.gz`. Six-hour stability is recorded in accompanying CSVs.

## 8. Fixed-lag replication across recordings

[Open `cross_release_lag_replication.png`](../reports/swat/relationships/comprehensive/cross_release_lag_replication.png)

**Rows:** selected 2015 sensor relationships, with their source, target and fixed lag.
**Columns:** recording files with at least one measurable selected relationship.
**Cells:** changing-signal correlation at the already selected 2015 lag. Lags are
not re-optimized separately in every recording.

- **Red:** positive association at that fixed lag in this recording.
- **Blue:** negative association.
- **Near-white:** weak measured association at that lag.
- **Gray:** unassessable: too few valid exact-one-second pairs, missing observations,
  zero variation, or incompatible timestamp resolution. Gray is not a zero score.

A consistently similar color across appropriate recordings supports transfer of
that particular statistical relationship. A change in magnitude or sign calls for
investigation of operating modes, measurement behavior, attacks, units/calibration,
timing and possible configuration differences. It does not prove that a pipe appeared
or disappeared. These columns include normal, attack/mixed and unresolved regimes.

The underlying CSV stores pair counts and recording regimes. Different cell colors
are not directly comparable as scientific certainty when data amounts and state
variation differ. Records with no measurable selected pairs are omitted from this
figure but retained in the CSV with the reason; notably 2023's minute timestamps
cannot establish the one-second alignment required here.

## 9. Sensor similarity dendrogram

[Open `sensor_similarity_dendrogram.png`](../reports/swat/relationships/comprehensive/sensor_similarity_dendrogram.png)

**Leaves along the bottom:** the 25 sensors. **Vertical merge height:** average-linkage
distance, starting from pair distances `1−|Spearman rho|`.

- **Sensors joining at a low height:** strong rank association in magnitude.
- **Groups joining only at a larger height:** weaker similarity under this distance.
- **Horizontal closeness alone:** not a relationship measure; branches can be rotated
  without changing the hierarchy.

For the first merge of two individual sensors, height 0.1 corresponds to approximately
|rho|=0.9. At later group merges the height is an average of between-group distances,
not a statement that every pair has that same correlation.

The absolute value means a strongly negative association can group sensors just as
a strongly positive association can. The tree does not show direction, time lag,
flow order, hydraulic distance or verified physical communities. It is a statistical
similarity grouping for review; use signed tables and physical evidence alongside it.

Method reference: [SciPy average linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html).

## 10. Sensor time overview

[Open `sensor_time_overview.png`](../reports/swat/relationships/comprehensive/sensor_time_overview.png)

Each panel is a process stage; colored lines are its sensor channels.

**Horizontal axis:** hours from the start of the 2015 normal v1 recording.
**Vertical axis:** `(one-minute median − full-reference mean) / full-reference SD`.

- +2 means the displayed minute median is two full-reference SDs above that sensor's mean.
- −2 means it is two SDs below the mean.
- 0 means near that sensor's reference mean, not zero flow/pressure and not off.

Large excursions show relative departures from a sensor's own typical range.
Smooth changes, repeated cycles, sudden regime shifts and prolonged flat periods
help explain the association plots. A large standardized height does not mean a
larger physical quantity than another sensor: the engineering units differ.

Minute medians suppress rapid transitions and can hide short events. Two lines
visually tracking each other can share an operating state or trend; this plot alone
does not establish a relationship or estimate second-level delays.

## 11. Sensor distributions

[Open `sensor_distributions.png`](../reports/swat/relationships/comprehensive/sensor_distributions.png)

Each small panel is one sensor. **Horizontal axis:** original exported measurement
values. **Vertical axis:** number of rows in a bin, on a logarithmic scale.
A bar at 100,000 is ten times the count of a bar at 10,000, not a small linear difference.

- **Tall peaks:** values/ranges occur often. They do not mean a strong connection.
- **Multiple peaks:** possible different operating states, cycles or quantized readings.
- **Long sparse tails:** rare values; they can be valid transitions or regimes and
  should be checked before calling them outliers.
- **Narrow range:** limited observed variation, not proof of an unimportant sensor.

Different sensors have different units and scales, so histogram horizontal positions
are not directly comparable across panels. A large spike at zero can be a valid
no-flow condition; it is not automatically missing data. Check the observation mask.

## 12. Sensor responses around actuator transitions

[Open `transition_responses.png`](../reports/swat/relationships/comprehensive/transition_responses.png)

The title identifies the actuator's **raw state-code change**, the sensor, the number
of events used and the fraction with another actuator switching within ±5 seconds.
State-code meanings must come from the appropriate release documentation.

**Horizontal axis:** seconds relative to the actuator transition; 0 is the transition.
**Vertical axis:** sensor change from that event's preceding 60-second mean, divided
by the full-reference sensor SD.

- Solid line: median response across included event windows.
- Shaded band: 25th–75th percentile across event windows. **It is not a 95% confidence
  interval, standard error or GNN uncertainty band.**
- Dotted vertical line: event time 0.

A value of +2 means the sensor is two full-reference SDs above its pre-event baseline;
−2 means two SDs below. It does not mean a negative absolute sensor reading or a
correlation of −2. Large shifts describe response size; they do not identify causality.

A consistent shift after the event supports a repeatable observed response pattern.
A wide band indicates variability across the included windows. Changes before time 0
can reflect feedback triggering the actuator, earlier actions or other process dynamics.

Windows require no other transition of the **same actuator** from −60 to +120 seconds.
Other actuators may still switch. A title such as `co-switch=100%` means every event
had at least one other actuator switch within ±5 seconds; it does not mean a 100%
causal effect or perfect sensor prediction. Shared actions strongly limit attribution.
At most 200 temporally spread events per transition type are used.

The CSV summary uses mean response at +10 through +60 seconds. A narrow band with
one event is not strong evidence: its apparent consistency cannot represent repeated
experiments. Consult `events_used`, full transition counts and retained event IDs.

## 13. Tank boundary diagnostics

[Open `tank_boundary_diagnostics.png`](../reports/swat/relationships/comprehensive/tank_boundary_diagnostics.png)

Panels are T101, T301 and T401. Their candidate proxies are:

| Tank | Horizontal candidate net-flow proxy | Vertical next one-second level change |
| --- | --- | --- |
| T101 | FIT101 − FIT201 | LIT101(t+1) − LIT101(t) |
| T301 | FIT201 − FIT301 | LIT301(t+1) − LIT301(t) |
| T401 | FIT301 − FIT401 | LIT401(t+1) − LIT401(t) |

The title's r uses all valid reference pairs. Hexagonal density shading uses every
tenth pair for display, with log counts. Brighter/denser bins mean more displayed
observations there, not stronger correlation. Density normalization is panel-specific.

A positive sloping pattern is qualitatively compatible with level rising when a
candidate net inflow is positive. A high positive r would mean tighter linear
co-variation of these proxies, **not that conservation has been verified**. The current
r values are approximately 0.634, 0.584 and 0.513.

Weak/scattered patterns can reflect missing branches, inappropriate boundaries,
incompatible units, sensor quantization, time alignment or mode changes. They do not
by themselves disprove conservation. Tank geometry/level calibration, compatible
flow units and all relevant branches must be established to evaluate a residual.
A pump state cannot replace an unmeasured volumetric flow.

RO is not plotted because its recirculation/meter boundaries remain unresolved.
All numerical physics losses remain disabled. These plots are neither mass-balance
error plots nor physical-constraint loss curves.

## 14. Per-variable images and the 51-page PDF

[Variable index](../reports/swat/relationships/comprehensive/VARIABLE_INDEX.md) ·
[Printable profiles](../reports/swat/relationships/comprehensive/VARIABLE_PROFILES.pdf)

Each `variables/<channel>.png` summarizes that channel; the PDF has one such page per
variable. The accompanying `.md` dossier supplies details and uncertainty omitted
from the compact graphic.

**Sensor page:**

- Upper left: full-reference histogram, log counts; peaks show common reading ranges.
- Upper right: minute-median history in original units; higher means a higher measured
  value, not a larger standardized association.
- Lower left: up to five sensor neighbors ranked by strongest absolute changing-signal
  correlation over tested lags and either direction. Signed bars show positive/negative
  association; direction and lag must be read from the dossier/table. A negative bar can
  be a strong candidate. A tiny bar can still enter the top five when all candidates
  are weak; ranking does not certify a connection.
- Lower right: reference coverage and physical-catalogue notes, including uncertainties.

**Actuator page:**

- Upper left: fraction of rows in each raw state code; high means that state is common,
  not high confidence or stronger physical activity.
- Upper right: each minute's fraction of rows **outside the actuator's global modal
  state**. Zero means it stayed in its most common state; it does not mean off. One
  means all rows in that minute were in another state; it does not necessarily mean on.
- Lower left: up to five sensor state associations, eta squared (0–1). High eta squared
  means sensor values differ strongly across actuator states in this recording; it
  describes the fraction of sensor variance associated with group means. Low scores
  indicate weaker mean-state separation. Check excitation and transitions before
  attributing an actuator effect. Constant actuators have undefined associations.
- Lower right: coverage, low-excitation warnings and physical context.

The five displayed neighbors are examples for readability, not a GNN neighbor-count
choice. All 50 pairs for each variable remain in the full catalogue/explorer. A lack
of measurable statistical neighbors does not erase documentary physical context.

## Parent-folder baseline plots

The initial Pearson, Spearman, first-difference, autocorrelation and actuator–sensor
eta-squared plots are in the parent `relationships/` folder. They complement these
comprehensive plots:

- Pearson: linear sensor value association, signed −1–1.
- Spearman: monotonic rank association, signed −1–1.
- First-difference Pearson: co-variation of one-second changes, signed −1–1.
- Autocorrelation: each sensor versus its own past; high magnitude at a lag means
  temporal persistence or opposition at that lag, not a connection to another node.
- Eta squared: sensor variance associated with categorical actuator state means,
  unsigned 0–1. It is not Cramér's V or a predictive accuracy score.

## Reading sequence for graph design

1. Inspect the variable's distribution/history and actuator transition counts.
2. Check the metric suited to the pair type; separate unsigned association from signed correlation.
3. Look for changing-signal and lag support, not only a high whole-period level score.
4. Check state adjustment, conditional/tail sensitivity and six-hour stability.
5. Inspect exact pair counts and replication in compatible recordings.
6. Compare the statistical candidate with physical evidence, measurement locations
   and operating conditions before deciding what kind of graph relation it represents.

Physical relation, useful information path and causal influence remain separate claims.
No threshold in these plots establishes mass conservation or directly predicts gap-filling error.

## Added cosine analysis and revised graph selection

See the [cosine supplement](../reports/swat/relationships/comprehensive/cosine/COSINE.md)
and the [data-first graph report](data-first-graph-report.md) for the four cosine
views, the Pearson equivalence, exact selection thresholds and sensitivity analysis.
The current graph exports a statistical intermediate before adding documentary edges.
