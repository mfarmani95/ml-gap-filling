# Conservative graph reassessment using complete 2015 SWaT

The graph in `reports/swat/graph-conservative/` is the historical Kaggle-derived
snapshot. It has 44 variable nodes, four constraint-context nodes, 29 selected
catalogue relationships and 130 typed messages. Its data-availability metadata has
not been regenerated for the complete official dataset.

Read the detailed local review:
`reports/swat/graph-review-2015/REVIEW.md`.

Reproduce with:

```bash
MPLCONFIGDIR=/tmp/swat-matplotlib .venv/bin/python scripts/reassess_conservative_graph.py
```

The script reviews all 70 catalogue rows, all 51 variables, all four balance groups,
computational components and equipment-path coverage. It uses the comprehensive
2015 relationship audit for statistical candidates. It verifies that the historical
graph and configuration hashes remain unchanged.

## What has changed

All seven previously excluded channels are observed in official normal v1:
MV101, AIT201, MV201, P201, P202, P204 and MV303. P201/P202/P204 are constant in that
reference; observed does not mean their state-change effects are identifiable.

Ten previously blocked documentary relationships can be reviewed for restoration:
C001, C002, C007, C010, C011, C014, C015, C016, C017 and C053. Source-expression
ambiguities remain separate: C018–C021 and C039 need review. Twenty-six projected
relationships remain hypotheses, irrespective of data availability.

A bookkeeping counterfactual with all 51 variables, those ten restored documentary
candidates and the existing factor memberships has 55 total nodes, 39 catalogue
relationships and 157 typed messages. This is **not a new model graph export**.

## What data completeness does not fix

The historical main component has 29 nodes, and the RO flow/context component has
four nodes. Fifteen variables are temporal-only. Availability restoration expands
the main component to 36 nodes but leaves the RO component disconnected and still
has 15 temporal-only variables: AIT503 gains neighbors while newly included P204
remains unresolved. Both versions therefore have 17 computational components.

Equipment path R05 associates P501 with FIT501, but that pair has no explicit edge
in the current connection catalogue. This is a concrete bridge hypothesis to verify
against the original 2015 arrangement. R06's FIT502/AIT504 path and R08's backwash
membership including MV304 also span computational components. Associated-channel
lists do not establish a fully connected physical subgraph.

The new lag analysis supports investigating FIT601's relationship to DPIT301/FIT301,
AIT203's relation to FIT201/AIT202, and pressure/flow information paths. These are
statistical candidates with state-dependent limitations, not identified pipe routes.
Any data-driven graph estimation must be revisited after the eventual split decision.

## Conservation readiness

All four original groups already had their listed level/flow measurements. Missing
Kaggle columns were not the main reason numerical conservation losses were disabled.
Units, geometry, complete inflow/outflow boundaries, unmeasured returns, recirculation,
mode-dependent paths and time alignment still need verification.

For a tank, a candidate volume balance is:

`A(h) dh/dt = sum(Q_in) - sum(Q_out) + Q_unmeasured_net`.

A pump/valve state is not a flow measurement. In particular, P601 cannot be added as
a numerical inflow just because its state is observed. A missing branch needs a meter,
a validated estimate, an explicitly justified zero-flow mode, or an unknown-flow term.
RO inlet = permeate + reject cannot be imposed until FIT504 and bypass/recirculation
boundaries are resolved. Candidate factor membership alone does not enforce a law.

## Implementation implications

Keep the historical graph for comparison. A future official-2015 variant should use
all 51 nodes, observation masks and dataset-specific availability metadata, with
physical, statistical and reverse-inference message types distinguished. The current
builder duplicates old availability/training variation in both `graph_nodes.csv` and
`connection_evidence.csv`; updating only one input fails its consistency check.
Since no split exists, new full-reference variation must not be labeled training-only.

Preserve the four context factors while investigating one physical control volume
at a time. Numerical losses remain disabled. No graph/configuration or dataset split
is changed by this reassessment.
