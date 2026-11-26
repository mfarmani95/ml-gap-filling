# Actuator → flow dynamics (empirical first-order responses)

These are **empirical approximations of controlled equipment behaviour**, not conservation laws.

## Equation (as implemented, discrete 1 s)

$$
\tau\frac{dQ}{dt}+Q=Q_{\text{ss}}\big(u(t-d)\big),\qquad
Q_{\text{ss}}=\begin{cases}q_{\text{on}} & \text{all governing actuators on/open (code 2)}\\ q_{\text{off}} & \text{otherwise}\end{cases}
$$

- **Discretisation.** Q_phys(t) = Σ_j k_j Q_ss(u(t−d−j)), with k_j ∝ a(1−a)^j, a = 1/τ, and a kernel length of 8τ, normalised.
- **Residual.** z = (Q*(t) − Q_phys(t)) / s on **hidden** flow seconds only.
- **Loss.** L_act = mean over relations of mean Huber_δ=1(z).

## Relations included (`fitted_parameters/physics_v1.json`)

| Name | Flow | Governing actuators (group state) | q_on (m³/h) | q_off | Delay d | τ | Scale s (held-out RMSE) | CV R² first-order | CV R² static |
|---|---|---|---|---|---|---|---|---|---|
| MV101_FIT101 | FIT101 | MV101 | 2.547 | 0 | 0 s | 10 s | 0.109 | 0.991 | 0.982 |
| transfer_FIT201 | FIT201 | P101 **and** MV201 | 2.449 | 0 | 5 s | 5 s | 0.026 | 0.9994 | 0.985 |
| P302_FIT301 | FIT301 | P302 | 2.214 | 0 | 5 s | 5 s | 0.066 | 0.994 | 0.959 |
| backwash_FIT601 | FIT601 | P602 | 1.737 | 0.0001 | 5 s | 5 s | 0.015 | 0.989 | 0.58 |

Every fold (6 of 6) selected the same d and τ.

**Event counts (training).**

| Relation | Switch-on events | Switch-off events |
|---|---|---|
| MV101 | 72 | 72 |
| Transfer group | 73 | 74 |
| P302 | 146 | 147 |
| P602 | 74 | 74 |

Sources: `feasibility_results/actuator_events.csv`, `actuator_response.csv` (t10/t50/t63/t90) and `actuator_model_cv.csv`.

## Identifiability and limitations

- **Co-switching.** P101, MV201 and P203 switch together, as do P602, MV301 and MV303. Only the **group state** is used, and no separate effect of a member is claimed. The FIT601 relation is written with P602; MV301 and MV303 are not separable from it.
- **MV101 is asymmetric.** The flow rises in 1–5 s on opening but falls in 13–17 s on closing, because of valve travel. A single τ = 10 s is a compromise.
- **FIT301.** After P302 stops, FIT301 sometimes shows a plateau of about 0.37 m³/h for 1–2 min. The model does not capture it, and it is included in the relation's residual scale.
- **MV302 is not a FIT301 driver.** It changes where the flow goes, not FIT301 itself; see the mass-balance gate.

## Skipping rules

A hidden flow second is penalised only if **every governing actuator is visible over the whole response history**, [t − d − 8τ + 1, t]. There is no penalty when the actuators are hidden: hidden actuator states are not reconstructed, and nothing is assumed about them. Test: `test_missing_actuators_create_no_penalty`.

## Outcome (phase 5, five seeds)

Adding the actuator loss on top of mass balance (S4 + mass → S4 + mass + actuator) gave:
- **Primary endpoint:** +0.0035 primary nRMSE (worse), better in only 2 of 5 seeds.
- **Missing actuators:** worse robustness, in 5 of 5 seeds.
- **FIT503:** worse.

See `../10_report_handoff/RESULTS_INTERPRETATION.md`.
