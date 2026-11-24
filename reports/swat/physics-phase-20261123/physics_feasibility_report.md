# Physics feasibility report (Phase A)

**Data.** The SWaT 2015 normal-v1 **training period only**: 22 Dec 22:00 to 26 Dec 10:00, 84 h, 302,400 s. No validation, test, 2020, 2023 or attack data was read. Every fitted value is checked by leave-one-block-out cross-validation over 6 contiguous 14 h training blocks; no window crosses a block boundary.

**Code:**
- [`scripts/physics_feasibility.py`](../../../scripts/physics_feasibility.py) runs the audit.
- [`scripts/build_physics_config.py`](../../../scripts/build_physics_config.py) applies the selection rules and freezes the parameters into [`configs/physics_v1.json`](../../../configs/physics_v1.json).

**Outputs:**
- `feasibility/*.csv`
- the figures `feasibility/figures/f1`–`f5`
- [`physics_parameters.csv`](physics_parameters.csv)

**Conclusion.** All three tank balances and four actuator–flow responses are strongly supported by the 2015 training data, once two structural corrections found in this audit are applied (T401 gating; P302 alone drives FIT301). All seven constraints were included. The flow and level units are assumed (m³/h, mm), not documented, so α is an *effective* conversion coefficient. Its implied tank area of 1.39–1.48 m² is physically plausible but is not verified against a tank drawing.

## A1. What is known about units, directions and dimensions

| Item | Evidence | Status |
|---|---|---|
| Level units | LITs read about 490–1,015 in training. SWaT documentation commonly lists levels in mm. | **assumed mm** (not in repository documents) |
| Flow units | FITs read 0–2.75 in training, commonly listed as m³/h | **assumed m³/h** |
| Tank cross-sections | not documented in any repository source (S1–S4) | **unknown**: α is fitted, not derived |
| Flow directions | catalogue C042–C047: FIT101 into T101, FIT201 out of T101 into T301, FIT301 out of T301 into T401, FIT401 out of T401 | documented. Signs are confirmed: separately fitted inflow and outflow coefficients are both positive and nearly equal. |
| Actuator codes | pumps 1 = off, 2 = on. Valves 1 = closed, 2 = open, 0 = in transit (median transit 7–9 s). Every valve open or close is 2→0→1 or 1→0→2. | verified from transitions (`actuator_events.csv`) |

## A2. Tank storage balance

**Model:** ΔL(t, H) = α · Σ_{s=t−d}^{t+H−1−d} (Qin(s) − Qout(s)) + b·H, with 1 s steps.
- One positive shared α per tank, so this is a strict mass balance up to a unit conversion.
- One constant unresolved rate b per tank.
- Lag d is chosen by cross-validation.
- Fitted with a robust (Huber) estimator.
- Windows are taken every 60 s, so there are about 5,000 per horizon.

**Results** (held-out; `tank_fits.csv`, figure `f1`):

| Tank | H | CV R² | Residual RMSE (mm) | 99th pct abs (mm) | α (fold range) | Implied area | b (mm/s) | Lag | Best null R² |
|---|---|---|---|---|---|---|---|---|---|
| T101 | 60 s | 0.987 | 1.77 | 4.8 | 0.1956 (0.1955–0.1957) | 1.42 m² | −0.0024 | 5 s | 0.005 |
| T101 | 300 s | 0.9992 | 2.09 | 5.3 | 0.1957 | | | | 0.010 |
| T101 | 900 s | 0.9998 | 2.12 | 5.4 | 0.1959 | | | | −0.002 |
| T301 | 60 s | 0.983 | 1.37 | 3.7 | 0.1992 (0.1990–0.1992) | 1.39 m² | +0.0023 | 10 s | −0.045 |
| T301 | 300 s | 0.9988 | 1.62 | 4.3 | 0.1996 | | | | −0.094 |
| T301 | 900 s | 0.9997 | 1.85 | 4.7 | 0.1995 | | | | −0.086 |
| T401 (gated) | 60 s | 0.984 | 1.22 | 3.3 | 0.1880 (0.1878–0.1881) | 1.48 m² | −0.0143 | 20 s | 0.18 |
| T401 (gated) | 300 s | 0.9990 | 1.35 | 3.6 | 0.1883 | | | | 0.27 |
| T401 (gated) | 900 s | 0.9997 | 1.57 | 3.9 | 0.1879 | | | | 0.45 |
| T401 as documented (ungated) | 300 s | 0.978 | 6.29 | 22.2 | 0.1905 | | −0.0175 | | |

For scale: level changes have a standard deviation of 10–16 mm over 60 s and 89–169 mm over 900 s. The persistence model (ΔL = 0) has an RMSE of 72.7 mm for T101 at 300 s.

**Findings:**

1. **A strict mass balance is identifiable.** One shared α per tank is stable to 0.1% across folds. Fitted separately, the inflow and outflow coefficients agree:
   - T101: 0.1951 vs 0.1963;
   - T301: 0.1996 vs 0.1991;
   - T401: 0.1883 vs 0.2013.

   For T401 this diagnostic is weakly identified, because FIT401 is almost constant at 1.70 ± 0.009 m³/h, which makes the outflow term collinear with b.
2. **The balances carry real physical information.** Circularly shifted flows (≥ 3 h) or another tank's flows give R² of 0.0–0.45, against 0.98–0.9998.
3. **T401 is incomplete as documented: UF output goes to drain while MV302 is closed.**
   - MV302 closes about every 30 min (584 switches) while P302 keeps running. FIT301 then still reads about 2.2 m³/h (4,797 s in training), but that water does not reach T401.
   - Counting FIT301 as T401 inflow only while MV302 is open (code 2) cuts the 300 s residual from 6.3 to 1.35 mm, and the 99th percentile from 22 to 3.6 mm.
   - This gating needs MV302 to be observed. During a stage 3 outage it is hidden, and the T401 constraint is then skipped.
4. **Unresolved terms are small and constant:**

   | Tank | b (mm/s) | Flow equivalent (b/α) | Share of throughput |
   |---|---|---|---|
   | T101 | −0.0024 | −0.012 m³/h | < 0.5% |
   | T301 | +0.0023 | +0.011 m³/h | < 0.5% |
   | T401 | −0.0143 | −0.076 m³/h | ≈ 4.5% of FIT401 |

   The T401 term most likely reflects an unmeasured draw or a calibration offset of FIT401. It cannot be resolved from the data. It is kept as a fixed constant, not a trainable correction.
5. **Lags are short:** 5 s for T101, 10 s for T301 and 20 s for T401. Without the lag the 300 s RMSE rises to 2.4, 2.3 and 4.0 mm respectively (figure `f3`).
6. **Operating modes** (`tank_modes.csv`, figure `f5`):
   - Residual RMSE is 0.9–2.8 mm in every mode: idle, inflow only, outflow only, both, and windows that mix modes.
   - The largest mode bias is −1.9 mm (T101, inflow-only windows at 300 s), which is within one residual SD at the 900 s scale.
   - No mode had to be excluded. Windows containing valve transit (0) are not worse than the rest.
   - No backwash effect on T301 or T401 beyond the MV302 gate was detected.
7. **Recorded data do not satisfy the balance exactly:** a 1.2–2.1 mm residual is intrinsic noise. Training penalties are therefore scaled by these residual RMSEs (s_mass), and a reconstruction is not expected to reach zero.

## A3. Actuator–flow responses

From the event-aligned responses (`actuator_response.csv`, figure `f4`) and blocked CV of a first-order model with delay, τ dQ/dt + Q = Qss(u(t − d)) (`actuator_model_cv.csv`):

| Relation | State used | Events (on/off) | q_on (m³/h) | Delay d | τ | CV R² first-order | CV R² static | RMSE (m³/h) |
|---|---|---|---|---|---|---|---|---|
| MV101 → FIT101 | MV101 open | 72 / 72 | 2.55 | 0 s | 10 s | 0.991 | 0.982 | 0.109 |
| AG_transfer → FIT201 | P101 on **and** MV201 open | 73 / 74 | 2.45 | 5 s | 5 s | 0.9994 | 0.985 | 0.026 |
| P302 → FIT301 | P302 on (MV302 is irrelevant) | 146 / 147 | 2.21 | 5 s | 5 s | 0.994 | 0.959 | 0.066 |
| AG_backwash → FIT601 | P602 on (MV301 and MV303 co-switch) | 74 / 74 | 1.74 | 5 s | 5 s | 0.989 | 0.58 | 0.015 |

- **The same delay and τ were selected in all 6 folds** for every relation.
- **Transitions:** in the first 5 min after a switch, the first-order model cuts the error of the static (instantaneous) model by 37–84%, which confirms the response delay.
- **MV101 is asymmetric:** the flow rises in about 1–5 s on opening but falls in 13–17 s on closing, because of valve travel time. A single τ = 10 s is a compromise; the remaining error is in its 0.109 RMSE.
- **Co-switching groups are not separable.** P101 and MV201 switch together, as do P602, MV301 and MV303. The model uses one group state, and no separate effect of a member is claimed. P101 and MV201 sit in different stages, so a stage 1 *or* a stage 2 outage hides part of the group, and the constraint is then skipped.
- **FIT301 caveat:** after P302 stops, FIT301 sometimes shows a plateau of about 0.37 m³/h for 1–2 min before P302 restarts (figure `f4`). The first-order model does not explain it. It is included in the relation's residual scale and is a known limitation.
- **FIT601:** backwash pulses last about 31 s. The flow reaches 1.74 m³/h about 15 s after P602 switches on and decays within about 15 s after it switches off.

## Selection and frozen parameters

The rules were fixed before any training (`build_physics_config.py`).
- **Tank balance, per horizon:** CV R² ≥ 0.95, α fold range ≤ 5%, at least 0.5 above every null model, and the in/out coefficients within 10%.
- **Actuator–flow:** CV R² ≥ 0.95, not worse than the static model, and the same d and τ in every fold.

**Included:** all 9 tank-horizon balances (T101, T301 and T401 at 60, 300 and 900 s) and all 4 actuator–flow relations. The parameters, units, validity conditions and fitting period are in `physics_parameters.csv`. Residual scales (s_mass, s_act) are the held-out RMSEs of the recorded data. The parameters are buffers in `PhysicsLoss` and are never optimized.

**Not included or not assumed:**
- separate inflow and outflow coefficients;
- mode-dependent corrections;
- any constraint involving FIT502, FIT503, PIT50x or the analyzers;
- reconstruction of hidden actuator states.
