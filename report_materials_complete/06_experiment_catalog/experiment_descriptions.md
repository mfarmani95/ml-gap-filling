# Experiment descriptions

These fields apply to every experiment unless stated otherwise:
- **Model:** GNN v2, online.
- **Inputs, masks and preprocessing:** identical across experiments (`../02_experimental_protocol`).
- **Training:** 40k steps, batch 16.
- **Evaluation:** v3 on the 2015 validation period (22,178 fixed cases).
- **Results:** `../07_results/master_results/run_metrics_v3.csv`, filtered by `experiment` and `seed`.

**Evidence level:** "single seed" means one training seed (seed 0). The intervals then reflect validation-time variability only.

---

## A. Graph-topology experiments (phases 1–3; single seed unless noted)

### `v2-on-S0` (also `v2-off-S0`, `v1-on/off-S0`): temporal-only baseline
- **Question:** what does a model without any cross-sensor messages achieve?
- **Why:** it is the floor for every graph comparison (proposal: the "no-graph" ablation).
- **Graph:** S0 (self only). **Physics:** none.
- **Control for:** all graph experiments.
- **Result (v3, online):** primary nRMSE 0.6004, against carry-forward 0.8064 and S2 0.3996.
- **Limitation:** single seed.

### `v2-on-S1-full` (also `-off`, `v1`): fully connected
- **Question:** can attention find useful relations without prior structure?
- **Why:** this is the "fully connected" ablation in the proposal.
- **Graph:** all 2,756 ordered pairs, one relation type (it has fewer parameters than S2).
- **Result:** 0.3311 online. Better than S2 (0.3996) but worse than S4 (0.2745).
- **Interpretation:** prior structure can beat full connectivity, but only when it contains the right edges.
- **Limitation:** single seed.

### `v2-on-S1-random-0` and `v2-on-R-S2-0`: random controls for S2
- **Question:** do S2's *specific* pairs matter, or only the number of edges?
- **Graphs:**
  - S1-random-0 rewires S2 keeping total degrees, but may connect any roles;
  - R-S2-0 keeps relation types, roles and per-relation degrees (stricter).
- **Result:** S2 beats both: 0.3996 vs 0.4270 and 0.4340. The paired intervals exclude 0.
- **Limitation:** one rewiring seed and one training seed.

### `v2-on-S2`: replicated statistical graph
- **Question:** does a data-driven graph built from training-period evidence help?
- **Graph:** S2, 44 tier A+C edges.
- **Results:**
  - 0.3996, against S0 0.6004;
  - 1.17 nRMSE on FIT601, because the backwash edges are missing.
- **Also run:** `v2-off-S2` (0.3811) and `v2-on-S2-init-off` (0.4019: initialising online from offline did not help).

### `v2-on-S2B`: expanded statistical graph (tier B added)
- **Question:** do strong but unreplicated 2015 relations help?
- **Graph:** S2B, 139 edges.
- **Result:** 0.2923 on seed 0. **Five seeds (phase 5, as E3): 0.3024 ± 0.0060.** The single seed was favourable.

### `v2-on-S4` (also `v2-off-S4`): documented physical/process/control graph
- **Question:** does documented plant knowledge beat statistical edges?
- **Graph:** S4, 48 documented edges.
- **Results:**
  - seed 0: 0.2745, the best single-seed online result;
  - **five seeds (as E0): 0.2763 ± 0.0047**;
  - offline: 0.2643.
- **Comparisons:** against S2 and against S2B. The five-seed S4 vs S2B comparison is in section B.
- **Limitations:** S4 also has more relation types (more parameters) than S2. There is no S4-specific random control.

### `v2-on-S5` (also `-off`) and `v2-on-R-S5-0`: hybrid graph and its capacity-matched control
- **Question:** does combining statistical and documented edges help? Is any gain about capacity or about connectivity?
- **Results:**
  - S5 0.2938: better than S2, worse than S4 (+0.0193, interval excludes 0);
  - R-S5-0 0.4138: same parameters as S5, much worse;
  - offline, S5 and S4 are nearly tied (0.2654 vs 0.2643).
- **Limitation:** single seed.

### `v2-on-S2bw` and `v2-on-S1-full-xbw`: backwash edge addition and removal
- **Question:** is the fully connected graph's advantage over S2 partly the FIT601 backwash relation?
- **Design:**
  - S2bw = S2 + {P602, MV301, MV303} → FIT601;
  - S1-full-xbw = S1-full minus those 8 messages.
- **Results:**
  - adding: FIT601 1.166 → 0.090, primary 0.3996 → 0.3164;
  - removing: FIT601 0.176 → 0.243, primary 0.3311 → 0.3409.
- **Interpretation:** this supports the backwash hypothesis for this seed.

### `v1-*`: first model (phase 1), superseded
- **Graphs and modes:** S0, S1-random-0, S1-full and S2, offline and online, plus offline→online transfer.
- **Evaluation:** v2 only (MAE/RMSE in `val_metrics.csv`).
- **Why it matters:** it motivated v2 (smooth predictions, losses to the baselines). Do not compare v1 numbers with v3 numbers.

---

## B. Physics-guided experiments (phase 5; five seeds, 0–4)

**Design logic:**
- Graph topology and the training objective are varied **separately**.
- Physics variants share exactly the baseline's graph (identical graph hash).
- The same seed gives identical training windows and masks across E0–E4, which enables **paired** same-seed comparisons.

### `v2-on-S4` (E0): matched baseline for physics on S4
- **Objective:** supervised only (MSE + 0.1·NLL).
- **Result:** primary nRMSE 0.2763 ± 0.0047; mass residual MAE 3.21 mm.

### `v2-on-S4+mass` (E1): mass conservation on S4
- **Question:** does a tank-balance loss improve online reconstruction beyond documented connectivity?
- **Compared with:** E0, the same graph without physics.
- **Result:** 0.2653 ± 0.0062.
  - Paired against E0: −0.0110 (−4.0%), better in 5 of 5 seeds.
  - Hierarchical sensitivity interval: [−0.018, −0.005].
  - Mass residual −8.8%.
  - Change correlation +0.020.
- **Channels:** the gain is largest on LIT401 (0.211 → 0.156).
- **Limitations:**
  - one λ value;
  - validation-only checkpoint selection;
  - the balance is still violated about 2.3× more than in the recorded data.

### `v2-on-S4+mass+act` (E2): actuator dynamics on top of mass balance
- **Question:** do first-order actuator → flow constraints add value?
- **Compared with:** E1, the incremental design. Mass is included so that the effect of actuator dynamics is isolated *given* the conservation loss.
- **Result:** 0.2688 ± 0.0075. Against E1: +0.0035, better in only 2 of 5 seeds; the interval includes 0.
- **Also worse:** robustness with actuators hidden (5 of 5 seeds), and FIT503.
- **Conclusion:** no reliable benefit.

### `v2-on-S2B` (E3) and `v2-on-S2B+mass` (E4): physics on the statistical graph
- **Question:** does mass conservation also help on a graph that does not explicitly encode the tank inflow and outflow edges?
- **Results:**
  - E3: 0.3024 ± 0.0060;
  - E4: 0.3006 ± 0.0121;
  - paired: −0.0019, 3 of 5 seeds better, interval includes 0;
  - mass residual −6.3%.
- **Conclusion:** there is no consistent accuracy benefit, even though the residual drops.

### Topology at matched physics: E0 vs E3, and E1 vs E4
- **Why:** these compare the graphs under identical objectives.
- **Results:**
  - S4 beats S2B by 8.6% without physics and by 11.7% with mass balance;
  - better in 5 of 5 seeds each.
- **This is the strongest finding in the project.**

**Cannot be concluded from phase 5:**
- effects at other λ values;
- effects on the test period;
- generalisation to other years;
- that the physics losses enforce conservation (they reduce violations, but do not remove them).
