# GNN architecture

This describes the code as implemented. The authoritative copy is `model_configurations/model.py`, from `src/swat_gapfill/gnn/model.py`.

**Diagram:** [`../08_figures/main_figures/M02_gnn_v2_architecture.png`](../08_figures/main_figures/M02_gnn_v2_architecture.png).

## GNN v2 (`GapImputerV2`): used in phases 2, 3 and 5

**Input.** A tensor of shape (B, T = 1800 s, N = 53 nodes, 5 features), plus actuator states:

| Feature | Content |
|---|---|
| 1 | value (0 if hidden) |
| 2 | visible flag |
| 3 | log time since last visible |
| 4 | log time until next visible (offline only, else 0) |
| 5 | **anchor**: carry-forward online, linear interpolation offline, computed from visible values only |

Actuator states enter through a 4-dimensional embedding with 4 codes: transit, off, on, and missing. Each node and second therefore has 9 numbers.

1. **Patch context path.**
   - 10 s patches give 180 per window; each patch is linearly embedded (90 → 64).
   - Learned node and patch-time embeddings are added.
   - **3 blocks**, each with:
     - multi-head temporal self-attention over the node's patches (4 heads; a causal mask online);
     - relation-aware graph attention across nodes, within each patch;
     - a feed-forward layer (64 → 256 → 64, GELU).

     All three are pre-norm residual layers with dropout 0.1.
   - **Online:** the context is shifted by one patch, so the patch that contains second t uses only complete earlier patches. It is then repeated to the 1 s grid.
2. **Per-second refinement path.**
   - A per-second embedding of the inputs is added to the context and node embeddings.
   - A **depthwise temporal convolution** follows (kernel 11 s; left-padded online, so causal; centred offline).
   - Then **one per-second graph-attention + FFN layer**, so a hidden sensor can follow its neighbours second by second.
3. **Output head.**
   - It is a linear layer to 2 outputs per node and second: a correction μ_c and a log-variance (clamped to [−10, 6]).
   - **Prediction = anchor + μ_c.** The head starts at zero, so an untrained v2 reproduces carry-forward or interpolation exactly (a test checks this).
   - σ = exp(½·log-variance) gives the 90% interval mean ± 1.645σ.

**Relation-aware graph attention.** Each relation (including reverse relations and self) has its own key and value matrices (64 × 64). The query is shared. There is one softmax over all incoming messages of a receiver. A sparse implementation is used for typical graphs and a dense one for S1-full; a test shows they agree.

**Causality (online).** These tests pass:
- `test_v2_online_strictly_causal`: perturbing inputs after second t leaves the outputs at seconds ≤ t unchanged;
- `test_online_anchor_is_carry_forward…`.

**Loss** (`imputation_loss`):
- **Supervised term:** MSE + 0.1·Gaussian NLL, where the NLL uses the detached mean so the variance head does not distort the point fit. It covers only hidden entries of scored sensors.
- **Physics terms:** added in phase 5; see `../05_physics_formulations/`.

**Parameters:**

| Graph(s) | Parameters |
|---|---|
| S0 | 272,210 |
| S1-full | 304,978 |
| S2 | 534,354 |
| S2B / S4 / S2bw | 599,890 |
| S5 | 796,498 |

The count rises with the number of relation types; physics losses add no parameters.

## GNN v1 (phase 1): superseded

- **Offline (`SpatioTemporalImputer`):** the same patch blocks, with a head that predicts all 10 seconds of a patch at once.
- **Online (`CausalImputer`):** a shifted patch context plus a thin per-second causal path.
- **No anchor.**

Its predictions were too smooth inside patches, and it was worse than carry-forward or interpolation on the drifting stage 5 sensors and the analyzers. v2 fixed both: per-second refinement and the anchor + correction. v1 results exist only under evaluation v2.

## What the model does NOT do

- It does not reconstruct actuator states (there is no actuator output or loss).
- It does not abstain.
- It has no hard physical constraints.
- It does not use the test period.
