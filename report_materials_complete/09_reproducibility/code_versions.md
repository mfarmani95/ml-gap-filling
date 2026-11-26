# Code versions and provenance

**Repository:** `github.com/mfarmani95/ml-gap-filling` (private).

| Runs | Code version | Evidence |
|---|---|---|
| Phases 1–3 (round 1 v1, round 2 v2, round 3 graphs) | **not recorded per run.** Code-version logging was added on 23 Nov. These runs were trained before their code was committed: the GNN code was first committed in `68f534f`, and the round-3 run folders in `54a03a4`. | Graph hashes are recorded in each phase 3 run log and match the packaged edge lists (`verify_package.py`). Phase 1–2 runs have no hash; their graphs (S0, S1-full, S1-random-0, S2) are regenerated deterministically by the same code. `model.py` was last modified before the phase 2 runs started (file timestamps), and it is unchanged in git since its first commit. |
| Phase 5, 23 new runs | `11bf4cb`, `723f87e`, `0c78222`, `c905b15` (all clean: `dirty = false`) | `run_manifests/runs_by_code_commit.csv`; each run's `log.jsonl` → `meta.code` |
| Phase 5, reused seed 0 (`v2-on-S4`, `v2-on-S2B`) | phase 3 code; the first 200 training steps were reproduced by the phase 5 code to about 1e-5 | `run_manifests/pilots/reuse-check-*` |

**Phase 5 commits differ only in non-training files.** `git diff 11bf4cb c905b15 -- src scripts/train_gnn.py configs reports/swat/graph-*` is empty. The changes are in the queue, manifest and analysis scripts.

**Physics configuration:** `configs/physics_v1.json`, sha1 `aa8b659ab6fc8862285d245ade883e710c164bda`. It is recorded in every phase 5 run log (including the no-physics E0/E3 seeds 1–4, which load it with zero weights).

**Package build:**
- `scripts/build_report_materials.py`: copies and recomputes the results;
- `scripts/export_report_traces.py`: the reconstruction traces;
- `08_figures/plotting_scripts/make_figures.py`: the figures;
- `09_reproducibility/verify_package.py`: the checks.

The commit that added this package is reported in the push summary and in the git history.

**Checkpoints:** `run_manifests/checkpoint_manifest.csv` lists the path, size, SHA-256 and whether each is in GitHub:
- **in GitHub:** the 41 v2 and phase-5 checkpoints, under `runs/<run>/best.pt`;
- **local only:** the 10 round-1 v1 checkpoints, on the training server.

**Environment** (`dependencies/`):
- Python 3.9.25, torch 2.5.1+cu124, numpy 2.0.2, pandas 2.3.3, matplotlib 3.9.4, scipy 1.13.1;
- the full freeze is in `environment_freeze.txt`; `pyproject.toml` and `requirements-dev.lock` are copied too.

The figure script needs only numpy, pandas and matplotlib.
