# rxnrlvr

**Single-Ended Zero-Label Quantum-Verifiable Reinforcement Learning (RLVR), Multi-Channel Physics-Search Self-Play, and Non-Statistical Reaction Dynamics.**

`rxnrlvr` is a standalone codebase for discovering out-of-distribution transition states, open-world multi-step reaction networks, and post-transition-state dynamical bifurcations from **reactant-only inputs** (zero target products `P`, zero OOD `TS` labels).

## Package Architecture

- `rxnrlvr.geometry`: Exact CODATA unit conversions, Kabsch alignment, Pyykkö covalent graphs, canonical channel keys, Kekulé open-shell bond-electron (BE) matrix encoding (`compute_kekule_be_matrix`), conserved BE priors/seeds, and mass-weighted Eckart internal vibrational mode projections (`[v-]`).
- `rxnrlvr.thread_env`: Pure-stdlib OpenMP/BLAS thread-pinning (`pin_single_thread_blas` / `pin_thread_env`) and `spawn` worker bootstrap (`spawn_worker_init`), importable without triggering `numpy`/`scipy`/`torch` (PEP 562 lazy `rxnrlvr.__init__`).
- `rxnrlvr.io_utils`: Torch-free shared I/O and provenance utilities (`safe_git_sha`, `default_data_dir`, SHA-256 hashing, atomic JSON writes with optional `.sha256` sidecars, and blind-key path/payload guards).
- `rxnrlvr.oracles`: Capability-gated `QuantumOracle` adapters (`TbliteGFN2Oracle`, closed-shell-gated `AIMNet2Oracle`, `PySCFDftOracle` for GPU4PySCF/PySCF, `CapabilityRoutedOracle`, track-locked `OracleDiskCache`, and analytical `HarmonicSaddleMockOracle`).
- `rxnrlvr.generativeqc_oracle`: Torch-free Track B hybrid-DFT adapter (`GenerativeQCOracle`) for isolated `generativeqc` environments with strict unit/multiplicity conversion and zero cross-engine fallback.
- `rxnrlvr.data`: Explicit-state (`charge`, `uhf`) `ReactionRecord`, strict single-ended zero-leakage firewall, zero-overlap split auditing, manifest split-role validation, `Transition1x` / `BH9` / `RDB7` / `CYCLO70` loaders, and float64 NPZ serialization.
- `rxnrlvr.models`: Size-consistent $O(3)$-equivariant electronic-state-conditioned conserved event-geometry flow (`ConservedSaddleFlow`) with exact ODE–SDE conversion, sign-invariant `[v-]` mode supervision, and DiffusionNFT loss.
- `rxnrlvr.verifier`: Product-free BE-seeded matrix-free Lanczos & full-FD saddle verifier (`saddle`: `MatrixFreeSaddleVerifier`, short-range GAD search, conformation-invariant covalent-graph **`bidirectional_endpoint_connectivity`** (`one_R` / `both_R` / `no_R`), and channel-diversity reward shaping) plus spawn-safe multiprocessing worker helpers (`rxnrlvr.verifier.pool`).
- `rxnrlvr.rlvr`: Modular RLVR stack split into torch-free arm/config presets (`arms`), reward/advantage shaping (`rewards`), physics-search elite replay buffer (`buffer`), spawn-safe oracle evaluation (`eval`), parent-grouped bootstrap/paired stats (`metrics`), and the SFT/Flow-GRPO/DiffusionNFT trainer (`trainer`: `SingleEndedRLVRTrainer`).
- `rxnrlvr.crn`: Modular open-world multi-step CRN stack split into unified step/certification schemas (`schema`), fail-closed `geomeTRIC` TRIC optimization (`geometric_opt`), root-reachable strict subgraph & common-reference Eyring branching (`routes`), non-circular black-box DFT certification (`certify`: `certify_step_full_dft` with `prfo_v4`, `geometric_tric`, analytic/full Hessian curvature gates, and `bidirectional_endpoint_connectivity`), and network exploration (`explorer`: `OpenCRNExplorer`).
- `rxnrlvr.qct`: Conservative NVE quasi-classical trajectory (QCT) ensemble engine and P-RFO saddle optimization utilities.

## Repository Layout

```text
src/rxnrlvr/        Core library (all modules except models/ and rlvr/trainer.py are torch-free)
scripts/            Active v4 pipelines, v3_2_blind_dft_audit.py, review_v4_results.py, check_rxnrlvr_static.py
scripts/archive/    Archived legacy experiment pipelines (v2/ and superseded v3/ scripts, incl. rxnrlvr_review.py)
tests/              Unit, invariant, static-contract, and end-to-end pipeline tests
manifests/          Immutable SHA-256 dataset split & zero-overlap audit manifests
docs/               Backend/environment reference (backends.md) and archived evidence JSONs (evidence/)
```

## Quickstart & Verification

```bash
# Unified local CPU development environment (.venv)
python3 -m venv .venv
# Optional: install CPU-only PyTorch on Linux (omit --index-url for default CUDA wheel)
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev,train]"

# Optional local chemistry / geometry extras (tblite is typically conda-forge on n2)
.venv/bin/pip install rdkit geometric

# Torch-free QC environments (xtbflow-qc / rxnrlvr-gqc; core dependencies are torch-free)
pip install --no-deps -e .          # offline n2 conda environments
# pip install -e ".[qc]"            # networked pure-QC install

# Zero-dependency local preflight (stdlib-only, Python 3.10+; run before shipping to n2)
python3 scripts/check_rxnrlvr_static.py

# Run test suite using the unified local .venv (pyproject.toml sets pythonpath = ["src"])
.venv/bin/pytest                    # default fast suite (excludes @pytest.mark.archive)
.venv/bin/pytest -m archive         # archived v3 script CLI regression tests
.venv/bin/pytest tests/test_rlvr_invariants.py tests/test_v3_saddle_and_mode.py
```

## Documentation & Provenance

- **Agent & scientific norms**: [`AGENTS.md`](AGENTS.md)
- **Quantum backends, `n2` threading/storage & environments**: [`docs/backends.md`](docs/backends.md)
- **Archived gate evidence & frozen split manifests**: [`docs/evidence/README.md`](docs/evidence/README.md), [`manifests/`](manifests/)
