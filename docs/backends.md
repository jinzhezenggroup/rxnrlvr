# Quantum Backends & `n2` Workstation Reference

This document records verified environment setups, backend interface contracts, numerical caveats, and environment variables for `rxnrlvr` on the compute workstation `n2` (`node2`). Keep `AGENTS.md` concise and update this file whenever backend versions or capabilities change.

## 1. Workstation (`n2` / `node2`) Overview

- **Hardware**: 4× NVIDIA RTX PRO 6000 Blackwell (`gpu:pro6000:4`), 192 CPU cores, ~500 GiB RAM.
- **Network**: Offline compute node (no outbound HTTPS). Disable auto-downloads in all QC libraries.
- **Storage & Runtime Env Vars**: All datasets, caches, checkpoints, and logs live under `/data/lhshen/rxnrlvr/` (overridable via `RXNRLVR_DATA_DIR`; legacy read-only v2 frozen splits at `/data/lhshen/xtbflow-v2/frozen/`). Never write large files to `/` or commit them to git. General runtime overrides: `RXNRLVR_DATA_DIR`, `RXNRLVR_GIT_SHA`, `RXNRLVR_T1X_NPZ`, `RXNRLVR_REFDATA_ROOT`, `RXNRLVR_BH9_FROZEN_DIR`.
- **Conda / Python Environment Split**:
  - `xtbflow`: PyTorch + `tblite` + RDKit (SFT/RLVR training, GFN2-xTB verification, CRN exploration).
  - `xtbflow-qc`: Torch-free `PySCF` + `GPU4PySCF` + `geomeTRIC` (Track A hybrid-DFT certification).
  - `/data/lhshen/envs/rxnrlvr-gqc`: Torch-free `GenerativeQC` environment (Track B hybrid-DFT).
- **Torch-Free Core Module Contract**: Core `pyproject.toml` dependencies are torch-free (`numpy`, `scipy`; `torch` is in the optional `train` extra). `rxnrlvr/__init__.py` uses lazy PEP 562 exports and `rxnrlvr.thread_env` is pure stdlib. All modules under `src/rxnrlvr/` except `src/rxnrlvr/models/` and `src/rxnrlvr/rlvr/trainer.py` must avoid unguarded top-level imports of `torch`, `rxnrlvr.models`, or `rxnrlvr.rlvr.trainer` so they import cleanly in `xtbflow-qc` and `rxnrlvr-gqc` (enforced by `scripts/check_rxnrlvr_static.py`).

## 2. Verified Backends

### `tblite` 0.7.0 (GFN2-xTB, `xtbflow` env)

- **Threading red line**: On 192-core `n2`, `tblite` and multiprocessing (`spawn`) scripts **must** pin `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` before importing numeric libraries or non-`thread_env` `rxnrlvr` modules (prefer `rxnrlvr.thread_env.pin_single_thread_blas()` and `spawn_worker_init()`), and parallelize at the molecule level via `spawn`. Single-process PySCF/GPU4PySCF DFT audit scripts (`scripts/v3_2_blind_dft_audit.py`) intentionally default to `4` threads (or inherit launcher env).
- **Open-shell & electronic temperature**:
  - Open-shell runs use `spin-polarization=1.0`.
  - Electronic temperature is passed to `tblite` in **Hartree**: `T_K * 3.1668115634556e-6` (default `300.0 K`).
  - Central finite-difference gradient qualification passed (`9.98e-8 Eh/bohr`).
- **Spin expectation `<S²>`**:
  - Computed via `save-integrals=1` (`compute_tblite_s2` in `src/rxnrlvr/oracles.py`).
  - Verified in `docs/evidence/v3_0_tblite_s2_check.json`: `H2O = 0.0`, `OH•_eq = 0.7531`, `OH•_stretched = 0.9507`, `CH3•_eq = 0.7614`.
  - Missing or unconverged `<S²>` must remain `NaN` (never silently substitute `0.0`).

### `AIMNet2` (`aimnet2_wb97m_d3`)

- **Closed-shell only**: Empirically spin-insensitive; strictly capability-gated with `supports_open_shell=False`.
- **Execution**: Subprocess runs force `CUDA_VISIBLE_DEVICES=""`.

### `GPU4PySCF` 1.8.1 / `PySCF` (Track A, `xtbflow-qc` env)

- **Standard v3/v4 audit protocol**: `ωB97X/def2-SVP`, `grid_level=2`, analytic Hessian.
- **Mandatory `grid_response=True`**:
  - `PySCFDftOracle` defaults `hessian_grid_response=True`.
  - Setting `grid_response=False` triggers a UKS `AssertionError` and a `7.36 cm⁻¹` RKS Hessian error.
  - With `grid_response=True`, FD qualification passed `4/4`, and analytic Hessian vs FD matched to `0.810 cm⁻¹` (UKS) and `1.652 cm⁻¹` (RKS).
- **Functional caveat**: `wb97x-d` is not implemented in `GPU4PySCF 1.8.1`; use `wb97x`.
- **Environment variables**: `RXNRLVR_QC_PYTHON`, `RXNRLVR_PYSCF_CACHE_DIR`.

### `GenerativeQC` 0.1.0+cu129 (Track B, `/data/lhshen/envs/rxnrlvr-gqc`)

- **Required runtime env**:
  - `LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64`
  - `GENERATIVEQC_CUDA_AUTO_FETCH=0` (offline safety)
- **Interface contract** (`src/rxnrlvr/generativeqc_oracle.py`):
  - Coordinates in **Bohr**; `multiplicity = uhf + 1`; `properties=("energy", "forces")`.
  - `s2_expectation` returns `None` for open-shell systems.
  - Configurable via `RXNRLVR_GQC_*` env vars (`RXNRLVR_GQC_METHOD`, `RXNRLVR_GQC_RKS_METHOD`, `RXNRLVR_GQC_UKS_METHOD`, `RXNRLVR_GQC_BASIS`, `RXNRLVR_GQC_DEVICE`, `RXNRLVR_GQC_SECOND_ORDER_DEVICE`, `RXNRLVR_GQC_PRECISION`, `RXNRLVR_GQC_PYTHON`, `RXNRLVR_GQC_CACHE_DIR`, `RXNRLVR_GQC_ARTIFACT_CACHE_DIR`, and `RXNRLVR_GQC_*_BUDGET_BYTES`).
- **Verified v3 method & stability**:
  - `PBE0-D3(BJ)/def2-SVP` FP64 CUDA AOT: RKS/UKS E/F FD passed `4/4` (`warm ≈ 0.48s` small / `3.98s` 11-atom); completed 3,199 uncached FP64 calls in v3.2 with 0 runtime failures.
  - Native C++ CPU analytic Hessian matches FD to `0.040 / 0.022 cm⁻¹` on `OH• / H2O`.
  - On `BH9_01_1TS` pilot (`docs/evidence/v3_0_cross_engine_concordance.json`), agreed with Track A to `TS RMSD = 0.0062 Å`, `|ΔE_rxn| = 0.258 kcal/mol`.
- **Precompiled `0.1.0+cu129` wheel capability limits**:
  1. `wb97x-uks` lacks a packaged CUDA stationary profile.
  2. `wb97m-v` CPU Hessian runs a single-threaded pure-Python VV10 double loop (`10^8–10^9` tiles for `N = 11–15`; infeasible).
  3. `pbe0-d3(bj)` native CPU Hessian is single-core (`>1193s` for 11 atoms; no OpenMP threading env var).
  4. CUDA analytic Hessian requires building from source with `-DGENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON` (default `OFF`); the wheel ships `supported_second_order=[]`, so requesting pure CUDA analytic Hessian fails fast (`0` calls).
- **Curvature certification lesson (v3.2)**: Using truncated Lanczos (`m=10`) with GenerativeQC in v3.2 caused Cauchy interlacing to inflate soft second imaginary modes by `+200` to `+400 cm⁻¹` (`κ = 0.160` vs Track A analytic Hessian). Strict index-1 certification must use a full/analytic Hessian rather than truncated Lanczos alone.

### `geomeTRIC` (`geometric_tric` OptTS & Endpoint Relaxation)

- Implemented in `src/rxnrlvr/crn/geometric_opt.py` (`geometric_tric_optimize_saddle`, `relax_minimum_geometric_tric`) and called from `src/rxnrlvr/crn/certify.py` (`optimizer="geometric_tric"` and opt-in TRIC endpoint relaxation after SD descent).
- Fails closed with `RuntimeError` if `geometric` is not installed (zero silent fallback to Cartesian P-RFO).
- Solved the v3.2 P-RFO non-convergence bottleneck (`47/64` non-converged in v3.2 → `39/40` converged in v4.2 `v4_blind`).

### Reserved Uninstalled Backend Slots

- `build_oracle()` (`src/rxnrlvr/oracles.py`) retains stub slots for `sc_rxn_xtb` / `sc_rxn_xtb_cc` (`RXNRLVR_RXNSQM_SRC`, `RXNRLVR_XTBLOOM_LIB`, `RXNRLVR_SC_CKPT`) and `gqc_rxn_3c` (`RXNRLVR_GQC_RXN_SRC`, `RXNRLVR_QC_PYTHON`); none are currently installed on `n2`.

## 3. Protocol & Hash Compatibility Notes

- **`canonical_channel_key` v4 `joint=` hash upgrade**: To fix PR `#15` P0-4 (non-equivalent site merging, e.g., n-pentane terminal vs internal C–C cleavage), `rxnrlvr.geometry.canonical_channel_key` hashes the joint `(G_R, G_P)` certificate modulo `Aut(G_R)` (`joint=...`). These keys are **not string-compatible** with historical v3/v4 archived `chan_*` digests in `docs/evidence/v3_*` and `docs/evidence/v4_*`. Post-hoc `v5` diagnostic scripts (`#17`, `#14`) must recompute keys from raw geometries/adjacencies rather than joining against archived `chan_*` strings.
