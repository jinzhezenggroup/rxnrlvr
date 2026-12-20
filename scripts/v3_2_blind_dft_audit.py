#!/usr/bin/env python3
"""Issue #12 (Gate V3-G2): Blinded single-track hybrid-DFT audit pipeline.

Executes Track A (``--track gpu4pyscf``, ``wB97X/def2-SVP`` analytic Hessian) OR
Track B (``--track generativeqc``, ``PBE0-D3(BJ)/def2-SVP`` pure-CUDA warm-started
Lanczos) completely independently on the frozen anonymized candidate queue
``v3_1_blind_dft_queue_anon.json``.

Hard isolation guarantees:
  - Strictly torch-free (safe in both ``xtbflow-qc`` and ``rxnrlvr-gqc``).
  - NEVER imports, opens, or accepts ``v3_1_arm_mapping_key.json`` (refuses any queue
    file whose name or payload contains arm-mapping keys such as ``uuid_to_members``).
  - Separate track-locked disk cache, independent fail-closed call and GPU-hour caps,
    and zero cross-engine fallback (``assert_single_engine_no_cross_fallback``).
  - Crash-safe incremental per-candidate JSONL checkpointing with strict fingerprint
    matching on ``--resume``, deterministic multi-GPU sharding (``--shard-idx`` /
    ``--num-shards``), and clean ``--merge-shards``.
  - Strict Issue #12 three-stationary-point thresholds (``ts_grad_rms <= 1.0 mEh``,
    ``ts_grad_max <= 2.5 mEh``, ``nu1 < -50 cm^-1``, ``nu2 > 0 cm^-1``,
    ``r_grad_rms <= 1.5 mEh``, ``p_grad_rms <= 1.5 mEh``, ``r_min_nu1 > 0 cm^-1``,
    ``p_min_nu1 > 0 cm^-1``, ``one_R``, connects discovered R & P, ``dE_fwd > 0``,
    ``dE_rev > 0``).
  - Strict RFC-8259 JSON (``allow_nan=False``) with real JSON booleans and sidecar
    ``.sha256`` lockfile.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import re
import socket
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.crn.certify import (
    _geometric_tric_optimize_saddle,
    _oracle_accounting_snapshot,
    _oracle_provenance,
    _prfo_optimize_saddle_pluggable,
    assert_single_engine_no_cross_fallback,
    bidirectional_endpoint_connectivity,
    compute_hessian_mw_for_oracle,
    is_full_space_curvature,
)
from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    canonical_channel_key,
    canonical_graph_key,
    canonicalize_mode_sign,
    covalent_adjacency,
    mw_mode_to_cart,
)
from rxnrlvr.io_utils import (
    assert_no_blind_key_fields,
    assert_not_mapping_key_path,
    atomic_write_json as _io_atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_bytes,
    sha256_file,
)
from rxnrlvr.oracles import MoleculeInput, OracleBudgetExceededError, QuantumOracle
from rxnrlvr.qct.dynamics import atomic_masses_au, project_tr_rot_basis

ANON_VERDICTS_SCHEMA = "rxnrlvr-v3-2-anon-verdicts/v1"
SHARD_META_TYPE = "meta"
SHARD_VERDICT_TYPE = "verdict"

# Track defaults & user-approved Option A #12 caps
_DATA_DIR = default_data_dir()
TRACK_DEFAULTS: dict[str, dict[str, Any]] = {
    "gpu4pyscf": {
        "xc": "wb97x",
        "basis": "def2-svp",
        "grid_level": 2,
        "grid_response": True,
        "hessian_method": "analytic",
        "lanczos_m": 10,
        "max_calls": 3200,
        "max_gpu_hours": 18.0,
        "cache_dir": str(_DATA_DIR / "runs" / "v3_2_gpu4pyscf" / "cache_gpu4pyscf"),
        "out_json": str(_DATA_DIR / "runs" / "v3_2_gpu4pyscf" / "v3_2_anon_verdicts_gpu4pyscf.json"),
    },
    "generativeqc": {
        "gqc_method": "pbe0-d3(bj)",
        "basis": "def2-svp",
        "device": "cuda",
        "hessian_method": "lanczos",
        "lanczos_m": 10,
        "max_calls": 7500,
        "max_gpu_hours": 10.0,
        "cache_dir": str(_DATA_DIR / "runs" / "v3_2_generativeqc" / "cache_generativeqc"),
        "out_json": str(_DATA_DIR / "runs" / "v3_2_generativeqc" / "v3_2_anon_verdicts_generativeqc.json"),
    },
}

# Strict #12 thresholds (L269-270)
STRICT_TS_GRAD_RMS_EH_BOHR = 1.0e-3
STRICT_TS_GRAD_MAX_EH_BOHR = 2.5e-3
STRICT_TS_NU1_MAX_CM1 = -50.0
STRICT_TS_NU2_MIN_CM1 = 0.0
STRICT_ENDPOINT_GRAD_RMS_MEH = 1.5
STRICT_MIN_IMAG_TOL_CM1 = 0.0

BLIND_QUEUE_SCHEMA = "blind-quantum-audit-queue/v1"
FORBIDDEN_QUEUE_NAME_TOKENS: tuple[str, ...] = ("mapping_key", "arm_mapping")
FORBIDDEN_QUEUE_TOP_KEYS: frozenset[str] = frozenset(
    {
        "uuid_to_members",
        "observed_arms",
        "arm_raw_counts",
        "arm_unique_cluster_counts",
        "anon_queue_sha256",
        "mapping_key_path",
        "mapping_key_sha256",
        "sealed",
    }
)
FORBIDDEN_CANDIDATE_KEYS: frozenset[str] = frozenset(
    {
        "arm",
        "arms",
        "members",
        "uuid_to_members",
        "checkpoint",
        "checkpoint_path",
        "checkpoint_sha256",
    }
)
FORBIDDEN_CANDIDATE_KEY_RE = re.compile(
    r"(?:^|_)(?:arm|arms|ckpt|checkpoint|checkpoints|method|model|policy|provenance|seed|members|mapping)(?:$|_)"
)
FORBIDDEN_CANDIDATE_SUBSTRINGS: tuple[str, ...] = (
    "source_",
    "discovered_by",
    "k_index",
    "k_idx",
    "sample_idx",
    "parent_rank",
    "uuid_to_members",
)


# ---------------------------------------------------------------------------
# Basic I/O, hashing, and strict JSON helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha(repo_root: Path) -> str:
    return safe_git_sha(repo_root)


def file_sha256(path: Path) -> str:
    return sha256_file(path)


def json_sanitize(obj: Any) -> Any:
    """Recursively convert NaN/Inf and NumPy scalars into strict RFC-8259 JSON values."""
    return sanitize_json_obj(obj)


def atomic_write_json(path: Path, payload: Any, *, write_sha256: bool = False) -> str:
    """Write strict RFC-8259 JSON atomically and return its SHA-256 hex digest."""
    return _io_atomic_write_json(path, payload, write_sha256=write_sha256)


def write_sha256_sidecar(target_path: Path, digest: str) -> Path:
    sidecar = Path(f"{target_path}.sha256")
    tmp = sidecar.with_name(f".{sidecar.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    line = f"{digest}  {target_path.name}\n".encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, sidecar)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return sidecar


def _safe_float_for_sort(val: Any, default: float = float("inf")) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Blind queue loading & validation (strict anti-leak guard)
# ---------------------------------------------------------------------------


def _rdkit_available() -> bool:
    try:
        import rdkit  # noqa: F401

        return True
    except Exception:
        return False


def _is_forbidden_candidate_key(key: str) -> bool:
    low = str(key).lower()
    if low in FORBIDDEN_CANDIDATE_KEYS:
        return True
    if FORBIDDEN_CANDIDATE_KEY_RE.search(low) is not None:
        return True
    return any(sub in low for sub in FORBIDDEN_CANDIDATE_SUBSTRINGS)


def load_and_validate_blind_queue(queue_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Load ``v3_1_blind_dft_queue_anon.json`` and refuse any arm-mapping file/fields."""
    assert_not_mapping_key_path(Path(queue_path.name), context="v3_2_blind_dft_audit")
    try:
        resolved_name = queue_path.resolve().name
        if resolved_name != queue_path.name:
            assert_not_mapping_key_path(Path(resolved_name), context="v3_2_blind_dft_audit")
    except OSError:
        pass
    if not queue_path.is_file():
        raise FileNotFoundError(f"Blind queue JSON not found: {queue_path}")

    raw_bytes = queue_path.read_bytes()
    queue_sha = sha256_bytes(raw_bytes)
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Blind queue JSON must be an object, got {type(data).__name__}")

    schema_val = data.get("schema")
    if schema_val != BLIND_QUEUE_SCHEMA:
        raise ValueError(
            f"Refusing unexpected queue schema {schema_val!r} in {queue_path} "
            f"(expected {BLIND_QUEUE_SCHEMA!r})."
        )

    bad_top = sorted(FORBIDDEN_QUEUE_TOP_KEYS.intersection(data.keys()))
    if bad_top:
        raise ValueError(
            f"Refusing queue {queue_path} containing forbidden arm-mapping top-level keys: {bad_top}"
        )
    assert_no_blind_key_fields(data, context=str(queue_path))

    cands = data.get("candidates")
    if not isinstance(cands, list):
        raise ValueError(f"Blind queue {queue_path} must contain a 'candidates' list")

    seen_uuids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, c in enumerate(cands):
        if not isinstance(c, dict):
            raise ValueError(f"Candidate at index {idx} is not an object")
        bad_c = sorted(str(k) for k in c.keys() if _is_forbidden_candidate_key(str(k)))
        if bad_c:
            raise ValueError(
                f"Refusing candidate[{idx}] containing forbidden arm-identifying keys: {bad_c}"
            )
        uuid_val = c.get("candidate_uuid")
        if not isinstance(uuid_val, str) or not uuid_val.strip():
            raise ValueError(f"Candidate[{idx}] missing non-empty 'candidate_uuid'")
        if uuid_val in seen_uuids:
            raise ValueError(f"Duplicate candidate_uuid {uuid_val!r} in {queue_path}")
        seen_uuids.add(uuid_val)

        charge = c.get("charge")
        uhf = c.get("uhf")
        if not isinstance(charge, (int, float)) or isinstance(charge, bool) or not math.isfinite(float(charge)):
            raise ValueError(f"Candidate {uuid_val} missing explicit finite numeric 'charge' (got {charge!r})")
        if not isinstance(uhf, int) or isinstance(uhf, bool) or uhf < 0:
            raise ValueError(f"Candidate {uuid_val} missing explicit non-negative integer 'uhf' (got {uhf!r})")
        for req in ("atomic_numbers", "r_coords_ang", "ts_coords_ang"):
            if c.get(req) is None:
                raise ValueError(f"Candidate {uuid_val} missing required field {req!r}")
        validated.append(c)

    return data, validated, queue_sha


def order_candidates(candidates: list[dict[str, Any]], *, priority_order: bool = True) -> list[dict[str, Any]]:
    """Return candidates in deterministic engine-agnostic order (never using arm labels)."""
    if not priority_order:
        return list(candidates)

    def _key(c: dict[str, Any]) -> tuple[int, float, str]:
        k_raw = c.get("k_min_first_seen")
        k_val = int(k_raw) if (k_raw is not None and not isinstance(k_raw, bool)) else 10**9
        bar = _safe_float_for_sort(c.get("gfn2_barrier_fwd_kcal"), float("inf"))
        return (k_val, bar, str(c["candidate_uuid"]))

    return sorted(candidates, key=_key)


def select_shard(
    candidates: list[dict[str, Any]],
    *,
    shard_idx: int,
    num_shards: int,
) -> list[tuple[int, dict[str, Any]]]:
    """Return ``(global_priority_rank, candidate)`` pairs assigned to ``shard_idx``."""
    if num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"--shard-idx must satisfy 0 <= shard_idx < {num_shards}, got {shard_idx}")
    return [(rank, c) for rank, c in enumerate(candidates) if (rank % num_shards) == shard_idx]


# ---------------------------------------------------------------------------
# Mode seeding & canonical mode helpers
# ---------------------------------------------------------------------------


def load_seed_modes_npz(path: Path | None) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"--seed-modes-npz not found: {path}")
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as sm:
        for k in sm.files:
            out[str(k)] = np.asarray(sm[k], dtype=np.float64)
    return out


def _coerce_mode_columns(raw: Any, n_atoms: int) -> list[np.ndarray]:
    if raw is None:
        return []
    arr = np.asarray(raw, dtype=np.float64)
    dim = 3 * n_atoms
    cols: list[np.ndarray] = []
    if arr.ndim == 1 and arr.size == dim:
        cols.append(arr.reshape(dim))
    elif arr.ndim == 2 and arr.shape == (n_atoms, 3):
        cols.append(arr.reshape(dim))
    elif arr.ndim == 2 and arr.shape[0] == dim:
        for j in range(arr.shape[1]):
            cols.append(arr[:, j].reshape(dim))
    elif arr.ndim == 2 and arr.shape[1] == dim:
        for j in range(arr.shape[0]):
            cols.append(arr[j, :].reshape(dim))
    elif arr.ndim == 3 and arr.shape[1:] == (n_atoms, 3):
        for j in range(arr.shape[0]):
            cols.append(arr[j].reshape(dim))
    valid: list[np.ndarray] = []
    for c in cols:
        if np.all(np.isfinite(c)):
            nrm = float(np.linalg.norm(c))
            if nrm > 1.0e-12:
                valid.append(c / nrm)
    return valid


def build_seed_vecs_mw(
    cand: dict[str, Any],
    seed_modes_map: dict[str, np.ndarray],
    n_atoms: int,
) -> np.ndarray | None:
    """Assemble ``(3N, k)`` MW Krylov seed columns from ``v1_mw_unit`` + ``--seed-modes-npz``."""
    cols: list[np.ndarray] = []
    cols.extend(_coerce_mode_columns(cand.get("v1_mw_unit"), n_atoms))
    uuid_val = str(cand["candidate_uuid"])
    rid = str(cand.get("reactant_id", ""))
    if uuid_val in seed_modes_map:
        cols.extend(_coerce_mode_columns(seed_modes_map[uuid_val], n_atoms))
    elif rid and rid in seed_modes_map:
        cols.extend(_coerce_mode_columns(seed_modes_map[rid], n_atoms))
    if not cols:
        return None
    return np.stack(cols, axis=1)


def _canonicalize_mode_sign(vec_3n: np.ndarray, n_atoms: int) -> list[list[float]] | None:
    arr = np.asarray(vec_3n, dtype=np.float64).reshape(-1)
    if arr.size != 3 * n_atoms or not np.all(np.isfinite(arr)):
        return None
    nrm = float(np.linalg.norm(arr))
    if nrm <= 1.0e-12:
        return None
    signed = canonicalize_mode_sign((arr / nrm).reshape(n_atoms, 3))
    return signed.tolist()


def _expected_product_key(
    cand: dict[str, Any],
    z: np.ndarray,
    charge: float,
    uhf: int,
) -> tuple[str | None, str]:
    """Derive expected discovered product graph key from ``b_p_discovered`` (or ``p_coords_ang``)."""
    n = len(z)
    b_p_raw = cand.get("b_p_discovered")
    if b_p_raw is not None:
        bp = np.asarray(b_p_raw, dtype=np.float64)
        if bp.shape == (n, n) and np.all(np.isfinite(bp)):
            adj_p = (0.5 * (bp + bp.T) > 0.5).astype(np.int8)
            np.fill_diagonal(adj_p, 0)
            key_p, _ = canonical_graph_key(z, adj_p, charge=charge, uhf=uhf)
            return key_p, "b_p_discovered"
    p_raw = cand.get("p_coords_ang")
    if p_raw is not None:
        p_arr = np.asarray(p_raw, dtype=np.float64)
        if p_arr.shape == (n, 3) and np.all(np.isfinite(p_arr)):
            key_p, _ = canonical_graph_key(z, covalent_adjacency(z, p_arr), charge=charge, uhf=uhf)
            return key_p, "p_coords_ang"
    if isinstance(cand.get("canonical_channel_key"), str) and cand["canonical_channel_key"].strip():
        return None, "canonical_channel_key_fallback"
    return None, "missing"


# ---------------------------------------------------------------------------
# Single-candidate strict #12 DFT audit
# ---------------------------------------------------------------------------


def _make_accounting_deltas(oracle: QuantumOracle, acc0: dict[str, Any]) -> dict[str, Any]:
    acc1 = _oracle_accounting_snapshot(oracle)
    get0 = getattr(oracle, "get_accounting", None)
    raw1 = dict(get0()) if callable(get0) else {}
    gpu0 = float(acc0.get("_total_gpu_sec", 0.0))
    gpu1 = float(raw1.get("total_gpu_sec", acc1["hessian_gpu_sec"] + acc1["hvp_gpu_sec"]))
    return {
        "n_hessian_calls": int(round(acc1["n_hessian_calls"] - acc0["n_hessian_calls"])),
        "n_hvp_calls": int(round(acc1["n_hvp_calls"] - acc0["n_hvp_calls"])),
        "hessian_gpu_sec": round(float(acc1["hessian_gpu_sec"] - acc0["hessian_gpu_sec"]), 6),
        "hvp_gpu_sec": round(float(acc1["hvp_gpu_sec"] - acc0["hvp_gpu_sec"]), 6),
        "cache_hits": int(round(acc1["n_cache_hits"] - acc0["n_cache_hits"])),
        "uncached_calls": int(round(acc1["total_calls"] - acc0["total_calls"])),
        "gpu_sec": round(max(0.0, gpu1 - gpu0), 6),
    }


def _snapshot_with_gpu(oracle: QuantumOracle) -> dict[str, Any]:
    snap = dict(_oracle_accounting_snapshot(oracle))
    getter = getattr(oracle, "get_accounting", None)
    raw = dict(getter()) if callable(getter) else {}
    snap["_total_gpu_sec"] = float(raw.get("total_gpu_sec", snap["hessian_gpu_sec"] + snap["hvp_gpu_sec"]))
    return snap


def make_skipped_budget_verdict(
    cand: dict[str, Any],
    *,
    priority_rank: int,
    shard_idx: int,
    track: str,
    engine_name: str,
    engine_method: str,
    reason: str = "budget_exhausted",
    n_seed_modes_used: int = 0,
    optimizer: str = "prfo",
    endpoint_optimizer: str = "lbfgs",
) -> dict[str, Any]:
    z = [int(v) for v in cand["atomic_numbers"]]
    uhf = int(cand["uhf"])
    return {
        "candidate_uuid": str(cand["candidate_uuid"]),
        "reactant_id": str(cand.get("reactant_id", "")),
        "atomic_numbers": z,
        "n_atoms": len(z),
        "charge": float(cand["charge"]),
        "uhf": uhf,
        "multiplicity": uhf + 1,
        "k_min_first_seen": cand.get("k_min_first_seen"),
        "gfn2_barrier_fwd_kcal": cand.get("gfn2_barrier_fwd_kcal"),
        "discovered_channel_key": cand.get("canonical_channel_key"),
        "priority_rank": int(priority_rank),
        "shard_idx": int(shard_idx),
        "passed_full_certification": False,
        "rerouted_certified": False,
        "failure_reason": str(reason),
        "budget_exhausted": True,
        "optts_converged": False,
        "ts_is_index1": False,
        "curvature_unconfirmed": False,
        "ts_nu1_cm1": None,
        "ts_nu2_cm1": None,
        "ts_n_imag": 0,
        "ts_grad_rms_meh": None,
        "ts_grad_max_meh": None,
        "ts_energy_eh": None,
        "ts_spin_contamination": None,
        "connectivity_method": "bidirectional_endpoint_connectivity",
        "bidirectional_endpoint_connectivity_label": str(reason),
        "irc_label": str(reason),
        "irc_connects_discovered_r": False,
        "irc_connects_discovered_p": False,
        "endpoint_a_key": "",
        "endpoint_b_key": "",
        "expected_r_key": "",
        "expected_p_key": None,
        "expected_p_source": "",
        "dft_channel_key": None,
        "dft_channel_display": None,
        "dft_channel_matches_discovered": False,
        "r_dft_energy_eh": None,
        "p_dft_energy_eh": None,
        "r_grad_rms_meh": None,
        "p_grad_rms_meh": None,
        "r_grad_converged": False,
        "p_grad_converged": False,
        "r_min_nu1_cm1": None,
        "p_min_nu1_cm1": None,
        "r_is_minimum": False,
        "p_is_minimum": False,
        "dft_barrier_fwd_kcal": None,
        "dft_barrier_rev_kcal": None,
        "dft_reaction_energy_kcal": None,
        "ts_coords_ang": cand["ts_coords_ang"],
        "r_coords_dft_ang": cand["r_coords_ang"],
        "p_coords_dft_ang": None,
        "ts_v1_mw_unit": None,
        "hessian_method_ts": "",
        "hessian_method_r": "",
        "hessian_method_p": "",
        "dft_calls_total": 0,
        "dft_calls_uncached": 0,
        "dft_calls_incl_cache_hits": 0,
        "dft_calls_optts_hess": 0,
        "dft_calls_connectivity_minima": 0,
        "hessian_calls": 0,
        "hvp_calls": 0,
        "cache_hits": 0,
        "gpu_sec": 0.0,
        "wall_sec": 0.0,
        "n_seed_modes_used": int(n_seed_modes_used),
        "engine_track": str(track),
        "engine_name": str(engine_name),
        "engine_method": str(engine_method),
        "optimizer": str(optimizer).lower().strip(),
        "endpoint_optimizer": str(endpoint_optimizer).lower().strip(),
        "finished_utc": utc_now_iso(),
    }


def audit_single_candidate(
    oracle: QuantumOracle,
    cand: dict[str, Any],
    *,
    expected_track: str,
    priority_rank: int,
    shard_idx: int,
    hessian_method: str,
    lanczos_m: int = 10,
    seed_modes_map: dict[str, np.ndarray] | None = None,
    max_prfo_steps: int = 35,
    connectivity_steps: int = 48,
    trust_bohr_init: float = 0.08,
    recompute_hessian_every: int = 18,
    eps_bohr: float = 2.0e-3,
    grid_response: bool | None = None,
    use_analytic_hvp: bool = True,
    ts_nu2_min_cm1: float = STRICT_TS_NU2_MIN_CM1,
    min_imag_tol_cm1: float = STRICT_MIN_IMAG_TOL_CM1,
    max_endpoint_grad_rms_meh: float = STRICT_ENDPOINT_GRAD_RMS_MEH,
    optimizer: str = "prfo",
    final_hessian_on_fail: bool = True,
    certify_rerouted_endpoints: bool = False,
    seed_target_mode: bool = False,
    endpoint_optimizer: str = "lbfgs",
) -> dict[str, Any]:
    """Run strict Issue #12 three-stationary-point audit on one anonymized candidate."""
    opt_mode = str(optimizer).lower().strip()
    if opt_mode not in ("prfo", "prfo_v4", "geometric_tric"):
        raise ValueError(
            f"Unknown optimizer {optimizer!r}; expected 'prfo', 'prfo_v4', or 'geometric_tric'."
        )
    ep_opt_mode = str(endpoint_optimizer).lower().strip()
    if ep_opt_mode not in ("lbfgs", "geometric_tric"):
        raise ValueError(
            f"Unknown endpoint_optimizer {endpoint_optimizer!r}; expected 'lbfgs' or 'geometric_tric'."
        )
    track = assert_single_engine_no_cross_fallback(oracle, expected_track=expected_track)
    acc0 = _snapshot_with_gpu(oracle)
    t0 = time.monotonic()

    z = np.asarray(cand["atomic_numbers"], dtype=np.int64)
    n_atoms = int(len(z))
    q = float(cand["charge"])
    uhf = int(cand["uhf"])
    r_ang = np.asarray(cand["r_coords_ang"], dtype=np.float64).reshape(n_atoms, 3)
    ts_ang_init = np.asarray(cand["ts_coords_ang"], dtype=np.float64).reshape(n_atoms, 3)
    adj_r_exp = covalent_adjacency(z, r_ang)
    key_r_exp, _ = canonical_graph_key(z, adj_r_exp, charge=q, uhf=uhf)
    key_p_exp, p_exp_source = _expected_product_key(cand, z, q, uhf)
    disc_chan = cand.get("canonical_channel_key")
    seed_vecs_mw = build_seed_vecs_mw(cand, seed_modes_map or {}, n_atoms)

    def _base(passed: bool, fail_reason: str | None, budget_hit: bool) -> dict[str, Any]:
        deltas = _make_accounting_deltas(oracle, acc0)
        m_cur, _ = _oracle_provenance(oracle, track)
        wall = round(time.monotonic() - t0, 3)
        return {
            "candidate_uuid": str(cand["candidate_uuid"]),
            "reactant_id": str(cand.get("reactant_id", "")),
            "atomic_numbers": [int(v) for v in z.tolist()],
            "n_atoms": n_atoms,
            "charge": q,
            "uhf": uhf,
            "multiplicity": uhf + 1,
            "k_min_first_seen": cand.get("k_min_first_seen"),
            "gfn2_barrier_fwd_kcal": cand.get("gfn2_barrier_fwd_kcal"),
            "discovered_channel_key": disc_chan,
            "priority_rank": int(priority_rank),
            "shard_idx": int(shard_idx),
            "passed_full_certification": bool(passed),
            "failure_reason": fail_reason,
            "budget_exhausted": bool(budget_hit),
            "connectivity_method": "bidirectional_endpoint_connectivity",
            "expected_r_key": key_r_exp,
            "expected_p_key": key_p_exp,
            "expected_p_source": p_exp_source,
            "dft_calls_uncached": int(deltas["uncached_calls"]),
            "dft_calls_incl_cache_hits": int(deltas["uncached_calls"]) + int(deltas["cache_hits"]),
            "hessian_calls": int(deltas["n_hessian_calls"]),
            "hvp_calls": int(deltas["n_hvp_calls"]),
            "cache_hits": int(deltas["cache_hits"]),
            "gpu_sec": float(deltas["gpu_sec"]),
            "wall_sec": wall,
            "n_seed_modes_used": int(seed_vecs_mw.shape[1]) if seed_vecs_mw is not None else 0,
            "engine_track": track,
            "engine_name": str(oracle.name),
            "engine_method": m_cur,
            "optimizer": opt_mode,
            "endpoint_optimizer": ep_opt_mode,
            "rerouted_certified": False,
            "finished_utc": utc_now_iso(),
        }

    calls_optts = 0
    calls_conn = 0
    hm = str(hessian_method).lower().strip()
    hess_method_ts = hm
    prfo = None
    try:
        mol_ts_init = MoleculeInput(z, ts_ang_init, charge=q, uhf=uhf)
        if opt_mode == "geometric_tric":
            prfo, hess_method_ts = _geometric_tric_optimize_saddle(
                oracle,
                mol_ts_init,
                hessian_method=hm,
                hessian_fn=None,
                seed_hessian_mw=None,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=int(lanczos_m),
                use_analytic_hvp=bool(use_analytic_hvp),
                grid_response=grid_response,
                max_steps=int(max_prfo_steps),
                grad_rms_tol=STRICT_TS_GRAD_RMS_EH_BOHR,
                grad_max_tol=STRICT_TS_GRAD_MAX_EH_BOHR,
                trust_bohr_init=float(trust_bohr_init),
                eps_bohr=float(eps_bohr),
                ts_nu2_min_cm1=float(ts_nu2_min_cm1),
                final_hessian_on_fail=bool(final_hessian_on_fail),
            )
        else:
            prfo, hess_method_ts = _prfo_optimize_saddle_pluggable(
                oracle,
                mol_ts_init,
                hessian_method=hm,
                hessian_fn=None,
                seed_hessian_mw=None,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=int(lanczos_m),
                use_analytic_hvp=bool(use_analytic_hvp),
                grid_response=grid_response,
                max_steps=int(max_prfo_steps),
                grad_rms_tol=STRICT_TS_GRAD_RMS_EH_BOHR,
                grad_max_tol=STRICT_TS_GRAD_MAX_EH_BOHR,
                trust_bohr_init=float(trust_bohr_init),
                recompute_hessian_every=int(recompute_hessian_every),
                eps_bohr=float(eps_bohr),
                ts_nu2_min_cm1=float(ts_nu2_min_cm1),
                optimizer=opt_mode,
                final_hessian_on_fail=bool(final_hessian_on_fail),
                seed_target_mode=bool(seed_target_mode),
            )
        calls_optts = int(prfo.oracle_calls)
        if bool(getattr(prfo, "budget_exhausted", False)):
            raise OracleBudgetExceededError(f"{opt_mode} budget exhausted")
    except OracleBudgetExceededError:
        rec = make_skipped_budget_verdict(
            cand,
            priority_rank=priority_rank,
            shard_idx=shard_idx,
            track=track,
            engine_name=str(oracle.name),
            engine_method=_oracle_provenance(oracle, track)[0],
            reason="budget_exhausted",
            n_seed_modes_used=int(seed_vecs_mw.shape[1]) if seed_vecs_mw is not None else 0,
            optimizer=opt_mode,
            endpoint_optimizer=ep_opt_mode,
        )
        deltas = _make_accounting_deltas(oracle, acc0)
        rec.update(
            {
                "hessian_method_ts": hess_method_ts,
                "dft_calls_optts_hess": max(calls_optts, int(deltas["uncached_calls"])),
                "dft_calls_total": max(int(deltas["uncached_calls"]), calls_optts),
                "dft_calls_uncached": int(deltas["uncached_calls"]),
                "dft_calls_incl_cache_hits": int(deltas["uncached_calls"]) + int(deltas["cache_hits"]),
                "hessian_calls": int(deltas["n_hessian_calls"]),
                "hvp_calls": int(deltas["n_hvp_calls"]),
                "cache_hits": int(deltas["cache_hits"]),
                "gpu_sec": float(deltas["gpu_sec"]),
                "wall_sec": round(time.monotonic() - t0, 3),
                "expected_r_key": key_r_exp,
                "expected_p_key": key_p_exp,
                "expected_p_source": p_exp_source,
            }
        )
        return rec

    masses_au = atomic_masses_au(z)
    d_int_ts = int(
        project_tr_rot_basis(
            np.asarray(prfo.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM,
            masses_au,
        ).shape[1]
    )
    if prfo.converged and len(prfo.freqs_cm1) > 0:
        ts_curv_unconfirmed = bool(
            getattr(prfo, "curvature_unconfirmed", False)
            or (not is_full_space_curvature(prfo.freqs_cm1, d_int_ts, hess_method_ts))
        )
    else:
        ts_curv_unconfirmed = bool(getattr(prfo, "curvature_unconfirmed", False))

    ts_is_idx1_strict = bool(prfo.is_index1_saddle and not ts_curv_unconfirmed)
    is_diatomic_full = bool(len(prfo.freqs_cm1) == 1 and d_int_ts == 1 and not ts_curv_unconfirmed)
    nu2_ok = bool(is_diatomic_full or (np.isfinite(prfo.nu2_cm1) and prfo.nu2_cm1 > float(ts_nu2_min_cm1)))

    ts_v1_mw_list = (
        _canonicalize_mode_sign(prfo.evecs_mw[:, 0], n_atoms)
        if prfo.evecs_mw.ndim == 2 and prfo.evecs_mw.shape[1] > 0
        else None
    )
    ts_ok = bool(
        prfo.converged
        and ts_is_idx1_strict
        and (not ts_curv_unconfirmed)
        and np.isfinite(prfo.grad_rms_eh_bohr)
        and prfo.grad_rms_eh_bohr <= STRICT_TS_GRAD_RMS_EH_BOHR
        and np.isfinite(prfo.grad_max_eh_bohr)
        and prfo.grad_max_eh_bohr <= STRICT_TS_GRAD_MAX_EH_BOHR
        and np.isfinite(prfo.nu1_cm1)
        and prfo.nu1_cm1 < STRICT_TS_NU1_MAX_CM1
        and nu2_ok
        and prfo.evecs_mw.ndim == 2
        and prfo.evecs_mw.shape[1] > 0
    )
    ts_fields = {
        "optts_converged": bool(prfo.converged),
        "ts_is_index1": bool(ts_is_idx1_strict),
        "curvature_unconfirmed": bool(ts_curv_unconfirmed),
        "ts_nu1_cm1": float(prfo.nu1_cm1),
        "ts_nu2_cm1": float(prfo.nu2_cm1),
        "ts_n_imag": int(prfo.n_imag),
        "ts_grad_rms_meh": float(prfo.grad_rms_eh_bohr * 1000.0),
        "ts_grad_max_meh": float(prfo.grad_max_eh_bohr * 1000.0),
        "ts_energy_eh": float(prfo.energy_eh),
        "ts_spin_contamination": float(prfo.spin_contamination) if np.isfinite(prfo.spin_contamination) else None,
        "ts_coords_ang": np.asarray(prfo.coords_ang, dtype=np.float64).tolist(),
        "ts_v1_mw_unit": ts_v1_mw_list,
        "hessian_method_ts": hess_method_ts,
    }
    if not ts_ok:
        if not np.isfinite(prfo.energy_eh):
            fail_reason = "scf_fail"
            skip_lbl = "not_run_scf_fail"
        elif not prfo.converged:
            fail_reason = "optts_non_converged"
            skip_lbl = "not_run_non_converged"
        elif not (
            np.isfinite(prfo.grad_rms_eh_bohr)
            and prfo.grad_rms_eh_bohr <= STRICT_TS_GRAD_RMS_EH_BOHR
            and np.isfinite(prfo.grad_max_eh_bohr)
            and prfo.grad_max_eh_bohr <= STRICT_TS_GRAD_MAX_EH_BOHR
        ):
            fail_reason = "ts_grad_above_tol"
            skip_lbl = "not_run_non_converged"
        elif not (np.isfinite(prfo.nu1_cm1) and prfo.nu1_cm1 < STRICT_TS_NU1_MAX_CM1):
            fail_reason = "ts_nu1_above_tol"
            skip_lbl = "not_run_non_index1"
        elif not nu2_ok:
            fail_reason = "ts_nu2_not_positive"
            skip_lbl = "not_run_non_index1"
        elif ts_curv_unconfirmed:
            fail_reason = "curvature_unconfirmed"
            skip_lbl = "not_run_curvature_unconfirmed"
        else:
            fail_reason = "non_index1"
            skip_lbl = "not_run_non_index1"
        rec = _base(False, fail_reason, False)
        rec.update(ts_fields)
        rec.update(
            {
                "bidirectional_endpoint_connectivity_label": skip_lbl,
                "irc_label": skip_lbl,
                "irc_connects_discovered_r": False,
                "irc_connects_discovered_p": False,
                "endpoint_a_key": "",
                "endpoint_b_key": "",
                "dft_channel_key": None,
                "dft_channel_display": None,
                "dft_channel_matches_discovered": False,
                "r_dft_energy_eh": None,
                "p_dft_energy_eh": None,
                "r_grad_rms_meh": None,
                "p_grad_rms_meh": None,
                "r_grad_converged": False,
                "p_grad_converged": False,
                "r_min_nu1_cm1": None,
                "p_min_nu1_cm1": None,
                "r_is_minimum": False,
                "p_is_minimum": False,
                "dft_barrier_fwd_kcal": None,
                "dft_barrier_rev_kcal": None,
                "dft_reaction_energy_kcal": None,
                "r_coords_dft_ang": r_ang.tolist(),
                "p_coords_dft_ang": None,
                "hessian_method_r": "",
                "hessian_method_p": "",
                "dft_calls_total": calls_optts,
                "dft_calls_optts_hess": calls_optts,
                "dft_calls_connectivity_minima": 0,
            }
        )
        return rec

    v1_cart = mw_mode_to_cart(
        prfo.evecs_mw[:, 0].reshape(n_atoms, 3),
        np.asarray(prfo.coords_ang, dtype=np.float64),
        masses_au,
        project_cart_tr=False,
        normalize=True,
        canonicalize_sign=False,
    )
    mol_ts_dft = MoleculeInput(z, prfo.coords_ang, charge=q, uhf=uhf)

    try:
        (mol_a, e_a, g_a, c_a), (mol_b, e_b, g_b, c_b) = bidirectional_endpoint_connectivity(
            oracle,
            mol_ts_dft,
            v1_cart,
            n_steps=int(connectivity_steps),
            grad_rms_tol_eh_bohr=float(max_endpoint_grad_rms_meh) / 1000.0,
            e_ts_eh=float(prfo.energy_eh),
            endpoint_optimizer=ep_opt_mode,
        )
        calls_conn += int(c_a + c_b)
    except OracleBudgetExceededError:
        rec = _base(False, "budget_exhausted", True)
        rec.update(ts_fields)
        rec.update(
            {
                "bidirectional_endpoint_connectivity_label": "budget_exhausted",
                "irc_label": "budget_exhausted",
                "irc_connects_discovered_r": False,
                "irc_connects_discovered_p": False,
                "endpoint_a_key": "",
                "endpoint_b_key": "",
                "dft_channel_key": None,
                "dft_channel_display": None,
                "dft_channel_matches_discovered": False,
                "r_dft_energy_eh": None,
                "p_dft_energy_eh": None,
                "r_grad_rms_meh": None,
                "p_grad_rms_meh": None,
                "r_grad_converged": False,
                "p_grad_converged": False,
                "r_min_nu1_cm1": None,
                "p_min_nu1_cm1": None,
                "r_is_minimum": False,
                "p_is_minimum": False,
                "dft_barrier_fwd_kcal": None,
                "dft_barrier_rev_kcal": None,
                "dft_reaction_energy_kcal": None,
                "r_coords_dft_ang": r_ang.tolist(),
                "p_coords_dft_ang": None,
                "hessian_method_r": "",
                "hessian_method_p": "",
                "dft_calls_total": max(int(rec["dft_calls_uncached"]), calls_optts + calls_conn),
                "dft_calls_optts_hess": calls_optts,
                "dft_calls_connectivity_minima": calls_conn,
            }
        )
        return rec

    adj_a = covalent_adjacency(z, mol_a.coords_ang)
    adj_b = covalent_adjacency(z, mol_b.coords_ang)
    key_a, _ = canonical_graph_key(z, adj_a, charge=q, uhf=uhf)
    key_b, _ = canonical_graph_key(z, adj_b, charge=q, uhf=uhf)
    g_a_meh = float(g_a) * 1000.0
    g_b_meh = float(g_b) * 1000.0

    a_is_r = key_a == key_r_exp
    b_is_r = key_b == key_r_exp
    dft_chan_key: str | None = None
    dft_chan_disp: str | None = None
    if a_is_r and b_is_r:
        conn_label = "both_R"
        mol_r_fin, e_r_fin, g_r_meh = mol_a, e_a, g_a_meh
        mol_p_fin, e_p_fin, g_p_meh = mol_b, e_b, g_b_meh
        connects_r, connects_p = True, False
    elif a_is_r != b_is_r:
        conn_label = "one_R"
        if a_is_r:
            mol_r_fin, e_r_fin, g_r_meh = mol_a, e_a, g_a_meh
            mol_p_fin, e_p_fin, g_p_meh, key_p_dft, adj_p_dft = mol_b, e_b, g_b_meh, key_b, adj_b
        else:
            mol_r_fin, e_r_fin, g_r_meh = mol_b, e_b, g_b_meh
            mol_p_fin, e_p_fin, g_p_meh, key_p_dft, adj_p_dft = mol_a, e_a, g_a_meh, key_a, adj_a
        dft_chan_key, dft_chan_disp = canonical_channel_key(z, adj_r_exp, adj_p_dft, charge=q, uhf=uhf)
        connects_r = True
        if key_p_exp is not None:
            connects_p = bool(key_p_dft == key_p_exp)
        elif isinstance(disc_chan, str) and disc_chan.strip():
            print(
                f"[WARN] Candidate {cand['candidate_uuid']} missing b_p_discovered/p_coords_ang; "
                f"falling back to canonical_channel_key comparison (rdkit_available={_rdkit_available()}).",
                file=sys.stderr,
                flush=True,
            )
            connects_p = bool(dft_chan_key == disc_chan)
        else:
            connects_p = False
    else:
        conn_label = "no_R"
        mol_r_fin, e_r_fin, g_r_meh = mol_a, e_a, g_a_meh
        mol_p_fin, e_p_fin, g_p_meh = mol_b, e_b, g_b_meh
        connects_r, connects_p = False, False

    dft_chan_matches = bool(
        dft_chan_key is not None and isinstance(disc_chan, str) and dft_chan_key == disc_chan
    )
    r_grad_conv = bool(np.isfinite(g_r_meh) and g_r_meh <= float(max_endpoint_grad_rms_meh))
    p_grad_conv = bool(np.isfinite(g_p_meh) and g_p_meh <= float(max_endpoint_grad_rms_meh))

    r_nu1: float | None = None
    p_nu1: float | None = None
    r_is_min = False
    p_is_min = False
    r_curv_unconfirmed = False
    p_curv_unconfirmed = False
    hess_method_r = ""
    hess_method_p = ""

    if conn_label == "one_R" and r_grad_conv and p_grad_conv and (connects_p or bool(certify_rerouted_endpoints)):
        try:
            _, _, _, freqs_r, ok_hr, c_hr, hess_method_r, _ = compute_hessian_mw_for_oracle(
                oracle,
                mol_r_fin,
                hessian_method=hm,
                hessian_fn=None,
                eps_bohr=float(eps_bohr),
                grid_response=grid_response,
                n_lanczos=int(lanczos_m),
                use_analytic_hvp=bool(use_analytic_hvp),
            )
            calls_conn += int(c_hr)
            if ok_hr and len(freqs_r) > 0:
                d_int_r = int(
                    project_tr_rot_basis(
                        np.asarray(mol_r_fin.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM,
                        masses_au,
                    ).shape[1]
                )
                r_curv_unconfirmed = not is_full_space_curvature(freqs_r, d_int_r, hess_method_r)
                r_nu1 = float(freqs_r[0])
                r_is_min = bool((not r_curv_unconfirmed) and np.isfinite(r_nu1) and r_nu1 > float(min_imag_tol_cm1))
            if r_is_min:
                _, _, _, freqs_p, ok_hp, c_hp, hess_method_p, _ = compute_hessian_mw_for_oracle(
                    oracle,
                    mol_p_fin,
                    hessian_method=hm,
                    hessian_fn=None,
                    eps_bohr=float(eps_bohr),
                    grid_response=grid_response,
                    n_lanczos=int(lanczos_m),
                    use_analytic_hvp=bool(use_analytic_hvp),
                )
                calls_conn += int(c_hp)
                if ok_hp and len(freqs_p) > 0:
                    d_int_p = int(
                        project_tr_rot_basis(
                            np.asarray(mol_p_fin.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM,
                            masses_au,
                        ).shape[1]
                    )
                    p_curv_unconfirmed = not is_full_space_curvature(freqs_p, d_int_p, hess_method_p)
                    p_nu1 = float(freqs_p[0])
                    p_is_min = bool((not p_curv_unconfirmed) and np.isfinite(p_nu1) and p_nu1 > float(min_imag_tol_cm1))
        except OracleBudgetExceededError:
            rec = _base(False, "budget_exhausted", True)
            rec.update(ts_fields)
            rec.update(
                {
                    "curvature_unconfirmed": bool(ts_curv_unconfirmed or r_curv_unconfirmed or p_curv_unconfirmed),
                    "bidirectional_endpoint_connectivity_label": conn_label,
                    "irc_label": conn_label,
                    "irc_connects_discovered_r": connects_r,
                    "irc_connects_discovered_p": connects_p,
                    "endpoint_a_key": key_a,
                    "endpoint_b_key": key_b,
                    "dft_channel_key": dft_chan_key,
                    "dft_channel_display": dft_chan_disp,
                    "dft_channel_matches_discovered": dft_chan_matches,
                    "r_dft_energy_eh": float(e_r_fin),
                    "p_dft_energy_eh": float(e_p_fin),
                    "r_grad_rms_meh": g_r_meh,
                    "p_grad_rms_meh": g_p_meh,
                    "r_grad_converged": r_grad_conv,
                    "p_grad_converged": p_grad_conv,
                    "r_min_nu1_cm1": r_nu1,
                    "p_min_nu1_cm1": p_nu1,
                    "r_is_minimum": r_is_min,
                    "p_is_minimum": p_is_min,
                    "dft_barrier_fwd_kcal": float((prfo.energy_eh - e_r_fin) * HARTREE_TO_KCAL_MOL),
                    "dft_barrier_rev_kcal": float((prfo.energy_eh - e_p_fin) * HARTREE_TO_KCAL_MOL),
                    "dft_reaction_energy_kcal": float((e_p_fin - e_r_fin) * HARTREE_TO_KCAL_MOL),
                    "r_coords_dft_ang": np.asarray(mol_r_fin.coords_ang, dtype=np.float64).tolist(),
                    "p_coords_dft_ang": np.asarray(mol_p_fin.coords_ang, dtype=np.float64).tolist(),
                    "hessian_method_r": hess_method_r,
                    "hessian_method_p": hess_method_p,
                    "dft_calls_total": max(int(rec["dft_calls_uncached"]), calls_optts + calls_conn),
                    "dft_calls_optts_hess": calls_optts,
                    "dft_calls_connectivity_minima": calls_conn,
                }
            )
            return rec

    any_curv_unconfirmed = bool(ts_curv_unconfirmed or r_curv_unconfirmed or p_curv_unconfirmed)
    bar_fwd = float((prfo.energy_eh - e_r_fin) * HARTREE_TO_KCAL_MOL)
    bar_rev = float((prfo.energy_eh - e_p_fin) * HARTREE_TO_KCAL_MOL)
    d_rxn = float((e_p_fin - e_r_fin) * HARTREE_TO_KCAL_MOL)

    passed = bool(
        ts_ok
        and (not any_curv_unconfirmed)
        and conn_label == "one_R"
        and connects_r
        and connects_p
        and r_grad_conv
        and p_grad_conv
        and r_is_min
        and p_is_min
        and np.isfinite(bar_fwd)
        and np.isfinite(bar_rev)
        and bar_fwd > 0.0
        and bar_rev > 0.0
    )
    rerouted_certified = bool(
        certify_rerouted_endpoints
        and ts_ok
        and (not any_curv_unconfirmed)
        and conn_label == "one_R"
        and connects_r
        and (not connects_p)
        and r_grad_conv
        and p_grad_conv
        and r_is_min
        and p_is_min
        and np.isfinite(bar_fwd)
        and np.isfinite(bar_rev)
        and bar_fwd > 0.0
        and bar_rev > 0.0
    )

    fail_reason: str | None = None
    if not passed:
        if conn_label == "both_R":
            fail_reason = "index1_both_R"
        elif conn_label != "one_R":
            fail_reason = "index1_no_R"
        elif not connects_r:
            fail_reason = "reactant_mismatch"
        elif not connects_p:
            fail_reason = "product_mismatch"
        elif not r_grad_conv:
            fail_reason = "endpoint_r_grad_unconverged"
        elif not p_grad_conv:
            fail_reason = "endpoint_p_grad_unconverged"
        elif r_curv_unconfirmed and (r_nu1 is not None and np.isfinite(r_nu1) and r_nu1 > float(min_imag_tol_cm1)):
            fail_reason = "curvature_unconfirmed"
        elif not r_is_min:
            fail_reason = "endpoint_r_not_minimum"
        elif p_curv_unconfirmed and (p_nu1 is not None and np.isfinite(p_nu1) and p_nu1 > float(min_imag_tol_cm1)):
            fail_reason = "curvature_unconfirmed"
        elif not p_is_min:
            fail_reason = "endpoint_p_not_minimum"
        elif any_curv_unconfirmed:
            fail_reason = "curvature_unconfirmed"
        else:
            fail_reason = "non_positive_barrier"

    rec = _base(passed, fail_reason, False)
    rec.update(ts_fields)
    rec.update(
        {
            "curvature_unconfirmed": any_curv_unconfirmed,
            "bidirectional_endpoint_connectivity_label": conn_label,
            "irc_label": conn_label,
            "irc_connects_discovered_r": connects_r,
            "irc_connects_discovered_p": connects_p,
            "endpoint_a_key": key_a,
            "endpoint_b_key": key_b,
            "dft_channel_key": dft_chan_key,
            "dft_channel_display": dft_chan_disp,
            "dft_channel_matches_discovered": dft_chan_matches,
            "r_dft_energy_eh": float(e_r_fin),
            "p_dft_energy_eh": float(e_p_fin),
            "r_grad_rms_meh": g_r_meh,
            "p_grad_rms_meh": g_p_meh,
            "r_grad_converged": r_grad_conv,
            "p_grad_converged": p_grad_conv,
            "r_min_nu1_cm1": r_nu1,
            "p_min_nu1_cm1": p_nu1,
            "r_is_minimum": r_is_min,
            "p_is_minimum": p_is_min,
            "dft_barrier_fwd_kcal": bar_fwd,
            "dft_barrier_rev_kcal": bar_rev,
            "dft_reaction_energy_kcal": d_rxn,
            "r_coords_dft_ang": np.asarray(mol_r_fin.coords_ang, dtype=np.float64).tolist(),
            "p_coords_dft_ang": np.asarray(mol_p_fin.coords_ang, dtype=np.float64).tolist(),
            "hessian_method_r": hess_method_r,
            "hessian_method_p": hess_method_p,
            "dft_calls_total": calls_optts + calls_conn,
            "dft_calls_optts_hess": calls_optts,
            "dft_calls_connectivity_minima": calls_conn,
            "rerouted_certified": rerouted_certified,
        }
    )
    return rec


# ---------------------------------------------------------------------------
# Incremental JSONL checkpoint & shard merging
# ---------------------------------------------------------------------------


def make_resume_fingerprint(
    *,
    queue_sha256: str,
    track: str,
    method: str,
    basis: str,
    hessian_method: str,
    lanczos_m: int,
    connectivity_steps: int,
    ts_nu2_min_cm1: float = STRICT_TS_NU2_MIN_CM1,
    min_imag_tol_cm1: float = STRICT_MIN_IMAG_TOL_CM1,
    max_endpoint_grad_rms_meh: float = STRICT_ENDPOINT_GRAD_RMS_MEH,
    max_candidates: int | None = None,
    priority_order: bool = True,
    max_prfo_steps: int = 35,
    trust_bohr_init: float = 0.08,
    recompute_hessian_every: int = 18,
    eps_bohr: float = 2.0e-3,
    use_analytic_hvp: bool = True,
    conv_tol: float = 1.0e-8,
    max_cycle: int = 120,
    seed_modes_sha256: str | None = None,
    grid_level: int | None = None,
    grid_response: bool | None = None,
    density_fit: bool | None = None,
    gqc_density_fitting: str | None = None,
    precision: str | None = None,
    force_uks: bool | None = None,
    basis_representation: str | None = None,
    optimizer: str = "prfo",
    final_hessian_on_fail: bool = True,
    certify_rerouted_endpoints: bool = False,
    endpoint_optimizer: str = "lbfgs",
) -> dict[str, Any]:
    fp: dict[str, Any] = {
        "queue_sha256": str(queue_sha256),
        "track": str(track),
        "method": str(method).lower().strip(),
        "basis": str(basis).lower().strip(),
        "hessian_method": str(hessian_method).lower().strip(),
        "lanczos_m": int(lanczos_m),
        "connectivity_steps": int(connectivity_steps),
        "ts_nu2_min_cm1": float(ts_nu2_min_cm1),
        "min_imag_tol_cm1": float(min_imag_tol_cm1),
        "max_endpoint_grad_rms_meh": float(max_endpoint_grad_rms_meh),
        "max_candidates": int(max_candidates) if max_candidates is not None else None,
        "priority_order": bool(priority_order),
        "max_prfo_steps": int(max_prfo_steps),
        "trust_bohr_init": float(trust_bohr_init),
        "recompute_hessian_every": int(recompute_hessian_every),
        "eps_bohr": float(eps_bohr),
        "use_analytic_hvp": bool(use_analytic_hvp),
        "conv_tol": float(conv_tol),
        "max_cycle": int(max_cycle),
        "seed_modes_sha256": str(seed_modes_sha256) if seed_modes_sha256 is not None else None,
        "grid_level": int(grid_level) if grid_level is not None else None,
        "grid_response": bool(grid_response) if grid_response is not None else None,
        "density_fit": bool(density_fit) if density_fit is not None else None,
        "gqc_density_fitting": str(gqc_density_fitting) if gqc_density_fitting is not None else None,
        "precision": str(precision) if precision is not None else None,
        "force_uks": bool(force_uks) if force_uks is not None else None,
        "basis_representation": str(basis_representation) if basis_representation is not None else None,
    }
    if str(optimizer).lower().strip() != "prfo":
        fp["optimizer"] = str(optimizer).lower().strip()
    if not bool(final_hessian_on_fail):
        fp["final_hessian_on_fail"] = False
    if bool(certify_rerouted_endpoints):
        fp["certify_rerouted_endpoints"] = True
    if str(endpoint_optimizer).lower().strip() != "lbfgs":
        fp["endpoint_optimizer"] = str(endpoint_optimizer).lower().strip()
    return fp


def _empty_resumed_stats() -> dict[str, Any]:
    return {
        "calls": 0,
        "hessian_calls": 0,
        "hvp_calls": 0,
        "cache_hits": 0,
        "gpu_sec": 0.0,
        "wall_sec": 0.0,
    }


def _truncate_and_fsync(path: Path, size: int) -> None:
    with path.open("r+b") as fh:
        fh.truncate(int(size))
        fh.flush()
        os.fsync(fh.fileno())


def load_resume_jsonl(
    jsonl_path: Path,
    expected_fingerprint: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], bool]:
    """Load completed verdicts from an incremental JSONL checkpoint after fingerprint check.

    Returns ``(completed_by_uuid, resumed_stats, has_valid_header)``.
    Truncates & fsyncs back to the last valid newline when a trailing partial line is found,
    and ensures a trailing newline exists after the last valid line so subsequent appends
    never concatenate onto an existing JSON object.
    """
    stats = _empty_resumed_stats()
    if not jsonl_path.is_file():
        return {}, stats, False
    raw_bytes = jsonl_path.read_bytes()
    if not raw_bytes.strip():
        if raw_bytes:
            _truncate_and_fsync(jsonl_path, 0)
        return {}, stats, False

    raw_lines = raw_bytes.splitlines(keepends=True)
    try:
        header = json.loads(raw_lines[0].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if len(raw_lines) == 1:
            print(
                f"[WARN] Truncating partial line-1 meta header in {jsonl_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            _truncate_and_fsync(jsonl_path, 0)
            return {}, stats, False
        raise ValueError(f"Resume checkpoint {jsonl_path} has corrupt line-1 meta header: {exc}") from exc
    if not isinstance(header, dict) or header.get("_type") != SHARD_META_TYPE:
        raise ValueError(f"Resume checkpoint {jsonl_path} missing valid meta header on line 1")
    got_fp = header.get("fingerprint")
    if got_fp != expected_fingerprint:
        diff = {
            k: {"expected": expected_fingerprint.get(k), "found": (got_fp or {}).get(k)}
            for k in sorted(set(expected_fingerprint) | set(got_fp or {}))
            if expected_fingerprint.get(k) != (got_fp or {}).get(k)
        }
        raise ValueError(
            f"Refusing --resume from stale checkpoint {jsonl_path}: fingerprint mismatch: {diff}"
        )

    valid_end = len(raw_lines[0])
    last_had_newline = raw_lines[0].endswith(b"\n")
    completed: dict[str, dict[str, Any]] = {}
    for i, raw_line in enumerate(raw_lines[1:], start=2):
        if not raw_line.strip():
            valid_end += len(raw_line)
            last_had_newline = raw_line.endswith(b"\n")
            continue
        try:
            obj = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if i == len(raw_lines):
                print(
                    f"[WARN] Truncating partial trailing line {i} in {jsonl_path} (to {valid_end} bytes): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                _truncate_and_fsync(jsonl_path, valid_end)
                break
            raise ValueError(f"Corrupt JSONL line {i} in {jsonl_path}: {exc}") from exc
        valid_end += len(raw_line)
        last_had_newline = raw_line.endswith(b"\n")
        if not isinstance(obj, dict) or obj.get("_type") != SHARD_VERDICT_TYPE:
            continue
        v = obj.get("verdict")
        if not isinstance(v, dict) or "candidate_uuid" not in v:
            continue
        stats["calls"] += int(v.get("dft_calls_uncached", 0))
        stats["hessian_calls"] += int(v.get("hessian_calls", 0))
        stats["hvp_calls"] += int(v.get("hvp_calls", 0))
        stats["cache_hits"] += int(v.get("cache_hits", 0))
        stats["gpu_sec"] += float(v.get("gpu_sec", 0.0))
        stats["wall_sec"] += float(v.get("wall_sec", 0.0))
        if not bool(v.get("budget_exhausted", False)):
            completed[str(v["candidate_uuid"])] = v

    if valid_end > 0 and not last_had_newline:
        with jsonl_path.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())
    return completed, stats, True


def _append_jsonl_record(jsonl_path: Path, record: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(json_sanitize(record), allow_nan=False) + "\n"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def merge_shard_files(
    shard_paths: list[Path],
    out_json: Path,
    *,
    queue_json: Path | None = None,
    allow_partial_shards: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    if not shard_paths:
        raise ValueError("--merge-shards requires at least one shard JSON path")
    shards: list[dict[str, Any]] = []
    for sp in shard_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Shard JSON not found: {sp}")
        data = json.loads(sp.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != ANON_VERDICTS_SCHEMA:
            raise ValueError(f"Invalid shard schema in {sp}: {data.get('schema') if isinstance(data, dict) else type(data)}")
        shards.append(data)

    ref_fp = shards[0].get("resume_fingerprint")
    if not isinstance(ref_fp, dict):
        raise ValueError(f"Shard {shard_paths[0]} missing 'resume_fingerprint'")
    ref_thresholds = shards[0].get("thresholds")
    if not isinstance(ref_thresholds, dict):
        raise ValueError(f"Shard {shard_paths[0]} missing 'thresholds'")
    num_shards_ref = int(shards[0].get("sharding", {}).get("num_shards", 1))
    seen_shard_idxs: set[int] = set()
    by_uuid: dict[str, dict[str, Any]] = {}

    sum_calls = 0
    sum_uncached = 0
    sum_hess = 0
    sum_hvp = 0
    sum_cache = 0
    sum_fail = 0
    sum_gpu_sec = 0.0
    sum_wall_sec = 0.0
    any_budget_hit = False
    cold_secs: list[float] = []
    warm_weighted_sum = 0.0
    warm_weight_total = 0.0
    backends_seen: set[str] = set()
    selected_uuids_union: set[str] = set()
    shard_sources: list[dict[str, Any]] = []

    for sp, sd in zip(shard_paths, shards, strict=True):
        if sd.get("dry_run") is not False:
            raise ValueError(f"Refusing to merge dry_run shard {sp} (dry_run={sd.get('dry_run')!r})")
        if sd.get("cross_fallback_allowed") is not False:
            raise ValueError(
                f"Refusing to merge shard {sp} with cross_fallback_allowed={sd.get('cross_fallback_allowed')!r}"
            )
        if sd.get("resume_fingerprint") != ref_fp:
            raise ValueError(f"Shard {sp} fingerprint does not match {shard_paths[0]}")
        if sd.get("thresholds") != ref_thresholds:
            raise ValueError(f"Shard {sp} thresholds do not match {shard_paths[0]}")
        sh = sd.get("sharding", {})
        if sh.get("merged") is True:
            raise ValueError(f"Refusing to merge already-merged file {sp}")
        ns = int(sh.get("num_shards", 1))
        si = int(sh.get("shard_idx", 0))
        if ns != num_shards_ref:
            raise ValueError(f"Shard {sp} num_shards={ns} != expected {num_shards_ref}")
        if si in seen_shard_idxs:
            raise ValueError(f"Duplicate shard_idx={si} in --merge-shards ({sp})")
        seen_shard_idxs.add(si)
        for u in sd.get("selected_candidate_uuids", []):
            selected_uuids_union.add(str(u))
        for v in sd.get("verdicts", []):
            if v.get("engine_track") != ref_fp.get("track"):
                raise ValueError(
                    f"Shard {sp} verdict {v.get('candidate_uuid')!r} has engine_track={v.get('engine_track')!r} "
                    f"!= {ref_fp.get('track')!r}"
                )
            u = str(v["candidate_uuid"])
            if u in by_uuid:
                raise ValueError(f"Duplicate candidate_uuid {u!r} across shards (seen again in {sp})")
            by_uuid[u] = v
        acc = sd.get("accounting", {})
        s_calls = int(acc.get("total_calls", 0))
        s_uncached = int(acc.get("uncached_calls", s_calls))
        s_hess = int(acc.get("n_hessian_calls", 0))
        s_hvp = int(acc.get("n_hvp_calls", 0))
        sum_calls += s_calls
        sum_uncached += s_uncached
        sum_hess += s_hess
        sum_hvp += s_hvp
        sum_cache += int(acc.get("n_cache_hits", 0))
        sum_fail += int(acc.get("n_failures", 0))
        sum_gpu_sec += float(acc.get("total_gpu_sec", 0.0))
        sum_wall_sec += float(sd.get("wall_sec", 0.0))
        any_budget_hit = any_budget_hit or bool(sd.get("budget_exhausted", False))
        cs = acc.get("cold_call_sec")
        ws = acc.get("warm_call_sec_mean")
        if cs is not None and math.isfinite(float(cs)):
            cold_secs.append(float(cs))
        if ws is not None and math.isfinite(float(ws)):
            w_cnt = max(1, s_uncached - s_hess - s_hvp - (1 if cs is not None else 0))
            warm_weighted_sum += float(ws) * float(w_cnt)
            warm_weight_total += float(w_cnt)
        for b in sd.get("provenance", {}).get("executed_backends_seen", []):
            backends_seen.add(str(b))
        shard_sources.append(
            {
                "path": str(sp),
                "sha256": file_sha256(sp),
                "shard_idx": si,
                "num_shards": ns,
                "n_verdicts": len(sd.get("verdicts", [])),
                "finished_utc": sd.get("finished_utc"),
            }
        )

    expected_idxs = set(range(num_shards_ref))
    missing_idxs = sorted(expected_idxs - seen_shard_idxs)
    if missing_idxs and not allow_partial_shards:
        raise ValueError(
            f"Missing shard indices {missing_idxs} (expected 0..{num_shards_ref - 1}); "
            "pass --allow-partial-shards only if intentionally merging a subset."
        )

    if queue_json is not None:
        _, q_cands, q_sha = load_and_validate_blind_queue(queue_json)
        if q_sha != ref_fp["queue_sha256"]:
            raise ValueError(
                f"--queue-json sha256 {q_sha} does not match shards' queue_sha256 {ref_fp['queue_sha256']}"
            )
        q_uuids = {str(c["candidate_uuid"]) for c in q_cands}
        unknown = sorted(set(by_uuid) - q_uuids)
        if unknown:
            raise ValueError(f"Shards contain candidate_uuids absent from {queue_json}: {unknown[:5]}")

    verdicts_sorted = sorted(
        by_uuid.values(),
        key=lambda v: (int(v.get("priority_rank", 10**9)), str(v["candidate_uuid"])),
    )
    n_passed = sum(
        1 for v in verdicts_sorted if v.get("passed_full_certification") is True and not bool(v.get("budget_exhausted"))
    )
    n_budget = sum(1 for v in verdicts_sorted if bool(v.get("budget_exhausted")))
    n_failed = len(verdicts_sorted) - n_passed - n_budget

    prov = dict(shards[0].get("provenance", {}))
    prov["executed_backends_seen"] = sorted(backends_seen)
    root = repo_root or Path(__file__).resolve().parents[1]
    merged: dict[str, Any] = {
        "schema": ANON_VERDICTS_SCHEMA,
        "issue": "#12 (Gate V3-G2 blinded dual-track DFT audit)",
        "track": ref_fp["track"],
        "method": ref_fp["method"],
        "basis": ref_fp["basis"],
        "hessian_method": ref_fp["hessian_method"],
        "lanczos_m": ref_fp["lanczos_m"],
        "queue_sha256": ref_fp["queue_sha256"],
        "resume_fingerprint": ref_fp,
        "thresholds": shards[0].get("thresholds", {}),
        "cross_fallback_allowed": False,
        "dry_run": False,
        "budget_exhausted": bool(any_budget_hit),
        "sharding": {
            "merged": True,
            "num_shards": num_shards_ref,
            "shards_present": sorted(seen_shard_idxs),
            "shards_missing": missing_idxs,
            "sources": shard_sources,
        },
        "n_verdicts": len(verdicts_sorted),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_budget_exhausted": n_budget,
        "selected_candidate_uuids": sorted(selected_uuids_union),
        "accounting": {
            "total_calls": sum_calls,
            "uncached_calls": sum_uncached,
            "n_hessian_calls": sum_hess,
            "n_hvp_calls": sum_hvp,
            "n_cache_hits": sum_cache,
            "n_failures": sum_fail,
            "total_gpu_sec": round(sum_gpu_sec, 6),
            "cold_call_sec": round(float(np.mean(cold_secs)), 6) if cold_secs else None,
            "warm_call_sec_mean": (
                round(warm_weighted_sum / warm_weight_total, 6) if warm_weight_total > 0.0 else None
            ),
        },
        "provenance": prov,
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(root),
        "wall_sec": round(sum_wall_sec, 3),
        "finished_utc": utc_now_iso(),
        "verdicts": verdicts_sorted,
    }
    atomic_write_json(out_json, merged, write_sha256=True)
    return merged


# ---------------------------------------------------------------------------
# Engine builder & libcudart fail-fast guard
# ---------------------------------------------------------------------------


def check_libcudart_available() -> None:
    """Fail fast before loading libgenerativeqc.so (prevents SIGSEGV without CUDA 12)."""
    try:
        ctypes.CDLL("libcudart.so.12")
    except OSError as exc:
        raise RuntimeError(
            f"libcudart.so.12 could not be loaded ({exc}). "
            "libgenerativeqc.so will SIGSEGV without it. Export "
            "LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "
            "and retry."
        ) from exc


def build_track_oracle(args: argparse.Namespace, *, cache_dir: Path | None, max_calls: int) -> QuantumOracle:
    """Instantiate strictly ONE isolated engine track (zero cross-import / fallback)."""
    if args.track == "gpu4pyscf":
        from rxnrlvr.oracles import PySCFDftOracle

        return PySCFDftOracle(
            xc=args.xc,
            basis=args.basis,
            grid_level=int(args.grid_level),
            use_gpu=not bool(args.cpu_only),
            conv_tol=float(args.conv_tol),
            max_cycle=int(args.max_cycle),
            cache_dir=cache_dir,
            max_calls=int(max_calls),
            max_hessian_calls=args.max_hessian_calls,
            hessian_grid_response=bool(args.grid_response),
            density_fit=bool(args.density_fit),
        )
    if args.track == "generativeqc":
        from rxnrlvr.generativeqc_oracle import GenerativeQCOracle

        def _gib(val: float | None) -> int | None:
            return int(round(float(val) * (1024**3))) if val is not None else None

        return GenerativeQCOracle(
            method=args.gqc_method,
            rks_method=args.gqc_rks_method,
            uks_method=args.gqc_uks_method,
            basis=args.basis,
            basis_representation=args.basis_representation,
            device="cpu" if bool(args.cpu_only) else str(args.device),
            second_order_device=args.gqc_second_order_device,
            device_id=int(args.device_id),
            density_fitting=args.gqc_density_fitting,
            precision=args.precision,
            max_iterations=int(args.max_cycle),
            energy_tolerance=float(args.conv_tol),
            force_uks=bool(args.force_uks),
            use_prepare_batch=not bool(args.no_prepare_batch),
            cache_dir=cache_dir,
            max_calls=int(max_calls),
            max_hessian_calls=args.max_hessian_calls,
            max_hvp_calls=args.max_hvp_calls,
            grid_budget_bytes=_gib(args.gqc_grid_budget_gib),
            integral_budget_bytes=_gib(args.gqc_integral_budget_gib),
            output_budget_bytes=_gib(args.gqc_output_budget_gib),
            response_budget_bytes=_gib(args.gqc_response_budget_gib),
            numeric_budget_bytes=_gib(args.gqc_numeric_budget_gib),
            max_nonlocal_pairs=args.gqc_max_nonlocal_pairs,
            max_eri_primitives=args.gqc_max_eri_primitives,
            max_map_terms=args.gqc_max_map_terms,
            block_size=args.gqc_block_size,
        )
    raise ValueError(f"Unsupported track: {args.track!r}")


# ---------------------------------------------------------------------------
# Main runner & CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Issue #12 (Gate V3-G2): Blinded single-track hybrid-DFT audit (torch-free)."
    )
    ap.add_argument("--track", choices=("gpu4pyscf", "generativeqc"), default=None)
    ap.add_argument("--queue-json", type=Path, default=None, help="Path to v3_1_blind_dft_queue_anon.json.")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--checkpoint-jsonl", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")

    # Sharding & merge
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", nargs="+", type=Path, default=None)
    ap.add_argument("--allow-partial-shards", action="store_true")

    # Engine-agnostic ordering & subsetting
    ap.add_argument(
        "--priority-order",
        dest="priority_order",
        action="store_true",
        default=True,
        help="Sort deterministically by (k_min_first_seen, gfn2_barrier_fwd_kcal, candidate_uuid) [default True].",
    )
    ap.add_argument("--no-priority-order", dest="priority_order", action="store_false")
    ap.add_argument("--max-candidates", type=int, default=None)

    # Budget controls (defaults set from TRACK_DEFAULTS)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--prior-track-calls-spent", type=int, default=0)
    ap.add_argument("--max-gpu-hours", type=float, default=None)
    ap.add_argument("--prior-gpu-hours-spent", type=float, default=0.0)
    ap.add_argument("--allow-above-cap", action="store_true")
    ap.add_argument("--max-hessian-calls", type=int, default=None)
    ap.add_argument("--max-hvp-calls", type=int, default=None)

    # Shared DFT settings
    ap.add_argument("--basis", type=str, default=None)
    ap.add_argument("--conv-tol", type=float, default=1.0e-8)
    ap.add_argument("--max-cycle", type=int, default=120)
    ap.add_argument("--cpu-only", action="store_true")

    # Track A (GPU4PySCF) settings
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--grid-response", dest="grid_response", action="store_true", default=True)
    ap.add_argument("--no-grid-response", dest="grid_response", action="store_false")
    ap.add_argument("--density-fit", action="store_true")

    # Track B (GenerativeQC) settings
    ap.add_argument("--gqc-method", type=str, default="pbe0-d3(bj)")
    ap.add_argument("--gqc-rks-method", type=str, default=None)
    ap.add_argument("--gqc-uks-method", type=str, default=None)
    ap.add_argument("--basis-representation", type=str, default="spherical")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--gqc-second-order-device", type=str, default=None)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--gqc-density-fitting", type=str, default="none")
    ap.add_argument("--precision", type=str, default="fp64")
    ap.add_argument("--force-uks", action="store_true")
    ap.add_argument("--no-prepare-batch", action="store_true")
    ap.add_argument("--gqc-grid-budget-gib", type=float, default=None)
    ap.add_argument("--gqc-integral-budget-gib", type=float, default=None)
    ap.add_argument("--gqc-output-budget-gib", type=float, default=None)
    ap.add_argument("--gqc-response-budget-gib", type=float, default=None)
    ap.add_argument("--gqc-numeric-budget-gib", type=float, default=None)
    ap.add_argument("--gqc-max-nonlocal-pairs", type=int, default=None)
    ap.add_argument("--gqc-max-eri-primitives", type=int, default=None)
    ap.add_argument("--gqc-max-map-terms", type=int, default=None)
    ap.add_argument("--gqc-block-size", type=int, default=None)

    # Certification & Hessian settings (strict #12 defaults)
    ap.add_argument("--hessian-method", choices=("analytic", "lanczos", "fd", "auto"), default=None)
    ap.add_argument("--lanczos-m", type=int, default=None)
    ap.add_argument("--seed-modes-npz", type=Path, default=None)
    ap.add_argument("--no-analytic-hvp", action="store_true")
    ap.add_argument("--max-prfo-steps", type=int, default=35)
    ap.add_argument("--connectivity-steps", type=int, default=48)
    ap.add_argument("--trust-bohr-init", type=float, default=None)
    ap.add_argument("--recompute-hessian-every", type=int, default=None)
    ap.add_argument("--hess-delta-bohr", type=float, default=2.0e-3)
    ap.add_argument("--ts-nu2-min-cm1", type=float, default=STRICT_TS_NU2_MIN_CM1)
    ap.add_argument("--min-imag-tol-cm1", type=float, default=STRICT_MIN_IMAG_TOL_CM1)
    ap.add_argument("--max-endpoint-grad-rms-meh", type=float, default=STRICT_ENDPOINT_GRAD_RMS_MEH)
    ap.add_argument("--optimizer", choices=("prfo", "prfo_v4", "geometric_tric"), default="prfo")
    ap.add_argument("--endpoint-optimizer", choices=("lbfgs", "geometric_tric"), default="lbfgs")
    ap.add_argument("--no-final-hessian-on-fail", action="store_true", default=False)
    ap.add_argument("--certify-rerouted-endpoints", action="store_true", default=False)
    return ap


def run_audit(
    argv: list[str] | None = None,
    *,
    oracle_override: QuantumOracle | None = None,
) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.merge_shards is not None:
        if args.out_json is None:
            ap.error("--out-json is required with --merge-shards")
        merged = merge_shard_files(
            list(args.merge_shards),
            args.out_json,
            queue_json=args.queue_json,
            allow_partial_shards=bool(args.allow_partial_shards),
            repo_root=repo_root,
        )
        print(
            f"=== [V3-2 MERGED {merged['track']}] verdicts={merged['n_verdicts']} "
            f"passed={merged['n_passed']} failed={merged['n_failed']} "
            f"budget={merged['n_budget_exhausted']} -> {args.out_json} ===",
            flush=True,
        )
        return 0

    if args.track is None:
        ap.error("--track is required unless --merge-shards is given")
    if args.queue_json is None:
        ap.error("--queue-json is required unless --merge-shards is given")

    defs = TRACK_DEFAULTS[args.track]
    if args.basis is None:
        args.basis = str(defs["basis"])
    if args.hessian_method is None:
        args.hessian_method = str(defs["hessian_method"])
    if args.lanczos_m is None:
        args.lanczos_m = int(defs["lanczos_m"])
    if args.lanczos_m < 1:
        raise ValueError(f"--lanczos-m must be >= 1, got {args.lanczos_m}")
    if args.max_calls is None:
        args.max_calls = int(defs["max_calls"])
    if args.max_gpu_hours is None:
        args.max_gpu_hours = float(defs["max_gpu_hours"])

    cap_calls = int(defs["max_calls"])
    cap_gpu_h = float(defs["max_gpu_hours"])
    if args.max_calls < 0:
        raise ValueError(f"--max-calls must be >= 0, got {args.max_calls}")
    if args.max_gpu_hours < 0.0:
        raise ValueError(f"--max-gpu-hours must be >= 0, got {args.max_gpu_hours}")
    if args.prior_track_calls_spent < 0:
        raise ValueError(f"--prior-track-calls-spent must be >= 0, got {args.prior_track_calls_spent}")
    if args.prior_gpu_hours_spent < 0.0:
        raise ValueError(f"--prior-gpu-hours-spent must be >= 0, got {args.prior_gpu_hours_spent}")
    if (args.prior_track_calls_spent + args.max_calls) > cap_calls and not args.allow_above_cap:
        raise SystemExit(
            f"Refusing prior({args.prior_track_calls_spent}) + --max-calls({args.max_calls}) > "
            f"Track {args.track!r} #12 cap {cap_calls} (pass --allow-above-cap only with authorization)."
        )
    if (args.prior_gpu_hours_spent + args.max_gpu_hours) > cap_gpu_h + 1.0e-9 and not args.allow_above_cap:
        raise SystemExit(
            f"Refusing prior({args.prior_gpu_hours_spent}) + --max-gpu-hours({args.max_gpu_hours}) > "
            f"Track {args.track!r} #12 GPU-h cap {cap_gpu_h} (pass --allow-above-cap only with authorization)."
        )

    out_json = args.out_json if args.out_json is not None else Path(defs["out_json"])
    if args.num_shards > 1 and args.out_json is None:
        out_json = out_json.with_name(f"{out_json.stem}.shard{args.shard_idx}of{args.num_shards}.json")
    jsonl_path = args.checkpoint_jsonl if args.checkpoint_jsonl is not None else out_json.with_suffix(".jsonl")
    cache_dir: Path | None = None if args.no_cache else (args.cache_dir or Path(defs["cache_dir"]))

    _, raw_cands, queue_sha = load_and_validate_blind_queue(args.queue_json)
    ordered_cands = order_candidates(raw_cands, priority_order=bool(args.priority_order))
    if args.max_candidates is not None:
        ordered_cands = ordered_cands[: max(0, int(args.max_candidates))]
    shard_pairs = select_shard(ordered_cands, shard_idx=int(args.shard_idx), num_shards=int(args.num_shards))
    selected_uuids = [str(c["candidate_uuid"]) for _, c in shard_pairs]

    opt_mode = str(args.optimizer).lower().strip()
    ep_opt_mode = str(args.endpoint_optimizer).lower().strip()
    if args.trust_bohr_init is None:
        args.trust_bohr_init = 0.12 if opt_mode == "prfo_v4" else (0.10 if opt_mode == "geometric_tric" else 0.08)
    if args.recompute_hessian_every is None:
        args.recompute_hessian_every = 10 if opt_mode == "prfo_v4" else 18
    final_hess_on_fail = not bool(args.no_final_hessian_on_fail)

    method_label = (
        f"{args.xc}/{args.basis}"
        if args.track == "gpu4pyscf"
        else f"{args.gqc_method}/{args.basis}"
    )
    seed_modes_sha = file_sha256(args.seed_modes_npz) if (args.seed_modes_npz is not None and args.seed_modes_npz.is_file()) else None
    fingerprint = make_resume_fingerprint(
        queue_sha256=queue_sha,
        track=args.track,
        method=method_label,
        basis=args.basis,
        hessian_method=args.hessian_method,
        lanczos_m=int(args.lanczos_m),
        connectivity_steps=int(args.connectivity_steps),
        ts_nu2_min_cm1=float(args.ts_nu2_min_cm1),
        min_imag_tol_cm1=float(args.min_imag_tol_cm1),
        max_endpoint_grad_rms_meh=float(args.max_endpoint_grad_rms_meh),
        max_candidates=args.max_candidates,
        priority_order=bool(args.priority_order),
        max_prfo_steps=int(args.max_prfo_steps),
        trust_bohr_init=float(args.trust_bohr_init),
        recompute_hessian_every=int(args.recompute_hessian_every),
        eps_bohr=float(args.hess_delta_bohr),
        use_analytic_hvp=not bool(args.no_analytic_hvp),
        conv_tol=float(args.conv_tol),
        max_cycle=int(args.max_cycle),
        seed_modes_sha256=seed_modes_sha,
        grid_level=int(args.grid_level) if args.track == "gpu4pyscf" else None,
        grid_response=bool(args.grid_response) if args.track == "gpu4pyscf" else None,
        density_fit=bool(args.density_fit) if args.track == "gpu4pyscf" else None,
        gqc_density_fitting=str(args.gqc_density_fitting) if args.track == "generativeqc" else None,
        precision=str(args.precision) if args.track == "generativeqc" else None,
        force_uks=bool(args.force_uks) if args.track == "generativeqc" else None,
        basis_representation=str(args.basis_representation) if args.track == "generativeqc" else None,
        optimizer=opt_mode,
        final_hessian_on_fail=final_hess_on_fail,
        certify_rerouted_endpoints=bool(args.certify_rerouted_endpoints),
        endpoint_optimizer=ep_opt_mode,
    )
    thresholds = {
        "ts_grad_rms_meh_max": STRICT_TS_GRAD_RMS_EH_BOHR * 1000.0,
        "ts_grad_max_meh_max": STRICT_TS_GRAD_MAX_EH_BOHR * 1000.0,
        "ts_nu1_max_cm1": STRICT_TS_NU1_MAX_CM1,
        "ts_nu2_min_cm1": float(args.ts_nu2_min_cm1),
        "r_grad_rms_meh_max": float(args.max_endpoint_grad_rms_meh),
        "p_grad_rms_meh_max": float(args.max_endpoint_grad_rms_meh),
        "min_imag_tol_cm1": float(args.min_imag_tol_cm1),
        "require_one_R": True,
        "require_connects_discovered_r": True,
        "require_connects_discovered_p": True,
        "require_positive_barriers": True,
        "connectivity_steps": int(args.connectivity_steps),
    }

    if args.dry_run:
        plan = {
            "dry_run": True,
            "track": args.track,
            "method": method_label,
            "hessian_method": args.hessian_method,
            "lanczos_m": int(args.lanczos_m),
            "queue_json": str(args.queue_json),
            "queue_sha256": queue_sha,
            "n_queue_total": len(raw_cands),
            "n_after_prefix": len(ordered_cands),
            "shard_idx": int(args.shard_idx),
            "num_shards": int(args.num_shards),
            "n_shard_candidates": len(shard_pairs),
            "selected_candidate_uuids": selected_uuids,
            "max_calls": int(args.max_calls),
            "max_gpu_hours": float(args.max_gpu_hours),
            "cache_dir": str(cache_dir) if cache_dir else None,
            "out_json": str(out_json),
            "checkpoint_jsonl": str(jsonl_path),
            "priority_order": bool(args.priority_order),
            "endpoint_optimizer": ep_opt_mode,
            "cross_fallback_allowed": False,
            "thresholds": thresholds,
            "resume_fingerprint": fingerprint,
        }
        print(json.dumps(json_sanitize(plan), indent=2, allow_nan=False))
        return 0

    if args.track == "generativeqc" and (not args.cpu_only) and str(args.device).lower().startswith("cuda"):
        os.environ.setdefault("GENERATIVEQC_CUDA_AUTO_FETCH", "0")
        check_libcudart_available()

    seed_modes_map = load_seed_modes_npz(args.seed_modes_npz)
    resumed_map: dict[str, dict[str, Any]] = {}
    resumed_stats = _empty_resumed_stats()
    has_header = False
    if args.resume and jsonl_path.is_file():
        resumed_map, resumed_stats, has_header = load_resume_jsonl(jsonl_path, fingerprint)
    elif jsonl_path.is_file() and not args.resume:
        jsonl_path.unlink()
    if not has_header:
        _append_jsonl_record(
            jsonl_path,
            {
                "_type": SHARD_META_TYPE,
                "fingerprint": fingerprint,
                "shard_idx": int(args.shard_idx),
                "num_shards": int(args.num_shards),
                "started_utc": utc_now_iso(),
            },
        )

    resumed_calls = int(resumed_stats["calls"])
    resumed_gpu_sec = float(resumed_stats["gpu_sec"])
    run_call_budget = max(0, int(args.max_calls) - resumed_calls)
    max_gpu_sec = max(0.0, float(args.max_gpu_hours) * 3600.0 - resumed_gpu_sec)

    if oracle_override is not None:
        oracle = oracle_override
    else:
        oracle = build_track_oracle(args, cache_dir=cache_dir, max_calls=run_call_budget)
    assert_single_engine_no_cross_fallback(oracle, expected_track=args.track)

    t_start = time.monotonic()
    verdicts: list[dict[str, Any]] = []
    any_budget_hit = False
    try:
        for rank, cand in shard_pairs:
            u = str(cand["candidate_uuid"])
            if u in resumed_map:
                verdicts.append(resumed_map[u])
                continue

            cur_snap = _snapshot_with_gpu(oracle)
            used_calls_now = int(round(cur_snap["total_calls"]))
            elapsed_now = time.monotonic() - t_start
            used_gpu_sec_now = max(float(cur_snap["_total_gpu_sec"]), elapsed_now)
            if used_calls_now >= run_call_budget:
                m_cur, _ = _oracle_provenance(oracle, args.track)
                v_skip = make_skipped_budget_verdict(
                    cand,
                    priority_rank=rank,
                    shard_idx=int(args.shard_idx),
                    track=args.track,
                    engine_name=str(oracle.name),
                    engine_method=m_cur,
                    reason="budget_exhausted",
                    optimizer=opt_mode,
                    endpoint_optimizer=ep_opt_mode,
                )
                verdicts.append(v_skip)
                any_budget_hit = True
                _append_jsonl_record(jsonl_path, {"_type": SHARD_VERDICT_TYPE, "verdict": v_skip})
                continue
            if used_gpu_sec_now >= max_gpu_sec and max_gpu_sec >= 0.0:
                m_cur, _ = _oracle_provenance(oracle, args.track)
                v_skip = make_skipped_budget_verdict(
                    cand,
                    priority_rank=rank,
                    shard_idx=int(args.shard_idx),
                    track=args.track,
                    engine_name=str(oracle.name),
                    engine_method=m_cur,
                    reason="gpu_hours_exhausted",
                    optimizer=opt_mode,
                    endpoint_optimizer=ep_opt_mode,
                )
                verdicts.append(v_skip)
                any_budget_hit = True
                _append_jsonl_record(jsonl_path, {"_type": SHARD_VERDICT_TYPE, "verdict": v_skip})
                continue

            v = audit_single_candidate(
                oracle,
                cand,
                expected_track=args.track,
                priority_rank=rank,
                shard_idx=int(args.shard_idx),
                hessian_method=args.hessian_method,
                lanczos_m=int(args.lanczos_m),
                seed_modes_map=seed_modes_map,
                max_prfo_steps=int(args.max_prfo_steps),
                connectivity_steps=int(args.connectivity_steps),
                trust_bohr_init=float(args.trust_bohr_init),
                recompute_hessian_every=int(args.recompute_hessian_every),
                eps_bohr=float(args.hess_delta_bohr),
                grid_response=bool(args.grid_response) if args.track == "gpu4pyscf" else None,
                use_analytic_hvp=not bool(args.no_analytic_hvp),
                ts_nu2_min_cm1=float(args.ts_nu2_min_cm1),
                min_imag_tol_cm1=float(args.min_imag_tol_cm1),
                max_endpoint_grad_rms_meh=float(args.max_endpoint_grad_rms_meh),
                optimizer=opt_mode,
                final_hessian_on_fail=final_hess_on_fail,
                certify_rerouted_endpoints=bool(args.certify_rerouted_endpoints),
                endpoint_optimizer=ep_opt_mode,
            )
            verdicts.append(v)
            if bool(v.get("budget_exhausted")):
                any_budget_hit = True
            _append_jsonl_record(jsonl_path, {"_type": SHARD_VERDICT_TYPE, "verdict": v})
            print(
                f"  [AUDIT {args.track} {rank}] uuid={u[:8]} pass={v['passed_full_certification']} "
                f"reason={v['failure_reason']} calls={v['dft_calls_uncached']} "
                f"wall={v['wall_sec']}s",
                flush=True,
            )
        getter_acc = getattr(oracle, "get_accounting", None)
        raw_acc = dict(getter_acc()) if callable(getter_acc) else {}
        snap_end = _snapshot_with_gpu(oracle)
        _, prov_end = _oracle_provenance(oracle, args.track)
        prov_end["rdkit_available"] = _rdkit_available()
    finally:
        if oracle_override is None and hasattr(oracle, "close"):
            oracle.close()  # type: ignore[attr-defined]

    total_uncached_this_run = int(round(snap_end["total_calls"]))
    total_gpu_this_run = float(snap_end["_total_gpu_sec"])
    n_passed = sum(
        1 for v in verdicts if v.get("passed_full_certification") is True and not bool(v.get("budget_exhausted"))
    )
    n_budget = sum(1 for v in verdicts if bool(v.get("budget_exhausted")))
    n_failed = len(verdicts) - n_passed - n_budget

    report: dict[str, Any] = {
        "schema": ANON_VERDICTS_SCHEMA,
        "issue": "#12 (Gate V3-G2 blinded dual-track DFT audit)",
        "track": args.track,
        "method": method_label,
        "basis": args.basis,
        "hessian_method": args.hessian_method,
        "lanczos_m": int(args.lanczos_m),
        "queue_sha256": queue_sha,
        "resume_fingerprint": fingerprint,
        "thresholds": thresholds,
        "cross_fallback_allowed": False,
        "dry_run": False,
        "budget_exhausted": bool(any_budget_hit),
        "sharding": {
            "merged": False,
            "shard_idx": int(args.shard_idx),
            "num_shards": int(args.num_shards),
        },
        "n_verdicts": len(verdicts),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_budget_exhausted": n_budget,
        "n_resumed_candidates": len(resumed_map),
        "selected_candidate_uuids": selected_uuids,
        "accounting": {
            "total_calls": int(raw_acc.get("total_calls", total_uncached_this_run)) + int(resumed_calls),
            "uncached_calls": total_uncached_this_run + int(resumed_calls),
            "uncached_calls_this_run": total_uncached_this_run,
            "resumed_calls": int(resumed_calls),
            "prior_track_calls_spent": int(args.prior_track_calls_spent),
            "cumulative_track_calls": int(args.prior_track_calls_spent) + total_uncached_this_run + int(resumed_calls),
            "max_calls": int(args.max_calls),
            "n_hessian_calls": int(raw_acc.get("n_hessian_calls", snap_end["n_hessian_calls"])) + int(resumed_stats["hessian_calls"]),
            "n_hvp_calls": int(raw_acc.get("n_hvp_calls", snap_end["n_hvp_calls"])) + int(resumed_stats["hvp_calls"]),
            "n_cache_hits": int(raw_acc.get("n_cache_hits", snap_end["n_cache_hits"])) + int(resumed_stats["cache_hits"]),
            "n_failures": int(raw_acc.get("n_failures", 0)),
            "total_gpu_sec": round(total_gpu_this_run + float(resumed_gpu_sec), 6),
            "cold_call_sec": raw_acc.get("cold_call_sec"),
            "warm_call_sec_mean": raw_acc.get("warm_call_sec_mean"),
            "max_gpu_hours": float(args.max_gpu_hours),
        },
        "provenance": prov_end,
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(repo_root),
        "wall_sec": round((time.monotonic() - t_start) + float(resumed_stats["wall_sec"]), 3),
        "finished_utc": utc_now_iso(),
        "verdicts": verdicts,
    }
    digest = atomic_write_json(out_json, report, write_sha256=True)
    print(
        f"=== [V3-2 DONE {args.track}] shard={args.shard_idx}/{args.num_shards} "
        f"verdicts={len(verdicts)} passed={n_passed} failed={n_failed} budget={n_budget} "
        f"calls={report['accounting']['uncached_calls']}/{args.max_calls} "
        f"sha256={digest[:12]} -> {out_json} ===",
        flush=True,
    )
    return 0


def main() -> int:
    return run_audit()


if __name__ == "__main__":
    raise SystemExit(main())
