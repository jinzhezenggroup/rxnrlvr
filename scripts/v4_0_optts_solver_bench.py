#!/usr/bin/env python3
"""V4-0: OptTS solver replay benchmark & online GFN2 GAD/connectivity sweep.

Two strictly separated modes (all outputs written exclusively under ``--out-dir``):

1. ``--mode dft_replay`` (torch-free; runnable in ``xtbflow-qc``):
   Reads the frozen anonymous queue ``v3_1_blind_dft_queue_anon.json`` and anonymous
   Track A verdicts ``v3_2_anon_verdicts_gpu4pyscf.json`` (STRICTLY refuses any
   ``mapping_key`` / ``arm_mapping`` file or ``uuid_to_members`` payload). Selects
   ``optts_non_converged`` candidates (default ``16`` stratified across
   ``ts_grad_rms_meh`` quartiles, plus ``--n-pass-sanity 2`` already-passed entries)
   and compares ``prfo`` (reusing archived v3 verdict by default), ``prfo_v4``, and
   ``geometric_tric`` on Track A (``GPU4PySCF``, ``wB97X/def2-SVP``,
   ``grid_response=True``, ``density_fit=False`` by default, zero cross-fallback).
   Never mixes ``density_fit=True`` with ``density_fit=False`` cached verdicts or caches.

2. ``--mode xtb_gad_sweep`` (runnable in ``xtbflow`` with ``tblite`` / ``torch``):
   Evaluates fixed ``x0`` proposals on ``dev15`` (from ``--fixed-x0-json`` or sampled
   once from ``Frozen_SFT`` ``--ckpt``) across a grid of
   ``(gad_steps, irc_steps, lbfgs_finish_steps)`` using the upgraded
   ``MatrixFreeSaddleVerifier`` (``best_v`` snapshot, ``prefer_negative_curvature=True``,
   active-only bidirectional descent, optional L-BFGS endpoint finish), reporting
   ``verified_one_R``, ``stationary_ok`` (2.5/5.0 mEh/bohr), unique channels,
   bridging-H artifact counts, and exact same-parent channel merging/splitting counts
   between early and late configs (Issue #14).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import itertools
import json
import math
import multiprocessing as mp
import re
import socket
import sys
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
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
    covalent_adjacency,
    mw_mode_to_cart,
)
from rxnrlvr.io_utils import (
    assert_no_blind_key_fields,
    assert_not_mapping_key_path as _io_assert_not_mapping_key_path,
    atomic_write_json as _io_atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_bytes,
)
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleBudgetExceededError,
    OracleCapabilities,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.qct.dynamics import atomic_masses_au, project_tr_rot_basis
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE_JSON = default_data_dir() / "runs" / "v3_1" / "blind_queue" / "v3_1_blind_dft_queue_anon.json"
DEFAULT_VERDICTS_JSON = default_data_dir() / "runs" / "v3_2_gpu4pyscf" / "v3_2_anon_verdicts_gpu4pyscf.json"
DEFAULT_DEV_NPZ = default_data_dir() / "frozen_v3" / "dev_hypothesis_radicals.npz"
DEFAULT_SFT_CKPT = default_data_dir() / "runs" / "v3_1" / "arm_A" / "ckpt_final.pt"
DEFAULT_OUT_DIR = default_data_dir() / "v4" / "solver_bench"

BLIND_QUEUE_SCHEMA = "blind-quantum-audit-queue/v1"
FORBIDDEN_NAME_TOKENS: tuple[str, ...] = ("mapping_key", "arm_mapping")
FORBIDDEN_TOP_KEYS: frozenset[str] = frozenset(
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
FORBIDDEN_CAND_KEY_RE = re.compile(
    r"(?:^|_)(?:arm|arms|ckpt|checkpoint|checkpoints|method|model|policy|provenance|seed|members|mapping)(?:$|_)"
)

# Strict #12 certification thresholds (identical to v3_2_blind_dft_audit.py)
STRICT_TS_GRAD_RMS_EH_BOHR = 1.0e-3
STRICT_TS_GRAD_MAX_EH_BOHR = 2.5e-3
STRICT_TS_NU1_MAX_CM1 = -50.0
STRICT_TS_NU2_MIN_CM1 = 0.0
STRICT_ENDPOINT_GRAD_RMS_MEH = 1.5
STRICT_MIN_IMAG_TOL_CM1 = 0.0

VALID_SOLVERS: tuple[str, ...] = ("prfo", "prfo_v4", "geometric_tric")


# ---------------------------------------------------------------------------
# Strict JSON, hashing, and anti-leak blinding helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha(repo_root: Path) -> str:
    return safe_git_sha(repo_root)


def json_sanitize(obj: Any) -> Any:
    return sanitize_json_obj(obj)


def atomic_write_json(path: Path, payload: Any, *, write_sha256: bool = False) -> str:
    return _io_atomic_write_json(path, payload, write_sha256=write_sha256)


def write_sha256_sidecar(target_path: Path, digest: str) -> Path:
    sidecar = Path(f"{target_path}.sha256")
    tmp = sidecar.with_name(f".{sidecar.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    try:
        with tmp.open("wb") as fh:
            fh.write(f"{digest}  {target_path.name}\n".encode("utf-8"))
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


def assert_not_mapping_key_path(path: Path) -> None:
    _io_assert_not_mapping_key_path(Path(path.name), context="v4_0_optts_solver_bench")
    try:
        rname = path.resolve().name
        if rname != path.name:
            _io_assert_not_mapping_key_path(Path(rname), context="v4_0_optts_solver_bench")
    except OSError:
        pass


def load_anon_queue(queue_path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    assert_not_mapping_key_path(queue_path)
    if not queue_path.is_file():
        raise FileNotFoundError(f"Anonymous queue JSON not found: {queue_path}")
    raw = queue_path.read_bytes()
    q_sha = sha256_bytes(raw)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Queue JSON must be an object: {queue_path}")
    if data.get("schema") != BLIND_QUEUE_SCHEMA:
        raise ValueError(f"Unexpected queue schema {data.get('schema')!r}; expected {BLIND_QUEUE_SCHEMA!r}")
    bad_top = sorted(FORBIDDEN_TOP_KEYS.intersection(data.keys()))
    if bad_top:
        raise ValueError(f"Refusing queue containing forbidden mapping-key fields: {bad_top}")
    assert_no_blind_key_fields(data, context=str(queue_path))
    cands = data.get("candidates")
    if not isinstance(cands, list):
        raise ValueError("Queue JSON missing 'candidates' list")
    by_uuid: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(cands):
        if not isinstance(c, dict):
            raise ValueError(f"Candidate[{idx}] is not an object")
        bad_c = sorted(str(k) for k in c.keys() if FORBIDDEN_CAND_KEY_RE.search(str(k).lower()))
        if bad_c:
            raise ValueError(f"Refusing candidate[{idx}] containing forbidden keys: {bad_c}")
        u = str(c["candidate_uuid"])
        if u in by_uuid:
            raise ValueError(f"Duplicate candidate_uuid {u!r}")
        charge = c.get("charge")
        uhf = c.get("uhf")
        if not isinstance(charge, (int, float)) or isinstance(charge, bool) or not math.isfinite(float(charge)):
            raise ValueError(f"Candidate {u} missing explicit finite charge")
        if not isinstance(uhf, int) or isinstance(uhf, bool) or uhf < 0:
            raise ValueError(f"Candidate {u} missing explicit non-negative int uhf")
        by_uuid[u] = c
    return by_uuid, q_sha


def load_anon_verdicts(verdicts_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    assert_not_mapping_key_path(verdicts_path)
    if not verdicts_path.is_file():
        raise FileNotFoundError(f"Anonymous verdicts JSON not found: {verdicts_path}")
    raw = verdicts_path.read_bytes()
    v_sha = sha256_bytes(raw)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Verdicts JSON must be an object: {verdicts_path}")
    bad_top = sorted(FORBIDDEN_TOP_KEYS.intersection(data.keys()))
    if bad_top:
        raise ValueError(f"Refusing verdicts containing forbidden fields: {bad_top}")
    assert_no_blind_key_fields(data, context=str(verdicts_path))
    rows = data.get("verdicts")
    if not isinstance(rows, list):
        raise ValueError("Verdicts JSON missing 'verdicts' list")
    by_uuid = {str(v["candidate_uuid"]): v for v in rows if isinstance(v, dict) and "candidate_uuid" in v}
    return data, by_uuid, v_sha


def _safe_float(val: Any, default: float = float("inf")) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _summary_stats(vals: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(len(clean)),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _parse_int_list(spec: str) -> list[int]:
    vals = [int(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integer list, got {spec!r}")
    return vals


# ---------------------------------------------------------------------------
# Mode 1: dft_replay (anonymous Track A optts_non_converged benchmark)
# ---------------------------------------------------------------------------


def select_replay_candidates(
    verdicts_by_uuid: dict[str, dict[str, Any]],
    queue_by_uuid: dict[str, dict[str, Any]],
    *,
    max_candidates: int = 16,
    selection: str = "quartiles",
    n_pass_sanity: int = 2,
) -> list[dict[str, Any]]:
    """Select deterministic subset of ``optts_non_converged`` (+ optional passed sanity) rows."""
    nc_items: list[tuple[float, str, dict[str, Any]]] = []
    pass_items: list[tuple[int, str, dict[str, Any]]] = []
    for u, v in verdicts_by_uuid.items():
        if u not in queue_by_uuid:
            continue
        if bool(v.get("budget_exhausted")):
            continue
        if v.get("failure_reason") == "optts_non_converged":
            g_sort = _safe_float(v.get("ts_grad_rms_meh"), default=float("inf"))
            if not math.isfinite(g_sort):
                g_init = _safe_float(queue_by_uuid[u].get("gfn2_grad_rms_eh_bohr"), default=float("inf"))
                g_sort = g_init * 1000.0 if math.isfinite(g_init) else float("inf")
            nc_items.append((g_sort, u, v))
        elif v.get("passed_full_certification") is True:
            pr = int(v.get("priority_rank", 10**9)) if v.get("priority_rank") is not None else 10**9
            pass_items.append((pr, u, v))

    nc_items.sort(key=lambda t: (t[0], t[1]))
    pass_items.sort(key=lambda t: (t[0], t[1]))

    target_n = min(max(0, int(max_candidates)), len(nc_items))
    selected_nc: list[dict[str, Any]] = []
    sel_mode = str(selection).lower().strip()
    if sel_mode == "sorted_grad" or target_n >= len(nc_items) or target_n == 0:
        for g_val, u, v in nc_items[:target_n]:
            selected_nc.append({"candidate_uuid": u, "group": "nc_replay", "bin": "all", "sort_grad_meh": g_val, "v3_verdict": v})
    elif sel_mode == "quartiles":
        # Partition sorted nc_items into 4 contiguous quartile buckets and pick evenly
        n_tot = len(nc_items)
        buckets: list[list[tuple[float, str, dict[str, Any]]]] = [[] for _ in range(4)]
        for idx, item in enumerate(nc_items):
            q_idx = min(3, (idx * 4) // max(n_tot, 1))
            buckets[q_idx].append(item)
        base_k, rem = divmod(target_n, 4)
        quotas = [base_k + (1 if i < rem else 0) for i in range(4)]
        chosen_uuids: set[str] = set()
        for q_idx, bucket in enumerate(buckets):
            take = min(quotas[q_idx], len(bucket))
            if take <= 0:
                continue
            # Evenly spaced representatives inside each quartile
            if take == 1:
                picks = [len(bucket) // 2]
            else:
                picks = sorted({int(round(j * (len(bucket) - 1) / (take - 1))) for j in range(take)})
            for pi in picks:
                g_val, u, v = bucket[pi]
                if u not in chosen_uuids:
                    chosen_uuids.add(u)
                    selected_nc.append(
                        {
                            "candidate_uuid": u,
                            "group": "nc_replay",
                            "bin": f"Q{q_idx + 1}",
                            "sort_grad_meh": g_val,
                            "v3_verdict": v,
                        }
                    )
        # Backfill deterministically if any bucket was short
        if len(selected_nc) < target_n:
            for g_val, u, v in nc_items:
                if u in chosen_uuids:
                    continue
                chosen_uuids.add(u)
                selected_nc.append(
                    {"candidate_uuid": u, "group": "nc_replay", "bin": "backfill", "sort_grad_meh": g_val, "v3_verdict": v}
                )
                if len(selected_nc) >= target_n:
                    break
    elif sel_mode == "fixed_bins":
        edges = [(0.0, 2.0, "[0,2)"), (2.0, 4.0, "[2,4)"), (4.0, 8.0, "[4,8)"), (8.0, float("inf"), "[8,inf)")]
        buckets_f: list[list[tuple[float, str, dict[str, Any]]]] = [[] for _ in edges]
        for item in nc_items:
            g_val = item[0]
            for bi, (lo, hi, _) in enumerate(edges):
                if lo <= g_val < hi or (bi == len(edges) - 1 and g_val >= lo):
                    buckets_f[bi].append(item)
                    break
        base_k, rem = divmod(target_n, len(edges))
        quotas = [base_k + (1 if i < rem else 0) for i in range(len(edges))]
        chosen_uuids = set()
        for bi, bucket in enumerate(buckets_f):
            for g_val, u, v in bucket[: quotas[bi]]:
                chosen_uuids.add(u)
                selected_nc.append(
                    {"candidate_uuid": u, "group": "nc_replay", "bin": edges[bi][2], "sort_grad_meh": g_val, "v3_verdict": v}
                )
        if len(selected_nc) < target_n:
            for g_val, u, v in nc_items:
                if u in chosen_uuids:
                    continue
                chosen_uuids.add(u)
                selected_nc.append(
                    {"candidate_uuid": u, "group": "nc_replay", "bin": "backfill", "sort_grad_meh": g_val, "v3_verdict": v}
                )
                if len(selected_nc) >= target_n:
                    break
    else:
        raise ValueError(f"Unknown --selection {selection!r}; expected 'quartiles', 'fixed_bins', or 'sorted_grad'.")

    selected_pass: list[dict[str, Any]] = []
    for _pr, u, v in pass_items[: max(0, int(n_pass_sanity))]:
        g_val = _safe_float(v.get("ts_grad_rms_meh"), default=0.0)
        selected_pass.append(
            {"candidate_uuid": u, "group": "pass_sanity", "bin": "pass", "sort_grad_meh": g_val, "v3_verdict": v}
        )
    return selected_nc + selected_pass


def _expected_p_key(cand: dict[str, Any], z: np.ndarray, charge: float, uhf: int) -> str | None:
    n = len(z)
    b_p_raw = cand.get("b_p_discovered")
    if b_p_raw is not None:
        bp = np.asarray(b_p_raw, dtype=np.float64)
        if bp.shape == (n, n) and bool(np.all(np.isfinite(bp))):
            adj_p = (0.5 * (bp + bp.T) > 0.5).astype(np.int8)
            np.fill_diagonal(adj_p, 0)
            key_p, _ = canonical_graph_key(z, adj_p, charge=charge, uhf=uhf)
            return key_p
    p_raw = cand.get("p_coords_ang")
    if p_raw is not None:
        pa = np.asarray(p_raw, dtype=np.float64)
        if pa.shape == (n, 3) and bool(np.all(np.isfinite(pa))):
            key_p, _ = canonical_graph_key(z, covalent_adjacency(z, pa), charge=charge, uhf=uhf)
            return key_p
    return None


def _run_one_dft_replay(
    oracle: QuantumOracle,
    cand: dict[str, Any],
    *,
    solver: str,
    max_prfo_steps: int,
    connectivity_steps: int,
    grid_response: bool,
    final_hessian_on_fail: bool,
    seed_target_mode: bool,
    certify_rerouted_endpoints: bool,
    group: str,
    bin_label: str,
    density_fit: bool,
    endpoint_optimizer: str = "lbfgs",
) -> dict[str, Any]:
    """Run one solver on one anonymous candidate with identical strict #12 pass/fail gates."""
    ep_opt_mode = str(endpoint_optimizer).lower().strip()
    if ep_opt_mode not in ("lbfgs", "geometric_tric"):
        raise ValueError(
            f"Unknown endpoint_optimizer {endpoint_optimizer!r}; expected 'lbfgs' or 'geometric_tric'."
        )
    assert_single_engine_no_cross_fallback(oracle, expected_track="gpu4pyscf")
    acc0 = _oracle_accounting_snapshot(oracle)
    t0 = time.monotonic()

    u = str(cand["candidate_uuid"])
    z = np.asarray(cand["atomic_numbers"], dtype=np.int64)
    n = int(len(z))
    q = float(cand["charge"])
    uhf = int(cand["uhf"])
    r_ang = np.asarray(cand["r_coords_ang"], dtype=np.float64).reshape(n, 3)
    ts_ang = np.asarray(cand["ts_coords_ang"], dtype=np.float64).reshape(n, 3)
    adj_r = covalent_adjacency(z, r_ang)
    key_r_exp, _ = canonical_graph_key(z, adj_r, charge=q, uhf=uhf)
    key_p_exp = _expected_p_key(cand, z, q, uhf)
    disc_chan = cand.get("canonical_channel_key")

    seed_vecs_mw: np.ndarray | None = None
    v1_raw = cand.get("v1_mw_unit")
    if v1_raw is not None:
        arr = np.asarray(v1_raw, dtype=np.float64).reshape(-1)
        if arr.size == 3 * n and bool(np.all(np.isfinite(arr))):
            nrm = float(np.linalg.norm(arr))
            if nrm > 1.0e-12:
                seed_vecs_mw = (arr / nrm)[:, None]

    gfn2_grms = cand.get("gfn2_grad_rms_eh_bohr")
    gfn2_grms_meh = float(gfn2_grms) * 1000.0 if (gfn2_grms is not None and math.isfinite(float(gfn2_grms))) else None

    def _finish(payload: dict[str, Any]) -> dict[str, Any]:
        acc1 = _oracle_accounting_snapshot(oracle)
        total_delta = int(round(acc1["total_calls"] - acc0["total_calls"]))
        hess_delta = int(round(acc1["n_hessian_calls"] - acc0["n_hessian_calls"]))
        cache_delta = int(round(acc1["n_cache_hits"] - acc0["n_cache_hits"]))
        payload.update(
            {
                "candidate_uuid": u,
                "reactant_id": str(cand.get("reactant_id", "")),
                "n_atoms": n,
                "charge": q,
                "uhf": uhf,
                "group": group,
                "bin": bin_label,
                "solver": solver,
                "endpoint_optimizer": ep_opt_mode,
                "density_fit": bool(density_fit),
                "reused_cached_verdict": False,
                "gfn2_grad_rms_meh": gfn2_grms_meh,
                "ef_calls_uncached": max(0, total_delta - hess_delta),
                "hessian_calls_uncached": hess_delta,
                "total_calls_uncached": total_delta,
                "cache_hits": cache_delta,
                "wall_sec": round(time.monotonic() - t0, 3),
                "finished_utc": utc_now_iso(),
            }
        )
        return payload

    mol_ts_init = MoleculeInput(z, ts_ang, charge=q, uhf=uhf)
    hess_method_ts = "analytic"
    try:
        if solver == "geometric_tric":
            prfo, hess_method_ts = _geometric_tric_optimize_saddle(
                oracle,
                mol_ts_init,
                hessian_method="analytic",
                seed_vecs_mw=seed_vecs_mw,
                grid_response=bool(grid_response),
                max_steps=int(max_prfo_steps),
                grad_rms_tol=STRICT_TS_GRAD_RMS_EH_BOHR,
                grad_max_tol=STRICT_TS_GRAD_MAX_EH_BOHR,
                trust_bohr_init=0.10,
                trust_max=0.30,
                ts_nu2_min_cm1=STRICT_TS_NU2_MIN_CM1,
                final_hessian_on_fail=bool(final_hessian_on_fail),
            )
        elif solver == "prfo_v4":
            prfo, hess_method_ts = _prfo_optimize_saddle_pluggable(
                oracle,
                mol_ts_init,
                hessian_method="analytic",
                hessian_fn=None,
                seed_hessian_mw=None,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=10,
                use_analytic_hvp=False,
                grid_response=bool(grid_response),
                max_steps=int(max_prfo_steps),
                grad_rms_tol=STRICT_TS_GRAD_RMS_EH_BOHR,
                grad_max_tol=STRICT_TS_GRAD_MAX_EH_BOHR,
                trust_bohr_init=0.12,
                recompute_hessian_every=10,
                eps_bohr=2.0e-3,
                ts_nu2_min_cm1=STRICT_TS_NU2_MIN_CM1,
                optimizer="prfo_v4",
                final_hessian_on_fail=bool(final_hessian_on_fail),
                seed_target_mode=bool(seed_target_mode),
            )
        elif solver == "prfo":
            prfo, hess_method_ts = _prfo_optimize_saddle_pluggable(
                oracle,
                mol_ts_init,
                hessian_method="analytic",
                hessian_fn=None,
                seed_hessian_mw=None,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=10,
                use_analytic_hvp=False,
                grid_response=bool(grid_response),
                max_steps=int(max_prfo_steps),
                grad_rms_tol=STRICT_TS_GRAD_RMS_EH_BOHR,
                grad_max_tol=STRICT_TS_GRAD_MAX_EH_BOHR,
                trust_bohr_init=0.08,
                recompute_hessian_every=18,
                eps_bohr=2.0e-3,
                ts_nu2_min_cm1=STRICT_TS_NU2_MIN_CM1,
                optimizer="prfo",
                final_hessian_on_fail=bool(final_hessian_on_fail),
                seed_target_mode=False,
            )
        else:
            raise ValueError(f"Unsupported solver {solver!r}")
        if bool(getattr(prfo, "budget_exhausted", False)):
            raise OracleBudgetExceededError(f"{solver} budget exhausted")
    except OracleBudgetExceededError:
        return _finish(
            {
                "passed_full_certification": False,
                "rerouted_certified": False,
                "budget_exhausted": True,
                "optts_converged": False,
                "ts_is_index1": False,
                "curvature_unconfirmed": False,
                "is_one_R": False,
                "connects_p": False,
                "failure_reason": "budget_exhausted",
                "steps_done": 0,
                "optts_calls_total": 0,
                "init_grad_rms_meh": None,
                "min_grad_rms_meh": None,
                "final_grad_rms_meh": None,
                "final_grad_max_meh": None,
                "ts_nu1_cm1": None,
                "ts_nu2_cm1": None,
            }
        )

    init_g_meh = float(getattr(prfo, "init_grad_rms_eh_bohr", float("nan"))) * 1000.0
    min_g_meh = float(getattr(prfo, "min_grad_rms_eh_bohr", float("nan"))) * 1000.0
    fin_g_meh = float(prfo.grad_rms_eh_bohr) * 1000.0
    fin_gmax_meh = float(prfo.grad_max_eh_bohr) * 1000.0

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
    nu2_ok = bool(is_diatomic_full or (np.isfinite(prfo.nu2_cm1) and prfo.nu2_cm1 > STRICT_TS_NU2_MIN_CM1))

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
    if not ts_ok:
        if not np.isfinite(prfo.energy_eh):
            reason = "scf_fail"
        elif not prfo.converged:
            reason = "optts_non_converged"
        elif not (
            np.isfinite(prfo.grad_rms_eh_bohr)
            and prfo.grad_rms_eh_bohr <= STRICT_TS_GRAD_RMS_EH_BOHR
            and np.isfinite(prfo.grad_max_eh_bohr)
            and prfo.grad_max_eh_bohr <= STRICT_TS_GRAD_MAX_EH_BOHR
        ):
            reason = "ts_grad_above_tol"
        elif not (np.isfinite(prfo.nu1_cm1) and prfo.nu1_cm1 < STRICT_TS_NU1_MAX_CM1):
            reason = "ts_nu1_above_tol"
        elif not nu2_ok:
            reason = "ts_nu2_not_positive"
        elif ts_curv_unconfirmed:
            reason = "curvature_unconfirmed"
        else:
            reason = "non_index1"
        return _finish(
            {
                "passed_full_certification": False,
                "rerouted_certified": False,
                "budget_exhausted": False,
                "optts_converged": bool(prfo.converged),
                "ts_is_index1": bool(ts_is_idx1_strict),
                "curvature_unconfirmed": bool(ts_curv_unconfirmed),
                "is_one_R": False,
                "connects_p": False,
                "failure_reason": reason,
                "steps_done": int(prfo.steps_done),
                "optts_calls_total": int(prfo.oracle_calls),
                "init_grad_rms_meh": init_g_meh,
                "min_grad_rms_meh": min_g_meh,
                "final_grad_rms_meh": fin_g_meh,
                "final_grad_max_meh": fin_gmax_meh,
                "ts_nu1_cm1": float(prfo.nu1_cm1),
                "ts_nu2_cm1": float(prfo.nu2_cm1),
            }
        )

    v1_cart = mw_mode_to_cart(
        prfo.evecs_mw[:, 0].reshape(n, 3),
        np.asarray(prfo.coords_ang, dtype=np.float64),
        masses_au,
        project_cart_tr=False,
        normalize=True,
        canonicalize_sign=False,
    )
    mol_ts_dft = MoleculeInput(z, prfo.coords_ang, charge=q, uhf=uhf)
    try:
        (mol_a, e_a, g_a, _), (mol_b, e_b, g_b, _) = bidirectional_endpoint_connectivity(
            oracle,
            mol_ts_dft,
            v1_cart,
            n_steps=int(connectivity_steps),
            grad_rms_tol_eh_bohr=STRICT_ENDPOINT_GRAD_RMS_MEH / 1000.0,
            e_ts_eh=float(prfo.energy_eh),
            endpoint_optimizer=ep_opt_mode,
        )
    except OracleBudgetExceededError:
        return _finish(
            {
                "passed_full_certification": False,
                "rerouted_certified": False,
                "budget_exhausted": True,
                "optts_converged": True,
                "ts_is_index1": True,
                "is_one_R": False,
                "connects_p": False,
                "failure_reason": "budget_exhausted",
                "steps_done": int(prfo.steps_done),
                "optts_calls_total": int(prfo.oracle_calls),
                "init_grad_rms_meh": init_g_meh,
                "min_grad_rms_meh": min_g_meh,
                "final_grad_rms_meh": fin_g_meh,
                "final_grad_max_meh": fin_gmax_meh,
                "ts_nu1_cm1": float(prfo.nu1_cm1),
                "ts_nu2_cm1": float(prfo.nu2_cm1),
            }
        )

    adj_a = covalent_adjacency(z, mol_a.coords_ang)
    adj_b = covalent_adjacency(z, mol_b.coords_ang)
    key_a, _ = canonical_graph_key(z, adj_a, charge=q, uhf=uhf)
    key_b, _ = canonical_graph_key(z, adj_b, charge=q, uhf=uhf)
    a_is_r = key_a == key_r_exp
    b_is_r = key_b == key_r_exp
    if a_is_r and b_is_r:
        conn_label = "both_R"
        mol_r_f, e_r_f, g_r_meh = mol_a, e_a, float(g_a) * 1000.0
        mol_p_f, e_p_f, g_p_meh = mol_b, e_b, float(g_b) * 1000.0
        connects_p = False
    elif a_is_r != b_is_r:
        conn_label = "one_R"
        if a_is_r:
            mol_r_f, e_r_f, g_r_meh = mol_a, e_a, float(g_a) * 1000.0
            mol_p_f, e_p_f, g_p_meh, key_p_dft, adj_p_dft = mol_b, e_b, float(g_b) * 1000.0, key_b, adj_b
        else:
            mol_r_f, e_r_f, g_r_meh = mol_b, e_b, float(g_b) * 1000.0
            mol_p_f, e_p_f, g_p_meh, key_p_dft, adj_p_dft = mol_a, e_a, float(g_a) * 1000.0, key_a, adj_a
        if key_p_exp is not None:
            connects_p = bool(key_p_dft == key_p_exp)
        elif isinstance(disc_chan, str) and disc_chan.strip():
            ck, _ = canonical_channel_key(z, adj_r, adj_p_dft, charge=q, uhf=uhf)
            connects_p = bool(ck == disc_chan)
        else:
            connects_p = False
    else:
        conn_label = "no_R"
        mol_r_f, e_r_f, g_r_meh = mol_a, e_a, float(g_a) * 1000.0
        mol_p_f, e_p_f, g_p_meh = mol_b, e_b, float(g_b) * 1000.0
        connects_p = False

    r_grad_conv = bool(np.isfinite(g_r_meh) and g_r_meh <= STRICT_ENDPOINT_GRAD_RMS_MEH)
    p_grad_conv = bool(np.isfinite(g_p_meh) and g_p_meh <= STRICT_ENDPOINT_GRAD_RMS_MEH)
    r_is_min = False
    p_is_min = False
    r_curv_unconfirmed = False
    p_curv_unconfirmed = False
    r_nu1: float | None = None
    p_nu1: float | None = None

    if conn_label == "one_R" and r_grad_conv and p_grad_conv and (connects_p or certify_rerouted_endpoints):
        try:
            _, _, _, fr, ok_r, _, hm_r, _ = compute_hessian_mw_for_oracle(
                oracle, mol_r_f, hessian_method="analytic", grid_response=bool(grid_response)
            )
            if ok_r and len(fr) > 0:
                d_int_r = int(
                    project_tr_rot_basis(
                        np.asarray(mol_r_f.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM,
                        masses_au,
                    ).shape[1]
                )
                r_curv_unconfirmed = not is_full_space_curvature(fr, d_int_r, hm_r)
                r_nu1 = float(fr[0])
                r_is_min = bool((not r_curv_unconfirmed) and np.isfinite(r_nu1) and r_nu1 > STRICT_MIN_IMAG_TOL_CM1)
            if r_is_min:
                _, _, _, fp, ok_p, _, hm_p, _ = compute_hessian_mw_for_oracle(
                    oracle, mol_p_f, hessian_method="analytic", grid_response=bool(grid_response)
                )
                if ok_p and len(fp) > 0:
                    d_int_p = int(
                        project_tr_rot_basis(
                            np.asarray(mol_p_f.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM,
                            masses_au,
                        ).shape[1]
                    )
                    p_curv_unconfirmed = not is_full_space_curvature(fp, d_int_p, hm_p)
                    p_nu1 = float(fp[0])
                    p_is_min = bool((not p_curv_unconfirmed) and np.isfinite(p_nu1) and p_nu1 > STRICT_MIN_IMAG_TOL_CM1)
        except OracleBudgetExceededError:
            return _finish(
                {
                    "passed_full_certification": False,
                    "rerouted_certified": False,
                    "budget_exhausted": True,
                    "optts_converged": True,
                    "ts_is_index1": True,
                    "curvature_unconfirmed": bool(ts_curv_unconfirmed or r_curv_unconfirmed or p_curv_unconfirmed),
                    "is_one_R": True,
                    "connects_p": connects_p,
                    "failure_reason": "budget_exhausted",
                    "steps_done": int(prfo.steps_done),
                    "optts_calls_total": int(prfo.oracle_calls),
                    "init_grad_rms_meh": init_g_meh,
                    "min_grad_rms_meh": min_g_meh,
                    "final_grad_rms_meh": fin_g_meh,
                    "final_grad_max_meh": fin_gmax_meh,
                    "ts_nu1_cm1": float(prfo.nu1_cm1),
                    "ts_nu2_cm1": float(prfo.nu2_cm1),
                }
            )

    any_curv_unconfirmed = bool(ts_curv_unconfirmed or r_curv_unconfirmed or p_curv_unconfirmed)
    bar_fwd = float((prfo.energy_eh - e_r_f) * HARTREE_TO_KCAL_MOL)
    bar_rev = float((prfo.energy_eh - e_p_f) * HARTREE_TO_KCAL_MOL)
    passed = bool(
        (not any_curv_unconfirmed)
        and conn_label == "one_R"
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
    rerouted_cert = bool(
        certify_rerouted_endpoints
        and (not any_curv_unconfirmed)
        and conn_label == "one_R"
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
    reason: str | None = None
    if not passed:
        if conn_label == "both_R":
            reason = "index1_both_R"
        elif conn_label != "one_R":
            reason = "index1_no_R"
        elif not connects_p:
            reason = "product_mismatch"
        elif not r_grad_conv:
            reason = "endpoint_r_grad_unconverged"
        elif not p_grad_conv:
            reason = "endpoint_p_grad_unconverged"
        elif r_curv_unconfirmed and (r_nu1 is not None and np.isfinite(r_nu1) and r_nu1 > STRICT_MIN_IMAG_TOL_CM1):
            reason = "curvature_unconfirmed"
        elif not r_is_min:
            reason = "endpoint_r_not_minimum"
        elif p_curv_unconfirmed and (p_nu1 is not None and np.isfinite(p_nu1) and p_nu1 > STRICT_MIN_IMAG_TOL_CM1):
            reason = "curvature_unconfirmed"
        elif not p_is_min:
            reason = "endpoint_p_not_minimum"
        elif any_curv_unconfirmed:
            reason = "curvature_unconfirmed"
        else:
            reason = "non_positive_barrier"

    return _finish(
        {
            "passed_full_certification": passed,
            "rerouted_certified": rerouted_cert,
            "budget_exhausted": False,
            "optts_converged": True,
            "ts_is_index1": True,
            "curvature_unconfirmed": any_curv_unconfirmed,
            "is_one_R": bool(conn_label == "one_R"),
            "connects_p": bool(connects_p),
            "failure_reason": reason,
            "steps_done": int(prfo.steps_done),
            "optts_calls_total": int(prfo.oracle_calls),
            "init_grad_rms_meh": init_g_meh,
            "min_grad_rms_meh": min_g_meh,
            "final_grad_rms_meh": fin_g_meh,
            "final_grad_max_meh": fin_gmax_meh,
            "ts_nu1_cm1": float(prfo.nu1_cm1),
            "ts_nu2_cm1": float(prfo.nu2_cm1),
            "r_grad_rms_meh": g_r_meh,
            "p_grad_rms_meh": g_p_meh,
            "r_min_nu1_cm1": r_nu1,
            "p_min_nu1_cm1": p_nu1,
            "dft_barrier_fwd_kcal": bar_fwd,
            "dft_barrier_rev_kcal": bar_rev,
        }
    )


def _cached_v3_row(
    v: dict[str, Any],
    cand: dict[str, Any],
    *,
    group: str,
    bin_label: str,
    density_fit: bool,
    endpoint_optimizer: str = "lbfgs",
) -> dict[str, Any]:
    gfn2_g = cand.get("gfn2_grad_rms_eh_bohr")
    gfn2_g_meh = float(gfn2_g) * 1000.0 if (gfn2_g is not None and math.isfinite(float(gfn2_g))) else None
    tot = int(v.get("dft_calls_total", 0))
    hc = int(v.get("hessian_calls", 0))
    return {
        "candidate_uuid": str(v["candidate_uuid"]),
        "reactant_id": str(v.get("reactant_id", "")),
        "n_atoms": int(v.get("n_atoms", len(cand["atomic_numbers"]))),
        "charge": float(cand["charge"]),
        "uhf": int(cand["uhf"]),
        "group": group,
        "bin": bin_label,
        "solver": "prfo",
        "endpoint_optimizer": str(endpoint_optimizer).lower().strip(),
        "density_fit": bool(density_fit),
        "reused_cached_verdict": True,
        "gfn2_grad_rms_meh": gfn2_g_meh,
        "passed_full_certification": bool(v.get("passed_full_certification", False)),
        "rerouted_certified": bool(v.get("rerouted_certified", False)),
        "budget_exhausted": bool(v.get("budget_exhausted", False)),
        "optts_converged": bool(v.get("optts_converged", False)),
        "ts_is_index1": bool(v.get("ts_is_index1", False)),
        "is_one_R": bool(v.get("irc_label") == "one_R"),
        "connects_p": bool(v.get("irc_connects_discovered_p", False)),
        "failure_reason": v.get("failure_reason"),
        "steps_done": None,
        "optts_calls_total": int(v.get("dft_calls_optts_hess", 0)),
        "ef_calls_uncached": max(0, tot - hc),
        "hessian_calls_uncached": hc,
        "total_calls_uncached": tot,
        "cache_hits": int(v.get("cache_hits", 0)),
        "wall_sec": float(v.get("wall_sec", 0.0)),
        "init_grad_rms_meh": None,
        "min_grad_rms_meh": None,
        "final_grad_rms_meh": v.get("ts_grad_rms_meh"),
        "final_grad_max_meh": v.get("ts_grad_max_meh"),
        "ts_nu1_cm1": v.get("ts_nu1_cm1"),
        "ts_nu2_cm1": v.get("ts_nu2_cm1"),
        "finished_utc": v.get("finished_utc"),
    }


def _aggregate_solver_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    n_bud = sum(1 for r in rows if r.get("budget_exhausted"))
    n_aud = n - n_bud
    n_conv = sum(1 for r in rows if (not r.get("budget_exhausted")) and r.get("optts_converged"))
    n_idx1 = sum(1 for r in rows if (not r.get("budget_exhausted")) and r.get("ts_is_index1"))
    n_conv_idx1 = sum(
        1 for r in rows if (not r.get("budget_exhausted")) and r.get("optts_converged") and r.get("ts_is_index1")
    )
    n_one_r = sum(1 for r in rows if (not r.get("budget_exhausted")) and r.get("is_one_R"))
    n_pass = sum(1 for r in rows if (not r.get("budget_exhausted")) and r.get("passed_full_certification"))
    n_rerouted = sum(1 for r in rows if (not r.get("budget_exhausted")) and r.get("rerouted_certified"))
    reasons = Counter(str(r.get("failure_reason") or "PASS") for r in rows)
    denom = max(n_aud, 1)
    return {
        "n_total": n,
        "n_audited": n_aud,
        "n_budget_exhausted": n_bud,
        "n_optts_converged": n_conv,
        "optts_converged_rate": round(n_conv / denom, 4),
        "n_ts_is_index1": n_idx1,
        "ts_is_index1_rate": round(n_idx1 / denom, 4),
        "n_conv_and_index1": n_conv_idx1,
        "conv_and_index1_rate": round(n_conv_idx1 / denom, 4),
        "n_one_R": n_one_r,
        "one_R_rate": round(n_one_r / denom, 4),
        "n_passed_full": n_pass,
        "passed_full_rate": round(n_pass / denom, 4),
        "n_rerouted_certified": n_rerouted,
        "failure_reasons": dict(sorted(reasons.items())),
        "ef_calls": _summary_stats([_safe_float(r.get("ef_calls_uncached"), float("nan")) for r in rows]),
        "hessian_calls": _summary_stats([_safe_float(r.get("hessian_calls_uncached"), float("nan")) for r in rows]),
        "wall_sec": _summary_stats([_safe_float(r.get("wall_sec"), float("nan")) for r in rows]),
        "init_grad_rms_meh": _summary_stats([_safe_float(r.get("init_grad_rms_meh"), float("nan")) for r in rows]),
        "min_grad_rms_meh": _summary_stats([_safe_float(r.get("min_grad_rms_meh"), float("nan")) for r in rows]),
        "final_grad_rms_meh": _summary_stats([_safe_float(r.get("final_grad_rms_meh"), float("nan")) for r in rows]),
    }


def _make_replay_resume_fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    """Build strict protocol fingerprint for ``--resume`` validation in ``dft_replay``."""
    return {
        "density_fit": bool(args.density_fit),
        "endpoint_optimizer": str(args.endpoint_optimizer).lower().strip(),
        "max_prfo_steps": int(args.max_prfo_steps),
        "connectivity_steps": int(args.connectivity_steps),
        "xc": str(args.xc).lower().strip(),
        "basis": str(args.basis).lower().strip(),
        "grid_level": int(args.grid_level),
        "grid_response": bool(args.grid_response),
        "seed_target_mode": bool(args.seed_target_mode),
        "final_hessian_on_fail": bool(args.final_hessian_on_fail),
        "certify_rerouted_endpoints": bool(args.certify_rerouted_endpoints),
    }


def _truncate_and_fsync(path: Path, size: int) -> None:
    with path.open("r+b") as fh:
        fh.truncate(int(size))
        fh.flush()
        os.fsync(fh.fileno())


def _load_replay_resume_progress(
    progress_jsonl: Path,
    resume_fp: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fail-closed crash-safe loader for ``dft_replay`` resume JSONL verifying full protocol fingerprint."""
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if not progress_jsonl.is_file():
        return completed
    raw_bytes = progress_jsonl.read_bytes()
    if not raw_bytes.strip():
        if raw_bytes:
            _truncate_and_fsync(progress_jsonl, 0)
        return completed

    raw_lines = raw_bytes.splitlines(keepends=True)
    valid_end = 0
    last_had_newline = True
    for line_no, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            valid_end += len(raw_line)
            last_had_newline = raw_line.endswith(b"\n")
            continue
        try:
            row = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if line_no == len(raw_lines):
                print(
                    f"[WARN] Truncating partial trailing line {line_no} in {progress_jsonl} "
                    f"(to {valid_end} bytes): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                _truncate_and_fsync(progress_jsonl, valid_end)
                break
            raise ValueError(f"Corrupt JSONL line {line_no} in {progress_jsonl}: {exc}") from exc
        valid_end += len(raw_line)
        last_had_newline = raw_line.endswith(b"\n")
        if not isinstance(row, dict) or "solver" not in row or "candidate_uuid" not in row:
            continue
        is_cached_prfo = bool(row.get("solver") == "prfo" and row.get("reused_cached_verdict"))
        if is_cached_prfo:
            if bool(row.get("density_fit", False)) != bool(resume_fp["density_fit"]):
                raise ValueError(
                    f"Resume progress {progress_jsonl}:{line_no} density_fit mismatch on cached prfo row "
                    f"(found {row.get('density_fit')!r} != expected {resume_fp['density_fit']!r}). "
                    "Pass without --resume or use a fresh --out-dir."
                )
            cached_ep = str(row.get("endpoint_optimizer") or "lbfgs").lower().strip()
            if cached_ep != str(resume_fp["endpoint_optimizer"]):
                raise ValueError(
                    f"Resume progress {progress_jsonl}:{line_no} endpoint_optimizer mismatch on cached prfo row "
                    f"(found {cached_ep!r} != expected {resume_fp['endpoint_optimizer']!r}). "
                    "Pass without --resume or use a fresh --out-dir."
                )
        else:
            row_fp = row.get("resume_fingerprint")
            if not isinstance(row_fp, dict):
                raise ValueError(
                    f"Resume progress {progress_jsonl}:{line_no} is missing 'resume_fingerprint'; "
                    "refusing to mix unverified DFT replay rows on --resume."
                )
            if row_fp != resume_fp:
                diff = {
                    k: {"expected": resume_fp.get(k), "found": row_fp.get(k)}
                    for k in sorted(set(resume_fp) | set(row_fp))
                    if resume_fp.get(k) != row_fp.get(k)
                }
                raise ValueError(
                    f"Resume progress {progress_jsonl}:{line_no} fingerprint mismatch "
                    f"(refusing to mix incompatible DFT replay rows): {diff}. "
                    "Pass without --resume or use a fresh --out-dir."
                )
        if not bool(row.get("budget_exhausted", False)):
            completed[(str(row["solver"]), str(row["candidate_uuid"]))] = row

    if valid_end > 0 and not last_had_newline:
        with progress_jsonl.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())
    return completed


def _validate_cached_v3_protocol(
    archived_fp: dict[str, Any],
    args: argparse.Namespace,
    *,
    ep_opt_mode: str,
) -> str:
    """Fail-closed check ensuring cached v3 ``prfo`` verdicts match requested DFT protocol."""
    archived_df = bool(archived_fp.get("density_fit", False))
    if bool(args.density_fit) != archived_df:
        raise ValueError(
            f"Refusing to mix --density-fit={bool(args.density_fit)} with archived v3 verdicts "
            f"(density_fit={archived_df}). Pass --no-reuse-cached-prfo to re-run prfo cleanly "
            "or match density_fit=False."
        )
    archived_ep = str(archived_fp.get("endpoint_optimizer") or "lbfgs").lower().strip()
    if ep_opt_mode != archived_ep:
        raise ValueError(
            f"Refusing to mix --endpoint-optimizer={ep_opt_mode!r} with archived v3 prfo verdicts "
            f"(endpoint_optimizer={archived_ep!r}). Pass --no-reuse-cached-prfo to re-run prfo cleanly."
        )
    mismatches: dict[str, dict[str, Any]] = {}
    req_method = f"{args.xc}/{args.basis}".lower().strip()
    if archived_fp.get("method"):
        arch_m = str(archived_fp["method"]).lower().strip()
        if arch_m != req_method:
            mismatches["method"] = {"expected": req_method, "archived": arch_m}
    if archived_fp.get("basis"):
        arch_b = str(archived_fp["basis"]).lower().strip()
        if arch_b != str(args.basis).lower().strip():
            mismatches["basis"] = {"expected": str(args.basis).lower().strip(), "archived": arch_b}
    if archived_fp.get("grid_level") is not None and int(archived_fp["grid_level"]) != int(args.grid_level):
        mismatches["grid_level"] = {"expected": int(args.grid_level), "archived": int(archived_fp["grid_level"])}
    if archived_fp.get("grid_response") is not None and bool(archived_fp["grid_response"]) != bool(args.grid_response):
        mismatches["grid_response"] = {
            "expected": bool(args.grid_response),
            "archived": bool(archived_fp["grid_response"]),
        }
    if mismatches:
        raise ValueError(
            f"Refusing to reuse archived v3 prfo verdicts with mismatched DFT protocol: {mismatches}. "
            "Pass --no-reuse-cached-prfo to re-run prfo cleanly."
        )
    return archived_ep


def run_dft_replay(args: argparse.Namespace) -> int:
    solvers = [s.strip() for s in str(args.solvers).split(",") if s.strip()]
    for s in solvers:
        if s not in VALID_SOLVERS:
            raise ValueError(f"Unknown solver {s!r}; expected subset of {VALID_SOLVERS}")
    if not solvers:
        raise ValueError("--solvers must specify at least one solver")

    ep_opt_mode = str(args.endpoint_optimizer).lower().strip()
    if ep_opt_mode not in ("lbfgs", "geometric_tric"):
        raise ValueError(
            f"Unknown --endpoint-optimizer {args.endpoint_optimizer!r}; expected 'lbfgs' or 'geometric_tric'."
        )

    queue_by_uuid, q_sha = load_anon_queue(args.queue_json)
    v_meta, verdicts_by_uuid, v_sha = load_anon_verdicts(args.verdicts_json)
    archived_fp = v_meta.get("resume_fingerprint", {})
    archived_df = bool(archived_fp.get("density_fit", False))
    archived_max_prfo_steps = archived_fp.get("max_prfo_steps")
    archived_ep = str(archived_fp.get("endpoint_optimizer") or "lbfgs").lower().strip()
    if bool(args.reuse_cached_prfo) and ("prfo" in solvers):
        archived_ep = _validate_cached_v3_protocol(archived_fp, args, ep_opt_mode=ep_opt_mode)

    selected = select_replay_candidates(
        verdicts_by_uuid,
        queue_by_uuid,
        max_candidates=int(args.max_candidates),
        selection=str(args.selection),
        n_pass_sanity=int(args.n_pass_sanity),
    )
    out_dir = Path(args.out_dir)
    df_tag = "df" if bool(args.density_fit) else "nodf"
    ep_suffix = "" if ep_opt_mode == "lbfgs" else f"_{ep_opt_mode}"
    cache_dir: Path | None = None
    if not bool(args.no_cache):
        cache_dir = Path(args.cache_dir) if args.cache_dir is not None else (out_dir / f"cache_gpu4pyscf_{df_tag}")
    resume_fp = _make_replay_resume_fingerprint(args)

    plan = {
        "schema": "rxnrlvr-v4-0-dft-replay/v1",
        "dry_run": True,
        "queue_json": str(args.queue_json),
        "queue_sha256": q_sha,
        "verdicts_json": str(args.verdicts_json),
        "verdicts_sha256": v_sha,
        "selection": str(args.selection),
        "max_candidates": int(args.max_candidates),
        "n_pass_sanity": int(args.n_pass_sanity),
        "n_selected": len(selected),
        "selected_bins": dict(sorted(Counter(f"{x['group']}:{x['bin']}" for x in selected).items())),
        "selected_uuids": [x["candidate_uuid"] for x in selected],
        "solvers": solvers,
        "endpoint_optimizer": ep_opt_mode,
        "reuse_cached_prfo": bool(args.reuse_cached_prfo),
        "archived_max_prfo_steps": archived_max_prfo_steps if bool(args.reuse_cached_prfo) else None,
        "max_prfo_steps": int(args.max_prfo_steps),
        "connectivity_steps": int(args.connectivity_steps),
        "xc": str(args.xc),
        "basis": str(args.basis),
        "grid_level": int(args.grid_level),
        "grid_response": bool(args.grid_response),
        "density_fit": bool(args.density_fit),
        "archived_density_fit": archived_df,
        "resume_fingerprint": resume_fp,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "out_dir": str(out_dir),
        "max_calls": int(args.max_calls),
    }
    if args.dry_run:
        print(json.dumps(json_sanitize(plan), indent=2, allow_nan=False))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    progress_jsonl = out_dir / f"dft_replay_progress_{df_tag}{ep_suffix}.jsonl"
    if bool(args.resume) and progress_jsonl.is_file():
        completed = _load_replay_resume_progress(progress_jsonl, resume_fp)
    else:
        completed = {}
        if progress_jsonl.is_file() and not bool(args.resume):
            progress_jsonl.unlink()

    need_oracle = any(
        (s != "prfo" or not bool(args.reuse_cached_prfo))
        and (s, item["candidate_uuid"]) not in completed
        for s in solvers
        for item in selected
    )
    oracle: QuantumOracle | None = None
    if need_oracle:
        from rxnrlvr.oracles import PySCFDftOracle

        oracle = PySCFDftOracle(
            xc=str(args.xc),
            basis=str(args.basis),
            grid_level=int(args.grid_level),
            use_gpu=not bool(args.cpu_only),
            conv_tol=float(args.conv_tol),
            max_cycle=int(args.max_cycle),
            cache_dir=cache_dir,
            max_calls=int(args.max_calls),
            max_hessian_calls=args.max_hessian_calls,
            hessian_grid_response=bool(args.grid_response),
            density_fit=bool(args.density_fit),
        )
        assert_single_engine_no_cross_fallback(oracle, expected_track="gpu4pyscf")

    all_rows: list[dict[str, Any]] = []
    t_start = time.monotonic()
    try:
        for solver in solvers:
            for item in selected:
                u = item["candidate_uuid"]
                cand = queue_by_uuid[u]
                key = (solver, u)
                if key in completed:
                    row = completed[key]
                elif solver == "prfo" and bool(args.reuse_cached_prfo):
                    row = _cached_v3_row(
                        item["v3_verdict"],
                        cand,
                        group=item["group"],
                        bin_label=item["bin"],
                        density_fit=bool(args.density_fit),
                        endpoint_optimizer=archived_ep,
                    )
                    with progress_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(json_sanitize(row), allow_nan=False) + "\n")
                else:
                    assert oracle is not None
                    row = _run_one_dft_replay(
                        oracle,
                        cand,
                        solver=solver,
                        max_prfo_steps=int(args.max_prfo_steps),
                        connectivity_steps=int(args.connectivity_steps),
                        grid_response=bool(args.grid_response),
                        final_hessian_on_fail=bool(args.final_hessian_on_fail),
                        seed_target_mode=bool(args.seed_target_mode),
                        certify_rerouted_endpoints=bool(args.certify_rerouted_endpoints),
                        group=item["group"],
                        bin_label=item["bin"],
                        density_fit=bool(args.density_fit),
                        endpoint_optimizer=ep_opt_mode,
                    )
                    row["resume_fingerprint"] = resume_fp
                    with progress_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(json_sanitize(row), allow_nan=False) + "\n")
                    print(
                        f"  [DFT {solver:14s}] {u[:8]} ({item['group']}:{item['bin']}) "
                        f"conv={row['optts_converged']} idx1={row['ts_is_index1']} "
                        f"pass={row['passed_full_certification']} reason={row['failure_reason']} "
                        f"ef={row['ef_calls_uncached']} hess={row['hessian_calls_uncached']} "
                        f"wall={row['wall_sec']}s",
                        flush=True,
                    )
                all_rows.append(row)
        prov = _oracle_provenance(oracle, "gpu4pyscf")[1] if oracle is not None else {}
        acc_end = oracle.get_accounting() if (oracle is not None and hasattr(oracle, "get_accounting")) else {}
    finally:
        if oracle is not None and hasattr(oracle, "close"):
            oracle.close()  # type: ignore[attr-defined]

    by_solver_nc: dict[str, Any] = {}
    by_solver_all: dict[str, Any] = {}
    by_solver_pass: dict[str, Any] = {}
    for s in solvers:
        s_rows = [r for r in all_rows if r["solver"] == s]
        by_solver_all[s] = _aggregate_solver_rows(s_rows)
        by_solver_nc[s] = _aggregate_solver_rows([r for r in s_rows if r["group"] == "nc_replay"])
        by_solver_pass[s] = _aggregate_solver_rows([r for r in s_rows if r["group"] == "pass_sanity"])

    summary = {
        **plan,
        "dry_run": False,
        "cross_fallback_allowed": False,
        "repo_commit": _git_sha(REPO_ROOT),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "wall_sec": round(time.monotonic() - t_start, 3),
        "finished_utc": utc_now_iso(),
        "provenance": prov,
        "accounting": acc_end,
        "summary_nc_replay": by_solver_nc,
        "summary_pass_sanity": by_solver_pass,
        "summary_all": by_solver_all,
        "rows": all_rows,
    }
    out_json = out_dir / f"v4_0_dft_replay_summary_{df_tag}{ep_suffix}.json"
    digest = atomic_write_json(out_json, summary, write_sha256=True)
    print(f"\n=== [V4-0 DFT REPLAY DONE] -> {out_json} (sha256={digest[:12]}) ===", flush=True)
    for s in solvers:
        st = by_solver_nc[s]
        print(
            f"  {s:15s} | nc n={st.get('n_audited',0)}/{st.get('n_total',0)} "
            f"conv={st.get('n_optts_converged',0)} ({st.get('optts_converged_rate',0)}) "
            f"idx1={st.get('n_ts_is_index1',0)} one_R={st.get('n_one_R',0)} "
            f"pass={st.get('n_passed_full',0)} ({st.get('passed_full_rate',0)}) "
            f"med_ef={st.get('ef_calls',{}).get('median')} "
            f"med_hess={st.get('hessian_calls',{}).get('median')} "
            f"med_gfin={st.get('final_grad_rms_meh',{}).get('median')}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# Mode 2: xtb_gad_sweep (dev15 GAD/IRC/L-BFGS + channel merge/split analysis)
# ---------------------------------------------------------------------------


def has_bridging_hydrogen(z: np.ndarray, coords_ang: np.ndarray | None) -> bool:
    """Return True if any H atom (Z == 1) has covalent degree >= 2."""
    if coords_ang is None:
        return False
    z_arr = np.asarray(z, dtype=np.int32)
    adj = covalent_adjacency(z_arr, np.asarray(coords_ang, dtype=np.float64))
    h_idxs = np.where(z_arr == 1)[0]
    for hi in h_idxs:
        if int(np.sum(adj[hi] > 0)) >= 2:
            return True
    return False


def compute_channel_merge_split(
    early_rows: list[dict[str, Any]],
    late_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Count exact same-parent channel merges, splits, and single-proposal transitions."""
    early_map = {(str(r["reactant_id"]), int(r["proposal_idx"])): r for r in early_rows}
    late_map = {(str(r["reactant_id"]), int(r["proposal_idx"])): r for r in late_rows}
    common_keys = sorted(set(early_map) & set(late_map))

    by_parent: dict[str, list[tuple[str, int]]] = defaultdict(list)
    gained_verified = 0
    lost_verified = 0
    both_verified = 0
    reassigned_channel = 0
    bridging_h_resolved = 0
    bridging_h_introduced = 0
    for k in common_keys:
        by_parent[k[0]].append(k)
        re_ = early_map[k]
        rl = late_map[k]
        ve = re_.get("status") == "verified_one_R" and re_.get("channel_key") is not None
        vl = rl.get("status") == "verified_one_R" and rl.get("channel_key") is not None
        if ve and vl:
            both_verified += 1
            if re_["channel_key"] != rl["channel_key"]:
                reassigned_channel += 1
        elif (not ve) and vl:
            gained_verified += 1
        elif ve and (not vl):
            lost_verified += 1
        bhe = bool(re_.get("has_bridging_h"))
        bhl = bool(rl.get("has_bridging_h"))
        if bhe and not bhl:
            bridging_h_resolved += 1
        elif (not bhe) and bhl:
            bridging_h_introduced += 1

    merged_count = 0
    split_count = 0
    stayed_same = 0
    stayed_diff = 0
    merged_examples: list[dict[str, Any]] = []
    split_examples: list[dict[str, Any]] = []
    for rid, keys in sorted(by_parent.items()):
        ver_keys = [
            k
            for k in keys
            if early_map[k].get("status") == "verified_one_R"
            and late_map[k].get("status") == "verified_one_R"
            and early_map[k].get("channel_key") is not None
            and late_map[k].get("channel_key") is not None
        ]
        for ki, kj in itertools.combinations(ver_keys, 2):
            early_same = early_map[ki]["channel_key"] == early_map[kj]["channel_key"]
            late_same = late_map[ki]["channel_key"] == late_map[kj]["channel_key"]
            if (not early_same) and late_same:
                merged_count += 1
                if len(merged_examples) < 50:
                    merged_examples.append(
                        {
                            "reactant_id": rid,
                            "pair": [ki[1], kj[1]],
                            "early_channels": [early_map[ki]["channel_key"], early_map[kj]["channel_key"]],
                            "late_channel": late_map[ki]["channel_key"],
                        }
                    )
            elif early_same and (not late_same):
                split_count += 1
                if len(split_examples) < 50:
                    split_examples.append(
                        {
                            "reactant_id": rid,
                            "pair": [ki[1], kj[1]],
                            "early_channel": early_map[ki]["channel_key"],
                            "late_channels": [late_map[ki]["channel_key"], late_map[kj]["channel_key"]],
                        }
                    )
            elif early_same and late_same:
                stayed_same += 1
            else:
                stayed_diff += 1

    return {
        "n_common_proposals": len(common_keys),
        "both_verified_one_R": both_verified,
        "gained_verified_one_R": gained_verified,
        "lost_verified_one_R": lost_verified,
        "reassigned_channel": reassigned_channel,
        "bridging_h_resolved": bridging_h_resolved,
        "bridging_h_introduced": bridging_h_introduced,
        "n_pairs_both_verified": merged_count + split_count + stayed_same + stayed_diff,
        "merged_count": merged_count,
        "split_count": split_count,
        "stayed_same": stayed_same,
        "stayed_diff": stayed_diff,
        "merged_examples": merged_examples,
        "split_examples": split_examples,
    }


class ReactantOnlyMultiMockOracle(QuantumOracle):
    """Lightweight E(3)-invariant analytical double-well mock oracle built strictly from reactant R."""

    name = "v4_0_mock"
    capabilities = OracleCapabilities(
        name="v4_0_mock",
        supported_elements=PERIODIC_TABLE_ELEMENTS,
        supports_open_shell=True,
        supports_charged=True,
        supports_electronic_features=False,
        variational_forces=True,
        fd_verified_max_err_eh_bohr=1.0e-7,
        is_non_circular_auditor=False,
        engine_track="mock",
    )

    def __init__(self, reference_reactants: list[tuple[np.ndarray, np.ndarray]] | None = None) -> None:
        self._wells: dict[tuple[int, tuple[int, ...]], HarmonicSaddleMockOracle] = {}
        self.total_calls: int = 0
        for z, r_coords in reference_reactants or []:
            self._register_reactant(z, r_coords)

    def _register_reactant(self, z: np.ndarray, r_coords: np.ndarray) -> HarmonicSaddleMockOracle:
        z_arr = np.asarray(z, dtype=np.int32)
        key = (int(len(z_arr)), tuple(int(v) for v in z_arr.tolist()))
        if key in self._wells:
            return self._wells[key]
        r_c = np.asarray(r_coords, dtype=np.float64).copy()
        r_c -= r_c.mean(axis=0, keepdims=True)
        adj = covalent_adjacency(z_arr, r_c)
        n = len(z_arr)
        p_c = r_c.copy()
        bond_pair: tuple[int, int] | None = None
        for i in range(n):
            for j in range(i + 1, n):
                if adj[i, j]:
                    bond_pair = (i, j)
                    break
            if bond_pair is not None:
                break
        if bond_pair is not None:
            i, j = bond_pair
            vec = r_c[j] - r_c[i]
            nrm = float(np.linalg.norm(vec))
            u = vec / nrm if nrm > 1.0e-6 else np.array([1.0, 0.0, 0.0])
            p_c[j] += 1.45 * u
        elif n >= 2:
            p_c[1, 0] += 1.45
        p_c -= p_c.mean(axis=0, keepdims=True)
        ts_c = 0.5 * (r_c + p_c)
        ts_c -= ts_c.mean(axis=0, keepdims=True)
        well = HarmonicSaddleMockOracle(r_c, ts_c, p_c)
        self._wells[key] = well
        return well

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
        want_electronic: bool = False,
    ) -> OracleBatchResult:
        _ = want_electronic
        n_m = len(molecules)
        self.total_calls += n_m
        energies = np.zeros(n_m, dtype=np.float64)
        converged = np.zeros(n_m, dtype=bool)
        s2_exp = np.zeros(n_m, dtype=np.float64)
        forces: list[np.ndarray] | None = [] if want_forces else None
        for idx, mol in enumerate(molecules):
            key = (mol.n_atoms, tuple(int(v) for v in mol.atomic_numbers.tolist()))
            well = self._wells.get(key) or self._register_reactant(mol.atomic_numbers, mol.coords_ang)
            sub = well.evaluate_batch([mol], want_forces=want_forces)
            energies[idx] = float(sub.energies_eh[0])
            converged[idx] = bool(sub.converged[0])
            s2_exp[idx] = float(mol.exact_s2)
            if forces is not None:
                if sub.forces_eh_bohr is not None:
                    forces.append(np.asarray(sub.forces_eh_bohr[0], dtype=np.float64))
                else:
                    forces.append(np.zeros((mol.n_atoms, 3), dtype=np.float64))
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces,
            converged=converged,
            s2_expectation=s2_exp,
            calls_consumed=n_m,
        )


_SWEEP_ORACLE: QuantumOracle | None = None


def _init_sweep_worker(
    oracle_name: str,
    reference_reactants: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    global _SWEEP_ORACLE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if str(oracle_name).strip().lower() == "mock":
        _SWEEP_ORACLE = ReactantOnlyMultiMockOracle(reference_reactants=reference_reactants)
    else:
        _SWEEP_ORACLE = build_oracle(oracle_name)


def _eval_one_proposal_task(payload: tuple[Any, ...]) -> dict[str, Any]:
    (
        rid,
        prop_idx,
        z_arr,
        r_ang,
        b_r,
        charge,
        uhf,
        x0_ang,
        b_pred,
        seed_mw,
        gad_steps,
        irc_steps,
        lbfgs_steps,
        n_lanczos,
        full_fd_max_atoms,
        prefer_neg_curv,
        stat_rms_tol,
        stat_max_tol,
    ) = payload
    assert _SWEEP_ORACLE is not None
    verifier = MatrixFreeSaddleVerifier(
        _SWEEP_ORACLE,
        n_lanczos=int(n_lanczos),
        full_fd_hessian_max_atoms=int(full_fd_max_atoms),
        check_irc=True,
        irc_steps=int(irc_steps),
        irc_lbfgs_finish_steps=int(lbfgs_steps),
        prefer_negative_curvature=bool(prefer_neg_curv),
        require_stationary_grad=False,
        stationary_grad_rms_tol=float(stat_rms_tol),
        stationary_grad_max_tol=float(stat_max_tol),
    )
    mol_r = MoleculeInput(z_arr, r_ang, charge=float(charge), uhf=int(uhf))
    mol_ts = MoleculeInput(z_arr, x0_ang, charge=float(charge), uhf=int(uhf))
    _, ver = verifier.search_and_verify_single_ended(
        mol_ts,
        mol_r,
        b_r=b_r,
        b_pred=b_pred,
        gad_steps=int(gad_steps),
        seed_mode_mw=seed_mw,
    )
    bh = has_bridging_hydrogen(z_arr, ver.x_p_irc_ang)
    return {
        "reactant_id": str(rid),
        "proposal_idx": int(prop_idx),
        "status": str(ver.status),
        "converged": bool(ver.converged),
        "is_index1_saddle": bool(ver.is_index1_saddle),
        "irc_label": str(ver.irc_label),
        "channel_key": ver.channel_key,
        "channel_display": ver.channel_display,
        "stationary_ok": bool(ver.stationary_ok),
        "grad_rms_meh": float(ver.grad_rms_eh_bohr * 1000.0),
        "grad_max_meh": float(ver.grad_max_eh_bohr * 1000.0),
        "nu1_cm1": float(ver.nu1_cm1),
        "nu2_cm1": float(ver.nu2_cm1),
        "barrier_fwd_kcal": float(ver.barrier_fwd_kcal),
        "barrier_rev_kcal": float(ver.barrier_rev_kcal),
        "n_oracle_evals": int(ver.n_oracle_evals),
        "has_bridging_h": bool(bh),
    }


def _aggregate_sweep_rows(rows: list[dict[str, Any]], reactant_ids: list[str]) -> dict[str, Any]:
    n = len(rows)
    statuses = Counter(str(r["status"]) for r in rows)
    ver_rows = [r for r in rows if r["status"] == "verified_one_R"]
    stat_all = sum(1 for r in rows if r["stationary_ok"])
    stat_ver = sum(1 for r in ver_rows if r["stationary_ok"])
    bh_count = sum(1 for r in ver_rows if r["has_bridging_h"])
    uniq_chans = {(r["reactant_id"], r["channel_key"]) for r in ver_rows if r["channel_key"] is not None}
    chans_by_r: dict[str, set[str]] = defaultdict(set)
    for rid, ck in uniq_chans:
        chans_by_r[rid].add(ck)
    n_r = max(len(reactant_ids), 1)
    ge1 = sum(1 for rid in reactant_ids if len(chans_by_r[rid]) >= 1)
    ge2 = sum(1 for rid in reactant_ids if len(chans_by_r[rid]) >= 2)
    return {
        "n_proposals": n,
        "status_counts": dict(sorted(statuses.items())),
        "n_verified_one_R": len(ver_rows),
        "verified_one_R_rate": round(len(ver_rows) / max(n, 1), 4),
        "n_stationary_ok_all": stat_all,
        "stationary_ok_all_rate": round(stat_all / max(n, 1), 4),
        "n_stationary_and_verified_one_R": stat_ver,
        "stationary_among_verified_rate": round(stat_ver / max(len(ver_rows), 1), 4),
        "n_unique_channels": len(uniq_chans),
        "n_reactants_ge1_channel": ge1,
        "ge1_rate": round(ge1 / n_r, 4),
        "n_reactants_ge2_channels": ge2,
        "ge2_rate": round(ge2 / n_r, 4),
        "bridging_h_among_verified": bh_count,
        "grad_rms_meh_all": _summary_stats([_safe_float(r["grad_rms_meh"], float("nan")) for r in rows]),
        "grad_rms_meh_verified": _summary_stats([_safe_float(r["grad_rms_meh"], float("nan")) for r in ver_rows]),
        "total_oracle_evals": int(sum(int(r["n_oracle_evals"]) for r in rows)),
        "mean_oracle_evals": round(float(np.mean([r["n_oracle_evals"] for r in rows])), 2) if rows else 0.0,
    }


def _build_xtb_proposals(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str], str]:
    from rxnrlvr.data import load_records_npz

    records = load_records_npz(Path(args.dev_npz), require_single_ended=True)
    rec_by_id = {str(r.reaction_id): r for r in records}
    reactant_ids = [str(r.reaction_id) for r in records]
    proposals: list[dict[str, Any]] = []

    if args.fixed_x0_json is not None:
        fx_path = Path(args.fixed_x0_json)
        fx = json.loads(fx_path.read_text(encoding="utf-8"))
        items = fx.get("items", fx) if isinstance(fx, dict) else fx
        cnt_by_r: Counter[str] = Counter()
        for it in items:
            rid = str(it["reactant_id"])
            if rid not in rec_by_id:
                continue
            rec = rec_by_id[rid]
            p_idx = cnt_by_r[rid]
            cnt_by_r[rid] += 1
            x0 = np.asarray(it["x0_coords_ang"], dtype=np.float64).reshape(rec.n_atoms, 3)
            bp = np.asarray(it["b_pred"], dtype=np.float64) if it.get("b_pred") is not None else None
            smw = np.asarray(it["seed_mode_mw"], dtype=np.float64) if it.get("seed_mode_mw") is not None else None
            proposals.append({"rec": rec, "proposal_idx": p_idx, "x0_ang": x0, "b_pred": bp, "seed_mw": smw})
        return proposals, reactant_ids, f"fixed_x0:{fx_path}"

    # Sample once from Frozen_SFT checkpoint (lazy torch import)
    import torch

    from rxnrlvr.models.flow import collate_records, extract_coords_and_be
    from rxnrlvr.rlvr.trainer import load_checkpoint

    dev = torch.device(str(args.device))
    model, _ = load_checkpoint(Path(args.ckpt), device=dev, use_ema=True)
    model.eval()
    is_fact = bool(getattr(model.config, "factorized_event", False))
    has_mode = bool(getattr(model.config, "predict_mode", False)) and float(
        getattr(model.config, "mode_loss_weight", 0.0)
    ) > 0.0
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(args.seed))
    k_max = int(args.k_samples)

    with torch.no_grad():
        for rec in records:
            b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
            bk = b1.repeat_interleave(k_max)
            if is_fact:
                ev = model.sample_event_policy(bk, generator=gen)
                x_g, b_g, u_g = model.sample_ode_with_mode(
                    bk, n_steps=int(args.n_ode_steps), deterministic_prior=False, cond_delta_b=ev.delta_b, generator=gen
                )
            else:
                x_g, b_g, u_g = model.sample_ode_with_mode(
                    bk, n_steps=int(args.n_ode_steps), deterministic_prior=False, generator=gen
                )
            xs, bs = extract_coords_and_be(x_g, b_g, bk.mask)
            u_np = u_g.detach().cpu().numpy().astype(np.float64) if u_g is not None else None
            for k_i in range(k_max):
                smw = None
                if has_mode and u_np is not None:
                    ui = u_np[k_i, : rec.n_atoms].copy()
                    un = float(np.linalg.norm(ui))
                    if np.all(np.isfinite(ui)) and un > 1.0e-12:
                        smw = ui / un
                proposals.append(
                    {"rec": rec, "proposal_idx": k_i, "x0_ang": xs[k_i], "b_pred": bs[k_i], "seed_mw": smw}
                )
    return proposals, reactant_ids, f"ckpt:{args.ckpt}:K={k_max}:seed={args.seed}"


def run_xtb_gad_sweep(args: argparse.Namespace) -> int:
    gad_list = _parse_int_list(args.gad_steps_list)
    irc_list = _parse_int_list(args.irc_steps_list)
    lbfgs_list = _parse_int_list(args.lbfgs_finish_list)
    configs = list(itertools.product(gad_list, irc_list, lbfgs_list))
    out_dir = Path(args.out_dir)

    plan = {
        "schema": "rxnrlvr-v4-0-xtb-gad-sweep/v1",
        "dry_run": True,
        "dev_npz": str(args.dev_npz),
        "fixed_x0_json": str(args.fixed_x0_json) if args.fixed_x0_json else None,
        "ckpt": str(args.ckpt),
        "k_samples": int(args.k_samples),
        "oracle": str(args.oracle),
        "gad_steps_list": gad_list,
        "irc_steps_list": irc_list,
        "lbfgs_finish_list": lbfgs_list,
        "n_configs": len(configs),
        "n_lanczos": int(args.n_lanczos),
        "full_fd_max_atoms": int(args.full_fd_max_atoms),
        "prefer_negative_curvature": bool(args.prefer_negative_curvature),
        "stationary_rms_tol": float(args.stationary_rms_tol),
        "stationary_max_tol": float(args.stationary_max_tol),
        "out_dir": str(out_dir),
    }
    if args.dry_run:
        print(json.dumps(json_sanitize(plan), indent=2, allow_nan=False))
        return 0

    proposals, reactant_ids, source_tag = _build_xtb_proposals(args)
    t_start = time.monotonic()
    cfg_results: dict[str, dict[str, Any]] = {}
    cfg_rows: dict[str, list[dict[str, Any]]] = {}

    seen_rids: set[str] = set()
    ref_reactants: list[tuple[np.ndarray, np.ndarray]] = []
    for p in proposals:
        rid = str(p["rec"].reaction_id)
        if rid not in seen_rids:
            seen_rids.add(rid)
            ref_reactants.append(
                (
                    np.asarray(p["rec"].atomic_numbers, dtype=np.int32),
                    np.asarray(p["rec"].r_coords_ang, dtype=np.float64),
                )
            )

    n_workers = 1 if str(args.oracle).strip().lower() == "mock" else max(1, int(args.n_workers))
    executor: ProcessPoolExecutor | None = None
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        executor = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_sweep_worker,
            initargs=(str(args.oracle), ref_reactants),
        )
    else:
        _init_sweep_worker(str(args.oracle), ref_reactants)

    try:
        for gad_s, irc_s, lb_s in configs:
            tag = f"gad{gad_s}_irc{irc_s}_lb{lb_s}"
            payloads = [
                (
                    str(p["rec"].reaction_id),
                    int(p["proposal_idx"]),
                    np.asarray(p["rec"].atomic_numbers, dtype=np.int32),
                    np.asarray(p["rec"].r_coords_ang, dtype=np.float64),
                    np.asarray(p["rec"].b_r, dtype=np.float64) if p["rec"].b_r is not None else None,
                    float(p["rec"].charge),
                    int(p["rec"].uhf),
                    p["x0_ang"],
                    p["b_pred"],
                    p["seed_mw"],
                    int(gad_s),
                    int(irc_s),
                    int(lb_s),
                    int(args.n_lanczos),
                    int(args.full_fd_max_atoms),
                    bool(args.prefer_negative_curvature),
                    float(args.stationary_rms_tol),
                    float(args.stationary_max_tol),
                )
                for p in proposals
            ]
            t_c = time.monotonic()
            if executor is not None:
                rows = list(executor.map(_eval_one_proposal_task, payloads))
            else:
                rows = [_eval_one_proposal_task(pl) for pl in payloads]
            agg = _aggregate_sweep_rows(rows, reactant_ids)
            agg["wall_sec"] = round(time.monotonic() - t_c, 3)
            agg["config"] = {"gad_steps": gad_s, "irc_steps": irc_s, "lbfgs_finish_steps": lb_s}
            cfg_results[tag] = agg
            cfg_rows[tag] = rows
            print(
                f"  [XTB {tag:18s}] one_R={agg['n_verified_one_R']}/{agg['n_proposals']} "
                f"stat_ok={agg['n_stationary_and_verified_one_R']} uniq_ch={agg['n_unique_channels']} "
                f"bh={agg['bridging_h_among_verified']} evals={agg['total_oracle_evals']} "
                f"wall={agg['wall_sec']}s",
                flush=True,
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # Channel merge/split comparisons between early and late configs
    merge_split: dict[str, Any] = {}
    sorted_cfgs = sorted(configs)
    if len(sorted_cfgs) >= 2:
        t_first = f"gad{sorted_cfgs[0][0]}_irc{sorted_cfgs[0][1]}_lb{sorted_cfgs[0][2]}"
        t_last = f"gad{sorted_cfgs[-1][0]}_irc{sorted_cfgs[-1][1]}_lb{sorted_cfgs[-1][2]}"
        merge_split[f"{t_first}__to__{t_last}"] = compute_channel_merge_split(cfg_rows[t_first], cfg_rows[t_last])
    for irc_s in irc_list:
        for lb_s in lbfgs_list:
            g_sorted = sorted(gad_list)
            for ga, gb in zip(g_sorted[:-1], g_sorted[1:], strict=True):
                ta = f"gad{ga}_irc{irc_s}_lb{lb_s}"
                tb = f"gad{gb}_irc{irc_s}_lb{lb_s}"
                merge_split[f"{ta}__to__{tb}"] = compute_channel_merge_split(cfg_rows[ta], cfg_rows[tb])
    for gad_s in gad_list:
        i_sorted = sorted(irc_list)
        for ia, ib in zip(i_sorted[:-1], i_sorted[1:], strict=True):
            for lb_s in lbfgs_list:
                ta = f"gad{gad_s}_irc{ia}_lb{lb_s}"
                tb = f"gad{gad_s}_irc{ib}_lb{lb_s}"
                merge_split[f"{ta}__to__{tb}"] = compute_channel_merge_split(cfg_rows[ta], cfg_rows[tb])
        for irc_s in irc_list:
            l_sorted = sorted(lbfgs_list)
            for la, lb in zip(l_sorted[:-1], l_sorted[1:], strict=True):
                ta = f"gad{gad_s}_irc{irc_s}_lb{la}"
                tb = f"gad{gad_s}_irc{irc_s}_lb{lb}"
                merge_split[f"{ta}__to__{tb}"] = compute_channel_merge_split(cfg_rows[ta], cfg_rows[tb])

    summary = {
        **plan,
        "dry_run": False,
        "proposal_source": source_tag,
        "n_reactants": len(reactant_ids),
        "n_proposals_per_config": len(proposals),
        "repo_commit": _git_sha(REPO_ROOT),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "wall_sec": round(time.monotonic() - t_start, 3),
        "finished_utc": utc_now_iso(),
        "configs": cfg_results,
        "merge_split_analysis": merge_split,
        "per_config_rows": cfg_rows,
    }
    out_json = out_dir / "v4_0_xtb_gad_sweep_summary.json"
    digest = atomic_write_json(out_json, summary, write_sha256=True)
    print(f"\n=== [V4-0 XTB SWEEP DONE] -> {out_json} (sha256={digest[:12]}) ===", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V4-0 OptTS solver replay & GFN2 GAD/IRC sweep benchmark.")
    ap.add_argument("--mode", choices=("dft_replay", "xtb_gad_sweep"), required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true")

    # Mode 1: dft_replay
    ap.add_argument("--queue-json", type=Path, default=DEFAULT_QUEUE_JSON)
    ap.add_argument("--verdicts-json", type=Path, default=DEFAULT_VERDICTS_JSON)
    ap.add_argument("--max-candidates", type=int, default=16)
    ap.add_argument("--selection", choices=("quartiles", "fixed_bins", "sorted_grad"), default="quartiles")
    ap.add_argument("--n-pass-sanity", type=int, default=2)
    ap.add_argument("--solvers", type=str, default="prfo,prfo_v4,geometric_tric")
    ap.add_argument("--endpoint-optimizer", choices=("lbfgs", "geometric_tric"), default="lbfgs")
    ap.add_argument("--reuse-cached-prfo", dest="reuse_cached_prfo", action="store_true", default=True)
    ap.add_argument("--no-reuse-cached-prfo", dest="reuse_cached_prfo", action="store_false")
    ap.add_argument("--max-prfo-steps", type=int, default=80)
    ap.add_argument("--connectivity-steps", type=int, default=48)
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--grid-response", dest="grid_response", action="store_true", default=True)
    ap.add_argument("--no-grid-response", dest="grid_response", action="store_false")
    ap.add_argument("--density-fit", action="store_true", default=False)
    ap.add_argument("--conv-tol", type=float, default=1.0e-8)
    ap.add_argument("--max-cycle", type=int, default=120)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--max-calls", type=int, default=6000)
    ap.add_argument("--max-hessian-calls", type=int, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--final-hessian-on-fail", action="store_true", default=False)
    ap.add_argument("--seed-target-mode", action="store_true", default=False)
    ap.add_argument("--certify-rerouted-endpoints", action="store_true", default=False)

    # Mode 2: xtb_gad_sweep
    ap.add_argument("--dev-npz", type=Path, default=DEFAULT_DEV_NPZ)
    ap.add_argument("--fixed-x0-json", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_SFT_CKPT)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--n-ode-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gad-steps-list", type=str, default="10,20,30,50")
    ap.add_argument("--irc-steps-list", type=str, default="16,40")
    ap.add_argument("--lbfgs-finish-list", type=str, default="0,20")
    ap.add_argument("--n-lanczos", type=int, default=6)
    ap.add_argument("--full-fd-max-atoms", type=int, default=0)
    ap.add_argument("--prefer-negative-curvature", dest="prefer_negative_curvature", action="store_true", default=True)
    ap.add_argument("--no-prefer-negative-curvature", dest="prefer_negative_curvature", action="store_false")
    ap.add_argument("--oracle", choices=("tblite_gfn2_xtb", "mock"), default="tblite_gfn2_xtb")
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--stationary-rms-tol", type=float, default=2.5e-3)
    ap.add_argument("--stationary-max-tol", type=float, default=5.0e-3)
    ap.add_argument("--device", type=str, default="cpu")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.mode == "dft_replay":
        return run_dft_replay(args)
    return run_xtb_gad_sweep(args)


if __name__ == "__main__":
    raise SystemExit(main())
