#!/usr/bin/env python3
"""Issue #14 (V5-2): Paired GAD 30 vs 50 Channel-Merging DFT Pilot on BH9_01_25TS.

Two cleanly separated subcommands:

1. ``extract`` (runs in ``xtbflow`` CPU env on ``n2``; supports ``--oracle mock`` and
   ``--synthetic-proposals`` for fast CPU tests):
   - Deterministically reproduces the ``rxnrlvr-v40-begad-01`` ``dev15`` sweep proposals
     for ``--rxn-id`` (default ``BH9_01_25TS``, proposals ``0,1,2,3``) by advancing the
     identical ``torch.Generator`` RNG sequence through ``dev_hypothesis_radicals.npz``.
   - Runs a single continuous GAD trajectory up to ``max(step_budgets)`` (default ``30,50``),
     capturing exact prefix snapshots at every budget (``best_step``, ``best_grad_rms``,
     ``best_coords_ang``, Rayleigh quotient, early-stop step, and full step trace).
   - Recomputes the mass-weighted lowest mode ``v1_mw_unit`` and GFN2 verification directly
     AT each prefix's saved ``best_coords_ang`` (preventing coordinate/mode mismatch).
   - Cross-checks regenerated GFN2 scalars against ``--v4-sweep-summary`` when provided.
   - Deduplicates bit-identical snapshots across horizons (e.g. proposals converged before
     step 30), logging exact ``geometry_changed`` counts, and shuffles into a strictly
     blinded ``blind-quantum-audit-queue/v1`` JSON + sealed mapping key JSON (with
     ``.sha256`` sidecars) ready for ``scripts/v3_2_blind_dft_audit.py``.

2. ``decode`` (100% torch-free; runs in ``xtbflow-qc`` or local CPU):
   - Enforces SHA-256 lock verification of the DFT verdicts JSON BEFORE opening the sealed
     mapping key (Scientific Redline 4).
   - Keeps ``passed_full_certification`` strictly separate from ``rerouted_certified``
     (``product_mismatch`` is NEVER promoted to strict pass), recomputes atom-mapped bond
     breaks/forms ``(i, j)`` with reactant site degrees and new v4 ``joint=``
     :func:`rxnrlvr.geometry.canonical_channel_key` directly from DFT endpoints, computes
     unified reactant conformer energy offsets and pairwise Kabsch RMSDs (all-atom & heavy),
     and evaluates strict 4/4 merge criteria on target pair ``[0, 2]``, control pair
     ``[1, 3]``, and all other pairs.
   - Writes standalone full diagnostic JSON + optional compact ``--evidence-out`` JSON
     (stripping raw coordinates/matrices for ``docs/evidence/``).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rxnrlvr.thread_env import pin_single_thread_blas

pin_single_thread_blas()

import argparse
import itertools
import json
import math
import re
import socket
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    ANGSTROM_PER_BOHR,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    Z_TO_SYMBOL,
    be_change_reaction_seed,
    canonical_channel_key,
    canonical_graph_key,
    canonicalize_mode_sign,
    cart_mode_to_mw,
    covalent_adjacency,
    internal_mw_basis,
    kabsch_rmsd,
    min_interatomic_distance,
    mw_mode_to_cart,
)
from rxnrlvr.io_utils import (
    assert_no_blind_key_fields,
    atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_file,
)
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.qct.dynamics import atomic_masses_au
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier

BLIND_QUEUE_SCHEMA = "blind-quantum-audit-queue/v1"
MAPPING_KEY_SCHEMA = "rxnrlvr-v5-2-issue14-mapping-key/v1"
DECODE_REPORT_SCHEMA = "rxnrlvr-v5-2-issue14-pilot-decode/v1"
EXTRACT_REPORT_SCHEMA = "rxnrlvr-v5-2-issue14-extract-report/v1"

DEFAULT_DATA_DIR = default_data_dir()
DEFAULT_DEV_NPZ = DEFAULT_DATA_DIR / "frozen_v4" / "dev_hypothesis_radicals.npz"
DEFAULT_SFT_CKPT = DEFAULT_DATA_DIR / "runs" / "v2_1b" / "se3d_seed0.pt"
DEFAULT_V4_SWEEP_SUMMARY = DEFAULT_DATA_DIR / "v4" / "v4_0_gad_sweep" / "v4_0_xtb_gad_sweep_summary.json"
DEFAULT_OUT_DIR = DEFAULT_DATA_DIR / "v5" / "v5_2_issue14"

# Exact forbidden key guards matching scripts/v3_2_blind_dft_audit.py PLUS Issue #14 timepoint/proposal leaks.
FORBIDDEN_QUEUE_TOP_KEYS: frozenset[str] = frozenset(
    {
        "uuid_to_members",
        "uuid_to_member",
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
        "gad_steps",
        "step_budget",
        "best_step",
        "proposal_idx",
        "timepoint",
        "horizon",
        "early",
        "late",
        "pair_role",
    }
)
FORBIDDEN_CANDIDATE_KEY_RE = re.compile(
    r"(?:^|_)(?:arm|arms|ckpt|checkpoint|checkpoints|method|model|policy|provenance|"
    r"seed|members|mapping|gad_steps|step_budget|best_step|proposal_idx|timepoint|"
    r"horizon|early|late|pair_role)(?:$|_)"
)
FORBIDDEN_CANDIDATE_SUBSTRINGS: tuple[str, ...] = (
    "source_",
    "discovered_by",
    "k_index",
    "k_idx",
    "sample_idx",
    "parent_rank",
    "uuid_to_members",
    "mapping_key",
    "proposal_idx",
    "gad_steps",
    "step_budget",
    "best_step",
    "timepoint",
    "pair_role",
)

STRICT_TS_GRAD_RMS_MEH_MAX = 1.0
STRICT_TS_GRAD_MAX_MEH_MAX = 2.5
STRICT_TS_NU1_MAX_CM1 = -50.0
STRICT_TS_NU2_MIN_CM1 = 0.0
STRICT_ENDPOINT_GRAD_RMS_MEH_MAX = 1.5
STRICT_MIN_IMAG_TOL_CM1 = 0.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_int_list(spec: str) -> list[int]:
    vals = [int(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integer list, got {spec!r}")
    return vals


def _parse_pair(spec: str) -> tuple[int, int]:
    vals = _parse_int_list(spec)
    if len(vals) != 2 or vals[0] == vals[1]:
        raise ValueError(f"Expected a pair of 2 distinct integers (e.g. '0,2'), got {spec!r}")
    return (int(vals[0]), int(vals[1]))


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _is_forbidden_candidate_key(key: str) -> bool:
    low = str(key).lower()
    if low in FORBIDDEN_CANDIDATE_KEYS:
        return True
    if FORBIDDEN_CANDIDATE_KEY_RE.search(low) is not None:
        return True
    return any(sub in low for sub in FORBIDDEN_CANDIDATE_SUBSTRINGS)


def validate_blinded_queue_payload(payload: dict[str, Any], *, context: str = "v5_2_issue14") -> None:
    """Fail-closed validation ensuring blinded queue passes ``v3_2_blind_dft_audit`` and leaks no timepoint/proposal info."""
    if not isinstance(payload, dict):
        raise ValueError(f"{context}: blinded queue payload must be a dict")
    if payload.get("schema") != BLIND_QUEUE_SCHEMA:
        raise ValueError(f"{context}: unexpected schema {payload.get('schema')!r}; expected {BLIND_QUEUE_SCHEMA!r}")
    bad_top = sorted(FORBIDDEN_QUEUE_TOP_KEYS.intersection(payload.keys()))
    if bad_top:
        raise ValueError(f"{context}: forbidden top-level keys in blinded queue: {bad_top}")
    assert_no_blind_key_fields(payload, context=context)

    cands = payload.get("candidates")
    if not isinstance(cands, list) or not cands:
        raise ValueError(f"{context}: blinded queue must contain a non-empty 'candidates' list")
    seen_uuids: set[str] = set()
    for idx, c in enumerate(cands):
        if not isinstance(c, dict):
            raise ValueError(f"{context}: candidate[{idx}] must be a dict")
        bad_c = sorted(str(k) for k in c.keys() if _is_forbidden_candidate_key(str(k)))
        if bad_c:
            raise ValueError(f"{context}: candidate[{idx}] contains forbidden leakage keys: {bad_c}")
        u = c.get("candidate_uuid")
        if not isinstance(u, str) or not u.strip():
            raise ValueError(f"{context}: candidate[{idx}] missing non-empty candidate_uuid")
        if u in seen_uuids:
            raise ValueError(f"{context}: duplicate candidate_uuid {u!r}")
        seen_uuids.add(u)
        charge = c.get("charge")
        uhf = c.get("uhf")
        if not isinstance(charge, (int, float)) or isinstance(charge, bool) or not math.isfinite(float(charge)):
            raise ValueError(f"{context}: candidate {u} missing explicit finite charge")
        if not isinstance(uhf, int) or isinstance(uhf, bool) or uhf < 0:
            raise ValueError(f"{context}: candidate {u} missing explicit non-negative int uhf")
        for req in ("atomic_numbers", "r_coords_ang", "ts_coords_ang"):
            if c.get(req) is None:
                raise ValueError(f"{context}: candidate {u} missing required field {req!r}")


# ---------------------------------------------------------------------------
# Lightweight E(3)-invariant reactant-only mock oracle (CPU unit tests)
# ---------------------------------------------------------------------------


class PilotMockOracle(QuantumOracle):
    """Lightweight analytical double-well mock oracle built strictly from reactant geometry."""

    name = "v5_2_issue14_mock"
    capabilities = OracleCapabilities(
        name="v5_2_issue14_mock",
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


# ---------------------------------------------------------------------------
# Continuous GAD trajectory with exact prefix snapshots
# ---------------------------------------------------------------------------


@dataclass
class GADPrefixSnapshot:
    step_budget: int
    best_step: int
    selected_via_neg_curv: bool
    best_grad_rms_eh_bohr: float
    best_rayleigh: float
    best_coords_ang: np.ndarray
    best_v_cart_unit: np.ndarray | None
    n_gad_evals: int
    steps_executed: int
    early_stopped: bool
    early_stop_step: int | None
    aborted_reason: str | None


def run_gad_prefix_snapshots(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    step_budgets: list[int],
    *,
    seed_cart_dir: np.ndarray | None = None,
    seed_mode_mw: np.ndarray | None = None,
    step_scale_bohr: float = 0.35,
    max_step_ang: float = 0.06,
    mode_step: float = 0.45,
    delta_bohr: float = 2.0e-3,
    grad_tol_eh_bohr: float = 1.0e-3,
    prefer_negative_curvature: bool = True,
) -> tuple[dict[int, GADPrefixSnapshot], list[dict[str, Any]]]:
    """Run one continuous Cartesian GAD trajectory up to ``max(step_budgets)`` and capture exact prefix snapshots.

    Mathematically identical to calling :func:`rxnrlvr.verifier.saddle.gentlest_ascent_search`
    separately at each ``n_steps in step_budgets``, while recording exact ``best_step``,
    ``best_rayleigh``, early-stop status, and a compact per-step trace.
    """
    if seed_cart_dir is not None and seed_mode_mw is not None:
        raise ValueError("Pass at most one of seed_cart_dir and seed_mode_mw")
    budgets_sorted = sorted({int(b) for b in step_budgets})
    if not budgets_sorted or budgets_sorted[0] < 0:
        raise ValueError(f"step_budgets must be non-empty non-negative ints, got {step_budgets!r}")
    max_steps = budgets_sorted[-1]
    budget_set = set(budgets_sorted)

    n_at = mol_init.n_atoms
    unit_masses = np.ones(n_at, dtype=np.float64)
    coords_ang = np.asarray(mol_init.coords_ang, dtype=np.float64).copy()

    q_int = internal_mw_basis(coords_ang * BOHR_PER_ANGSTROM, unit_masses)
    if q_int.shape[1] == 0:
        empty_snaps = {
            b: GADPrefixSnapshot(
                step_budget=b,
                best_step=0,
                selected_via_neg_curv=False,
                best_grad_rms_eh_bohr=float("nan"),
                best_rayleigh=float("nan"),
                best_coords_ang=coords_ang.copy(),
                best_v_cart_unit=None,
                n_gad_evals=0,
                steps_executed=0,
                early_stopped=False,
                early_stop_step=None,
                aborted_reason="zero_internal_dof",
            )
            for b in budgets_sorted
        }
        return empty_snaps, []

    v: np.ndarray | None = None
    if seed_mode_mw is not None:
        smw = np.asarray(seed_mode_mw, dtype=np.float64)
        if np.all(np.isfinite(smw)):
            masses = atomic_masses_au(mol_init.atomic_numbers)
            seed_cart = mw_mode_to_cart(smw, coords_ang, masses, project_cart_tr=True)
            if np.all(np.isfinite(seed_cart)):
                v = q_int @ (q_int.T @ seed_cart.ravel())
    elif seed_cart_dir is not None:
        sc = np.asarray(seed_cart_dir, dtype=np.float64).ravel()
        if np.all(np.isfinite(sc)):
            v = q_int @ (q_int.T @ sc)
    v_norm = float(np.linalg.norm(v)) if v is not None else float("nan")
    v = v / v_norm if (v is not None and np.isfinite(v_norm) and v_norm > 1.0e-12) else q_int[:, 0].copy()

    n_evals = 0
    best_coords = coords_ang.copy()
    best_v = v.copy()
    best_grad = float("inf")
    best_rayleigh = float("nan")
    best_step = 0

    best_neg_coords: np.ndarray | None = None
    best_neg_v: np.ndarray | None = None
    best_neg_grad = float("inf")
    best_neg_rayleigh = float("nan")
    best_neg_step = 0

    prev_grad = float("inf")
    cur_step_scale = float(step_scale_bohr)
    steps_executed = 0
    early_stopped = False
    early_stop_step: int | None = None
    aborted_reason: str | None = None

    snapshots: dict[int, GADPrefixSnapshot] = {}
    step_trace: list[dict[str, Any]] = []

    def _make_snapshot(budget: int) -> GADPrefixSnapshot:
        if prefer_negative_curvature and best_neg_coords is not None and best_neg_v is not None:
            ret_coords = best_neg_coords.copy()
            ret_v = best_neg_v.copy()
            sel_step = best_neg_step
            sel_grad = best_neg_grad
            sel_ray = best_neg_rayleigh
            via_neg = True
        else:
            ret_coords = best_coords.copy()
            ret_v = best_v.copy()
            sel_step = best_step
            sel_grad = best_grad
            sel_ray = best_rayleigh
            via_neg = False
        v1_cart = ret_v.reshape(n_at, 3)
        v1_nrm = float(np.linalg.norm(v1_cart))
        v1_unit = (v1_cart / v1_nrm).copy() if (np.isfinite(v1_nrm) and v1_nrm > 1.0e-14) else None
        return GADPrefixSnapshot(
            step_budget=int(budget),
            best_step=int(sel_step),
            selected_via_neg_curv=bool(via_neg),
            best_grad_rms_eh_bohr=float(sel_grad),
            best_rayleigh=float(sel_ray),
            best_coords_ang=ret_coords,
            best_v_cart_unit=v1_unit,
            n_gad_evals=int(n_evals),
            steps_executed=int(steps_executed),
            early_stopped=bool(early_stopped),
            early_stop_step=early_stop_step,
            aborted_reason=aborted_reason,
        )

    if 0 in budget_set:
        snapshots[0] = _make_snapshot(0)

    for step_idx in range(max_steps):
        step_num = step_idx + 1
        q_int = internal_mw_basis(coords_ang * BOHR_PER_ANGSTROM, unit_masses)
        v = q_int @ (q_int.T @ v)
        vn = float(np.linalg.norm(v))
        if vn < 1.0e-12:
            aborted_reason = "vanishing_mode_norm"
            break
        v /= vn

        dv_ang = (v.reshape(n_at, 3) * delta_bohr) * ANGSTROM_PER_BOHR
        m0 = MoleculeInput(mol_init.atomic_numbers, coords_ang, mol_init.charge, mol_init.uhf)
        mp = MoleculeInput(mol_init.atomic_numbers, coords_ang + dv_ang, mol_init.charge, mol_init.uhf)
        mm = MoleculeInput(mol_init.atomic_numbers, coords_ang - dv_ang, mol_init.charge, mol_init.uhf)
        res = oracle.evaluate_batch([m0, mp, mm], want_forces=True)
        n_evals += 3
        if (not bool(np.all(res.converged))) or res.forces_eh_bohr is None:
            aborted_reason = "oracle_scf_fail"
            break

        f0 = res.forces_eh_bohr[0]
        fp = res.forces_eh_bohr[1]
        fm = res.forces_eh_bohr[2]
        if (
            (not np.all(np.isfinite(f0)))
            or (not np.all(np.isfinite(fp)))
            or (not np.all(np.isfinite(fm)))
        ):
            aborted_reason = "non_finite_forces"
            break

        steps_executed = step_num
        e0 = float(res.energies_eh[0])
        g_rms = float(np.sqrt(np.mean(f0 * f0)))
        hv_raw = -(fp.ravel() - fm.ravel()) / (2.0 * delta_bohr)
        hv = q_int @ (q_int.T @ hv_raw)
        rayleigh = float(np.dot(v, hv))

        if np.isfinite(g_rms) and g_rms < best_grad:
            best_grad = g_rms
            best_coords = coords_ang.copy()
            best_v = v.copy()
            best_rayleigh = rayleigh
            best_step = step_num
        if np.isfinite(g_rms) and np.isfinite(rayleigh) and rayleigh < 0.0 and g_rms < best_neg_grad:
            best_neg_grad = g_rms
            best_neg_coords = coords_ang.copy()
            best_neg_v = v.copy()
            best_neg_rayleigh = rayleigh
            best_neg_step = step_num

        mode_grad = hv - rayleigh * v
        mg_norm = float(np.linalg.norm(mode_grad))
        hit_early_stop = bool(
            g_rms < grad_tol_eh_bohr
            and ((not prefer_negative_curvature) or (np.isfinite(rayleigh) and rayleigh < 0.0) or mg_norm <= 1.0e-10)
        )
        if hit_early_stop:
            early_stopped = True
            early_stop_step = step_num
            step_trace.append(
                {
                    "step": step_num,
                    "energy_eh": e0,
                    "grad_rms_meh": g_rms * 1000.0,
                    "rayleigh": rayleigh,
                    "step_accepted": False,
                    "early_stopped": True,
                }
            )
            if step_num in budget_set:
                snapshots[step_num] = _make_snapshot(step_num)
            break

        if np.isfinite(prev_grad):
            if g_rms > prev_grad * 1.02:
                cur_step_scale = max(cur_step_scale * 0.5, 0.04)
            elif g_rms < prev_grad * 0.98:
                cur_step_scale = min(cur_step_scale * 1.15, 0.90)
        prev_grad = g_rms

        if mg_norm > 1.0e-12:
            angle = min(float(mode_step), 0.5 * mg_norm / (abs(rayleigh) + mg_norm + 1.0e-12))
            v = v - angle * (mode_grad / mg_norm)
            v = q_int @ (q_int.T @ v)
            v /= max(float(np.linalg.norm(v)), 1.0e-12)

        u_cart = v.reshape(n_at, 3)
        f_int = (q_int @ (q_int.T @ f0.ravel())).reshape(n_at, 3)
        f_gad = f_int - 2.0 * float(np.sum(f_int * u_cart)) * u_cart
        f_gad = f_gad - np.mean(f_gad, axis=0, keepdims=True)
        dx_ang = f_gad * (cur_step_scale * ANGSTROM_PER_BOHR)
        max_atom_step = float(np.max(np.linalg.norm(dx_ang, axis=-1)))
        if max_atom_step > max_step_ang:
            dx_ang = dx_ang * (max_step_ang / max_atom_step)

        cand = coords_ang + dx_ang
        step_accepted = min_interatomic_distance(cand) >= 0.55
        if step_accepted:
            coords_ang = cand
        else:
            cur_step_scale *= 0.5

        step_trace.append(
            {
                "step": step_num,
                "energy_eh": e0,
                "grad_rms_meh": g_rms * 1000.0,
                "rayleigh": rayleigh,
                "step_accepted": bool(step_accepted),
                "early_stopped": False,
            }
        )
        if step_num in budget_set:
            snapshots[step_num] = _make_snapshot(step_num)

    # Any budgets >= early-stop or abort step receive the identical terminal snapshot.
    for b in budgets_sorted:
        if b not in snapshots:
            snapshots[b] = _make_snapshot(b)

    return snapshots, step_trace


def _mode_angle_deg(v_a: np.ndarray | None, v_b: np.ndarray | None) -> float | None:
    if v_a is None or v_b is None:
        return None
    a = np.asarray(v_a, dtype=np.float64).ravel()
    b = np.asarray(v_b, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0 or (not np.all(np.isfinite(a))) or (not np.all(np.isfinite(b))):
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1.0e-12 or nb <= 1.0e-12:
        return None
    cos_val = min(1.0, max(0.0, abs(float(np.dot(a, b)) / (na * nb))))
    return float(math.degrees(math.acos(cos_val)))


def _heavy_and_all_kabsch_rmsd(
    z: np.ndarray,
    coords_a: np.ndarray | None,
    coords_b: np.ndarray | None,
) -> dict[str, float | None]:
    if coords_a is None or coords_b is None:
        return {"all_atom_rmsd_ang": None, "heavy_atom_rmsd_ang": None}
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        return {"all_atom_rmsd_ang": None, "heavy_atom_rmsd_ang": None}
    if (not np.all(np.isfinite(a))) or (not np.all(np.isfinite(b))):
        return {"all_atom_rmsd_ang": None, "heavy_atom_rmsd_ang": None}
    all_rmsd = float(kabsch_rmsd(a, b))
    z_arr = np.asarray(z, dtype=np.int32).ravel()
    heavy = z_arr > 1
    heavy_rmsd = float(kabsch_rmsd(a[heavy], b[heavy])) if int(np.sum(heavy)) >= 3 else all_rmsd
    return {"all_atom_rmsd_ang": all_rmsd, "heavy_atom_rmsd_ang": heavy_rmsd}


def extract_atom_mapped_bond_edits(
    atomic_numbers: np.ndarray,
    adj_r: np.ndarray,
    adj_p: np.ndarray,
) -> dict[str, Any]:
    """Return exact atom-mapped bond breaks and forms with element symbols and reactant site degrees."""
    z = np.asarray(atomic_numbers, dtype=np.int32).ravel()
    ar = np.asarray(adj_r, dtype=bool)
    ap = np.asarray(adj_p, dtype=bool)
    ar = ar | ar.T
    ap = ap | ap.T
    np.fill_diagonal(ar, False)
    np.fill_diagonal(ap, False)
    n = int(len(z))
    r_deg = [int(np.sum(ar[i])) for i in range(n)]
    p_deg = [int(np.sum(ap[i])) for i in range(n)]
    r_heavy_deg = [int(np.sum(ar[i] & (z > 1))) for i in range(n)]

    broken: list[dict[str, Any]] = []
    formed: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if ar[i, j] and (not ap[i, j]):
                broken.append(
                    {
                        "atoms": [int(i), int(j)],
                        "atomic_numbers": [int(z[i]), int(z[j])],
                        "elements": [Z_TO_SYMBOL.get(int(z[i]), str(int(z[i]))), Z_TO_SYMBOL.get(int(z[j]), str(int(z[j])))],
                        "r_degrees": [r_deg[i], r_deg[j]],
                        "r_heavy_degrees": [r_heavy_deg[i], r_heavy_deg[j]],
                        "p_degrees": [p_deg[i], p_deg[j]],
                    }
                )
            elif (not ar[i, j]) and ap[i, j]:
                formed.append(
                    {
                        "atoms": [int(i), int(j)],
                        "atomic_numbers": [int(z[i]), int(z[j])],
                        "elements": [Z_TO_SYMBOL.get(int(z[i]), str(int(z[i]))), Z_TO_SYMBOL.get(int(z[j]), str(int(z[j])))],
                        "r_degrees": [r_deg[i], r_deg[j]],
                        "r_heavy_degrees": [r_heavy_deg[i], r_heavy_deg[j]],
                        "p_degrees": [p_deg[i], p_deg[j]],
                    }
                )
    return {
        "n_broken": len(broken),
        "n_formed": len(formed),
        "broken_bonds": broken,
        "formed_bonds": formed,
    }


# ---------------------------------------------------------------------------
# Extract stage: proposal loading, continuous GAD + verification, blinding
# ---------------------------------------------------------------------------


def _build_synthetic_proposals(
    rxn_id: str,
    k_samples: int,
    seed: int,
    dev_npz: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Torch-free synthetic proposals for fast CPU mock-oracle testing."""
    rng = np.random.default_rng(int(seed))
    if dev_npz is not None and dev_npz.is_file():
        from rxnrlvr.data import load_records_npz

        records = load_records_npz(dev_npz, require_single_ended=True)
        rec = next((r for r in records if str(r.reaction_id) == rxn_id), records[0])
        z_arr = np.asarray(rec.atomic_numbers, dtype=np.int32)
        r_ang = np.asarray(rec.r_coords_ang, dtype=np.float64)
        b_r = np.asarray(rec.b_r, dtype=np.float64) if rec.b_r is not None else None
        charge = float(rec.charge)
        uhf = int(rec.uhf)
        actual_rxn_id = str(rec.reaction_id)
    else:
        # Small 5-atom CH3-H-like radical (C + 3H + H, uhf=1) or C2H3 radical (2C + 3H, uhf=1)
        z_arr = np.array([6, 6, 1, 1, 1], dtype=np.int32)
        r_ang = np.array(
            [
                [-0.67, 0.00, 0.00],
                [0.67, 0.00, 0.00],
                [-1.23, 0.93, 0.00],
                [-1.23, -0.93, 0.00],
                [1.23, 0.93, 0.00],
            ],
            dtype=np.float64,
        )
        r_ang -= r_ang.mean(axis=0, keepdims=True)
        b_r = covalent_adjacency(z_arr, r_ang).astype(np.float64)
        charge = 0.0
        uhf = 1
        actual_rxn_id = rxn_id

    adj_r = covalent_adjacency(z_arr, r_ang)
    bonds = [(i, j) for i in range(len(z_arr)) for j in range(i + 1, len(z_arr)) if bool(adj_r[i, j])]
    proposals: list[dict[str, Any]] = []
    for k_i in range(int(k_samples)):
        disp = np.zeros_like(r_ang, dtype=np.float64)
        if bonds:
            bi, bj = bonds[k_i % len(bonds)]
            vec = r_ang[bj] - r_ang[bi]
            vn = float(np.linalg.norm(vec))
            u = vec / vn if vn > 1.0e-6 else np.array([1.0, 0.0, 0.0])
            scale = 0.25 + 0.15 * float(k_i)
            disp[bj] += scale * u
            disp[bi] -= 0.2 * scale * u
        disp += rng.normal(0.0, 0.04, size=r_ang.shape)
        disp -= disp.mean(axis=0, keepdims=True)
        x0 = r_ang + disp
        proposals.append(
            {
                "proposal_idx": k_i,
                "x0_ang": x0,
                "b_pred": b_r.copy() if b_r is not None else None,
                "seed_mw": None,
            }
        )
    reactant_info = {
        "reactant_id": actual_rxn_id,
        "atomic_numbers": z_arr,
        "r_coords_ang": r_ang,
        "b_r": b_r,
        "charge": charge,
        "uhf": uhf,
    }
    return reactant_info, proposals


def _load_fixed_x0_proposals(
    fixed_x0_json: Path,
    dev_npz: Path,
    rxn_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Torch-free loader for pre-generated fixed ``x0`` proposals matching ``v4_0_optts_solver_bench``."""
    from rxnrlvr.data import load_records_npz

    records = load_records_npz(dev_npz, require_single_ended=True)
    rec = next((r for r in records if str(r.reaction_id) == rxn_id), None)
    if rec is None:
        raise KeyError(f"Reactant {rxn_id!r} not found in {dev_npz}")
    fx = json.loads(fixed_x0_json.read_text(encoding="utf-8"))
    items = fx.get("items", fx) if isinstance(fx, dict) else fx
    proposals: list[dict[str, Any]] = []
    p_idx = 0
    for it in items:
        if str(it.get("reactant_id")) != rxn_id:
            continue
        x0 = np.asarray(it["x0_coords_ang"], dtype=np.float64).reshape(rec.n_atoms, 3)
        bp = np.asarray(it["b_pred"], dtype=np.float64) if it.get("b_pred") is not None else None
        smw = np.asarray(it["seed_mode_mw"], dtype=np.float64) if it.get("seed_mode_mw") is not None else None
        proposals.append({"proposal_idx": p_idx, "x0_ang": x0, "b_pred": bp, "seed_mw": smw})
        p_idx += 1
    if not proposals:
        raise ValueError(f"No proposals found for {rxn_id!r} in {fixed_x0_json}")
    reactant_info = {
        "reactant_id": str(rec.reaction_id),
        "atomic_numbers": np.asarray(rec.atomic_numbers, dtype=np.int32),
        "r_coords_ang": np.asarray(rec.r_coords_ang, dtype=np.float64),
        "b_r": np.asarray(rec.b_r, dtype=np.float64) if rec.b_r is not None else None,
        "charge": float(rec.charge),
        "uhf": int(rec.uhf),
    }
    return reactant_info, proposals


def _sample_checkpoint_proposals_exact_v4_rng(
    dev_npz: Path,
    ckpt_path: Path,
    rxn_id: str,
    *,
    k_samples: int = 4,
    n_ode_steps: int = 24,
    seed: int = 2026,
    device: str = "cpu",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reproduce ``v4_0_optts_solver_bench._build_xtb_proposals`` RNG stream identically up to ``rxn_id``.

    Lazily imports ``torch``, ``rxnrlvr.models.flow``, and ``rxnrlvr.rlvr.trainer`` so this
    script remains 100% torch-free at top-level and during ``decode``.
    """
    import torch

    from rxnrlvr.data import load_records_npz
    from rxnrlvr.models.flow import collate_records, extract_coords_and_be
    from rxnrlvr.rlvr.trainer import load_checkpoint

    records = load_records_npz(dev_npz, require_single_ended=True)
    if not any(str(r.reaction_id) == rxn_id for r in records):
        raise KeyError(f"Reactant {rxn_id!r} not found in {dev_npz}")

    dev = torch.device(str(device))
    model, _ = load_checkpoint(ckpt_path, device=dev, use_ema=True)
    model.eval()
    is_fact = bool(getattr(model.config, "factorized_event", False))
    has_mode = bool(getattr(model.config, "predict_mode", False)) and float(
        getattr(model.config, "mode_loss_weight", 0.0)
    ) > 0.0
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    k_max = int(k_samples)

    with torch.no_grad():
        for rec in records:
            b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
            bk = b1.repeat_interleave(k_max)
            if is_fact:
                ev = model.sample_event_policy(bk, generator=gen)
                x_g, b_g, u_g = model.sample_ode_with_mode(
                    bk,
                    n_steps=int(n_ode_steps),
                    deterministic_prior=False,
                    cond_delta_b=ev.delta_b,
                    generator=gen,
                )
            else:
                x_g, b_g, u_g = model.sample_ode_with_mode(
                    bk,
                    n_steps=int(n_ode_steps),
                    deterministic_prior=False,
                    generator=gen,
                )
            if str(rec.reaction_id) != rxn_id:
                continue
            xs, bs = extract_coords_and_be(x_g, b_g, bk.mask)
            u_np = u_g.detach().cpu().numpy().astype(np.float64) if u_g is not None else None
            proposals: list[dict[str, Any]] = []
            for k_i in range(k_max):
                smw = None
                if has_mode and u_np is not None:
                    ui = u_np[k_i, : rec.n_atoms].copy()
                    un = float(np.linalg.norm(ui))
                    if np.all(np.isfinite(ui)) and un > 1.0e-12:
                        smw = ui / un
                proposals.append(
                    {
                        "proposal_idx": k_i,
                        "x0_ang": np.asarray(xs[k_i], dtype=np.float64),
                        "b_pred": np.asarray(bs[k_i], dtype=np.float64),
                        "seed_mw": smw,
                    }
                )
            reactant_info = {
                "reactant_id": str(rec.reaction_id),
                "atomic_numbers": np.asarray(rec.atomic_numbers, dtype=np.int32),
                "r_coords_ang": np.asarray(rec.r_coords_ang, dtype=np.float64),
                "b_r": np.asarray(rec.b_r, dtype=np.float64) if rec.b_r is not None else None,
                "charge": float(rec.charge),
                "uhf": int(rec.uhf),
            }
            return reactant_info, proposals

    raise RuntimeError(f"Unreachable: {rxn_id!r} not yielded during record iteration")


def extract_branch_snapshots(
    oracle: QuantumOracle,
    reactant_info: dict[str, Any],
    proposals: list[dict[str, Any]],
    *,
    step_budgets: list[int] = [30, 50],
    irc_steps: int = 16,
    lbfgs_finish_steps: int = 0,
    n_lanczos: int = 12,
    full_fd_max_atoms: int = 0,
    prefer_negative_curvature: bool = True,
    stationary_rms_tol: float = 2.5e-3,
    stationary_max_tol: float = 5.0e-3,
    v4_sweep_summary: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Run continuous GAD trajectories + per-prefix verification & mode recomputation at ``best_coords_ang``."""
    rid = str(reactant_info["reactant_id"])
    z_arr = np.asarray(reactant_info["atomic_numbers"], dtype=np.int32)
    r_ang = np.asarray(reactant_info["r_coords_ang"], dtype=np.float64)
    b_r = np.asarray(reactant_info["b_r"], dtype=np.float64) if reactant_info.get("b_r") is not None else None
    charge = float(reactant_info["charge"])
    uhf = int(reactant_info["uhf"])
    n_atoms = int(len(z_arr))
    masses = atomic_masses_au(z_arr)
    adj_r = covalent_adjacency(z_arr, r_ang)

    verifier = MatrixFreeSaddleVerifier(
        oracle,
        n_lanczos=int(n_lanczos),
        full_fd_hessian_max_atoms=int(full_fd_max_atoms),
        check_irc=True,
        irc_steps=int(irc_steps),
        irc_lbfgs_finish_steps=int(lbfgs_finish_steps),
        prefer_negative_curvature=bool(prefer_negative_curvature),
        require_stationary_grad=False,
        stationary_grad_rms_tol=float(stationary_rms_tol),
        stationary_grad_max_tol=float(stationary_max_tol),
    )
    mol_r = MoleculeInput(z_arr, r_ang, charge=charge, uhf=uhf)

    # Index archived v4 sweep rows if provided for cross-check parity
    archived_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    if isinstance(v4_sweep_summary, dict):
        pcr = v4_sweep_summary.get("per_config_rows", {})
        if isinstance(pcr, dict):
            for b in step_budgets:
                cfg_tag = f"gad{int(b)}_irc{int(irc_steps)}_lb{int(lbfgs_finish_steps)}"
                for row in pcr.get(cfg_tag, []):
                    if str(row.get("reactant_id")) == rid:
                        archived_lookup[(int(row["proposal_idx"]), int(b))] = row

    branches: list[dict[str, Any]] = []
    per_proposal_meta: dict[int, dict[str, Any]] = {}
    budgets_sorted = sorted({int(b) for b in step_budgets})

    for prop in proposals:
        p_idx = int(prop["proposal_idx"])
        x0_ang = np.asarray(prop["x0_ang"], dtype=np.float64).reshape(n_atoms, 3)
        b_pred = np.asarray(prop["b_pred"], dtype=np.float64) if prop.get("b_pred") is not None else None
        seed_mw = prop.get("seed_mw")
        seed_mw_in: np.ndarray | None = None
        if seed_mw is not None:
            smw = np.asarray(seed_mw, dtype=np.float64)
            if np.all(np.isfinite(smw)) and float(np.linalg.norm(smw)) > 1.0e-12:
                seed_mw_in = smw.reshape(n_atoms, 3)

        mol_ts_init = MoleculeInput(z_arr, x0_ang, charge=charge, uhf=uhf)
        can_run_gad = bool(
            max(budgets_sorted) > 0
            and np.all(np.isfinite(x0_ang))
            and min_interatomic_distance(x0_ang) >= verifier.cfg.min_dist_cutoff_ang
        )
        if can_run_gad:
            seed_dir = None
            if seed_mw_in is None:
                seed_dir = (
                    be_change_reaction_seed(
                        x0_ang,
                        b_pred - b_r,
                        fallback_disp=x0_ang - r_ang,
                    )
                    if (b_r is not None and b_pred is not None)
                    else (x0_ang - r_ang)
                )
            snaps, trace = run_gad_prefix_snapshots(
                oracle,
                mol_ts_init,
                budgets_sorted,
                seed_cart_dir=seed_dir,
                seed_mode_mw=seed_mw_in,
                delta_bohr=verifier.delta_bohr,
                prefer_negative_curvature=bool(prefer_negative_curvature),
            )
        else:
            snaps = {
                b: GADPrefixSnapshot(
                    step_budget=b,
                    best_step=0,
                    selected_via_neg_curv=False,
                    best_grad_rms_eh_bohr=float("nan"),
                    best_rayleigh=float("nan"),
                    best_coords_ang=x0_ang.copy(),
                    best_v_cart_unit=None,
                    n_gad_evals=0,
                    steps_executed=0,
                    early_stopped=False,
                    early_stop_step=None,
                    aborted_reason="initial_clash_or_zero_budget",
                )
                for b in budgets_sorted
            }
            trace = []

        prop_branches_by_b: dict[int, dict[str, Any]] = {}
        for b in budgets_sorted:
            snap = snaps[b]
            mol_best = MoleculeInput(z_arr, snap.best_coords_ang, charge=charge, uhf=uhf)
            verify_seed_mw: np.ndarray | None = seed_mw_in
            if snap.best_v_cart_unit is not None:
                cand_mw = cart_mode_to_mw(snap.best_v_cart_unit, snap.best_coords_ang, masses)
                if np.all(np.isfinite(cand_mw)) and float(np.linalg.norm(cand_mw)) > 1.0e-12:
                    verify_seed_mw = cand_mw

            # Recompute curvature + mode v1_mw_unit + bidirectional_endpoint_connectivity AT best_coords_ang!
            ver = verifier.verify_single_ended(
                mol_best,
                mol_r,
                b_r=b_r,
                b_pred=b_pred,
                e_r_eh=None,
                seed_mode_mw=verify_seed_mw,
            )
            total_evals = int(ver.n_oracle_evals + snap.n_gad_evals)

            if ver.v1_mw_unit is not None and np.all(np.isfinite(ver.v1_mw_unit)):
                v1_mw_arr = canonicalize_mode_sign(np.asarray(ver.v1_mw_unit, dtype=np.float64).reshape(n_atoms, 3))
                v1_cart_arr = mw_mode_to_cart(v1_mw_arr, snap.best_coords_ang, masses, project_cart_tr=False)
                v1_recomp_method = f"recomputed_{ver.hessian_method}_at_best_coords"
            elif verify_seed_mw is not None and np.all(np.isfinite(verify_seed_mw)):
                v1_mw_arr = canonicalize_mode_sign(np.asarray(verify_seed_mw, dtype=np.float64).reshape(n_atoms, 3))
                v1_cart_arr = mw_mode_to_cart(v1_mw_arr, snap.best_coords_ang, masses, project_cart_tr=False)
                v1_recomp_method = "gad_best_v_fallback"
            else:
                v1_mw_arr = None
                v1_cart_arr = None
                v1_recomp_method = "unavailable"

            if ver.b_p_irc is not None and np.all(np.isfinite(ver.b_p_irc)):
                b_p_disc = np.asarray(ver.b_p_irc, dtype=np.float64)
            elif ver.x_p_irc_ang is not None and np.all(np.isfinite(ver.x_p_irc_ang)):
                b_p_disc = covalent_adjacency(z_arr, ver.x_p_irc_ang).astype(np.float64)
            else:
                b_p_disc = None

            gfn2_bond_edits: dict[str, Any] | None = None
            gfn2_joint_key: str | None = ver.channel_key
            gfn2_joint_disp: str | None = ver.channel_display
            if ver.x_p_irc_ang is not None and np.all(np.isfinite(ver.x_p_irc_ang)):
                adj_p_gfn2 = covalent_adjacency(z_arr, ver.x_p_irc_ang)
                gfn2_joint_key, gfn2_joint_disp = canonical_channel_key(
                    z_arr, adj_r, adj_p_gfn2, charge=charge, uhf=uhf
                )
                gfn2_bond_edits = extract_atom_mapped_bond_edits(z_arr, adj_r, adj_p_gfn2)
            elif b_p_disc is not None:
                adj_p_gfn2 = (0.5 * (b_p_disc + b_p_disc.T) > 0.5)
                np.fill_diagonal(adj_p_gfn2, False)
                gfn2_joint_key, gfn2_joint_disp = canonical_channel_key(
                    z_arr, adj_r, adj_p_gfn2, charge=charge, uhf=uhf
                )
                gfn2_bond_edits = extract_atom_mapped_bond_edits(z_arr, adj_r, adj_p_gfn2)

            parity: dict[str, Any] | None = None
            arch = archived_lookup.get((p_idx, b))
            if arch is not None:
                cur_grms = _opt_finite_float(ver.grad_rms_eh_bohr * 1000.0)
                arch_grms = _opt_finite_float(arch.get("grad_rms_meh"))
                cur_ea = _opt_finite_float(ver.barrier_fwd_kcal)
                arch_ea = _opt_finite_float(arch.get("barrier_fwd_kcal"))
                cur_nu1 = _opt_finite_float(ver.nu1_cm1)
                arch_nu1 = _opt_finite_float(arch.get("nu1_cm1"))
                d_grms = abs(cur_grms - arch_grms) if (cur_grms is not None and arch_grms is not None) else None
                d_ea = abs(cur_ea - arch_ea) if (cur_ea is not None and arch_ea is not None) else None
                d_nu1 = abs(cur_nu1 - arch_nu1) if (cur_nu1 is not None and arch_nu1 is not None) else None
                arch_ev = arch.get("n_oracle_evals")
                d_ev = int(total_evals - int(arch_ev)) if arch_ev is not None else None
                status_ok = str(ver.status) == str(arch.get("status"))
                disp_ok = str(gfn2_joint_disp) == str(arch.get("channel_display"))
                ea_ok = (d_ea < 1.0e-2) if d_ea is not None else (cur_ea is None and arch_ea is None)
                grms_ok = (d_grms < 1.0e-3) if d_grms is not None else (cur_grms is None and arch_grms is None)
                parity = {
                    "archived_status": arch.get("status"),
                    "status_match": status_ok,
                    "archived_channel_key_v4": arch.get("channel_key"),
                    "archived_channel_display": arch.get("channel_display"),
                    "channel_display_match": disp_ok,
                    "delta_grad_rms_meh": round(d_grms, 6) if d_grms is not None else None,
                    "delta_barrier_fwd_kcal": round(d_ea, 6) if d_ea is not None else None,
                    "delta_nu1_cm1": round(d_nu1, 4) if d_nu1 is not None else None,
                    "delta_n_oracle_evals": d_ev,
                    "parity_ok": bool(status_ok and disp_ok and grms_ok and ea_ok and (d_ev == 0)),
                }

            branch_rec = {
                "reactant_id": rid,
                "proposal_idx": p_idx,
                "gad_steps": b,
                "best_step": snap.best_step,
                "selected_via_neg_curv": snap.selected_via_neg_curv,
                "steps_executed": snap.steps_executed,
                "early_stopped": snap.early_stopped,
                "early_stop_step": snap.early_stop_step,
                "aborted_reason": snap.aborted_reason,
                "best_rayleigh": _opt_finite_float(snap.best_rayleigh),
                "n_gad_evals": snap.n_gad_evals,
                "n_oracle_evals_total": total_evals,
                "gfn2_status": str(ver.status),
                "gfn2_converged": bool(ver.converged),
                "gfn2_is_index1_saddle": bool(ver.is_index1_saddle),
                "gfn2_irc_label": str(ver.irc_label),
                "gfn2_stationary_ok": bool(ver.stationary_ok),
                "gfn2_energy_eh": _opt_finite_float(ver.energy_eh),
                "gfn2_barrier_fwd_kcal": _opt_finite_float(ver.barrier_fwd_kcal),
                "gfn2_barrier_rev_kcal": _opt_finite_float(ver.barrier_rev_kcal),
                "gfn2_grad_rms_eh_bohr": _opt_finite_float(ver.grad_rms_eh_bohr),
                "gfn2_grad_max_eh_bohr": _opt_finite_float(ver.grad_max_eh_bohr),
                "gfn2_nu1_cm1": _opt_finite_float(ver.nu1_cm1),
                "gfn2_nu2_cm1": _opt_finite_float(ver.nu2_cm1),
                "gfn2_spin_contamination": _opt_finite_float(ver.spin_contamination),
                "gfn2_joint_channel_key": gfn2_joint_key,
                "gfn2_channel_display": gfn2_joint_disp,
                "gfn2_bond_edits": gfn2_bond_edits,
                "v1_recompute_method": v1_recomp_method,
                "v4_sweep_parity": parity,
                # Raw geometry payloads (kept in memory for blind queue construction; stripped from compact reports)
                "_atomic_numbers": z_arr.copy(),
                "_charge": charge,
                "_uhf": uhf,
                "_r_coords_ang": r_ang.copy(),
                "_ts_coords_ang": snap.best_coords_ang.copy(),
                "_p_coords_ang": np.asarray(ver.x_p_irc_ang, dtype=np.float64).copy() if ver.x_p_irc_ang is not None else None,
                "_b_r": b_r.copy() if b_r is not None else None,
                "_b_p_discovered": b_p_disc.copy() if b_p_disc is not None else None,
                "_v1_mw_unit": v1_mw_arr.copy() if v1_mw_arr is not None else None,
                "_v1_cart_unit": v1_cart_arr.copy() if v1_cart_arr is not None else None,
            }
            branches.append(branch_rec)
            prop_branches_by_b[b] = branch_rec

        # Summarize trajectory evolution between earliest and latest budgets for this proposal
        b_early, b_late = budgets_sorted[0], budgets_sorted[-1]
        be_rec = prop_branches_by_b[b_early]
        bl_rec = prop_branches_by_b[b_late]
        coords_bit_same = bool(np.array_equal(be_rec["_ts_coords_ang"], bl_rec["_ts_coords_ang"]))
        bp_e, bp_l = be_rec["_b_p_discovered"], bl_rec["_b_p_discovered"]
        bp_bit_same = bool((bp_e is None and bp_l is None) or (bp_e is not None and bp_l is not None and np.array_equal(bp_e, bp_l)))
        v1_e, v1_l = be_rec["_v1_mw_unit"], bl_rec["_v1_mw_unit"]
        v1_bit_same = bool((v1_e is None and v1_l is None) or (v1_e is not None and v1_l is not None and np.array_equal(v1_e, v1_l)))
        geom_changed = not (coords_bit_same and bp_bit_same and v1_bit_same)
        rmsd_early_late = _heavy_and_all_kabsch_rmsd(z_arr, be_rec["_ts_coords_ang"], bl_rec["_ts_coords_ang"])
        mode_rot_deg = _mode_angle_deg(v1_e, v1_l)
        per_proposal_meta[p_idx] = {
            "proposal_idx": p_idx,
            "early_budget": b_early,
            "late_budget": b_late,
            "best_step_early": be_rec["best_step"],
            "best_step_late": bl_rec["best_step"],
            "early_stopped_at_step": bl_rec["early_stop_step"],
            "coords_bit_identical": coords_bit_same,
            "b_p_bit_identical": bp_bit_same,
            "v1_mw_bit_identical": v1_bit_same,
            "geometry_changed": geom_changed,
            "ts_rmsd_early_vs_late_ang": rmsd_early_late,
            "mode_angle_deg_early_vs_late": mode_rot_deg,
            "gfn2_channel_changed": be_rec["gfn2_joint_channel_key"] != bl_rec["gfn2_joint_channel_key"],
            "step_trace_len": len(trace),
            "step_trace": trace,
        }

    return branches, per_proposal_meta


def _deterministic_uuid(rng: np.random.Generator) -> str:
    raw = bytes(int(x) for x in rng.integers(0, 256, size=16))
    return str(uuid.UUID(bytes=raw, version=4))


def _branch_snapshot_signature(branch: dict[str, Any]) -> bytes:
    """Exact bit-level content key for deduplicating identical snapshots within the same proposal."""
    parts: list[bytes] = [
        str(branch["reactant_id"]).encode("utf-8"),
        b"|",
        str(branch["proposal_idx"]).encode("utf-8"),
        b"|",
        np.asarray(branch["_ts_coords_ang"], dtype=np.float64).tobytes(),
        b"|",
    ]
    bp = branch.get("_b_p_discovered")
    parts.append(b"NONE" if bp is None else np.asarray(bp, dtype=np.float64).tobytes())
    parts.append(b"|")
    v1 = branch.get("_v1_mw_unit")
    parts.append(b"NONE" if v1 is None else np.asarray(v1, dtype=np.float64).tobytes())
    return b"".join(parts)


def build_blinded_queue_and_mapping(
    branches: list[dict[str, Any]],
    per_proposal_meta: dict[int, dict[str, Any]],
    *,
    step_budgets: list[int],
    target_merge_pair: tuple[int, int] = (0, 2),
    control_pair: tuple[int, int] = (1, 3),
    blind_seed: int = 202614,
    dedup_identical: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct strictly blinded ``blind-quantum-audit-queue/v1`` payload + sealed mapping key payload."""
    rng = np.random.default_rng(int(blind_seed))
    sig_to_uuid: dict[bytes, str] = {}
    unique_candidates: list[dict[str, Any]] = []
    branch_mappings: list[dict[str, Any]] = []

    for br in branches:
        sig = _branch_snapshot_signature(br)
        reused = False
        if dedup_identical and sig in sig_to_uuid:
            cand_uuid = sig_to_uuid[sig]
            reused = True
        else:
            cand_uuid = _deterministic_uuid(rng)
            if dedup_identical:
                sig_to_uuid[sig] = cand_uuid
            z_arr = np.asarray(br["_atomic_numbers"], dtype=np.int32)
            cand_entry: dict[str, Any] = {
                "candidate_uuid": cand_uuid,
                "reactant_id": str(br["reactant_id"]),
                "atomic_numbers": [int(x) for x in z_arr.tolist()],
                "n_atoms": int(len(z_arr)),
                "charge": float(br["_charge"]),
                "uhf": int(br["_uhf"]),
                "multiplicity": int(br["_uhf"]) + 1,
                "r_coords_ang": np.asarray(br["_r_coords_ang"], dtype=np.float64).tolist(),
                "ts_coords_ang": np.asarray(br["_ts_coords_ang"], dtype=np.float64).tolist(),
                "p_coords_ang": (
                    np.asarray(br["_p_coords_ang"], dtype=np.float64).tolist()
                    if br.get("_p_coords_ang") is not None
                    else None
                ),
                "b_r": (
                    np.asarray(br["_b_r"], dtype=np.float64).tolist()
                    if br.get("_b_r") is not None
                    else None
                ),
                "b_p_discovered": (
                    np.asarray(br["_b_p_discovered"], dtype=np.float64).tolist()
                    if br.get("_b_p_discovered") is not None
                    else None
                ),
                "canonical_channel_key": br.get("gfn2_joint_channel_key"),
                "channel_display": br.get("gfn2_channel_display"),
                "v1_mw_unit": (
                    np.asarray(br["_v1_mw_unit"], dtype=np.float64).tolist()
                    if br.get("_v1_mw_unit") is not None
                    else None
                ),
                "v1_cart_unit": (
                    np.asarray(br["_v1_cart_unit"], dtype=np.float64).tolist()
                    if br.get("_v1_cart_unit") is not None
                    else None
                ),
                "mode_metric": "mass_weighted",
                "gfn2_barrier_fwd_kcal": br.get("gfn2_barrier_fwd_kcal"),
                "gfn2_barrier_rev_kcal": br.get("gfn2_barrier_rev_kcal"),
                "gfn2_energy_eh": br.get("gfn2_energy_eh"),
                "gfn2_grad_rms_eh_bohr": br.get("gfn2_grad_rms_eh_bohr"),
                "gfn2_grad_max_eh_bohr": br.get("gfn2_grad_max_eh_bohr"),
                "gfn2_nu1_cm1": br.get("gfn2_nu1_cm1"),
                "gfn2_nu2_cm1": br.get("gfn2_nu2_cm1"),
                "gfn2_spin_contamination": br.get("gfn2_spin_contamination"),
                "stationary_ok": bool(br.get("gfn2_stationary_ok", False)),
            }
            unique_candidates.append(cand_entry)

        p_meta = per_proposal_meta.get(int(br["proposal_idx"]), {})
        branch_mappings.append(
            {
                "candidate_uuid": cand_uuid,
                "reactant_id": str(br["reactant_id"]),
                "proposal_idx": int(br["proposal_idx"]),
                "gad_steps": int(br["gad_steps"]),
                "best_step": int(br["best_step"]),
                "selected_via_neg_curv": bool(br["selected_via_neg_curv"]),
                "steps_executed": int(br["steps_executed"]),
                "early_stopped": bool(br["early_stopped"]),
                "early_stop_step": br["early_stop_step"],
                "aborted_reason": br["aborted_reason"],
                "best_rayleigh": br["best_rayleigh"],
                "n_gad_evals": int(br["n_gad_evals"]),
                "n_oracle_evals_total": int(br["n_oracle_evals_total"]),
                "reused_identical_snapshot": bool(reused),
                "geometry_changed_30_to_50": bool(p_meta.get("geometry_changed", True)),
                "gfn2_status": br["gfn2_status"],
                "gfn2_converged": br["gfn2_converged"],
                "gfn2_is_index1_saddle": br["gfn2_is_index1_saddle"],
                "gfn2_irc_label": br["gfn2_irc_label"],
                "gfn2_stationary_ok": br["gfn2_stationary_ok"],
                "gfn2_energy_eh": br["gfn2_energy_eh"],
                "gfn2_barrier_fwd_kcal": br["gfn2_barrier_fwd_kcal"],
                "gfn2_barrier_rev_kcal": br["gfn2_barrier_rev_kcal"],
                "gfn2_grad_rms_eh_bohr": br["gfn2_grad_rms_eh_bohr"],
                "gfn2_grad_max_eh_bohr": br["gfn2_grad_max_eh_bohr"],
                "gfn2_nu1_cm1": br["gfn2_nu1_cm1"],
                "gfn2_nu2_cm1": br["gfn2_nu2_cm1"],
                "gfn2_spin_contamination": br["gfn2_spin_contamination"],
                "gfn2_joint_channel_key": br["gfn2_joint_channel_key"],
                "gfn2_channel_display": br["gfn2_channel_display"],
                "gfn2_bond_edits": br["gfn2_bond_edits"],
                "v1_recompute_method": br["v1_recompute_method"],
                "v4_sweep_parity": br["v4_sweep_parity"],
            }
        )

    # Deterministically shuffle blinded queue order so priority_rank leaks nothing about step budget or proposal_idx
    perm = rng.permutation(len(unique_candidates)).tolist()
    shuffled_candidates: list[dict[str, Any]] = []
    uuid_to_queue_rank: dict[str, int] = {}
    for q_rank, orig_i in enumerate(perm):
        c = dict(unique_candidates[orig_i])
        c["queue_priority_rank"] = int(q_rank)
        uuid_to_queue_rank[str(c["candidate_uuid"])] = int(q_rank)
        shuffled_candidates.append(c)

    for bm in branch_mappings:
        bm["blind_queue_rank"] = uuid_to_queue_rank[str(bm["candidate_uuid"])]

    reactant_ids = sorted({str(c["reactant_id"]) for c in shuffled_candidates})
    blind_queue_payload: dict[str, Any] = {
        "schema": BLIND_QUEUE_SCHEMA,
        "engine_agnostic": True,
        "split": "issue14_gad_merge_pilot",
        "units": {
            "coords": "angstrom",
            "energy": "hartree",
            "grad": "eh_per_bohr",
            "barrier": "kcal_per_mol",
            "freq": "cm^-1",
        },
        "n_candidates": len(shuffled_candidates),
        "n_reactants": len(reactant_ids),
        "created_utc": utc_now_iso(),
        "candidates": shuffled_candidates,
    }
    validate_blinded_queue_payload(blind_queue_payload, context="build_blinded_queue_and_mapping")

    prop_ids = sorted({int(bm["proposal_idx"]) for bm in branch_mappings})
    all_pairs = [[int(a), int(b)] for a, b in itertools.combinations(prop_ids, 2)]
    other_control_pairs = [
        p for p in all_pairs if tuple(p) != tuple(sorted(target_merge_pair)) and tuple(p) != tuple(sorted(control_pair))
    ]
    n_changed = sum(1 for pm in per_proposal_meta.values() if bool(pm.get("geometry_changed", False)))
    n_unchanged = len(per_proposal_meta) - n_changed

    mapping_key_payload: dict[str, Any] = {
        "schema": MAPPING_KEY_SCHEMA,
        "sealed": True,
        "created_utc": utc_now_iso(),
        "repo_commit": safe_git_sha(REPO_ROOT),
        "host": socket.gethostname(),
        "reactant_id": reactant_ids[0] if len(reactant_ids) == 1 else reactant_ids,
        "step_budgets": sorted({int(b) for b in step_budgets}),
        "proposal_indices": prop_ids,
        "target_merge_pair": [int(target_merge_pair[0]), int(target_merge_pair[1])],
        "primary_control_pair": [int(control_pair[0]), int(control_pair[1])],
        "control_pairs": [[int(control_pair[0]), int(control_pair[1])], *other_control_pairs],
        "all_pairs": all_pairs,
        "dedup_identical": bool(dedup_identical),
        "n_total_branches": len(branch_mappings),
        "n_unique_dft_candidates": len(shuffled_candidates),
        "n_proposals_changed_early_to_late": int(n_changed),
        "n_proposals_unchanged_early_to_late": int(n_unchanged),
        "blind_seed": int(blind_seed),
        "per_proposal_trajectory_summary": {
            str(k): {sk: sv for sk, sv in v.items() if sk != "step_trace"}
            for k, v in sorted(per_proposal_meta.items())
        },
        "branches": branch_mappings,
    }
    return blind_queue_payload, mapping_key_payload


# ---------------------------------------------------------------------------
# Decode stage: SHA-256 lock, strict verdict & atom-mapped channel analysis
# ---------------------------------------------------------------------------


def _read_sha256_sidecar(target_path: Path) -> str | None:
    sidecar = Path(f"{target_path}.sha256")
    if not sidecar.is_file():
        return None
    text = sidecar.read_text(encoding="utf-8").strip()
    if not text:
        return None
    tok = text.split()[0].strip().lower()
    if len(tok) != 64 or any(ch not in "0123456789abcdef" for ch in tok):
        raise ValueError(f"Malformed SHA-256 sidecar {sidecar}: {text!r}")
    return tok


def verify_verdicts_sha256_lock(
    verdicts_json: Path,
    *,
    expected_sha256: str | None = None,
    allow_missing_sha256: bool = False,
) -> dict[str, Any]:
    """Fail-closed SHA-256 lock verification of DFT verdicts BEFORE opening any mapping key."""
    if not verdicts_json.is_file():
        raise FileNotFoundError(f"Verdicts JSON not found: {verdicts_json}")
    actual = sha256_file(verdicts_json).lower()
    sidecar_sha = _read_sha256_sidecar(verdicts_json)
    expected: str | None = None
    source = "none"
    if expected_sha256 is not None and str(expected_sha256).strip():
        expected = str(expected_sha256).strip().lower()
        source = "cli:--verdicts-sha256"
        if sidecar_sha is not None and sidecar_sha != expected:
            raise ValueError(
                f"SHA-256 lock conflict: CLI expected {expected} != sidecar {sidecar_sha} for {verdicts_json}"
            )
    elif sidecar_sha is not None:
        expected = sidecar_sha
        source = f"sidecar:{verdicts_json}.sha256"
    elif not allow_missing_sha256:
        raise ValueError(
            f"SHA-256 lock missing for {verdicts_json}: provide {verdicts_json}.sha256 or "
            f"--verdicts-sha256 (or explicitly pass --allow-missing-sha256)."
        )

    if expected is not None and actual != expected:
        raise ValueError(
            f"SHA-256 lock MISMATCH for {verdicts_json}: expected {expected} ({source}), got {actual}. "
            f"Refusing to open sealed mapping key."
        )
    return {
        "verified_before_opening_mapping_key": True,
        "verdicts_json": str(verdicts_json),
        "verdicts_sha256_actual": actual,
        "verdicts_sha256_expected": expected,
        "verdicts_sha256_source": source,
        "sidecar_verified": bool(sidecar_sha is not None and sidecar_sha == actual),
    }


def _classify_failure_bucket(verdict: dict[str, Any]) -> str:
    if bool(verdict.get("budget_exhausted")):
        return "budget_exhausted"
    if bool(verdict.get("curvature_unconfirmed")):
        return "curvature_unconfirmed"
    if bool(verdict.get("passed_full_certification")):
        return "verified_one_R"
    if bool(verdict.get("rerouted_certified")):
        return "rerouted_certified"
    reason = str(verdict.get("failure_reason") or "failed_unknown").strip().lower()
    if reason in ("clash", "scf_fail", "index1_both_r", "index1_no_r", "budget_exhausted", "curvature_unconfirmed"):
        return {
            "index1_both_r": "index1_both_R",
            "index1_no_r": "index1_no_R",
        }.get(reason, reason)
    if reason in ("non_index1", "ts_nu1_above_tol", "ts_nu2_not_positive"):
        return "non_index1"
    if reason in ("optts_non_converged", "ts_grad_above_tol"):
        return "optts_non_converged"
    if reason in (
        "endpoint_r_not_minimum",
        "endpoint_p_not_minimum",
        "endpoint_r_grad_unconverged",
        "endpoint_p_grad_unconverged",
    ):
        return "endpoint_not_minimum"
    return reason


def evaluate_pair_verdict(
    pair: tuple[int, int],
    early_budget: int,
    late_budget: int,
    branch_by_key: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate strict Issue #14 4/4 paired merge/split/distinct criteria (with rerouted kept separate)."""
    pa, pb = int(pair[0]), int(pair[1])
    keys = [(pa, early_budget), (pb, early_budget), (pa, late_budget), (pb, late_budget)]
    missing = [k for k in keys if k not in branch_by_key]
    if missing:
        return {
            "pair": [pa, pb],
            "early_budget": int(early_budget),
            "late_budget": int(late_budget),
            "primary_verdict": "INCONCLUSIVE_MISSING_BRANCH",
            "including_rerouted_diagnostic_verdict": "REROUTED_DIAG_INCONCLUSIVE",
            "missing_branches": [list(k) for k in missing],
            "all_4_strict_passed": False,
        }

    ba_e = branch_by_key[(pa, early_budget)]
    bb_e = branch_by_key[(pb, early_budget)]
    ba_l = branch_by_key[(pa, late_budget)]
    bb_l = branch_by_key[(pb, late_budget)]
    quad = [ba_e, bb_e, ba_l, bb_l]

    n_strict = sum(1 for b in quad if b["strict_passed"])
    n_rerouted = sum(1 for b in quad if b["rerouted_strict"])
    n_certified_incl_rerouted = sum(1 for b in quad if (b["strict_passed"] or b["rerouted_strict"]))
    failing_strict = [
        {
            "proposal_idx": b["proposal_idx"],
            "gad_steps": b["gad_steps"],
            "candidate_uuid": b["candidate_uuid"],
            "failure_reason": b["failure_reason"],
            "rerouted_strict": b["rerouted_strict"],
            "curvature_unconfirmed": b["curvature_unconfirmed"],
        }
        for b in quad
        if not b["strict_passed"]
    ]

    ch_ae = ba_e["dft_joint_channel_key"]
    ch_be = bb_e["dft_joint_channel_key"]
    ch_al = ba_l["dft_joint_channel_key"]
    ch_bl = bb_l["dft_joint_channel_key"]

    all_4_strict = bool(n_strict == 4 and all(c is not None for c in (ch_ae, ch_be, ch_al, ch_bl)))
    if all_4_strict:
        early_distinct = ch_ae != ch_be
        late_same = ch_al == ch_bl
        if early_distinct and late_same:
            primary_verdict = "MERGE_CONFIRMED_NEEDS_SOLVER2_CHECK"
        elif (not early_distinct) and (not late_same):
            primary_verdict = "SPLIT_CONFIRMED_NEEDS_SOLVER2_CHECK"
        elif early_distinct and (not late_same):
            primary_verdict = "NO_MERGE_DFT_DISTINCT"
        else:
            primary_verdict = "NO_MERGE_DFT_ALREADY_SAME"
    else:
        primary_verdict = "INCONCLUSIVE_DFT_FAIL"

    # Separate diagnostic-only classification including rerouted certified endpoints (NEVER promoted to strict pass)
    all_4_incl_rerouted = bool(
        n_certified_incl_rerouted == 4 and all(c is not None for c in (ch_ae, ch_be, ch_al, ch_bl))
    )
    if all_4_incl_rerouted:
        early_diff_r = ch_ae != ch_be
        late_same_r = ch_al == ch_bl
        if early_diff_r and late_same_r:
            rerouted_diag_verdict = "REROUTED_DIAG_MERGE"
        elif (not early_diff_r) and (not late_same_r):
            rerouted_diag_verdict = "REROUTED_DIAG_SPLIT"
        elif early_diff_r and (not late_same_r):
            rerouted_diag_verdict = "REROUTED_DIAG_DISTINCT"
        else:
            rerouted_diag_verdict = "REROUTED_DIAG_ALREADY_SAME"
    else:
        rerouted_diag_verdict = "REROUTED_DIAG_INCONCLUSIVE"

    gfn2_ae = ba_e.get("gfn2_joint_channel_key")
    gfn2_be = bb_e.get("gfn2_joint_channel_key")
    gfn2_al = ba_l.get("gfn2_joint_channel_key")
    gfn2_bl = bb_l.get("gfn2_joint_channel_key")
    gfn2_merged = bool(
        all(x is not None for x in (gfn2_ae, gfn2_be, gfn2_al, gfn2_bl))
        and (gfn2_ae != gfn2_be)
        and (gfn2_al == gfn2_bl)
    )

    r_es = [b["r_dft_energy_eh"] for b in quad if b.get("r_dft_energy_eh") is not None]
    r_span_kcal = float((max(r_es) - min(r_es)) * HARTREE_TO_KCAL_MOL) if len(r_es) >= 2 else 0.0

    return {
        "pair": [pa, pb],
        "early_budget": int(early_budget),
        "late_budget": int(late_budget),
        "primary_verdict": primary_verdict,
        "all_4_strict_passed": all_4_strict,
        "n_strict_passed": int(n_strict),
        "n_rerouted_strict": int(n_rerouted),
        "n_certified_including_rerouted": int(n_certified_incl_rerouted),
        "including_rerouted_diagnostic_verdict": rerouted_diag_verdict,
        "early_dft_channels": [ch_ae, ch_be],
        "late_dft_channels": [ch_al, ch_bl],
        "early_dft_displays": [ba_e.get("dft_channel_display"), bb_e.get("dft_channel_display")],
        "late_dft_displays": [ba_l.get("dft_channel_display"), bb_l.get("dft_channel_display")],
        "early_gfn2_channels": [gfn2_ae, gfn2_be],
        "late_gfn2_channels": [gfn2_al, gfn2_bl],
        "gfn2_observed_merge": gfn2_merged,
        "n_branches_matching_gfn2_product": sum(1 for b in quad if b.get("dft_matches_gfn2_product_graph") is True),
        "pair_r_conformer_span_kcal": round(r_span_kcal, 4),
        "failing_strict_branches": failing_strict,
    }


def decode_pilot_verdicts(
    verdicts_json: Path,
    mapping_key_json: Path,
    *,
    expected_verdicts_sha256: str | None = None,
    allow_missing_sha256: bool = False,
) -> dict[str, Any]:
    """Decode blinded Track A DFT verdicts after fail-closed SHA-256 lock verification."""
    # STEP 1 (Redline 4): Verify verdicts SHA-256 lock BEFORE touching mapping_key_json!
    sha_lock = verify_verdicts_sha256_lock(
        verdicts_json,
        expected_sha256=expected_verdicts_sha256,
        allow_missing_sha256=allow_missing_sha256,
    )
    verdicts_doc = json.loads(verdicts_json.read_text(encoding="utf-8"))
    if not isinstance(verdicts_doc, dict) or not isinstance(verdicts_doc.get("verdicts"), list):
        raise ValueError(f"Invalid verdicts JSON structure in {verdicts_json}")

    # STEP 2: Only after SHA-256 lock passes, open the sealed mapping key.
    if not mapping_key_json.is_file():
        raise FileNotFoundError(f"Mapping key JSON not found: {mapping_key_json}")
    mk_actual_sha = sha256_file(mapping_key_json).lower()
    mk_sidecar_sha = _read_sha256_sidecar(mapping_key_json)
    if mk_sidecar_sha is not None and mk_sidecar_sha != mk_actual_sha:
        raise ValueError(
            f"Mapping key SHA-256 mismatch: sidecar {mk_sidecar_sha} != actual {mk_actual_sha}"
        )
    mapping_doc = json.loads(mapping_key_json.read_text(encoding="utf-8"))
    if mapping_doc.get("schema") != MAPPING_KEY_SCHEMA:
        raise ValueError(
            f"Unexpected mapping key schema {mapping_doc.get('schema')!r}; expected {MAPPING_KEY_SCHEMA!r}"
        )
    expected_q_sha = mapping_doc.get("blind_queue_sha256")
    verdicts_q_sha = verdicts_doc.get("queue_sha256")
    if expected_q_sha is not None and verdicts_q_sha is not None and str(expected_q_sha) != str(verdicts_q_sha):
        raise ValueError(
            f"Queue SHA-256 mismatch between mapping key ({expected_q_sha}) and verdicts ({verdicts_q_sha})"
        )

    verdicts_by_uuid = {str(v["candidate_uuid"]): v for v in verdicts_doc["verdicts"] if isinstance(v, dict)}
    budgets = sorted({int(b) for b in mapping_doc["step_budgets"]})
    if len(budgets) < 2:
        raise ValueError(f"Expected >= 2 step budgets in mapping key, got {budgets!r}")
    early_b, late_b = budgets[0], budgets[-1]

    decoded_branches: list[dict[str, Any]] = []
    branch_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    coords_store: dict[tuple[int, int], dict[str, Any]] = {}

    for bm in mapping_doc["branches"]:
        u = str(bm["candidate_uuid"])
        p_idx = int(bm["proposal_idx"])
        g_steps = int(bm["gad_steps"])
        v = verdicts_by_uuid.get(u)
        if v is None:
            raise KeyError(f"Candidate UUID {u!r} (proposal={p_idx}, gad_steps={g_steps}) missing from {verdicts_json}")

        z_arr = np.asarray(v["atomic_numbers"], dtype=np.int32)
        q = float(v["charge"])
        uhf = int(v["uhf"])

        curv_unconf = bool(v.get("curvature_unconfirmed", False))
        budget_hit = bool(v.get("budget_exhausted", False))
        stationary_triple_ok = bool(
            v.get("ts_is_index1") is True and v.get("r_is_minimum") is True and v.get("p_is_minimum") is True
        )
        strict_passed = bool(
            v.get("passed_full_certification") is True
            and stationary_triple_ok
            and (not curv_unconf)
            and (not budget_hit)
        )
        rerouted_strict = bool(
            v.get("rerouted_certified") is True
            and stationary_triple_ok
            and (not strict_passed)
            and (not curv_unconf)
            and (not budget_hit)
        )

        # Recompute atom-mapped bond edits & new v4 joint= canonical_channel_key directly from DFT endpoints!
        r_dft_raw = v.get("r_coords_dft_ang")
        p_dft_raw = v.get("p_coords_dft_ang")
        ts_dft_raw = v.get("ts_coords_ang")
        r_dft_arr = np.asarray(r_dft_raw, dtype=np.float64) if r_dft_raw is not None else None
        p_dft_arr = np.asarray(p_dft_raw, dtype=np.float64) if p_dft_raw is not None else None
        ts_dft_arr = np.asarray(ts_dft_raw, dtype=np.float64) if ts_dft_raw is not None else None

        dft_joint_key: str | None = None
        dft_joint_disp: str | None = None
        dft_bond_edits: dict[str, Any] | None = None
        dft_r_graph_key: str | None = None
        dft_p_graph_key: str | None = None
        if (
            r_dft_arr is not None
            and p_dft_arr is not None
            and r_dft_arr.shape == (len(z_arr), 3)
            and p_dft_arr.shape == (len(z_arr), 3)
            and np.all(np.isfinite(r_dft_arr))
            and np.all(np.isfinite(p_dft_arr))
            and str(v.get("bidirectional_endpoint_connectivity_label", v.get("irc_label", ""))) == "one_R"
        ):
            adj_r_dft = covalent_adjacency(z_arr, r_dft_arr)
            adj_p_dft = covalent_adjacency(z_arr, p_dft_arr)
            dft_r_graph_key, _ = canonical_graph_key(z_arr, adj_r_dft, charge=q, uhf=uhf)
            dft_p_graph_key, _ = canonical_graph_key(z_arr, adj_p_dft, charge=q, uhf=uhf)
            dft_joint_key, dft_joint_disp = canonical_channel_key(z_arr, adj_r_dft, adj_p_dft, charge=q, uhf=uhf)
            dft_bond_edits = extract_atom_mapped_bond_edits(z_arr, adj_r_dft, adj_p_dft)
        elif v.get("dft_channel_key") is not None:
            # Fallback if synthetic test verdict omits coordinates
            dft_joint_key = str(v["dft_channel_key"])
            dft_joint_disp = v.get("dft_channel_display")

        gfn2_joint_key = bm.get("gfn2_joint_channel_key")
        dft_matches_gfn2_prod = bool(v.get("irc_connects_discovered_p") is True)
        dft_matches_gfn2_joint = bool(
            dft_joint_key is not None and gfn2_joint_key is not None and dft_joint_key == gfn2_joint_key
        )

        rec: dict[str, Any] = {
            "reactant_id": str(bm["reactant_id"]),
            "proposal_idx": p_idx,
            "gad_steps": g_steps,
            "candidate_uuid": u,
            "blind_queue_rank": bm.get("blind_queue_rank"),
            "best_step": int(bm["best_step"]),
            "reused_identical_snapshot": bool(bm.get("reused_identical_snapshot", False)),
            "geometry_changed_30_to_50": bool(bm.get("geometry_changed_30_to_50", True)),
            "strict_passed": strict_passed,
            "passed_full_certification": bool(v.get("passed_full_certification", False)),
            "rerouted_strict": rerouted_strict,
            "rerouted_certified": bool(v.get("rerouted_certified", False)),
            "curvature_unconfirmed": curv_unconf,
            "budget_exhausted": budget_hit,
            "failure_reason": v.get("failure_reason"),
            "failure_bucket": _classify_failure_bucket(v),
            "optts_converged": bool(v.get("optts_converged", False)),
            "ts_is_index1": bool(v.get("ts_is_index1", False)),
            "ts_nu1_cm1": _opt_finite_float(v.get("ts_nu1_cm1")),
            "ts_nu2_cm1": _opt_finite_float(v.get("ts_nu2_cm1")),
            "ts_grad_rms_meh": _opt_finite_float(v.get("ts_grad_rms_meh")),
            "ts_grad_max_meh": _opt_finite_float(v.get("ts_grad_max_meh")),
            "ts_energy_eh": _opt_finite_float(v.get("ts_energy_eh")),
            "ts_spin_contamination": _opt_finite_float(v.get("ts_spin_contamination")),
            "connectivity_label": v.get("bidirectional_endpoint_connectivity_label", v.get("irc_label")),
            "irc_connects_discovered_r": bool(v.get("irc_connects_discovered_r", False)),
            "irc_connects_discovered_p": bool(v.get("irc_connects_discovered_p", False)),
            "r_dft_energy_eh": _opt_finite_float(v.get("r_dft_energy_eh")),
            "p_dft_energy_eh": _opt_finite_float(v.get("p_dft_energy_eh")),
            "r_grad_rms_meh": _opt_finite_float(v.get("r_grad_rms_meh")),
            "p_grad_rms_meh": _opt_finite_float(v.get("p_grad_rms_meh")),
            "r_min_nu1_cm1": _opt_finite_float(v.get("r_min_nu1_cm1")),
            "p_min_nu1_cm1": _opt_finite_float(v.get("p_min_nu1_cm1")),
            "r_is_minimum": bool(v.get("r_is_minimum", False)),
            "p_is_minimum": bool(v.get("p_is_minimum", False)),
            "dft_barrier_fwd_kcal": _opt_finite_float(v.get("dft_barrier_fwd_kcal")),
            "dft_barrier_rev_kcal": _opt_finite_float(v.get("dft_barrier_rev_kcal")),
            "dft_reaction_energy_kcal": _opt_finite_float(v.get("dft_reaction_energy_kcal")),
            "dft_r_graph_key": dft_r_graph_key,
            "dft_p_graph_key": dft_p_graph_key,
            "dft_joint_channel_key": dft_joint_key,
            "dft_channel_display": dft_joint_disp,
            "dft_bond_edits": dft_bond_edits,
            "gfn2_status": bm.get("gfn2_status"),
            "gfn2_barrier_fwd_kcal": bm.get("gfn2_barrier_fwd_kcal"),
            "gfn2_joint_channel_key": gfn2_joint_key,
            "gfn2_channel_display": bm.get("gfn2_channel_display"),
            "gfn2_bond_edits": bm.get("gfn2_bond_edits"),
            "dft_matches_gfn2_product_graph": dft_matches_gfn2_prod,
            "dft_matches_gfn2_joint_channel": dft_matches_gfn2_joint,
            "dft_calls_uncached": v.get("dft_calls_uncached"),
            "hessian_calls": v.get("hessian_calls"),
            "wall_sec": v.get("wall_sec"),
            "ts_coords_dft_ang": ts_dft_raw,
            "r_coords_dft_ang": r_dft_raw,
            "p_coords_dft_ang": p_dft_raw,
        }
        decoded_branches.append(rec)
        branch_by_key[(p_idx, g_steps)] = rec
        coords_store[(p_idx, g_steps)] = {
            "z": z_arr,
            "r": r_dft_arr,
            "ts": ts_dft_arr,
            "p": p_dft_arr,
        }

    # Unified reactant conformer energy baseline across all audited branches with finite r_dft_energy_eh
    r_energies = [b["r_dft_energy_eh"] for b in decoded_branches if b["r_dft_energy_eh"] is not None]
    r_ref_min_eh = min(r_energies) if r_energies else None
    r_conformer_span_kcal = (
        float((max(r_energies) - min(r_energies)) * HARTREE_TO_KCAL_MOL) if len(r_energies) >= 2 else 0.0
    )
    for b in decoded_branches:
        if r_ref_min_eh is not None and b["r_dft_energy_eh"] is not None:
            b["delta_r_vs_min_kcal"] = float((b["r_dft_energy_eh"] - r_ref_min_eh) * HARTREE_TO_KCAL_MOL)
        else:
            b["delta_r_vs_min_kcal"] = None
        if r_ref_min_eh is not None and b["ts_energy_eh"] is not None:
            b["common_ref_barrier_fwd_kcal"] = float((b["ts_energy_eh"] - r_ref_min_eh) * HARTREE_TO_KCAL_MOL)
        else:
            b["common_ref_barrier_fwd_kcal"] = None

    # Pairwise Kabsch RMSD (within each proposal early vs late, and across proposals at each horizon)
    prop_ids = sorted({int(b["proposal_idx"]) for b in decoded_branches})
    within_proposal_rmsd: dict[str, Any] = {}
    for p_idx in prop_ids:
        ce = coords_store.get((p_idx, early_b))
        cl = coords_store.get((p_idx, late_b))
        if ce is not None and cl is not None:
            z = ce["z"]
            within_proposal_rmsd[f"proposal_{p_idx}"] = {
                "early_budget": early_b,
                "late_budget": late_b,
                "r_dft": _heavy_and_all_kabsch_rmsd(z, ce["r"], cl["r"]),
                "ts_dft": _heavy_and_all_kabsch_rmsd(z, ce["ts"], cl["ts"]),
                "p_dft": _heavy_and_all_kabsch_rmsd(z, ce["p"], cl["p"]),
            }

    cross_proposal_rmsd: dict[str, Any] = {}
    for b_step in (early_b, late_b):
        blk: dict[str, Any] = {}
        for pa, pb in itertools.combinations(prop_ids, 2):
            ca = coords_store.get((pa, b_step))
            cb = coords_store.get((pb, b_step))
            if ca is not None and cb is not None:
                z = ca["z"]
                blk[f"{pa}_vs_{pb}"] = {
                    "r_dft": _heavy_and_all_kabsch_rmsd(z, ca["r"], cb["r"]),
                    "ts_dft": _heavy_and_all_kabsch_rmsd(z, ca["ts"], cb["ts"]),
                    "p_dft": _heavy_and_all_kabsch_rmsd(z, ca["p"], cb["p"]),
                }
        cross_proposal_rmsd[f"gad{b_step}"] = blk

    # Evaluate target pair, primary control pair, and all pairs
    target_pair = tuple(int(x) for x in mapping_doc["target_merge_pair"])
    control_pair = tuple(int(x) for x in mapping_doc["primary_control_pair"])
    target_eval = evaluate_pair_verdict((target_pair[0], target_pair[1]), early_b, late_b, branch_by_key)
    control_eval = evaluate_pair_verdict((control_pair[0], control_pair[1]), early_b, late_b, branch_by_key)
    all_pair_evals = [
        evaluate_pair_verdict((int(pa), int(pb)), early_b, late_b, branch_by_key)
        for pa, pb in itertools.combinations(prop_ids, 2)
    ]

    # Failure-bucket ledger (unique audited UUIDs AND expanded branch counts)
    unique_verdicts_list = [verdicts_by_uuid[u] for u in sorted({str(b["candidate_uuid"]) for b in decoded_branches})]
    required_buckets = (
        "clash",
        "scf_fail",
        "non_index1",
        "index1_both_R",
        "index1_no_R",
        "verified_one_R",
        "rerouted_certified",
        "budget_exhausted",
        "curvature_unconfirmed",
        "optts_non_converged",
        "endpoint_not_minimum",
    )
    uniq_bucket_counts = Counter(_classify_failure_bucket(v) for v in unique_verdicts_list)
    branch_bucket_counts = Counter(b["failure_bucket"] for b in decoded_branches)
    failure_ledger_unique = {k: int(uniq_bucket_counts.get(k, 0)) for k in required_buckets}
    for k, val in sorted(uniq_bucket_counts.items()):
        if k not in failure_ledger_unique:
            failure_ledger_unique[k] = int(val)
    failure_ledger_branches = {k: int(branch_bucket_counts.get(k, 0)) for k in required_buckets}
    for k, val in sorted(branch_bucket_counts.items()):
        if k not in failure_ledger_branches:
            failure_ledger_branches[k] = int(val)

    n_strict_branches = sum(1 for b in decoded_branches if b["strict_passed"])
    n_rerouted_branches = sum(1 for b in decoded_branches if b["rerouted_strict"])
    n_certified_any = n_strict_branches + n_rerouted_branches
    n_match_gfn2_prod = sum(1 for b in decoded_branches if b["strict_passed"] and b["dft_matches_gfn2_product_graph"])
    seen_u_strict = {str(b["candidate_uuid"]) for b in decoded_branches if b["strict_passed"]}
    seen_u_rerouted = {str(b["candidate_uuid"]) for b in decoded_branches if b["rerouted_strict"]}
    seen_u_match_gfn2 = {
        str(b["candidate_uuid"]) for b in decoded_branches if b["strict_passed"] and b["dft_matches_gfn2_product_graph"]
    }
    n_u_cert_any = len(seen_u_strict | seen_u_rerouted)

    supports_merge = bool(target_eval["primary_verdict"] == "MERGE_CONFIRMED_NEEDS_SOLVER2_CHECK")
    decision_summary = {
        "target_pair": list(target_pair),
        "target_pair_primary_verdict": target_eval["primary_verdict"],
        "target_pair_rerouted_diagnostic_verdict": target_eval["including_rerouted_diagnostic_verdict"],
        "primary_control_pair": list(control_pair),
        "primary_control_primary_verdict": control_eval["primary_verdict"],
        "primary_control_rerouted_diagnostic_verdict": control_eval["including_rerouted_diagnostic_verdict"],
        "supports_channel_merging_hypothesis": supports_merge,
        "requires_second_solver_check": supports_merge,
        "n_total_branches": len(decoded_branches),
        "n_unique_dft_candidates": len(unique_verdicts_list),
        "n_strict_passed_branches": n_strict_branches,
        "n_rerouted_strict_branches": n_rerouted_branches,
        "gfn2_product_agreement_among_certified": {
            "n_matching_strict": n_match_gfn2_prod,
            "n_certified_incl_rerouted": n_certified_any,
            "rate": round(float(n_match_gfn2_prod) / float(n_certified_any), 4) if n_certified_any > 0 else None,
            "unique_candidates_matching_strict": len(seen_u_match_gfn2),
            "unique_candidates_certified_incl_rerouted": n_u_cert_any,
            "unique_rate": round(float(len(seen_u_match_gfn2)) / float(n_u_cert_any), 4) if n_u_cert_any > 0 else None,
        },
        "n_proposals_changed_early_to_late": mapping_doc.get("n_proposals_changed_early_to_late"),
        "n_proposals_unchanged_early_to_late": mapping_doc.get("n_proposals_unchanged_early_to_late"),
    }

    return {
        "schema": DECODE_REPORT_SCHEMA,
        "issue": "#14 (paired GAD 30 vs 50 channel-merging DFT pilot)",
        "decoded_utc": utc_now_iso(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": safe_git_sha(REPO_ROOT),
        "reactant_id": mapping_doc.get("reactant_id"),
        "step_budgets": budgets,
        "sha256_lock": {
            **sha_lock,
            "mapping_key_json": str(mapping_key_json),
            "mapping_key_sha256": mk_actual_sha,
            "mapping_key_sidecar_verified": bool(mk_sidecar_sha is not None and mk_sidecar_sha == mk_actual_sha),
            "blind_queue_sha256": verdicts_q_sha,
        },
        "dft_protocol": {
            "track": verdicts_doc.get("track"),
            "method": verdicts_doc.get("method"),
            "basis": verdicts_doc.get("basis"),
            "hessian_method": verdicts_doc.get("hessian_method"),
            "cross_fallback_allowed": verdicts_doc.get("cross_fallback_allowed"),
            "thresholds": verdicts_doc.get("thresholds"),
            "resume_fingerprint": verdicts_doc.get("resume_fingerprint"),
            "provenance": verdicts_doc.get("provenance"),
            "accounting": verdicts_doc.get("accounting"),
        },
        "decision_summary": decision_summary,
        "reactant_conformer_baseline": {
            "n_branches_with_r_energy": len(r_energies),
            "r_ref_min_eh": r_ref_min_eh,
            "r_conformer_span_kcal": round(r_conformer_span_kcal, 4),
        },
        "failure_ledger_unique_candidates": failure_ledger_unique,
        "failure_ledger_expanded_branches": failure_ledger_branches,
        "target_pair_analysis": target_eval,
        "primary_control_analysis": control_eval,
        "all_pairs_analysis": all_pair_evals,
        "within_proposal_dft_rmsd_ang": within_proposal_rmsd,
        "cross_proposal_dft_rmsd_ang": cross_proposal_rmsd,
        "per_proposal_gfn2_trajectory": mapping_doc.get("per_proposal_trajectory_summary"),
        "branches": decoded_branches,
    }


def strip_coords_for_evidence(report: dict[str, Any]) -> dict[str, Any]:
    """Return a compact, coordinate-free evidence summary suitable for ``docs/evidence/``."""
    compact = dict(report)
    compact["compact_evidence"] = True
    compact_branches: list[dict[str, Any]] = []
    drop_keys = {"ts_coords_dft_ang", "r_coords_dft_ang", "p_coords_dft_ang"}
    for b in report.get("branches", []):
        compact_branches.append({k: v for k, v in b.items() if k not in drop_keys})
    compact["branches"] = compact_branches
    return compact


# ---------------------------------------------------------------------------
# CLI entrypoints
# ---------------------------------------------------------------------------


def _cmd_extract(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    step_budgets = sorted({int(b) for b in _parse_int_list(args.step_budgets)})
    if len(step_budgets) < 2:
        raise ValueError(f"--step-budgets must specify >= 2 budgets (e.g. '30,50'), got {args.step_budgets!r}")
    target_pair = _parse_pair(args.target_pair)
    control_pair = _parse_pair(args.control_pair)
    selected_proposals = (
        set(_parse_int_list(args.proposals)) if args.proposals is not None and str(args.proposals).strip() else None
    )

    if args.synthetic_proposals:
        dev_opt = args.dev_npz if (args.dev_npz is not None and Path(args.dev_npz).is_file()) else None
        reactant_info, proposals = _build_synthetic_proposals(
            args.rxn_id, int(args.k_samples), int(args.seed), dev_npz=dev_opt
        )
        prop_source = f"synthetic:rxn={reactant_info['reactant_id']}:K={args.k_samples}:seed={args.seed}"
    elif args.fixed_x0_json is not None:
        reactant_info, proposals = _load_fixed_x0_proposals(Path(args.fixed_x0_json), Path(args.dev_npz), args.rxn_id)
        prop_source = f"fixed_x0:{args.fixed_x0_json}"
    else:
        reactant_info, proposals = _sample_checkpoint_proposals_exact_v4_rng(
            Path(args.dev_npz),
            Path(args.ckpt),
            args.rxn_id,
            k_samples=int(args.k_samples),
            n_ode_steps=int(args.n_ode_steps),
            seed=int(args.seed),
            device=str(args.device),
        )
        prop_source = f"ckpt:{args.ckpt}:K={args.k_samples}:ode={args.n_ode_steps}:seed={args.seed}"

    if selected_proposals is not None:
        proposals = [p for p in proposals if int(p["proposal_idx"]) in selected_proposals]
        if not proposals:
            raise ValueError(f"No proposals remained after filtering to --proposals={args.proposals!r}")

    if str(args.oracle).strip().lower() == "mock":
        oracle: QuantumOracle = PilotMockOracle(
            [(reactant_info["atomic_numbers"], reactant_info["r_coords_ang"])]
        )
    else:
        oracle = build_oracle(str(args.oracle))

    v4_summary_doc: dict[str, Any] | None = None
    if args.v4_sweep_summary is not None and Path(args.v4_sweep_summary).is_file():
        v4_summary_doc = json.loads(Path(args.v4_sweep_summary).read_text(encoding="utf-8"))

    branches, per_proposal_meta = extract_branch_snapshots(
        oracle,
        reactant_info,
        proposals,
        step_budgets=step_budgets,
        irc_steps=int(args.irc_steps),
        lbfgs_finish_steps=int(args.lbfgs_finish_steps),
        n_lanczos=int(args.n_lanczos),
        full_fd_max_atoms=int(args.full_fd_max_atoms),
        prefer_negative_curvature=bool(args.prefer_negative_curvature),
        stationary_rms_tol=float(args.stationary_rms_tol),
        stationary_max_tol=float(args.stationary_max_tol),
        v4_sweep_summary=v4_summary_doc,
    )

    blind_queue, mapping_key = build_blinded_queue_and_mapping(
        branches,
        per_proposal_meta,
        step_budgets=step_budgets,
        target_merge_pair=target_pair,
        control_pair=control_pair,
        blind_seed=int(args.blind_seed),
        dedup_identical=not bool(args.no_dedup_identical),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    queue_path = out_dir / "v5_2_issue14_dft_queue_anon.json"
    mapping_path = out_dir / "v5_2_issue14_mapping_key.json"
    report_path = out_dir / "v5_2_issue14_extract_report.json"

    queue_sha = atomic_write_json(queue_path, blind_queue, write_sha256=True)
    mapping_key["blind_queue_path"] = str(queue_path)
    mapping_key["blind_queue_sha256"] = queue_sha
    mapping_key["proposal_source"] = prop_source
    mapping_key["oracle"] = str(args.oracle)
    mapping_sha = atomic_write_json(mapping_path, mapping_key, write_sha256=True)

    extract_report = {
        "schema": EXTRACT_REPORT_SCHEMA,
        "created_utc": utc_now_iso(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": safe_git_sha(REPO_ROOT),
        "wall_sec": round(time.monotonic() - t0, 3),
        "reactant_id": reactant_info["reactant_id"],
        "n_atoms": int(len(reactant_info["atomic_numbers"])),
        "charge": float(reactant_info["charge"]),
        "uhf": int(reactant_info["uhf"]),
        "proposal_source": prop_source,
        "oracle": str(args.oracle),
        "step_budgets": step_budgets,
        "irc_steps": int(args.irc_steps),
        "lbfgs_finish_steps": int(args.lbfgs_finish_steps),
        "n_lanczos": int(args.n_lanczos),
        "prefer_negative_curvature": bool(args.prefer_negative_curvature),
        "n_total_branches": mapping_key["n_total_branches"],
        "n_unique_dft_candidates": mapping_key["n_unique_dft_candidates"],
        "n_proposals_changed_early_to_late": mapping_key["n_proposals_changed_early_to_late"],
        "n_proposals_unchanged_early_to_late": mapping_key["n_proposals_unchanged_early_to_late"],
        "blind_queue_path": str(queue_path),
        "blind_queue_sha256": queue_sha,
        "mapping_key_path": str(mapping_path),
        "mapping_key_sha256": mapping_sha,
        "per_proposal_trajectory_summary": per_proposal_meta,
        "branches": mapping_key["branches"],
    }
    atomic_write_json(report_path, extract_report, write_sha256=True)

    print(
        f"=== [V5-2 ISSUE #14 EXTRACT DONE] rxn={reactant_info['reactant_id']} "
        f"branches={mapping_key['n_total_branches']} unique_dft={mapping_key['n_unique_dft_candidates']} "
        f"changed={mapping_key['n_proposals_changed_early_to_late']}/{len(per_proposal_meta)} "
        f"queue_sha256={queue_sha[:12]} -> {queue_path} ===",
        flush=True,
    )
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    report = decode_pilot_verdicts(
        Path(args.verdicts_json),
        Path(args.mapping_key_json),
        expected_verdicts_sha256=args.verdicts_sha256,
        allow_missing_sha256=bool(args.allow_missing_sha256),
    )
    out_json = Path(args.out_json)
    digest = atomic_write_json(out_json, report, write_sha256=True)

    if args.evidence_out is not None:
        compact = strip_coords_for_evidence(report)
        ev_digest = atomic_write_json(Path(args.evidence_out), compact, write_sha256=False)
        print(f"  compact_evidence -> {args.evidence_out} (sha256={ev_digest[:12]})", flush=True)

    ds = report["decision_summary"]
    print(
        f"=== [V5-2 ISSUE #14 DECODE DONE] rxn={report['reactant_id']} "
        f"target{ds['target_pair']}={ds['target_pair_primary_verdict']} "
        f"(diag={ds['target_pair_rerouted_diagnostic_verdict']}) | "
        f"control{ds['primary_control_pair']}={ds['primary_control_primary_verdict']} "
        f"(diag={ds['primary_control_rerouted_diagnostic_verdict']}) | "
        f"supports_merge={ds['supports_channel_merging_hypothesis']} "
        f"sha256={digest[:12]} -> {out_json} ===",
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Issue #14 (V5-2): Paired GAD 30 vs 50 channel-merging DFT pilot on BH9_01_25TS."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract paired GAD prefix snapshots and build blinded DFT queue.")
    p_ext.add_argument("--rxn-id", type=str, default="BH9_01_25TS")
    p_ext.add_argument("--proposals", type=str, default="0,1,2,3", help="Comma-separated proposal indices to include.")
    p_ext.add_argument("--step-budgets", type=str, default="30,50", help="Comma-separated GAD prefix step budgets.")
    p_ext.add_argument("--target-pair", type=str, default="0,2", help="Primary merging pair under test.")
    p_ext.add_argument("--control-pair", type=str, default="1,3", help="Primary always-distinct control pair.")
    p_ext.add_argument("--dev-npz", type=Path, default=DEFAULT_DEV_NPZ)
    p_ext.add_argument("--ckpt", type=Path, default=DEFAULT_SFT_CKPT)
    p_ext.add_argument("--fixed-x0-json", type=Path, default=None)
    p_ext.add_argument("--synthetic-proposals", action="store_true", help="Use torch-free synthetic proposals (CPU tests).")
    p_ext.add_argument("--k-samples", type=int, default=4)
    p_ext.add_argument("--n-ode-steps", type=int, default=24)
    p_ext.add_argument("--seed", type=int, default=2026)
    p_ext.add_argument("--blind-seed", type=int, default=202614)
    p_ext.add_argument("--device", type=str, default="cpu")
    p_ext.add_argument("--oracle", choices=("tblite_gfn2_xtb", "mock"), default="tblite_gfn2_xtb")
    p_ext.add_argument("--irc-steps", type=int, default=16)
    p_ext.add_argument("--lbfgs-finish-steps", type=int, default=0)
    p_ext.add_argument("--n-lanczos", type=int, default=12)
    p_ext.add_argument("--full-fd-max-atoms", type=int, default=0)
    p_ext.add_argument("--prefer-negative-curvature", dest="prefer_negative_curvature", action="store_true", default=True)
    p_ext.add_argument("--no-prefer-negative-curvature", dest="prefer_negative_curvature", action="store_false")
    p_ext.add_argument("--stationary-rms-tol", type=float, default=2.5e-3)
    p_ext.add_argument("--stationary-max-tol", type=float, default=5.0e-3)
    p_ext.add_argument("--no-dedup-identical", action="store_true", help="Audit identical 30/50 snapshots separately.")
    p_ext.add_argument("--v4-sweep-summary", type=Path, default=DEFAULT_V4_SWEEP_SUMMARY)
    p_ext.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_ext.set_defaults(func=_cmd_extract)

    p_dec = sub.add_parser("decode", help="Verify verdicts SHA-256 lock, unblind, and evaluate Issue #14 merge criteria.")
    p_dec.add_argument("--verdicts-json", type=Path, required=True)
    p_dec.add_argument("--mapping-key-json", type=Path, required=True)
    p_dec.add_argument("--verdicts-sha256", type=str, default=None)
    p_dec.add_argument("--allow-missing-sha256", action="store_true")
    p_dec.add_argument("--out-json", type=Path, default=DEFAULT_OUT_DIR / "v5_2_issue14_decoded.json")
    p_dec.add_argument("--evidence-out", type=Path, default=None, help="Optional compact coord-free evidence JSON path.")
    p_dec.set_defaults(func=_cmd_decode)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
