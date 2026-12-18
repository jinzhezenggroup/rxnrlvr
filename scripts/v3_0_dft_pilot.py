#!/usr/bin/env python3
"""Issue #10 (Gate V3-G0): Independent dual-engine DFT qualification & cost pilot.

Runs Track A (``--track gpu4pyscf``) and Track B (``--track generativeqc``) in completely
separate processes with zero cross-imports, separate track-locked deduplication caches,
independent fail-closed DFT call budgets (``<= 430`` calls per track), and separate
JSON evidence reports:
  - ``docs/evidence/v3_0_cost_pilot_gpu4pyscf.json``
  - ``docs/evidence/v3_0_cost_pilot_generativeqc.json``

Torch-free (safe for both ``xtbflow-qc`` and ``rxnrlvr-gqc`` environments).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import socket
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.crn.certify import (
    ElementaryStep,
    certify_step_full_dft,
    compute_hessian_mw_for_oracle,
    diagonalize_cartesian_hessian_mw,
    warm_started_lanczos_mw,
)
from rxnrlvr.data import ReactionRecord, load_records_npz, molecular_formula
from rxnrlvr.geometry import (
    ANGSTROM_PER_BOHR,
    canonical_channel_key,
    canonical_graph_key,
    covalent_adjacency,
    kabsch_rmsd,
)
from rxnrlvr.oracles import (
    MoleculeInput,
    OracleBudgetExceededError,
    QuantumOracle,
)

# Exact 15 v2-evaluated bh9_blind_test radicals (Issue #10 / board #13).
DEV15_RADICAL_IDS: tuple[str, ...] = (
    "BH9_01_1TS",
    "BH9_01_2TS",
    "BH9_01_4TS",
    "BH9_01_5TS",
    "BH9_01_6TS",
    "BH9_01_12TS",
    "BH9_01_15TS",
    "BH9_01_20TS",
    "BH9_01_22TS",
    "BH9_01_23TS",
    "BH9_01_24TS",
    "BH9_01_25TS",
    "BH9_01_27TS",
    "BH9_01_28TS",
    "BH9_01_35TS",
)

V3_0_MAX_DFT_CALLS_PER_TRACK: int = 430
V3_2_BLIND_DFT_CAP_PER_TRACK: int = 3200
FD_FORCE_TOL_EH_BOHR: float = 5.0e-4
HESS_FREQ_TOL_CM1: float = 2.0
LANCZOS_FREQ_TOL_CM1: float = 5.0


def _git_sha(repo_root: Path) -> str:
    """Return HEAD SHA without crashing when gpu-dispatch strips ``.git``."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NaN/Inf and NumPy scalars into strict RFC 8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


_CAPABILITY_ERROR_MARKERS: tuple[str, ...] = (
    "NotImplementedError",
    "packaged native stationary profile",
    "does not expose public",
    "does not advertise 'forces'",
    "unsupported",
    "available=False",
)


def _is_capability_error(err: str | None) -> bool:
    if not err:
        return False
    low = err.lower()
    return any(m.lower() in low for m in _CAPABILITY_ERROR_MARKERS)


def _fd_probe_molecules() -> list[tuple[str, MoleculeInput]]:
    """Open-shell-first displaced probes so UKS capability errors fail fast (1 call) and
    forces are nonzero so ``-grad E`` sign is decisively tested.
    """
    return [
        (
            "OH_doublet",
            MoleculeInput(
                np.array([8, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [1.010, 0.020, -0.010]], dtype=np.float64),
                charge=0.0,
                uhf=1,
            ),
        ),
        (
            "CH3_doublet",
            MoleculeInput(
                np.array([6, 1, 1, 1], dtype=np.int32),
                np.array(
                    [
                        [0.0, 0.0, 0.060],
                        [1.100, 0.000, 0.000],
                        [-0.540, 0.950, -0.020],
                        [-0.550, -0.930, 0.010],
                    ],
                    dtype=np.float64,
                ),
                charge=0.0,
                uhf=1,
            ),
        ),
        (
            "H2O_singlet",
            MoleculeInput(
                np.array([8, 1, 1], dtype=np.int32),
                np.array(
                    [[0.0, 0.0, 0.0], [0.790, 0.610, 0.020], [-0.760, 0.570, -0.010]],
                    dtype=np.float64,
                ),
                charge=0.0,
                uhf=0,
            ),
        ),
        (
            "OH_anion",
            MoleculeInput(
                np.array([8, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [1.000, -0.020, 0.010]], dtype=np.float64),
                charge=-1.0,
                uhf=0,
            ),
        ),
    ]


def _check_force_fd_with_sign(
    oracle: QuantumOracle,
    label: str,
    mol: MoleculeInput,
    *,
    delta_bohr: float,
    max_components: int | None = None,
) -> dict[str, Any]:
    """Central FD force parity plus explicit ``-grad E`` vs ``+grad E`` sign check."""
    t0 = time.perf_counter()
    res0 = oracle.evaluate_batch([mol], want_forces=True)
    e0 = float(res0.energies_eh[0])
    f0 = res0.forces_eh_bohr[0] if res0.forces_eh_bohr is not None else None
    conv0 = bool(res0.converged[0])
    s2 = float(res0.s2_expectation[0])
    err0 = (
        res0.errors[0]
        if (res0.errors is not None and len(res0.errors) > 0 and res0.errors[0])
        else getattr(oracle, "last_error", "initial_sp_failed")
    )
    if (not conv0) or f0 is None:
        return {
            "label": label,
            "charge": float(mol.charge),
            "uhf": int(mol.uhf),
            "n_atoms": mol.n_atoms,
            "converged": False,
            "pass": False,
            "n_calls": int(res0.calls_consumed),
            "capability_error": _is_capability_error(str(err0)),
            "wall_sec": round(time.perf_counter() - t0, 4),
            "error": str(err0),
        }

    pairs = [(ia, ic) for ia in range(mol.n_atoms) for ic in range(3)]
    if max_components is not None and len(pairs) > max_components:
        pairs = pairs[:max_components]

    delta_ang = float(delta_bohr) * ANGSTROM_PER_BOHR
    coords = np.asarray(mol.coords_ang, dtype=np.float64)
    displaced: list[MoleculeInput] = []
    for ia, ic in pairs:
        rp, rm = coords.copy(), coords.copy()
        rp[ia, ic] += delta_ang
        rm[ia, ic] -= delta_ang
        displaced.append(MoleculeInput(mol.atomic_numbers, rp, charge=mol.charge, uhf=mol.uhf))
        displaced.append(MoleculeInput(mol.atomic_numbers, rm, charge=mol.charge, uhf=mol.uhf))

    res = oracle.evaluate_batch(displaced, want_forces=False)
    f_an: list[float] = []
    f_fd: list[float] = []
    for idx, (ia, ic) in enumerate(pairs):
        if not (bool(res.converged[2 * idx]) and bool(res.converged[2 * idx + 1])):
            return {
                "label": label,
                "charge": float(mol.charge),
                "uhf": int(mol.uhf),
                "n_atoms": mol.n_atoms,
                "converged": False,
                "pass": False,
                "n_calls": 1 + len(displaced),
                "wall_sec": round(time.perf_counter() - t0, 4),
                "error": f"displaced_sp_failed_at_component_{idx}",
            }
        ep = float(res.energies_eh[2 * idx])
        em = float(res.energies_eh[2 * idx + 1])
        f_an.append(float(f0[ia, ic]))
        f_fd.append(-(ep - em) / (2.0 * float(delta_bohr)))

    va = np.asarray(f_an, dtype=np.float64)
    vf = np.asarray(f_fd, dtype=np.float64)
    err = np.abs(va - vf)
    wrong_sign_err = np.abs(va + vf)
    na = float(np.linalg.norm(va))
    nf = float(np.linalg.norm(vf))
    cos_sim = float(np.dot(va, vf) / (na * nf)) if (na > 1.0e-12 and nf > 1.0e-12) else float("nan")
    max_err = float(np.max(err))
    rms_err = float(np.sqrt(np.mean(err * err)))
    sign_ok = bool((not math.isfinite(cos_sim)) or cos_sim > 0.999)
    passed = bool(max_err < FD_FORCE_TOL_EH_BOHR and sign_ok)
    return {
        "label": label,
        "charge": float(mol.charge),
        "uhf": int(mol.uhf),
        "multiplicity": mol.multiplicity,
        "n_atoms": mol.n_atoms,
        "converged": True,
        "energy_eh": e0,
        "s2_expectation": s2,
        "exact_s2": mol.exact_s2,
        "delta_bohr": float(delta_bohr),
        "n_components": len(pairs),
        "n_calls": 1 + len(displaced),
        "max_abs_err_eh_bohr": max_err,
        "rms_err_eh_bohr": rms_err,
        "wrong_sign_max_err_eh_bohr": float(np.max(wrong_sign_err)),
        "sign_cosine": cos_sim,
        "sign_matches_neg_grad": sign_ok,
        "tol_eh_bohr": FD_FORCE_TOL_EH_BOHR,
        "pass": passed,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }


def _run_hvp_fd_check(
    oracle: QuantumOracle,
    label: str,
    mol: MoleculeInput,
    *,
    delta_bohr: float = 2.0e-3,
) -> dict[str, Any]:
    """Compare native analytic HVP against central-FD force HVP on one deterministic direction."""
    if not bool(getattr(oracle.capabilities, "supports_analytic_hvp", False)):
        return {"label": label, "skipped": True, "reason": "analytic_hvp_unsupported"}
    rng = np.random.default_rng(17 + mol.n_atoms)
    direction = rng.standard_normal((mol.n_atoms, 3))
    direction /= max(float(np.linalg.norm(direction)), 1.0e-12)
    hvp_res = oracle.compute_hvp_cart(mol, direction)  # type: ignore[attr-defined]
    if (not hvp_res.converged) or hvp_res.hvp_cart_eh_bohr2 is None:
        return {
            "label": label,
            "skipped": False,
            "converged": False,
            "pass": False,
            "error": hvp_res.error,
        }
    step_ang = (direction * float(delta_bohr)) * ANGSTROM_PER_BOHR
    mp = MoleculeInput(mol.atomic_numbers, mol.coords_ang + step_ang, charge=mol.charge, uhf=mol.uhf)
    mm = MoleculeInput(mol.atomic_numbers, mol.coords_ang - step_ang, charge=mol.charge, uhf=mol.uhf)
    b = oracle.evaluate_batch([mp, mm], want_forces=True)
    if (not bool(np.all(b.converged))) or b.forces_eh_bohr is None:
        return {"label": label, "skipped": False, "converged": False, "pass": False, "error": "fd_force_failed"}
    hvp_fd = -(b.forces_eh_bohr[0] - b.forces_eh_bohr[1]) / (2.0 * float(delta_bohr))
    diff = np.abs(hvp_res.hvp_cart_eh_bohr2 - hvp_fd)
    max_err = float(np.max(diff))
    return {
        "label": label,
        "skipped": False,
        "converged": True,
        "delta_bohr": float(delta_bohr),
        "max_abs_err_eh_bohr2": max_err,
        "rms_err_eh_bohr2": float(np.sqrt(np.mean(diff * diff))),
        "hvp_gpu_sec": hvp_res.gpu_sec,
        "pass": bool(max_err < 1.0e-3),
    }


def _stage_fd(oracle: QuantumOracle, args: argparse.Namespace) -> dict[str, Any]:
    probes = _fd_probe_molecules()
    rows: list[dict[str, Any]] = []
    hvp_rows: list[dict[str, Any]] = []
    budget_hit = False
    capability_aborted = False
    for label, mol in probes:
        try:
            row = _check_force_fd_with_sign(
                oracle,
                label,
                mol,
                delta_bohr=args.fd_delta_bohr,
                max_components=args.fd_max_components,
            )
            rows.append(row)
            print(
                f"  [FD {label}] conv={row['converged']} "
                f"max_err={row.get('max_abs_err_eh_bohr')} "
                f"cos={row.get('sign_cosine')} pass={row['pass']}"
                + (f" err={row.get('error')}" if row.get("error") else ""),
                flush=True,
            )
            if row.get("capability_error", False):
                capability_aborted = True
                print(
                    f"  [FD ABORT] {label} failed with capability error; skipping remaining FD probes.",
                    flush=True,
                )
                break
        except OracleBudgetExceededError as exc:
            budget_hit = True
            rows.append({"label": label, "converged": False, "pass": False, "error": str(exc)})
            break
    if (not budget_hit) and (not capability_aborted) and args.check_second_order_fd:
        for label, mol in probes[:2]:
            try:
                hr = _run_hvp_fd_check(oracle, label, mol, delta_bohr=args.hess_delta_bohr)
                hvp_rows.append(hr)
                if not hr.get("skipped"):
                    print(
                        f"  [HVP-FD {label}] conv={hr.get('converged')} "
                        f"max_err={hr.get('max_abs_err_eh_bohr2')} pass={hr.get('pass')}",
                        flush=True,
                    )
            except OracleBudgetExceededError as exc:
                budget_hit = True
                hvp_rows.append({"label": label, "converged": False, "pass": False, "error": str(exc)})
                break
    all_pass = bool(
        (not budget_hit)
        and len(rows) == len(probes)
        and all(r.get("pass", False) for r in rows)
        and all(r.get("skipped", False) or r.get("pass", False) for r in hvp_rows)
    )
    finite_errs = [r["max_abs_err_eh_bohr"] for r in rows if r.get("converged")]
    return {
        "stage": "fd",
        "delta_bohr": float(args.fd_delta_bohr),
        "tol_eh_bohr": FD_FORCE_TOL_EH_BOHR,
        "probes": rows,
        "hvp_probes": hvp_rows,
        "max_abs_err_eh_bohr": max(finite_errs) if finite_errs else None,
        "budget_exhausted": budget_hit,
        "capability_aborted": capability_aborted,
        "pass": all_pass,
    }


def _stage_hessian(oracle: QuantumOracle, args: argparse.Namespace) -> dict[str, Any]:
    probes = [
        (
            "OH_doublet_eq",
            MoleculeInput(
                np.array([8, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [0.970, 0.0, 0.0]], dtype=np.float64),
                charge=0.0,
                uhf=1,
            ),
        ),
        (
            "H2O_singlet_eq",
            MoleculeInput(
                np.array([8, 1, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64),
                charge=0.0,
                uhf=0,
            ),
        ),
    ]
    gr_variants = [False, True] if (args.track == "gpu4pyscf" and args.compare_grid_response) else [args.grid_response]
    comparisons: list[dict[str, Any]] = []
    lanczos_checks: list[dict[str, Any]] = []
    budget_hit = False
    capability_aborted = False

    for label, mol in probes:
        # 1-call reference force pre-check: avoid burning 6N displaced calls on unsupported UKS forces.
        try:
            ref_res = oracle.evaluate_batch([mol], want_forces=True)
            ok_ref = bool(ref_res.converged[0]) and ref_res.forces_eh_bohr is not None
            err_ref = (
                ref_res.errors[0]
                if (ref_res.errors is not None and len(ref_res.errors) > 0 and ref_res.errors[0])
                else getattr(oracle, "last_error", "ref_force_failed")
            )
        except OracleBudgetExceededError as exc:
            budget_hit = True
            comparisons.append({"label": label, "fd_converged": False, "error": str(exc)})
            break
        if not ok_ref:
            cap_err = _is_capability_error(str(err_ref))
            comparisons.append(
                {
                    "label": label,
                    "fd_converged": False,
                    "capability_error": cap_err,
                    "error": f"ref_force_failed: {err_ref}",
                }
            )
            print(f"  [HESS {label}] ref force failed (1 call); skipping 6N FD: {err_ref}", flush=True)
            if cap_err:
                capability_aborted = True
                break
            continue

        try:
            t_fd = time.perf_counter()
            _, _, _, freqs_fd, ok_fd, c_fd, _, err_fd = compute_hessian_mw_for_oracle(
                oracle, mol, hessian_method="fd", eps_bohr=args.hess_delta_bohr
            )
            fd_sec = time.perf_counter() - t_fd
        except OracleBudgetExceededError as exc:
            budget_hit = True
            comparisons.append({"label": label, "fd_converged": False, "error": str(exc)})
            break

        for gr in gr_variants:
            try:
                t_an = time.perf_counter()
                fn = getattr(oracle, "compute_hessian_cart", None)
                if not callable(fn):
                    comparisons.append(
                        {
                            "label": label,
                            "grid_response": gr,
                            "analytic_supported": False,
                            "analytic_converged": False,
                            "error": "oracle_lacks_compute_hessian_cart",
                        }
                    )
                    continue
                if args.track == "gpu4pyscf":
                    h_res = fn(mol, grid_response=bool(gr))
                else:
                    h_res = fn(mol)
                an_sec = time.perf_counter() - t_an
                if (not h_res.converged) or h_res.hessian_cart_eh_bohr2 is None:
                    comparisons.append(
                        {
                            "label": label,
                            "grid_response": gr,
                            "analytic_supported": "unsupported" not in str(h_res.error or ""),
                            "analytic_converged": False,
                            "fd_converged": ok_fd,
                            "fd_freqs_cm1": freqs_fd.tolist() if ok_fd else [],
                            "analytic_gpu_sec": round(an_sec, 4),
                            "error": h_res.error,
                        }
                    )
                    print(
                        f"  [HESS {label} gr={gr}] analytic_conv=False err={h_res.error}",
                        flush=True,
                    )
                    continue
                _, _, _, freqs_an = diagonalize_cartesian_hessian_mw(
                    h_res.hessian_cart_eh_bohr2, mol.atomic_numbers, mol.coords_ang
                )
                max_diff = (
                    float(np.max(np.abs(freqs_an - freqs_fd)))
                    if (ok_fd and len(freqs_an) == len(freqs_fd) and len(freqs_an) > 0)
                    else float("nan")
                )
                passes_2 = bool(ok_fd and math.isfinite(max_diff) and max_diff < HESS_FREQ_TOL_CM1)
                row = {
                    "label": label,
                    "charge": float(mol.charge),
                    "uhf": int(mol.uhf),
                    "grid_response": gr,
                    "analytic_method": h_res.method,
                    "analytic_converged": True,
                    "fd_converged": ok_fd,
                    "analytic_freqs_cm1": freqs_an.tolist(),
                    "fd_freqs_cm1": freqs_fd.tolist() if ok_fd else [],
                    "max_abs_freq_diff_cm1": max_diff,
                    "raw_asymmetry_max": h_res.raw_asymmetry_max,
                    "analytic_gpu_sec": round(float(h_res.gpu_sec or an_sec), 4),
                    "fd_hessian_sec": round(fd_sec, 4),
                    "fd_calls": int(c_fd),
                    "passes_2cm1_gate": passes_2,
                }
                comparisons.append(row)
                print(
                    f"  [HESS {label} gr={gr}] max_|dnu|={max_diff:.3f} cm^-1 "
                    f"an={row['analytic_gpu_sec']}s fd={row['fd_hessian_sec']}s pass={passes_2}",
                    flush=True,
                )
            except OracleBudgetExceededError as exc:
                budget_hit = True
                comparisons.append({"label": label, "grid_response": gr, "error": str(exc)})
                break

        if (not budget_hit) and ok_fd and args.run_lanczos_check:
            try:
                t_l = time.perf_counter()
                _, _, freqs_l, ok_l, c_l, m_l = warm_started_lanczos_mw(
                    oracle,
                    mol,
                    n_lanczos=args.lanczos_m,
                    delta_bohr=args.hess_delta_bohr,
                    use_analytic_hvp=True,
                )
                l_sec = time.perf_counter() - t_l
                k_cmp = min(2, len(freqs_fd), len(freqs_l))
                d_low = (
                    float(np.max(np.abs(freqs_l[:k_cmp] - freqs_fd[:k_cmp])))
                    if (ok_l and k_cmp > 0)
                    else float("nan")
                )
                lanczos_checks.append(
                    {
                        "label": label,
                        "method": m_l,
                        "n_lanczos": int(args.lanczos_m),
                        "converged": ok_l,
                        "calls": int(c_l),
                        "sec": round(l_sec, 4),
                        "lanczos_freqs_cm1": freqs_l.tolist() if ok_l else [],
                        "fd_lowest_cm1": freqs_fd[:k_cmp].tolist(),
                        "max_abs_lowest_diff_cm1": d_low,
                        "passes_5cm1_gate": bool(ok_l and math.isfinite(d_low) and d_low < LANCZOS_FREQ_TOL_CM1),
                    }
                )
            except OracleBudgetExceededError as exc:
                budget_hit = True
                lanczos_checks.append({"label": label, "converged": False, "error": str(exc)})
                break
        if budget_hit:
            break

    any_analytic_ok = any(c.get("analytic_converged", False) for c in comparisons)
    best_by_label: dict[str, bool] = {}
    for c in comparisons:
        lbl = str(c.get("label", ""))
        best_by_label[lbl] = best_by_label.get(lbl, False) or bool(c.get("passes_2cm1_gate", False))
    analytic_gate_pass = bool(any_analytic_ok and len(best_by_label) == len(probes) and all(best_by_label.values()))
    return {
        "stage": "hessian",
        "delta_bohr": float(args.hess_delta_bohr),
        "freq_tol_cm1": HESS_FREQ_TOL_CM1,
        "comparisons": comparisons,
        "lanczos_checks": lanczos_checks,
        "analytic_hessian_available": any_analytic_ok,
        "analytic_2cm1_gate_pass": analytic_gate_pass,
        "budget_exhausted": budget_hit,
        "capability_aborted": capability_aborted,
    }


def _load_dev_radical_steps(args: argparse.Namespace) -> tuple[list[tuple[ReactionRecord, ElementaryStep]], str]:
    target_ids = (
        [s.strip() for s in args.reaction_ids.split(",") if s.strip()]
        if args.reaction_ids
        else list(DEV15_RADICAL_IDS)
    )
    target_set = set(target_ids)

    candidates: list[ReactionRecord] = []
    source_path: Path | None = None
    for p in (args.dev_npz, args.dev_full_npz):
        if p is not None and p.exists():
            recs = load_records_npz(p)
            full_recs = [
                r
                for r in recs
                if r.reaction_id in target_set
                and int(r.uhf) > 0
                and r.ts_coords_ang is not None
                and r.p_coords_ang is not None
            ]
            if full_recs:
                candidates = full_recs
                source_path = p
                break
    if not candidates or source_path is None:
        raise FileNotFoundError(
            "No open-shell dev_hypothesis_radicals with R/TS/P coordinates found in "
            f"--dev-npz={args.dev_npz} or --dev-full-npz={args.dev_full_npz}. "
            "Pass an unstripped dev/bh9_blind NPZ for the 3-stationary-point cost pilot."
        )

    # Deterministic selection: smallest radicals first so Track A & Track B run the exact same subset.
    if args.reaction_ids:
        order = {rid: i for i, rid in enumerate(target_ids)}
        candidates.sort(key=lambda r: order.get(r.reaction_id, 10**9))
    else:
        candidates.sort(key=lambda r: (r.n_atoms, r.reaction_id))
    chosen = candidates[: int(args.n_radicals)]

    pairs: list[tuple[ReactionRecord, ElementaryStep]] = []
    for rec in chosen:
        assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
        z = np.asarray(rec.atomic_numbers, dtype=np.int32)
        q, uhf = float(rec.charge), int(rec.uhf)
        adj_r = covalent_adjacency(z, rec.r_coords_ang)
        adj_p = covalent_adjacency(z, rec.p_coords_ang)
        key_r, _ = canonical_graph_key(z, adj_r, charge=q, uhf=uhf)
        key_p, _ = canonical_graph_key(z, adj_p, charge=q, uhf=uhf)
        ch_key, _ = canonical_channel_key(z, adj_r, adj_p, charge=q, uhf=uhf)
        step = ElementaryStep(
            step_id=f"{rec.reaction_id}_pilot",
            source_key=key_r,
            target_key=key_p,
            channel_key=ch_key,
            generation=0,
            ts_coords_ang=np.asarray(rec.ts_coords_ang, dtype=np.float64),
            r_coords_ang=np.asarray(rec.r_coords_ang, dtype=np.float64),
            p_coords_ang=np.asarray(rec.p_coords_ang, dtype=np.float64),
            ts_energy_eh=0.0,
            r_energy_eh=0.0,
            p_energy_eh=0.0,
            barrier_fwd_kcal=float(rec.ref_barrier_fwd_kcal or 0.0),
            barrier_rev_kcal=float(rec.ref_barrier_rev_kcal or 0.0),
            nu1_cm1=0.0,
            nu2_cm1=0.0,
            grad_rms_eh_bohr=0.0,
            charge=q,
            uhf=uhf,
            atomic_numbers=z,
        )
        pairs.append((rec, step))
    return pairs, str(source_path)


def _compute_capacity_projection(
    rows: list[dict[str, Any]],
    accounting: dict[str, Any],
) -> dict[str, Any]:
    completed = [r for r in rows if not r.get("budget_exhausted", False)]
    calls_list = [int(r["certification"]["total_dft_calls"]) for r in completed if r.get("certification")]
    uncached_list = [int(r["certification"].get("uncached_dft_calls", 0)) for r in completed if r.get("certification")]
    hess_list = [int(r["certification"]["hessian_calls"]) for r in completed if r.get("certification")]
    wall_list = [float(r["certification"]["wall_sec"]) for r in completed if r.get("certification")]
    if not calls_list:
        return {
            "issue_12_call_cap_per_track": V3_2_BLIND_DFT_CAP_PER_TRACK,
            "n_completed_pilot_radicals": 0,
            "note": "No pilot radical completed without budget exhaustion; capacity undetermined.",
        }
    mean_calls = float(np.mean(calls_list))
    med_calls = float(np.median(calls_list))
    max_calls = int(max(calls_list))
    mean_wall = float(np.mean(wall_list))
    mean_hess = float(np.mean(hess_list)) if hess_list else 0.0
    max_unique_mean = int(math.floor(V3_2_BLIND_DFT_CAP_PER_TRACK / max(mean_calls, 1.0)))
    max_unique_med = int(math.floor(V3_2_BLIND_DFT_CAP_PER_TRACK / max(med_calls, 1.0)))
    max_unique_cons = int(math.floor(V3_2_BLIND_DFT_CAP_PER_TRACK / max(float(max_calls), 1.0)))
    # Projected parent-radical count for various unique-candidates-per-parent budgets
    parents_by_unique_per_parent = {
        str(u): int(math.floor(max_unique_mean / u)) for u in (1, 2, 4, 6, 8, 12)
    }
    return {
        "issue_12_call_cap_per_track": V3_2_BLIND_DFT_CAP_PER_TRACK,
        "n_completed_pilot_radicals": len(calls_list),
        "mean_calls_per_candidate": round(mean_calls, 2),
        "mean_uncached_calls_per_candidate": round(float(np.mean(uncached_list)), 2) if uncached_list else None,
        "median_calls_per_candidate": round(med_calls, 2),
        "max_calls_per_candidate": max_calls,
        "mean_hessian_calls_per_candidate": round(mean_hess, 2),
        "mean_wall_sec_per_candidate": round(mean_wall, 2),
        "projected_unique_candidates_at_mean": max_unique_mean,
        "projected_unique_candidates_at_median": max_unique_med,
        "projected_unique_candidates_conservative_max": max_unique_cons,
        "projected_gpu_hours_for_cap_at_mean": round((max_unique_mean * mean_wall) / 3600.0, 2),
        "projected_parent_radicals_by_unique_cands_per_parent": parents_by_unique_per_parent,
        "cold_call_sec": accounting.get("cold_call_sec"),
        "warm_call_sec_mean": accounting.get("warm_call_sec_mean"),
    }


def _stage_cost_pilot(oracle: QuantumOracle, args: argparse.Namespace) -> dict[str, Any]:
    pairs, source_path = _load_dev_radical_steps(args)
    seed_modes_map: dict[str, np.ndarray] = {}
    if args.seed_modes_npz is not None and args.seed_modes_npz.exists():
        with np.load(args.seed_modes_npz, allow_pickle=False) as sm:
            for k in sm.files:
                seed_modes_map[k] = np.array(sm[k], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    any_budget_hit = False
    for rec, step in pairs:
        formula = rec.formula or molecular_formula(rec.atomic_numbers)
        print(
            f"  [PILOT {rec.reaction_id}] formula={formula} n_atoms={rec.n_atoms} "
            f"charge={rec.charge} uhf={rec.uhf} hessian={args.hessian_method}",
            flush=True,
        )
        seed_vecs = seed_modes_map.get(rec.reaction_id)
        cert = certify_step_full_dft(
            oracle,
            step,
            max_prfo_steps=args.max_prfo_steps,
            connectivity_steps=args.connectivity_steps,
            verify_endpoint_hessians=not args.skip_endpoint_hessians,
            eps_bohr=args.hess_delta_bohr,
            trust_bohr_init=args.trust_bohr_init,
            recompute_hessian_every=args.recompute_hessian_every,
            max_endpoint_grad_rms_meh=1.5,
            min_imag_tol_cm1=args.min_imag_tol_cm1,
            ts_nu2_min_cm1=args.ts_nu2_min_cm1,
            hessian_method=args.hessian_method,
            grid_response=args.grid_response if args.track == "gpu4pyscf" else None,
            seed_vecs_mw=seed_vecs,
            n_lanczos=args.lanczos_m,
            expected_track=args.track,
        )
        rows.append(
            {
                "reaction_id": rec.reaction_id,
                "formula": formula,
                "n_atoms": int(rec.n_atoms),
                "charge": float(rec.charge),
                "uhf": int(rec.uhf),
                "budget_exhausted": bool(cert.budget_exhausted),
                "certification": asdict(cert),
            }
        )
        print(
            f"    -> PASSED={cert.passed_full_certification} reason={cert.failure_reason} "
            f"nu1={cert.ts_nu1_cm1:.1f} nu2={cert.ts_nu2_cm1:.1f} "
            f"conn={cert.bidirectional_endpoint_connectivity_label} "
            f"r_grms={cert.r_grad_rms_meh:.2f} p_grms={cert.p_grad_rms_meh:.2f} "
            f"calls={cert.total_dft_calls} hess={cert.hessian_calls} "
            f"hess_sec={cert.hessian_gpu_sec:.1f} wall={cert.wall_sec:.1f}s",
            flush=True,
        )
        if cert.budget_exhausted:
            any_budget_hit = True
            print("    -> Track call budget exhausted; stopping cost pilot.", flush=True)
            break

    acc = oracle.get_accounting() if hasattr(oracle, "get_accounting") else {}
    return {
        "stage": "cost_pilot",
        "dev_source_npz": source_path,
        "dev_source_sha256": _sha256_file(Path(source_path)),
        "selected_reaction_ids": [rec.reaction_id for rec, _ in pairs],
        "hessian_method_requested": args.hessian_method,
        "results": rows,
        "n_passed": sum(1 for r in rows if r["certification"]["passed_full_certification"]),
        "n_attempted": len(rows),
        "budget_exhausted": any_budget_hit,
        "capacity_projection": _compute_capacity_projection(rows, acc),
    }


def _compare_reports(path_a: Path, path_b: Path, out_path: Path | None) -> dict[str, Any]:
    """Post-hoc cross-engine concordance between independent Track A and Track B reports."""
    rep_a = json.loads(path_a.read_text(encoding="utf-8"))
    rep_b = json.loads(path_b.read_text(encoding="utf-8"))
    rows_a = {r["reaction_id"]: r for r in rep_a.get("stages", {}).get("cost_pilot", {}).get("results", [])}
    rows_b = {r["reaction_id"]: r for r in rep_b.get("stages", {}).get("cost_pilot", {}).get("results", [])}
    common = sorted(set(rows_a) & set(rows_b))
    per_rxn: list[dict[str, Any]] = []
    for rid in common:
        ca = rows_a[rid]["certification"]
        cb = rows_b[rid]["certification"]
        ts_a = np.asarray(ca["ts_coords_dft_ang"], dtype=np.float64)
        ts_b = np.asarray(cb["ts_coords_dft_ang"], dtype=np.float64)
        rmsd = kabsch_rmsd(ts_a, ts_b) if ts_a.shape == ts_b.shape and ts_a.size else None

        def _diff(ka: str) -> float | None:
            va, vb = ca.get(ka), cb.get(ka)
            if va is None or vb is None:
                return None
            return abs(float(va) - float(vb))

        per_rxn.append(
            {
                "reaction_id": rid,
                "track_a_passed": bool(ca["passed_full_certification"]),
                "track_b_passed": bool(cb["passed_full_certification"]),
                "pass_agree": bool(ca["passed_full_certification"]) == bool(cb["passed_full_certification"]),
                "ts_kabsch_rmsd_ang": rmsd,
                "abs_d_nu1_cm1": _diff("ts_nu1_cm1"),
                "abs_d_nu2_cm1": _diff("ts_nu2_cm1"),
                "abs_d_barrier_fwd_kcal": _diff("dft_barrier_fwd_kcal"),
                "abs_d_reaction_energy_kcal": _diff("dft_reaction_energy_kcal"),
                "track_a_calls": ca["total_dft_calls"],
                "track_b_calls": cb["total_dft_calls"],
                "track_a_wall_sec": ca["wall_sec"],
                "track_b_wall_sec": cb["wall_sec"],
                "speedup_a_over_b": (
                    round(float(ca["wall_sec"]) / max(float(cb["wall_sec"]), 1.0e-6), 3)
                    if ca.get("wall_sec") and cb.get("wall_sec")
                    else None
                ),
            }
        )
    summary = {
        "schema": "rxnrlvr-cross-engine-concordance/v1",
        "issue": "#10 (V3-0 pilot post-hoc cross-engine concordance)",
        "track_a_report": str(path_a),
        "track_b_report": str(path_b),
        "track_a_method": rep_a.get("provenance", {}).get("method"),
        "track_b_method": rep_b.get("provenance", {}).get("method"),
        "n_common_radicals": len(common),
        "n_pass_agree": sum(1 for r in per_rxn if r["pass_agree"]),
        "per_radical": per_rxn,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(_json_sanitize(summary), indent=2) + "\n", encoding="utf-8")
    return summary


def _build_track_oracle(args: argparse.Namespace, cache_dir: Path | None) -> QuantumOracle:
    """Instantiate strictly ONE isolated engine track (never cross-imports/falls back)."""
    if args.track == "gpu4pyscf":
        from rxnrlvr.oracles import PySCFDftOracle

        return PySCFDftOracle(
            xc=args.xc,
            basis=args.basis,
            grid_level=args.grid_level,
            use_gpu=not args.cpu_only,
            conv_tol=args.conv_tol,
            max_cycle=args.max_cycle,
            cache_dir=cache_dir,
            max_calls=args.max_calls,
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
            device="cpu" if args.cpu_only else args.device,
            second_order_device=args.gqc_second_order_device,
            device_id=args.device_id,
            density_fitting=args.gqc_density_fitting,
            precision=args.precision,
            max_iterations=args.max_cycle,
            energy_tolerance=args.conv_tol,
            force_uks=bool(args.force_uks),
            use_prepare_batch=not args.no_prepare_batch,
            cache_dir=cache_dir,
            max_calls=args.max_calls,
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


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Issue #10 dual-engine DFT qualification & cost pilot (Track A ∥ Track B)."
    )
    ap.add_argument("--track", choices=("gpu4pyscf", "generativeqc"), default=None)
    ap.add_argument("--stage", choices=("fd", "hessian", "cost_pilot", "all"), default="all")
    ap.add_argument("--compare-json", nargs=2, type=Path, metavar=("TRACK_A_JSON", "TRACK_B_JSON"))
    ap.add_argument("--capabilities-only", action="store_true", help="Inspect provenance/capabilities (0 DFT calls).")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and selected radicals (0 DFT calls).")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--max-calls", type=int, default=V3_0_MAX_DFT_CALLS_PER_TRACK)
    ap.add_argument(
        "--prior-track-calls-spent",
        type=int,
        default=0,
        help="Calls already spent on this track in earlier #10 jobs (enforces prior + max_calls <= 430).",
    )
    ap.add_argument("--allow-above-v3-cap", action="store_true")
    ap.add_argument("--max-hessian-calls", type=int, default=None)
    ap.add_argument("--max-hvp-calls", type=int, default=None)

    # Shared quantum-chemistry settings
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--conv-tol", type=float, default=1.0e-8)
    ap.add_argument("--max-cycle", type=int, default=120)
    ap.add_argument("--cpu-only", action="store_true")

    # Track A (PySCF / GPU4PySCF) settings
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument(
        "--grid-response",
        dest="grid_response",
        action="store_true",
        default=True,
        help="Enable DFT grid response in GPU4PySCF Hessian (default True; required for UKS/RKS < 2 cm^-1).",
    )
    ap.add_argument(
        "--no-grid-response",
        dest="grid_response",
        action="store_false",
        help="Disable DFT grid response in GPU4PySCF Hessian (diagnostic opt-out only).",
    )
    ap.add_argument("--compare-grid-response", action="store_true", help="In hessian stage, test grid_response False & True.")
    ap.add_argument("--density-fit", action="store_true")

    # Track B (GenerativeQC) settings
    ap.add_argument("--gqc-method", type=str, default=None, help="Override RXNRLVR_GQC_METHOD (default wb97m-v).")
    ap.add_argument("--gqc-rks-method", type=str, default=None)
    ap.add_argument("--gqc-uks-method", type=str, default=None)
    ap.add_argument("--basis-representation", type=str, default="spherical")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument(
        "--gqc-second-order-device",
        type=str,
        default=None,
        help="Optional explicit device for GenerativeQC analytic hessian/hvp (e.g. 'cpu' when CUDA AOT Hessian is absent).",
    )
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

    # FD & Hessian stage settings
    ap.add_argument("--fd-delta-bohr", type=float, default=1.0e-3)
    ap.add_argument("--fd-max-components", type=int, default=None)
    ap.add_argument("--check-second-order-fd", action="store_true")
    ap.add_argument("--hess-delta-bohr", type=float, default=2.0e-3)
    ap.add_argument("--run-lanczos-check", action="store_true")
    ap.add_argument("--lanczos-m", type=int, default=14)

    # Cost pilot settings
    ap.add_argument(
        "--dev-npz",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/frozen_v3/dev_hypothesis_radicals.npz"),
    )
    ap.add_argument(
        "--dev-full-npz",
        type=Path,
        default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_blind_test.npz"),
    )
    ap.add_argument("--reaction-ids", type=str, default=None, help="Comma-separated reaction IDs override.")
    ap.add_argument("--n-radicals", type=int, default=3)
    ap.add_argument("--hessian-method", choices=("analytic", "lanczos", "fd", "auto"), default=None)
    ap.add_argument("--seed-modes-npz", type=Path, default=None, help="Optional GFN2 MW seed modes keyed by reaction_id.")
    ap.add_argument("--max-prfo-steps", type=int, default=15)
    ap.add_argument("--connectivity-steps", type=int, default=16)
    ap.add_argument("--trust-bohr-init", type=float, default=0.08)
    ap.add_argument("--recompute-hessian-every", type=int, default=18)
    ap.add_argument("--min-imag-tol-cm1", type=float, default=-35.0)
    ap.add_argument("--ts-nu2-min-cm1", type=float, default=-20.0)
    ap.add_argument("--skip-endpoint-hessians", action="store_true")
    args = ap.parse_args()

    if args.compare_json is not None:
        summary = _compare_reports(args.compare_json[0], args.compare_json[1], args.out_json)
        print(json.dumps(_json_sanitize(summary), indent=2))
        return 0

    if args.track is None:
        ap.error("--track is required unless --compare-json is given.")

    if args.prior_track_calls_spent < 0:
        raise SystemExit(f"--prior-track-calls-spent must be >= 0, got {args.prior_track_calls_spent}")
    if (args.prior_track_calls_spent + args.max_calls) > V3_0_MAX_DFT_CALLS_PER_TRACK and not args.allow_above_v3_cap:
        raise SystemExit(
            f"Refusing prior({args.prior_track_calls_spent}) + --max-calls({args.max_calls}) > "
            f"Issue #10 cap {V3_0_MAX_DFT_CALLS_PER_TRACK} "
            "(pass --allow-above-v3-cap only with explicit authorization)."
        )

    if args.hessian_method is None:
        if args.track == "gpu4pyscf":
            args.hessian_method = "analytic"
        elif args.gqc_second_order_device is not None or args.cpu_only or args.device == "cpu":
            args.hessian_method = "auto"
        else:
            # Prebuilt CUDA wheel lacks AOT Hessian; avoid 6N FD blowing the 430-call cap.
            args.hessian_method = "lanczos"

    if args.out_json is None:
        args.out_json = repo_root / "docs" / "evidence" / f"v3_0_cost_pilot_{args.track}.json"

    cache_dir: Path | None
    if args.no_cache:
        cache_dir = None
    elif args.cache_dir is not None:
        cache_dir = args.cache_dir
    else:
        cache_dir = Path(f"/data/lhshen/rxnrlvr/runs/v3_0_pilot/cache_{args.track}")

    if args.dry_run:
        plan: dict[str, Any] = {
            "dry_run": True,
            "track": args.track,
            "stage": args.stage,
            "max_calls": args.max_calls,
            "hessian_method": args.hessian_method,
            "cache_dir": str(cache_dir) if cache_dir else None,
            "out_json": str(args.out_json),
            "fd_probes": [lbl for lbl, _ in _fd_probe_molecules()],
        }
        try:
            pairs, src = _load_dev_radical_steps(args)
            plan["dev_source"] = src
            plan["selected_radicals"] = [
                {"reaction_id": r.reaction_id, "n_atoms": r.n_atoms, "uhf": r.uhf} for r, _ in pairs
            ]
        except FileNotFoundError as exc:
            plan["dev_source_note"] = str(exc)
        print(json.dumps(_json_sanitize(plan), indent=2))
        return 0

    if args.track == "generativeqc" and (not args.cpu_only) and args.device == "cuda":
        os.environ.setdefault("GENERATIVEQC_CUDA_AUTO_FETCH", "0")
        try:
            ctypes.CDLL("libcudart.so.12")
        except OSError as exc:
            raise SystemExit(
                f"ERROR: libcudart.so.12 could not be loaded ({exc}). "
                "libgenerativeqc.so will SIGSEGV without it. Export "
                "LD_LIBRARY_PATH=/group/software/cuda-12.9.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "
                "and retry."
            ) from exc

    t_start = time.monotonic()
    oracle = _build_track_oracle(args, cache_dir)
    cap_probe: dict[str, Any] | None = None
    if hasattr(oracle, "probe_capabilities"):
        cap_probe = oracle.probe_capabilities(("rks", "uks"))  # type: ignore[attr-defined]
        print(f"=== [Track {args.track} capabilities] {json.dumps(cap_probe)} ===", flush=True)

    stages_out: dict[str, Any] = {}
    if not args.capabilities_only:
        run_list = ["fd", "hessian", "cost_pilot"] if args.stage == "all" else [args.stage]
        for st in run_list:
            print(f"=== [Track {args.track} | Stage {st}] ===", flush=True)
            if st == "fd":
                stages_out["fd"] = _stage_fd(oracle, args)
                if stages_out["fd"].get("capability_aborted", False):
                    print("=== [ABORT] Stopping remaining stages after FD capability error. ===", flush=True)
                    break
            elif st == "hessian":
                stages_out["hessian"] = _stage_hessian(oracle, args)
                if stages_out["hessian"].get("capability_aborted", False):
                    print("=== [ABORT] Stopping remaining stages after Hessian capability error. ===", flush=True)
                    break
            elif st == "cost_pilot":
                stages_out["cost_pilot"] = _stage_cost_pilot(oracle, args)

    accounting = oracle.get_accounting() if hasattr(oracle, "get_accounting") else {}
    accounting["prior_track_calls_spent"] = int(args.prior_track_calls_spent)
    accounting["cumulative_track_calls"] = int(args.prior_track_calls_spent) + int(
        accounting.get("total_calls", 0)
    )
    provenance = oracle.get_provenance() if hasattr(oracle, "get_provenance") else {}
    report = {
        "schema": "rxnrlvr-evidence/v3",
        "issue": "#10 (Gate V3-G0 dual-engine DFT qualification & cost pilot)",
        "track": args.track,
        "stage_requested": "capabilities_only" if args.capabilities_only else args.stage,
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(repo_root),
        "capability_probe": cap_probe,
        "provenance": provenance,
        "accounting": accounting,
        "stages": stages_out,
        "wall_sec": round(time.monotonic() - t_start, 2),
        "cross_fallback_allowed": False,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(_json_sanitize(report), indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [DONE Track {args.track}] calls={accounting.get('total_calls')}/{args.max_calls} "
        f"hess={accounting.get('n_hessian_calls')} hvp={accounting.get('n_hvp_calls')} "
        f"cache_hits={accounting.get('n_cache_hits')} failures={accounting.get('n_failures')} "
        f"wall={report['wall_sec']}s -> {args.out_json} ===",
        flush=True,
    )
    if hasattr(oracle, "close"):
        oracle.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
