"""Clean-room variational P-RFO saddle refinement and conservative microcanonical (NVE) QCT.

All internal coordinates, Hessians, velocities, and time integration operate strictly in
CODATA atomic units (bohr, Hartree, electron mass, atomic time units), converting to
Angstrom / kcal/mol / cm^-1 only at explicit reporting boundaries.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from rxnrlvr.geometry import (
    AMU_TO_ELECTRON_MASS,
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    atomic_masses_au,
    distance_matrix_mae,
    internal_mw_basis,
)
from rxnrlvr.oracles import (
    MoleculeInput,
    OracleBudgetExceededError,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.rlvr.metrics import wilson_ci
from rxnrlvr.thread_env import pin_single_thread_blas, spawn_worker_init

# CODATA 2018 atomic-unit physical constants
FS_TO_AUTIME: float = 41.341373335182114
K_B_EH_PER_K: float = 3.1668115634556076e-6


def project_tr_rot_basis(coords_bohr: np.ndarray, masses_au: np.ndarray) -> np.ndarray:
    """Thin compatibility wrapper delegating to :func:`rxnrlvr.geometry.internal_mw_basis`."""
    return internal_mw_basis(coords_bohr, masses_au)


def zero_com_and_angular_momentum(
    coords_bohr: np.ndarray, vel_au: np.ndarray, masses_au: np.ndarray
) -> np.ndarray:
    """Project out net linear and angular momentum from Cartesian velocities."""
    m_tot = float(np.sum(masses_au))
    com = np.sum(masses_au[:, None] * coords_bohr, axis=0) / m_tot
    r = coords_bohr - com[None, :]
    v = vel_au - np.sum(masses_au[:, None] * vel_au, axis=0, keepdims=True) / m_tot

    ang_mom = np.sum(masses_au[:, None] * np.cross(r, v), axis=0)
    inertia = np.zeros((3, 3), dtype=np.float64)
    for a in range(len(masses_au)):
        ra = r[a]
        inertia += masses_au[a] * (float(np.dot(ra, ra)) * np.eye(3) - np.outer(ra, ra))
    evals, evecs = np.linalg.eigh(inertia)
    inv_i = np.zeros((3, 3), dtype=np.float64)
    tol = 1.0e-12 * max(float(evals[-1]), 1.0)
    for k in range(3):
        if evals[k] > tol:
            inv_i += np.outer(evecs[:, k], evecs[:, k]) / evals[k]
    omega = inv_i @ ang_mom
    v = v - np.cross(omega[None, :], r)
    return v


def compute_exact_hessian_mw(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    eps_bohr: float = 2.0e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Compute full central-difference mass-weighted Hessian and internal normal modes.

    Returns ``(h_mw, evals_int, evecs_mw, freqs_cm1, converged, calls_used)``.
    """
    n = mol.n_atoms
    masses_au = atomic_masses_au(mol.atomic_numbers)
    inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
    pos_b = mol.coords_ang * BOHR_PER_ANGSTROM
    q_int = internal_mw_basis(pos_b, masses_au)
    if q_int.shape[1] == 0:
        return (
            np.zeros((3 * n, 3 * n), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((3 * n, 0), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            True,
            0,
        )

    displaced: list[MoleculeInput] = []
    for ia in range(n):
        for ic in range(3):
            rp = pos_b.copy()
            rm = pos_b.copy()
            rp[ia, ic] += eps_bohr
            rm[ia, ic] -= eps_bohr
            displaced.append(MoleculeInput(mol.atomic_numbers, rp / BOHR_PER_ANGSTROM, mol.charge, mol.uhf))
            displaced.append(MoleculeInput(mol.atomic_numbers, rm / BOHR_PER_ANGSTROM, mol.charge, mol.uhf))

    res = oracle.evaluate_batch(displaced, want_forces=True)
    calls = res.calls_consumed
    if (not bool(np.all(res.converged))) or res.forces_eh_bohr is None:
        return (
            np.zeros((3 * n, 3 * n)),
            np.zeros(0),
            np.zeros((3 * n, 0)),
            np.zeros(0),
            False,
            calls,
        )

    h_cart = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for idx in range(3 * n):
        fp = res.forces_eh_bohr[2 * idx]
        fm = res.forces_eh_bohr[2 * idx + 1]
        if fp is None or fm is None or (not np.all(np.isfinite(fp))) or (not np.all(np.isfinite(fm))):
            return (
                np.zeros((3 * n, 3 * n)),
                np.zeros(0),
                np.zeros((3 * n, 0)),
                np.zeros(0),
                False,
                calls,
            )
        h_cart[:, idx] = -(fp.ravel() - fm.ravel()) / (2.0 * eps_bohr)
    h_cart = 0.5 * (h_cart + h_cart.T)
    if not np.all(np.isfinite(h_cart)):
        return (
            np.zeros((3 * n, 3 * n)),
            np.zeros(0),
            np.zeros((3 * n, 0)),
            np.zeros(0),
            False,
            calls,
        )
    h_mw = h_cart * np.outer(inv_sqrt_m3, inv_sqrt_m3)

    h_int = q_int.T @ h_mw @ q_int
    h_int = 0.5 * (h_int + h_int.T)
    if not np.all(np.isfinite(h_int)):
        return (
            np.zeros((3 * n, 3 * n)),
            np.zeros(0),
            np.zeros((3 * n, 0)),
            np.zeros(0),
            False,
            calls,
        )
    evals, evecs_int = np.linalg.eigh(h_int)
    evecs_mw = q_int @ evecs_int
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * AU_TO_CM1
    return h_mw, evals, evecs_mw, freqs_cm1, True, calls


def bofill_hessian_update(
    h_mw: np.ndarray, step_mw: np.ndarray, delta_g_mw: np.ndarray
) -> np.ndarray:
    """Indefinite-preserving Bofill quasi-Newton Hessian update (MS + PSB blend)."""
    sn2 = float(np.dot(step_mw, step_mw))
    if sn2 < 1.0e-18:
        return h_mw
    y_minus_hs = delta_g_mw - h_mw @ step_mw
    yn2 = float(np.dot(y_minus_hs, y_minus_hs))
    if yn2 < 1.0e-22:
        return h_mw
    s_dot_u = float(np.dot(step_mw, y_minus_hs))
    phi = float(np.clip((s_dot_u * s_dot_u) / max(sn2 * yn2, 1.0e-30), 0.0, 1.0))

    # Murtagh-Sargent (SR1) update
    if abs(s_dot_u) > 1.0e-14 * math.sqrt(sn2 * yn2):
        dh_ms = np.outer(y_minus_hs, y_minus_hs) / s_dot_u
    else:
        dh_ms = np.zeros_like(h_mw)
        phi = 0.0

    # Powell-Symmetric-Broyden (PSB) update
    dh_psb = (
        (np.outer(y_minus_hs, step_mw) + np.outer(step_mw, y_minus_hs)) / sn2
        - (s_dot_u / (sn2 * sn2)) * np.outer(step_mw, step_mw)
    )
    h_new = h_mw + phi * dh_ms + (1.0 - phi) * dh_psb
    return 0.5 * (h_new + h_new.T)


def _prfo_internal_step(
    g_mw: np.ndarray,
    h_mw: np.ndarray,
    q_int: np.ndarray,
    target_mw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one exact Partitioned Rational Function Optimization step in mass-weighted coords."""
    if q_int.shape[1] == 0:
        return np.zeros_like(g_mw), np.zeros_like(g_mw)
    h_int = q_int.T @ h_mw @ q_int
    h_int = 0.5 * (h_int + h_int.T)
    g_int = q_int.T @ g_mw
    evals, evecs_int = np.linalg.eigh(h_int)
    evecs_mw = q_int @ evecs_int
    g_eig = evecs_int.T @ g_int

    if target_mw is not None and float(np.linalg.norm(target_mw)) > 1.0e-8:
        t_unit = target_mw / float(np.linalg.norm(target_mw))
        overlaps = np.abs(evecs_mw.T @ t_unit)
        # Follow mode with strongest overlap if substantial; otherwise lowest curvature mode
        best_ov = int(np.argmax(overlaps))
        k_ts = best_ov if float(overlaps[best_ov]) >= 0.35 else 0
    else:
        k_ts = 0

    new_target = evecs_mw[:, k_ts].copy()
    if target_mw is not None and float(np.dot(new_target, target_mw)) < 0.0:
        new_target = -new_target

    d = len(evals)
    step_eig = np.zeros(d, dtype=np.float64)

    # 1. Maximize along the single transition mode k_ts (exact 1D RFO)
    h_ts = float(evals[k_ts])
    g_ts = float(g_eig[k_ts])
    lam_p = 0.5 * (h_ts + math.sqrt(h_ts * h_ts + 4.0 * g_ts * g_ts))
    denom_p = h_ts - lam_p
    if abs(denom_p) < 1.0e-12:
        denom_p = -1.0e-12
    step_eig[k_ts] = -g_ts / denom_p

    # 2. Minimize along all (d - 1) orthogonal modes via augmented RFO secular matrix
    perp_idxs = [j for j in range(d) if j != k_ts]
    if perp_idxs:
        h_p = evals[perp_idxs]
        g_p = g_eig[perp_idxs]
        m = len(perp_idxs)
        aug = np.zeros((m + 1, m + 1), dtype=np.float64)
        aug[np.arange(m), np.arange(m)] = h_p
        aug[:m, m] = g_p
        aug[m, :m] = g_p
        aug_evals = np.linalg.eigvalsh(aug)
        lam_n = min(float(aug_evals[0]), float(np.min(h_p)) - 1.0e-6, -1.0e-6)
        denom_n = h_p - lam_n
        denom_n = np.where(np.abs(denom_n) < 1.0e-10, 1.0e-10, denom_n)
        step_eig[perp_idxs] = -g_p / denom_n

    step_mw = evecs_mw @ step_eig
    return step_mw, new_target


@dataclass
class PRFOResult:
    """Result of exact internal-subspace P-RFO saddle optimization and Hessian certification."""

    converged: bool
    is_index1_saddle: bool
    coords_ang: np.ndarray
    energy_eh: float
    grad_rms_eh_bohr: float
    grad_max_eh_bohr: float
    nu1_cm1: float
    nu2_cm1: float
    n_imag: int
    freqs_cm1: np.ndarray
    evals_int: np.ndarray
    evecs_mw: np.ndarray
    steps_done: int
    oracle_calls: int
    spin_contamination: float
    # v4 optimizer diagnostics (defaulted at end for backward compatibility)
    budget_exhausted: bool = False
    init_grad_rms_eh_bohr: float = float("nan")
    min_grad_rms_eh_bohr: float = float("nan")
    final_grad_rms_eh_bohr: float = float("nan")
    optimizer: str = "prfo"
    curvature_unconfirmed: bool = False


def prfo_optimize_saddle(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    *,
    target_mode_cart: np.ndarray | None = None,
    max_steps: int = 50,
    grad_rms_tol: float = 5.0e-4,
    grad_max_tol: float = 1.5e-3,
    trust_bohr_init: float = 0.12,
    recompute_hessian_every: int = 20,
    eps_bohr: float = 2.0e-3,
    final_hessian_on_fail: bool = True,
    ts_nu2_min_cm1: float = -20.0,
) -> PRFOResult:
    """Optimize an initial TS guess to an exact Morse index-1 saddle via internal P-RFO + Bofill."""
    n = mol_init.n_atoms
    masses_au = atomic_masses_au(mol_init.atomic_numbers)
    sqrt_m3 = np.repeat(np.sqrt(masses_au), 3)
    inv_sqrt_m3 = 1.0 / sqrt_m3

    pos_b = mol_init.coords_ang.astype(np.float64) * BOHR_PER_ANGSTROM
    e_cur, f_cur, ok0, s2_cur = oracle.evaluate_one(mol_init, want_forces=True)
    calls = 1
    if (not ok0) or f_cur is None or (not np.isfinite(e_cur)) or (not np.all(np.isfinite(f_cur))):
        return PRFOResult(
            converged=False,
            is_index1_saddle=False,
            coords_ang=mol_init.coords_ang.copy(),
            energy_eh=float("nan"),
            grad_rms_eh_bohr=float("inf"),
            grad_max_eh_bohr=float("inf"),
            nu1_cm1=0.0,
            nu2_cm1=0.0,
            n_imag=0,
            freqs_cm1=np.zeros(0),
            evals_int=np.zeros(0),
            evecs_mw=np.zeros((3 * n, 0)),
            steps_done=0,
            oracle_calls=calls,
            spin_contamination=float("nan"),
        )

    init_grad_rms = float(np.sqrt(np.mean(f_cur * f_cur)))
    min_grad_rms_seen = init_grad_rms
    g_cur_mw = -f_cur.ravel() * inv_sqrt_m3
    h_mw, evals, evecs_mw, freqs_cm1, h_ok, h_calls = compute_exact_hessian_mw(
        oracle, mol_init, eps_bohr=eps_bohr
    )
    calls += h_calls
    if not h_ok:
        return PRFOResult(
            converged=False,
            is_index1_saddle=False,
            coords_ang=mol_init.coords_ang.copy(),
            energy_eh=float(e_cur),
            grad_rms_eh_bohr=float(np.sqrt(np.mean(f_cur * f_cur))),
            grad_max_eh_bohr=float(np.max(np.abs(f_cur))),
            nu1_cm1=0.0,
            nu2_cm1=0.0,
            n_imag=0,
            freqs_cm1=np.zeros(0),
            evals_int=np.zeros(0),
            evecs_mw=np.zeros((3 * n, 0)),
            steps_done=0,
            oracle_calls=calls,
            spin_contamination=abs(float(s2_cur - mol_init.exact_s2)) if np.isfinite(s2_cur) else float("nan"),
            init_grad_rms_eh_bohr=init_grad_rms,
            min_grad_rms_eh_bohr=min_grad_rms_seen,
            final_grad_rms_eh_bohr=init_grad_rms,
        )

    target_mw: np.ndarray | None = None
    if target_mode_cart is not None:
        t_mw = np.asarray(target_mode_cart, dtype=np.float64).ravel() * sqrt_m3
        tn = float(np.linalg.norm(t_mw))
        if tn > 1.0e-8:
            target_mw = t_mw / tn

    trust = float(trust_bohr_init)
    steps_done = 0
    opt_conv = False
    for it in range(1, max_steps + 1):
        max_f = float(np.max(np.abs(f_cur)))
        rms_f = float(np.sqrt(np.mean(f_cur * f_cur)))
        if max_f <= grad_max_tol and rms_f <= grad_rms_tol:
            opt_conv = True
            break
        if it > 1 and recompute_hessian_every > 0 and (it % recompute_hessian_every == 0):
            cur_mol = MoleculeInput(mol_init.atomic_numbers, pos_b / BOHR_PER_ANGSTROM, mol_init.charge, mol_init.uhf)
            h_new_ex, _, _, _, ok_ex, c_ex = compute_exact_hessian_mw(oracle, cur_mol, eps_bohr=eps_bohr)
            calls += c_ex
            if ok_ex:
                h_mw = h_new_ex

        q_int = internal_mw_basis(pos_b, masses_au)
        if q_int.shape[1] == 0:
            break
        dx_mw, target_mw = _prfo_internal_step(g_cur_mw, h_mw, q_int, target_mw)
        dx_cart = (dx_mw * inv_sqrt_m3).reshape(n, 3)
        max_atom_step = float(np.max(np.linalg.norm(dx_cart, axis=1)))
        cur_trust = min(trust, 0.15 if max_f > 0.015 else 0.08)
        if max_atom_step > cur_trust:
            scale = cur_trust / max(max_atom_step, 1.0e-12)
            dx_cart *= scale
            dx_mw *= scale

        # Backtrack up to 2 times if SCF fails
        accepted = False
        for _bt in range(3):
            pos_try = pos_b + dx_cart
            mol_try = MoleculeInput(
                mol_init.atomic_numbers, pos_try / BOHR_PER_ANGSTROM, mol_init.charge, mol_init.uhf
            )
            e_new, f_new, ok_new, s2_new = oracle.evaluate_one(mol_try, want_forces=True)
            calls += 1
            if ok_new and f_new is not None and np.isfinite(e_new) and np.all(np.isfinite(f_new)):
                g_new_mw = -f_new.ravel() * inv_sqrt_m3
                h_mw = bofill_hessian_update(h_mw, dx_mw, g_new_mw - g_cur_mw)
                new_rms = float(np.sqrt(np.mean(f_new * f_new)))
                if new_rms < min_grad_rms_seen:
                    min_grad_rms_seen = new_rms
                if new_rms < rms_f * 1.25:
                    trust = min(0.18, trust * 1.1)
                else:
                    trust = max(0.03, trust * 0.65)
                pos_b, e_cur, f_cur, g_cur_mw, s2_cur = pos_try, e_new, f_new, g_new_mw, s2_new
                accepted = True
                steps_done += 1
                break
            dx_cart *= 0.5
            dx_mw *= 0.5
        if not accepted:
            break

    max_f = float(np.max(np.abs(f_cur)))
    rms_f = float(np.sqrt(np.mean(f_cur * f_cur)))
    opt_conv = bool(max_f <= grad_max_tol and rms_f <= grad_rms_tol)

    final_mol = MoleculeInput(mol_init.atomic_numbers, pos_b / BOHR_PER_ANGSTROM, mol_init.charge, mol_init.uhf)
    # Final exact Hessian certification at converged geometry (optional on failure)
    if steps_done > 0 and (opt_conv or bool(final_hessian_on_fail)):
        _, evals, evecs_mw, freqs_cm1, h_ok_fin, h_calls_fin = compute_exact_hessian_mw(
            oracle, final_mol, eps_bohr=eps_bohr
        )
        calls += h_calls_fin
    elif steps_done == 0:
        h_ok_fin = True
    else:
        evals = np.zeros(0)
        evecs_mw = np.zeros((3 * n, 0))
        freqs_cm1 = np.zeros(0)
        h_ok_fin = False
    nu2_min = float(ts_nu2_min_cm1)
    freqs_finite = bool(len(freqs_cm1) > 0 and np.all(np.isfinite(freqs_cm1)))
    if h_ok_fin and freqs_finite and len(freqs_cm1) >= 2:
        nu1 = float(freqs_cm1[0])
        nu2 = float(freqs_cm1[1])
        n_imag = int(np.sum(freqs_cm1 < nu2_min))
        is_idx1 = bool(
            np.isfinite(nu1)
            and np.isfinite(nu2)
            and nu1 < -50.0
            and nu2 > nu2_min
            and n_imag == 1
        )
    elif h_ok_fin and freqs_finite and len(freqs_cm1) == 1:
        nu1 = float(freqs_cm1[0])
        nu2 = float("inf")
        n_imag = int(np.sum(freqs_cm1 < nu2_min))
        is_idx1 = bool(np.isfinite(nu1) and nu1 < -50.0 and n_imag == 1)
    else:
        nu1, nu2, n_imag, is_idx1 = 0.0, 0.0, 0, False

    return PRFOResult(
        converged=opt_conv,
        is_index1_saddle=is_idx1,
        coords_ang=final_mol.coords_ang,
        energy_eh=float(e_cur),
        grad_rms_eh_bohr=rms_f,
        grad_max_eh_bohr=max_f,
        nu1_cm1=nu1,
        nu2_cm1=nu2,
        n_imag=n_imag,
        freqs_cm1=freqs_cm1,
        evals_int=evals,
        evecs_mw=evecs_mw,
        steps_done=steps_done,
        oracle_calls=calls,
        spin_contamination=abs(float(s2_cur - mol_init.exact_s2)) if np.isfinite(s2_cur) else float("nan"),
        init_grad_rms_eh_bohr=init_grad_rms,
        min_grad_rms_eh_bohr=min_grad_rms_seen,
        final_grad_rms_eh_bohr=rms_f,
    )


def relax_minimum_lbfgs(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    *,
    max_steps: int = 60,
    grad_rms_tol: float = 1.0e-3,
    max_step_ang: float = 0.08,
    uphill_tol_eh: float = 1.0e-6,
) -> tuple[MoleculeInput, float, float, int]:
    """Damped BFGS/steepest-descent local minimum relaxation (works cleanly on any QuantumOracle)."""
    pos = mol_init.coords_ang.astype(np.float64).copy()
    e_cur, f_cur, ok, _ = oracle.evaluate_one(mol_init, want_forces=True)
    calls = 1
    if (not ok) or f_cur is None or (not np.isfinite(e_cur)) or (not np.all(np.isfinite(f_cur))):
        return mol_init, float("nan"), float("inf"), calls

    # Simple L-BFGS (m=6) in Angstrom with trust-radius capping and monotone energy check
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    g_cur = -(f_cur * BOHR_PER_ANGSTROM).ravel()  # dE / d(Angstrom)
    for _ in range(max_steps):
        rms_f = float(np.sqrt(np.mean(f_cur * f_cur)))
        if rms_f <= grad_rms_tol:
            break
        q = g_cur.copy()
        alphas: list[float] = []
        for s_k, y_k in zip(reversed(s_hist), reversed(y_hist), strict=True):
            rho = 1.0 / max(float(np.dot(y_k, s_k)), 1.0e-14)
            a = rho * float(np.dot(s_k, q))
            alphas.append(a)
            q = q - a * y_k
        if s_hist:
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = sy / max(yy, 1.0e-14)
        else:
            gamma = 0.35
        r = gamma * q
        for s_k, y_k, a in zip(s_hist, y_hist, reversed(alphas), strict=True):
            rho = 1.0 / max(float(np.dot(y_k, s_k)), 1.0e-14)
            b = rho * float(np.dot(y_k, r))
            r = r + s_k * (a - b)
        step = (-r).reshape(pos.shape)
        if float(np.dot(step.ravel(), g_cur)) >= 0.0:
            step = -0.25 * g_cur.reshape(pos.shape)
        max_atom = float(np.max(np.linalg.norm(step, axis=1)))
        if max_atom > max_step_ang:
            step *= max_step_ang / max(max_atom, 1.0e-12)

        accepted = False
        for _bt in range(4):
            pos_try = pos + step
            e_new, f_new, ok_new, _ = oracle.evaluate_one(
                MoleculeInput(mol_init.atomic_numbers, pos_try, mol_init.charge, mol_init.uhf),
                want_forces=True,
            )
            calls += 1
            if (
                ok_new
                and f_new is not None
                and np.isfinite(e_new)
                and np.all(np.isfinite(f_new))
                and e_new <= e_cur + float(uphill_tol_eh)
            ):
                g_new = -(f_new * BOHR_PER_ANGSTROM).ravel()
                sk = (pos_try - pos).ravel()
                yk = g_new - g_cur
                sy = float(np.dot(sk, yk))
                if np.isfinite(sy) and sy > 1.0e-12 and np.all(np.isfinite(yk)):
                    s_hist.append(sk)
                    y_hist.append(yk)
                    if len(s_hist) > 6:
                        s_hist.pop(0)
                        y_hist.pop(0)
                pos, e_cur, f_cur, g_cur = pos_try, e_new, f_new, g_new
                accepted = True
                break
            step *= 0.4
        if not accepted:
            break

    rms_fin = float(np.sqrt(np.mean(f_cur * f_cur))) if f_cur is not None else float("inf")
    return (
        MoleculeInput(mol_init.atomic_numbers, pos, mol_init.charge, mol_init.uhf),
        float(e_cur),
        rms_fin,
        calls,
    )


def sample_zpe_thermal_phase_space(
    coords_ts_bohr: np.ndarray,
    masses_au: np.ndarray,
    evals_int: np.ndarray,
    evecs_mw: np.ndarray,
    freqs_cm1: np.ndarray,
    rc_sign: float,
    *,
    temperature_k: float = 298.15,
    min_real_freq_cm1: float = 30.0,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample harmonic quantum ZPE + thermal Bose-Einstein occupation at an index-1 TS.

    All real vibrational modes receive ``E_i = 0.5*w_i + w_i / (exp(w_i/kT) - 1)`` with uniform
    random phases; the single imaginary reaction coordinate receives forward thermal kinetic
    energy ``E_rc ~ Exp(k_B T)``; net linear and angular momenta are projected strictly to zero.
    """
    n = int(coords_ts_bohr.shape[0])
    if len(freqs_cm1) == 0 or evecs_mw.ndim != 2 or evecs_mw.shape[1] < len(freqs_cm1):
        raise ValueError(
            f"sample_zpe_thermal_phase_space requires non-empty normal modes matching freqs_cm1 "
            f"(got len(freqs_cm1)={len(freqs_cm1)}, evecs_mw.shape={evecs_mw.shape})."
        )
    if (not np.isfinite(float(freqs_cm1[0]))) or float(freqs_cm1[0]) >= 0.0:
        raise ValueError(
            f"sample_zpe_thermal_phase_space requires an imaginary transition mode at index 0 "
            f"(got freqs_cm1[0]={freqs_cm1[0]!r})."
        )
    inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
    pos = coords_ts_bohr.copy()
    vel = np.zeros_like(coords_ts_bohr)
    kbt = temperature_k * K_B_EH_PER_K

    for m_i in range(1, len(freqs_cm1)):
        if freqs_cm1[m_i] <= min_real_freq_cm1 or evals_int[m_i] <= 0.0:
            continue
        omega_au = math.sqrt(float(evals_int[m_i]))
        x_kt = min(omega_au / max(kbt, 1.0e-12), 500.0)
        n_therm = 1.0 / max(math.exp(x_kt) - 1.0, 1.0e-15)
        e_mode = omega_au * (0.5 + n_therm)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        # Mass-unweighted normal mode vector u_i satisfies u_i^T M u_i = 1
        u_cart = (evecs_mw[:, m_i] * inv_sqrt_m3).reshape(n, 3)
        pos += (math.sqrt(2.0 * e_mode) / omega_au) * math.cos(phase) * u_cart
        vel += math.sqrt(2.0 * e_mode) * math.sin(phase) * u_cart

    # Forward kick along the single imaginary transition vector u_0 (u_0^T M u_0 = 1)
    u0_cart = (rc_sign * evecs_mw[:, 0] * inv_sqrt_m3).reshape(n, 3)
    e_rc = float(rng.exponential(scale=kbt))
    vel += math.sqrt(2.0 * e_rc) * u0_cart

    vel = zero_com_and_angular_momentum(pos, vel, masses_au)
    return pos, vel


@dataclass
class QCTTrajectoryResult:
    traj_id: int
    outcome: str
    steps_taken: int
    time_fs: float
    rms_nve_drift_kcal: float
    max_nve_drift_kcal: float
    scf_failed: bool
    oracle_calls: int
    final_coords_ang: np.ndarray | None = None


def run_single_nve_trajectory(
    oracle: QuantumOracle,
    atomic_numbers: np.ndarray,
    charge: float,
    uhf: int,
    pos0_bohr: np.ndarray,
    vel0_au: np.ndarray,
    classifier: Callable[[np.ndarray], str | None],
    *,
    traj_id: int = 0,
    dt_fs: float = 0.5,
    max_steps: int = 200,
    return_final_coords: bool = False,
) -> QCTTrajectoryResult:
    """Integrate one microcanonical (NVE) velocity-Verlet trajectory until basin capture or timeout."""
    masses_au = atomic_masses_au(atomic_numbers)
    dt_au = dt_fs * FS_TO_AUTIME
    pos = pos0_bohr.astype(np.float64).copy()
    vel = vel0_au.astype(np.float64).copy()

    calls = 0
    try:
        e_pot, f, ok, _ = oracle.evaluate_one(
            MoleculeInput(atomic_numbers, pos / BOHR_PER_ANGSTROM, charge, uhf), want_forces=True
        )
        calls += 1
    except OracleBudgetExceededError:
        return QCTTrajectoryResult(
            traj_id=traj_id,
            outcome="budget_exhausted",
            steps_taken=0,
            time_fs=0.0,
            rms_nve_drift_kcal=float("nan"),
            max_nve_drift_kcal=float("nan"),
            scf_failed=True,
            oracle_calls=calls,
        )
    if (not ok) or f is None or (not np.isfinite(e_pot)) or (not np.all(np.isfinite(f))):
        return QCTTrajectoryResult(
            traj_id=traj_id,
            outcome="scf_fail",
            steps_taken=0,
            time_fs=0.0,
            rms_nve_drift_kcal=float("nan"),
            max_nve_drift_kcal=float("nan"),
            scf_failed=True,
            oracle_calls=calls,
        )

    e_init = float(e_pot) + 0.5 * float(np.sum(masses_au[:, None] * (vel * vel)))
    e_trace: list[float] = [e_init]
    outcome = "timeout"
    steps_done = 0
    scf_failed = False

    for st in range(1, max_steps + 1):
        v_half = vel + 0.5 * dt_au * (f / masses_au[:, None])
        pos = pos + dt_au * v_half
        try:
            e_pot, f, ok, _ = oracle.evaluate_one(
                MoleculeInput(atomic_numbers, pos / BOHR_PER_ANGSTROM, charge, uhf), want_forces=True
            )
            calls += 1
        except OracleBudgetExceededError:
            outcome = "budget_exhausted"
            scf_failed = True
            steps_done = st - 1
            break
        if (not ok) or f is None or (not np.isfinite(e_pot)) or (not np.all(np.isfinite(f))):
            outcome = "scf_fail"
            scf_failed = True
            steps_done = st
            break
        vel = v_half + 0.5 * dt_au * (f / masses_au[:, None])
        e_tot = float(e_pot) + 0.5 * float(np.sum(masses_au[:, None] * (vel * vel)))
        e_trace.append(e_tot)
        steps_done = st

        lbl = classifier(pos / BOHR_PER_ANGSTROM)
        if lbl is not None:
            outcome = lbl
            break

    if len(e_trace) >= 2:
        d_kcal = (np.asarray(e_trace, dtype=np.float64) - e_init) * HARTREE_TO_KCAL_MOL
        rms_drift = float(np.sqrt(np.mean(d_kcal * d_kcal)))
        max_drift = float(np.max(np.abs(d_kcal)))
    else:
        rms_drift = float("nan")
        max_drift = float("nan")
    return QCTTrajectoryResult(
        traj_id=traj_id,
        outcome=outcome,
        steps_taken=steps_done,
        time_fs=steps_done * dt_fs,
        rms_nve_drift_kcal=rms_drift,
        max_nve_drift_kcal=max_drift,
        scf_failed=scf_failed,
        oracle_calls=calls,
        final_coords_ang=(pos / BOHR_PER_ANGSTROM) if return_final_coords else None,
    )


def exact_binomial_pvalue(k_a: int, n_total: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value for ``k_a`` successes out of ``n_total`` trials."""
    if n_total <= 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(k_a, n_total, p=p0, alternative="two-sided").pvalue)
    except Exception:
        return _exact_binomial_pvalue_lgamma(k_a, n_total, p0)


def _exact_binomial_pvalue_lgamma(k_a: int, n_total: int, p0: float = 0.5) -> float:
    """Pure-stdlib log-space exact two-sided binomial p-value (overflow/underflow-safe for large N)."""
    if n_total <= 0:
        return 1.0
    if p0 <= 0.0:
        return 1.0 if k_a == 0 else 0.0
    if p0 >= 1.0:
        return 1.0 if k_a == n_total else 0.0
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    lg_n1 = math.lgamma(n_total + 1)

    def _log_pmf(k: int) -> float:
        return lg_n1 - math.lgamma(k + 1) - math.lgamma(n_total - k + 1) + k * log_p + (n_total - k) * log_q

    lp_obs = _log_pmf(k_a)
    sel_lps = [lp for k in range(n_total + 1) if (lp := _log_pmf(k)) <= lp_obs + 1.0e-12]
    if not sel_lps:
        return 0.0
    max_lp = max(sel_lps)
    log_sum = max_lp + math.log(sum(math.exp(lp - max_lp) for lp in sel_lps))
    return float(min(1.0, math.exp(log_sum)))


# ---------------------------------------------------------------------------
# Multiprocessing worker for parallel conservative NVE QCT ensembles
# ---------------------------------------------------------------------------
_QCT_ORACLE: QuantumOracle | None = None


def _init_qct_worker(oracle_name: str, oracle_kwargs: dict[str, Any]) -> None:
    global _QCT_ORACLE
    prev_close = getattr(_QCT_ORACLE, "close", None)
    if callable(prev_close):
        try:
            prev_close()
        except Exception:
            pass
    pin_single_thread_blas("1", force=True)
    _QCT_ORACLE = build_oracle(oracle_name, **oracle_kwargs)


def _bond_rule_classifier(coords_ang: np.ndarray, rules: list[dict[str, Any]]) -> str | None:
    """Evaluate declarative distance-threshold rules (picklable across spawn workers)."""
    for rule in rules:
        ok = True
        for cond in rule["conditions"]:
            i, j = int(cond["i"]), int(cond["j"])
            dist = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            op = str(cond["op"]).strip()
            thr = float(cond["ang"])
            if op == "<":
                if not (dist < thr):
                    ok = False
                    break
            elif op == "<=":
                if not (dist <= thr):
                    ok = False
                    break
            elif op == ">":
                if not (dist > thr):
                    ok = False
                    break
            elif op == ">=":
                if not (dist >= thr):
                    ok = False
                    break
            else:
                raise ValueError(f"Unsupported bond-rule operator {op!r}; expected '<', '<=', '>', or '>='.")
        if ok:
            return str(rule["label"])
    return None


def _run_qct_worker_task(payload: tuple[Any, ...]) -> QCTTrajectoryResult:
    assert _QCT_ORACLE is not None
    traj_id, z, q, uhf, pos0_b, vel0_au, rules, dt_fs, max_steps = payload
    return run_single_nve_trajectory(
        _QCT_ORACLE,
        z,
        q,
        uhf,
        pos0_b,
        vel0_au,
        lambda x_ang: _bond_rule_classifier(x_ang, rules),
        traj_id=traj_id,
        dt_fs=dt_fs,
        max_steps=max_steps,
        return_final_coords=False,
    )


def _run_qct_graph_trajectory(
    oracle: QuantumOracle,
    traj_id: int,
    z: np.ndarray,
    q: float,
    uhf: int,
    pos0_b: np.ndarray,
    vel0_au: np.ndarray,
    r_key: str,
    dt_fs: float,
    max_steps: int,
    hold_steps: int,
    ts_coords_ang: np.ndarray,
) -> QCTTrajectoryResult:
    """Integrate one NVE trajectory and classify outcome strictly by canonical covalent graph + TS departure."""
    from rxnrlvr.geometry import canonical_graph_key, covalent_adjacency

    masses_au = atomic_masses_au(z)
    dt_au = dt_fs * FS_TO_AUTIME
    pos = pos0_b.astype(np.float64).copy()
    vel = vel0_au.astype(np.float64).copy()
    ts_ref_ang = np.asarray(ts_coords_ang, dtype=np.float64).reshape(-1, 3)

    calls = 0
    try:
        e_pot, f, ok, _ = oracle.evaluate_one(
            MoleculeInput(z, pos / BOHR_PER_ANGSTROM, q, uhf), want_forces=True
        )
        calls += 1
    except OracleBudgetExceededError:
        return QCTTrajectoryResult(
            traj_id=traj_id, outcome="budget_exhausted", steps_taken=0, time_fs=0.0,
            rms_nve_drift_kcal=float("nan"), max_nve_drift_kcal=float("nan"),
            scf_failed=True, oracle_calls=calls,
        )
    if (not ok) or f is None or (not np.isfinite(e_pot)) or (not np.all(np.isfinite(f))):
        return QCTTrajectoryResult(
            traj_id=traj_id, outcome="scf_fail", steps_taken=0, time_fs=0.0,
            rms_nve_drift_kcal=float("nan"), max_nve_drift_kcal=float("nan"),
            scf_failed=True, oracle_calls=calls,
        )

    e_init = float(e_pot) + 0.5 * float(np.sum(masses_au[:, None] * (vel * vel)))
    e_trace: list[float] = [e_init]
    outcome = "timeout"
    steps_done = 0
    scf_failed = False

    # Compute ts_key strictly from the UNPERTURBED TS geometry (never ZPE-displaced pos0_b).
    ts_key, _ = canonical_graph_key(z, covalent_adjacency(z, ts_ref_ang), charge=q, uhf=uhf)
    ballistic_steps = max(1, int(round(15.0 / max(float(dt_fs), 1.0e-6))))
    check_stride = 4
    prev_key = ""
    streak = 0
    last_check_st: int | None = None

    def _is_product_state(k_val: str, x_ang_cur: np.ndarray) -> bool:
        return bool(k_val != ts_key or distance_matrix_mae(x_ang_cur, ts_ref_ang) > 0.25)

    for st in range(1, max_steps + 1):
        v_half = vel + 0.5 * dt_au * (f / masses_au[:, None])
        pos = pos + dt_au * v_half
        try:
            e_pot, f, ok, _ = oracle.evaluate_one(
                MoleculeInput(z, pos / BOHR_PER_ANGSTROM, q, uhf), want_forces=True
            )
            calls += 1
        except OracleBudgetExceededError:
            outcome = "budget_exhausted"
            scf_failed = True
            steps_done = st - 1
            break
        if (not ok) or f is None or (not np.isfinite(e_pot)) or (not np.all(np.isfinite(f))):
            outcome = "scf_fail"
            scf_failed = True
            steps_done = st
            break
        vel = v_half + 0.5 * dt_au * (f / masses_au[:, None])
        e_trace.append(float(e_pot) + 0.5 * float(np.sum(masses_au[:, None] * (vel * vel))))
        steps_done = st

        if st >= ballistic_steps and ((st - ballistic_steps) % check_stride == 0 or st == max_steps):
            x_ang = pos / BOHR_PER_ANGSTROM
            k_now, disp_now = canonical_graph_key(z, covalent_adjacency(z, x_ang), charge=q, uhf=uhf)
            delta_st = check_stride if last_check_st is None else max(1, st - last_check_st)
            last_check_st = st
            if k_now == prev_key:
                streak += delta_st
            else:
                prev_key = k_now
                streak = delta_st
            if streak >= hold_steps:
                if k_now == r_key:
                    outcome = "reactant"
                    break
                if _is_product_state(k_now, x_ang):
                    outcome = f"{k_now[:12]}|{disp_now}"
                    break

    if outcome == "timeout" and (not scf_failed):
        x_fin = pos / BOHR_PER_ANGSTROM
        k_fin, disp_fin = canonical_graph_key(z, covalent_adjacency(z, x_fin), charge=q, uhf=uhf)
        if k_fin == r_key:
            outcome = "reactant"
        elif _is_product_state(k_fin, x_fin):
            outcome = f"{k_fin[:12]}|{disp_fin}"

    if len(e_trace) >= 2:
        d_kcal = (np.asarray(e_trace, dtype=np.float64) - e_init) * HARTREE_TO_KCAL_MOL
        rms_drift = float(np.sqrt(np.mean(d_kcal * d_kcal)))
        max_drift = float(np.max(np.abs(d_kcal)))
    else:
        rms_drift = float("nan")
        max_drift = float("nan")
    return QCTTrajectoryResult(
        traj_id=traj_id,
        outcome=outcome,
        steps_taken=steps_done,
        time_fs=steps_done * dt_fs,
        rms_nve_drift_kcal=rms_drift,
        max_nve_drift_kcal=max_drift,
        scf_failed=scf_failed,
        oracle_calls=calls,
    )


def _run_qct_graph_worker_task(payload: tuple[Any, ...]) -> QCTTrajectoryResult:
    """Integrate one NVE trajectory inside a spawned worker and classify by canonical covalent graph."""
    assert _QCT_ORACLE is not None
    if len(payload) == 11:
        traj_id, z, q, uhf, pos0_b, vel0_au, r_key, dt_fs, max_steps, hold_steps, ts_coords_ang = payload
    elif len(payload) == 10:
        traj_id, z, q, uhf, pos0_b, vel0_au, r_key, dt_fs, max_steps, hold_steps = payload
        ts_coords_ang = np.asarray(pos0_b, dtype=np.float64) / BOHR_PER_ANGSTROM
    else:
        raise ValueError(f"_run_qct_graph_worker_task expects 10 or 11 payload items, got {len(payload)}")
    return _run_qct_graph_trajectory(
        _QCT_ORACLE,
        traj_id,
        z,
        q,
        uhf,
        pos0_b,
        vel0_au,
        r_key,
        dt_fs,
        max_steps,
        hold_steps,
        ts_coords_ang,
    )


def run_nve_qct_graph_ensemble(
    ts_result: PRFOResult,
    atomic_numbers: np.ndarray,
    r_species_key: str,
    charge: float,
    uhf: int,
    *,
    rc_sign: float = 1.0,
    n_trajectories: int = 240,
    dt_fs: float = 0.5,
    max_steps: int = 240,
    hold_steps: int = 24,
    temperature_k: float = 298.15,
    seed: int = 2026,
    oracle: QuantumOracle | None = None,
    oracle_worker_name: str = "tblite_gfn2_xtb",
    oracle_worker_kwargs: dict[str, Any] | None = None,
    n_workers: int = 16,
) -> QCTEnsembleResult:
    """Product-free conservative NVE QCT ensemble classified purely by exact canonical covalent graphs."""
    masses_au = atomic_masses_au(atomic_numbers)
    ts_coords_ang = np.asarray(ts_result.coords_ang, dtype=np.float64)
    coords_ts_b = ts_coords_ang * BOHR_PER_ANGSTROM
    rng = np.random.default_rng(seed)

    inits: list[tuple[int, np.ndarray, np.ndarray]] = []
    for tid in range(n_trajectories):
        p0, v0 = sample_zpe_thermal_phase_space(
            coords_ts_b,
            masses_au,
            ts_result.evals_int,
            ts_result.evecs_mw,
            ts_result.freqs_cm1,
            rc_sign=rc_sign,
            temperature_k=temperature_k,
            rng=rng,
        )
        inits.append((tid, p0, v0))

    if oracle is not None and int(n_workers) <= 1:
        trajs = [
            _run_qct_graph_trajectory(
                oracle,
                tid,
                atomic_numbers,
                charge,
                uhf,
                p0,
                v0,
                r_species_key,
                dt_fs,
                max_steps,
                hold_steps,
                ts_coords_ang,
            )
            for tid, p0, v0 in inits
        ]
    else:
        payloads: list[tuple[Any, ...]] = [
            (tid, atomic_numbers, charge, uhf, p0, v0, r_species_key, dt_fs, max_steps, hold_steps, ts_coords_ang)
            for tid, p0, v0 in inits
        ]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max(1, n_workers),
            mp_context=ctx,
            initializer=spawn_worker_init,
            initargs=(
                "rxnrlvr.qct.dynamics:_init_qct_worker",
                (oracle_worker_name, dict(oracle_worker_kwargs or {})),
                "1",
            ),
        ) as ex:
            trajs = list(ex.map(_run_qct_graph_worker_task, payloads))

    counts = Counter(t.outcome for t in trajs)
    rms_drifts = [
        t.rms_nve_drift_kcal
        for t in trajs
        if (not t.scf_failed) and t.steps_taken > 0 and np.isfinite(t.rms_nve_drift_kcal)
    ]
    max_drifts = [
        t.max_nve_drift_kcal
        for t in trajs
        if (not t.scf_failed) and t.steps_taken > 0 and np.isfinite(t.max_nve_drift_kcal)
    ]
    total_calls = sum(t.oracle_calls for t in trajs)

    prod_items = sorted(
        [(k, v) for k, v in counts.items() if k not in ("reactant", "timeout", "scf_fail", "budget_exhausted")],
        key=lambda kv: -kv[1],
    )
    la, na = prod_items[0] if len(prod_items) >= 1 else ("none_A", 0)
    lb, nb = prod_items[1] if len(prod_items) >= 2 else ("none_B", 0)
    n_top2 = na + nb
    branching: dict[str, Any] = {
        "n_distinct_product_basins": len(prod_items),
        "all_product_basins": dict(prod_items),
        "label_a": la,
        "label_b": lb,
        "count_a": int(na),
        "count_b": int(nb),
        "total_top2_productive": int(n_top2),
        "total_all_productive": int(sum(v for _, v in prod_items)),
        "fraction_a_of_top2": float(na / n_top2) if n_top2 > 0 else None,
        "fraction_a_wilson95": wilson_ci(int(na), int(n_top2)) if n_top2 > 0 else [0.0, 0.0],
        "fraction_b_of_top2": float(nb / n_top2) if n_top2 > 0 else None,
        "fraction_b_wilson95": wilson_ci(int(nb), int(n_top2)) if n_top2 > 0 else [0.0, 0.0],
        "ratio_a_to_b": float(na / nb) if nb > 0 else None,
        "exact_binomial_p_vs_50_50": exact_binomial_pvalue(int(na), int(n_top2), p0=0.5),
    }

    return QCTEnsembleResult(
        n_trajectories=n_trajectories,
        dt_fs=dt_fs,
        temperature_k=temperature_k,
        outcomes=dict(counts),
        median_rms_nve_drift_kcal=float(np.median(rms_drifts)) if rms_drifts else float("nan"),
        max_rms_nve_drift_kcal=float(np.max(rms_drifts)) if rms_drifts else float("nan"),
        median_max_nve_drift_kcal=float(np.median(max_drifts)) if max_drifts else float("nan"),
        recrossing_rate=float(counts.get("reactant", 0) / max(n_trajectories, 1)),
        timeout_rate=float(counts.get("timeout", 0) / max(n_trajectories, 1)),
        scf_fail_rate=float(counts.get("scf_fail", 0) / max(n_trajectories, 1)),
        total_oracle_calls=total_calls,
        branching_stats=branching,
    )


@dataclass
class QCTEnsembleResult:
    n_trajectories: int
    dt_fs: float
    temperature_k: float
    outcomes: dict[str, int]
    median_rms_nve_drift_kcal: float
    max_rms_nve_drift_kcal: float
    median_max_nve_drift_kcal: float
    recrossing_rate: float
    timeout_rate: float
    scf_fail_rate: float
    total_oracle_calls: int
    branching_stats: dict[str, Any] = field(default_factory=dict)


def run_nve_qct_ensemble(
    ts_result: PRFOResult,
    atomic_numbers: np.ndarray,
    charge: float,
    uhf: int,
    *,
    rc_sign: float = 1.0,
    rules: list[dict[str, Any]],
    product_labels: tuple[str, str],
    reactant_label: str = "reactant",
    n_trajectories: int = 200,
    dt_fs: float = 0.5,
    max_steps: int = 200,
    temperature_k: float = 298.15,
    seed: int = 2026,
    oracle: QuantumOracle | None = None,
    oracle_worker_name: str | None = None,
    oracle_worker_kwargs: dict[str, Any] | None = None,
    n_workers: int = 1,
) -> QCTEnsembleResult:
    """Run an ensemble of conservative ZPE+thermal NVE QCT trajectories from a P-RFO saddle."""
    masses_au = atomic_masses_au(atomic_numbers)
    coords_ts_b = ts_result.coords_ang * BOHR_PER_ANGSTROM
    rng = np.random.default_rng(seed)

    inits: list[tuple[int, np.ndarray, np.ndarray]] = []
    for tid in range(n_trajectories):
        p0, v0 = sample_zpe_thermal_phase_space(
            coords_ts_b,
            masses_au,
            ts_result.evals_int,
            ts_result.evecs_mw,
            ts_result.freqs_cm1,
            rc_sign=rc_sign,
            temperature_k=temperature_k,
            rng=rng,
        )
        inits.append((tid, p0, v0))

    if n_workers > 1 and oracle_worker_name:
        payloads = [
            (tid, atomic_numbers, charge, uhf, p0, v0, rules, dt_fs, max_steps)
            for tid, p0, v0 in inits
        ]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=spawn_worker_init,
            initargs=(
                "rxnrlvr.qct.dynamics:_init_qct_worker",
                (oracle_worker_name, dict(oracle_worker_kwargs or {})),
                "1",
            ),
        ) as ex:
            trajs = list(ex.map(_run_qct_worker_task, payloads))
    else:
        assert oracle is not None, "Must supply oracle when n_workers == 1"
        trajs = [
            run_single_nve_trajectory(
                oracle,
                atomic_numbers,
                charge,
                uhf,
                p0,
                v0,
                lambda x_ang: _bond_rule_classifier(x_ang, rules),
                traj_id=tid,
                dt_fs=dt_fs,
                max_steps=max_steps,
            )
            for tid, p0, v0 in inits
        ]

    counts = Counter(t.outcome for t in trajs)
    rms_drifts = [
        t.rms_nve_drift_kcal
        for t in trajs
        if (not t.scf_failed) and t.steps_taken > 0 and np.isfinite(t.rms_nve_drift_kcal)
    ]
    max_drifts = [
        t.max_nve_drift_kcal
        for t in trajs
        if (not t.scf_failed) and t.steps_taken > 0 and np.isfinite(t.max_nve_drift_kcal)
    ]
    total_calls = sum(t.oracle_calls for t in trajs)

    la, lb = product_labels
    na = int(counts.get(la, 0))
    nb = int(counts.get(lb, 0))
    n_prod = na + nb
    branching: dict[str, Any] = {
        "label_a": la,
        "label_b": lb,
        "count_a": na,
        "count_b": nb,
        "total_productive": n_prod,
        "fraction_a": float(na / n_prod) if n_prod > 0 else None,
        "fraction_a_wilson95": wilson_ci(na, n_prod) if n_prod > 0 else [0.0, 0.0],
        "fraction_b": float(nb / n_prod) if n_prod > 0 else None,
        "fraction_b_wilson95": wilson_ci(nb, n_prod) if n_prod > 0 else [0.0, 0.0],
        "ratio_a_to_b": float(na / nb) if nb > 0 else None,
        "exact_binomial_p_vs_50_50": exact_binomial_pvalue(na, n_prod, p0=0.5),
    }

    return QCTEnsembleResult(
        n_trajectories=n_trajectories,
        dt_fs=dt_fs,
        temperature_k=temperature_k,
        outcomes=dict(counts),
        median_rms_nve_drift_kcal=float(np.median(rms_drifts)) if rms_drifts else float("nan"),
        max_rms_nve_drift_kcal=float(np.max(rms_drifts)) if rms_drifts else float("nan"),
        median_max_nve_drift_kcal=float(np.median(max_drifts)) if max_drifts else float("nan"),
        recrossing_rate=float(counts.get(reactant_label, 0) / max(n_trajectories, 1)),
        timeout_rate=float(counts.get("timeout", 0) / max(n_trajectories, 1)),
        scf_fail_rate=float(counts.get("scf_fail", 0) / max(n_trajectories, 1)),
        total_oracle_calls=total_calls,
        branching_stats=branching,
    )
