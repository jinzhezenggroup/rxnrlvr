"""BE-seeded matrix-free Morse index-1 verifier, GAD search, and conformation-invariant bidirectional_endpoint_connectivity."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

import rxnrlvr.geometry as _geometry_mod
from rxnrlvr.geometry import (
    ANGSTROM_PER_BOHR,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    approximate_be_from_graph,
    atomic_masses_au,
    be_change_reaction_seed,
    bond_graph_f1,
    canonical_channel_key,
    canonicalize_mode_sign,
    cart_mode_to_mw,
    covalent_adjacency,
    distance_matrix_mae,
    graph_is_same_topology,
    internal_mw_basis,
    min_interatomic_distance,
    mw_mode_to_cart,
    signed_eigenvalues_to_cm1,
)
from rxnrlvr.oracles import MoleculeInput, QuantumOracle


@dataclass(frozen=True)
class RewardConfig:
    """Hyperparameters for smooth, anti-mode-collapse single-ended & double-ended RLVR rewards."""

    grad_scale_eh_bohr: float = 0.025
    imag_min_cm1: float = 50.0
    imag_scale_cm1: float = 40.0
    second_mode_tol_cm1: float = 35.0
    second_mode_scale_cm1: float = 30.0
    min_dist_cutoff_ang: float = 0.65
    max_barrier_kcal: float = 150.0
    min_barrier_kcal: float = -2.0
    w_grad: float = 0.25
    w_spec: float = 0.35
    w_irc: float = 0.25
    w_barrier: float = 0.15
    w_extra_imag_penalty: float = 0.12
    w_spin_penalty: float = 0.25
    both_r_penalty: float = 0.35
    index1_bonus: float = 0.25
    irc_bonus: float = 0.30
    novelty_bonus: float = 0.15


@dataclass
class VerificationResult:
    """Complete physical audit, topology classification, and RLVR reward for one candidate TS."""

    status: str                           # clash | scf_fail | non_index1 | index1_both_R | index1_no_R | non_stationary | verified_one_R | verified_double | budget_exhausted
    converged: bool
    energy_eh: float
    barrier_fwd_kcal: float
    barrier_rev_kcal: float
    grad_rms_eh_bohr: float
    grad_max_eh_bohr: float
    min_dist_ang: float
    nu1_cm1: float
    nu2_cm1: float
    n_imag: int
    is_index1_saddle: bool
    v1_cart_unit: np.ndarray | None       # Eckart Cartesian unit mode M^(-1/2) u_mw / ||...||
    irc_label: str                        # one_R | both_R | no_R | double_ok | double_fail | not_run
    irc_connected: bool
    irc_score: float
    channel_key: str | None
    channel_display: str | None
    x_p_irc_ang: np.ndarray | None
    b_p_irc: np.ndarray | None
    spin_contamination: float
    reward: float
    reward_components: dict[str, float] = field(default_factory=dict)
    n_oracle_evals: int = 0
    v1_mw_unit: np.ndarray | None = None  # Canonical mass-weighted unit [v-] in RP^(3N-7)
    # v4 stationary-point & curvature-provenance diagnostics (defaulted at end for backward compatibility)
    ts_grad_rms_eh_bohr: float | None = None
    ts_grad_max_eh_bohr: float | None = None
    stationary_ok: bool = False
    hessian_method: str = ""
    curvature_confirmed: bool = False

    def __post_init__(self) -> None:
        if self.ts_grad_rms_eh_bohr is None:
            self.ts_grad_rms_eh_bohr = float(self.grad_rms_eh_bohr)
        if self.ts_grad_max_eh_bohr is None:
            self.ts_grad_max_eh_bohr = float(self.grad_max_eh_bohr)


def cap_terminal_reward(
    reward: float,
    *,
    status: str,
    converged: bool = False,
    is_index1_saddle: bool = False,
    irc_label: str = "not_run",
    irc_connected: bool = False,
    s2_valid: bool = True,
    allow_verified_double: bool = False,
    invalid_reward: float = -0.8,
) -> float:
    """Fail-closed terminal reward gate: strictly ``<= 0.0`` for all non-verified outcomes.

    Single-ended verification permits positive rewards only when ``status == "verified_one_R"``,
    ``converged``, ``is_index1_saddle``, ``irc_label == "one_R"``, ``irc_connected``, and
    ``s2_valid`` are all satisfied and ``reward`` is finite. Double-ended verification may set
    ``allow_verified_double=True`` to permit positive rewards only for ``"verified_double"``.
    """
    val = float(reward)
    if not np.isfinite(val):
        return float(min(0.0, invalid_reward))
    if status == "budget_exhausted":
        return float(min(0.0, val))
    if not s2_valid:
        return float(min(0.0, invalid_reward))
    if (
        status == "verified_one_R"
        and converged
        and is_index1_saddle
        and irc_label == "one_R"
        and irc_connected
    ):
        return val
    if (
        allow_verified_double
        and status == "verified_double"
        and converged
        and is_index1_saddle
        and irc_connected
    ):
        return val
    return float(min(0.0, val))


def budget_exhausted_result(*, n_oracle_evals: int = 0) -> VerificationResult:
    """Construct an unmerged ``budget_exhausted`` record with terminal reward ``0.0`` (``<= 0``)."""
    return VerificationResult(
        status="budget_exhausted",
        converged=False,
        energy_eh=float("nan"),
        barrier_fwd_kcal=float("nan"),
        barrier_rev_kcal=float("nan"),
        grad_rms_eh_bohr=float("inf"),
        grad_max_eh_bohr=float("inf"),
        min_dist_ang=float("nan"),
        nu1_cm1=0.0,
        nu2_cm1=0.0,
        n_imag=0,
        is_index1_saddle=False,
        v1_cart_unit=None,
        irc_label="not_run",
        irc_connected=False,
        irc_score=0.0,
        channel_key=None,
        channel_display=None,
        x_p_irc_ang=None,
        b_p_irc=None,
        spin_contamination=float("nan"),
        reward=0.0,
        reward_components={"budget_exhausted": 0.0},
        n_oracle_evals=int(n_oracle_evals),
        v1_mw_unit=None,
    )


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = np.exp(-min(x, 60.0))
        return float(1.0 / (1.0 + z))
    z = np.exp(max(x, -60.0))
    return float(z / (1.0 + z))


def _fd_hvp_mw(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    q_int: np.ndarray,
    vec_int: np.ndarray,
    inv_sqrt_m_3: np.ndarray,
    *,
    delta_bohr: float = 2.0e-3,
) -> tuple[np.ndarray, bool, int]:
    """Central-difference mass-weighted HVP ``Q^T H_mw Q vec_int`` via one 2-mol batch."""
    v_mw = q_int @ vec_int
    step_bohr = (v_mw * inv_sqrt_m_3).reshape(mol.n_atoms, 3)
    cart_norm = float(np.linalg.norm(step_bohr))
    if cart_norm < 1.0e-14:
        return np.zeros_like(vec_int), False, 0
    scale = delta_bohr / cart_norm
    step_ang = (step_bohr * scale) * ANGSTROM_PER_BOHR

    mol_p = MoleculeInput(mol.atomic_numbers, mol.coords_ang + step_ang, mol.charge, mol.uhf)
    mol_m = MoleculeInput(mol.atomic_numbers, mol.coords_ang - step_ang, mol.charge, mol.uhf)
    res = oracle.evaluate_batch([mol_p, mol_m], want_forces=True)
    if (not bool(res.converged[0])) or (not bool(res.converged[1])) or res.forces_eh_bohr is None:
        return np.zeros_like(vec_int), False, 2
    fp = res.forces_eh_bohr[0]
    fm = res.forces_eh_bohr[1]
    if fp is None or fm is None or (not np.all(np.isfinite(fp))) or (not np.all(np.isfinite(fm))):
        return np.zeros_like(vec_int), False, 2
    h_step_cart = -(fp.ravel() - fm.ravel()) / (2.0 * scale)
    hv_mw = h_step_cart * inv_sqrt_m_3
    if not np.all(np.isfinite(hv_mw)):
        return np.zeros_like(vec_int), False, 2
    out_int = q_int.T @ hv_mw
    if not np.all(np.isfinite(out_int)):
        return np.zeros_like(vec_int), False, 2
    return out_int, True, 2


def matrix_free_lowest_modes(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    seed_cart_dir: np.ndarray | None = None,
    seed_mode_mw: np.ndarray | None = None,
    n_lanczos: int = 6,
    delta_bohr: float = 2.0e-3,
) -> tuple[np.ndarray, np.ndarray | None, bool, int]:
    """Full-reorthogonalized matrix-free Lanczos in the ``(3N-6)`` internal MW subspace.

    Pass either ``seed_cart_dir`` (Cartesian displacement, mapped via ``M^(+1/2)``) or
    ``seed_mode_mw`` (already in mass-weighted coordinates, projected directly), not both.
    Returns ``(freqs_cm1, v1_cart_unit, converged, n_evals)`` where ``v1_cart_unit`` is the
    sign-canonicalized Eckart Cartesian unit displacement ``M^(-1/2) u_mw / ||...||``.
    """
    if seed_cart_dir is not None and seed_mode_mw is not None:
        raise ValueError("Pass at most one of seed_cart_dir and seed_mode_mw")
    masses = atomic_masses_au(mol.atomic_numbers)
    sqrt_m_3 = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m_3 = 1.0 / sqrt_m_3
    coords_bohr = np.asarray(mol.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM
    q_int = internal_mw_basis(coords_bohr, masses)
    d_int = q_int.shape[1]
    if d_int == 0:
        return np.zeros(0, dtype=np.float64), None, True, 0

    m_steps = min(int(n_lanczos), d_int)
    v0: np.ndarray | None = None
    if seed_mode_mw is not None:
        seed_mw = np.asarray(seed_mode_mw, dtype=np.float64).reshape(3 * mol.n_atoms)
        if np.all(np.isfinite(seed_mw)):
            v0 = q_int.T @ seed_mw
    elif seed_cart_dir is not None:
        seed_cart = np.asarray(seed_cart_dir, dtype=np.float64).ravel()
        if np.all(np.isfinite(seed_cart)):
            seed_mw = seed_cart * sqrt_m_3
            if np.all(np.isfinite(seed_mw)):
                v0 = q_int.T @ seed_mw
    else:
        rng = np.random.default_rng(42 + mol.n_atoms)
        v0 = rng.standard_normal(d_int)
    v0_norm = float(np.linalg.norm(v0)) if v0 is not None else float("nan")
    if v0 is None or (not np.isfinite(v0_norm)) or v0_norm < 1.0e-12:
        v0 = np.zeros(d_int, dtype=np.float64)
        v0[0] = 1.0
    else:
        v0 = v0 / v0_norm

    basis: list[np.ndarray] = [v0]
    h_vecs: list[np.ndarray] = []
    n_evals = 0
    truncated = False

    for k in range(m_steps):
        w, ok, n_ev = _fd_hvp_mw(oracle, mol, q_int, basis[k], inv_sqrt_m_3, delta_bohr=delta_bohr)
        n_evals += n_ev
        if not ok:
            truncated = True
            if not h_vecs:
                return np.zeros(0, dtype=np.float64), None, False, n_evals
            break
        h_vecs.append(w)

        if k + 1 < m_steps:
            r = w.copy()
            for _ in range(2):
                for bj in basis:
                    r = r - float(np.dot(bj, r)) * bj
            r_norm = float(np.linalg.norm(r))
            if r_norm < 1.0e-10:
                found = False
                for probe_i in range(d_int):
                    cand = np.zeros(d_int, dtype=np.float64)
                    cand[probe_i] = 1.0
                    for bj in basis:
                        cand = cand - float(np.dot(bj, cand)) * bj
                    cn = float(np.linalg.norm(cand))
                    if cn > 1.0e-6:
                        basis.append(cand / cn)
                        found = True
                        break
                if not found:
                    break
            else:
                basis.append(r / r_norm)

    k_eff = len(h_vecs)
    q_mat = np.column_stack(basis[:k_eff])
    hq_mat = np.column_stack(h_vecs)
    t_mat = q_mat.T @ hq_mat
    t_mat = 0.5 * (t_mat + t_mat.T)
    evals, evecs = np.linalg.eigh(t_mat)
    freqs_cm1 = signed_eigenvalues_to_cm1(evals)

    v1_int = q_mat @ evecs[:, 0]
    v1_mw_raw = (q_int @ v1_int).reshape(mol.n_atoms, 3)
    v1_mw_norm = float(np.linalg.norm(v1_mw_raw))
    if v1_mw_norm > 1.0e-14:
        v1_mw_canon = canonicalize_mode_sign(v1_mw_raw / v1_mw_norm)
        v1_cart = (v1_mw_canon.ravel() * inv_sqrt_m_3).reshape(mol.n_atoms, 3)
        v1_norm = float(np.linalg.norm(v1_cart))
        v1_unit = v1_cart / v1_norm if v1_norm > 1.0e-14 else None
    else:
        v1_unit = None
    return freqs_cm1, v1_unit, (not truncated), n_evals


def exact_numerical_hessian_modes(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    delta_bohr: float = 2.0e-3,
) -> tuple[np.ndarray, np.ndarray | None, bool, int]:
    """Exact full central-difference internal Hessian modes in one batched oracle call."""
    n_at = mol.n_atoms
    n_dof = 3 * n_at
    masses = atomic_masses_au(mol.atomic_numbers)
    inv_sqrt_m_3 = 1.0 / np.repeat(np.sqrt(masses), 3)
    coords_bohr = np.asarray(mol.coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM
    q_int = internal_mw_basis(coords_bohr, masses)
    if q_int.shape[1] == 0:
        return np.zeros(0, dtype=np.float64), None, True, 0

    delta_ang = delta_bohr * ANGSTROM_PER_BOHR
    displaced: list[MoleculeInput] = []
    for ia in range(n_at):
        for ic in range(3):
            rp = mol.coords_ang.copy()
            rm = mol.coords_ang.copy()
            rp[ia, ic] += delta_ang
            rm[ia, ic] -= delta_ang
            displaced.append(MoleculeInput(mol.atomic_numbers, rp, mol.charge, mol.uhf))
            displaced.append(MoleculeInput(mol.atomic_numbers, rm, mol.charge, mol.uhf))

    res = oracle.evaluate_batch(displaced, want_forces=True)
    if (not bool(np.all(res.converged))) or res.forces_eh_bohr is None:
        return np.zeros(0, dtype=np.float64), None, False, len(displaced)

    h_cart = np.zeros((n_dof, n_dof), dtype=np.float64)
    for col in range(n_dof):
        fp_raw = res.forces_eh_bohr[2 * col]
        fm_raw = res.forces_eh_bohr[2 * col + 1]
        if fp_raw is None or fm_raw is None or (not np.all(np.isfinite(fp_raw))) or (not np.all(np.isfinite(fm_raw))):
            return np.zeros(0, dtype=np.float64), None, False, len(displaced)
        fp = fp_raw.ravel()
        fm = fm_raw.ravel()
        h_cart[:, col] = -(fp - fm) / (2.0 * delta_bohr)
    h_cart = 0.5 * (h_cart + h_cart.T)
    if not np.all(np.isfinite(h_cart)):
        return np.zeros(0, dtype=np.float64), None, False, len(displaced)
    h_mw = h_cart * np.outer(inv_sqrt_m_3, inv_sqrt_m_3)
    h_int = q_int.T @ h_mw @ q_int
    h_int = 0.5 * (h_int + h_int.T)
    if not np.all(np.isfinite(h_int)):
        return np.zeros(0, dtype=np.float64), None, False, len(displaced)

    evals, evecs = np.linalg.eigh(h_int)
    freqs_cm1 = signed_eigenvalues_to_cm1(evals)
    v1_mw_raw = (q_int @ evecs[:, 0]).reshape(n_at, 3)
    v1_mw_norm = float(np.linalg.norm(v1_mw_raw))
    if v1_mw_norm > 1.0e-14:
        v1_mw_canon = canonicalize_mode_sign(v1_mw_raw / v1_mw_norm)
        v1_cart = (v1_mw_canon.ravel() * inv_sqrt_m_3).reshape(n_at, 3)
        v1_norm = float(np.linalg.norm(v1_cart))
        v1_unit = v1_cart / v1_norm if v1_norm > 1.0e-14 else None
    else:
        v1_unit = None
    return freqs_cm1, v1_unit, True, len(displaced)


def gentlest_ascent_search(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    *,
    seed_cart_dir: np.ndarray | None = None,
    seed_mode_mw: np.ndarray | None = None,
    n_steps: int = 16,
    step_scale_bohr: float = 0.35,
    max_step_ang: float = 0.06,
    mode_step: float = 0.45,
    delta_bohr: float = 2.0e-3,
    grad_tol_eh_bohr: float = 1.0e-3,
    prefer_negative_curvature: bool = True,
) -> tuple[MoleculeInput, np.ndarray | None, int]:
    """Short Cartesian Gentlest-Ascent Dynamics (GAD) local saddle search (3-mol batch/step).

    Operates in the unweighted ``(3N-6)`` internal Cartesian subspace (exact Sylvester inertia
    parity with mass-weighted Hessian) with scale-invariant Rayleigh mode tracking and adaptive
    step damping so stiff harmonic modes never overshoot.

    When ``seed_mode_mw`` (canonical mass-weighted ``[v-]``) is provided, it is converted into
    the unweighted Cartesian internal subspace via :func:`mw_mode_to_cart` (``M^(-1/2)`` +
    unweighted TR projection). Note that the returned ``v1_unit`` lies in the **unweighted
    Cartesian** internal subspace; callers passing it to mass-weighted P-RFO/Lanczos or
    comparing against ``VerificationResult.v1_mw_unit`` must apply :func:`cart_mode_to_mw`.
    """
    if seed_cart_dir is not None and seed_mode_mw is not None:
        raise ValueError("Pass at most one of seed_cart_dir and seed_mode_mw")
    n_at = mol_init.n_atoms
    unit_masses = np.ones(n_at, dtype=np.float64)
    coords_ang = np.asarray(mol_init.coords_ang, dtype=np.float64).copy()

    q_int = internal_mw_basis(coords_ang * BOHR_PER_ANGSTROM, unit_masses)
    if q_int.shape[1] == 0:
        return mol_init, None, 0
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
    best_neg_coords: np.ndarray | None = None
    best_neg_v: np.ndarray | None = None
    best_neg_grad = float("inf")
    prev_grad = float("inf")
    cur_step_scale = float(step_scale_bohr)

    for _ in range(int(n_steps)):
        q_int = internal_mw_basis(coords_ang * BOHR_PER_ANGSTROM, unit_masses)
        v = q_int @ (q_int.T @ v)
        vn = float(np.linalg.norm(v))
        if vn < 1.0e-12:
            break
        v /= vn

        dv_ang = (v.reshape(n_at, 3) * delta_bohr) * ANGSTROM_PER_BOHR
        m0 = MoleculeInput(mol_init.atomic_numbers, coords_ang, mol_init.charge, mol_init.uhf)
        mp = MoleculeInput(mol_init.atomic_numbers, coords_ang + dv_ang, mol_init.charge, mol_init.uhf)
        mm = MoleculeInput(mol_init.atomic_numbers, coords_ang - dv_ang, mol_init.charge, mol_init.uhf)
        res = oracle.evaluate_batch([m0, mp, mm], want_forces=True)
        n_evals += 3
        if (not bool(np.all(res.converged))) or res.forces_eh_bohr is None:
            break

        f0 = res.forces_eh_bohr[0]
        fp = res.forces_eh_bohr[1]
        fm = res.forces_eh_bohr[2]
        if (
            (not np.all(np.isfinite(f0)))
            or (not np.all(np.isfinite(fp)))
            or (not np.all(np.isfinite(fm)))
        ):
            break
        g_rms = float(np.sqrt(np.mean(f0 * f0)))

        # Evaluate Rayleigh quotient at (coords_ang, v) before snapshotting or early exit
        hv_raw = -(fp.ravel() - fm.ravel()) / (2.0 * delta_bohr)
        hv = q_int @ (q_int.T @ hv_raw)
        rayleigh = float(np.dot(v, hv))

        if np.isfinite(g_rms) and g_rms < best_grad:
            best_grad = g_rms
            best_coords = coords_ang.copy()
            best_v = v.copy()
        if np.isfinite(g_rms) and np.isfinite(rayleigh) and rayleigh < 0.0 and g_rms < best_neg_grad:
            best_neg_grad = g_rms
            best_neg_coords = coords_ang.copy()
            best_neg_v = v.copy()

        mode_grad = hv - rayleigh * v
        mg_norm = float(np.linalg.norm(mode_grad))
        if g_rms < grad_tol_eh_bohr:
            if (not prefer_negative_curvature) or (np.isfinite(rayleigh) and rayleigh < 0.0) or mg_norm <= 1.0e-10:
                break
        if np.isfinite(prev_grad):
            if g_rms > prev_grad * 1.02:
                cur_step_scale = max(cur_step_scale * 0.5, 0.04)
            elif g_rms < prev_grad * 0.98:
                cur_step_scale = min(cur_step_scale * 1.15, 0.90)
        prev_grad = g_rms

        # Scale-invariant projected Rayleigh quotient gradient descent for lowest Cartesian mode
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
        if min_interatomic_distance(cand) < 0.55:
            cur_step_scale *= 0.5
            continue
        coords_ang = cand

    if prefer_negative_curvature and best_neg_coords is not None and best_neg_v is not None:
        ret_coords = best_neg_coords
        ret_v = best_neg_v
    else:
        ret_coords = best_coords
        ret_v = best_v
    v1_cart = ret_v.reshape(n_at, 3)
    v1_norm = float(np.linalg.norm(v1_cart))
    v1_unit = v1_cart / v1_norm if v1_norm > 1.0e-14 else None
    return MoleculeInput(mol_init.atomic_numbers, ret_coords, mol_init.charge, mol_init.uhf), v1_unit, n_evals


def _compute_product_be(
    z: np.ndarray,
    coords_ang: np.ndarray,
    adj: np.ndarray,
    *,
    charge: float,
    uhf: int,
) -> np.ndarray:
    """Compute product BE matrix via ``compute_kekule_be_matrix`` when available, else graph fallback."""
    fn = getattr(_geometry_mod, "compute_kekule_be_matrix", None)
    q_f = float(charge)
    if callable(fn) and abs(q_f - round(q_f)) < 1.0e-6:
        be_res = fn(z, coords_ang=coords_ang, adj=adj, charge=int(round(q_f)), uhf=int(uhf))
        be_mat = be_res[0] if isinstance(be_res, tuple) else be_res
        return np.asarray(be_mat, dtype=np.float32)
    return approximate_be_from_graph(z, adj, charge=charge, uhf=uhf).astype(np.float32)


def _run_bidirectional_descent(
    oracle: QuantumOracle,
    mol_ts: MoleculeInput,
    v1_cart_unit: np.ndarray,
    *,
    init_disp_ang: float = 0.14,
    n_steps: int = 20,
    step_size_ang: float = 0.06,
    grad_tol_eh_bohr: float = 5.0e-3,
    lbfgs_finish_steps: int = 0,
    lbfgs_grad_tol_eh_bohr: float | None = None,
    return_branch_failed: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, float, float, int]
    | tuple[np.ndarray, np.ndarray, float, float, int, bool, bool]
):
    d_unit = np.asarray(v1_cart_unit, dtype=np.float64).reshape(mol_ts.n_atoms, 3)
    d_norm = float(np.linalg.norm(d_unit)) if np.all(np.isfinite(d_unit)) else float("nan")
    if (not np.isfinite(d_norm)) or d_norm < 1.0e-12:
        if return_branch_failed:
            return mol_ts.coords_ang.copy(), mol_ts.coords_ang.copy(), float("nan"), float("nan"), 0, True, True
        return mol_ts.coords_ang.copy(), mol_ts.coords_ang.copy(), float("nan"), float("nan"), 0
    d_unit = d_unit / d_norm

    branch_coords = [
        mol_ts.coords_ang + init_disp_ang * d_unit,
        mol_ts.coords_ang - init_disp_ang * d_unit,
    ]
    branch_e = [float("nan"), float("nan")]
    active = [True, True]
    branch_failed = [False, False]
    for b_idx in (0, 1):
        if (not np.all(np.isfinite(branch_coords[b_idx]))) or min_interatomic_distance(branch_coords[b_idx]) < 0.50:
            active[b_idx] = False
            branch_failed[b_idx] = True
            branch_e[b_idx] = float("nan")
    n_evals = 0

    for step_idx in range(int(n_steps)):
        active_idxs = [i for i in (0, 1) if active[i]]
        if not active_idxs:
            break
        batch_mols = [
            MoleculeInput(mol_ts.atomic_numbers, branch_coords[i], mol_ts.charge, mol_ts.uhf)
            for i in active_idxs
        ]
        res = oracle.evaluate_batch(batch_mols, want_forces=True)
        n_evals += len(active_idxs)
        if res.forces_eh_bohr is None:
            for b_idx in active_idxs:
                active[b_idx] = False
                branch_failed[b_idx] = True
                branch_e[b_idx] = float("nan")
            break
        for slot, b_idx in enumerate(active_idxs):
            if not bool(res.converged[slot]):
                active[b_idx] = False
                branch_failed[b_idx] = True
                branch_e[b_idx] = float("nan")
                continue
            e_slot = float(res.energies_eh[slot])
            f = res.forces_eh_bohr[slot]
            if (not np.isfinite(e_slot)) or f is None or (not np.all(np.isfinite(f))):
                active[b_idx] = False
                branch_failed[b_idx] = True
                branch_e[b_idx] = float("nan")
                continue
            branch_e[b_idx] = e_slot
            f_rms = float(np.sqrt(np.mean(f * f)))
            if f_rms < grad_tol_eh_bohr:
                active[b_idx] = False
                continue
            if step_idx + 1 >= int(n_steps) and int(lbfgs_finish_steps) <= 0:
                # Keep branch_coords synchronized with the last evaluated branch_e when no L-BFGS follows.
                continue
            f_max = float(np.max(np.linalg.norm(f, axis=-1)))
            scale = min(step_size_ang / max(f_max, 1.0e-12), 1.2)
            step = f * scale
            nxt = branch_coords[b_idx] + step
            if (not np.all(np.isfinite(nxt))) or min_interatomic_distance(nxt) < 0.50:
                active[b_idx] = False
                branch_failed[b_idx] = True
                branch_e[b_idx] = float("nan")
                continue
            branch_coords[b_idx] = nxt

    if int(lbfgs_finish_steps) > 0:
        from rxnrlvr.qct.dynamics import relax_minimum_lbfgs

        tol_lb = float(grad_tol_eh_bohr if lbfgs_grad_tol_eh_bohr is None else lbfgs_grad_tol_eh_bohr)
        for b_idx in (0, 1):
            if branch_failed[b_idx]:
                continue
            if (not active[b_idx]) and np.isfinite(branch_e[b_idx]) and (
                lbfgs_grad_tol_eh_bohr is None or tol_lb >= grad_tol_eh_bohr
            ):
                continue
            mol_b_in = MoleculeInput(
                mol_ts.atomic_numbers, branch_coords[b_idx], mol_ts.charge, mol_ts.uhf
            )
            mol_b_out, e_b_out, _g_b, c_b = relax_minimum_lbfgs(
                oracle,
                mol_b_in,
                max_steps=int(lbfgs_finish_steps),
                grad_rms_tol=tol_lb,
                max_step_ang=step_size_ang,
            )
            n_evals += int(c_b)
            if (
                np.isfinite(e_b_out)
                and np.all(np.isfinite(mol_b_out.coords_ang))
                and min_interatomic_distance(mol_b_out.coords_ang) >= 0.50
            ):
                branch_coords[b_idx] = mol_b_out.coords_ang
                branch_e[b_idx] = float(e_b_out)
            else:
                branch_failed[b_idx] = True
                branch_e[b_idx] = float("nan")

    if return_branch_failed:
        return (
            branch_coords[0],
            branch_coords[1],
            branch_e[0],
            branch_e[1],
            n_evals,
            bool(branch_failed[0]),
            bool(branch_failed[1]),
        )
    return branch_coords[0], branch_coords[1], branch_e[0], branch_e[1], n_evals


def damped_irc_single_ended(
    oracle: QuantumOracle,
    mol_ts: MoleculeInput,
    v1_cart_unit: np.ndarray,
    mol_r: MoleculeInput,
    *,
    init_disp_ang: float = 0.14,
    n_steps: int = 20,
    step_size_ang: float = 0.06,
    lbfgs_finish_steps: int = 0,
    lbfgs_grad_tol_eh_bohr: float | None = None,
) -> dict[str, object]:
    """Conformation-invariant single-ended ``bidirectional_endpoint_connectivity`` (``one_R`` / ``both_R`` / ``no_R``)."""
    (
        r_plus,
        r_minus,
        e_plus,
        e_minus,
        n_evals,
        branch_failed_plus,
        branch_failed_minus,
    ) = _run_bidirectional_descent(
        oracle,
        mol_ts,
        v1_cart_unit,
        init_disp_ang=init_disp_ang,
        n_steps=n_steps,
        step_size_ang=step_size_ang,
        lbfgs_finish_steps=lbfgs_finish_steps,
        lbfgs_grad_tol_eh_bohr=lbfgs_grad_tol_eh_bohr,
        return_branch_failed=True,
    )
    if (
        branch_failed_plus
        or branch_failed_minus
        or (not np.isfinite(e_plus))
        or (not np.isfinite(e_minus))
    ):
        return {
            "irc_label": "no_R",
            "irc_connected": False,
            "irc_score": 0.0,
            "x_p_irc": None,
            "b_p_irc": None,
            "e_p_eh": float("nan"),
            "channel_key": None,
            "channel_display": None,
            "n_evals": n_evals,
        }
    z = mol_r.atomic_numbers
    adj_r = covalent_adjacency(z, mol_r.coords_ang)
    adj_plus = covalent_adjacency(z, r_plus)
    adj_minus = covalent_adjacency(z, r_minus)

    match_plus_r = graph_is_same_topology(z, adj_plus, adj_r, charge=mol_r.charge, uhf=mol_r.uhf)
    match_minus_r = graph_is_same_topology(z, adj_minus, adj_r, charge=mol_r.charge, uhf=mol_r.uhf)
    f1_plus_r = bond_graph_f1(adj_plus, adj_r)
    f1_minus_r = bond_graph_f1(adj_minus, adj_r)
    f1_branches = bond_graph_f1(adj_plus, adj_minus)

    if match_plus_r and match_minus_r:
        return {
            "irc_label": "both_R",
            "irc_connected": False,
            "irc_score": 0.0,
            "x_p_irc": None,
            "b_p_irc": None,
            "e_p_eh": float("nan"),
            "channel_key": None,
            "channel_display": None,
            "n_evals": n_evals,
        }

    if match_plus_r != match_minus_r:
        if match_plus_r:
            x_p, adj_p, e_p = r_minus, adj_minus, e_minus
        else:
            x_p, adj_p, e_p = r_plus, adj_plus, e_plus
        if min_interatomic_distance(x_p) < 0.60 or float(np.ptp(x_p, axis=0).max()) > 45.0:
            return {
                "irc_label": "no_R",
                "irc_connected": False,
                "irc_score": 0.15,
                "x_p_irc": None,
                "b_p_irc": None,
                "e_p_eh": float("nan"),
                "channel_key": None,
                "channel_display": None,
                "n_evals": n_evals,
            }
        chan_key, chan_disp = canonical_channel_key(
            z, adj_r, adj_p, charge=mol_r.charge, uhf=mol_r.uhf
        )
        b_p_irc = _compute_product_be(
            z, x_p, adj_p, charge=mol_r.charge, uhf=mol_r.uhf
        )
        return {
            "irc_label": "one_R",
            "irc_connected": True,
            "irc_score": 1.0,
            "x_p_irc": x_p,
            "b_p_irc": b_p_irc,
            "e_p_eh": e_p,
            "channel_key": chan_key,
            "channel_display": chan_disp,
            "n_evals": n_evals,
        }

    smooth = float(0.30 * max(f1_plus_r, f1_minus_r) * (1.0 - 0.5 * f1_branches))
    return {
        "irc_label": "no_R",
        "irc_connected": False,
        "irc_score": smooth,
        "x_p_irc": None,
        "b_p_irc": None,
        "e_p_eh": float("nan"),
        "channel_key": None,
        "channel_display": None,
        "n_evals": n_evals,
    }


def damped_irc_double_ended(
    oracle: QuantumOracle,
    mol_ts: MoleculeInput,
    v1_cart_unit: np.ndarray,
    mol_r: MoleculeInput,
    mol_p: MoleculeInput,
    *,
    init_disp_ang: float = 0.14,
    n_steps: int = 20,
    step_size_ang: float = 0.06,
    lbfgs_finish_steps: int = 0,
    lbfgs_grad_tol_eh_bohr: float | None = None,
) -> tuple[bool, float, int]:
    """Conformation-invariant double-ended ``bidirectional_endpoint_connectivity``."""
    (
        r_plus,
        r_minus,
        e_plus,
        e_minus,
        n_evals,
        branch_failed_plus,
        branch_failed_minus,
    ) = _run_bidirectional_descent(
        oracle,
        mol_ts,
        v1_cart_unit,
        init_disp_ang=init_disp_ang,
        n_steps=n_steps,
        step_size_ang=step_size_ang,
        lbfgs_finish_steps=lbfgs_finish_steps,
        lbfgs_grad_tol_eh_bohr=lbfgs_grad_tol_eh_bohr,
        return_branch_failed=True,
    )
    if (
        branch_failed_plus
        or branch_failed_minus
        or (not np.isfinite(e_plus))
        or (not np.isfinite(e_minus))
    ):
        return False, 0.0, n_evals
    z = mol_r.atomic_numbers
    adj_r = covalent_adjacency(z, mol_r.coords_ang)
    adj_p = covalent_adjacency(z, mol_p.coords_ang)
    adj_plus = covalent_adjacency(z, r_plus)
    adj_minus = covalent_adjacency(z, r_minus)

    f1_pr_1 = 0.5 * (bond_graph_f1(adj_plus, adj_r) + bond_graph_f1(adj_minus, adj_p))
    f1_pr_2 = 0.5 * (bond_graph_f1(adj_plus, adj_p) + bond_graph_f1(adj_minus, adj_r))
    irc_score = float(max(f1_pr_1, f1_pr_2))

    exact_rp = (
        graph_is_same_topology(z, adj_plus, adj_r, charge=mol_r.charge, uhf=mol_r.uhf)
        and graph_is_same_topology(z, adj_minus, adj_p, charge=mol_p.charge, uhf=mol_p.uhf)
    )
    exact_pr = (
        graph_is_same_topology(z, adj_plus, adj_p, charge=mol_p.charge, uhf=mol_p.uhf)
        and graph_is_same_topology(z, adj_minus, adj_r, charge=mol_r.charge, uhf=mol_r.uhf)
    )
    dist_rp = distance_matrix_mae(mol_r.coords_ang, mol_p.coords_ang)
    dist_br = distance_matrix_mae(r_plus, r_minus)
    distinct_ok = (dist_rp < 0.10) or (dist_br > 0.08)
    connected = bool((exact_rp or exact_pr) and distinct_ok)
    return connected, irc_score, n_evals


def shape_single_ended_group_rewards(
    results: list[VerificationResult],
    *,
    known_channel_keys: set[str] | None = None,
    reward_cfg: RewardConfig | None = None,
    enable_diversity: bool = True,
) -> np.ndarray:
    """Apply submodular group channel-diversity & novelty shaping to prevent mode collapse.

    Enforces the fail-closed cap ``reward <= 0.0`` on every non-``verified_one_R`` (or
    non-converged / non-index-1 / non-finite) entry regardless of ``enable_diversity``, and
    grants diversity/novelty shaping strictly to verified ``one_R`` saddles.
    """
    cfg = reward_cfg or RewardConfig()
    shaped = np.array(
        [
            cap_terminal_reward(
                r.reward,
                status=r.status,
                converged=r.converged,
                is_index1_saddle=r.is_index1_saddle,
                irc_label=r.irc_label,
                irc_connected=r.irc_connected,
                s2_valid=bool(np.isfinite(r.spin_contamination)),
            )
            for r in results
        ],
        dtype=np.float64,
    )
    if not enable_diversity:
        return shaped

    known = known_channel_keys or set()
    by_chan: dict[str, list[int]] = {}
    for idx, res in enumerate(results):
        if (
            res.status == "verified_one_R"
            and res.converged
            and res.is_index1_saddle
            and res.irc_label == "one_R"
            and res.irc_connected
            and res.channel_key is not None
            and np.isfinite(res.spin_contamination)
        ):
            by_chan.setdefault(res.channel_key, []).append(idx)

    for c_key, idxs in by_chan.items():
        idxs_sorted = sorted(idxs, key=lambda i: -float(shaped[i]))
        for rank_0, idx in enumerate(idxs_sorted):
            mult = 1.0 / np.sqrt(float(rank_0 + 1))
            delta = (mult - 1.0) * cfg.irc_bonus
            if rank_0 == 0 and c_key not in known:
                delta += cfg.novelty_bonus
            shaped[idx] += delta
    return shaped


class MatrixFreeSaddleVerifier:
    """Unified single-ended (product-free BE-seeded) and double-ended matrix-free saddle verifier."""

    def __init__(
        self,
        oracle: QuantumOracle,
        *,
        reward_cfg: RewardConfig | dict[str, Any] | None = None,
        n_lanczos: int = 6,
        use_exact_hessian: bool = False,
        check_irc: bool = True,
        irc_steps: int = 20,
        delta_bohr: float = 2.0e-3,
        full_fd_hessian_max_atoms: int = 0,
        hessian_mode: str = "lanczos",
        irc_lbfgs_finish_steps: int = 0,
        gad_finish_prfo_steps: int = 0,
        prefer_negative_curvature: bool = True,
        require_stationary_grad: bool = False,
        stationary_grad_rms_tol: float = 2.5e-3,
        stationary_grad_max_tol: float = 5.0e-3,
    ) -> None:
        hm = str(hessian_mode).lower().strip()
        if hm not in ("lanczos", "full_fd"):
            raise ValueError(f"Unknown hessian_mode {hessian_mode!r}; expected 'lanczos' or 'full_fd'.")
        self.oracle = oracle
        if isinstance(reward_cfg, dict):
            self.cfg = RewardConfig(**reward_cfg)
        elif reward_cfg is not None:
            self.cfg = reward_cfg
        else:
            self.cfg = RewardConfig()
        self.n_lanczos = int(n_lanczos)
        self.use_exact_hessian = bool(use_exact_hessian)
        self.check_irc = bool(check_irc)
        self.irc_steps = int(irc_steps)
        self.delta_bohr = float(delta_bohr)
        self.full_fd_hessian_max_atoms = int(full_fd_hessian_max_atoms)
        self.hessian_mode = hm
        self.irc_lbfgs_finish_steps = int(irc_lbfgs_finish_steps)
        self.gad_finish_prfo_steps = int(gad_finish_prfo_steps)
        self.prefer_negative_curvature = bool(prefer_negative_curvature)
        self.require_stationary_grad = bool(require_stationary_grad)
        self.stationary_grad_rms_tol = float(stationary_grad_rms_tol)
        self.stationary_grad_max_tol = float(stationary_grad_max_tol)

    def to_worker_kwargs(self) -> dict[str, Any]:
        """Return picklable dict of all constructor kwargs for worker pool reconstruction."""
        return {
            "reward_cfg": asdict(self.cfg),
            "n_lanczos": int(self.n_lanczos),
            "use_exact_hessian": bool(self.use_exact_hessian),
            "check_irc": bool(self.check_irc),
            "irc_steps": int(self.irc_steps),
            "delta_bohr": float(self.delta_bohr),
            "full_fd_hessian_max_atoms": int(self.full_fd_hessian_max_atoms),
            "hessian_mode": str(self.hessian_mode),
            "irc_lbfgs_finish_steps": int(self.irc_lbfgs_finish_steps),
            "gad_finish_prfo_steps": int(self.gad_finish_prfo_steps),
            "prefer_negative_curvature": bool(self.prefer_negative_curvature),
            "require_stationary_grad": bool(self.require_stationary_grad),
            "stationary_grad_rms_tol": float(self.stationary_grad_rms_tol),
            "stationary_grad_max_tol": float(self.stationary_grad_max_tol),
        }

    def worst_case_verify_calls(self, n_atoms: int, *, need_r_sp: bool = True) -> int:
        """Conservative worst-case oracle call bound for one ``verify_single_ended`` call."""
        n_at = max(int(n_atoms), 0)
        sp_calls = 2 if need_r_sp else 1
        if self._use_full_fd_for(n_at):
            hess_calls = (6 * n_at) if n_at >= 2 else 0
        else:
            hess_calls = 2 * max(int(self.n_lanczos), 0)
        if self.check_irc:
            irc_lb = max(int(self.irc_lbfgs_finish_steps), 0)
            irc_lb_max = (1 + 4 * irc_lb) if irc_lb > 0 else 0
            irc_calls = 2 * (max(int(self.irc_steps), 0) + irc_lb_max)
        else:
            irc_calls = 0
        return max(1, sp_calls + hess_calls + irc_calls)

    def worst_case_gad_calls(
        self,
        n_atoms: int,
        gad_steps: int,
        *,
        need_r_sp: bool = True,
        gad_finish_prfo_steps: int | None = None,
    ) -> int:
        """Conservative worst-case oracle call bound for one ``search_and_verify_single_ended`` call."""
        n_at = max(int(n_atoms), 0)
        v_calls = self.worst_case_verify_calls(n_at, need_r_sp=need_r_sp)
        gad_calls = 3 * max(int(gad_steps), 0)
        prfo_steps = max(
            int(self.gad_finish_prfo_steps if gad_finish_prfo_steps is None else gad_finish_prfo_steps),
            0,
        )
        if prfo_steps > 0:
            hess_per = (6 * n_at) if n_at >= 2 else 0
            prfo_calls = 1 + hess_per * (2 + prfo_steps // 20) + 4 * prfo_steps
        else:
            prfo_calls = 0
        return max(1, gad_calls + prfo_calls + v_calls)

    def _use_full_fd_for(self, n_atoms: int) -> bool:
        return bool(
            self.use_exact_hessian
            or self.hessian_mode == "full_fd"
            or (self.full_fd_hessian_max_atoms > 0 and int(n_atoms) <= self.full_fd_hessian_max_atoms)
        )

    def _clash_result(self, min_d: float) -> VerificationResult:
        cfg = self.cfg
        cutoff = max(float(cfg.min_dist_cutoff_ang), 1.0e-6)
        safe_d = 0.0 if (not np.isfinite(min_d)) else float(np.clip(min_d, 0.0, cutoff))
        clash_rew = float(min(0.0, -1.0 + 0.5 * (safe_d / cutoff)))
        if not np.isfinite(clash_rew):
            clash_rew = -1.0
        return VerificationResult(
            status="clash",
            converged=False,
            energy_eh=float("nan"),
            barrier_fwd_kcal=float("nan"),
            barrier_rev_kcal=float("nan"),
            grad_rms_eh_bohr=float("inf"),
            grad_max_eh_bohr=float("inf"),
            min_dist_ang=min_d,
            nu1_cm1=0.0,
            nu2_cm1=0.0,
            n_imag=0,
            is_index1_saddle=False,
            v1_cart_unit=None,
            irc_label="not_run",
            irc_connected=False,
            irc_score=0.0,
            channel_key=None,
            channel_display=None,
            x_p_irc_ang=None,
            b_p_irc=None,
            spin_contamination=float("nan"),
            reward=clash_rew,
            reward_components={"clash_penalty": clash_rew},
            n_oracle_evals=0,
            v1_mw_unit=None,
        )

    @staticmethod
    def _scf_fail_result(
        min_d: float,
        n_evals: int,
        *,
        energy_eh: float = float("nan"),
        grad_rms_eh_bohr: float = float("inf"),
        grad_max_eh_bohr: float = float("inf"),
        spin_contamination: float = float("nan"),
        s2_invalid: bool = False,
        hessian_method: str = "",
    ) -> VerificationResult:
        comps = {"scf_fail": -0.8}
        if s2_invalid:
            comps["s2_invalid"] = 1.0
        return VerificationResult(
            status="scf_fail",
            converged=False,
            energy_eh=float(energy_eh),
            barrier_fwd_kcal=float("nan"),
            barrier_rev_kcal=float("nan"),
            grad_rms_eh_bohr=float(grad_rms_eh_bohr),
            grad_max_eh_bohr=float(grad_max_eh_bohr),
            min_dist_ang=min_d,
            nu1_cm1=0.0,
            nu2_cm1=0.0,
            n_imag=0,
            is_index1_saddle=False,
            v1_cart_unit=None,
            irc_label="not_run",
            irc_connected=False,
            irc_score=0.0,
            channel_key=None,
            channel_display=None,
            x_p_irc_ang=None,
            b_p_irc=None,
            spin_contamination=float(spin_contamination),
            reward=-0.8,
            reward_components=comps,
            n_oracle_evals=int(n_evals),
            v1_mw_unit=None,
            hessian_method=hessian_method,
            curvature_confirmed=False,
        )

    @staticmethod
    def _extract_spin_contamination(
        s2_expectation: np.ndarray | None,
        exact_s2: float,
    ) -> tuple[float, bool]:
        if s2_expectation is None or len(s2_expectation) == 0 or s2_expectation[0] is None:
            return float("nan"), False
        s2_raw = float(s2_expectation[0])
        if not np.isfinite(s2_raw):
            return float("nan"), False
        return abs(s2_raw - float(exact_s2)), True

    @staticmethod
    def _canonical_mw_and_cart(
        mol_ts: MoleculeInput,
        v1_unit: np.ndarray | None,
        spec_ok: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if (not spec_ok) or v1_unit is None:
            return None, v1_unit
        masses = atomic_masses_au(mol_ts.atomic_numbers)
        cand_mw = cart_mode_to_mw(v1_unit, mol_ts.coords_ang, masses, canonicalize_sign=True)
        if float(np.linalg.norm(cand_mw)) <= 1.0e-12:
            return None, None
        aligned_cart = mw_mode_to_cart(cand_mw, mol_ts.coords_ang, masses, project_cart_tr=False)
        if float(np.linalg.norm(aligned_cart)) <= 1.0e-12:
            return None, None
        return cand_mw, aligned_cart

    @staticmethod
    def _assert_matching_species(mol_ref: MoleculeInput, *others: MoleculeInput) -> None:
        z_ref = np.asarray(mol_ref.atomic_numbers, dtype=np.int32)
        for mol_o in others:
            z_o = np.asarray(mol_o.atomic_numbers, dtype=np.int32)
            if not np.array_equal(z_ref, z_o):
                raise ValueError("Mismatched atomic_numbers across TS and endpoint MoleculeInputs.")
            if abs(float(mol_ref.charge) - float(mol_o.charge)) > 1.0e-6 or int(mol_ref.uhf) != int(mol_o.uhf):
                raise ValueError(
                    f"Mismatched electronic state across TS and endpoint MoleculeInputs: "
                    f"({mol_ref.charge}, {mol_ref.uhf}) vs ({mol_o.charge}, {mol_o.uhf})."
                )

    def verify_single_ended(
        self,
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
    ) -> VerificationResult:
        """Verify a single-ended candidate TS with zero product knowledge."""
        self._assert_matching_species(mol_ts, mol_r)
        cfg = self.cfg
        min_d = min_interatomic_distance(mol_ts.coords_ang)
        if (not np.all(np.isfinite(mol_ts.coords_ang))) or min_d < cfg.min_dist_cutoff_ang:
            return self._clash_result(min_d)

        eval_mols = [mol_ts]
        need_r = e_r_eh is None
        if need_r:
            eval_mols.append(mol_r)
        sp_res = self.oracle.evaluate_batch(eval_mols, want_forces=True)
        n_evals = len(eval_mols)

        if (not bool(sp_res.converged[0])) or sp_res.forces_eh_bohr is None:
            return self._scf_fail_result(min_d, n_evals)

        e_ts = float(sp_res.energies_eh[0])
        f_ts = sp_res.forces_eh_bohr[0]
        if (not np.isfinite(e_ts)) or (not np.all(np.isfinite(f_ts))):
            return self._scf_fail_result(min_d, n_evals)
        g_rms = float(np.sqrt(np.mean(f_ts * f_ts)))
        g_max = float(np.max(np.abs(f_ts)))
        s2_contam, s2_valid = self._extract_spin_contamination(sp_res.s2_expectation, mol_ts.exact_s2)
        if not s2_valid:
            return self._scf_fail_result(
                min_d,
                n_evals,
                energy_eh=e_ts,
                grad_rms_eh_bohr=g_rms,
                grad_max_eh_bohr=g_max,
                spin_contamination=s2_contam,
                s2_invalid=True,
            )
        if need_r:
            if not bool(sp_res.converged[1]):
                return self._scf_fail_result(
                    min_d,
                    n_evals,
                    energy_eh=e_ts,
                    grad_rms_eh_bohr=g_rms,
                    grad_max_eh_bohr=g_max,
                    spin_contamination=s2_contam,
                )
            e_r_eh = float(sp_res.energies_eh[1])
        if e_r_eh is None or (not np.isfinite(float(e_r_eh))):
            return self._scf_fail_result(
                min_d,
                n_evals,
                energy_eh=e_ts,
                grad_rms_eh_bohr=g_rms,
                grad_max_eh_bohr=g_max,
                spin_contamination=s2_contam,
            )
        e_r_val = float(e_r_eh)
        bar_fwd = (e_ts - e_r_val) * HARTREE_TO_KCAL_MOL

        seed_mw_use: np.ndarray | None = None
        if seed_mode_mw is not None:
            smw = np.asarray(seed_mode_mw, dtype=np.float64)
            if np.all(np.isfinite(smw)) and float(np.linalg.norm(smw)) > 1.0e-12:
                seed_mw_use = smw.reshape(mol_ts.n_atoms, 3)

        seed_dir: np.ndarray | None = None
        if seed_mw_use is None:
            if b_r is not None and b_pred is not None:
                seed_dir = be_change_reaction_seed(
                    mol_ts.coords_ang,
                    b_pred - b_r,
                    fallback_disp=mol_ts.coords_ang - mol_r.coords_ang,
                )
            else:
                disp = mol_ts.coords_ang - mol_r.coords_ang
                if float(np.linalg.norm(disp)) > 1.0e-8:
                    seed_dir = disp / float(np.linalg.norm(disp))

        masses_ts = atomic_masses_au(mol_ts.atomic_numbers)
        d_int = int(internal_mw_basis(mol_ts.coords_ang * BOHR_PER_ANGSTROM, masses_ts).shape[1])
        if self._use_full_fd_for(mol_ts.n_atoms):
            hessian_method = "fd_central"
            freqs, v1_unit, spec_ok, n_h = exact_numerical_hessian_modes(
                self.oracle, mol_ts, delta_bohr=self.delta_bohr
            )
        else:
            hessian_method = "lanczos"
            freqs, v1_unit, spec_ok, n_h = matrix_free_lowest_modes(
                self.oracle,
                mol_ts,
                seed_cart_dir=seed_dir,
                seed_mode_mw=seed_mw_use,
                n_lanczos=self.n_lanczos,
                delta_bohr=self.delta_bohr,
            )
        n_evals += n_h
        if not spec_ok:
            return self._scf_fail_result(
                min_d,
                n_evals,
                energy_eh=e_ts,
                grad_rms_eh_bohr=g_rms,
                grad_max_eh_bohr=g_max,
                spin_contamination=s2_contam,
                s2_invalid=(not s2_valid),
                hessian_method=hessian_method,
            )
        v1_mw_unit, v1_unit = self._canonical_mw_and_cart(mol_ts, v1_unit, spec_ok)

        curvature_confirmed = bool(
            spec_ok and d_int > 0 and len(freqs) >= d_int and bool(np.all(np.isfinite(freqs)))
        )
        nu1 = float(freqs[0]) if (spec_ok and len(freqs) >= 1) else 0.0
        nu2 = float(freqs[1]) if (spec_ok and len(freqs) >= 2) else (float("inf") if d_int == 1 else 100.0)
        n_imag = int(np.sum(freqs < -cfg.second_mode_tol_cm1)) if spec_ok else 0
        is_index1 = bool(
            spec_ok
            and len(freqs) >= 1
            and np.isfinite(nu1)
            and (np.isfinite(nu2) or d_int == 1)
            and (nu1 < -cfg.imag_min_cm1)
            and (nu2 > -cfg.second_mode_tol_cm1)
            and (n_imag == 1)
        )

        irc_label = "not_run"
        irc_connected = False
        irc_score = 0.0
        chan_key = None
        chan_disp = None
        x_p_irc = None
        b_p_irc = None
        bar_rev = float("nan")
        if self.check_irc and is_index1 and v1_unit is not None and nu1 < -20.0:
            irc_out = damped_irc_single_ended(
                self.oracle,
                mol_ts,
                v1_unit,
                mol_r,
                n_steps=self.irc_steps,
                lbfgs_finish_steps=self.irc_lbfgs_finish_steps,
            )
            n_evals += int(irc_out["n_evals"])  # type: ignore[arg-type]
            irc_label = str(irc_out["irc_label"])
            irc_connected = bool(irc_out["irc_connected"])
            irc_score = float(irc_out["irc_score"])  # type: ignore[arg-type]
            chan_key = irc_out["channel_key"]  # type: ignore[assignment]
            chan_disp = irc_out["channel_display"]  # type: ignore[assignment]
            x_p_irc = irc_out["x_p_irc"]  # type: ignore[assignment]
            b_p_irc = irc_out["b_p_irc"]  # type: ignore[assignment]
            e_p_eh = float(irc_out["e_p_eh"])  # type: ignore[arg-type]
            if np.isfinite(e_p_eh):
                bar_rev = (e_ts - e_p_eh) * HARTREE_TO_KCAL_MOL

        stationary_ok = bool(
            np.isfinite(g_rms)
            and np.isfinite(g_max)
            and g_rms <= self.stationary_grad_rms_tol
            and g_max <= self.stationary_grad_max_tol
        )
        bar_fwd_finite = bool(np.isfinite(bar_fwd))
        bar_rev_finite = bool(np.isfinite(bar_rev))
        one_r_nonfinite_rev = bool(irc_label == "one_R" and irc_connected and (not bar_rev_finite))
        barrier_ok = bool(bar_fwd_finite and bar_fwd >= 0.0 and bar_rev_finite and bar_rev >= 0.0)
        if (not s2_valid) or (not bar_fwd_finite) or one_r_nonfinite_rev:
            status = "scf_fail"
        elif not is_index1:
            status = "non_index1"
        elif (
            irc_label == "one_R"
            and irc_connected
            and chan_key is not None
            and x_p_irc is not None
            and barrier_ok
        ):
            status = "verified_one_R" if ((not self.require_stationary_grad) or stationary_ok) else "non_stationary"
        elif irc_label == "both_R":
            status = "index1_both_R"
        else:
            status = "index1_no_R"

        converged_out = bool(s2_valid and bar_fwd_finite and (not one_r_nonfinite_rev))
        grad_scale = max(float(cfg.grad_scale_eh_bohr), 1.0e-12)
        imag_scale = max(float(cfg.imag_scale_cm1), 1.0e-12)
        sec_scale = max(float(cfg.second_mode_scale_cm1), 1.0e-12)
        r_grad = float(np.exp(-g_rms / grad_scale))
        r_spec = _sigmoid((-nu1 - cfg.imag_min_cm1) / imag_scale) * _sigmoid(
            (nu2 + cfg.second_mode_tol_cm1) / sec_scale
        )
        bar_lo = min(bar_fwd, bar_rev) if np.isfinite(bar_rev) else bar_fwd
        bar_hi = max(bar_fwd, bar_rev) if np.isfinite(bar_rev) else bar_fwd
        r_barrier = float(
            _sigmoid((bar_lo - cfg.min_barrier_kcal) / 5.0)
            * _sigmoid((cfg.max_barrier_kcal - bar_hi) / 25.0)
        )
        p_spin = float(cfg.w_spin_penalty * max(0.0, s2_contam - 0.10)) if s2_valid else float("nan")
        p_extra_imag = float(cfg.w_extra_imag_penalty * max(0, n_imag - 1))
        p_both_r = float(cfg.both_r_penalty if irc_label == "both_R" else 0.0)
        irc_gated = float(irc_score * (0.35 + 0.65 * r_spec)) if irc_label != "both_R" else 0.0

        is_verified = status == "verified_one_R"
        b_index1 = float(cfg.index1_bonus) if is_verified else 0.0
        b_irc = float(cfg.irc_bonus) if is_verified else 0.0
        raw_reward = float(
            cfg.w_grad * r_grad
            + cfg.w_spec * r_spec
            + cfg.w_irc * irc_gated
            + cfg.w_barrier * r_barrier
            + b_index1
            + b_irc
            - p_spin
            - p_extra_imag
            - p_both_r
        )
        reward = cap_terminal_reward(
            raw_reward,
            status=status,
            converged=converged_out,
            is_index1_saddle=is_index1,
            irc_label=irc_label,
            irc_connected=irc_connected,
            s2_valid=s2_valid,
        )

        reward_components = {
            "r_grad": r_grad,
            "r_spec": r_spec,
            "r_irc": irc_score,
            "r_barrier": r_barrier,
            "index1_bonus": b_index1,
            "irc_bonus": b_irc,
            "p_spin": -p_spin if np.isfinite(p_spin) else float("nan"),
            "p_extra_imag": -p_extra_imag,
            "p_both_r": -p_both_r,
            "raw_reward": raw_reward,
            "reward_capped": 1.0 if ((not is_verified) and np.isfinite(raw_reward) and raw_reward > 0.0) else 0.0,
            "stationary_ok": 1.0 if stationary_ok else 0.0,
        }
        if not s2_valid:
            reward_components["s2_invalid"] = 1.0

        return VerificationResult(
            status=status,
            converged=converged_out,
            energy_eh=e_ts,
            barrier_fwd_kcal=bar_fwd,
            barrier_rev_kcal=bar_rev,
            grad_rms_eh_bohr=g_rms,
            grad_max_eh_bohr=g_max,
            min_dist_ang=min_d,
            nu1_cm1=nu1,
            nu2_cm1=nu2,
            n_imag=n_imag,
            is_index1_saddle=is_index1,
            v1_cart_unit=v1_unit,
            irc_label=irc_label,
            irc_connected=irc_connected,
            irc_score=irc_score,
            channel_key=chan_key,
            channel_display=chan_disp,
            x_p_irc_ang=x_p_irc,
            b_p_irc=b_p_irc,
            spin_contamination=s2_contam,
            reward=float(reward),
            reward_components=reward_components,
            n_oracle_evals=n_evals,
            v1_mw_unit=v1_mw_unit,
            ts_grad_rms_eh_bohr=g_rms,
            ts_grad_max_eh_bohr=g_max,
            stationary_ok=stationary_ok,
            hessian_method=hessian_method,
            curvature_confirmed=curvature_confirmed,
        )

    def search_and_verify_single_ended(
        self,
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        gad_steps: int = 16,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
        gad_finish_prfo_steps: int | None = None,
    ) -> tuple[MoleculeInput, VerificationResult]:
        """Run BE-seeded or mode-seeded GAD search then single-ended Morse index-1 + bidirectional_endpoint_connectivity verification."""
        self._assert_matching_species(mol_ts, mol_r)
        seed_mw_in: np.ndarray | None = None
        if seed_mode_mw is not None:
            smw = np.asarray(seed_mode_mw, dtype=np.float64)
            if np.all(np.isfinite(smw)) and float(np.linalg.norm(smw)) > 1.0e-12:
                seed_mw_in = smw.reshape(mol_ts.n_atoms, 3)

        verify_seed_mw: np.ndarray | None = seed_mw_in
        if (
            gad_steps > 0
            and np.all(np.isfinite(mol_ts.coords_ang))
            and min_interatomic_distance(mol_ts.coords_ang) >= self.cfg.min_dist_cutoff_ang
        ):
            seed_dir = None
            if seed_mw_in is None:
                seed_dir = (
                    be_change_reaction_seed(
                        mol_ts.coords_ang,
                        b_pred - b_r,
                        fallback_disp=mol_ts.coords_ang - mol_r.coords_ang,
                    )
                    if (b_r is not None and b_pred is not None)
                    else (mol_ts.coords_ang - mol_r.coords_ang)
                )
            refined, v1_gad, n_gad = gentlest_ascent_search(
                self.oracle,
                mol_ts,
                seed_cart_dir=seed_dir,
                seed_mode_mw=seed_mw_in,
                n_steps=gad_steps,
                delta_bohr=self.delta_bohr,
                prefer_negative_curvature=self.prefer_negative_curvature,
            )
            if v1_gad is not None:
                cand_mw = cart_mode_to_mw(
                    v1_gad, refined.coords_ang, atomic_masses_au(refined.atomic_numbers)
                )
                if np.all(np.isfinite(cand_mw)) and float(np.linalg.norm(cand_mw)) > 1.0e-12:
                    verify_seed_mw = cand_mw
        else:
            refined, v1_gad, n_gad = mol_ts, None, 0

        finish_steps = self.gad_finish_prfo_steps if gad_finish_prfo_steps is None else int(gad_finish_prfo_steps)
        if (
            finish_steps > 0
            and np.all(np.isfinite(refined.coords_ang))
            and min_interatomic_distance(refined.coords_ang) >= self.cfg.min_dist_cutoff_ang
        ):
            from rxnrlvr.qct.dynamics import prfo_optimize_saddle

            target_cart_for_prfo = v1_gad
            if target_cart_for_prfo is None and verify_seed_mw is not None:
                cand_cart = mw_mode_to_cart(
                    verify_seed_mw,
                    refined.coords_ang,
                    atomic_masses_au(refined.atomic_numbers),
                    project_cart_tr=False,
                )
                if np.all(np.isfinite(cand_cart)) and float(np.linalg.norm(cand_cart)) > 1.0e-12:
                    target_cart_for_prfo = cand_cart

            pr_res = prfo_optimize_saddle(
                self.oracle,
                refined,
                target_mode_cart=target_cart_for_prfo,
                max_steps=finish_steps,
                grad_rms_tol=self.stationary_grad_rms_tol,
                grad_max_tol=self.stationary_grad_max_tol,
                eps_bohr=self.delta_bohr,
                final_hessian_on_fail=False,
            )
            n_gad += int(pr_res.oracle_calls)
            prfo_improved = bool(
                pr_res.converged
                or (
                    np.isfinite(pr_res.grad_rms_eh_bohr)
                    and np.isfinite(pr_res.init_grad_rms_eh_bohr)
                    and pr_res.grad_rms_eh_bohr <= pr_res.init_grad_rms_eh_bohr
                )
            )
            if (
                prfo_improved
                and np.isfinite(pr_res.energy_eh)
                and np.all(np.isfinite(pr_res.coords_ang))
                and min_interatomic_distance(pr_res.coords_ang) >= self.cfg.min_dist_cutoff_ang
            ):
                refined = MoleculeInput(
                    mol_ts.atomic_numbers, pr_res.coords_ang, mol_ts.charge, mol_ts.uhf
                )
                if pr_res.evecs_mw.ndim == 2 and pr_res.evecs_mw.shape[1] > 0:
                    verify_seed_mw = pr_res.evecs_mw[:, 0].reshape(mol_ts.n_atoms, 3)
        ver = self.verify_single_ended(
            refined,
            mol_r,
            b_r=b_r,
            b_pred=b_pred,
            e_r_eh=e_r_eh,
            seed_mode_mw=verify_seed_mw,
        )
        ver.n_oracle_evals += n_gad
        return refined, ver

    def verify_double_ended(
        self,
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        mol_p: MoleculeInput,
        *,
        e_r_eh: float | None = None,
        e_p_eh: float | None = None,
    ) -> VerificationResult:
        """Verify a double-ended candidate TS for scale-consistency parity ablations."""
        self._assert_matching_species(mol_ts, mol_r, mol_p)
        cfg = self.cfg
        min_d = min_interatomic_distance(mol_ts.coords_ang)
        if (not np.all(np.isfinite(mol_ts.coords_ang))) or min_d < cfg.min_dist_cutoff_ang:
            return self._clash_result(min_d)

        eval_mols = [mol_ts]
        need_r = e_r_eh is None
        need_p = e_p_eh is None
        if need_r:
            eval_mols.append(mol_r)
        if need_p:
            eval_mols.append(mol_p)
        sp_res = self.oracle.evaluate_batch(eval_mols, want_forces=True)
        n_evals = len(eval_mols)
        if (not bool(sp_res.converged[0])) or sp_res.forces_eh_bohr is None:
            return self._scf_fail_result(min_d, n_evals)

        e_ts = float(sp_res.energies_eh[0])
        f_ts = sp_res.forces_eh_bohr[0]
        if (not np.isfinite(e_ts)) or (not np.all(np.isfinite(f_ts))):
            return self._scf_fail_result(min_d, n_evals)
        g_rms = float(np.sqrt(np.mean(f_ts * f_ts)))
        g_max = float(np.max(np.abs(f_ts)))
        s2_contam, s2_valid = self._extract_spin_contamination(sp_res.s2_expectation, mol_ts.exact_s2)
        if not s2_valid:
            return self._scf_fail_result(
                min_d,
                n_evals,
                energy_eh=e_ts,
                grad_rms_eh_bohr=g_rms,
                grad_max_eh_bohr=g_max,
                spin_contamination=s2_contam,
                s2_invalid=True,
            )
        ptr = 1
        if need_r:
            if not bool(sp_res.converged[ptr]):
                return self._scf_fail_result(
                    min_d,
                    n_evals,
                    energy_eh=e_ts,
                    grad_rms_eh_bohr=g_rms,
                    grad_max_eh_bohr=g_max,
                    spin_contamination=s2_contam,
                )
            e_r_eh = float(sp_res.energies_eh[ptr])
            ptr += 1
        if need_p:
            if not bool(sp_res.converged[ptr]):
                return self._scf_fail_result(
                    min_d,
                    n_evals,
                    energy_eh=e_ts,
                    grad_rms_eh_bohr=g_rms,
                    grad_max_eh_bohr=g_max,
                    spin_contamination=s2_contam,
                )
            e_p_eh = float(sp_res.energies_eh[ptr])
        if (
            e_r_eh is None
            or e_p_eh is None
            or (not np.isfinite(float(e_r_eh)))
            or (not np.isfinite(float(e_p_eh)))
        ):
            return self._scf_fail_result(
                min_d,
                n_evals,
                energy_eh=e_ts,
                grad_rms_eh_bohr=g_rms,
                grad_max_eh_bohr=g_max,
                spin_contamination=s2_contam,
            )
        bar_fwd = (e_ts - float(e_r_eh)) * HARTREE_TO_KCAL_MOL
        bar_rev = (e_ts - float(e_p_eh)) * HARTREE_TO_KCAL_MOL

        seed_dir = mol_p.coords_ang - mol_r.coords_ang
        masses_ts = atomic_masses_au(mol_ts.atomic_numbers)
        d_int = int(internal_mw_basis(mol_ts.coords_ang * BOHR_PER_ANGSTROM, masses_ts).shape[1])
        if self._use_full_fd_for(mol_ts.n_atoms):
            hessian_method = "fd_central"
            freqs, v1_unit, spec_ok, n_h = exact_numerical_hessian_modes(
                self.oracle, mol_ts, delta_bohr=self.delta_bohr
            )
        else:
            hessian_method = "lanczos"
            freqs, v1_unit, spec_ok, n_h = matrix_free_lowest_modes(
                self.oracle, mol_ts, seed_cart_dir=seed_dir, n_lanczos=self.n_lanczos, delta_bohr=self.delta_bohr
            )
        n_evals += n_h
        if not spec_ok:
            return self._scf_fail_result(
                min_d,
                n_evals,
                energy_eh=e_ts,
                grad_rms_eh_bohr=g_rms,
                grad_max_eh_bohr=g_max,
                spin_contamination=s2_contam,
                s2_invalid=(not s2_valid),
                hessian_method=hessian_method,
            )
        v1_mw_unit, v1_unit = self._canonical_mw_and_cart(mol_ts, v1_unit, spec_ok)
        curvature_confirmed = bool(
            spec_ok and d_int > 0 and len(freqs) >= d_int and bool(np.all(np.isfinite(freqs)))
        )
        nu1 = float(freqs[0]) if (spec_ok and len(freqs) >= 1) else 0.0
        nu2 = float(freqs[1]) if (spec_ok and len(freqs) >= 2) else (float("inf") if d_int == 1 else 100.0)
        n_imag = int(np.sum(freqs < -cfg.second_mode_tol_cm1)) if spec_ok else 0
        is_index1 = bool(
            spec_ok
            and len(freqs) >= 1
            and np.isfinite(nu1)
            and (np.isfinite(nu2) or d_int == 1)
            and (nu1 < -cfg.imag_min_cm1)
            and (nu2 > -cfg.second_mode_tol_cm1)
            and (n_imag == 1)
        )

        irc_connected = False
        irc_score = 0.0
        irc_label = "not_run"
        if self.check_irc and is_index1 and v1_unit is not None and nu1 < -20.0:
            irc_connected, irc_score, n_irc = damped_irc_double_ended(
                self.oracle,
                mol_ts,
                v1_unit,
                mol_r,
                mol_p,
                n_steps=self.irc_steps,
                lbfgs_finish_steps=self.irc_lbfgs_finish_steps,
            )
            n_evals += n_irc
            irc_label = "double_ok" if irc_connected else "double_fail"

        stationary_ok = bool(
            np.isfinite(g_rms)
            and np.isfinite(g_max)
            and g_rms <= self.stationary_grad_rms_tol
            and g_max <= self.stationary_grad_max_tol
        )
        bars_finite = bool(np.isfinite(bar_fwd) and np.isfinite(bar_rev))
        barrier_ok = bool(bars_finite and bar_fwd >= 0.0 and bar_rev >= 0.0)
        if (not s2_valid) or (not bars_finite):
            status = "scf_fail"
        elif not is_index1:
            status = "non_index1"
        elif irc_connected and barrier_ok:
            status = "verified_double" if ((not self.require_stationary_grad) or stationary_ok) else "non_stationary"
        else:
            status = "index1_no_R"
        converged_out = bool(s2_valid and bars_finite)
        is_verified = status == "verified_double"
        grad_scale = max(float(cfg.grad_scale_eh_bohr), 1.0e-12)
        imag_scale = max(float(cfg.imag_scale_cm1), 1.0e-12)
        sec_scale = max(float(cfg.second_mode_scale_cm1), 1.0e-12)
        r_grad = float(np.exp(-g_rms / grad_scale))
        r_spec = _sigmoid((-nu1 - cfg.imag_min_cm1) / imag_scale) * _sigmoid(
            (nu2 + cfg.second_mode_tol_cm1) / sec_scale
        )
        r_barrier = float(
            _sigmoid((min(bar_fwd, bar_rev) - cfg.min_barrier_kcal) / 5.0)
            * _sigmoid((cfg.max_barrier_kcal - max(bar_fwd, bar_rev)) / 25.0)
        )
        p_spin = float(cfg.w_spin_penalty * max(0.0, s2_contam - 0.10)) if s2_valid else float("nan")
        p_extra_imag = float(cfg.w_extra_imag_penalty * max(0, n_imag - 1))
        b_index1 = float(cfg.index1_bonus) if is_verified else 0.0
        b_irc = float(cfg.irc_bonus) if is_verified else 0.0
        raw_reward = float(
            cfg.w_grad * r_grad
            + cfg.w_spec * r_spec
            + cfg.w_irc * irc_score * (0.35 + 0.65 * r_spec)
            + cfg.w_barrier * r_barrier
            + b_index1
            + b_irc
            - p_spin
            - p_extra_imag
        )
        reward = cap_terminal_reward(
            raw_reward,
            status=status,
            converged=converged_out,
            is_index1_saddle=is_index1,
            irc_label=irc_label,
            irc_connected=irc_connected,
            s2_valid=s2_valid,
            allow_verified_double=True,
        )
        reward_components = {
            "r_grad": r_grad,
            "r_spec": r_spec,
            "r_irc": irc_score,
            "r_barrier": r_barrier,
            "index1_bonus": b_index1,
            "irc_bonus": b_irc,
            "raw_reward": raw_reward,
            "reward_capped": 1.0 if ((not is_verified) and np.isfinite(raw_reward) and raw_reward > 0.0) else 0.0,
            "stationary_ok": 1.0 if stationary_ok else 0.0,
        }
        if not s2_valid:
            reward_components["s2_invalid"] = 1.0
        return VerificationResult(
            status=status, converged=converged_out, energy_eh=e_ts,
            barrier_fwd_kcal=bar_fwd, barrier_rev_kcal=bar_rev,
            grad_rms_eh_bohr=g_rms, grad_max_eh_bohr=g_max,
            min_dist_ang=min_d, nu1_cm1=nu1, nu2_cm1=nu2, n_imag=n_imag,
            is_index1_saddle=is_index1, v1_cart_unit=v1_unit, irc_label=irc_label,
            irc_connected=irc_connected, irc_score=irc_score, channel_key=None, channel_display=None,
            x_p_irc_ang=None, b_p_irc=None, spin_contamination=s2_contam, reward=float(reward),
            reward_components=reward_components,
            n_oracle_evals=n_evals,
            v1_mw_unit=v1_mw_unit,
            ts_grad_rms_eh_bohr=g_rms,
            ts_grad_max_eh_bohr=g_max,
            stationary_ok=stationary_ok,
            hessian_method=hessian_method,
            curvature_confirmed=curvature_confirmed,
        )
