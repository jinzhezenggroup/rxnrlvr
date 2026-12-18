"""Torch-free independent hybrid-DFT path certification.

Performs (1) DFT P-RFO OptTS, (2) second-order TS curvature verification (exact central-FD
Hessian, native analytic Hessian, or warm-started block/reorthogonalized Lanczos),
(3) short damped steepest-descent + L-BFGS ``bidirectional_endpoint_connectivity`` check
(explicitly distinct from a full mass-weighted IRC), and (4) both endpoint minima
gradient convergence and Hessian verification.

Designed to run cleanly inside isolated torch-free QC environments (Track A
``xtbflow-qc`` / GPU4PySCF or Track B ``rxnrlvr-gqc`` / GenerativeQC) with strict
per-track provenance and zero cross-engine fallback.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    ANGSTROM_PER_BOHR,
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    canonical_graph_key,
    covalent_adjacency,
)
from rxnrlvr.oracles import (
    CapabilityRoutedOracle,
    MoleculeInput,
    OracleBudgetExceededError,
    QuantumOracle,
)
from rxnrlvr.qct.dynamics import (
    PRFOResult,
    _prfo_internal_step,
    atomic_masses_au,
    bofill_hessian_update,
    compute_exact_hessian_mw,
    project_tr_rot_basis,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
)

HessianFn = Callable[
    [QuantumOracle, MoleculeInput],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int],
]


@dataclass
class ElementaryStep:
    step_id: str
    source_key: str
    target_key: str
    channel_key: str
    generation: int
    ts_coords_ang: np.ndarray
    r_coords_ang: np.ndarray
    p_coords_ang: np.ndarray
    ts_energy_eh: float
    r_energy_eh: float
    p_energy_eh: float
    barrier_fwd_kcal: float
    barrier_rev_kcal: float
    nu1_cm1: float
    nu2_cm1: float
    grad_rms_eh_bohr: float
    charge: float
    uhf: int
    atomic_numbers: np.ndarray

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "source_key": self.source_key,
            "target_key": self.target_key,
            "channel_key": self.channel_key,
            "generation": self.generation,
            "ts_coords_ang": self.ts_coords_ang.tolist(),
            "r_coords_ang": self.r_coords_ang.tolist(),
            "p_coords_ang": self.p_coords_ang.tolist(),
            "ts_energy_eh": self.ts_energy_eh,
            "r_energy_eh": self.r_energy_eh,
            "p_energy_eh": self.p_energy_eh,
            "barrier_fwd_kcal": self.barrier_fwd_kcal,
            "barrier_rev_kcal": self.barrier_rev_kcal,
            "nu1_cm1": self.nu1_cm1,
            "nu2_cm1": self.nu2_cm1,
            "grad_rms_eh_bohr": self.grad_rms_eh_bohr,
            "charge": self.charge,
            "uhf": self.uhf,
            "atomic_numbers": self.atomic_numbers.tolist(),
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> ElementaryStep:
        return cls(
            step_id=str(d["step_id"]),
            source_key=str(d["source_key"]),
            target_key=str(d["target_key"]),
            channel_key=str(d["channel_key"]),
            generation=int(d["generation"]),
            ts_coords_ang=np.asarray(d["ts_coords_ang"], dtype=np.float64),
            r_coords_ang=np.asarray(d["r_coords_ang"], dtype=np.float64),
            p_coords_ang=np.asarray(d["p_coords_ang"], dtype=np.float64),
            ts_energy_eh=float(d["ts_energy_eh"]),
            r_energy_eh=float(d["r_energy_eh"]),
            p_energy_eh=float(d["p_energy_eh"]),
            barrier_fwd_kcal=float(d["barrier_fwd_kcal"]),
            barrier_rev_kcal=float(d["barrier_rev_kcal"]),
            nu1_cm1=float(d["nu1_cm1"]),
            nu2_cm1=float(d["nu2_cm1"]),
            grad_rms_eh_bohr=float(d["grad_rms_eh_bohr"]),
            charge=float(d["charge"]),
            uhf=int(d["uhf"]),
            atomic_numbers=np.asarray(d["atomic_numbers"], dtype=np.int32),
        )


@dataclass
class DFTFullCertification:
    """Full independent hybrid-DFT certification of an elementary step.

    Note on naming: ``irc_label``, ``irc_connects_discovered_r``, and
    ``irc_connects_discovered_p`` are retained strictly for backward schema compatibility
    with archived ``v2`` callers and tests; they report the result of the short SD+L-BFGS
    ``bidirectional_endpoint_connectivity`` check (NOT a full mass-weighted IRC).
    """

    step_id: str
    passed_full_certification: bool
    optts_converged: bool
    ts_is_index1: bool
    ts_nu1_cm1: float
    ts_nu2_cm1: float
    ts_n_imag: int
    ts_grad_rms_meh: float
    ts_grad_max_meh: float
    ts_energy_eh: float
    ts_spin_contamination: float
    irc_label: str
    irc_connects_discovered_r: bool
    irc_connects_discovered_p: bool
    endpoint_a_key: str
    endpoint_b_key: str
    r_dft_energy_eh: float
    p_dft_energy_eh: float
    r_min_nu1_cm1: float | None
    p_min_nu1_cm1: float | None
    r_is_minimum: bool
    p_is_minimum: bool
    dft_barrier_fwd_kcal: float
    dft_barrier_rev_kcal: float
    dft_reaction_energy_kcal: float
    ts_coords_dft_ang: list[list[float]]
    r_coords_dft_ang: list[list[float]]
    p_coords_dft_ang: list[list[float]]
    dft_calls_optts_hess: int
    dft_calls_irc_minima: int
    total_dft_calls: int
    wall_sec: float
    # v3 hardening fields (defaulted at end for backward compatibility)
    r_grad_rms_meh: float = float("nan")
    p_grad_rms_meh: float = float("nan")
    endpoint_a_grad_rms_meh: float = float("nan")
    endpoint_b_grad_rms_meh: float = float("nan")
    r_grad_converged: bool = False
    p_grad_converged: bool = False
    max_endpoint_grad_rms_meh: float = 1.5
    r_has_no_imag_strict: bool = False
    p_has_no_imag_strict: bool = False
    ts_nu2_positive: bool = False
    connectivity_method: str = "bidirectional_endpoint_connectivity"
    bidirectional_endpoint_connectivity_label: str = ""
    bidirectional_endpoint_connectivity_connects_r: bool = False
    bidirectional_endpoint_connectivity_connects_p: bool = False
    hessian_method_requested: str = "fd"
    hessian_method_ts: str = ""
    hessian_method_r: str = ""
    hessian_method_p: str = ""
    engine_track: str = "unknown"
    engine_name: str = ""
    engine_method: str = ""
    engine_provenance: dict[str, Any] = field(default_factory=dict)
    hessian_calls: int = 0
    hvp_calls: int = 0
    hessian_gpu_sec: float = 0.0
    hvp_gpu_sec: float = 0.0
    cache_hits: int = 0
    uncached_dft_calls: int = 0
    budget_exhausted: bool = False
    failure_reason: str | None = None


def assert_single_engine_no_cross_fallback(
    oracle: QuantumOracle,
    *,
    expected_track: str | None = None,
) -> str:
    """Enforce that certification uses a single isolated engine with zero cross-fallback."""
    if isinstance(oracle, CapabilityRoutedOracle):
        raise ValueError(
            "certify_step_full_dft forbids CapabilityRoutedOracle: Track A (gpu4pyscf) and "
            "Track B (generativeqc) must run strictly independently with zero cross-fallback."
        )
    track = str(getattr(oracle, "engine_track", getattr(oracle.capabilities, "engine_track", "unknown")))
    if expected_track is not None and track != str(expected_track):
        raise ValueError(
            f"Engine track mismatch: expected {expected_track!r}, got {track!r} ({oracle.name!r})."
        )
    return track


def _oracle_accounting_snapshot(oracle: QuantumOracle) -> dict[str, float]:
    getter = getattr(oracle, "get_accounting", None)
    if callable(getter):
        acc = getter()
        return {
            "total_calls": float(acc.get("total_calls", 0)),
            "n_hessian_calls": float(acc.get("n_hessian_calls", 0)),
            "n_hvp_calls": float(acc.get("n_hvp_calls", 0)),
            "hessian_gpu_sec": float(acc.get("hessian_gpu_sec", 0.0)),
            "hvp_gpu_sec": float(acc.get("hvp_gpu_sec", 0.0)),
            "n_cache_hits": float(acc.get("n_cache_hits", 0)),
        }
    return {
        "total_calls": float(getattr(oracle, "total_calls", 0)),
        "n_hessian_calls": 0.0,
        "n_hvp_calls": 0.0,
        "hessian_gpu_sec": 0.0,
        "hvp_gpu_sec": 0.0,
        "n_cache_hits": 0.0,
    }


def _oracle_provenance(oracle: QuantumOracle, track: str) -> tuple[str, dict[str, Any]]:
    getter = getattr(oracle, "get_provenance", None)
    if callable(getter):
        prov = dict(getter())
        method = str(prov.get("method", oracle.name))
        return method, prov
    return str(oracle.name), {
        "engine_track": track,
        "engine_name": str(oracle.name),
        "method": str(oracle.name),
        "cross_fallback_allowed": False,
    }


def diagonalize_cartesian_hessian_mw(
    h_cart_eh_bohr2: np.ndarray,
    atomic_numbers: np.ndarray,
    coords_ang: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mass-weight a ``(3N, 3N)`` Cartesian Hessian and project out translations/rotations.

    Returns ``(h_mw, evals_int, evecs_mw, freqs_cm1)``.
    """
    n = int(len(atomic_numbers))
    h_cart = np.asarray(h_cart_eh_bohr2, dtype=np.float64).reshape(3 * n, 3 * n)
    h_cart = 0.5 * (h_cart + h_cart.T)
    masses_au = atomic_masses_au(atomic_numbers)
    inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
    h_mw = h_cart * np.outer(inv_sqrt_m3, inv_sqrt_m3)
    pos_b = np.asarray(coords_ang, dtype=np.float64).reshape(n, 3) * BOHR_PER_ANGSTROM
    q_int = project_tr_rot_basis(pos_b, masses_au)
    if q_int.shape[1] == 0:
        return h_mw, np.zeros(0), np.zeros((3 * n, 0)), np.zeros(0)
    h_int = 0.5 * (q_int.T @ h_mw @ q_int + (q_int.T @ h_mw @ q_int).T)
    evals, evecs_int = np.linalg.eigh(h_int)
    evecs_mw = q_int @ evecs_int
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * AU_TO_CM1
    return h_mw, evals, evecs_mw, freqs_cm1


def _orthonormalize_columns(vecs: list[np.ndarray], tol: float = 1.0e-10) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for raw in vecs:
        v = np.asarray(raw, dtype=np.float64).ravel().copy()
        if not bool(np.all(np.isfinite(v))):
            continue
        for _ in range(2):
            for b in out:
                v -= float(np.dot(b, v)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > tol:
            out.append(v / nrm)
    return out


def warm_started_lanczos_mw(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    seed_vecs_mw: np.ndarray | None = None,
    n_lanczos: int = 14,
    delta_bohr: float = 2.0e-3,
    use_analytic_hvp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int, str]:
    """Subspace-warm-started block/reorthogonalized Lanczos in internal MW coordinates.

    Designed for GFN2-subspace warm-started DFT curvature checks (``m = 12-16`` per Issue #10)
    when a full analytic Hessian is unavailable. Uses native analytic HVP
    (``oracle.compute_hvp_cart``) when advertised and enabled, otherwise batched central-FD
    force HVPs on the *same* oracle (never cross-engine fallback).

    Returns ``(evals_int, evecs_mw, freqs_cm1, converged, calls_used, method_used)``.
    """
    n = mol.n_atoms
    masses_au = atomic_masses_au(mol.atomic_numbers)
    inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
    pos_b = np.asarray(mol.coords_ang, dtype=np.float64).reshape(n, 3) * BOHR_PER_ANGSTROM
    q_int = project_tr_rot_basis(pos_b, masses_au)
    d_int = int(q_int.shape[1])
    has_hvp = bool(
        use_analytic_hvp
        and getattr(oracle.capabilities, "supports_analytic_hvp", False)
        and callable(getattr(oracle, "compute_hvp_cart", None))
    )
    method_used = "lanczos_analytic_hvp" if has_hvp else "lanczos_fd_hvp"
    if d_int == 0:
        return np.zeros(0), np.zeros((3 * n, 0)), np.zeros(0), True, 0, method_used

    m_eff = max(1, min(int(n_lanczos), d_int))
    seeds: list[np.ndarray] = []
    if seed_vecs_mw is not None:
        arr = np.asarray(seed_vecs_mw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] == 3 * n:
            for j in range(min(arr.shape[1], m_eff)):
                seeds.append(q_int.T @ arr[:, j])
    basis = _orthonormalize_columns(seeds)
    if not basis:
        rng = np.random.default_rng(42 + n)
        v0 = rng.standard_normal(d_int)
        basis = [v0 / max(float(np.linalg.norm(v0)), 1.0e-12)]

    h_vecs: list[np.ndarray] = []
    calls_used = 0
    cursor = 0
    while cursor < len(basis) and len(h_vecs) < m_eff:
        batch_end = min(len(basis), m_eff)
        block_idxs = list(range(cursor, batch_end))
        cursor = batch_end
        if has_hvp:
            for k in block_idxs:
                v_mw = q_int @ basis[k]
                v_cart_bohr = (v_mw * inv_sqrt_m3).reshape(n, 3)
                hvp_res = oracle.compute_hvp_cart(mol, v_cart_bohr)  # type: ignore[attr-defined]
                calls_used += int(hvp_res.calls_consumed)
                if (not hvp_res.converged) or hvp_res.hvp_cart_eh_bohr2 is None:
                    return np.zeros(0), np.zeros((3 * n, 0)), np.zeros(0), False, calls_used, method_used
                hv_mw = hvp_res.hvp_cart_eh_bohr2.ravel() * inv_sqrt_m3
                h_vecs.append(q_int.T @ hv_mw)
        else:
            displaced: list[MoleculeInput] = []
            scales: list[float] = []
            for k in block_idxs:
                v_mw = q_int @ basis[k]
                step_bohr = (v_mw * inv_sqrt_m3).reshape(n, 3)
                cn = float(np.linalg.norm(step_bohr))
                if cn < 1.0e-14:
                    return np.zeros(0), np.zeros((3 * n, 0)), np.zeros(0), False, calls_used, method_used
                scale = float(delta_bohr) / cn
                scales.append(scale)
                step_ang = (step_bohr * scale) * ANGSTROM_PER_BOHR
                displaced.append(
                    MoleculeInput(mol.atomic_numbers, mol.coords_ang + step_ang, mol.charge, mol.uhf)
                )
                displaced.append(
                    MoleculeInput(mol.atomic_numbers, mol.coords_ang - step_ang, mol.charge, mol.uhf)
                )
            b_res = oracle.evaluate_batch(displaced, want_forces=True)
            calls_used += int(b_res.calls_consumed)
            if (not bool(np.all(b_res.converged))) or b_res.forces_eh_bohr is None:
                return np.zeros(0), np.zeros((3 * n, 0)), np.zeros(0), False, calls_used, method_used
            for j, scale in enumerate(scales):
                fp = b_res.forces_eh_bohr[2 * j].ravel()
                fm = b_res.forces_eh_bohr[2 * j + 1].ravel()
                hv_cart = -(fp - fm) / (2.0 * scale)
                hv_mw = hv_cart * inv_sqrt_m3
                h_vecs.append(q_int.T @ hv_mw)

        # Expand Krylov subspace with full double-reorthogonalized residuals
        if len(basis) < m_eff:
            for w in h_vecs[len(h_vecs) - len(block_idxs) :]:
                if len(basis) >= m_eff:
                    break
                r = w.copy()
                for _ in range(2):
                    for bj in basis:
                        r -= float(np.dot(bj, r)) * bj
                rn = float(np.linalg.norm(r))
                if rn > 1.0e-10:
                    basis.append(r / rn)
            # If invariant subspace collapsed early, try completing with canonical probes
            if cursor == len(basis) and len(basis) < m_eff:
                for probe_i in range(d_int):
                    cand = np.zeros(d_int, dtype=np.float64)
                    cand[probe_i] = 1.0
                    for _ in range(2):
                        for bj in basis:
                            cand -= float(np.dot(bj, cand)) * bj
                    cn = float(np.linalg.norm(cand))
                    if cn > 1.0e-6:
                        basis.append(cand / cn)
                        break

    k_eff = len(h_vecs)
    q_mat = np.column_stack(basis[:k_eff])
    hq_mat = np.column_stack(h_vecs)
    t_mat = q_mat.T @ hq_mat
    t_mat = 0.5 * (t_mat + t_mat.T)
    evals, evecs_t = np.linalg.eigh(t_mat)
    evecs_mw = q_int @ (q_mat @ evecs_t)
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * AU_TO_CM1
    return evals, evecs_mw, freqs_cm1, True, calls_used, method_used


def compute_hessian_mw_for_oracle(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    hessian_method: str = "fd",
    hessian_fn: HessianFn | None = None,
    eps_bohr: float = 2.0e-3,
    grid_response: bool | None = None,
    seed_vecs_mw: np.ndarray | None = None,
    n_lanczos: int = 14,
    use_analytic_hvp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int, str, str | None]:
    """Dispatch second-order curvature evaluation on a single isolated oracle.

    Returns ``(h_mw, evals_int, evecs_mw, freqs_cm1, converged, calls_used, method_used, error)``.
    When ``hessian_method="analytic"``, fails closed if unsupported or unconverged (never
    silently falls back to finite differences or another engine).
    """
    n = mol.n_atoms
    if hessian_fn is not None:
        h_mw, ev, evec, freqs, ok, c = hessian_fn(oracle, mol)
        return h_mw, ev, evec, freqs, bool(ok), int(c), "custom", None if ok else "custom_hessian_failed"

    req = str(hessian_method).lower().strip()
    if req == "auto":
        if bool(getattr(oracle.capabilities, "supports_analytic_hessian", False)) and callable(
            getattr(oracle, "compute_hessian_cart", None)
        ):
            req = "analytic"
        elif seed_vecs_mw is not None or bool(getattr(oracle.capabilities, "supports_analytic_hvp", False)):
            req = "lanczos"
        else:
            req = "fd"

    if req == "analytic":
        fn = getattr(oracle, "compute_hessian_cart", None)
        if not callable(fn):
            return (
                np.zeros((3 * n, 3 * n)),
                np.zeros(0),
                np.zeros((3 * n, 0)),
                np.zeros(0),
                False,
                0,
                "analytic_unavailable",
                "oracle_lacks_compute_hessian_cart",
            )
        if grid_response is not None and hasattr(oracle, "hessian_grid_response"):
            h_res = fn(mol, grid_response=grid_response)
        else:
            h_res = fn(mol)
        if (not h_res.converged) or h_res.hessian_cart_eh_bohr2 is None:
            return (
                np.zeros((3 * n, 3 * n)),
                np.zeros(0),
                np.zeros((3 * n, 0)),
                np.zeros(0),
                False,
                int(h_res.calls_consumed),
                str(h_res.method),
                str(h_res.error or "analytic_hessian_failed"),
            )
        h_mw, ev, evec, freqs = diagonalize_cartesian_hessian_mw(
            h_res.hessian_cart_eh_bohr2, mol.atomic_numbers, mol.coords_ang
        )
        return h_mw, ev, evec, freqs, True, int(h_res.calls_consumed), str(h_res.method), None

    if req == "lanczos":
        ev, evec, freqs, ok, c, m_used = warm_started_lanczos_mw(
            oracle,
            mol,
            seed_vecs_mw=seed_vecs_mw,
            n_lanczos=n_lanczos,
            delta_bohr=eps_bohr,
            use_analytic_hvp=use_analytic_hvp,
        )
        if not ok:
            return (
                np.zeros((3 * n, 3 * n)),
                np.zeros(0),
                np.zeros((3 * n, 0)),
                np.zeros(0),
                False,
                c,
                m_used,
                "lanczos_failed",
            )
        if evec.size:
            masses_au = atomic_masses_au(mol.atomic_numbers)
            pos_b = np.asarray(mol.coords_ang, dtype=np.float64).reshape(n, 3) * BOHR_PER_ANGSTROM
            q_int = project_tr_rot_basis(pos_b, masses_au)
            p_int = q_int @ q_int.T
            p_sub = evec @ evec.T
            # Conservatively damp un-probed internal complement at 700 cm^-1 in Eh/(bohr^2 * m_e).
            complement_shift = float((700.0 / AU_TO_CM1) ** 2)
            h_approx = evec @ np.diag(ev) @ evec.T + complement_shift * (p_int - p_sub)
        else:
            h_approx = np.zeros((3 * n, 3 * n))
        h_approx = 0.5 * (h_approx + h_approx.T)
        return h_approx, ev, evec, freqs, True, c, m_used, None

    if req == "fd":
        h_mw, ev, evec, freqs, ok, c = compute_exact_hessian_mw(oracle, mol, eps_bohr=eps_bohr)
        return h_mw, ev, evec, freqs, bool(ok), int(c), "fd_central", None if ok else "fd_hessian_failed"

    raise ValueError(f"Unknown hessian_method {hessian_method!r}; expected 'fd', 'analytic', 'lanczos', or 'auto'.")


def _prfo_optimize_saddle_pluggable(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    *,
    hessian_method: str,
    hessian_fn: HessianFn | None,
    seed_hessian_mw: np.ndarray | None,
    seed_vecs_mw: np.ndarray | None,
    n_lanczos: int,
    use_analytic_hvp: bool,
    grid_response: bool | None,
    max_steps: int,
    grad_rms_tol: float,
    grad_max_tol: float,
    trust_bohr_init: float,
    recompute_hessian_every: int,
    eps_bohr: float,
    ts_nu2_min_cm1: float,
) -> tuple[PRFOResult, str]:
    """Internal-subspace P-RFO + Bofill using pluggable analytic/Lanczos/FD Hessians."""
    n = mol_init.n_atoms
    masses_au = atomic_masses_au(mol_init.atomic_numbers)
    sqrt_m3 = np.repeat(np.sqrt(masses_au), 3)
    inv_sqrt_m3 = 1.0 / sqrt_m3

    pos_b = mol_init.coords_ang.astype(np.float64) * BOHR_PER_ANGSTROM
    e_cur, f_cur, ok0, s2_cur = oracle.evaluate_one(mol_init, want_forces=True)
    calls = 1
    if (not ok0) or f_cur is None or (not np.isfinite(e_cur)):
        return (
            PRFOResult(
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
            ),
            hessian_method,
        )

    g_cur_mw = -f_cur.ravel() * inv_sqrt_m3
    if seed_hessian_mw is not None and hessian_method == "lanczos":
        h_mw = np.asarray(seed_hessian_mw, dtype=np.float64).reshape(3 * n, 3 * n).copy()
        q_int0 = project_tr_rot_basis(pos_b, masses_au)
        h_int0 = 0.5 * (q_int0.T @ h_mw @ q_int0 + (q_int0.T @ h_mw @ q_int0).T)
        evals, evecs_int0 = np.linalg.eigh(h_int0)
        evecs_mw = q_int0 @ evecs_int0
        freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * AU_TO_CM1
        h_ok = True
        m_used = "seed_hessian_for_prfo"
    else:
        h_mw, evals, evecs_mw, freqs_cm1, h_ok, h_calls, m_used, _ = compute_hessian_mw_for_oracle(
            oracle,
            mol_init,
            hessian_method=hessian_method,
            hessian_fn=hessian_fn,
            eps_bohr=eps_bohr,
            grid_response=grid_response,
            seed_vecs_mw=seed_vecs_mw,
            n_lanczos=n_lanczos,
            use_analytic_hvp=use_analytic_hvp,
        )
        calls += h_calls

    if not h_ok:
        sc = float(s2_cur - mol_init.exact_s2) if np.isfinite(s2_cur) else float("nan")
        return (
            PRFOResult(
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
                spin_contamination=max(0.0, sc) if np.isfinite(sc) else float("nan"),
            ),
            m_used,
        )

    target_mw: np.ndarray | None = None
    trust = float(trust_bohr_init)
    steps_done = 0
    for it in range(1, max_steps + 1):
        max_f = float(np.max(np.abs(f_cur)))
        rms_f = float(np.sqrt(np.mean(f_cur * f_cur)))
        if max_f <= grad_max_tol and rms_f <= grad_rms_tol:
            break
        steps_done = it
        if it > 1 and recompute_hessian_every > 0 and (it % recompute_hessian_every == 0):
            cur_mol = MoleculeInput(
                mol_init.atomic_numbers, pos_b / BOHR_PER_ANGSTROM, mol_init.charge, mol_init.uhf
            )
            h_new_ex, _, _, _, ok_ex, c_ex, _, _ = compute_hessian_mw_for_oracle(
                oracle,
                cur_mol,
                hessian_method=hessian_method,
                hessian_fn=hessian_fn,
                eps_bohr=eps_bohr,
                grid_response=grid_response,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=n_lanczos,
                use_analytic_hvp=use_analytic_hvp,
            )
            calls += c_ex
            if ok_ex:
                h_mw = h_new_ex

        q_int = project_tr_rot_basis(pos_b, masses_au)
        dx_mw, target_mw = _prfo_internal_step(g_cur_mw, h_mw, q_int, target_mw)
        dx_cart = (dx_mw * inv_sqrt_m3).reshape(n, 3)
        max_atom_step = float(np.max(np.linalg.norm(dx_cart, axis=1)))
        cur_trust = min(trust, 0.15 if max_f > 0.015 else 0.08)
        if max_atom_step > cur_trust:
            scale = cur_trust / max(max_atom_step, 1.0e-12)
            dx_cart *= scale
            dx_mw *= scale

        accepted = False
        for _bt in range(3):
            pos_try = pos_b + dx_cart
            mol_try = MoleculeInput(
                mol_init.atomic_numbers, pos_try / BOHR_PER_ANGSTROM, mol_init.charge, mol_init.uhf
            )
            e_new, f_new, ok_new, s2_new = oracle.evaluate_one(mol_try, want_forces=True)
            calls += 1
            if ok_new and f_new is not None and np.isfinite(e_new):
                g_new_mw = -f_new.ravel() * inv_sqrt_m3
                h_mw = bofill_hessian_update(h_mw, dx_mw, g_new_mw - g_cur_mw)
                new_rms = float(np.sqrt(np.mean(f_new * f_new)))
                trust = min(0.18, trust * 1.1) if new_rms < rms_f * 1.25 else max(0.03, trust * 0.65)
                pos_b, e_cur, f_cur, g_cur_mw, s2_cur = pos_try, e_new, f_new, g_new_mw, s2_new
                accepted = True
                break
            dx_cart *= 0.5
            dx_mw *= 0.5
        if not accepted:
            break

    final_mol = MoleculeInput(
        mol_init.atomic_numbers, pos_b / BOHR_PER_ANGSTROM, mol_init.charge, mol_init.uhf
    )
    need_final = steps_done > 0 or (seed_hessian_mw is not None and hessian_method == "lanczos")
    if need_final:
        _, evals, evecs_mw, freqs_cm1, h_ok_fin, h_calls_fin, m_used, _ = compute_hessian_mw_for_oracle(
            oracle,
            final_mol,
            hessian_method=hessian_method,
            hessian_fn=hessian_fn,
            eps_bohr=eps_bohr,
            grid_response=grid_response,
            seed_vecs_mw=seed_vecs_mw,
            n_lanczos=n_lanczos,
            use_analytic_hvp=use_analytic_hvp,
        )
        calls += h_calls_fin
    else:
        h_ok_fin = True

    max_f = float(np.max(np.abs(f_cur)))
    rms_f = float(np.sqrt(np.mean(f_cur * f_cur)))
    opt_conv = bool(max_f <= grad_max_tol and rms_f <= grad_rms_tol)
    if h_ok_fin and len(freqs_cm1) >= 2:
        nu1 = float(freqs_cm1[0])
        nu2 = float(freqs_cm1[1])
        n_imag = int(np.sum(freqs_cm1 < ts_nu2_min_cm1))
        is_idx1 = bool(nu1 < -50.0 and nu2 > ts_nu2_min_cm1 and n_imag == 1)
    else:
        nu1, nu2, n_imag, is_idx1 = 0.0, 0.0, 0, False

    sc_fin = float(s2_cur - mol_init.exact_s2) if np.isfinite(s2_cur) else float("nan")
    return (
        PRFOResult(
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
            spin_contamination=max(0.0, sc_fin) if np.isfinite(sc_fin) else float("nan"),
        ),
        m_used,
    )


def bidirectional_endpoint_connectivity_direction(
    oracle: QuantumOracle,
    mol_ts: MoleculeInput,
    mode_cart_unit: np.ndarray,
    direction: float,
    *,
    init_disp_bohr: float = 0.08,
    n_steps: int = 24,
    max_step_ang: float = 0.07,
    grad_rms_tol_eh_bohr: float = 1.5e-3,
    e_ts_eh: float | None = None,
    min_steps: int = 4,
    min_energy_drop_kcal: float = 0.5,
    flat_grad_rms_tol_eh_bohr: float = 2.5e-4,
) -> tuple[MoleculeInput, float, float, int]:
    """One branch of short damped SD + L-BFGS ``bidirectional_endpoint_connectivity`` from TS ± delta * v1.

    Includes a cache-preserving ridge-escape guard: ``init_disp_bohr`` and standard SD steps
    (when ``rms_f >= 2.0e-3``) are unchanged so cached descending trajectories remain exact
    hits, while early-stopping on ``rms_f <= grad_rms_tol_eh_bohr`` requires ``step >= min_steps``
    and an energy drop of at least ``min_energy_drop_kcal`` below ``e_ts_eh`` (unless
    ``rms_f <= flat_grad_rms_tol_eh_bohr`` at ``step >= max(min_steps, 6)`` for a genuinely
    converged shallow/flat-shoulder minimum).

    Note: this is a local endpoint-connectivity check, NOT a full mass-weighted IRC integration.
    Returns ``(mol_min, energy_eh, grad_rms_eh_bohr, oracle_calls)``.
    """
    pos_start = mol_ts.coords_ang + direction * (init_disp_bohr / BOHR_PER_ANGSTROM) * mode_cart_unit
    calls = 0
    pos = pos_start.copy()
    sd_limit = min(8, n_steps)
    min_sd = max(0, min(int(min_steps), sd_limit))
    flat_stop_step = min(max(min_sd, 6), sd_limit)
    flat_tol = float(flat_grad_rms_tol_eh_bohr)
    e_ts_ref = (
        float(e_ts_eh)
        if (e_ts_eh is not None and np.isfinite(e_ts_eh) and n_steps > min_steps)
        else None
    )
    drop_tol_kcal = float(min_energy_drop_kcal)

    kick_unit = np.asarray(direction * mode_cart_unit, dtype=np.float64)
    kick_max_atom = float(np.max(np.linalg.norm(kick_unit, axis=1))) if kick_unit.size else 0.0
    kick_active = bool(kick_max_atom > 1.0e-12)
    kick_step = (
        kick_unit * (max_step_ang / max(kick_max_atom, 1.0e-12))
        if kick_active
        else np.zeros_like(pos)
    )
    kick_rejects = 0
    last_was_kick = False
    prev_pos: np.ndarray | None = None
    prev_e = float("nan")
    prev_f: np.ndarray | None = None

    for step_idx in range(sd_limit):
        e_cur, f, ok, _ = oracle.evaluate_one(
            MoleculeInput(mol_ts.atomic_numbers, pos, mol_ts.charge, mol_ts.uhf), want_forces=True
        )
        calls += 1
        e_fin = float(e_cur) if (e_cur is not None and np.isfinite(e_cur)) else float("nan")
        if last_was_kick and prev_pos is not None and prev_f is not None:
            kick_failed = (
                (not ok)
                or f is None
                or (not np.isfinite(e_fin))
                or (np.isfinite(prev_e) and e_fin > prev_e + 1.0e-7)
            )
            if kick_failed:
                kick_rejects += 1
                kick_step = kick_step * 0.5
                if kick_rejects >= 2:
                    kick_active = False
                if step_idx == sd_limit - 1:
                    pos = prev_pos
                    break
                if kick_active:
                    pos = prev_pos + kick_step
                    last_was_kick = True
                else:
                    max_pf = float(np.max(np.linalg.norm(prev_f, axis=1)))
                    pos = prev_pos + prev_f * min(max_step_ang / max(max_pf, 1.0e-12), 0.8)
                    last_was_kick = False
                continue
        last_was_kick = False
        if (not ok) or f is None:
            break
        rms_f = float(np.sqrt(np.mean(f * f)))
        e_drop_kcal = (
            (e_ts_ref - e_fin) * HARTREE_TO_KCAL_MOL
            if (e_ts_ref is not None and np.isfinite(e_fin))
            else float("inf")
        )
        dropped_enough = bool(e_drop_kcal >= drop_tol_kcal)
        on_ridge = bool(e_ts_ref is not None and not dropped_enough)
        if rms_f < 2.0e-3:
            if rms_f <= grad_rms_tol_eh_bohr:
                can_stop = (step_idx >= min_sd) and (
                    dropped_enough or (rms_f <= flat_tol and step_idx >= flat_stop_step)
                )
            else:
                # rms_f > grad_rms_tol_eh_bohr: L-BFGS still descends; hand off directly to
                # preserve cached paths (post-L-BFGS guard rescues early stop on a flat ridge).
                can_stop = True
            if can_stop:
                break
        prev_pos, prev_e, prev_f = pos, e_fin, f
        if rms_f <= grad_rms_tol_eh_bohr and on_ridge and kick_active:
            pos = pos + kick_step
            last_was_kick = True
        else:
            max_f = float(np.max(np.linalg.norm(f, axis=1)))
            step = f * min(max_step_ang / max(max_f, 1.0e-12), 0.8)
            pos = pos + step
            last_was_kick = False

    cur = MoleculeInput(mol_ts.atomic_numbers, pos, mol_ts.charge, mol_ts.uhf)
    rem = max(n_steps - 8, 8)
    mol_min, e_min, g_min, c_rel = relax_minimum_lbfgs(
        oracle,
        cur,
        max_steps=rem,
        grad_rms_tol=grad_rms_tol_eh_bohr,
        max_step_ang=max_step_ang,
    )
    calls += c_rel
    if e_ts_ref is not None and kick_active and np.isfinite(e_min):
        rem_left = max(rem - c_rel, 0)
        for _ in range(3):
            if (
                rem_left <= 0
                or (not np.isfinite(e_min))
                or (e_ts_ref - e_min) * HARTREE_TO_KCAL_MOL >= drop_tol_kcal
                or g_min <= flat_tol
            ):
                break
            mol_try = MoleculeInput(
                mol_ts.atomic_numbers,
                mol_min.coords_ang + kick_step,
                charge=mol_ts.charge,
                uhf=mol_ts.uhf,
            )
            e_try, f_try, ok_try, _ = oracle.evaluate_one(mol_try, want_forces=True)
            calls += 1
            if ok_try and f_try is not None and np.isfinite(e_try) and e_try <= e_min + 1.0e-7:
                mol_min, e_min, g_min, c_extra = relax_minimum_lbfgs(
                    oracle,
                    mol_try,
                    max_steps=rem_left,
                    grad_rms_tol=grad_rms_tol_eh_bohr,
                    max_step_ang=max_step_ang,
                )
                calls += c_extra
                rem_left = max(rem_left - c_extra, 0)
            else:
                kick_step = kick_step * 0.5
    return mol_min, e_min, g_min, calls


def bidirectional_endpoint_connectivity(
    oracle: QuantumOracle,
    mol_ts: MoleculeInput,
    mode_cart_unit: np.ndarray,
    *,
    init_disp_bohr: float = 0.08,
    n_steps: int = 24,
    max_step_ang: float = 0.07,
    grad_rms_tol_eh_bohr: float = 1.5e-3,
    e_ts_eh: float | None = None,
    min_steps: int = 4,
    min_energy_drop_kcal: float = 0.5,
    flat_grad_rms_tol_eh_bohr: float = 2.5e-4,
) -> tuple[
    tuple[MoleculeInput, float, float, int],
    tuple[MoleculeInput, float, float, int],
]:
    """Run short damped SD + L-BFGS ``bidirectional_endpoint_connectivity`` in ``+v1`` and ``-v1``."""
    branch_a = bidirectional_endpoint_connectivity_direction(
        oracle,
        mol_ts,
        mode_cart_unit,
        +1.0,
        init_disp_bohr=init_disp_bohr,
        n_steps=n_steps,
        max_step_ang=max_step_ang,
        grad_rms_tol_eh_bohr=grad_rms_tol_eh_bohr,
        e_ts_eh=e_ts_eh,
        min_steps=min_steps,
        min_energy_drop_kcal=min_energy_drop_kcal,
        flat_grad_rms_tol_eh_bohr=flat_grad_rms_tol_eh_bohr,
    )
    branch_b = bidirectional_endpoint_connectivity_direction(
        oracle,
        mol_ts,
        mode_cart_unit,
        -1.0,
        init_disp_bohr=init_disp_bohr,
        n_steps=n_steps,
        max_step_ang=max_step_ang,
        grad_rms_tol_eh_bohr=grad_rms_tol_eh_bohr,
        e_ts_eh=e_ts_eh,
        min_steps=min_steps,
        min_energy_drop_kcal=min_energy_drop_kcal,
        flat_grad_rms_tol_eh_bohr=flat_grad_rms_tol_eh_bohr,
    )
    return branch_a, branch_b


def certify_step_full_dft(
    dft_oracle: QuantumOracle,
    step: ElementaryStep,
    *,
    max_prfo_steps: int = 35,
    irc_steps: int = 26,
    connectivity_steps: int | None = None,
    verify_endpoint_hessians: bool = True,
    always_verify_endpoint_hessians: bool = False,
    eps_bohr: float = 2.0e-3,
    trust_bohr_init: float = 0.10,
    recompute_hessian_every: int = 18,
    max_endpoint_grad_rms_meh: float = 1.5,
    min_imag_tol_cm1: float = -35.0,
    ts_nu2_min_cm1: float = -20.0,
    hessian_method: str = "fd",
    hessian_fn: HessianFn | None = None,
    grid_response: bool | None = None,
    seed_hessian_mw: np.ndarray | None = None,
    seed_vecs_mw: np.ndarray | None = None,
    n_lanczos: int = 14,
    use_analytic_hvp: bool = True,
    expected_track: str | None = None,
) -> DFTFullCertification:
    """Execute hardened single-engine hybrid-DFT certification of an elementary step.

    Stages:
    (1) DFT P-RFO OptTS, (2) second-order TS curvature check (``n_imag == 1``),
    (3) short damped SD + L-BFGS ``bidirectional_endpoint_connectivity``, and
    (4) endpoint minima gradient convergence (``<= max_endpoint_grad_rms_meh``, default 1.5 mEh/bohr)
        and Hessian verification.

    Enforces ``r_grad_rms_meh <= 1.5``, ``p_grad_rms_meh <= 1.5``,
    ``irc_connects_discovered_p``, ``prfo.converged``, and ``prfo.is_index1_saddle``
    inside ``passed_full_certification``.
    """
    track = assert_single_engine_no_cross_fallback(dft_oracle, expected_track=expected_track)
    engine_method, engine_prov = _oracle_provenance(dft_oracle, track)
    acc0 = _oracle_accounting_snapshot(dft_oracle)
    t0 = time.monotonic()

    n_conn_steps = int(connectivity_steps) if connectivity_steps is not None else int(irc_steps)
    z = step.atomic_numbers
    q, uhf = step.charge, step.uhf

    def _acc_deltas() -> tuple[int, int, float, float, int, int]:
        acc1 = _oracle_accounting_snapshot(dft_oracle)
        return (
            int(round(acc1["n_hessian_calls"] - acc0["n_hessian_calls"])),
            int(round(acc1["n_hvp_calls"] - acc0["n_hvp_calls"])),
            round(float(acc1["hessian_gpu_sec"] - acc0["hessian_gpu_sec"]), 6),
            round(float(acc1["hvp_gpu_sec"] - acc0["hvp_gpu_sec"]), 6),
            int(round(acc1["n_cache_hits"] - acc0["n_cache_hits"])),
            int(round(acc1["total_calls"] - acc0["total_calls"])),
        )

    def _budget_fail_cert(calls_optts: int, calls_conn: int, m_ts: str) -> DFTFullCertification:
        hc, hvpc, hsec, hvpsec, chits, total_delta = _acc_deltas()
        m_cur, p_cur = _oracle_provenance(dft_oracle, track)
        return DFTFullCertification(
            step_id=step.step_id,
            passed_full_certification=False,
            optts_converged=False,
            ts_is_index1=False,
            ts_nu1_cm1=0.0,
            ts_nu2_cm1=0.0,
            ts_n_imag=0,
            ts_grad_rms_meh=float("inf"),
            ts_grad_max_meh=float("inf"),
            ts_energy_eh=float("nan"),
            ts_spin_contamination=float("nan"),
            irc_label="budget_exhausted",
            irc_connects_discovered_r=False,
            irc_connects_discovered_p=False,
            endpoint_a_key="",
            endpoint_b_key="",
            r_dft_energy_eh=float("nan"),
            p_dft_energy_eh=float("nan"),
            r_min_nu1_cm1=None,
            p_min_nu1_cm1=None,
            r_is_minimum=False,
            p_is_minimum=False,
            dft_barrier_fwd_kcal=float("nan"),
            dft_barrier_rev_kcal=float("nan"),
            dft_reaction_energy_kcal=float("nan"),
            ts_coords_dft_ang=step.ts_coords_ang.tolist(),
            r_coords_dft_ang=step.r_coords_ang.tolist(),
            p_coords_dft_ang=step.p_coords_ang.tolist(),
            dft_calls_optts_hess=calls_optts,
            dft_calls_irc_minima=calls_conn,
            total_dft_calls=max(total_delta, calls_optts + calls_conn),
            wall_sec=round(time.monotonic() - t0, 2),
            max_endpoint_grad_rms_meh=float(max_endpoint_grad_rms_meh),
            bidirectional_endpoint_connectivity_label="budget_exhausted",
            hessian_method_requested=str(hessian_method),
            hessian_method_ts=m_ts,
            engine_track=track,
            engine_name=str(dft_oracle.name),
            engine_method=m_cur,
            engine_provenance=p_cur,
            hessian_calls=hc,
            hvp_calls=hvpc,
            hessian_gpu_sec=hsec,
            hvp_gpu_sec=hvpsec,
            cache_hits=chits,
            uncached_dft_calls=total_delta,
            budget_exhausted=True,
            failure_reason="budget_exhausted",
        )

    key_r_exp, _ = canonical_graph_key(z, covalent_adjacency(z, step.r_coords_ang), charge=q, uhf=uhf)
    key_p_exp, _ = canonical_graph_key(z, covalent_adjacency(z, step.p_coords_ang), charge=q, uhf=uhf)

    calls_optts = 0
    calls_conn = 0
    hess_method_ts = str(hessian_method)
    try:
        mol_ts_init = MoleculeInput(z, step.ts_coords_ang, charge=q, uhf=uhf)
        if str(hessian_method).lower().strip() == "fd" and hessian_fn is None:
            prfo = prfo_optimize_saddle(
                dft_oracle,
                mol_ts_init,
                max_steps=max_prfo_steps,
                grad_rms_tol=1.0e-3,
                grad_max_tol=2.5e-3,
                trust_bohr_init=trust_bohr_init,
                recompute_hessian_every=recompute_hessian_every,
                eps_bohr=eps_bohr,
            )
            hess_method_ts = "fd_central"
        else:
            prfo, hess_method_ts = _prfo_optimize_saddle_pluggable(
                dft_oracle,
                mol_ts_init,
                hessian_method=str(hessian_method).lower().strip(),
                hessian_fn=hessian_fn,
                seed_hessian_mw=seed_hessian_mw,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=n_lanczos,
                use_analytic_hvp=use_analytic_hvp,
                grid_response=grid_response,
                max_steps=max_prfo_steps,
                grad_rms_tol=1.0e-3,
                grad_max_tol=2.5e-3,
                trust_bohr_init=trust_bohr_init,
                recompute_hessian_every=recompute_hessian_every,
                eps_bohr=eps_bohr,
                ts_nu2_min_cm1=ts_nu2_min_cm1,
            )
        calls_optts = int(prfo.oracle_calls)
    except OracleBudgetExceededError:
        return _budget_fail_cert(calls_optts, calls_conn, hess_method_ts)

    ts_nu2_pos = bool(np.isfinite(prfo.nu2_cm1) and prfo.nu2_cm1 > 0.0)
    if (not prfo.converged) or (not prfo.is_index1_saddle) or prfo.evecs_mw.shape[1] == 0:
        skip_label = (
            "not_run_non_converged"
            if (prfo.is_index1_saddle and not prfo.converged)
            else "not_run_non_index1"
        )
        fail_reason = "optts_non_converged" if (not prfo.converged) else "non_index1"
        hc, hvpc, hsec, hvpsec, chits, total_delta = _acc_deltas()
        engine_method, engine_prov = _oracle_provenance(dft_oracle, track)
        return DFTFullCertification(
            step_id=step.step_id,
            passed_full_certification=False,
            optts_converged=bool(prfo.converged),
            ts_is_index1=bool(prfo.is_index1_saddle),
            ts_nu1_cm1=float(prfo.nu1_cm1),
            ts_nu2_cm1=float(prfo.nu2_cm1),
            ts_n_imag=int(prfo.n_imag),
            ts_grad_rms_meh=float(prfo.grad_rms_eh_bohr * 1000.0),
            ts_grad_max_meh=float(prfo.grad_max_eh_bohr * 1000.0),
            ts_energy_eh=float(prfo.energy_eh),
            ts_spin_contamination=float(prfo.spin_contamination),
            irc_label=skip_label,
            irc_connects_discovered_r=False,
            irc_connects_discovered_p=False,
            endpoint_a_key="",
            endpoint_b_key="",
            r_dft_energy_eh=float("nan"),
            p_dft_energy_eh=float("nan"),
            r_min_nu1_cm1=None,
            p_min_nu1_cm1=None,
            r_is_minimum=False,
            p_is_minimum=False,
            dft_barrier_fwd_kcal=float("nan"),
            dft_barrier_rev_kcal=float("nan"),
            dft_reaction_energy_kcal=float("nan"),
            ts_coords_dft_ang=prfo.coords_ang.tolist(),
            r_coords_dft_ang=step.r_coords_ang.tolist(),
            p_coords_dft_ang=step.p_coords_ang.tolist(),
            dft_calls_optts_hess=calls_optts,
            dft_calls_irc_minima=0,
            total_dft_calls=calls_optts,
            wall_sec=round(time.monotonic() - t0, 2),
            max_endpoint_grad_rms_meh=float(max_endpoint_grad_rms_meh),
            ts_nu2_positive=ts_nu2_pos,
            bidirectional_endpoint_connectivity_label=skip_label,
            hessian_method_requested=str(hessian_method),
            hessian_method_ts=hess_method_ts,
            engine_track=track,
            engine_name=str(dft_oracle.name),
            engine_method=engine_method,
            engine_provenance=engine_prov,
            hessian_calls=hc,
            hvp_calls=hvpc,
            hessian_gpu_sec=hsec,
            hvp_gpu_sec=hvpsec,
            cache_hits=chits,
            uncached_dft_calls=total_delta,
            budget_exhausted=False,
            failure_reason=fail_reason,
        )

    masses_au = atomic_masses_au(z)
    inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
    v1_cart = (prfo.evecs_mw[:, 0] * inv_sqrt_m3).reshape(len(z), 3)
    v1_cart /= max(float(np.linalg.norm(v1_cart)), 1.0e-12)
    mol_ts_dft = MoleculeInput(z, prfo.coords_ang, charge=q, uhf=uhf)

    try:
        (mol_a, e_a, g_a, c_a), (mol_b, e_b, g_b, c_b) = bidirectional_endpoint_connectivity(
            dft_oracle,
            mol_ts_dft,
            v1_cart,
            n_steps=n_conn_steps,
            grad_rms_tol_eh_bohr=float(max_endpoint_grad_rms_meh) / 1000.0,
            e_ts_eh=float(prfo.energy_eh),
        )
        calls_conn += int(c_a + c_b)
    except OracleBudgetExceededError:
        return _budget_fail_cert(calls_optts, calls_conn, hess_method_ts)

    key_a, _ = canonical_graph_key(z, covalent_adjacency(z, mol_a.coords_ang), charge=q, uhf=uhf)
    key_b, _ = canonical_graph_key(z, covalent_adjacency(z, mol_b.coords_ang), charge=q, uhf=uhf)

    g_a_meh = float(g_a) * 1000.0
    g_b_meh = float(g_b) * 1000.0
    a_is_r = key_a == key_r_exp
    b_is_r = key_b == key_r_exp
    if a_is_r and b_is_r:
        conn_label = "both_R"
        mol_r_fin, e_r_fin, g_r_meh = mol_a, e_a, g_a_meh
        mol_p_fin, e_p_fin, g_p_meh = mol_b, e_b, g_b_meh
        connects_r, connects_p = True, False
    elif a_is_r and not b_is_r:
        conn_label = "one_R"
        mol_r_fin, e_r_fin, g_r_meh = mol_a, e_a, g_a_meh
        mol_p_fin, e_p_fin, g_p_meh = mol_b, e_b, g_b_meh
        connects_r, connects_p = True, (key_b == key_p_exp)
    elif b_is_r and not a_is_r:
        conn_label = "one_R"
        mol_r_fin, e_r_fin, g_r_meh = mol_b, e_b, g_b_meh
        mol_p_fin, e_p_fin, g_p_meh = mol_a, e_a, g_a_meh
        connects_r, connects_p = True, (key_a == key_p_exp)
    else:
        conn_label = "no_R"
        mol_r_fin, e_r_fin, g_r_meh = mol_a, e_a, g_a_meh
        mol_p_fin, e_p_fin, g_p_meh = mol_b, e_b, g_b_meh
        connects_r, connects_p = False, False

    r_grad_conv = bool(np.isfinite(g_r_meh) and g_r_meh <= float(max_endpoint_grad_rms_meh))
    p_grad_conv = bool(np.isfinite(g_p_meh) and g_p_meh <= float(max_endpoint_grad_rms_meh))

    r_nu1: float | None = None
    p_nu1: float | None = None
    r_is_min = False
    p_is_min = False
    hess_method_r = ""
    hess_method_p = ""
    run_ep_hess = bool(
        verify_endpoint_hessians
        and conn_label == "one_R"
        and (always_verify_endpoint_hessians or (connects_p and r_grad_conv and p_grad_conv))
    )
    if run_ep_hess:
        try:
            _, _, _, freqs_r, ok_hr, c_hr, hess_method_r, _ = compute_hessian_mw_for_oracle(
                dft_oracle,
                mol_r_fin,
                hessian_method=hessian_method,
                hessian_fn=hessian_fn,
                eps_bohr=eps_bohr,
                grid_response=grid_response,
                n_lanczos=n_lanczos,
                use_analytic_hvp=use_analytic_hvp,
            )
            calls_conn += int(c_hr)
            _, _, _, freqs_p, ok_hp, c_hp, hess_method_p, _ = compute_hessian_mw_for_oracle(
                dft_oracle,
                mol_p_fin,
                hessian_method=hessian_method,
                hessian_fn=hessian_fn,
                eps_bohr=eps_bohr,
                grid_response=grid_response,
                n_lanczos=n_lanczos,
                use_analytic_hvp=use_analytic_hvp,
            )
            calls_conn += int(c_hp)
        except OracleBudgetExceededError:
            return _budget_fail_cert(calls_optts, calls_conn, hess_method_ts)

        if ok_hr and len(freqs_r) > 0:
            r_nu1 = float(freqs_r[0])
            r_is_min = bool(r_nu1 > float(min_imag_tol_cm1))
        if ok_hp and len(freqs_p) > 0:
            p_nu1 = float(freqs_p[0])
            p_is_min = bool(p_nu1 > float(min_imag_tol_cm1))

    r_strict = bool(r_nu1 is not None and r_nu1 > 0.0)
    p_strict = bool(p_nu1 is not None and p_nu1 > 0.0)

    bar_fwd = float((prfo.energy_eh - e_r_fin) * HARTREE_TO_KCAL_MOL)
    bar_rev = float((prfo.energy_eh - e_p_fin) * HARTREE_TO_KCAL_MOL)
    d_rxn = float((e_p_fin - e_r_fin) * HARTREE_TO_KCAL_MOL)

    ts_ok = bool(
        prfo.converged
        and prfo.is_index1_saddle
        and prfo.grad_rms_eh_bohr <= 1.0e-3
        and prfo.grad_max_eh_bohr <= 2.5e-3
        and prfo.nu2_cm1 > float(ts_nu2_min_cm1)
    )
    passed = bool(
        ts_ok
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

    fail_reason: str | None = None
    if not passed:
        if not ts_ok:
            fail_reason = "ts_gate_failed"
        elif conn_label != "one_R":
            fail_reason = f"connectivity_{conn_label}"
        elif not connects_r:
            fail_reason = "reactant_mismatch"
        elif not connects_p:
            fail_reason = "product_mismatch"
        elif not r_grad_conv:
            fail_reason = "endpoint_r_grad_unconverged"
        elif not p_grad_conv:
            fail_reason = "endpoint_p_grad_unconverged"
        elif not r_is_min:
            fail_reason = "endpoint_r_not_minimum"
        elif not p_is_min:
            fail_reason = "endpoint_p_not_minimum"
        else:
            fail_reason = "non_positive_barrier"

    hc, hvpc, hsec, hvpsec, chits, total_delta = _acc_deltas()
    engine_method, engine_prov = _oracle_provenance(dft_oracle, track)
    return DFTFullCertification(
        step_id=step.step_id,
        passed_full_certification=passed,
        optts_converged=bool(prfo.converged),
        ts_is_index1=bool(prfo.is_index1_saddle),
        ts_nu1_cm1=float(prfo.nu1_cm1),
        ts_nu2_cm1=float(prfo.nu2_cm1),
        ts_n_imag=int(prfo.n_imag),
        ts_grad_rms_meh=float(prfo.grad_rms_eh_bohr * 1000.0),
        ts_grad_max_meh=float(prfo.grad_max_eh_bohr * 1000.0),
        ts_energy_eh=float(prfo.energy_eh),
        ts_spin_contamination=float(prfo.spin_contamination),
        irc_label=conn_label,
        irc_connects_discovered_r=connects_r,
        irc_connects_discovered_p=connects_p,
        endpoint_a_key=key_a,
        endpoint_b_key=key_b,
        r_dft_energy_eh=float(e_r_fin),
        p_dft_energy_eh=float(e_p_fin),
        r_min_nu1_cm1=r_nu1,
        p_min_nu1_cm1=p_nu1,
        r_is_minimum=r_is_min,
        p_is_minimum=p_is_min,
        dft_barrier_fwd_kcal=bar_fwd,
        dft_barrier_rev_kcal=bar_rev,
        dft_reaction_energy_kcal=d_rxn,
        ts_coords_dft_ang=prfo.coords_ang.tolist(),
        r_coords_dft_ang=mol_r_fin.coords_ang.tolist(),
        p_coords_dft_ang=mol_p_fin.coords_ang.tolist(),
        dft_calls_optts_hess=calls_optts,
        dft_calls_irc_minima=calls_conn,
        total_dft_calls=calls_optts + calls_conn,
        wall_sec=round(time.monotonic() - t0, 2),
        r_grad_rms_meh=g_r_meh,
        p_grad_rms_meh=g_p_meh,
        endpoint_a_grad_rms_meh=g_a_meh,
        endpoint_b_grad_rms_meh=g_b_meh,
        r_grad_converged=r_grad_conv,
        p_grad_converged=p_grad_conv,
        max_endpoint_grad_rms_meh=float(max_endpoint_grad_rms_meh),
        r_has_no_imag_strict=r_strict,
        p_has_no_imag_strict=p_strict,
        ts_nu2_positive=ts_nu2_pos,
        connectivity_method="bidirectional_endpoint_connectivity",
        bidirectional_endpoint_connectivity_label=conn_label,
        bidirectional_endpoint_connectivity_connects_r=connects_r,
        bidirectional_endpoint_connectivity_connects_p=connects_p,
        hessian_method_requested=str(hessian_method),
        hessian_method_ts=hess_method_ts,
        hessian_method_r=hess_method_r,
        hessian_method_p=hess_method_p,
        engine_track=track,
        engine_name=str(dft_oracle.name),
        engine_method=engine_method,
        engine_provenance=engine_prov,
        hessian_calls=hc,
        hvp_calls=hvpc,
        hessian_gpu_sec=hsec,
        hvp_gpu_sec=hvpsec,
        cache_hits=chits,
        uncached_dft_calls=total_delta,
        budget_exhausted=False,
        failure_reason=fail_reason,
    )
