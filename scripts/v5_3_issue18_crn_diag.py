#!/usr/bin/env python3
"""Issue #18 (V5-2): CRN root soft-mode edge repair & unified-reference RRHO/Curtin-Hammett Eyring audit.

Strictly torch-free diagnostic script designed to run in ``xtbflow-qc`` (GPU4PySCF + geomeTRIC)
or locally with ``--oracle mock``. Reads the immutable V4 CRN discovery and DFT certification
artifacts for ``rdb7_rad_p_000576_0`` without mutating ``/data/lhshen/rxnrlvr/v4/`` and writes
standalone full and compact post-hoc diagnostic ledgers with SHA-256 sidecars.

Scope:
- **Part A (Soft-mode diagnosis & repair of root-incident edges #7 and #12)**:
  1. Grid & SCF tolerance sensitivity at the frozen V4 DFT TS geometries
     ``(grid=2, tol=1e-8), (grid=3, tol=1e-8), (grid=4, tol=1e-8), (grid=3, tol=1e-10)``
     with full analytic Hessian (`grid_response=True`) and mode-2 (`v2`) eigenvector character
     analysis (per-atom displacement norms, H vs heavy-atom weights, bond-stretch vs
     torsion/bending projection).
  2. Tighter ``geometric_tric`` TS re-optimization (``grms<=1e-4``, ``gmax<=3e-4 Eh/bohr``,
     ``dE<=1e-6``, ``drms<=1.2e-3``, ``dmax<=1.8e-3``) at ``grid_level=2`` and ``grid_level=3``,
     plus ``±v2`` mode-following displacements (``±0.08 Å`` max atom shift) when needed.
  3. Full strict Track A certification (`certify_step_full_dft`, `geometric_tric` TS + endpoints,
     48-step `bidirectional_endpoint_connectivity`, analytic endpoint Hessians) on the best
     repaired index-1 TS candidate(s), followed by before-vs-after
     ``compute_root_reachable_strict_subgraph()`` comparison.
- **Part B (Conformer / ``<S^2>`` / RRHO & Grimme qRRHO / Curtin-Hammett Eyring audit)**:
  1. Pairwise same-graph Kabsch RMSD (all-atom, heavy-atom, and enantiomer-checked) and energy
     span table across all DFT endpoints of ``rdb7_rad_p_000576_0``.
  2. Single-point ``<S^2>`` and full harmonic frequency spectra on all unique DFT endpoints and
     passing TS geometries (reusing isolated V5 disk cache).
  3. Ideal-gas RRHO and Grimme (2012) quasi-RRHO (``omega_0=100 cm^-1``) thermochemistry
     (ZPE, H(T), S(T), G(T) including electronic spin degeneracy ``k_B T ln(uhf + 1)``).
  4. Side-by-side local vs unified-reference Eyring branching fractions at electronic (``ΔE‡``),
     ``Δ(E+ZPE)‡``, standard RRHO ``ΔG‡(T)``, and quasi-RRHO ``ΔG‡(T)`` levels for every
     multi-exit node (``graph_5f0c...``, ``graph_b620...``, etc.) with explicit Curtin-Hammett
     fast- vs slow-conformer-interconversion applicability assessment.
"""
from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rxnrlvr.thread_env import pin_single_thread_blas

pin_single_thread_blas()

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import socket
import time
from typing import Any

import numpy as np

from rxnrlvr.crn.certify import (
    _geometric_tric_optimize_saddle,
    _oracle_accounting_snapshot,
    _oracle_provenance,
    _prfo_optimize_saddle_pluggable,
    assert_single_engine_no_cross_fallback,
    certify_step_full_dft,
    compute_hessian_mw_for_oracle,
    diagonalize_cartesian_hessian_mw,
    is_full_space_curvature,
)
from rxnrlvr.crn.routes import (
    KB_OVER_H_S_PER_K,
    R_KCAL_MOL_K,
    build_eyring_reference_state_policy,
    compute_eyring_branching,
    compute_root_reachable_strict_subgraph,
)
from rxnrlvr.crn.schema import ElementaryStep
from rxnrlvr.geometry import (
    ATOMIC_MASS_AMU,
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    Z_TO_SYMBOL,
    atomic_masses_au,
    canonical_graph_key,
    covalent_adjacency,
    kabsch_rmsd,
    mw_mode_to_cart,
)
from rxnrlvr.io_utils import (
    assert_not_mapping_key_path,
    atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_file,
)
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HarmonicSaddleMockOracle,
    HessianResult,
    MoleculeInput,
    OracleBatchResult,
    OracleBudgetExceededError,
    OracleCapabilities,
    PySCFDftOracle,
    QuantumOracle,
)
from rxnrlvr.qct.dynamics import project_tr_rot_basis

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CRN_JSON = (
    default_data_dir() / "v4" / "v4_2_crn_v41" / "crn_H_NFT_D1_rdb7_rad_p_000576_0.json"
)
DEFAULT_CERTIFIED_JSON = (
    default_data_dir()
    / "v4"
    / "v4_2_crn_dft_tric"
    / "crn_dft_certified_H_NFT_D1_rdb7_rad_p_000576_0.json"
)
DEFAULT_QUEUE_JSON = (
    default_data_dir() / "v4" / "v4_2_crn_v41" / "crn_dft_queue_H_NFT_D1_rdb7_rad_p_000576_0.json"
)
DEFAULT_OUT_DIR = default_data_dir() / "v5" / "v5_3_issue18"
DEFAULT_CACHE_DIR = DEFAULT_OUT_DIR / "cache_gpu4pyscf_nodf"
DEFAULT_OUT_JSON = DEFAULT_OUT_DIR / "v5_3_issue18_crn_diag_full.json"

DEFAULT_TARGET_STEPS: tuple[str, ...] = (
    "graph_df_to_graph_76_ts0",
    "graph_76_to_graph_df_ts0",
)

# Exact CODATA 2018 physical constants for ideal-gas RRHO / Grimme qRRHO thermochemistry
_K_B_J_K: float = 1.380649e-23
_H_PLANCK_J_S: float = 6.62607015e-34
_C_CM_S: float = 2.99792458e10
_N_AVOGADRO: float = 6.02214076e23
_AMU_TO_KG: float = 1.66053906660e-27
_ANG_TO_M: float = 1.0e-10
_CAL_TO_J: float = 4.184
_R_J_MOL_K: float = _K_B_J_K * _N_AVOGADRO
_R_CAL_MOL_K: float = _R_J_MOL_K / _CAL_TO_J
_J_MOL_TO_KCAL_MOL: float = 1.0 / (1000.0 * _CAL_TO_J)
_EXP_UNDERFLOW_LN: float = -745.0

# Tighter geometric_tric repair parameters from Issue #18 spec
TIGHT_GRAD_RMS_TOL_EH_BOHR: float = 1.0e-4
TIGHT_GRAD_MAX_TOL_EH_BOHR: float = 3.0e-4
TIGHT_CONVERGENCE_ENERGY_EH: float = 1.0e-6
TIGHT_CONVERGENCE_DRMS_BOHR: float = 1.2e-3
TIGHT_CONVERGENCE_DMAX_BOHR: float = 1.8e-3
DEFAULT_MODE2_DISPLACEMENT_ANG: float = 0.08

GRID_SENSITIVITY_SPECS: tuple[tuple[str, int, float], ...] = (
    ("g2_t8", 2, 1.0e-8),
    ("g3_t8", 3, 1.0e-8),
    ("g4_t8", 4, 1.0e-8),
    ("g3_t10", 3, 1.0e-10),
)

_RAW_COORD_KEYS: frozenset[str] = frozenset(
    {
        "coords_ang",
        "r_coords_ang",
        "p_coords_ang",
        "ts_coords_ang",
        "r_coords_dft_ang",
        "p_coords_dft_ang",
        "ts_coords_dft_ang",
        "v1_mw_unit",
        "v2_mw_unit",
        "v2_cart_unit",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_float_list(spec: str) -> tuple[float, ...]:
    vals = [float(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated float list, got {spec!r}")
    for v in vals:
        if (not math.isfinite(v)) or v <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0 K, got {v!r}")
    return tuple(vals)


def _parse_str_list(spec: str) -> tuple[str, ...]:
    vals = [tok.strip() for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated string list, got {spec!r}")
    return tuple(vals)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _strip_raw_coords(obj: Any) -> Any:
    """Recursively drop bulky coordinate / mode vector arrays for compact evidence JSON."""
    if isinstance(obj, dict):
        return {k: _strip_raw_coords(v) for k, v in obj.items() if k not in _RAW_COORD_KEYS}
    if isinstance(obj, list):
        return [_strip_raw_coords(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# 1. Exact ideal-gas RRHO & Grimme (2012) quasi-RRHO thermochemistry
# ---------------------------------------------------------------------------
def compute_rrho_thermochemistry(
    atomic_numbers: Sequence[int] | np.ndarray,
    coords_ang: np.ndarray,
    freqs_cm1: Sequence[float] | np.ndarray,
    *,
    uhf: int,
    temperatures_k: Sequence[float] = (298.15, 600.0, 1000.0),
    is_ts: bool = False,
    pressure_pa: float = 101325.0,
    symmetry_number: int = 1,
    qrrho_cutoff_cm1: float = 100.0,
    b_av_kg_m2: float = 1.0e-44,
) -> dict[str, Any]:
    """Compute ideal-gas RRHO and Grimme (2012) quasi-RRHO thermochemistry.

    Parameters
    ----------
    atomic_numbers:
        Atomic numbers ``Z`` of shape ``(N,)``.
    coords_ang:
        Molecular Cartesian geometry in Ångström of shape ``(N, 3)``.
    freqs_cm1:
        Signed internal harmonic vibrational frequencies in ``cm^-1`` (negative = imaginary).
        All non-positive frequencies (``<= 0``) are excluded from the vibrational sums (for a
        strict index-1 transition state this skips the single reaction-coordinate imaginary mode).
    uhf:
        Explicit number of unpaired electrons (``multiplicity = uhf + 1``); electronic spin
        entropy ``S_elec = R ln(uhf + 1)`` is included explicitly.
    temperatures_k:
        Positive temperatures in Kelvin.
    is_ts:
        Whether the stationary point is a transition state (used for mode-count diagnostics).
    pressure_pa:
        Standard-state pressure in Pascal (default ``101325.0 Pa`` = 1 atm).
    symmetry_number:
        External rotational symmetry number ``sigma >= 1`` (default ``1``).
    qrrho_cutoff_cm1:
        Grimme (2012) free-rotor interpolation cutoff ``omega_0`` in ``cm^-1`` (default ``100.0``).
    b_av_kg_m2:
        Grimme (2012) average molecular moment of inertia ``B_av`` in ``kg m^2``
        (default ``1e-44 kg m^2``).
    """
    if isinstance(uhf, bool) or int(uhf) < 0:
        raise ValueError(f"uhf must be a non-negative int (not bool), got {uhf!r}")
    uhf_i = int(uhf)
    if isinstance(symmetry_number, bool) or int(symmetry_number) < 1:
        raise ValueError(f"symmetry_number must be an integer >= 1, got {symmetry_number!r}")
    sigma = int(symmetry_number)
    if (not math.isfinite(float(pressure_pa))) or float(pressure_pa) <= 0.0:
        raise ValueError(f"pressure_pa must be finite and > 0, got {pressure_pa!r}")
    if (not math.isfinite(float(qrrho_cutoff_cm1))) or float(qrrho_cutoff_cm1) <= 0.0:
        raise ValueError(f"qrrho_cutoff_cm1 must be finite and > 0, got {qrrho_cutoff_cm1!r}")
    if (not math.isfinite(float(b_av_kg_m2))) or float(b_av_kg_m2) <= 0.0:
        raise ValueError(f"b_av_kg_m2 must be finite and > 0, got {b_av_kg_m2!r}")

    temps = [float(t) for t in temperatures_k]
    if not temps:
        raise ValueError("temperatures_k must be non-empty.")
    for t in temps:
        if (not math.isfinite(t)) or t <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0 K, got {t!r}")

    z = np.asarray(atomic_numbers, dtype=np.int32).ravel()
    n_atoms = int(len(z))
    if n_atoms < 1:
        raise ValueError("atomic_numbers must be non-empty.")
    coords = np.asarray(coords_ang, dtype=np.float64).reshape(n_atoms, 3)
    if not bool(np.all(np.isfinite(coords))):
        raise ValueError("coords_ang must be finite.")

    masses_amu = np.array([ATOMIC_MASS_AMU.get(int(zi), float(zi) * 2.0) for zi in z], dtype=np.float64)
    masses_kg = masses_amu * _AMU_TO_KG
    total_mass_amu = float(np.sum(masses_amu))
    total_mass_kg = float(np.sum(masses_kg))

    # Principal moments of inertia in kg * m^2 around center of mass
    com_ang = np.sum(masses_amu[:, None] * coords, axis=0) / total_mass_amu
    rel_m = (coords - com_ang[None, :]) * _ANG_TO_M
    inertia = np.zeros((3, 3), dtype=np.float64)
    for mi, ri in zip(masses_kg, rel_m, strict=True):
        r2 = float(np.dot(ri, ri))
        inertia += mi * (r2 * np.eye(3, dtype=np.float64) - np.outer(ri, ri))
    inertia = 0.5 * (inertia + inertia.T)
    evals_i = np.maximum(np.linalg.eigvalsh(inertia), 0.0)
    evals_i.sort()  # I_1 <= I_2 <= I_3

    if n_atoms == 1 or evals_i[2] <= 1.0e-55:
        rotor_type = "monatomic"
        rot_temps_k: list[float] = []
        expected_int_dof = 0
    elif evals_i[0] <= 1.0e-8 * evals_i[2]:
        rotor_type = "linear"
        i_lin = float(0.5 * (evals_i[1] + evals_i[2]))
        rot_temps_k = [float((_H_PLANCK_J_S ** 2) / (8.0 * (math.pi ** 2) * i_lin * _K_B_J_K))]
        expected_int_dof = max(0, 3 * n_atoms - 5)
    else:
        rotor_type = "nonlinear"
        rot_temps_k = [
            float((_H_PLANCK_J_S ** 2) / (8.0 * (math.pi ** 2) * float(ia) * _K_B_J_K))
            for ia in evals_i
        ]
        expected_int_dof = max(0, 3 * n_atoms - 6)

    # Filter vibrational modes: keep finite strictly positive frequencies
    raw_freqs = np.asarray(freqs_cm1, dtype=np.float64).ravel()
    finite_freqs = [float(f) for f in raw_freqs if math.isfinite(float(f))]
    imag_freqs = sorted([f for f in finite_freqs if f <= 0.0])
    real_freqs = sorted([f for f in finite_freqs if f > 0.0])

    mode_warnings: list[str] = []
    if is_ts and len(imag_freqs) != 1:
        mode_warnings.append(
            f"TS thermochemistry expected 1 imaginary mode, observed {len(imag_freqs)} ({imag_freqs[:4]})."
        )
    if (not is_ts) and len(imag_freqs) > 0:
        mode_warnings.append(
            f"Minimum thermochemistry observed {len(imag_freqs)} non-positive mode(s) ({imag_freqs[:4]}), excluded from RRHO."
        )
    if expected_int_dof > 0 and len(finite_freqs) < expected_int_dof:
        mode_warnings.append(
            f"Incomplete harmonic spectrum: {len(finite_freqs)} finite modes < expected {expected_int_dof} internal DOFs."
        )

    # Vibrational temperatures theta_k = h c nu_k / k_B (K)
    theta_vib_k = [(_H_PLANCK_J_S * _C_CM_S * nu) / _K_B_J_K for nu in real_freqs]
    zpe_j_mol = 0.5 * _R_J_MOL_K * sum(theta_vib_k)
    zpe_kcal = float(zpe_j_mol * _J_MOL_TO_KCAL_MOL)
    zpe_eh = float(zpe_kcal / HARTREE_TO_KCAL_MOL)

    g_el = uhf_i + 1
    s_elec_j = _R_J_MOL_K * math.log(float(g_el))
    s_elec_cal_k = float(s_elec_j / _CAL_TO_J)

    omega0 = float(qrrho_cutoff_cm1)
    b_av = float(b_av_kg_m2)

    by_temp: dict[str, dict[str, Any]] = {}
    for t in temps:
        t_lbl = f"{t:.2f}"
        rt_j = _R_J_MOL_K * t

        # Translational (Sackur-Tetrode ideal gas at P)
        q_trans = (
            ((2.0 * math.pi * total_mass_kg * _K_B_J_K * t) / (_H_PLANCK_J_S ** 2)) ** 1.5
            * (_K_B_J_K * t / float(pressure_pa))
        )
        e_trans_j = 1.5 * rt_j
        pv_j = rt_j
        s_trans_j = _R_J_MOL_K * (math.log(q_trans) + 2.5)

        # Rotational (rigid rotor)
        if rotor_type == "monatomic":
            e_rot_j = 0.0
            s_rot_j = 0.0
            q_rot = 1.0
        elif rotor_type == "linear":
            q_rot = t / (float(sigma) * rot_temps_k[0])
            e_rot_j = rt_j
            s_rot_j = _R_J_MOL_K * (math.log(q_rot) + 1.0)
        else:
            q_rot = (math.sqrt(math.pi) / float(sigma)) * math.sqrt(
                (t ** 3) / (rot_temps_k[0] * rot_temps_k[1] * rot_temps_k[2])
            )
            e_rot_j = 1.5 * rt_j
            s_rot_j = _R_J_MOL_K * (math.log(q_rot) + 1.5)

        # Vibrational (standard harmonic RRHO + Grimme 2012 quasi-RRHO entropy damping)
        e_vib_j = 0.0
        s_vib_rrho_j = 0.0
        s_vib_qrrho_j = 0.0
        for nu_cm1, th_k in zip(real_freqs, theta_vib_k, strict=True):
            x = th_k / t
            if x < 700.0:
                expm1_x = math.expm1(x)
                therm_occ = 1.0 / expm1_x
                s_h_mode = _R_J_MOL_K * (x * therm_occ - math.log(-math.expm1(-x)))
            else:
                therm_occ = 0.0
                s_h_mode = 0.0
            e_vib_j += _R_J_MOL_K * th_k * (0.5 + therm_occ)
            s_vib_rrho_j += s_h_mode

            # Grimme (2012) free-rotor entropy & Head-Gordon damping weight
            mu_k = _H_PLANCK_J_S / (8.0 * (math.pi ** 2) * _C_CM_S * nu_cm1)
            mu_prime = (mu_k * b_av) / (mu_k + b_av)
            s_rot_mode = _R_J_MOL_K * (
                0.5 + 0.5 * math.log((8.0 * (math.pi ** 3) * mu_prime * _K_B_J_K * t) / (_H_PLANCK_J_S ** 2))
            )
            w_damp = 1.0 / (1.0 + (omega0 / nu_cm1) ** 4)
            s_vib_qrrho_j += w_damp * s_h_mode + (1.0 - w_damp) * s_rot_mode

        h_corr_j = e_trans_j + pv_j + e_rot_j + e_vib_j
        s_tot_rrho_j = s_trans_j + s_rot_j + s_vib_rrho_j + s_elec_j
        s_tot_qrrho_j = s_trans_j + s_rot_j + s_vib_qrrho_j + s_elec_j
        g_corr_rrho_j = h_corr_j - t * s_tot_rrho_j
        g_corr_qrrho_j = h_corr_j - t * s_tot_qrrho_j

        h_corr_kcal = float(h_corr_j * _J_MOL_TO_KCAL_MOL)
        g_corr_rrho_kcal = float(g_corr_rrho_j * _J_MOL_TO_KCAL_MOL)
        g_corr_qrrho_kcal = float(g_corr_qrrho_j * _J_MOL_TO_KCAL_MOL)
        by_temp[t_lbl] = {
            "temperature_k": t,
            "h_corr_kcal_mol": h_corr_kcal,
            "h_corr_eh": float(h_corr_kcal / HARTREE_TO_KCAL_MOL),
            "s_rrho_cal_mol_k": float(s_tot_rrho_j / _CAL_TO_J),
            "s_qrrho_cal_mol_k": float(s_tot_qrrho_j / _CAL_TO_J),
            "g_corr_rrho_kcal_mol": g_corr_rrho_kcal,
            "g_corr_rrho_eh": float(g_corr_rrho_kcal / HARTREE_TO_KCAL_MOL),
            "g_corr_qrrho_kcal_mol": g_corr_qrrho_kcal,
            "g_corr_qrrho_eh": float(g_corr_qrrho_kcal / HARTREE_TO_KCAL_MOL),
            "ts_corr_rrho_kcal_mol": float((t * s_tot_rrho_j) * _J_MOL_TO_KCAL_MOL),
            "ts_corr_qrrho_kcal_mol": float((t * s_tot_qrrho_j) * _J_MOL_TO_KCAL_MOL),
            "components": {
                "e_trans_kcal_mol": float(e_trans_j * _J_MOL_TO_KCAL_MOL),
                "pv_rt_kcal_mol": float(pv_j * _J_MOL_TO_KCAL_MOL),
                "e_rot_kcal_mol": float(e_rot_j * _J_MOL_TO_KCAL_MOL),
                "e_vib_kcal_mol": float(e_vib_j * _J_MOL_TO_KCAL_MOL),
                "e_vib_thermal_only_kcal_mol": float((e_vib_j - zpe_j_mol) * _J_MOL_TO_KCAL_MOL),
                "s_trans_cal_mol_k": float(s_trans_j / _CAL_TO_J),
                "s_rot_cal_mol_k": float(s_rot_j / _CAL_TO_J),
                "s_elec_cal_mol_k": s_elec_cal_k,
                "s_vib_rrho_cal_mol_k": float(s_vib_rrho_j / _CAL_TO_J),
                "s_vib_qrrho_cal_mol_k": float(s_vib_qrrho_j / _CAL_TO_J),
                "q_trans": float(q_trans),
                "q_rot": float(q_rot),
            },
        }

    return {
        "model": "ideal_gas_rrho_and_grimme_2012_qrrho",
        "pressure_pa": float(pressure_pa),
        "symmetry_number": sigma,
        "uhf": uhf_i,
        "multiplicity": g_el,
        "rotor_type": rotor_type,
        "total_mass_amu": total_mass_amu,
        "principal_moments_kg_m2": [float(v) for v in evals_i],
        "rotational_temperatures_k": rot_temps_k,
        "qrrho_cutoff_cm1": omega0,
        "qrrho_b_av_kg_m2": b_av,
        "is_ts": bool(is_ts),
        "n_real_modes": len(real_freqs),
        "n_imaginary_excluded": len(imag_freqs),
        "imaginary_freqs_cm1": imag_freqs,
        "min_real_freq_cm1": float(real_freqs[0]) if real_freqs else None,
        "zpe_kcal_mol": zpe_kcal,
        "zpe_eh": zpe_eh,
        "warnings": mode_warnings,
        "by_temperature_k": by_temp,
    }


# ---------------------------------------------------------------------------
# 2. Mode character analysis & mode-following displacement helpers
# ---------------------------------------------------------------------------
def analyze_mode_character(
    atomic_numbers: Sequence[int] | np.ndarray,
    coords_ang: np.ndarray,
    v_mw: np.ndarray,
    *,
    covalent_scale: float = 1.25,
) -> dict[str, Any]:
    """Characterize a mass-weighted normal mode (atom weights, H fraction, bond-stretch vs torsion)."""
    z = np.asarray(atomic_numbers, dtype=np.int32).ravel()
    n = int(len(z))
    coords = np.asarray(coords_ang, dtype=np.float64).reshape(n, 3)
    vmw = np.asarray(v_mw, dtype=np.float64).reshape(n, 3)
    vmw_nrm = float(np.linalg.norm(vmw))
    if vmw_nrm > 1.0e-15:
        vmw = vmw / vmw_nrm

    masses_au = atomic_masses_au(z)
    v_cart = mw_mode_to_cart(
        vmw,
        coords,
        masses_au,
        project_cart_tr=True,
        normalize=True,
        canonicalize_sign=True,
    )

    mw_atom_weights = np.sum(vmw * vmw, axis=-1)
    cart_atom_norms = np.linalg.norm(v_cart, axis=-1)
    cart_atom_weights = cart_atom_norms * cart_atom_norms
    is_h = z == 1

    # Project v_cart onto the linear subspace spanned by covalent bond-stretch vectors
    adj = covalent_adjacency(z, coords, scale=covalent_scale)
    bond_cols: list[np.ndarray] = []
    for i in range(n):
        for j in range(i + 1, n):
            if bool(adj[i, j]):
                diff = coords[j] - coords[i]
                dist = float(np.linalg.norm(diff))
                if dist > 1.0e-8:
                    col = np.zeros((n, 3), dtype=np.float64)
                    u = diff / dist
                    col[i] = -u
                    col[j] = +u
                    bond_cols.append(col.ravel())

    if bond_cols:
        mat = np.column_stack(bond_cols)
        u_mat, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
        rank = int(np.sum(s_vals > 1.0e-8 * max(float(s_vals[0]), 1.0)))
        if rank > 0:
            proj = u_mat[:, :rank] @ (u_mat[:, :rank].T @ v_cart.ravel())
            bond_stretch_frac = float(np.clip(np.dot(proj, proj), 0.0, 1.0))
        else:
            bond_stretch_frac = 0.0
    else:
        bond_stretch_frac = 0.0
    non_bond_frac = float(max(0.0, 1.0 - bond_stretch_frac))

    order = np.argsort(-cart_atom_norms)
    top_atoms = [
        {
            "atom_idx": int(i),
            "symbol": Z_TO_SYMBOL.get(int(z[i]), f"Z{int(z[i])}"),
            "z": int(z[i]),
            "mw_weight": round(float(mw_atom_weights[i]), 6),
            "cart_norm": round(float(cart_atom_norms[i]), 6),
            "cart_weight": round(float(cart_atom_weights[i]), 6),
        }
        for i in order[: min(6, n)]
    ]

    if non_bond_frac >= 0.80:
        character_label = "torsion_or_bending_soft_mode"
    elif bond_stretch_frac >= 0.50:
        character_label = "bond_stretch_coupled_mode"
    else:
        character_label = "mixed_stretch_bend_torsion_mode"

    return {
        "h_mw_weight_fraction": round(float(np.sum(mw_atom_weights[is_h])), 6),
        "heavy_mw_weight_fraction": round(float(np.sum(mw_atom_weights[~is_h])), 6),
        "h_cart_weight_fraction": round(float(np.sum(cart_atom_weights[is_h])), 6),
        "heavy_cart_weight_fraction": round(float(np.sum(cart_atom_weights[~is_h])), 6),
        "bond_stretch_fraction": round(bond_stretch_frac, 6),
        "non_bond_torsion_bend_fraction": round(non_bond_frac, 6),
        "character_label": character_label,
        "top_moving_atoms": top_atoms,
        "v2_cart_unit": v_cart.tolist(),
    }


def displace_along_mode_cart(
    coords_ang: np.ndarray,
    v_cart: np.ndarray,
    *,
    max_atom_shift_ang: float = DEFAULT_MODE2_DISPLACEMENT_ANG,
    sign: float = 1.0,
) -> np.ndarray:
    """Shift ``coords_ang`` along Cartesian mode ``v_cart`` with bounded max per-atom shift (zero COM)."""
    c = np.asarray(coords_ang, dtype=np.float64).copy()
    v = np.asarray(v_cart, dtype=np.float64).reshape(c.shape).copy()
    v -= np.mean(v, axis=0, keepdims=True)
    max_norm = float(np.max(np.linalg.norm(v, axis=-1)))
    if not math.isfinite(max_norm) or max_norm <= 1.0e-12:
        raise ValueError("Cannot displace along zero/non-finite mode vector.")
    disp = (float(sign) * float(max_atom_shift_ang) / max_norm) * v
    return c + disp


# ---------------------------------------------------------------------------
# 3. Budget-tracked oracle factory (strict try/finally close hygiene) & mock oracle
# ---------------------------------------------------------------------------
@dataclass
class _BudgetTracker:
    max_calls: int
    total_uncached_calls: int = 0
    total_hessian_calls: int = 0
    total_cache_hits: int = 0
    total_gpu_sec: float = 0.0
    per_oracle_accounting: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining_calls(self) -> int:
        return max(0, int(self.max_calls) - int(self.total_uncached_calls))

    def record(self, tag: str, oracle: QuantumOracle) -> dict[str, Any]:
        snap = _oracle_accounting_snapshot(oracle)
        acc = (
            dict(oracle.get_accounting())
            if callable(getattr(oracle, "get_accounting", None))
            else dict(snap)
        )
        calls = int(round(snap["total_calls"]))
        hess = int(round(snap["n_hessian_calls"]))
        hits = int(round(snap["n_cache_hits"]))
        gpu_s = float(acc.get("total_gpu_sec", snap["hessian_gpu_sec"] + snap["hvp_gpu_sec"]))
        self.total_uncached_calls += calls
        self.total_hessian_calls += hess
        self.total_cache_hits += hits
        self.total_gpu_sec += gpu_s
        entry = {"tag": tag, "accounting": acc}
        self.per_oracle_accounting.append(entry)
        return acc


class _Issue18MockOracle(QuantumOracle):
    """Lightweight analytical mock oracle for CPU/CI testing of Issue #18 diagnostics.

    Behaves as a double-well / harmonic-saddle model with configurable grid-dependent
    mode-2 curvature so tests can exercise both grid-noise resolution and ±v2 symmetry-breaking
    repair end-to-end without PySCF/GPU4PySCF.
    """

    name = "issue18_mock_dft"
    engine_track = "mock"

    def __init__(
        self,
        *,
        grid_level: int = 2,
        conv_tol: float = 1.0e-8,
        max_calls: int = 1000,
        reference_geoms: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
    ) -> None:
        self.grid_level = int(grid_level)
        self.conv_tol = float(conv_tol)
        self.max_calls = int(max_calls)
        self.total_calls = 0
        self.n_hessian_calls = 0
        self.n_cache_hits = 0
        self.closed = False
        # Map key -> (r_coords_ang, ts_coords_ang, p_coords_ang, ts_e_eh, HarmonicSaddleMockOracle)
        self._wells: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, HarmonicSaddleMockOracle]] = []
        for tag, (r_c, ts_c, p_c, e_ts) in (reference_geoms or {}).items():
            rc = np.asarray(r_c, dtype=np.float64).copy()
            tc = np.asarray(ts_c, dtype=np.float64).copy()
            pc = np.asarray(p_c, dtype=np.float64).copy()
            well = HarmonicSaddleMockOracle(rc, tc, pc)
            self._wells.append((str(tag), rc, tc, pc, float(e_ts), well))
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=PERIODIC_TABLE_ELEMENTS,
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            supports_analytic_hessian=True,
            supports_analytic_hvp=False,
            engine_track="mock",
        )

    def close(self) -> None:
        self.closed = True

    def get_accounting(self) -> dict[str, Any]:
        return {
            "engine_track": "mock",
            "engine_name": self.name,
            "grid_level": self.grid_level,
            "conv_tol": self.conv_tol,
            "total_calls": int(self.total_calls),
            "n_hessian_calls": int(self.n_hessian_calls),
            "n_hvp_calls": 0,
            "n_cache_hits": int(self.n_cache_hits),
            "total_gpu_sec": 0.0,
        }

    def get_provenance(self) -> dict[str, Any]:
        return {
            "engine_track": "mock",
            "engine_name": self.name,
            "method": f"mock_wb97x/def2-svp(g={self.grid_level})",
            "grid_level": self.grid_level,
            "conv_tol": self.conv_tol,
            "density_fit": False,
            "hessian_grid_response": True,
            "cross_fallback_allowed": False,
        }

    def _select_well(
        self, coords_ang: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, HarmonicSaddleMockOracle] | None:
        best: tuple[np.ndarray, np.ndarray, np.ndarray, float, HarmonicSaddleMockOracle] | None = None
        best_dist = float("inf")
        for _tag, rc, tc, pc, e_ts, well in self._wells:
            if rc.shape != coords_ang.shape:
                continue
            d = min(
                float(kabsch_rmsd(coords_ang, tc)),
                float(kabsch_rmsd(coords_ang, rc)),
                float(kabsch_rmsd(coords_ang, pc)),
            )
            if d < best_dist:
                best_dist = d
                best = (rc, tc, pc, e_ts, well)
        return best

    def _eval_energy_forces(self, mol: MoleculeInput) -> tuple[float, np.ndarray]:
        sel = self._select_well(mol.coords_ang)
        if sel is None:
            return -247.55, np.zeros((mol.n_atoms, 3), dtype=np.float64)
        _rc, tc, _pc, e_ts, well = sel
        e_ts_base, _ = well._eval_single(tc)
        e_raw, f_raw = well._eval_single(mol.coords_ang)
        return float(e_ts + (e_raw - e_ts_base)), np.asarray(f_raw, dtype=np.float64)

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        n_m = len(molecules)
        if self.total_calls + n_m > self.max_calls:
            raise OracleBudgetExceededError("Mock DFT call cap exceeded")
        self.total_calls += n_m
        es = np.empty(n_m, dtype=np.float64)
        s2 = np.empty(n_m, dtype=np.float64)
        fs: list[np.ndarray] = []
        for i, mol in enumerate(molecules):
            e_i, f_i = self._eval_energy_forces(mol)
            es[i] = e_i
            s2[i] = float(mol.exact_s2 + (0.005 if int(mol.uhf) > 0 else 0.0))
            fs.append(f_i)
        return OracleBatchResult(
            energies_eh=es,
            forces_eh_bohr=fs if want_forces else None,
            converged=np.ones(n_m, dtype=bool),
            s2_expectation=s2,
            calls_consumed=n_m,
        )

    def compute_hessian_cart(self, mol: MoleculeInput, *, grid_response: bool | None = None) -> HessianResult:
        _ = grid_response
        if self.total_calls + 1 > self.max_calls:
            raise OracleBudgetExceededError("Mock DFT Hessian cap exceeded")
        self.total_calls += 1
        self.n_hessian_calls += 1
        n = mol.n_atoms
        n_dof = 3 * n
        eps_bohr = 1.0e-3
        eps_ang = eps_bohr / BOHR_PER_ANGSTROM
        h_cart = np.zeros((n_dof, n_dof), dtype=np.float64)
        base = mol.coords_ang.copy()
        for k in range(n_dof):
            ai, ci = divmod(k, 3)
            cp = base.copy()
            cm = base.copy()
            cp[ai, ci] += eps_ang
            cm[ai, ci] -= eps_ang
            _, fp = self._eval_energy_forces(MoleculeInput(mol.atomic_numbers, cp, charge=mol.charge, uhf=mol.uhf))
            _, fm = self._eval_energy_forces(MoleculeInput(mol.atomic_numbers, cm, charge=mol.charge, uhf=mol.uhf))
            h_cart[:, k] = -(fp.ravel() - fm.ravel()) / (2.0 * eps_bohr)
        h_cart = 0.5 * (h_cart + h_cart.T)

        # Inject a soft -25 cm^-1 mode-2 artifact specifically at grid_level<=2 near the TS
        sel = self._select_well(mol.coords_ang)
        if sel is not None and self.grid_level <= 2:
            _rc, tc, _pc, _e_ts, _well = sel
            if float(kabsch_rmsd(mol.coords_ang, tc)) < 0.05:
                _hmw, evals, evecs_mw, freqs = diagonalize_cartesian_hessian_mw(
                    h_cart, mol.atomic_numbers, mol.coords_ang
                )
                if len(freqs) >= 2 and freqs[0] < -50.0:
                    evals_mod = evals.copy()
                    evals_mod[1] = -((-25.0 / AU_TO_CM1) ** 2)
                    masses = atomic_masses_au(mol.atomic_numbers)
                    sqrt_m3 = np.repeat(np.sqrt(masses), 3)
                    b = evecs_mw * sqrt_m3[:, None]
                    h_cart = (b * evals_mod) @ b.T
                    h_cart = 0.5 * (h_cart + h_cart.T)

        return HessianResult(
            hessian_cart_eh_bohr2=h_cart,
            converged=True,
            calls_consumed=1,
            method="analytic_mock",
            gpu_sec=0.0,
        )


OracleFactory = Callable[[int, float, int], QuantumOracle]


def _default_oracle_factory(
    *,
    oracle_kind: str,
    xc: str,
    basis: str,
    density_fit: bool,
    grid_response: bool,
    max_cycle: int,
    use_gpu: bool,
    cache_dir: Path | None,
    mock_refs: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
) -> OracleFactory:
    def _build(grid_level: int, conv_tol: float, remaining_calls: int) -> QuantumOracle:
        if oracle_kind == "mock":
            return _Issue18MockOracle(
                grid_level=int(grid_level),
                conv_tol=float(conv_tol),
                max_calls=int(remaining_calls),
                reference_geoms=mock_refs,
            )
        return PySCFDftOracle(
            xc=str(xc),
            basis=str(basis),
            grid_level=int(grid_level),
            use_gpu=bool(use_gpu),
            conv_tol=float(conv_tol),
            max_cycle=int(max_cycle),
            cache_dir=cache_dir,
            max_calls=int(remaining_calls),
            hessian_grid_response=bool(grid_response),
            density_fit=bool(density_fit),
        )

    return _build


@contextmanager
def _managed_oracle(
    factory: OracleFactory,
    tracker: _BudgetTracker,
    *,
    tag: str,
    grid_level: int,
    conv_tol: float,
    expected_track: str,
) -> Iterator[QuantumOracle]:
    oracle = factory(int(grid_level), float(conv_tol), tracker.remaining_calls)
    try:
        assert_single_engine_no_cross_fallback(oracle, expected_track=expected_track)
        yield oracle
    finally:
        try:
            tracker.record(tag, oracle)
        finally:
            if hasattr(oracle, "close") and callable(oracle.close):
                oracle.close()


# ---------------------------------------------------------------------------
# 4. Input loading & metadata resolution (read-only on V4 archives)
# ---------------------------------------------------------------------------
def _load_step_metadata(
    crn_doc: dict[str, Any],
    cert_doc: dict[str, Any],
    queue_doc: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Build step_id -> {atomic_numbers, charge, uhf, r_coords_init, p_coords_init, ts_coords_init, v1_mw_unit}."""
    meta: dict[str, dict[str, Any]] = {}

    # 1. From CRN discovery JSON
    steps_raw = crn_doc.get("steps", [])
    step_iter = steps_raw.values() if isinstance(steps_raw, dict) else steps_raw
    for st in step_iter:
        if not isinstance(st, dict) or "step_id" not in st:
            continue
        sid = str(st["step_id"])
        meta[sid] = {
            "atomic_numbers": st.get("atomic_numbers", st.get("z")),
            "charge": st.get("charge"),
            "uhf": st.get("uhf"),
            "r_coords_init": st.get("r_coords_ang"),
            "ts_coords_init": st.get("ts_coords_ang"),
            "p_coords_init": st.get("p_coords_ang"),
            "v1_mw_unit": st.get("v1_mw_unit"),
            "r_key": st.get("source_key", st.get("r_key")),
            "p_key": st.get("target_key", st.get("p_key")),
            "channel_key": st.get("channel_key"),
            "generation": st.get("generation", 1),
        }

    # 2. Enrich / fallback from CRN DFT queue JSON if supplied
    if queue_doc is not None and isinstance(queue_doc.get("candidates"), list):
        for cand in queue_doc["candidates"]:
            sid = str(cand["step_id"])
            cur = meta.setdefault(sid, {})
            if cur.get("atomic_numbers") is None:
                cur["atomic_numbers"] = cand.get("z", cand.get("atomic_numbers"))
            if cur.get("charge") is None:
                cur["charge"] = cand.get("charge")
            if cur.get("uhf") is None:
                cur["uhf"] = cand.get("uhf")
            for dst_k, src_k in (
                ("r_coords_init", "r_coords_ang"),
                ("ts_coords_init", "ts_coords_ang"),
                ("p_coords_init", "p_coords_ang"),
                ("v1_mw_unit", "v1_mw_unit"),
            ):
                if cur.get(dst_k) is None and cand.get(src_k) is not None:
                    cur[dst_k] = cand[src_k]

    # 3. Fallback atomic_numbers/charge/uhf from species table (by r_key) or reactant block
    species_map = crn_doc.get("species", {})
    reactant_blk = crn_doc.get("reactant", {})
    for row in cert_doc.get("certifications", []):
        sid = str(row["step_id"])
        cur = meta.setdefault(sid, {})
        rk = str(row.get("r_key", cur.get("r_key", "")))
        sp = species_map.get(rk, {}) if isinstance(species_map, dict) else {}
        if cur.get("atomic_numbers") is None:
            cur["atomic_numbers"] = (
                row.get("atomic_numbers")
                or sp.get("atomic_numbers")
                or reactant_blk.get("atomic_numbers")
            )
        if cur.get("charge") is None:
            cur["charge"] = (
                row.get("charge")
                if row.get("charge") is not None
                else (sp.get("charge") if sp.get("charge") is not None else reactant_blk.get("charge"))
            )
        if cur.get("uhf") is None:
            cur["uhf"] = (
                row.get("uhf")
                if row.get("uhf") is not None
                else (sp.get("uhf") if sp.get("uhf") is not None else reactant_blk.get("uhf"))
            )
        cur.setdefault("r_key", rk)
        cur.setdefault("p_key", str(row.get("p_key", "")))
        cur.setdefault("channel_key", str(row.get("channel_key", "")))
        cur.setdefault("generation", 1)

    return meta


def _require_electronic_state(meta: dict[str, Any], label: str) -> tuple[np.ndarray, float, int]:
    z_raw = meta.get("atomic_numbers")
    if z_raw is None:
        raise ValueError(f"{label}: missing atomic_numbers.")
    z = np.asarray(z_raw, dtype=np.int32).ravel()
    q_raw = meta.get("charge")
    u_raw = meta.get("uhf")
    if q_raw is None or isinstance(q_raw, bool) or not math.isfinite(float(q_raw)):
        raise ValueError(f"{label}: missing explicit finite charge (got {q_raw!r}).")
    if u_raw is None or isinstance(u_raw, bool) or int(u_raw) < 0:
        raise ValueError(f"{label}: missing explicit non-negative int uhf (got {u_raw!r}).")
    return z, float(q_raw), int(u_raw)


# ---------------------------------------------------------------------------
# 5. Part A: Soft-mode sensitivity, ±v2 repair, and strict certification
# ---------------------------------------------------------------------------
def _eval_sp_and_hessian(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    hessian_method: str,
    grid_response: bool,
) -> dict[str, Any]:
    """Run SP (E, F, <S^2>) and full Hessian at a frozen geometry."""
    e_eh, f_arr, ok_sp, s2_val = oracle.evaluate_one(mol, want_forces=True)
    if (not ok_sp) or f_arr is None or (not math.isfinite(float(e_eh))):
        return {
            "sp_converged": False,
            "hessian_converged": False,
            "energy_eh": None,
            "grad_rms_meh": None,
            "grad_max_meh": None,
            "s2_expectation": None,
            "spin_contamination": None,
            "freqs_cm1": [],
            "evecs_mw": None,
            "nu1_cm1": None,
            "nu2_cm1": None,
            "nu3_cm1": None,
            "n_imag": None,
            "is_index1": False,
            "curvature_unconfirmed": True,
            "hessian_method_used": "",
        }
    f_np = np.asarray(f_arr, dtype=np.float64).reshape(mol.n_atoms, 3)
    g_rms_meh = float(np.sqrt(np.mean(f_np * f_np)) * 1000.0)
    g_max_meh = float(np.max(np.abs(f_np)) * 1000.0)
    s2_f = float(s2_val) if (s2_val is not None and math.isfinite(float(s2_val))) else float("nan")
    s2_contam = float(s2_f - mol.exact_s2) if math.isfinite(s2_f) else float("nan")

    _, _evals, evecs_mw, freqs_cm1, h_ok, _hc, m_used, _err = compute_hessian_mw_for_oracle(
        oracle,
        mol,
        hessian_method=hessian_method,
        grid_response=grid_response,
    )
    masses_au = atomic_masses_au(mol.atomic_numbers)
    d_int = int(project_tr_rot_basis(mol.coords_ang * BOHR_PER_ANGSTROM, masses_au).shape[1])
    full_curv = bool(h_ok and is_full_space_curvature(freqs_cm1, d_int, m_used))
    freqs_list = [float(x) for x in freqs_cm1] if h_ok else []
    nu1 = freqs_list[0] if len(freqs_list) >= 1 else None
    nu2 = freqs_list[1] if len(freqs_list) >= 2 else None
    nu3 = freqs_list[2] if len(freqs_list) >= 3 else None
    n_imag = int(sum(1 for x in freqs_list if x < 0.0)) if full_curv else None
    is_idx1 = bool(
        full_curv
        and nu1 is not None
        and nu1 < -50.0
        and (d_int == 1 or (nu2 is not None and nu2 > 0.0))
        and n_imag == 1
    )
    return {
        "sp_converged": True,
        "hessian_converged": bool(h_ok),
        "energy_eh": float(e_eh),
        "grad_rms_meh": g_rms_meh,
        "grad_max_meh": g_max_meh,
        "s2_expectation": s2_f if math.isfinite(s2_f) else None,
        "spin_contamination": s2_contam if math.isfinite(s2_contam) else None,
        "freqs_cm1": freqs_list,
        "evecs_mw": evecs_mw if (h_ok and evecs_mw.ndim == 2) else None,
        "nu1_cm1": nu1,
        "nu2_cm1": nu2,
        "nu3_cm1": nu3,
        "n_imag": n_imag,
        "is_index1": is_idx1,
        "curvature_unconfirmed": not full_curv,
        "hessian_method_used": str(m_used),
    }


def _run_tight_ts_opt(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    *,
    optimizer: str,
    hessian_method: str,
    grid_response: bool,
    max_steps: int,
    v4_ts_coords_ang: np.ndarray,
    v4_ts_energy_eh: float | None,
    v1_mw_ref: np.ndarray | None,
    attempt_name: str,
    grid_level: int,
    conv_tol: float,
    displacement_sign: float | None = None,
    displacement_max_ang: float = 0.0,
) -> dict[str, Any]:
    """Run tighter TS optimization and summarize curvature, gradient, energy, and v1 overlap."""
    t0 = time.monotonic()
    opt_mode = str(optimizer).lower().strip()
    try:
        if opt_mode == "geometric_tric":
            prfo, m_used = _geometric_tric_optimize_saddle(
                oracle,
                mol_init,
                hessian_method=hessian_method,
                grid_response=grid_response,
                max_steps=int(max_steps),
                grad_rms_tol=TIGHT_GRAD_RMS_TOL_EH_BOHR,
                grad_max_tol=TIGHT_GRAD_MAX_TOL_EH_BOHR,
                trust_bohr_init=0.08,
                trust_max=0.25,
                ts_nu2_min_cm1=0.0,
                final_hessian_on_fail=False,
                convergence_energy=TIGHT_CONVERGENCE_ENERGY_EH,
                convergence_drms=TIGHT_CONVERGENCE_DRMS_BOHR,
                convergence_dmax=TIGHT_CONVERGENCE_DMAX_BOHR,
            )
        else:
            prfo, m_used = _prfo_optimize_saddle_pluggable(
                oracle,
                mol_init,
                hessian_method=hessian_method,
                hessian_fn=None,
                seed_hessian_mw=None,
                seed_vecs_mw=v1_mw_ref[:, None] if v1_mw_ref is not None else None,
                n_lanczos=14,
                use_analytic_hvp=False,
                grid_response=grid_response,
                max_steps=int(max_steps),
                grad_rms_tol=TIGHT_GRAD_RMS_TOL_EH_BOHR,
                grad_max_tol=TIGHT_GRAD_MAX_TOL_EH_BOHR,
                trust_bohr_init=0.08,
                recompute_hessian_every=12,
                eps_bohr=2.0e-3,
                ts_nu2_min_cm1=0.0,
                optimizer=opt_mode,
                final_hessian_on_fail=False,
            )
    except OracleBudgetExceededError:
        return {
            "attempt_name": attempt_name,
            "grid_level": int(grid_level),
            "conv_tol": float(conv_tol),
            "optimizer": opt_mode,
            "displacement_sign": displacement_sign,
            "displacement_max_ang": float(displacement_max_ang),
            "budget_exhausted": True,
            "converged": False,
            "is_index1": False,
            "wall_sec": round(time.monotonic() - t0, 2),
        }

    masses_au = atomic_masses_au(mol_init.atomic_numbers)
    d_int = int(project_tr_rot_basis(prfo.coords_ang * BOHR_PER_ANGSTROM, masses_au).shape[1])
    full_curv = bool(prfo.converged and is_full_space_curvature(prfo.freqs_cm1, d_int, m_used))
    strict_idx1 = bool(
        prfo.converged
        and full_curv
        and prfo.is_index1_saddle
        and math.isfinite(float(prfo.nu1_cm1))
        and float(prfo.nu1_cm1) < -50.0
        and (d_int == 1 or (math.isfinite(float(prfo.nu2_cm1)) and float(prfo.nu2_cm1) > 0.0))
    )

    v1_overlap: float | None = None
    if v1_mw_ref is not None and prfo.evecs_mw.ndim == 2 and prfo.evecs_mw.shape[1] >= 1:
        v1_new = prfo.evecs_mw[:, 0]
        nrm_new = float(np.linalg.norm(v1_new))
        nrm_ref = float(np.linalg.norm(v1_mw_ref))
        if nrm_new > 1.0e-12 and nrm_ref > 1.0e-12:
            v1_overlap = float(abs(np.dot(v1_new / nrm_new, v1_mw_ref / nrm_ref)))

    delta_e_kcal: float | None = None
    if v4_ts_energy_eh is not None and math.isfinite(float(prfo.energy_eh)):
        delta_e_kcal = float((float(prfo.energy_eh) - float(v4_ts_energy_eh)) * HARTREE_TO_KCAL_MOL)

    freqs_list = [float(x) for x in prfo.freqs_cm1]
    return {
        "attempt_name": attempt_name,
        "grid_level": int(grid_level),
        "conv_tol": float(conv_tol),
        "optimizer": opt_mode,
        "displacement_sign": displacement_sign,
        "displacement_max_ang": float(displacement_max_ang),
        "budget_exhausted": bool(getattr(prfo, "budget_exhausted", False)),
        "converged": bool(prfo.converged),
        "is_index1": strict_idx1,
        "curvature_unconfirmed": not full_curv,
        "nu1_cm1": _opt_float(prfo.nu1_cm1),
        "nu2_cm1": _opt_float(prfo.nu2_cm1),
        "nu3_cm1": float(freqs_list[2]) if len(freqs_list) >= 3 else None,
        "n_imag": int(prfo.n_imag),
        "freqs_cm1": freqs_list,
        "grad_rms_meh": _opt_float(prfo.grad_rms_eh_bohr * 1000.0),
        "grad_max_meh": _opt_float(prfo.grad_max_eh_bohr * 1000.0),
        "energy_eh": _opt_float(prfo.energy_eh),
        "delta_e_vs_v4_kcal_mol": delta_e_kcal,
        "spin_contamination": _opt_float(prfo.spin_contamination),
        "v1_overlap_abs": v1_overlap,
        "rmsd_vs_v4_ts_ang": round(kabsch_rmsd(prfo.coords_ang, v4_ts_coords_ang), 6),
        "steps_done": int(prfo.steps_done),
        "oracle_calls": int(prfo.oracle_calls),
        "hessian_method_used": str(m_used),
        "wall_sec": round(time.monotonic() - t0, 2),
        "ts_coords_ang": np.asarray(prfo.coords_ang, dtype=np.float64).tolist(),
    }


def diagnose_and_repair_root_edges(
    *,
    target_step_ids: Sequence[str],
    cert_rows_by_id: Mapping[str, dict[str, Any]],
    step_meta: Mapping[str, dict[str, Any]],
    oracle_factory: OracleFactory,
    tracker: _BudgetTracker,
    expected_track: str,
    optimizer: str,
    endpoint_optimizer: str,
    hessian_method: str,
    grid_response: bool,
    max_opt_steps: int,
    connectivity_steps: int,
    mode2_disp_ang: float,
    temperatures_k: tuple[float, ...],
    qrrho_cutoff_cm1: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run Part A grid sensitivity, mode-2 analysis, targeted repair, and strict certification."""
    per_edge_results: dict[str, Any] = {}
    repaired_cert_rows: dict[str, dict[str, Any]] = {}

    for sid in target_step_ids:
        if sid not in cert_rows_by_id:
            raise KeyError(f"Target root-incident step_id {sid!r} not found in certified JSON.")
        v4_row = cert_rows_by_id[sid]
        meta = step_meta.get(sid, {})
        z, q, uhf = _require_electronic_state(meta, sid)
        n = int(len(z))

        ts_v4_raw = v4_row.get("ts_coords_dft_ang") or meta.get("ts_coords_init")
        r_init_raw = meta.get("r_coords_init") or v4_row.get("r_coords_dft_ang")
        p_init_raw = meta.get("p_coords_init") or v4_row.get("p_coords_dft_ang")
        if ts_v4_raw is None or r_init_raw is None or p_init_raw is None:
            raise ValueError(f"Step {sid!r} missing required TS/R/P coordinates.")
        ts_v4 = np.asarray(ts_v4_raw, dtype=np.float64).reshape(n, 3)
        r_init = np.asarray(r_init_raw, dtype=np.float64).reshape(n, 3)
        p_init = np.asarray(p_init_raw, dtype=np.float64).reshape(n, 3)
        mol_ts_v4 = MoleculeInput(z, ts_v4, charge=q, uhf=uhf)
        v4_e_ts = _opt_float(v4_row.get("ts_energy_eh"))

        print(
            f"=== [Part A] Diagnosing root-incident edge {sid} (rank={v4_row.get('priority_rank')}, "
            f"v4 nu1={v4_row.get('ts_nu1_cm1')}, nu2={v4_row.get('ts_nu2_cm1')}) ===",
            flush=True,
        )

        # (i) Grid & SCF tolerance sensitivity at frozen V4 TS geometry
        grid_matrix: list[dict[str, Any]] = []
        v1_mw_ref: np.ndarray | None = None
        v2_cart_ref: np.ndarray | None = None
        baseline_mode2_char: dict[str, Any] | None = None

        for g_tag, g_lvl, c_tol in GRID_SENSITIVITY_SPECS:
            if tracker.remaining_calls <= 0:
                grid_matrix.append(
                    {
                        "label": g_tag,
                        "grid_level": g_lvl,
                        "conv_tol": c_tol,
                        "budget_exhausted": True,
                    }
                )
                continue
            with _managed_oracle(
                oracle_factory,
                tracker,
                tag=f"partA_grid_{sid}_{g_tag}",
                grid_level=g_lvl,
                conv_tol=c_tol,
                expected_track=expected_track,
            ) as ora:
                try:
                    ev = _eval_sp_and_hessian(
                        ora, mol_ts_v4, hessian_method=hessian_method, grid_response=grid_response
                    )
                    mode2_char: dict[str, Any] | None = None
                    evecs = ev.pop("evecs_mw", None)
                    if evecs is not None and evecs.ndim == 2 and evecs.shape[1] >= 1:
                        if v1_mw_ref is None:
                            v1_mw_ref = evecs[:, 0].copy()
                        if evecs.shape[1] >= 2:
                            mode2_char = analyze_mode_character(z, ts_v4, evecs[:, 1])
                            if v2_cart_ref is None:
                                v2_cart_ref = np.asarray(mode2_char["v2_cart_unit"], dtype=np.float64).reshape(
                                    n, 3
                                )
                                baseline_mode2_char = mode2_char
                    entry = {
                        "label": g_tag,
                        "grid_level": g_lvl,
                        "conv_tol": c_tol,
                        "budget_exhausted": False,
                        **ev,
                        "v2_mode_character": mode2_char,
                    }
                except OracleBudgetExceededError:
                    entry = {
                        "label": g_tag,
                        "grid_level": g_lvl,
                        "conv_tol": c_tol,
                        "budget_exhausted": True,
                    }
            grid_matrix.append(entry)
            print(
                f"  [grid {g_tag}] nu1={entry.get('nu1_cm1')} nu2={entry.get('nu2_cm1')} "
                f"nu3={entry.get('nu3_cm1')} grms={entry.get('grad_rms_meh')} "
                f"idx1={entry.get('is_index1')}",
                flush=True,
            )

        # Classify grid noise vs genuine soft mode
        g2_entry = next((g for g in grid_matrix if g["label"] == "g2_t8"), {})
        finer_entries = [g for g in grid_matrix if g["label"] != "g2_t8" and not g.get("budget_exhausted")]
        g2_nu2 = _opt_float(g2_entry.get("nu2_cm1"))
        finer_nu2s = [_opt_float(g.get("nu2_cm1")) for g in finer_entries]
        finer_nu2s_clean = [x for x in finer_nu2s if x is not None]
        if g2_nu2 is not None and g2_nu2 > 0.0:
            grid_classification = "already_index1_at_baseline_grid2"
        elif finer_nu2s_clean and all(x > 0.0 for x in finer_nu2s_clean):
            grid_classification = "xc_grid_noise_resolved_on_finer_grid"
        elif finer_nu2s_clean and any(x > 0.0 for x in finer_nu2s_clean):
            grid_classification = "marginal_grid_sensitive_soft_mode"
        elif finer_nu2s_clean and all(x <= 0.0 for x in finer_nu2s_clean):
            grid_classification = "persistent_negative_nu2_genuine_soft_mode_or_higher_order_saddle"
        else:
            grid_classification = "inconclusive_grid_eval_failed"

        # (ii) Targeted TS repair ladder
        repair_attempts: list[dict[str, Any]] = []

        def _do_attempt(
            attempt_name: str,
            start_coords: np.ndarray,
            g_lvl: int,
            c_tol: float,
            disp_sign: float | None = None,
            disp_ang: float = 0.0,
        ) -> dict[str, Any]:
            if tracker.remaining_calls <= 0:
                res = {
                    "attempt_name": attempt_name,
                    "grid_level": g_lvl,
                    "conv_tol": c_tol,
                    "optimizer": optimizer,
                    "displacement_sign": disp_sign,
                    "displacement_max_ang": disp_ang,
                    "budget_exhausted": True,
                    "converged": False,
                    "is_index1": False,
                }
                repair_attempts.append(res)
                return res
            mol_start = MoleculeInput(z, start_coords, charge=q, uhf=uhf)
            with _managed_oracle(
                oracle_factory,
                tracker,
                tag=f"partA_repair_{sid}_{attempt_name}",
                grid_level=g_lvl,
                conv_tol=c_tol,
                expected_track=expected_track,
            ) as ora:
                res = _run_tight_ts_opt(
                    ora,
                    mol_start,
                    optimizer=optimizer,
                    hessian_method=hessian_method,
                    grid_response=grid_response,
                    max_steps=max_opt_steps,
                    v4_ts_coords_ang=ts_v4,
                    v4_ts_energy_eh=v4_e_ts,
                    v1_mw_ref=v1_mw_ref,
                    attempt_name=attempt_name,
                    grid_level=g_lvl,
                    conv_tol=c_tol,
                    displacement_sign=disp_sign,
                    displacement_max_ang=disp_ang,
                )
            repair_attempts.append(res)
            print(
                f"  [repair {attempt_name}] conv={res.get('converged')} idx1={res.get('is_index1')} "
                f"nu1={res.get('nu1_cm1')} nu2={res.get('nu2_cm1')} grms={res.get('grad_rms_meh')} "
                f"dE={res.get('delta_e_vs_v4_kcal_mol')} overlap={res.get('v1_overlap_abs')}",
                flush=True,
            )
            return res

        # 1. Tighter geometric_tric at grid=2 and grid=3 from v4 TS
        att_g2 = _do_attempt("tight_g2", ts_v4, 2, 1.0e-8)
        att_g3 = _do_attempt("tight_g3", ts_v4, 3, 1.0e-8)

        # 2. If tight_g2 is still non-index1, apply ±v2 mode-following displacements at grid=2
        if (not att_g2.get("is_index1")) and v2_cart_ref is not None:
            for sgn, s_lbl in ((+1.0, "plus"), (-1.0, "minus")):
                x_disp = displace_along_mode_cart(
                    ts_v4, v2_cart_ref, max_atom_shift_ang=mode2_disp_ang, sign=sgn
                )
                _do_attempt(f"disp_{s_lbl}_v2_g2", x_disp, 2, 1.0e-8, disp_sign=sgn, disp_ang=mode2_disp_ang)

        # 3. If neither grid=2 attempts nor tight_g3 reached index-1, try ±v2 at grid=3
        any_idx1_yet = any(bool(a.get("is_index1")) for a in repair_attempts)
        if (not any_idx1_yet) and v2_cart_ref is not None:
            for sgn, s_lbl in ((+1.0, "plus"), (-1.0, "minus")):
                x_disp = displace_along_mode_cart(
                    ts_v4, v2_cart_ref, max_atom_shift_ang=mode2_disp_ang, sign=sgn
                )
                _do_attempt(f"disp_{s_lbl}_v2_g3", x_disp, 3, 1.0e-8, disp_sign=sgn, disp_ang=mode2_disp_ang)

        # Select best repaired index-1 candidate (prefer grid_level=2 for exact v4 protocol match)
        idx1_candidates = [a for a in repair_attempts if bool(a.get("is_index1")) and a.get("ts_coords_ang")]
        best_attempt: dict[str, Any] | None = None
        grid2_cross_check: dict[str, Any] | None = None
        if idx1_candidates:
            idx1_candidates.sort(
                key=lambda a: (
                    0 if int(a["grid_level"]) == 2 else 1,
                    float(a["energy_eh"]) if a.get("energy_eh") is not None else float("inf"),
                    -(float(a["v1_overlap_abs"]) if a.get("v1_overlap_abs") is not None else 0.0),
                    float(a["grad_rms_meh"]) if a.get("grad_rms_meh") is not None else float("inf"),
                )
            )
            best_attempt = idx1_candidates[0]

            # If best candidate came from grid=3, cross-check its curvature at baseline grid=2
            if int(best_attempt["grid_level"]) != 2 and tracker.remaining_calls > 0:
                mol_best = MoleculeInput(
                    z, np.asarray(best_attempt["ts_coords_ang"], dtype=np.float64).reshape(n, 3), charge=q, uhf=uhf
                )
                with _managed_oracle(
                    oracle_factory,
                    tracker,
                    tag=f"partA_g2check_{sid}",
                    grid_level=2,
                    conv_tol=1.0e-8,
                    expected_track=expected_track,
                ) as ora:
                    try:
                        chk = _eval_sp_and_hessian(
                            ora, mol_best, hessian_method=hessian_method, grid_response=grid_response
                        )
                        chk.pop("evecs_mw", None)
                        grid2_cross_check = chk
                    except OracleBudgetExceededError:
                        grid2_cross_check = {"budget_exhausted": True}

        # (iii) Full strict Track A certification on best repaired index-1 TS candidate
        full_cert_row: dict[str, Any] | None = None
        repaired_thermo: dict[str, Any] | None = None
        if best_attempt is not None and tracker.remaining_calls > 0:
            cert_grid = int(best_attempt["grid_level"])
            cert_tol = float(best_attempt["conv_tol"])
            repaired_ts_coords = np.asarray(best_attempt["ts_coords_ang"], dtype=np.float64).reshape(n, 3)
            step_rep = ElementaryStep(
                step_id=sid,
                source_key=str(v4_row.get("r_key", meta.get("r_key", ""))),
                target_key=str(v4_row.get("p_key", meta.get("p_key", ""))),
                channel_key=str(v4_row.get("channel_key", meta.get("channel_key", ""))),
                generation=int(meta.get("generation", 1)),
                ts_coords_ang=repaired_ts_coords,
                r_coords_ang=r_init,
                p_coords_ang=p_init,
                ts_energy_eh=float(best_attempt.get("energy_eh") or 0.0),
                r_energy_eh=0.0,
                p_energy_eh=0.0,
                barrier_fwd_kcal=float(_opt_float(v4_row.get("gfn2_barrier_fwd_kcal")) or float("nan")),
                barrier_rev_kcal=float("nan"),
                nu1_cm1=float(best_attempt.get("nu1_cm1") or 0.0),
                nu2_cm1=float(best_attempt.get("nu2_cm1") or 0.0),
                grad_rms_eh_bohr=float((best_attempt.get("grad_rms_meh") or 0.0) / 1000.0),
                charge=q,
                uhf=uhf,
                atomic_numbers=z,
            )
            with _managed_oracle(
                oracle_factory,
                tracker,
                tag=f"partA_cert_{sid}_g{cert_grid}",
                grid_level=cert_grid,
                conv_tol=cert_tol,
                expected_track=expected_track,
            ) as ora:
                cert = certify_step_full_dft(
                    ora,
                    step_rep,
                    max_prfo_steps=int(max_opt_steps),
                    irc_steps=int(connectivity_steps),
                    verify_endpoint_hessians=True,
                    max_endpoint_grad_rms_meh=1.5,
                    min_imag_tol_cm1=0.0,
                    ts_nu2_min_cm1=0.0,
                    hessian_method=hessian_method,
                    grid_response=grid_response,
                    expected_track=expected_track,
                    optimizer=optimizer,
                    final_hessian_on_fail=False,
                    certify_rerouted_endpoints=True,
                    endpoint_optimizer=endpoint_optimizer,
                )
                base_proto = dict(v4_row.get("protocol_signature") or {})
                repaired_proto = {
                    **base_proto,
                    "grid_level": cert_grid,
                    "optimizer": optimizer,
                    "endpoint_optimizer": endpoint_optimizer,
                }
                if ("conv_tol" in base_proto) or (not math.isclose(cert_tol, 1.0e-8)):
                    repaired_proto["conv_tol"] = cert_tol
                row = asdict(cert)
                row.update(
                    {
                        "priority_rank": v4_row.get("priority_rank"),
                        "reactant_id": v4_row.get("reactant_id"),
                        "r_key": str(v4_row.get("r_key", "")),
                        "p_key": str(v4_row.get("p_key", "")),
                        "channel_key": str(v4_row.get("channel_key", "")),
                        "is_dissociation": bool(v4_row.get("is_dissociation", False)),
                        "spin_assignment_status": v4_row.get("spin_assignment_status"),
                        "reverse_step_id": v4_row.get("reverse_step_id"),
                        "cofragment_energy_offset_eh": v4_row.get("cofragment_energy_offset_eh", 0.0),
                        "gfn2_barrier_fwd_kcal": v4_row.get("gfn2_barrier_fwd_kcal"),
                        "repair_attempt_used": best_attempt["attempt_name"],
                        "repair_grid_level": cert_grid,
                        "repair_conv_tol": cert_tol,
                        "protocol_matches_v4_grid2": bool(cert_grid == 2 and math.isclose(cert_tol, 1.0e-8)),
                        "protocol_signature": repaired_proto,
                        "finished_utc": _utc_now_iso(),
                    }
                )

                # Capture endpoint <S^2> and full harmonic spectra for TS/R/P (cache-friendly)
                if cert.passed_full_certification or cert.rerouted_certified:
                    thermo_blk: dict[str, Any] = {}
                    for role, coords_list, is_ts_flag in (
                        ("ts", cert.ts_coords_dft_ang, True),
                        ("r", cert.r_coords_dft_ang, False),
                        ("p", cert.p_coords_dft_ang, False),
                    ):
                        if not coords_list or tracker.remaining_calls <= 0:
                            continue
                        mol_ep = MoleculeInput(
                            z, np.asarray(coords_list, dtype=np.float64).reshape(n, 3), charge=q, uhf=uhf
                        )
                        try:
                            ev_ep = _eval_sp_and_hessian(
                                ora, mol_ep, hessian_method=hessian_method, grid_response=grid_response
                            )
                            ev_ep.pop("evecs_mw", None)
                            row[f"{role}_s2_expectation"] = ev_ep.get("s2_expectation")
                            row[f"{role}_spin_contamination"] = ev_ep.get("spin_contamination")
                            row[f"{role}_freqs_cm1"] = ev_ep.get("freqs_cm1")
                            if ev_ep.get("freqs_cm1"):
                                thermo_blk[role] = compute_rrho_thermochemistry(
                                    z,
                                    mol_ep.coords_ang,
                                    ev_ep["freqs_cm1"],
                                    uhf=uhf,
                                    temperatures_k=temperatures_k,
                                    is_ts=is_ts_flag,
                                    qrrho_cutoff_cm1=qrrho_cutoff_cm1,
                                )
                        except OracleBudgetExceededError:
                            thermo_blk[role] = {"budget_exhausted": True}
                    repaired_thermo = thermo_blk

                full_cert_row = row
                repaired_cert_rows[sid] = row
                print(
                    f"  [cert {sid} g={cert_grid}] PASSED={cert.passed_full_certification} "
                    f"rerouted={cert.rerouted_certified} nu1={cert.ts_nu1_cm1:.1f} "
                    f"nu2={cert.ts_nu2_cm1:.1f} r_nu1={cert.r_min_nu1_cm1} p_nu1={cert.p_min_nu1_cm1} "
                    f"Ea_fwd={cert.dft_barrier_fwd_kcal:.2f} reason={cert.failure_reason}",
                    flush=True,
                )

        per_edge_results[sid] = {
            "step_id": sid,
            "priority_rank": v4_row.get("priority_rank"),
            "r_key": v4_row.get("r_key"),
            "p_key": v4_row.get("p_key"),
            "v4_archived_verdict": {
                "passed_full_certification": v4_row.get("passed_full_certification"),
                "failure_reason": v4_row.get("failure_reason"),
                "ts_nu1_cm1": v4_row.get("ts_nu1_cm1"),
                "ts_nu2_cm1": v4_row.get("ts_nu2_cm1"),
                "ts_grad_rms_meh": v4_row.get("ts_grad_rms_meh"),
                "ts_grad_max_meh": v4_row.get("ts_grad_max_meh"),
                "ts_energy_eh": v4_row.get("ts_energy_eh"),
                "ts_spin_contamination": v4_row.get("ts_spin_contamination"),
            },
            "grid_sensitivity_at_v4_ts": grid_matrix,
            "grid_diagnosis_classification": grid_classification,
            "baseline_v2_mode_character": baseline_mode2_char,
            "repair_attempts": repair_attempts,
            "best_repaired_attempt": best_attempt["attempt_name"] if best_attempt is not None else None,
            "grid2_cross_check_on_best": grid2_cross_check,
            "full_certification_repaired": full_cert_row,
            "repaired_thermochemistry": repaired_thermo,
        }

    return per_edge_results, repaired_cert_rows


# ---------------------------------------------------------------------------
# 6. Part B: Same-graph conformer RMSD, <S^2>, RRHO, & Curtin-Hammett Eyring
# ---------------------------------------------------------------------------
def _row_grid_and_tol(row: Mapping[str, Any]) -> tuple[int, float]:
    """Extract `(grid_level, conv_tol)` for a certification row (defaulting to V4 baseline `2, 1e-8`)."""
    proto = row.get("protocol_signature") if isinstance(row.get("protocol_signature"), Mapping) else {}
    g_raw = row.get("repair_grid_level")
    if g_raw is None:
        g_raw = proto.get("grid_level", 2)
    t_raw = row.get("repair_conv_tol")
    if t_raw is None:
        t_raw = proto.get("conv_tol", 1.0e-8)
    return int(g_raw), float(t_raw)


def _protocol_tag(grid_level: int, conv_tol: float) -> str:
    return f"g{int(grid_level)}_t{float(conv_tol):.0e}"


def _geom_dedup_key(
    z: np.ndarray,
    coords_ang: np.ndarray,
    charge: float,
    uhf: int,
    *,
    grid_level: int = 2,
    conv_tol: float = 1.0e-8,
) -> str:
    """Stable rounded coordinate + protocol key (1e-5 Å) for deduplicating DFT stationary points."""
    rounded = np.round(np.asarray(coords_ang, dtype=np.float64), decimals=5)
    z_str = ",".join(str(int(v)) for v in z.ravel())
    c_str = ",".join(f"{v:.5f}" for v in rounded.ravel())
    return f"{_protocol_tag(grid_level, conv_tol)}|z={z_str}|q={int(round(charge))}|u={int(uhf)}|c={c_str}"


def compute_pairwise_conformer_rmsd(
    atomic_numbers: np.ndarray,
    observations: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute pairwise all-atom, heavy-atom, and enantiomer Kabsch RMSDs for a shared graph key.

    Strictly guards against cross-protocol energy subtraction: energy spans and ``delta_e`` are
    computed only within matching ``protocol_tag`` (e.g. ``g2_t1e-08`` vs ``g3_t1e-08``); cross-
    protocol pairs report ``protocol_mismatch=True``, ``delta_e_b_minus_a_kcal_mol=None``, and
    are classified purely by Kabsch RMSD.
    """
    z = np.asarray(atomic_numbers, dtype=np.int32).ravel()
    heavy_mask = z > 1
    use_heavy = int(np.sum(heavy_mask)) >= 3

    obs_protos: list[str] = [
        str(o.get("protocol_tag") or _protocol_tag(int(o.get("grid_level", 2)), float(o.get("conv_tol", 1.0e-8))))
        for o in observations
    ]
    es_by_proto: dict[str, list[float]] = defaultdict(list)
    counts_by_proto: dict[str, int] = defaultdict(int)
    for o, ptag in zip(observations, obs_protos, strict=True):
        counts_by_proto[ptag] += 1
        e_val = _opt_float(o.get("energy_eh"))
        if e_val is not None:
            es_by_proto[ptag].append(e_val)

    energy_span_by_protocol: dict[str, dict[str, Any]] = {}
    for ptag in sorted(counts_by_proto.keys()):
        p_es = es_by_proto.get(ptag, [])
        p_min = min(p_es) if p_es else None
        p_span = float((max(p_es) - p_min) * HARTREE_TO_KCAL_MOL) if (p_es and p_min is not None) else 0.0
        energy_span_by_protocol[ptag] = {
            "n_observations": int(counts_by_proto[ptag]),
            "n_with_energy": len(p_es),
            "min_energy_eh": p_min,
            "electronic_energy_span_kcal_mol": round(p_span, 4),
        }

    baseline_tag = _protocol_tag(2, 1.0e-8)
    if baseline_tag in energy_span_by_protocol:
        primary_proto = baseline_tag
    elif energy_span_by_protocol:
        primary_proto = sorted(
            energy_span_by_protocol.keys(),
            key=lambda k: (-energy_span_by_protocol[k]["n_observations"], k),
        )[0]
    else:
        primary_proto = baseline_tag

    has_mixed_protocols = len(energy_span_by_protocol) > 1
    primary_blk = energy_span_by_protocol.get(primary_proto, {})
    e_min = primary_blk.get("min_energy_eh")
    span_kcal = float(primary_blk.get("electronic_energy_span_kcal_mol", 0.0))

    obs_summary: list[dict[str, Any]] = []
    for o, ptag in zip(observations, obs_protos, strict=True):
        e_o = _opt_float(o.get("energy_eh"))
        p_min = energy_span_by_protocol.get(ptag, {}).get("min_energy_eh")
        rel_e = float((e_o - p_min) * HARTREE_TO_KCAL_MOL) if (e_o is not None and p_min is not None) else None
        obs_summary.append(
            {
                "obs_id": o["obs_id"],
                "step_id": o["step_id"],
                "role": o["role"],
                "priority_rank": o.get("priority_rank"),
                "passed_full_certification": bool(o.get("passed_full_certification", False)),
                "protocol_tag": ptag,
                "grid_level": int(o.get("grid_level", 2)),
                "conv_tol": float(o.get("conv_tol", 1.0e-8)),
                "energy_eh": e_o,
                "rel_energy_kcal_mol": round(rel_e, 4) if rel_e is not None else None,
                "grad_rms_meh": _opt_float(o.get("grad_rms_meh")),
                "min_nu1_cm1": _opt_float(o.get("min_nu1_cm1")),
                "is_minimum": o.get("is_minimum"),
                "s2_expectation": _opt_float(o.get("s2_expectation")),
                "spin_contamination": _opt_float(o.get("spin_contamination")),
                "zpe_kcal_mol": _opt_float(o.get("zpe_kcal_mol")),
                "g_corr_rrho_298k_kcal_mol": _opt_float(o.get("g_corr_rrho_298k_kcal_mol")),
                "g_corr_qrrho_298k_kcal_mol": _opt_float(o.get("g_corr_qrrho_298k_kcal_mol")),
            }
        )

    pairs: list[dict[str, Any]] = []
    max_heavy_rmsd = 0.0
    max_all_rmsd = 0.0
    n_distinct_pairs = 0
    for i in range(len(observations)):
        ci = np.asarray(observations[i]["coords_ang"], dtype=np.float64)
        pi_tag = obs_protos[i]
        for j in range(i + 1, len(observations)):
            cj = np.asarray(observations[j]["coords_ang"], dtype=np.float64)
            pj_tag = obs_protos[j]
            proto_mismatch = pi_tag != pj_tag
            rmsd_all = float(kabsch_rmsd(ci, cj))
            rmsd_all_mirror = float(kabsch_rmsd(ci, -cj))
            if use_heavy:
                rmsd_heavy = float(kabsch_rmsd(ci[heavy_mask], cj[heavy_mask]))
                rmsd_heavy_mirror = float(kabsch_rmsd(ci[heavy_mask], -cj[heavy_mask]))
            else:
                rmsd_heavy = rmsd_all
                rmsd_heavy_mirror = rmsd_all_mirror
            rmsd_heavy_enantiomer = min(rmsd_heavy, rmsd_heavy_mirror)
            if proto_mismatch:
                de_kcal: float | None = None
                if rmsd_heavy <= 0.15:
                    cls = "same_conformer"
                elif rmsd_heavy_enantiomer <= 0.10:
                    cls = "enantiomer_pair"
                else:
                    cls = "distinct_conformer"
                    n_distinct_pairs += 1
            else:
                ei = _opt_float(observations[i].get("energy_eh"))
                ej = _opt_float(observations[j].get("energy_eh"))
                de_kcal = (
                    float((ej - ei) * HARTREE_TO_KCAL_MOL) if (ei is not None and ej is not None) else None
                )
                abs_de = abs(de_kcal) if de_kcal is not None else 0.0
                if rmsd_heavy <= 0.15 and abs_de <= 0.20:
                    cls = "same_conformer"
                elif rmsd_heavy > 0.15 and rmsd_heavy_enantiomer <= 0.10 and abs_de <= 0.20:
                    cls = "enantiomer_pair"
                else:
                    cls = "distinct_conformer"
                    n_distinct_pairs += 1
            max_heavy_rmsd = max(max_heavy_rmsd, rmsd_heavy)
            max_all_rmsd = max(max_all_rmsd, rmsd_all)
            pairs.append(
                {
                    "obs_a": observations[i]["obs_id"],
                    "obs_b": observations[j]["obs_id"],
                    "protocol_tag_a": pi_tag,
                    "protocol_tag_b": pj_tag,
                    "protocol_mismatch": proto_mismatch,
                    "rmsd_all_ang": round(rmsd_all, 6),
                    "rmsd_heavy_ang": round(rmsd_heavy, 6),
                    "rmsd_heavy_enantiomer_ang": round(rmsd_heavy_enantiomer, 6),
                    "rmsd_all_enantiomer_ang": round(min(rmsd_all, rmsd_all_mirror), 6),
                    "delta_e_b_minus_a_kcal_mol": round(de_kcal, 4) if de_kcal is not None else None,
                    "classification": cls,
                }
            )

    return {
        "n_observations": len(observations),
        "primary_protocol_tag": primary_proto,
        "has_mixed_protocols": has_mixed_protocols,
        "min_energy_eh": e_min,
        "electronic_energy_span_kcal_mol": round(span_kcal, 4),
        "energy_span_by_protocol": energy_span_by_protocol,
        "max_pairwise_rmsd_heavy_ang": round(max_heavy_rmsd, 6),
        "max_pairwise_rmsd_all_ang": round(max_all_rmsd, 6),
        "n_distinct_conformer_pairs": n_distinct_pairs,
        "observations": obs_summary,
        "pairwise_rmsd": pairs,
    }


def _boltzmann_fractions_from_barriers(
    barriers_kcal: Sequence[float],
    temperature_k: float,
) -> list[float]:
    rt = R_KCAL_MOL_K * float(temperature_k)
    lns = [-max(float(b), 0.0) / rt for b in barriers_kcal]
    if not lns:
        return []
    m = max(lns)
    lse = m + math.log(sum(math.exp(v - m) for v in lns))
    return [math.exp(v - lse) if (v - lse) > _EXP_UNDERFLOW_LN else 0.0 for v in lns]


def _boltzmann_fractions_from_levels(
    levels_eh: Sequence[float],
    temperature_k: float,
) -> list[float]:
    rt = R_KCAL_MOL_K * float(temperature_k)
    min_e = min(float(v) for v in levels_eh)
    lns = [-((float(v) - min_e) * HARTREE_TO_KCAL_MOL) / rt for v in levels_eh]
    m = max(lns)
    lse = m + math.log(sum(math.exp(v - m) for v in lns))
    return [math.exp(v - lse) if (v - lse) > _EXP_UNDERFLOW_LN else 0.0 for v in lns]


def compute_multi_level_eyring_comparison(
    certified_rows: Sequence[dict[str, Any]],
    thermo_by_step_role: Mapping[tuple[str, str], dict[str, Any]],
    conformer_audit_by_graph: Mapping[str, dict[str, Any]],
    *,
    temperatures_k: Sequence[float] = (298.15, 600.0, 1000.0),
    local_ref_divergence_warn_kcal: float = 0.5,
) -> dict[str, Any]:
    """Compare local vs unified-reference Eyring branching across E, E+ZPE, RRHO G(T), and qRRHO G(T)."""
    strict_rows = [
        r
        for r in certified_rows
        if bool(r.get("passed_full_certification"))
        and not bool(r.get("curvature_unconfirmed", False))
        and _opt_float(r.get("ts_energy_eh")) is not None
        and _opt_float(r.get("r_dft_energy_eh")) is not None
    ]
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in strict_rows:
        by_source[str(r.get("r_key", ""))].append(r)

    multi_exit_comparison: dict[str, Any] = {}
    for src_key in sorted(by_source.keys()):
        group = sorted(by_source[src_key], key=lambda x: str(x["step_id"]))
        if len(group) < 2:
            continue

        # Check protocol compatibility across competing edges
        protos = {json.dumps(r.get("protocol_signature") or {}, sort_keys=True) for r in group}
        mixed_proto = len(protos) > 1

        by_temp_out: dict[str, Any] = {}
        for t in temperatures_k:
            t_lbl = f"{float(t):.2f}"
            rt = R_KCAL_MOL_K * float(t)
            levels_out: dict[str, Any] = {}

            for lvl_name in ("electronic_only", "electronic_plus_zpe", "rrho_gibbs", "qrrho_gibbs"):
                r_levels_eh: list[float] = []
                ts_levels_eh: list[float] = []
                complete = True
                for r in group:
                    sid = str(r["step_id"])
                    e_r = float(r["r_dft_energy_eh"])
                    e_ts = float(r["ts_energy_eh"])
                    if lvl_name == "electronic_only":
                        r_levels_eh.append(e_r)
                        ts_levels_eh.append(e_ts)
                        continue
                    th_r = thermo_by_step_role.get((sid, "r"))
                    th_ts = thermo_by_step_role.get((sid, "ts"))
                    if th_r is None or th_ts is None:
                        complete = False
                        break
                    if lvl_name == "electronic_plus_zpe":
                        c_r = _opt_float(th_r.get("zpe_eh"))
                        c_ts = _opt_float(th_ts.get("zpe_eh"))
                    elif lvl_name == "rrho_gibbs":
                        c_r = _opt_float(th_r.get("by_temperature_k", {}).get(t_lbl, {}).get("g_corr_rrho_eh"))
                        c_ts = _opt_float(th_ts.get("by_temperature_k", {}).get(t_lbl, {}).get("g_corr_rrho_eh"))
                    else:
                        c_r = _opt_float(th_r.get("by_temperature_k", {}).get(t_lbl, {}).get("g_corr_qrrho_eh"))
                        c_ts = _opt_float(th_ts.get("by_temperature_k", {}).get(t_lbl, {}).get("g_corr_qrrho_eh"))
                    if c_r is None or c_ts is None:
                        complete = False
                        break
                    r_levels_eh.append(e_r + c_r)
                    ts_levels_eh.append(e_ts + c_ts)

                if not complete or mixed_proto:
                    levels_out[lvl_name] = {
                        "available": False,
                        "reason": "mixed_protocol_signature" if mixed_proto else "missing_thermochemistry",
                    }
                    continue

                r_min_eh = min(r_levels_eh)
                r_span_kcal = float((max(r_levels_eh) - r_min_eh) * HARTREE_TO_KCAL_MOL)
                ts_min_eh = min(ts_levels_eh)
                ts_span_kcal = float((max(ts_levels_eh) - ts_min_eh) * HARTREE_TO_KCAL_MOL)

                local_bars = [
                    float((ts_e - r_e) * HARTREE_TO_KCAL_MOL)
                    for r_e, ts_e in zip(r_levels_eh, ts_levels_eh, strict=True)
                ]
                common_bars = [float((ts_e - r_min_eh) * HARTREE_TO_KCAL_MOL) for ts_e in ts_levels_eh]

                local_fracs = _boltzmann_fractions_from_barriers(local_bars, float(t))
                # Curtin-Hammett common-reference branching depends strictly on TS levels
                common_fracs = _boltzmann_fractions_from_levels(ts_levels_eh, float(t))

                # Boltzmann-weighted effective reactant conformer free energy shift (RT ln sum exp(-dG_c/RT))
                boltz_r_sum = sum(
                    math.exp(-((r_e - r_min_eh) * HARTREE_TO_KCAL_MOL) / rt) for r_e in r_levels_eh
                )
                g_eff_shift_kcal = float(-rt * math.log(max(boltz_r_sum, 1.0)))

                channels = []
                max_shift = 0.0
                for r, r_e, ts_e, b_loc, b_com, f_loc, f_com in zip(
                    group,
                    r_levels_eh,
                    ts_levels_eh,
                    local_bars,
                    common_bars,
                    local_fracs,
                    common_fracs,
                    strict=True,
                ):
                    shift = abs(f_com - f_loc)
                    max_shift = max(max_shift, shift)
                    channels.append(
                        {
                            "step_id": str(r["step_id"]),
                            "target_key": str(r.get("p_key", "")),
                            "r_level_eh": r_e,
                            "ts_level_eh": ts_e,
                            "local_barrier_kcal_mol": round(b_loc, 4),
                            "common_ref_barrier_kcal_mol": round(b_com, 4),
                            "curtin_hammett_eff_barrier_kcal_mol": round(b_com - g_eff_shift_kcal, 4),
                            "local_branching_fraction": round(f_loc, 6),
                            "common_ref_branching_fraction": round(f_com, 6),
                            "branching_shift_abs": round(shift, 6),
                        }
                    )

                levels_out[lvl_name] = {
                    "available": True,
                    "common_reactant_min_level_eh": r_min_eh,
                    "reactant_level_span_kcal_mol": round(r_span_kcal, 4),
                    "ts_level_span_kcal_mol": round(ts_span_kcal, 4),
                    "curtin_hammett_boltzmann_r_shift_kcal_mol": round(g_eff_shift_kcal, 4),
                    "local_ref_divergence_warning": bool(r_span_kcal > float(local_ref_divergence_warn_kcal)),
                    "max_branching_shift_vs_local": round(max_shift, 6),
                    "channels": channels,
                }

            by_temp_out[t_lbl] = {
                "temperature_k": float(t),
                "levels": levels_out,
            }

        # Curtin-Hammett physical applicability assessment anchored at 298.15 K (or first T)
        t_ref_lbl = "298.15" if "298.15" in by_temp_out else next(iter(by_temp_out))
        ref_lvls = by_temp_out[t_ref_lbl]["levels"]
        elec_ref = ref_lvls.get("electronic_only", {})
        qrrho_ref = ref_lvls.get("qrrho_gibbs", {})
        conf_info = conformer_audit_by_graph.get(src_key, {})

        r_s2_contams = [
            float(o["spin_contamination"])
            for o in conf_info.get("observations", [])
            if o.get("spin_contamination") is not None
        ]
        ts_s2_contams = [
            float(r["ts_spin_contamination"])
            for r in group
            if _opt_float(r.get("ts_spin_contamination")) is not None
        ]

        r_span_elec = _opt_float(elec_ref.get("reactant_level_span_kcal_mol"))
        r_span_qrrho = _opt_float(qrrho_ref.get("reactant_level_span_kcal_mol"))
        shift_elec = _opt_float(elec_ref.get("max_branching_shift_vs_local"))
        shift_qrrho = _opt_float(qrrho_ref.get("max_branching_shift_vs_local"))

        multi_exit_comparison[src_key] = {
            "source_species_key": src_key,
            "step_ids": [str(r["step_id"]) for r in group],
            "mixed_protocol_signature": mixed_proto,
            "by_temperature_k": by_temp_out,
            "curtin_hammett_assessment": {
                "reference_temperature_k": float(t_ref_lbl),
                "reactant_conformer_rmsd_heavy_ang": conf_info.get("max_pairwise_rmsd_heavy_ang"),
                "reactant_conformer_rmsd_all_ang": conf_info.get("max_pairwise_rmsd_all_ang"),
                "reactant_electronic_span_kcal_mol": r_span_elec,
                "reactant_qrrho_gibbs_span_kcal_mol": r_span_qrrho,
                "ts_electronic_span_kcal_mol": _opt_float(elec_ref.get("ts_level_span_kcal_mol")),
                "ts_qrrho_gibbs_span_kcal_mol": _opt_float(qrrho_ref.get("ts_level_span_kcal_mol")),
                "max_branching_shift_electronic": shift_elec,
                "max_branching_shift_qrrho_gibbs": shift_qrrho,
                "max_r_spin_contamination": round(max(r_s2_contams), 6) if r_s2_contams else None,
                "max_ts_spin_contamination": round(max(ts_s2_contams), 6) if ts_s2_contams else None,
                "fast_interconversion_curtin_hammett_regime": (
                    "If conformer interconversion barrier DeltaG_conf << reactive barrier DeltaG_rxn "
                    "(k_conf >> k_rxn), use common-reference TS Gibbs free energy ratio "
                    "(qRRHO common_ref_branching_fraction)."
                ),
                "slow_interconversion_non_equilibrated_regime": (
                    "If conformer interconversion is slow relative to reaction or initial conformer "
                    "population is non-Boltzmann, retain conformers as distinct kinetic nodes with "
                    "explicit conformer-interconversion barriers and initial populations; do not "
                    "treat unaligned local electronic barrier ratios as physical product branching."
                ),
            },
        }

    return {
        "reference_state_policy": build_eyring_reference_state_policy(
            "common_reactant",
            local_ref_divergence_warn_kcal=local_ref_divergence_warn_kcal,
        ),
        "rate_constants_prefactor_note": (
            "Harmonic TST k(T) = (k_B T / h) exp(-DeltaG_ddagger / RT) assumes unit transmission "
            "coefficient kappa=1 (omits tunneling and microcanonical/RRKM pressure effects)."
        ),
        "kb_over_h_s_per_k": KB_OVER_H_S_PER_K,
        "r_kcal_mol_k": R_KCAL_MOL_K,
        "by_source": multi_exit_comparison,
    }


def run_conformer_spin_rrho_audit(
    *,
    certified_rows: Sequence[dict[str, Any]],
    step_meta: Mapping[str, dict[str, Any]],
    oracle_factory: OracleFactory,
    tracker: _BudgetTracker,
    expected_track: str,
    hessian_method: str,
    grid_response: bool,
    temperatures_k: tuple[float, ...],
    qrrho_cutoff_cm1: float,
    audit_all_endpoints: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Part B conformer RMSD, missing <S^2>, RRHO/qRRHO thermochemistry, and Eyring audit."""
    # Group DFT endpoint & passing TS geometries by each row's own (grid_level, conv_tol)
    # so Part B evaluates <S^2> and harmonic RRHO/qRRHO strictly on each step's matching protocol
    # (hitting Part A's disk cache and never re-introducing grid=2 artifacts into grid=3 repairs).
    eval_requests_by_proto: dict[tuple[int, float], dict[str, tuple[np.ndarray, np.ndarray, float, int, bool]]] = (
        defaultdict(dict)
    )
    step_role_to_gkey: dict[tuple[str, str], str] = {}
    step_role_to_proto: dict[tuple[str, str], tuple[int, float]] = {}
    obs_by_graph: dict[str, list[dict[str, Any]]] = defaultdict(list)
    z_by_graph: dict[str, np.ndarray] = {}

    for row in certified_rows:
        sid = str(row["step_id"])
        meta = step_meta.get(sid, {})
        z, q, uhf = _require_electronic_state(meta, sid)
        n = int(len(z))
        row_grid, row_tol = _row_grid_and_tol(row)
        ptag = _protocol_tag(row_grid, row_tol)
        is_strict = bool(row.get("passed_full_certification")) and not bool(
            row.get("curvature_unconfirmed", False)
        )

        # Register passing TS geometry for RRHO thermochemistry on its own (grid_level, conv_tol)
        ts_c_raw = row.get("ts_coords_dft_ang")
        if is_strict and ts_c_raw:
            ts_c = np.asarray(ts_c_raw, dtype=np.float64).reshape(n, 3)
            gk = _geom_dedup_key(z, ts_c, q, uhf, grid_level=row_grid, conv_tol=row_tol)
            step_role_to_gkey[(sid, "ts")] = gk
            step_role_to_proto[(sid, "ts")] = (row_grid, row_tol)
            eval_requests_by_proto[(row_grid, row_tol)].setdefault(gk, (z, ts_c, q, uhf, True))

        # Register R and P DFT endpoints whenever DFT endpoint energy exists
        for role, key_field, e_field, c_field, g_field, nu_field, min_field in (
            ("r", "r_key", "r_dft_energy_eh", "r_coords_dft_ang", "r_grad_rms_meh", "r_min_nu1_cm1", "r_is_minimum"),
            ("p", "p_key", "p_dft_energy_eh", "p_coords_dft_ang", "p_grad_rms_meh", "p_min_nu1_cm1", "p_is_minimum"),
        ):
            e_val = _opt_float(row.get(e_field))
            c_raw = row.get(c_field)
            if e_val is None or not c_raw:
                continue
            c_arr = np.asarray(c_raw, dtype=np.float64).reshape(n, 3)
            g_key_str = str(row.get(key_field, ""))
            if (role == "r" and row.get("irc_connects_discovered_r") is False) or (
                role == "p" and row.get("irc_connects_discovered_p") is False
            ):
                g_key_str, _ = canonical_graph_key(z, covalent_adjacency(z, c_arr), charge=q, uhf=uhf)
            if not g_key_str:
                continue
            gk = _geom_dedup_key(z, c_arr, q, uhf, grid_level=row_grid, conv_tol=row_tol)
            step_role_to_gkey[(sid, role)] = gk
            step_role_to_proto[(sid, role)] = (row_grid, row_tol)
            if audit_all_endpoints or is_strict:
                eval_requests_by_proto[(row_grid, row_tol)].setdefault(gk, (z, c_arr, q, uhf, False))
            z_by_graph.setdefault(g_key_str, z)
            obs_by_graph[g_key_str].append(
                {
                    "obs_id": f"{role.upper()}_rank{row.get('priority_rank')}_{sid}",
                    "step_id": sid,
                    "role": role,
                    "priority_rank": row.get("priority_rank"),
                    "passed_full_certification": is_strict,
                    "grid_level": row_grid,
                    "conv_tol": row_tol,
                    "protocol_tag": ptag,
                    "energy_eh": e_val,
                    "grad_rms_meh": _opt_float(row.get(g_field)),
                    "min_nu1_cm1": _opt_float(row.get(nu_field)),
                    "is_minimum": row.get(min_field),
                    "coords_ang": c_arr,
                    "geom_key": gk,
                }
            )

    total_unique_reqs = sum(len(v) for v in eval_requests_by_proto.values())
    proto_keys_sorted = sorted(eval_requests_by_proto.keys())
    print(
        f"=== [Part B] Evaluating <S^2> + full harmonic spectra on {total_unique_reqs} "
        f"unique DFT stationary points across {len(proto_keys_sorted)} protocol(s): "
        f"{[_protocol_tag(g, t) for g, t in proto_keys_sorted]} ===",
        flush=True,
    )

    eval_by_gkey: dict[str, dict[str, Any]] = {}
    thermo_by_gkey: dict[str, dict[str, Any]] = {}
    for g_lvl, c_tol in proto_keys_sorted:
        reqs = eval_requests_by_proto[(g_lvl, c_tol)]
        if not reqs or tracker.remaining_calls <= 0:
            for gk in reqs:
                eval_by_gkey[gk] = {"budget_exhausted": True, "grid_level": g_lvl, "conv_tol": c_tol}
            continue
        ptag = _protocol_tag(g_lvl, c_tol)
        with _managed_oracle(
            oracle_factory,
            tracker,
            tag=f"partB_endpoints_and_ts_{ptag}",
            grid_level=g_lvl,
            conv_tol=c_tol,
            expected_track=expected_track,
        ) as ora:
            for idx, (gk, (z, coords, q, uhf, is_ts_flag)) in enumerate(reqs.items(), start=1):
                if tracker.remaining_calls <= 0:
                    eval_by_gkey[gk] = {"budget_exhausted": True, "grid_level": g_lvl, "conv_tol": c_tol}
                    continue
                mol = MoleculeInput(z, coords, charge=q, uhf=uhf)
                try:
                    ev = _eval_sp_and_hessian(
                        ora, mol, hessian_method=hessian_method, grid_response=grid_response
                    )
                    ev.pop("evecs_mw", None)
                    ev["grid_level"] = g_lvl
                    ev["conv_tol"] = c_tol
                    ev["protocol_tag"] = ptag
                    eval_by_gkey[gk] = ev
                    if ev.get("freqs_cm1"):
                        thermo_by_gkey[gk] = compute_rrho_thermochemistry(
                            z,
                            coords,
                            ev["freqs_cm1"],
                            uhf=uhf,
                            temperatures_k=temperatures_k,
                            is_ts=is_ts_flag,
                            qrrho_cutoff_cm1=qrrho_cutoff_cm1,
                        )
                except OracleBudgetExceededError:
                    eval_by_gkey[gk] = {"budget_exhausted": True, "grid_level": g_lvl, "conv_tol": c_tol}
                if idx % 5 == 0 or idx == len(reqs):
                    print(
                        f"  [Part B {ptag} {idx}/{len(reqs)}] is_ts={is_ts_flag} "
                        f"s2_contam={eval_by_gkey[gk].get('spin_contamination')} "
                        f"n_freqs={len(eval_by_gkey[gk].get('freqs_cm1') or [])}",
                        flush=True,
                    )

    # Enrich observations with evaluated <S^2> and RRHO thermochemistry, then compute pairwise RMSDs
    t_298 = "298.15" if any(math.isclose(t, 298.15) for t in temperatures_k) else f"{temperatures_k[0]:.2f}"
    conformer_audit_by_graph: dict[str, Any] = {}
    for g_key_str in sorted(obs_by_graph.keys()):
        enriched_obs = []
        for o in obs_by_graph[g_key_str]:
            ev = eval_by_gkey.get(o["geom_key"], {})
            th = thermo_by_gkey.get(o["geom_key"], {})
            tb = th.get("by_temperature_k", {}).get(t_298, {}) if th else {}
            enriched_obs.append(
                {
                    **o,
                    "s2_expectation": ev.get("s2_expectation"),
                    "spin_contamination": ev.get("spin_contamination"),
                    "zpe_kcal_mol": th.get("zpe_kcal_mol") if th else None,
                    "g_corr_rrho_298k_kcal_mol": tb.get("g_corr_rrho_kcal_mol") if tb else None,
                    "g_corr_qrrho_298k_kcal_mol": tb.get("g_corr_qrrho_kcal_mol") if tb else None,
                }
            )
        conformer_audit_by_graph[g_key_str] = compute_pairwise_conformer_rmsd(
            z_by_graph[g_key_str], enriched_obs
        )

    # Map (step_id, role) -> thermochemistry dict
    thermo_by_step_role: dict[tuple[str, str], dict[str, Any]] = {}
    per_step_thermo_summary: dict[str, dict[str, Any]] = {}
    for (sid, role), gk in step_role_to_gkey.items():
        if gk in thermo_by_gkey:
            g_lvl, c_tol = step_role_to_proto[(sid, role)]
            thermo_by_step_role[(sid, role)] = thermo_by_gkey[gk]
            per_step_thermo_summary.setdefault(sid, {})[role] = {
                "grid_level": g_lvl,
                "conv_tol": c_tol,
                "protocol_tag": _protocol_tag(g_lvl, c_tol),
                "s2_expectation": eval_by_gkey.get(gk, {}).get("s2_expectation"),
                "spin_contamination": eval_by_gkey.get(gk, {}).get("spin_contamination"),
                "freqs_cm1": eval_by_gkey.get(gk, {}).get("freqs_cm1"),
                "thermochemistry": thermo_by_gkey[gk],
            }

    multi_level_eyring = compute_multi_level_eyring_comparison(
        certified_rows,
        thermo_by_step_role,
        conformer_audit_by_graph,
        temperatures_k=temperatures_k,
    )

    conformer_report = {
        "n_unique_geometries_evaluated": len(eval_by_gkey),
        "n_graphs_audited": len(conformer_audit_by_graph),
        "by_graph_key": conformer_audit_by_graph,
        "per_step_thermochemistry": per_step_thermo_summary,
    }
    return conformer_report, multi_level_eyring


# ---------------------------------------------------------------------------
# 7. Orchestrator & CLI
# ---------------------------------------------------------------------------
def run_issue18_diagnostics(
    *,
    crn_json: Path,
    certified_json: Path,
    queue_json: Path | None = None,
    out_json: Path = DEFAULT_OUT_JSON,
    evidence_out: Path | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    oracle_kind: str = "pyscf_dft",
    xc: str = "wb97x",
    basis: str = "def2-svp",
    density_fit: bool = False,
    grid_response: bool = True,
    max_cycle: int = 120,
    use_gpu: bool = True,
    optimizer: str = "geometric_tric",
    endpoint_optimizer: str = "geometric_tric",
    hessian_method: str = "analytic",
    max_opt_steps: int = 80,
    connectivity_steps: int = 48,
    mode2_disp_ang: float = DEFAULT_MODE2_DISPLACEMENT_ANG,
    max_calls: int = 800,
    target_steps: Sequence[str] = DEFAULT_TARGET_STEPS,
    temperatures_k: tuple[float, ...] = (298.15, 600.0, 1000.0),
    qrrho_cutoff_cm1: float = 100.0,
    audit_all_endpoints: bool = True,
    dry_run: bool = False,
    oracle_factory: OracleFactory | None = None,
) -> dict[str, Any]:
    """Execute Issue #18 Part A (soft-mode repair) and Part B (conformer/RRHO/Eyring audit)."""
    assert_not_mapping_key_path(crn_json, context="v5_3_issue18_crn_diag")
    assert_not_mapping_key_path(certified_json, context="v5_3_issue18_crn_diag")
    if queue_json is not None:
        assert_not_mapping_key_path(queue_json, context="v5_3_issue18_crn_diag")

    if not crn_json.is_file():
        raise FileNotFoundError(f"CRN discovery JSON not found: {crn_json}")
    if not certified_json.is_file():
        raise FileNotFoundError(f"CRN DFT certified JSON not found: {certified_json}")

    crn_sha = sha256_file(crn_json)
    cert_sha = sha256_file(certified_json)
    crn_doc = json.loads(crn_json.read_text(encoding="utf-8"))
    cert_doc = json.loads(certified_json.read_text(encoding="utf-8"))

    queue_doc: dict[str, Any] | None = None
    queue_sha: str | None = None
    if queue_json is not None and queue_json.is_file():
        queue_sha = sha256_file(queue_json)
        queue_doc = json.loads(queue_json.read_text(encoding="utf-8"))

    cert_rows: list[dict[str, Any]] = list(cert_doc.get("certifications", []))
    cert_rows_by_id = {str(r["step_id"]): r for r in cert_rows}
    step_meta = _load_step_metadata(crn_doc, cert_doc, queue_doc)
    root_key = str(cert_doc.get("root_species_key") or crn_doc.get("root_species_key") or "")
    if not root_key:
        raise ValueError("Missing root_species_key in CRN / certified JSON.")

    for sid in target_steps:
        if sid not in cert_rows_by_id:
            raise ValueError(f"Target step_id {sid!r} absent from {certified_json}.")

    root_subgraph_before = compute_root_reachable_strict_subgraph(cert_rows, root_key)

    plan: dict[str, Any] = {
        "schema": "rxnrlvr-v5-3-issue18-crn-diag/v1",
        "issue": "#18 ([V5-2] CRN root soft-mode edge repair & unified-reference Eyring audit)",
        "dry_run": bool(dry_run),
        "reactant_id": cert_doc.get("reactant_id"),
        "label": cert_doc.get("label"),
        "formula": cert_doc.get("formula"),
        "root_species_key": root_key,
        "inputs": {
            "crn_json": str(crn_json),
            "crn_sha256": crn_sha,
            "certified_json": str(certified_json),
            "certified_sha256": cert_sha,
            "queue_json": str(queue_json) if queue_doc is not None else None,
            "queue_sha256": queue_sha,
            "v4_archive_mutated": False,
        },
        "protocol": {
            "oracle_kind": str(oracle_kind),
            "xc": str(xc).lower(),
            "basis": str(basis).lower(),
            "density_fit": bool(density_fit),
            "grid_response": bool(grid_response),
            "max_cycle": int(max_cycle),
            "optimizer": str(optimizer),
            "endpoint_optimizer": str(endpoint_optimizer),
            "hessian_method": str(hessian_method),
            "max_opt_steps": int(max_opt_steps),
            "connectivity_steps": int(connectivity_steps),
            "tight_tolerances": {
                "grad_rms_tol_eh_bohr": TIGHT_GRAD_RMS_TOL_EH_BOHR,
                "grad_max_tol_eh_bohr": TIGHT_GRAD_MAX_TOL_EH_BOHR,
                "convergence_energy_eh": TIGHT_CONVERGENCE_ENERGY_EH,
                "convergence_drms_bohr": TIGHT_CONVERGENCE_DRMS_BOHR,
                "convergence_dmax_bohr": TIGHT_CONVERGENCE_DMAX_BOHR,
            },
            "grid_sensitivity_matrix": [
                {"label": lbl, "grid_level": g, "conv_tol": tol} for lbl, g, tol in GRID_SENSITIVITY_SPECS
            ],
            "mode2_displacement_max_ang": float(mode2_disp_ang),
            "qrrho_cutoff_cm1": float(qrrho_cutoff_cm1),
            "temperatures_k": list(temperatures_k),
            "max_calls": int(max_calls),
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
            "target_steps": list(target_steps),
            "cross_fallback_allowed": False,
        },
        "root_reachable_strict_subgraph_before": root_subgraph_before,
    }
    if dry_run:
        return plan

    t0 = time.monotonic()
    expected_track = "mock" if str(oracle_kind) == "mock" else "gpu4pyscf"
    tracker = _BudgetTracker(max_calls=int(max_calls))

    if oracle_factory is None:
        mock_refs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        if oracle_kind == "mock":
            for sid, m in step_meta.items():
                row = cert_rows_by_id.get(sid, {})
                z_m, _, _ = _require_electronic_state(m, sid)
                n_m = len(z_m)
                rc = m.get("r_coords_init") or row.get("r_coords_dft_ang")
                tc = row.get("ts_coords_dft_ang") or m.get("ts_coords_init")
                pc = m.get("p_coords_init") or row.get("p_coords_dft_ang")
                if rc is not None and tc is not None and pc is not None:
                    mock_refs[sid] = (
                        np.asarray(rc, dtype=np.float64).reshape(n_m, 3),
                        np.asarray(tc, dtype=np.float64).reshape(n_m, 3),
                        np.asarray(pc, dtype=np.float64).reshape(n_m, 3),
                        float(_opt_float(row.get("ts_energy_eh")) or -247.52),
                    )
        if cache_dir is not None and oracle_kind != "mock":
            cache_dir.mkdir(parents=True, exist_ok=True)
        oracle_factory = _default_oracle_factory(
            oracle_kind=oracle_kind,
            xc=xc,
            basis=basis,
            density_fit=density_fit,
            grid_response=grid_response,
            max_cycle=max_cycle,
            use_gpu=use_gpu,
            cache_dir=cache_dir,
            mock_refs=mock_refs,
        )

    # Part A: Soft-mode diagnosis & repair of target root-incident edges
    part_a_edges, repaired_cert_rows = diagnose_and_repair_root_edges(
        target_step_ids=target_steps,
        cert_rows_by_id=cert_rows_by_id,
        step_meta=step_meta,
        oracle_factory=oracle_factory,
        tracker=tracker,
        expected_track=expected_track,
        optimizer=optimizer,
        endpoint_optimizer=endpoint_optimizer,
        hessian_method=hessian_method,
        grid_response=grid_response,
        max_opt_steps=max_opt_steps,
        connectivity_steps=connectivity_steps,
        mode2_disp_ang=mode2_disp_ang,
        temperatures_k=temperatures_k,
        qrrho_cutoff_cm1=qrrho_cutoff_cm1,
    )

    # Assemble post-hoc updated step list (original V4 JSON remains 100% immutable)
    updated_cert_rows: list[dict[str, Any]] = []
    for row in cert_rows:
        sid = str(row["step_id"])
        rep = repaired_cert_rows.get(sid)
        if rep is not None and bool(rep.get("passed_full_certification")):
            updated_cert_rows.append(rep)
        else:
            updated_cert_rows.append(row)

    root_subgraph_after = compute_root_reachable_strict_subgraph(updated_cert_rows, root_key)
    repaired_strict_ids = [
        sid for sid, rep in repaired_cert_rows.items() if bool(rep.get("passed_full_certification"))
    ]

    # Part B: Conformer / <S^2> / RRHO & qRRHO / Curtin-Hammett Eyring audit
    conformer_report, multi_level_eyring = run_conformer_spin_rrho_audit(
        certified_rows=updated_cert_rows,
        step_meta=step_meta,
        oracle_factory=oracle_factory,
        tracker=tracker,
        expected_track=expected_track,
        hessian_method=hessian_method,
        grid_response=grid_response,
        temperatures_k=temperatures_k,
        qrrho_cutoff_cm1=qrrho_cutoff_cm1,
        audit_all_endpoints=audit_all_endpoints,
    )

    # Electronic Eyring summary via routes.py (common vs local) on the updated certified network
    strict_for_routes = [
        {
            "step_id": str(r["step_id"]),
            "source_key": str(r.get("r_key", "")),
            "target_key": str(r.get("p_key", "")),
            "channel_key": str(r.get("channel_key", "")),
            "barrier_fwd_kcal": float(r["dft_barrier_fwd_kcal"]),
            "ts_energy_eh": r.get("ts_energy_eh"),
            "r_dft_energy_eh": r.get("r_dft_energy_eh"),
            "protocol_signature": r.get("protocol_signature"),
        }
        for r in updated_cert_rows
        if bool(r.get("passed_full_certification"))
        and not bool(r.get("curvature_unconfirmed", False))
        and _opt_float(r.get("dft_barrier_fwd_kcal")) is not None
    ]
    eyring_routes_common = compute_eyring_branching(
        {"root_species_key": root_key, "steps": strict_for_routes},
        temperatures_k=temperatures_k,
        reference_mode="common_reactant",
    )
    eyring_routes_local = compute_eyring_branching(
        {"root_species_key": root_key, "steps": strict_for_routes},
        temperatures_k=temperatures_k,
        reference_mode="local_barrier",
    )

    payload: dict[str, Any] = {
        **plan,
        "dry_run": False,
        "created_utc": _utc_now_iso(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": safe_git_sha(REPO_ROOT),
        "wall_sec": round(time.monotonic() - t0, 2),
        "summary": {
            "n_target_root_edges": len(target_steps),
            "repaired_strictly_certified_edges": repaired_strict_ids,
            "n_repaired_strictly_certified_edges": len(repaired_strict_ids),
            "root_reachable_strict_steps_before": root_subgraph_before["n_strict_steps_reachable_from_root"],
            "root_reachable_strict_steps_after": root_subgraph_after["n_strict_steps_reachable_from_root"],
            "root_disconnected_before": root_subgraph_before["root_disconnected"],
            "root_disconnected_after": root_subgraph_after["root_disconnected"],
            "root_connectivity_restored": bool(
                root_subgraph_after["n_strict_steps_reachable_from_root"] > 0
            ),
            "n_multi_exit_sources_audited": len(multi_level_eyring.get("by_source", {})),
            "total_uncached_calls": tracker.total_uncached_calls,
            "total_hessian_calls": tracker.total_hessian_calls,
            "total_cache_hits": tracker.total_cache_hits,
            "total_gpu_sec": round(tracker.total_gpu_sec, 4),
            "max_calls": int(max_calls),
            "budget_exhausted_any": tracker.remaining_calls <= 0,
        },
        "part_a_root_soft_mode_repair": {
            "edges": part_a_edges,
            "root_reachable_strict_subgraph_before": root_subgraph_before,
            "root_reachable_strict_subgraph_after": root_subgraph_after,
        },
        "part_b_conformer_spin_rrho_eyring": {
            "conformer_and_spin_audit": conformer_report,
            "multi_level_eyring_comparison": multi_level_eyring,
            "routes_eyring_common_reactant": eyring_routes_common,
            "routes_eyring_local_barrier": eyring_routes_local,
        },
        "accounting": {
            "total_uncached_calls": tracker.total_uncached_calls,
            "total_hessian_calls": tracker.total_hessian_calls,
            "total_cache_hits": tracker.total_cache_hits,
            "total_gpu_sec": round(tracker.total_gpu_sec, 6),
            "max_calls": int(max_calls),
            "remaining_calls": tracker.remaining_calls,
            "per_oracle_runs": tracker.per_oracle_accounting,
        },
    }

    full_sha = atomic_write_json(out_json, sanitize_json_obj(payload), write_sha256=True)
    print(
        f"=== [V5-3 Issue #18 DONE] repaired={repaired_strict_ids} "
        f"root_reachable: {root_subgraph_before['n_strict_steps_reachable_from_root']} -> "
        f"{root_subgraph_after['n_strict_steps_reachable_from_root']} "
        f"calls={tracker.total_uncached_calls}/{max_calls} (hits={tracker.total_cache_hits}) "
        f"sha256={full_sha[:12]} -> {out_json} ===",
        flush=True,
    )

    if evidence_out is not None:
        compact = _strip_raw_coords(payload)
        compact["schema"] = "rxnrlvr-v5-3-issue18-crn-diag-compact/v1"
        compact["source_full_diag_path"] = str(out_json)
        compact["source_full_diag_sha256"] = full_sha
        ev_sha = atomic_write_json(evidence_out, sanitize_json_obj(compact), write_sha256=True)
        print(f"=== [V5-3 Compact Evidence] sha256={ev_sha[:12]} -> {evidence_out} ===", flush=True)

    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Issue #18 (V5-2): CRN root soft-mode edge repair & unified-reference RRHO/Eyring audit."
    )
    ap.add_argument("--crn-json", type=Path, default=DEFAULT_CRN_JSON)
    ap.add_argument("--certified-json", type=Path, default=DEFAULT_CERTIFIED_JSON)
    ap.add_argument("--queue-json", type=Path, default=DEFAULT_QUEUE_JSON)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--evidence-out", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)

    ap.add_argument("--oracle", choices=("pyscf_dft", "mock"), default="pyscf_dft")
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--density-fit", action="store_true", default=False)
    ap.add_argument("--grid-response", dest="grid_response", action="store_true")
    ap.add_argument("--no-grid-response", dest="grid_response", action="store_false")
    ap.set_defaults(grid_response=True)
    ap.add_argument("--max-cycle", type=int, default=120)
    ap.add_argument("--cpu-only", action="store_true")

    ap.add_argument("--optimizer", choices=("geometric_tric", "prfo_v4", "prfo"), default="geometric_tric")
    ap.add_argument("--endpoint-optimizer", choices=("geometric_tric", "lbfgs"), default="geometric_tric")
    ap.add_argument("--hessian-method", choices=("analytic", "fd", "auto"), default="analytic")
    ap.add_argument("--max-opt-steps", type=int, default=80)
    ap.add_argument("--connectivity-steps", type=int, default=48)
    ap.add_argument("--mode2-disp-ang", type=float, default=DEFAULT_MODE2_DISPLACEMENT_ANG)
    ap.add_argument("--max-calls", type=int, default=800)

    ap.add_argument("--target-steps", type=str, default=",".join(DEFAULT_TARGET_STEPS))
    ap.add_argument("--temperatures-k", type=str, default="298.15,600.0,1000.0")
    ap.add_argument("--qrrho-cutoff-cm1", type=float, default=100.0)
    ap.add_argument("--audit-all-endpoints", dest="audit_all_endpoints", action="store_true")
    ap.add_argument("--strict-endpoints-only", dest="audit_all_endpoints", action="store_false")
    ap.set_defaults(audit_all_endpoints=True)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.grid_response:
        print(
            "WARNING: --no-grid-response requested; GPU4PySCF 1.8.1 requires grid_response=True "
            "for accurate UKS/RKS analytic Hessians.",
            file=sys.stderr,
            flush=True,
        )
    res = run_issue18_diagnostics(
        crn_json=args.crn_json,
        certified_json=args.certified_json,
        queue_json=args.queue_json if args.queue_json is not None and args.queue_json.is_file() else None,
        out_json=args.out_json,
        evidence_out=args.evidence_out,
        cache_dir=args.cache_dir,
        oracle_kind=str(args.oracle),
        xc=str(args.xc),
        basis=str(args.basis),
        density_fit=bool(args.density_fit),
        grid_response=bool(args.grid_response),
        max_cycle=int(args.max_cycle),
        use_gpu=not bool(args.cpu_only),
        optimizer=str(args.optimizer),
        endpoint_optimizer=str(args.endpoint_optimizer),
        hessian_method=str(args.hessian_method),
        max_opt_steps=int(args.max_opt_steps),
        connectivity_steps=int(args.connectivity_steps),
        mode2_disp_ang=float(args.mode2_disp_ang),
        max_calls=int(args.max_calls),
        target_steps=_parse_str_list(args.target_steps),
        temperatures_k=_parse_float_list(args.temperatures_k),
        qrrho_cutoff_cm1=float(args.qrrho_cutoff_cm1),
        audit_all_endpoints=bool(args.audit_all_endpoints),
        dry_run=bool(args.dry_run),
    )
    if args.dry_run:
        print(json.dumps(sanitize_json_obj(res), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
