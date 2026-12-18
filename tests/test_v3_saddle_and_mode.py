"""Unit tests for Issue #10 items 2 & 3: [v-] metric unification and strict reward gating."""
from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from rxnrlvr.geometry import (
    AMU_TO_ELECTRON_MASS,
    BOHR_PER_ANGSTROM,
    MODE_CANONICAL_METRIC,
    atomic_masses_au,
    canonicalize_mode_sign,
    cart_mode_to_mw,
    covalent_adjacency,
    internal_mw_basis,
    mode_alignment_loss,
    mw_mode_to_cart,
    project_mode_cart,
    project_mode_mw,
)
from rxnrlvr.oracles import HarmonicSaddleMockOracle, MoleculeInput
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
    budget_exhausted_result,
    cap_terminal_reward,
    exact_numerical_hessian_modes,
    gentlest_ascent_search,
    matrix_free_lowest_modes,
    shape_single_ended_group_rewards,
)


def _asymmetric_h_transfer_system() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Non-planar asymmetric [C, H, O, F] H-transfer saddle with distinct heavy/light masses.

    Atom 0 = C (12.0 amu), Atom 1 = H (1.007825 amu), Atom 2 = O (15.994915 amu),
    Atom 3 = F (18.998403 amu, bonded to C).
    In R, H is bonded to C (~1.09 A) and far from O (~2.05 A).
    In P, H is bonded to O (~0.97 A) and far from C (~2.15 A).
    """
    z = np.array([6, 1, 8, 9], dtype=np.int32)
    r = np.array(
        [
            [-1.50, 0.00, 0.00],   # C
            [-0.45, 0.30, 0.12],   # H (near C)
            [1.45, 0.05, -0.05],   # O (far from H)
            [-2.20, -1.10, 0.45],  # F (bonded to C, out of C-H-O plane)
        ],
        dtype=np.float64,
    )
    p = np.array(
        [
            [-1.55, -0.02, 0.02],  # C
            [0.52, 0.24, -0.10],   # H (near O)
            [1.42, 0.04, -0.04],   # O
            [-2.25, -1.12, 0.47],  # F
        ],
        dtype=np.float64,
    )
    ts = 0.5 * (r + p)
    # Sanity check covalent bond graphs in R and P are distinct
    adj_r = covalent_adjacency(z, r)
    adj_p = covalent_adjacency(z, p)
    assert adj_r[0, 1] and not adj_r[1, 2]
    assert adj_p[1, 2] and not adj_p[0, 1]
    return z, r, ts, p


def _random_o3(seed: int, det_sign: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) * det_sign < 0.0:
        q[:, 0] *= -1.0
    assert abs(np.linalg.det(q) - det_sign) < 1.0e-12
    return q


def _numerical_cart_hessian(
    oracle: HarmonicSaddleMockOracle, mol: MoleculeInput, delta_bohr: float = 1.0e-4
) -> np.ndarray:
    n_at = mol.n_atoms
    n_dof = 3 * n_at
    delta_ang = delta_bohr / BOHR_PER_ANGSTROM
    h_cart = np.zeros((n_dof, n_dof), dtype=np.float64)
    for col in range(n_dof):
        ia, ic = divmod(col, 3)
        rp = mol.coords_ang.copy()
        rm = mol.coords_ang.copy()
        rp[ia, ic] += delta_ang
        rm[ia, ic] -= delta_ang
        _, fp, okp, _ = oracle.evaluate_one(MoleculeInput(mol.atomic_numbers, rp, charge=mol.charge, uhf=mol.uhf))
        _, fm, okm, _ = oracle.evaluate_one(MoleculeInput(mol.atomic_numbers, rm, charge=mol.charge, uhf=mol.uhf))
        assert okp and okm and fp is not None and fm is not None
        h_cart[:, col] = -(fp.ravel() - fm.ravel()) / (2.0 * delta_bohr)
    return 0.5 * (h_cart + h_cart.T)


# ---------------------------------------------------------------------------
# 1. Asymmetric H-transfer [v-] M^(±1/2) metric unification & TR orthogonality
# ---------------------------------------------------------------------------
def test_asymmetric_h_transfer_metric_and_generalized_eigenproblem() -> None:
    assert MODE_CANONICAL_METRIC == "mass_weighted"
    z, r, ts, p = _asymmetric_h_transfer_system()
    masses = atomic_masses_au(z)
    sqrt_m = np.sqrt(masses)
    sqrt_m3 = np.repeat(sqrt_m, 3)
    inv_sqrt_m3 = 1.0 / sqrt_m3

    oracle = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)

    # Full exact Cartesian & mass-weighted Hessian eigenmode
    h_cart = _numerical_cart_hessian(oracle, mol_ts)
    h_mw = h_cart * np.outer(inv_sqrt_m3, inv_sqrt_m3)
    q_mw = internal_mw_basis(ts * BOHR_PER_ANGSTROM, masses)
    assert q_mw.shape == (12, 6)
    evals, evecs = np.linalg.eigh(0.5 * (q_mw.T @ h_mw @ q_mw + (q_mw.T @ h_mw @ q_mw).T))
    assert evals[0] < 0.0 and evals[1] > 0.0
    u_mw_ref = canonicalize_mode_sign((q_mw @ evecs[:, 0]).reshape(4, 3))

    # Verifier exposes canonical v1_mw_unit and aligned Eckart v1_cart_unit
    verifier = MatrixFreeSaddleVerifier(oracle, use_exact_hessian=True, check_irc=True, irc_steps=30)
    ver = verifier.verify_single_ended(mol_ts, mol_r)
    assert ver.status == "verified_one_R"
    assert ver.v1_mw_unit is not None and ver.v1_cart_unit is not None
    assert ver.v1_mw_unit.shape == (4, 3)
    assert ver.v1_cart_unit.shape == (4, 3)
    assert abs(float(np.linalg.norm(ver.v1_mw_unit)) - 1.0) < 1.0e-12
    assert abs(float(np.linalg.norm(ver.v1_cart_unit)) - 1.0) < 1.0e-12
    assert mode_alignment_loss(ver.v1_mw_unit, u_mw_ref) < 1.0e-12

    # Sign-canonicalization and v1_mw_unit <-> v1_cart_unit alignment
    assert np.array_equal(ver.v1_mw_unit, canonicalize_mode_sign(ver.v1_mw_unit))
    v_eckart = mw_mode_to_cart(ver.v1_mw_unit, ts, masses, project_cart_tr=False)
    assert np.allclose(ver.v1_cart_unit, v_eckart, atol=1.0e-12)

    # Exact M^(-1/2) H/C displacement amplification (~3.45x) on H-transfer
    u_ver = ver.v1_mw_unit
    u_h_over_c = float(np.linalg.norm(u_ver[1]) / np.linalg.norm(u_ver[0]))
    v_h_over_c = float(np.linalg.norm(v_eckart[1]) / np.linalg.norm(v_eckart[0]))
    expected_amp = float(np.sqrt(masses[0] / masses[1]))
    assert expected_amp > 3.4
    assert abs((v_h_over_c / u_h_over_c) - expected_amp) < 1.0e-12
    # Mixing MW and Cartesian modes without M^(±1/2) incurs large angular error
    v_eckart_ref = mw_mode_to_cart(u_mw_ref, ts, masses, project_cart_tr=False)
    assert mode_alignment_loss(u_mw_ref, v_eckart_ref) > 0.01

    # Generalized eigenproblem: H_cart v_eckart_ref = lambda_1 M v_eckart_ref
    lhs = h_cart @ v_eckart_ref.ravel()
    rhs = evals[0] * (np.repeat(masses, 3) * v_eckart_ref.ravel())
    assert float(np.linalg.norm(lhs - rhs)) < 1.0e-7

    # Exact Rayleigh negativity preserved when mapped to unweighted Cartesian GAD subspace
    v_gad = mw_mode_to_cart(u_mw_ref, ts, masses, project_cart_tr=True)
    rayleigh_gad = float(v_gad.ravel() @ h_cart @ v_gad.ravel())
    assert rayleigh_gad < 0.0

    # Exact round-trip bijection between MW and BOTH Cartesian frames
    u_back_from_gad = cart_mode_to_mw(v_gad, ts, masses)
    u_back_from_eckart = cart_mode_to_mw(v_eckart_ref, ts, masses)
    assert np.allclose(u_back_from_gad, u_mw_ref, atol=1.0e-13)
    assert np.allclose(u_back_from_eckart, u_mw_ref, atol=1.0e-13)
    assert np.allclose(cart_mode_to_mw(v_eckart, ts, masses), u_ver, atol=1.0e-13)
    v_gad_back = mw_mode_to_cart(u_back_from_gad, ts, masses, project_cart_tr=True)
    assert np.allclose(v_gad_back, v_gad, atol=1.0e-13)

    # TR-projection orthogonality in all three representations
    r_com = np.sum(masses[:, None] * ts, axis=0) / np.sum(masses)
    rc_m = ts - r_com
    rc_g = ts - np.mean(ts, axis=0)
    # 1) Canonical MW: sum sqrt(m) u = 0, sum sqrt(m) rc_m x u = 0
    assert float(np.linalg.norm(np.sum(sqrt_m[:, None] * u_mw_ref, axis=0))) / float(np.sum(sqrt_m)) < 1.0e-14
    assert float(np.linalg.norm(np.sum(sqrt_m[:, None] * np.cross(rc_m, u_mw_ref), axis=0))) / float(np.sum(sqrt_m)) < 1.0e-14
    # 2) Eckart Cartesian: sum m v = 0, sum m rc_m x v = 0
    assert float(np.linalg.norm(np.sum(masses[:, None] * v_eckart, axis=0))) / float(np.sum(masses)) < 1.0e-14
    assert float(np.linalg.norm(np.sum(masses[:, None] * np.cross(rc_m, v_eckart), axis=0))) / float(np.sum(masses)) < 1.0e-14
    # 3) Unweighted Cartesian GAD: sum v = 0, sum rc_g x v = 0
    assert float(np.linalg.norm(np.sum(v_gad, axis=0))) < 1.0e-14
    assert float(np.linalg.norm(np.sum(np.cross(rc_g, v_gad), axis=0))) < 1.0e-14

    # Agreement with internal_mw_basis SVD projector & unit-scaling invariance
    rng = np.random.default_rng(17)
    raw = rng.normal(size=(4, 3))
    p_svd = (q_mw @ (q_mw.T @ raw.ravel())).reshape(4, 3)
    p_svd /= np.linalg.norm(p_svd)
    p_fast = project_mode_mw(raw, ts, masses)
    assert np.allclose(p_fast, p_svd, atol=1.0e-13)
    p_scaled = project_mode_mw(raw, ts * BOHR_PER_ANGSTROM, masses / AMU_TO_ELECTRON_MASS)
    assert np.allclose(p_fast, p_scaled, atol=1.0e-13)

    # Invariance to adding huge rigid translation + infinitesimal rotation
    t_shift = np.array([25.0, -13.0, 7.5])
    omega = np.array([-4.2, 9.1, 1.3])
    rigid_cart = t_shift[None, :] + np.cross(omega[None, :], rc_m)
    assert np.allclose(cart_mode_to_mw(v_gad + rigid_cart, ts, masses), u_mw_ref, atol=1.0e-11)
    assert np.allclose(project_mode_cart(v_gad + rigid_cart, ts), v_gad, atol=1.0e-11)
    assert np.allclose(project_mode_mw(u_mw_ref + sqrt_m[:, None] * rigid_cart, ts, masses), u_mw_ref, atol=1.0e-11)


@pytest.mark.parametrize("det_sign", [1.0, -1.0])
def test_mode_o3_equivariance_and_sign_invariance(det_sign: float) -> None:
    z, _, ts, _ = _asymmetric_h_transfer_system()
    masses = atomic_masses_au(z)
    rng = np.random.default_rng(99 if det_sign > 0 else 101)
    raw = rng.normal(size=(4, 3))
    rot = _random_o3(7 if det_sign > 0 else 13, det_sign)
    shift = np.array([5.4, -2.8, 3.1])

    ts_x = ts @ rot.T + shift
    raw_x = raw @ rot.T

    # Strict +O(3) equivariance (canonicalize_sign=False)
    u_mw = project_mode_mw(raw, ts, masses)
    u_mw_x = project_mode_mw(raw_x, ts_x, masses)
    assert float(np.max(np.abs(u_mw_x - u_mw @ rot.T))) < 1.0e-13

    for proj_cart in (True, False):
        vc = mw_mode_to_cart(u_mw, ts, masses, project_cart_tr=proj_cart)
        vc_x = mw_mode_to_cart(u_mw_x, ts_x, masses, project_cart_tr=proj_cart)
        assert float(np.max(np.abs(vc_x - vc @ rot.T))) < 1.0e-13

    back = cart_mode_to_mw(raw, ts, masses)
    back_x = cart_mode_to_mw(raw_x, ts_x, masses)
    assert float(np.max(np.abs(back_x - back @ rot.T))) < 1.0e-13

    # Sign canonicalization & L_mode sign/scale/O(3) invariance
    assert np.array_equal(canonicalize_mode_sign(u_mw), canonicalize_mode_sign(-u_mw))
    assert mode_alignment_loss(u_mw, u_mw) == 0.0
    assert mode_alignment_loss(-u_mw, u_mw) == 0.0
    assert mode_alignment_loss(u_mw, -u_mw) == 0.0
    assert mode_alignment_loss(4.2 * u_mw, -0.3 * u_mw) < 1.0e-15

    other = project_mode_mw(rng.normal(size=(4, 3)), ts, masses)
    l_base = mode_alignment_loss(u_mw, other)
    l_rot = mode_alignment_loss(u_mw @ rot.T, other @ rot.T)
    assert abs(l_base - l_rot) < 1.0e-14
    assert abs(l_base - mode_alignment_loss(-u_mw, other)) < 1.0e-15

    # Exact orthogonal & 60-degree angle checks
    orth = other - float(np.sum(other * u_mw)) * u_mw
    orth /= np.linalg.norm(orth)
    assert abs(mode_alignment_loss(u_mw, orth) - 1.0) < 1.0e-15
    theta = np.pi / 3.0
    combo = np.cos(theta) * u_mw + np.sin(theta) * orth
    assert abs(mode_alignment_loss(combo, u_mw) - np.sin(theta) ** 2) < 1.0e-15
    assert mode_alignment_loss(np.zeros_like(u_mw), u_mw) == 1.0


def test_mode_edge_cases_linear_single_atom_and_invalid_masses() -> None:
    # Linear C-H-O rotated along an arbitrary 3D axis: d_int = 4
    z_lin = np.array([6, 1, 8], dtype=np.int32)
    m_lin = atomic_masses_au(z_lin)
    x_lin = np.array([[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float64)
    rot = _random_o3(55, 1.0)
    x_lin = x_lin @ rot.T
    axis = rot[:, 0]
    stretch_cart = np.vstack([-axis, 2.0 * axis, -axis])
    u_lin = cart_mode_to_mw(stretch_cart, x_lin, m_lin)
    assert abs(float(np.linalg.norm(u_lin)) - 1.0) < 1.0e-14
    # Pure rotation around axis perpendicular to bond must project to zero
    pure_rot_cart = np.cross(rot[:, 1][None, :], x_lin)
    assert np.allclose(cart_mode_to_mw(pure_rot_cart, x_lin, m_lin), 0.0)

    # Single atom -> zeros, no NaN
    z1 = np.array([8], dtype=np.int32)
    x1 = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    assert np.allclose(project_mode_mw(np.array([[1.0, 0.0, 0.0]]), x1, atomic_masses_au(z1)), 0.0)

    # Invalid masses
    for bad_m in (np.array([0.0, 1.0, 1.0]), np.array([-1.0, 1.0, 1.0]), np.array([np.nan, 1.0, 1.0])):
        with pytest.raises(ValueError, match="strictly positive"):
            project_mode_mw(stretch_cart, x_lin, bad_m)


def test_saddle_seed_mode_mw_and_gad_integration() -> None:
    z, r, ts, p = _asymmetric_h_transfer_system()
    masses = atomic_masses_au(z)
    oracle = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)

    f_ex, v_ex_cart, ok_ex, _ = exact_numerical_hessian_modes(oracle, mol_ts)
    assert ok_ex and v_ex_cart is not None
    u_mw_true = cart_mode_to_mw(v_ex_cart, ts, masses, canonicalize_sign=True)

    # Passing both seed_cart_dir and seed_mode_mw raises ValueError
    with pytest.raises(ValueError, match="at most one"):
        matrix_free_lowest_modes(oracle, mol_ts, seed_cart_dir=v_ex_cart, seed_mode_mw=u_mw_true)
    with pytest.raises(ValueError, match="at most one"):
        gentlest_ascent_search(oracle, mol_ts, seed_cart_dir=v_ex_cart, seed_mode_mw=u_mw_true, n_steps=1)

    # Lanczos seeded with exact u_mw_true recovers the imaginary frequency cleanly
    f_la, v_la_cart, ok_la, _ = matrix_free_lowest_modes(oracle, mol_ts, seed_mode_mw=u_mw_true, n_lanczos=6)
    assert ok_la and v_la_cart is not None
    assert abs(float(f_la[0] - f_ex[0])) < 1.0
    assert mode_alignment_loss(cart_mode_to_mw(v_la_cart, ts, masses), u_mw_true) < 1.0e-8

    # GAD seeded with u_mw_true converts via M^(-1/2) and reduces gradient on perturbed TS
    rng = np.random.default_rng(3)
    mol_pert = MoleculeInput(z, ts + rng.normal(0.0, 0.04, size=ts.shape), charge=0.0, uhf=1)
    _, f0, _, _ = oracle.evaluate_one(mol_pert)
    assert f0 is not None
    mol_ref, v_gad, n_gad = gentlest_ascent_search(oracle, mol_pert, seed_mode_mw=u_mw_true, n_steps=18)
    _, f1, _, _ = oracle.evaluate_one(mol_ref)
    assert f1 is not None and v_gad is not None and n_gad > 0
    assert float(np.linalg.norm(f1)) < float(np.linalg.norm(f0))
    # GAD returns unweighted Cartesian internal mode (zero centroid & unit norm)
    assert abs(float(np.linalg.norm(v_gad)) - 1.0) < 1.0e-12
    assert float(np.linalg.norm(np.sum(v_gad, axis=0))) < 1.0e-12

    # search_and_verify_single_ended with seed_mode_mw
    verifier = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=30)
    _, ver = verifier.search_and_verify_single_ended(mol_pert, mol_r, gad_steps=18, seed_mode_mw=u_mw_true)
    assert ver.status == "verified_one_R"
    assert ver.v1_mw_unit is not None and abs(float(np.linalg.norm(ver.v1_mw_unit)) - 1.0) < 1.0e-12


# ---------------------------------------------------------------------------
# 2. Exhaustive strict reward gating (#10 item 3)
# ---------------------------------------------------------------------------
def _make_ver(
    status: str,
    *,
    reward: float,
    converged: bool = True,
    is_index1: bool = False,
    irc_label: str = "not_run",
    irc_connected: bool = False,
    channel_key: str | None = None,
    spin_contamination: float = 0.0,
) -> VerificationResult:
    return VerificationResult(
        status=status,
        converged=converged,
        energy_eh=-10.0,
        barrier_fwd_kcal=20.0,
        barrier_rev_kcal=20.0,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        min_dist_ang=1.1,
        nu1_cm1=-700.0 if is_index1 else 150.0,
        nu2_cm1=250.0,
        n_imag=1 if is_index1 else 0,
        is_index1_saddle=is_index1,
        v1_cart_unit=None,
        irc_label=irc_label,
        irc_connected=irc_connected,
        irc_score=1.0 if irc_connected else 0.0,
        channel_key=channel_key,
        channel_display=channel_key,
        x_p_irc_ang=None,
        b_p_irc=None,
        spin_contamination=spin_contamination,
        reward=reward,
        n_oracle_evals=5,
    )


def test_exhaustive_single_ended_reward_gating() -> None:
    z, r, ts, p = _asymmetric_h_transfer_system()
    # Aggressive RewardConfig with huge bonuses and zero both_r penalty to test hard cap
    cfg = RewardConfig(index1_bonus=5.0, irc_bonus=5.0, both_r_penalty=0.0)
    oracle = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    verifier = MatrixFreeSaddleVerifier(oracle, reward_cfg=cfg, use_exact_hessian=True, check_irc=True, irc_steps=30)

    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)
    mol_p = MoleculeInput(z, p, charge=0.0, uhf=1)

    # 1) verified_one_R -> strictly positive reward, bonuses intact
    v_ok = verifier.verify_single_ended(mol_ts, mol_r)
    assert v_ok.status == "verified_one_R"
    assert v_ok.reward > 10.0
    assert v_ok.reward_components["index1_bonus"] == cfg.index1_bonus
    assert v_ok.reward_components["irc_bonus"] == cfg.irc_bonus

    # 2) clash (overlapping atoms and NaN coords)
    clash_coords = ts.copy()
    clash_coords[1] = clash_coords[0] + np.array([0.1, 0.0, 0.0])
    v_clash = verifier.verify_single_ended(MoleculeInput(z, clash_coords, charge=0.0, uhf=1), mol_r)
    assert v_clash.status == "clash" and v_clash.reward <= 0.0 and v_clash.v1_mw_unit is None
    nan_coords = ts.copy()
    nan_coords[0, 0] = np.nan
    v_clash_nan = verifier.verify_single_ended(MoleculeInput(z, nan_coords, charge=0.0, uhf=1), mol_r)
    assert v_clash_nan.status == "clash" and v_clash_nan.reward <= 0.0 and np.isfinite(v_clash_nan.reward)
    # Direct _clash_result guard even for out-of-range min_d
    assert verifier._clash_result(10.0).reward <= 0.0

    # 3) scf_fail (TS fail, non-finite energy/force, non-finite e_r_eh)
    class _FailOracle(HarmonicSaddleMockOracle):
        def __init__(self, mode: str) -> None:
            super().__init__(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
            self._mode = mode

        def evaluate_batch(self, molecules, **kwargs):  # type: ignore[override]
            res = super().evaluate_batch(molecules, **kwargs)
            if self._mode == "ts_unconv":
                conv = res.converged.copy()
                conv[0] = False
                return replace(res, converged=conv)
            if self._mode == "ts_nan_e":
                en = res.energies_eh.copy()
                en[0] = np.nan
                return replace(res, energies_eh=en)
            if self._mode == "ts_inf_f" and res.forces_eh_bohr is not None:
                fs = [f.copy() for f in res.forces_eh_bohr]
                fs[0][0, 0] = np.inf
                return replace(res, forces_eh_bohr=fs)
            if self._mode == "nan_s2":
                s2 = res.s2_expectation.copy()
                s2[0] = np.nan
                return replace(res, s2_expectation=s2)
            return res

    v_scf = MatrixFreeSaddleVerifier(_FailOracle("ts_unconv"), reward_cfg=cfg).verify_single_ended(mol_ts, mol_r)
    assert v_scf.status == "scf_fail" and not v_scf.converged and v_scf.reward <= 0.0
    v_nan_e = MatrixFreeSaddleVerifier(_FailOracle("ts_nan_e"), reward_cfg=cfg).verify_single_ended(mol_ts, mol_r)
    assert v_nan_e.status == "scf_fail" and v_nan_e.reward <= 0.0
    v_inf_f = MatrixFreeSaddleVerifier(_FailOracle("ts_inf_f"), reward_cfg=cfg).verify_single_ended(mol_ts, mol_r)
    assert v_inf_f.status == "scf_fail" and v_inf_f.reward <= 0.0
    v_nan_er = verifier.verify_single_ended(mol_ts, mol_r, e_r_eh=float("nan"))
    assert v_nan_er.status == "scf_fail" and v_nan_er.reward <= 0.0

    # 4) non_index1 (at reactant minimum, g_rms == 0, low barrier)
    v_min = verifier.verify_single_ended(mol_r, mol_r)
    assert v_min.status == "non_index1"
    assert v_min.reward <= 0.0
    assert v_min.reward_components["index1_bonus"] == 0.0
    assert v_min.reward_components["irc_bonus"] == 0.0
    assert v_min.reward_components["raw_reward"] > 0.0

    # 5) index1_both_R (conformational saddle, zero gradient, optimal barrier, both_r_penalty=0)
    p_conf = r.copy()
    p_conf[3, 2] += 0.30  # small F wag preserves covalent bond graph
    ts_conf = 0.5 * (r + p_conf)
    assert np.array_equal(covalent_adjacency(z, r), covalent_adjacency(z, p_conf))
    conf_oracle = HarmonicSaddleMockOracle(r, ts_conf, p_conf, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    v_both = MatrixFreeSaddleVerifier(
        conf_oracle, reward_cfg=cfg, use_exact_hessian=True, check_irc=True, irc_steps=25
    ).verify_single_ended(MoleculeInput(z, ts_conf, charge=0.0, uhf=1), mol_r)
    assert v_both.status == "index1_both_R"
    assert v_both.reward <= 0.0
    assert v_both.reward_components["index1_bonus"] == 0.0
    assert v_both.reward_components["irc_bonus"] == 0.0
    assert v_both.reward_components["raw_reward"] > 0.0

    # 6) index1_no_R (exact index-1 saddle, zero gradient, optimal barrier, unrelated R topology)
    r_unrelated = np.array(
        [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 3.5]], dtype=np.float64
    )
    mol_r_unrel = MoleculeInput(z, r_unrelated, charge=0.0, uhf=1)
    v_no_r = verifier.verify_single_ended(mol_ts, mol_r_unrel, e_r_eh=0.0)
    assert v_no_r.status == "index1_no_R"
    assert v_no_r.reward <= 0.0
    assert v_no_r.reward_components["index1_bonus"] == 0.0
    assert v_no_r.reward_components["irc_bonus"] == 0.0
    assert v_no_r.reward_components["raw_reward"] > 0.0

    # Also index1_no_R when check_irc=False (irc_label == "not_run")
    v_no_irc = MatrixFreeSaddleVerifier(
        oracle, reward_cfg=cfg, use_exact_hessian=True, check_irc=False
    ).verify_single_ended(mol_ts, mol_r)
    assert v_no_irc.status == "index1_no_R"
    assert v_no_irc.reward <= 0.0
    assert v_no_irc.reward_components["index1_bonus"] == 0.0

    # 7) budget_exhausted (distinct status, reward <= 0.0)
    v_bud = budget_exhausted_result(n_oracle_evals=11)
    assert v_bud.status == "budget_exhausted"
    assert v_bud.converged is False
    assert v_bud.reward <= 0.0
    assert v_bud.n_oracle_evals == 11
    assert v_bud.v1_mw_unit is None

    # All 6 failure statuses remain strictly distinct (never merged)
    failure_statuses = {v_clash.status, v_scf.status, v_min.status, v_both.status, v_no_r.status, v_bud.status}
    assert failure_statuses == {
        "clash",
        "scf_fail",
        "non_index1",
        "index1_both_R",
        "index1_no_R",
        "budget_exhausted",
    }

    # 8) Missing/non-finite <S^2> on open-shell radical fails closed (never silent 0 contam!)
    v_s2_nan = MatrixFreeSaddleVerifier(
        _FailOracle("nan_s2"), reward_cfg=cfg, use_exact_hessian=True, check_irc=True, irc_steps=30
    ).verify_single_ended(mol_ts, mol_r)
    assert np.isnan(v_s2_nan.spin_contamination)
    assert v_s2_nan.reward <= 0.0
    assert v_s2_nan.reward_components.get("s2_invalid") == 1.0

    # 9) Double-ended parity: verified_double > 0, non_index1 & index1_no_R <= 0
    v_de_ok = verifier.verify_double_ended(mol_ts, mol_r, mol_p)
    assert v_de_ok.status == "verified_double" and v_de_ok.reward > 0.0 and v_de_ok.v1_mw_unit is not None
    v_de_no = verifier.verify_double_ended(mol_ts, mol_r_unrel, mol_r_unrel, e_r_eh=0.0, e_p_eh=0.0)
    assert v_de_no.status == "index1_no_R" and v_de_no.reward <= 0.0
    assert v_de_no.reward_components["index1_bonus"] == 0.0
    v_de_min = verifier.verify_double_ended(mol_r, mol_r, mol_p)
    assert v_de_min.status == "non_index1" and v_de_min.reward <= 0.0


def test_cap_terminal_reward_and_group_shaping_fail_closed() -> None:
    non_verified = ("clash", "scf_fail", "non_index1", "index1_both_R", "index1_no_R", "budget_exhausted")
    for st in non_verified:
        assert cap_terminal_reward(10.0, status=st, converged=True, is_index1_saddle=True, irc_label="one_R", irc_connected=True) == 0.0
        assert cap_terminal_reward(-0.25, status=st) == -0.25
        assert cap_terminal_reward(float("nan"), status=st) <= 0.0
        assert cap_terminal_reward(float("inf"), status=st) <= 0.0

    # Fail-closed default and missing-flag guards on verified_one_R
    assert cap_terminal_reward(2.0, status="verified_one_R") == 0.0
    assert cap_terminal_reward(2.0, status="verified_one_R", converged=False, is_index1_saddle=True, irc_label="one_R", irc_connected=True) == 0.0
    assert cap_terminal_reward(2.0, status="verified_one_R", converged=True, is_index1_saddle=False, irc_label="one_R", irc_connected=True) == 0.0
    assert cap_terminal_reward(2.0, status="verified_one_R", converged=True, is_index1_saddle=True, irc_label="no_R", irc_connected=True) == 0.0
    assert cap_terminal_reward(2.0, status="verified_one_R", converged=True, is_index1_saddle=True, irc_label="one_R", irc_connected=False) == 0.0
    assert cap_terminal_reward(2.0, status="verified_one_R", converged=True, is_index1_saddle=True, irc_label="one_R", irc_connected=True, s2_valid=False) <= 0.0
    assert cap_terminal_reward(2.0, status="verified_one_R", converged=True, is_index1_saddle=True, irc_label="one_R", irc_connected=True) == 2.0

    # shape_single_ended_group_rewards defense-in-depth on inflated rewards
    group = [
        _make_ver(st, reward=5.0, converged=True, is_index1=(st.startswith("index1")), irc_label="one_R", irc_connected=True, channel_key=f"chan_{st}")
        for st in non_verified
    ] + [
        _make_ver("verified_one_R", reward=5.0, converged=False, is_index1=True, irc_label="one_R", irc_connected=True, channel_key="chan_unconv"),
        _make_ver("verified_one_R", reward=1.5, converged=True, is_index1=True, irc_label="one_R", irc_connected=True, channel_key="chan_valid"),
    ]
    for enable_div in (False, True):
        shaped = shape_single_ended_group_rewards(group, known_channel_keys=set(), enable_diversity=enable_div)
        assert np.all(shaped[:-1] <= 0.0), f"Non-verified leaked positive reward (div={enable_div}): {shaped}"
        assert shaped[-1] >= 1.5


# ---------------------------------------------------------------------------
# 3. Torch-free import guard (xtbflow-qc compatibility) & Torch parity tests
# ---------------------------------------------------------------------------
def test_geometry_and_saddle_import_without_torch() -> None:
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import rxnrlvr.geometry as g; import rxnrlvr.verifier.saddle as s; "
        "assert g.MODE_CANONICAL_METRIC == 'mass_weighted'; "
        "assert hasattr(s, 'cap_terminal_reward') and hasattr(s, 'budget_exhausted_result')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_torch_mode_helpers_parity_equivariance_and_nan_free_grads() -> None:
    torch = pytest.importorskip("torch")
    from rxnrlvr.geometry import (
        atomic_masses_au_torch,
        cart_mode_to_mw_torch,
        mode_alignment_loss_torch,
        mw_mode_to_cart_torch,
        project_mode_tr_torch,
    )

    z, _, ts, _ = _asymmetric_h_transfer_system()
    masses_np = atomic_masses_au(z)
    # Batch of 4 variable-size molecules (max_atoms=5):
    # [0] asymmetric C-H-O-F (4 atoms)
    # [1] spherical-top CH4 (5 atoms, degenerate inertia tensor!)
    # [2] linear CO2 (3 atoms, rank-2 inertia tensor!)
    # [3] single atom O (1 atom, rank-0!)
    ch4 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=np.float64,
    ) * 0.63
    co2 = np.array([[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]], dtype=np.float64)
    z_list = [z, np.array([6, 1, 1, 1, 1], np.int32), np.array([8, 6, 8], np.int32), np.array([8], np.int32)]
    x_list = [ts, ch4, co2, np.array([[0.5, -0.2, 0.1]], dtype=np.float64)]

    bsz, mmax = 4, 5
    z_t = torch.zeros((bsz, mmax), dtype=torch.long)
    mask_t = torch.zeros((bsz, mmax), dtype=torch.bool)
    x_t = torch.full((bsz, mmax, 3), 999.0, dtype=torch.float64)  # garbage in padded slots
    for i, (zi, xi) in enumerate(zip(z_list, x_list, strict=True)):
        n = len(zi)
        z_t[i, :n] = torch.as_tensor(zi, dtype=torch.long)
        mask_t[i, :n] = True
        x_t[i, :n] = torch.as_tensor(xi, dtype=torch.float64)

    m_t = atomic_masses_au_torch(z_t, mask=mask_t, dtype=torch.float64)
    assert np.allclose(m_t[0, :4].numpy(), masses_np, atol=1.0e-12)
    assert float(m_t[~mask_t].min().item()) == 1.0 and float(m_t[~mask_t].max().item()) == 1.0

    rng = np.random.default_rng(123)
    raw_np = rng.normal(size=(bsz, mmax, 3))
    raw_np[0, 4] = 1.0e6  # huge garbage in padded slot
    raw_t = torch.tensor(raw_np, dtype=torch.float64, requires_grad=True)

    u_mw_t = project_mode_tr_torch(raw_t, x_t, masses=m_t, mask=mask_t)
    assert torch.all(torch.isfinite(u_mw_t))
    assert float(u_mw_t[~mask_t].abs().max().item()) == 0.0
    assert float(u_mw_t[3].abs().max().item()) == 0.0  # single atom

    # Exact parity with NumPy on asymmetric H-transfer
    u_mw_0 = project_mode_mw(raw_np[0, :4], ts, masses_np)
    assert np.allclose(u_mw_t[0, :4].detach().numpy(), u_mw_0, atol=1.0e-12)

    # Round-trip & NumPy parity for mw_mode_to_cart_torch / cart_mode_to_mw_torch
    for proj_cart in (True, False):
        vc_t = mw_mode_to_cart_torch(u_mw_t, x_t, m_t, mask=mask_t, project_cart_tr=proj_cart)
        vc_0 = mw_mode_to_cart(u_mw_0, ts, masses_np, project_cart_tr=proj_cart)
        assert np.allclose(vc_t[0, :4].detach().numpy(), vc_0, atol=1.0e-12)
        back_t = cart_mode_to_mw_torch(vc_t, x_t, m_t, mask=mask_t)
        assert np.allclose(back_t[:3].detach().numpy(), u_mw_t[:3].detach().numpy(), atol=1.0e-12)

    # O(3) reflection equivariance
    rot = torch.as_tensor(_random_o3(31, -1.0), dtype=torch.float64)
    shift = torch.tensor([[[3.1, -4.2, 2.0]]], dtype=torch.float64)
    u_rot = project_mode_tr_torch(raw_t.detach() @ rot.T, x_t @ rot.T + shift, masses=m_t, mask=mask_t)
    assert float((u_rot - (u_mw_t.detach() @ rot.T) * mask_t[..., None]).abs().max().item()) < 1.0e-12

    # Sign-invariant loss & NaN-free backward on degenerate inertia tensors
    tgt_np = rng.normal(size=(bsz, mmax, 3))
    tgt_t = project_mode_tr_torch(torch.tensor(tgt_np, dtype=torch.float64), x_t, masses=m_t, mask=mask_t)
    valid = torch.tensor([True, True, True, False])
    loss_pos = mode_alignment_loss_torch(u_mw_t, tgt_t, mask_t, valid_mask=valid, reduction="mean")
    loss_neg = mode_alignment_loss_torch(-u_mw_t, tgt_t, mask_t, valid_mask=valid, reduction="mean")
    assert abs(float(loss_pos.item() - loss_neg.item())) < 1.0e-14
    loss_pos.backward()
    assert raw_t.grad is not None and torch.all(torch.isfinite(raw_t.grad))

    # NaN-free backward at exact zero u_pred and all-False valid_mask
    z_pred = torch.zeros((bsz, mmax, 3), dtype=torch.float64, requires_grad=True)
    l_zero = mode_alignment_loss_torch(z_pred, tgt_t, mask_t, reduction="mean")
    assert abs(float(l_zero.item()) - 1.0) < 1.0e-14
    l_zero.backward()
    assert z_pred.grad is not None and torch.all(torch.isfinite(z_pred.grad))

    z_pred2 = torch.randn((bsz, mmax, 3), dtype=torch.float64, requires_grad=True)
    l_empty = mode_alignment_loss_torch(z_pred2, tgt_t, mask_t, valid_mask=torch.zeros(bsz, dtype=torch.bool))
    assert float(l_empty.item()) == 0.0
    l_empty.backward()
    assert z_pred2.grad is not None and float(z_pred2.grad.abs().max().item()) == 0.0


def test_nan_padded_torch_and_direct_nan_lanczos_seed_regression() -> None:
    # Direct matrix_free_lowest_modes with NaN / inf seeds must fall back cleanly
    z, r, ts, p = _asymmetric_h_transfer_system()
    oracle = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)
    f_ex, _, ok_ex, _ = exact_numerical_hessian_modes(oracle, mol_ts)
    assert ok_ex
    for bad_val in (np.nan, np.inf):
        bad_seed = np.full((4, 3), bad_val, dtype=np.float64)
        f_mw, v_mw, ok_mw, _ = matrix_free_lowest_modes(oracle, mol_ts, seed_mode_mw=bad_seed, n_lanczos=6)
        assert ok_mw and v_mw is not None and np.all(np.isfinite(f_mw)) and np.all(np.isfinite(v_mw))
        assert abs(float(f_mw[0] - f_ex[0])) < 1.0
        f_ca, v_ca, ok_ca, _ = matrix_free_lowest_modes(oracle, mol_ts, seed_cart_dir=bad_seed, n_lanczos=6)
        assert ok_ca and v_ca is not None and np.all(np.isfinite(f_ca)) and np.all(np.isfinite(v_ca))

    # Torch NaN-padded coords/mode/masses (~mask) and NaN u_target (~valid_mask)
    torch = pytest.importorskip("torch")
    from rxnrlvr.geometry import (
        cart_mode_to_mw_torch,
        mode_alignment_loss_torch,
        mw_mode_to_cart_torch,
        project_mode_tr_torch,
    )

    masses_np = atomic_masses_au(z)
    rng = np.random.default_rng(77)
    bsz, mmax = 2, 5
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, False]])
    x_clean = torch.zeros((bsz, mmax, 3), dtype=torch.float64)
    x_clean[:, :4] = torch.as_tensor(ts, dtype=torch.float64)
    x_nan = x_clean.clone()
    x_nan[~mask] = float("nan")

    m_clean = torch.ones((bsz, mmax), dtype=torch.float64)
    m_clean[:, :4] = torch.as_tensor(masses_np, dtype=torch.float64)
    m_nan = m_clean.clone()
    m_nan[~mask] = float("nan")

    raw_base = torch.tensor(rng.normal(size=(bsz, mmax, 3)), dtype=torch.float64)
    raw_clean = raw_base.clone().detach().requires_grad_(True)
    raw_nan = raw_base.clone()
    raw_nan[~mask] = float("nan")
    raw_nan = raw_nan.detach().requires_grad_(True)

    u_clean = project_mode_tr_torch(raw_clean, x_clean, masses=m_clean, mask=mask)
    u_nan = project_mode_tr_torch(raw_nan, x_nan, masses=m_nan, mask=mask)
    assert torch.all(torch.isfinite(u_nan))
    assert float(u_nan[~mask].abs().max().item()) == 0.0
    assert np.allclose(u_nan.detach().numpy(), u_clean.detach().numpy(), atol=1.0e-14)

    for proj_cart in (True, False):
        vc = mw_mode_to_cart_torch(u_nan, x_nan, m_nan, mask=mask, project_cart_tr=proj_cart)
        assert torch.all(torch.isfinite(vc))
        vc_nan = vc.detach().clone()
        vc_nan[~mask] = float("nan")
        back = cart_mode_to_mw_torch(vc_nan, x_nan, m_nan, mask=mask)
        assert torch.all(torch.isfinite(back))
        assert np.allclose(back.detach().numpy(), u_clean.detach().numpy(), atol=1.0e-13)

    tgt_clean = project_mode_tr_torch(
        torch.tensor(rng.normal(size=(bsz, mmax, 3)), dtype=torch.float64), x_clean, masses=m_clean, mask=mask
    )
    tgt_nan = tgt_clean.clone()
    tgt_nan[~mask] = float("nan")
    tgt_nan[1] = float("nan")  # entire invalid sample is NaN
    valid_mask = torch.tensor([True, False])

    l_clean = mode_alignment_loss_torch(u_clean, tgt_clean, mask, valid_mask=valid_mask, reduction="mean")
    l_nan = mode_alignment_loss_torch(u_nan, tgt_nan, mask, valid_mask=valid_mask, reduction="mean")
    assert torch.isfinite(l_nan)
    assert abs(float(l_nan.item() - l_clean.item())) < 1.0e-14
    l_nan.backward()
    assert raw_nan.grad is not None and torch.all(torch.isfinite(raw_nan.grad))
    assert float(raw_nan.grad[~mask].abs().max().item()) == 0.0
    assert float(raw_nan.grad[1].abs().max().item()) == 0.0

    # Also verify reduction="none" keeps invalid item strictly 0.0 with finite grad
    p2 = raw_base.clone().detach().requires_grad_(True)
    per = mode_alignment_loss_torch(p2, tgt_nan, mask, valid_mask=valid_mask, reduction="none")
    assert torch.all(torch.isfinite(per)) and float(per[1].item()) == 0.0
    per.sum().backward()
    assert p2.grad is not None and torch.all(torch.isfinite(p2.grad))
    assert float(p2.grad[1].abs().max().item()) == 0.0

