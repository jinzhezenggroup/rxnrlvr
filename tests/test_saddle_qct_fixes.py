"""Focused regression tests for saddle verifier, worker pool, and QCT dynamics fixes."""
from __future__ import annotations

import inspect
import math
import os
import subprocess
import sys
import warnings
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

import rxnrlvr.geometry as geom_mod
import rxnrlvr.qct.dynamics as qct_dyn
import rxnrlvr.verifier as verifier_pkg
import rxnrlvr.verifier.pool as pool_mod
from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    atomic_masses_au,
    canonical_graph_key,
    cart_mode_to_mw,
    covalent_adjacency,
    internal_mw_basis,
    mode_alignment_loss,
)
from rxnrlvr.oracles import (
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleBudgetExceededError,
)
from rxnrlvr.qct.dynamics import (
    prfo_optimize_saddle,
    project_tr_rot_basis,
    relax_minimum_lbfgs,
)
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    _run_bidirectional_descent,
    damped_irc_double_ended,
    damped_irc_single_ended,
    gentlest_ascent_search,
    matrix_free_lowest_modes,
)


def _asymmetric_h_transfer() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Non-planar [C, H, O, F] H-transfer system with distinct R and P covalent graphs."""
    z = np.array([6, 1, 8, 9], dtype=np.int32)
    r = np.array(
        [
            [-1.50, 0.00, 0.00],
            [-0.45, 0.30, 0.12],
            [1.45, 0.05, -0.05],
            [-2.20, -1.10, 0.45],
        ],
        dtype=np.float64,
    )
    p = np.array(
        [
            [-1.55, -0.02, 0.02],
            [0.52, 0.24, -0.10],
            [1.42, 0.04, -0.04],
            [-2.25, -1.12, 0.47],
        ],
        dtype=np.float64,
    )
    ts = 0.5 * (r + p)
    return z, r, ts, p


# ---------------------------------------------------------------------------
# 1. Critical #1: SCF-failed / clashing / non-finite IRC branch rejection
# ---------------------------------------------------------------------------
def test_irc_rejects_scf_failed_clashing_and_nonfinite_branches() -> None:
    z, r, ts, p = _asymmetric_h_transfer()
    base = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)
    mol_p = MoleculeInput(z, p, charge=0.0, uhf=1)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)

    _, v1, ok_spec, _ = matrix_free_lowest_modes(base, mol_ts, n_lanczos=6)
    assert ok_spec and v1 is not None

    # Sanity check: healthy oracle produces one_R and double_ok
    ok_se = damped_irc_single_ended(base, mol_ts, v1, mol_r, n_steps=20)
    assert ok_se["irc_label"] == "one_R" and ok_se["irc_connected"] is True
    ok_de, _, _ = damped_irc_double_ended(base, mol_ts, v1, mol_r, mol_p, n_steps=20)
    assert ok_de is True

    class _OneBranchFailOracle(HarmonicSaddleMockOracle):
        """Fails whichever IRC branch heads toward P (leaves the R-bound branch intact!)."""

        def __init__(self, fail_kind: str) -> None:
            super().__init__(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
            self._fail_kind = fail_kind

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            conv = res.converged.copy()
            energies = res.energies_eh.copy()
            forces = [f.copy() for f in res.forces_eh_bohr] if res.forces_eh_bohr is not None else None
            for idx, mol in enumerate(molecules):
                # Trigger failure specifically on the product-side displaced branch
                d_r = float(np.linalg.norm(mol.coords_ang - r))
                d_p = float(np.linalg.norm(mol.coords_ang - p))
                if d_p + 1.0e-3 < d_r:
                    if self._fail_kind == "scf_fail":
                        conv[idx] = False
                    elif self._fail_kind == "nan_energy":
                        energies[idx] = float("nan")
                    elif self._fail_kind == "clash_step" and forces is not None:
                        # Force pushing H (atom 1) onto O (atom 2) on the P side -> clash < 0.50 A
                        forces[idx] = np.zeros_like(forces[idx])
                        forces[idx][1] = (mol.coords_ang[2] - mol.coords_ang[1]) * 50.0
                        forces[idx][2] = (mol.coords_ang[1] - mol.coords_ang[2]) * 50.0
            return replace(res, converged=conv, energies_eh=energies, forces_eh_bohr=forces)

    for kind in ("scf_fail", "nan_energy", "clash_step"):
        ora = _OneBranchFailOracle(kind)
        _, _, ep, em, _, f_plus, f_minus = _run_bidirectional_descent(
            ora, mol_ts, v1, n_steps=20, return_branch_failed=True
        )
        assert f_plus or f_minus, f"Expected one branch to fail for kind={kind}"
        assert not (np.isfinite(ep) and np.isfinite(em))

        # Single-ended IRC MUST reject as no_R (never one_R!)
        irc_se = damped_irc_single_ended(ora, mol_ts, v1, mol_r, n_steps=20)
        assert irc_se["irc_label"] == "no_R"
        assert irc_se["irc_connected"] is False
        assert irc_se["x_p_irc"] is None and irc_se["b_p_irc"] is None
        assert irc_se["channel_key"] is None

        # Double-ended IRC MUST reject as False / 0.0
        conn_de, score_de, _ = damped_irc_double_ended(ora, mol_ts, v1, mol_r, mol_p, n_steps=20)
        assert conn_de is False and score_de == 0.0

    # End-to-end verify_single_ended / verify_double_ended with SCF-failed product IRC branch
    class _IRCOnlyBranchFailOracle(HarmonicSaddleMockOracle):
        """Healthy at TS and FD displacements; fails SCF once displaced >= 0.08 A toward P."""

        def __init__(self) -> None:
            super().__init__(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            conv = res.converged.copy()
            for idx, mol in enumerate(molecules):
                d_ts = float(np.linalg.norm(mol.coords_ang - ts))
                d_r = float(np.linalg.norm(mol.coords_ang - r))
                d_p = float(np.linalg.norm(mol.coords_ang - p))
                if d_ts > 0.08 and d_p > 0.05 and d_p + 1.0e-3 < d_r:
                    conv[idx] = False
            return replace(res, converged=conv)

    v_ora = _IRCOnlyBranchFailOracle()
    verifier = MatrixFreeSaddleVerifier(v_ora, use_exact_hessian=True, check_irc=True, irc_steps=20)
    r_se = verifier.verify_single_ended(mol_ts, mol_r)
    assert r_se.status == "index1_no_R"
    assert r_se.irc_label == "no_R" and r_se.irc_connected is False
    assert r_se.reward <= 0.0
    assert r_se.x_p_irc_ang is None and r_se.b_p_irc is None

    r_de = verifier.verify_double_ended(mol_ts, mol_r, mol_p)
    assert r_de.status == "index1_no_R"
    assert r_de.irc_label == "double_fail" and r_de.irc_connected is False
    assert r_de.reward <= 0.0


# ---------------------------------------------------------------------------
# 2. Issue #14: GAD lowest-grad / mode-step synchronization
# ---------------------------------------------------------------------------
def test_gad_synchronizes_mode_with_best_coords_step() -> None:
    z = np.array([6, 1, 8, 9], dtype=np.int32)
    x0 = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [2.4, -0.1, 0.3], [-0.9, -0.8, 0.6]],
        dtype=np.float64,
    )
    q_int = internal_mw_basis(x0 * BOHR_PER_ANGSTROM, np.ones(4, dtype=np.float64))
    e0, e1, e2 = q_int[:, 0], q_int[:, 1], q_int[:, 2]

    class _MultiStepGADOracle:
        """Step 0: high grad; Step 1: lowest grad with mode e0; Steps 2-3: worse grad & mode rotates to e1."""

        def __init__(self) -> None:
            self.calls = 0
            self.coords_seen: list[np.ndarray] = []

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            _ = want_forces
            step = self.calls
            self.calls += 1
            self.coords_seen.append(molecules[0].coords_ang.copy())
            c0 = molecules[0].coords_ang.ravel()
            cp = molecules[1].coords_ang.ravel()
            dv_bohr = (cp - c0) * BOHR_PER_ANGSTROM

            if step == 0:
                f_c = (0.05 * e0).reshape(4, 3)
                h = -0.30 * np.outer(e0, e0) + 0.50 * (np.eye(12) - np.outer(e0, e0))
            elif step == 1:
                f_c = (0.005 * e0).reshape(4, 3)  # Lowest gradient step!
                h = -0.30 * np.outer(e0, e0) + 0.50 * (np.eye(12) - np.outer(e0, e0))
            else:
                f_c = (0.25 * e1).reshape(4, 3)
                # Strongly rotate lowest mode away from e0 toward e1/e2
                h = (
                    -1.20 * np.outer(e1, e1)
                    - 0.90 * np.outer(e0, e1)
                    - 0.90 * np.outer(e1, e0)
                    + 0.40 * np.outer(e2, e2)
                )
            hv = (h @ dv_bohr).reshape(4, 3)
            return OracleBatchResult(
                energies_eh=np.zeros(3, dtype=np.float64),
                forces_eh_bohr=[f_c, f_c - hv, f_c + hv],
                converged=np.ones(3, dtype=bool),
                s2_expectation=np.zeros(3, dtype=np.float64),
                calls_consumed=3,
            )

    mol0 = MoleculeInput(z, x0, charge=0.0, uhf=0)
    for pref_neg in (True, False):
        ora = _MultiStepGADOracle()
        mol_ret, v_ret, _ = gentlest_ascent_search(
            ora,
            mol0,
            seed_cart_dir=e0.reshape(4, 3),
            n_steps=4,
            grad_tol_eh_bohr=1.0e-5,
            prefer_negative_curvature=pref_neg,
        )
        assert v_ret is not None
        # Must return step 1 coords AND step 1 mode (aligned with e0, NOT step 3's rotated mode!)
        np.testing.assert_allclose(mol_ret.coords_ang, ora.coords_seen[1], atol=1.0e-12)
        assert abs(float(np.dot(v_ret.ravel(), e0))) > 0.999


# ---------------------------------------------------------------------------
# 3. BE-seeded GAD preserves converged v1_gad into verify_single_ended
# ---------------------------------------------------------------------------
def test_be_seeded_gad_forwards_v1_gad_to_verify_single_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    import rxnrlvr.verifier.saddle as saddle_mod

    z, r, ts, p = _asymmetric_h_transfer()
    ora = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)
    rng = np.random.default_rng(3)
    mol_ts = MoleculeInput(z, ts + rng.normal(0.0, 0.015, size=ts.shape), charge=0.0, uhf=1)
    adj_r = covalent_adjacency(z, r)
    adj_p = covalent_adjacency(z, p)
    b_r = geom_mod.approximate_be_from_graph(z, adj_r, charge=0.0, uhf=1).astype(np.float32)
    b_p = geom_mod.approximate_be_from_graph(z, adj_p, charge=0.0, uhf=1).astype(np.float32)

    verifier = MatrixFreeSaddleVerifier(ora, n_lanczos=6, check_irc=True, irc_steps=20)
    seen_gad_v1: list[np.ndarray | None] = []
    seen_seeds: list[np.ndarray | None] = []
    orig_gad = saddle_mod.gentlest_ascent_search
    orig_verify = verifier.verify_single_ended

    def _spy_gad(*args: Any, **kwargs: Any):
        out = orig_gad(*args, **kwargs)
        seen_gad_v1.append(out[1])
        return out

    def _spy_verify(*args: Any, **kwargs: Any):
        seen_seeds.append(kwargs.get("seed_mode_mw"))
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(saddle_mod, "gentlest_ascent_search", _spy_gad)
    monkeypatch.setattr(verifier, "verify_single_ended", _spy_verify)

    # Call with seed_mode_mw=None (BE-seeded GAD)
    refined, ver = verifier.search_and_verify_single_ended(
        mol_ts, mol_r, b_r=b_r, b_pred=b_p, gad_steps=16, seed_mode_mw=None
    )
    assert len(seen_gad_v1) == 1 and seen_gad_v1[0] is not None
    assert len(seen_seeds) == 1
    forwarded = seen_seeds[0]
    assert forwarded is not None, "BE-seeded GAD must forward converted v1_gad as seed_mode_mw"
    assert forwarded.shape == (len(z), 3)
    assert np.all(np.isfinite(forwarded))
    assert abs(float(np.linalg.norm(forwarded)) - 1.0) < 1.0e-10
    # Forwarded seed must match cart_mode_to_mw(v1_gad, refined.coords_ang, masses) exactly
    masses = atomic_masses_au(z)
    expected_mw = cart_mode_to_mw(seen_gad_v1[0], refined.coords_ang, masses)
    np.testing.assert_allclose(forwarded, expected_mw, atol=1.0e-12)
    assert ver.status == "verified_one_R"
    assert ver.v1_mw_unit is not None
    assert mode_alignment_loss(forwarded, ver.v1_mw_unit) < 0.25


# ---------------------------------------------------------------------------
# 4. Verifier edge cases: NaN <S^2>, Lanczos SCF fail, negative/non-finite barrier
# ---------------------------------------------------------------------------
def test_verifier_edge_cases_s2_lanczos_scf_and_barrier_guards() -> None:
    z, r, ts, p = _asymmetric_h_transfer()
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)
    mol_p = MoleculeInput(z, p, charge=0.0, uhf=1)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)
    cfg = RewardConfig(index1_bonus=2.0, irc_bonus=2.0)

    # 4a. s2_valid=False (NaN <S^2>) -> NOT verified_one_R / verified_double, status="scf_fail", reward <= 0
    class _NaNS2Oracle(HarmonicSaddleMockOracle):
        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            s2 = np.full_like(res.s2_expectation, np.nan)
            return replace(res, s2_expectation=s2)

    v_nan_s2 = MatrixFreeSaddleVerifier(
        _NaNS2Oracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35),
        reward_cfg=cfg,
        use_exact_hessian=True,
        check_irc=True,
        irc_steps=20,
    )
    r_se_s2 = v_nan_s2.verify_single_ended(mol_ts, mol_r)
    assert r_se_s2.status == "scf_fail" and r_se_s2.status != "verified_one_R"
    assert r_se_s2.converged is False
    assert r_se_s2.reward <= 0.0
    assert np.isnan(r_se_s2.spin_contamination)
    assert r_se_s2.reward_components.get("s2_invalid") == 1.0

    r_de_s2 = v_nan_s2.verify_double_ended(mol_ts, mol_r, mol_p)
    assert r_de_s2.status == "scf_fail" and r_de_s2.status != "verified_double"
    assert r_de_s2.converged is False
    assert r_de_s2.reward <= 0.0
    assert r_de_s2.reward_components.get("s2_invalid") == 1.0

    # 4b. Lanczos HVP SCF failure (spec_ok=False) -> "scf_fail", NOT "non_index1", reward <= 0
    class _LanczosFailOracle(HarmonicSaddleMockOracle):
        def __init__(self) -> None:
            super().__init__(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
            self._batch_n = 0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            self._batch_n += 1
            if self._batch_n == 2:  # First Lanczos HVP batch fails SCF
                conv = res.converged.copy()
                conv[0] = False
                return replace(res, converged=conv)
            return res

    r_lan_se = MatrixFreeSaddleVerifier(
        _LanczosFailOracle(), reward_cfg=cfg, n_lanczos=6, check_irc=True
    ).verify_single_ended(mol_ts, mol_r)
    assert r_lan_se.status == "scf_fail"
    assert r_lan_se.converged is False
    assert r_lan_se.reward <= 0.0

    r_lan_de = MatrixFreeSaddleVerifier(
        _LanczosFailOracle(), reward_cfg=cfg, n_lanczos=6, check_irc=True
    ).verify_double_ended(mol_ts, mol_r, mol_p)
    assert r_lan_de.status == "scf_fail"
    assert r_lan_de.converged is False
    assert r_lan_de.reward <= 0.0

    # 4c. Negative barrier_fwd (< 0) and non-finite barrier_fwd -> NEVER verified_one_R, reward <= 0
    base_ora = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    v_base = MatrixFreeSaddleVerifier(base_ora, reward_cfg=cfg, use_exact_hessian=True, check_irc=True, irc_steps=20)
    # Supply e_r_eh higher than e_ts -> bar_fwd < 0
    r_neg = v_base.verify_single_ended(mol_ts, mol_r, e_r_eh=0.20)
    assert r_neg.barrier_fwd_kcal < 0.0
    assert r_neg.status != "verified_one_R"
    assert r_neg.reward <= 0.0

    # Overflow e_r_eh -> non-finite bar_fwd
    r_ovf = v_base.verify_single_ended(mol_ts, mol_r, e_r_eh=-1.0e308)
    assert not np.isfinite(r_ovf.barrier_fwd_kcal)
    assert r_ovf.status == "scf_fail"
    assert r_ovf.reward <= 0.0

    # Double-ended negative barrier guard
    r_de_neg = v_base.verify_double_ended(mol_ts, mol_r, mol_p, e_r_eh=0.20, e_p_eh=0.0)
    assert r_de_neg.status != "verified_double" and r_de_neg.reward <= 0.0


# ---------------------------------------------------------------------------
# 5. Zero RuntimeWarning on NaN / Inf Lanczos & GAD seeds
# ---------------------------------------------------------------------------
def test_zero_runtime_warning_on_nan_inf_lanczos_and_gad_seeds() -> None:
    z, r, ts, p = _asymmetric_h_transfer()
    ora = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for bad in (np.nan, np.inf, -np.inf):
            bad_seed = np.full((len(z), 3), bad, dtype=np.float64)
            f_mw, v_mw, ok_mw, _ = matrix_free_lowest_modes(ora, mol_ts, seed_mode_mw=bad_seed, n_lanczos=6)
            assert ok_mw and v_mw is not None and np.all(np.isfinite(f_mw))
            f_ca, v_ca, ok_ca, _ = matrix_free_lowest_modes(ora, mol_ts, seed_cart_dir=bad_seed, n_lanczos=6)
            assert ok_ca and v_ca is not None and np.all(np.isfinite(f_ca))
            _, v_g1, _ = gentlest_ascent_search(ora, mol_ts, seed_mode_mw=bad_seed, n_steps=2)
            assert v_g1 is not None and np.all(np.isfinite(v_g1))
            _, v_g2, _ = gentlest_ascent_search(ora, mol_ts, seed_cart_dir=bad_seed, n_steps=2)
            assert v_g2 is not None and np.all(np.isfinite(v_g2))


# ---------------------------------------------------------------------------
# 6. to_worker_kwargs, worst_case_*_calls, and torch-free verifier.pool
# ---------------------------------------------------------------------------
def test_to_worker_kwargs_and_worst_case_calls_completeness() -> None:
    z, r, ts, p = _asymmetric_h_transfer()
    ora = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    custom_rc = RewardConfig(grad_scale_eh_bohr=0.015, imag_min_cm1=75.0, novelty_bonus=0.25)
    v = MatrixFreeSaddleVerifier(
        ora,
        reward_cfg=custom_rc,
        n_lanczos=9,
        use_exact_hessian=False,
        check_irc=True,
        irc_steps=18,
        delta_bohr=1.5e-3,
        full_fd_hessian_max_atoms=12,
        hessian_mode="full_fd",
        irc_lbfgs_finish_steps=10,
        gad_finish_prfo_steps=8,
        prefer_negative_curvature=False,
        require_stationary_grad=True,
        stationary_grad_rms_tol=1.2e-3,
        stationary_grad_max_tol=3.4e-3,
    )

    wk = v.to_worker_kwargs()
    sig_params = set(inspect.signature(MatrixFreeSaddleVerifier.__init__).parameters) - {"self", "oracle"}
    assert set(wk.keys()) == sig_params, f"Missing/extra worker kwargs: {set(wk.keys()) ^ sig_params}"
    assert isinstance(wk["reward_cfg"], dict)

    # Round-trip directly via MatrixFreeSaddleVerifier(oracle, **wk)
    v2 = MatrixFreeSaddleVerifier(ora, **wk)
    assert v2.to_worker_kwargs() == wk
    assert v2.cfg == custom_rc

    # worst_case_verify_calls checks across lanczos / full_fd_hessian_max_atoms / hessian_mode / lbfgs
    v_lan = MatrixFreeSaddleVerifier(ora, n_lanczos=6, check_irc=True, irc_steps=20)
    assert v_lan.worst_case_verify_calls(8, need_r_sp=False) == 1 + 12 + 40
    assert v_lan.worst_case_verify_calls(8, need_r_sp=True) == 2 + 12 + 40

    v_max_at = MatrixFreeSaddleVerifier(
        ora, n_lanczos=6, full_fd_hessian_max_atoms=8, check_irc=True, irc_steps=10, irc_lbfgs_finish_steps=5
    )
    # n=8 <= 8 -> full FD (6*8=48); IRC = 2*(10 + (1+4*5)) = 62
    assert v_max_at.worst_case_verify_calls(8, need_r_sp=False) == 1 + 48 + 62
    # n=9 > 8 -> Lanczos (2*6=12)
    assert v_max_at.worst_case_verify_calls(9, need_r_sp=False) == 1 + 12 + 62

    v_full_mode = MatrixFreeSaddleVerifier(ora, hessian_mode="full_fd", check_irc=False)
    assert v_full_mode.worst_case_verify_calls(6, need_r_sp=True) == 2 + 36

    # worst_case_gad_calls accounts for gad_steps + gad_finish_prfo_steps + verify
    v_gad = MatrixFreeSaddleVerifier(
        ora,
        n_lanczos=6,
        full_fd_hessian_max_atoms=6,
        check_irc=True,
        irc_steps=10,
        irc_lbfgs_finish_steps=4,
        gad_finish_prfo_steps=6,
    )
    wc_gad = v_gad.worst_case_gad_calls(4, gad_steps=8, need_r_sp=True)
    # Must strictly bound an actual execution
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)
    mol_ts = MoleculeInput(z, ts + 0.02, charge=0.0, uhf=1)
    _, actual_ver = v_gad.search_and_verify_single_ended(mol_ts, mol_r, gad_steps=8)
    assert actual_ver.n_oracle_evals <= wc_gad
    assert wc_gad > v_gad.worst_case_gad_calls(4, gad_steps=8, need_r_sp=True, gad_finish_prfo_steps=0)


def test_verifier_pool_torch_free_and_worker_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Strictly torch-free import check in isolated subprocess
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import rxnrlvr.verifier as v; import rxnrlvr.verifier.pool as p; "
        "assert hasattr(v, 'init_verify_worker') and hasattr(p, 'worker_verify_single'); "
        "assert hasattr(v, 'worker_gad_single') and hasattr(v, 'worker_verify_double')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert verifier_pkg.init_verify_worker is pool_mod.init_verify_worker

    # 2. Functional test of init_verify_worker / worker_verify_single / worker_gad_single / worker_verify_double
    z, r, ts, p = _asymmetric_h_transfer()
    ora = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    v_ref = MatrixFreeSaddleVerifier(
        ora,
        n_lanczos=6,
        full_fd_hessian_max_atoms=10,
        hessian_mode="full_fd",
        irc_steps=20,
        require_stationary_grad=True,
        stationary_grad_rms_tol=3.0e-3,
        stationary_grad_max_tol=6.0e-3,
    )

    monkeypatch.setattr(pool_mod, "build_oracle", lambda name, **kw: ora)
    pool_mod.init_verify_worker("mock", {}, v_ref.to_worker_kwargs())
    assert os.environ["OMP_NUM_THREADS"] == "1"
    wv = pool_mod.get_worker_verifier()
    assert wv is not None and wv.to_worker_kwargs() == v_ref.to_worker_kwargs()

    ver_se = pool_mod.worker_verify_single((z, ts, r, 0.0, 1, None, None, None))
    assert ver_se.status == "verified_one_R"

    x_ref, ver_gad = pool_mod.worker_gad_single((z, ts + 0.02, r, 0.0, 1, None, None, None, 10))
    assert x_ref.shape == ts.shape and ver_gad.status == "verified_one_R"

    ver_de = pool_mod.worker_verify_double((z, ts, r, p, 0.0, 1, None, None))
    assert ver_de.status == "verified_double"

    # 3. OracleBudgetExceededError translates cleanly to budget_exhausted_result
    class _BudgetOracle(HarmonicSaddleMockOracle):
        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            raise OracleBudgetExceededError("exhausted")

    monkeypatch.setattr(pool_mod, "build_oracle", lambda name, **kw: _BudgetOracle(r, ts, p))
    pool_mod.init_verify_worker("mock", {}, v_ref.to_worker_kwargs())
    assert pool_mod.worker_verify_single((z, ts, r, 0.0, 1, None, None, None)).status == "budget_exhausted"
    _, vg_bud = pool_mod.worker_gad_single((z, ts, r, 0.0, 1, None, None, None, 4))
    assert vg_bud.status == "budget_exhausted"
    assert pool_mod.worker_verify_double((z, ts, r, p, 0.0, 1, None, None)).status == "budget_exhausted"


# ---------------------------------------------------------------------------
# 7. QCT Critical #6: single-source atomic_masses_au & internal_mw_basis
# ---------------------------------------------------------------------------
def test_qct_uses_geometry_masses_and_internal_mw_basis() -> None:
    assert qct_dyn.atomic_masses_au is geom_mod.atomic_masses_au
    # Unlisted/heavy element fallback uses 2*Z (not Carbon 12.0!)
    z_unlisted = np.array([22, 79, 99], dtype=np.int32)
    np.testing.assert_allclose(qct_dyn.atomic_masses_au(z_unlisted), geom_mod.atomic_masses_au(z_unlisted))
    assert qct_dyn.atomic_masses_au(np.array([99], dtype=np.int32))[0] == pytest.approx(
        198.0 * geom_mod.AMU_TO_ELECTRON_MASS
    )

    z, _, ts, _ = _asymmetric_h_transfer()
    masses = atomic_masses_au(z)
    q_wrap = project_tr_rot_basis(ts * BOHR_PER_ANGSTROM, masses)
    q_ref = internal_mw_basis(ts * BOHR_PER_ANGSTROM, masses)
    np.testing.assert_allclose(q_wrap, q_ref, atol=1.0e-15)


# ---------------------------------------------------------------------------
# 8. relax_minimum_lbfgs NaN-gradient guard & tightened uphill step check
# ---------------------------------------------------------------------------
def test_relax_minimum_lbfgs_nan_gradient_and_uphill_guards() -> None:
    z = np.array([1, 1], dtype=np.int32)
    x0 = np.array([[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]], dtype=np.float64)
    r_eq = 0.74

    class _NaNOnFirstStepOracle:
        """Quadratic well around r_eq, but returns NaN gradient on the first trial step."""

        def __init__(self) -> None:
            self.n_calls = 0

        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = want_forces
            self.n_calls += 1
            d = float(mol.coords_ang[1, 0] - mol.coords_ang[0, 0])
            e = 0.5 * 0.4 * (d - r_eq) ** 2
            f = np.zeros((2, 3), dtype=np.float64)
            grad_x = 0.4 * (d - r_eq) / BOHR_PER_ANGSTROM
            f[0, 0] = grad_x
            f[1, 0] = -grad_x
            if self.n_calls == 2:
                # First trial step has lower energy but NaN force -> MUST be rejected!
                f[1, 0] = float("nan")
            return e, f, True, 0.0

    mol_out, e_out, g_out, calls = relax_minimum_lbfgs(
        _NaNOnFirstStepOracle(),  # type: ignore[arg-type]
        MoleculeInput(z, x0, charge=0.0, uhf=0),
        max_steps=20,
        grad_rms_tol=1.0e-3,
    )
    assert calls >= 3
    assert np.all(np.isfinite(mol_out.coords_ang))
    assert np.isfinite(e_out) and np.isfinite(g_out)
    assert g_out < 1.0e-3
    assert abs(float(mol_out.coords_ang[1, 0] - mol_out.coords_ang[0, 0]) - r_eq) < 1.0e-2

    # Uphill step of +1e-4 Eh (previously accepted under +2e-4) must now be rejected
    class _AlwaysUphillOracle:
        def __init__(self) -> None:
            self.n_calls = 0

        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = (mol, want_forces)
            self.n_calls += 1
            f = np.array([[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]], dtype=np.float64)
            e = 0.0 if self.n_calls == 1 else 1.0e-4
            return e, f, True, 0.0

    mol_up, e_up, _, _ = relax_minimum_lbfgs(
        _AlwaysUphillOracle(),  # type: ignore[arg-type]
        MoleculeInput(z, x0, charge=0.0, uhf=0),
        max_steps=5,
    )
    np.testing.assert_allclose(mol_up.coords_ang, x0, atol=1.0e-15)
    assert e_up == 0.0


# ---------------------------------------------------------------------------
# 9. QCT graph worker: trajectory stuck at TS past step 120 -> "timeout"
# ---------------------------------------------------------------------------
def test_qct_graph_worker_stuck_at_ts_classifies_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    z, r, ts, _ = _asymmetric_h_transfer()
    r_key, _ = canonical_graph_key(z, covalent_adjacency(z, r), charge=0.0, uhf=1)

    class _ZeroForceOracle:
        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = want_forces
            return -10.0, np.zeros((mol.n_atoms, 3), dtype=np.float64), True, 0.75

    monkeypatch.setattr(qct_dyn, "_QCT_ORACLE", _ZeroForceOracle())
    pos0_b = ts * BOHR_PER_ANGSTROM
    vel0_au = np.zeros_like(pos0_b)
    # Run 150 steps (> 120) stuck at exact TS geometry -> MUST be "timeout", NOT a product!
    res = qct_dyn._run_qct_graph_worker_task((0, z, 0.0, 1, pos0_b, vel0_au, r_key, 0.5, 150, 24))
    assert res.outcome == "timeout"
    assert res.steps_taken == 150
    assert res.scf_failed is False

    # Sanity check: trajectory starting in reactant graph classifies as "reactant"
    res_r = qct_dyn._run_qct_graph_worker_task((1, z, 0.0, 1, r * BOHR_PER_ANGSTROM, vel0_au, r_key, 0.5, 100, 24))
    assert res_r.outcome == "reactant"


# ---------------------------------------------------------------------------
# 10. prfo_optimize_saddle: diatomic support & ts_nu2_min_cm1 threshold
# ---------------------------------------------------------------------------
def test_prfo_optimize_saddle_diatomic_and_ts_nu2_min_cm1() -> None:
    # 10a. Diatomic (N=2 -> d_int=1 -> len(freqs_cm1) == 1) with inverted harmonic barrier
    z2 = np.array([1, 1], dtype=np.int32)
    r_ts_bohr = 2.0 * BOHR_PER_ANGSTROM
    k_neg = -0.05  # Eh / bohr^2 -> strongly imaginary stretch (~ -1400 cm^-1)

    class _DiatomicBarrierOracle:
        def _eval(self, mol: MoleculeInput):
            c_b = mol.coords_ang * BOHR_PER_ANGSTROM
            vec = c_b[1] - c_b[0]
            dist = float(np.linalg.norm(vec))
            u = vec / max(dist, 1.0e-12)
            dr = dist - r_ts_bohr
            e = 0.05 + 0.5 * k_neg * dr * dr
            # F = -dE/dr * dr/dx = -(k_neg * dr) * (+u on atom 1, -u on atom 0)
            f = np.zeros((2, 3), dtype=np.float64)
            f[1] = -k_neg * dr * u
            f[0] = k_neg * dr * u
            return e, f

        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = want_forces
            e, f = self._eval(mol)
            return e, f, True, 0.0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            _ = want_forces
            es, fs = [], []
            for m in molecules:
                e, f = self._eval(m)
                es.append(e)
                fs.append(f)
            return OracleBatchResult(
                energies_eh=np.asarray(es, dtype=np.float64),
                forces_eh_bohr=fs,
                converged=np.ones(len(molecules), dtype=bool),
                s2_expectation=np.zeros(len(molecules), dtype=np.float64),
                calls_consumed=len(molecules),
            )

    mol_d_init = MoleculeInput(
        z2, np.array([[0.0, 0.0, 0.0], [2.05, 0.0, 0.0]], dtype=np.float64), charge=0.0, uhf=0
    )
    pr_d = prfo_optimize_saddle(
        _DiatomicBarrierOracle(),  # type: ignore[arg-type]
        mol_d_init,
        max_steps=20,
        grad_rms_tol=5.0e-4,
        grad_max_tol=1.5e-3,
    )
    assert pr_d.converged is True
    assert len(pr_d.freqs_cm1) == 1
    assert pr_d.nu1_cm1 < -500.0
    assert math.isinf(pr_d.nu2_cm1) and pr_d.nu2_cm1 > 0.0
    assert pr_d.n_imag == 1
    assert pr_d.is_index1_saddle is True

    # 10b. Polyatomic with soft second imaginary mode nu2 = -12 cm^-1:
    # Default ts_nu2_min_cm1=-20.0 accepts it; strict ts_nu2_min_cm1=0.0 rejects it!
    z3 = np.array([6, 8, 1], dtype=np.int32)
    x3 = np.array([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.5, 1.1, 0.0]], dtype=np.float64)
    masses3 = atomic_masses_au(z3)
    sqrt_m3 = np.repeat(np.sqrt(masses3), 3)
    q3 = internal_mw_basis(x3 * BOHR_PER_ANGSTROM, masses3)
    assert q3.shape == (9, 3)

    # Construct exact quadratic potential at x3 with freqs (-600, -12, +400) cm^-1
    target_freqs = np.array([-600.0, -12.0, 400.0], dtype=np.float64)
    evals_au = np.sign(target_freqs) * (np.abs(target_freqs) / geom_mod.AU_TO_CM1) ** 2
    h_mw_true = q3 @ np.diag(evals_au) @ q3.T
    h_cart_true = h_mw_true * np.outer(sqrt_m3, sqrt_m3)
    x3_b = x3 * BOHR_PER_ANGSTROM

    class _QuadraticPolyOracle:
        def _eval(self, mol: MoleculeInput):
            dx = (mol.coords_ang * BOHR_PER_ANGSTROM - x3_b).ravel()
            e = 0.05 + 0.5 * float(dx @ h_cart_true @ dx)
            f = -(h_cart_true @ dx).reshape(3, 3)
            return e, f

        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = want_forces
            e, f = self._eval(mol)
            return e, f, True, 0.75

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            _ = want_forces
            es, fs = [], []
            for m in molecules:
                e, f = self._eval(m)
                es.append(e)
                fs.append(f)
            return OracleBatchResult(
                energies_eh=np.asarray(es, dtype=np.float64),
                forces_eh_bohr=fs,
                converged=np.ones(len(molecules), dtype=bool),
                s2_expectation=np.full(len(molecules), 0.75, dtype=np.float64),
                calls_consumed=len(molecules),
            )

    mol3 = MoleculeInput(z3, x3, charge=0.0, uhf=1)
    pr_default = prfo_optimize_saddle(_QuadraticPolyOracle(), mol3, max_steps=5)  # type: ignore[arg-type]
    assert pr_default.converged is True
    assert pr_default.nu1_cm1 == pytest.approx(-600.0, abs=1.0)
    assert pr_default.nu2_cm1 == pytest.approx(-12.0, abs=0.5)
    assert pr_default.n_imag == 1
    assert pr_default.is_index1_saddle is True

    pr_strict = prfo_optimize_saddle(
        _QuadraticPolyOracle(), mol3, max_steps=5, ts_nu2_min_cm1=0.0  # type: ignore[arg-type]
    )
    assert pr_strict.converged is True
    assert pr_strict.n_imag == 2
    assert pr_strict.is_index1_saddle is False
    assert "curvature_unconfirmed" in asdict(pr_strict)
    assert pr_strict.curvature_unconfirmed is False


# ---------------------------------------------------------------------------
# 11. Phase 2 regressions: bar_rev gate, high_f1 removal, NaN spin, pool calls,
#     FD NaN guards, QCT unperturbed ts_key & explicit charge/uhf
# ---------------------------------------------------------------------------
def test_phase2_verifier_bar_rev_high_f1_nan_spin_and_early_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    from rxnrlvr.verifier.saddle import (
        budget_exhausted_result,
        exact_numerical_hessian_modes,
        shape_single_ended_group_rewards,
    )

    z, r, ts, p = _asymmetric_h_transfer()
    mol_r = MoleculeInput(z, r, charge=0.0, uhf=1)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=1)
    mol_p = MoleculeInput(z, p, charge=0.0, uhf=1)
    cfg = RewardConfig()
    base = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)

    # 11a. Negative bar_rev (E_TS < E_P) and NaN bar_rev MUST NEVER pass as verified_one_R
    v_full = MatrixFreeSaddleVerifier(base, reward_cfg=cfg, use_exact_hessian=True, check_irc=True, irc_steps=20)
    monkeypatch.setattr(
        "rxnrlvr.verifier.saddle.damped_irc_single_ended",
        lambda *_a, **_kw: {
            "irc_label": "one_R",
            "irc_connected": True,
            "irc_score": 1.0,
            "channel_key": "chan_fake",
            "channel_display": "fake",
            "x_p_irc": p.copy(),
            "b_p_irc": None,
            "e_p_eh": 0.25,  # > e_ts (~0.04) => bar_rev < 0
            "n_evals": 4,
        },
    )
    r_neg_rev = v_full.verify_single_ended(mol_ts, mol_r, e_r_eh=0.0)
    assert r_neg_rev.barrier_rev_kcal < 0.0
    assert r_neg_rev.status != "verified_one_R" and r_neg_rev.reward <= 0.0
    assert r_neg_rev.hessian_method == "fd_central" and r_neg_rev.curvature_confirmed is True

    monkeypatch.setattr(
        "rxnrlvr.verifier.saddle.damped_irc_single_ended",
        lambda *_a, **_kw: {
            "irc_label": "one_R",
            "irc_connected": True,
            "irc_score": 1.0,
            "channel_key": "chan_fake",
            "channel_display": "fake",
            "x_p_irc": p.copy(),
            "b_p_irc": None,
            "e_p_eh": float("nan"),
            "n_evals": 4,
        },
    )
    r_nan_rev = v_full.verify_single_ended(mol_ts, mol_r, e_r_eh=0.0)
    assert r_nan_rev.status == "scf_fail" and r_nan_rev.converged is False and r_nan_rev.reward <= 0.0
    monkeypatch.undo()

    # 11b. damped_irc_double_ended rejects both_R conformer saddles even when F1(A_R, A_P) >= 0.90
    # Linear 12-carbon chain (11 bonds) where P breaks only 1 terminal bond -> F1(A_R, A_P) = 20/21 = 0.952 >= 0.90
    z12 = np.full(12, 6, dtype=np.int32)
    x_r12 = np.column_stack([np.arange(12, dtype=np.float64) * 1.45, np.zeros(12), np.zeros(12)])
    x_p12 = x_r12.copy()
    x_p12[-1, 0] += 2.5  # break terminal bond -> 10 bonds vs 11 bonds, F1 = 20/21 >= 0.90
    # Two distinct conformers of R (same topology adj_R, dist_br > 0.08 A)
    x_r12_b = x_r12.copy()
    x_r12_b[:, 1] = np.sin(np.arange(12, dtype=np.float64) * 0.4) * 0.25
    monkeypatch.setattr(
        "rxnrlvr.verifier.saddle._run_bidirectional_descent",
        lambda *_a, **_kw: (x_r12.copy(), x_r12_b.copy(), 0.0, 0.0, 4, False, False),
    )
    conn_both_r, _, _ = damped_irc_double_ended(
        base,
        MoleculeInput(z12, x_r12, charge=0.0, uhf=0),
        np.ones((12, 3), dtype=np.float64),
        MoleculeInput(z12, x_r12, charge=0.0, uhf=0),
        MoleculeInput(z12, x_p12, charge=0.0, uhf=0),
        n_steps=4,
    )
    assert conn_both_r is False
    monkeypatch.undo()

    # 11c. spin_contamination is NaN on budget_exhausted / clash / scf_fail, while budget_exhausted keeps 0.0 reward
    v_bud = budget_exhausted_result(n_oracle_evals=5)
    assert np.isnan(v_bud.spin_contamination)
    sh_bud = shape_single_ended_group_rewards([v_bud], reward_cfg=cfg)
    assert float(sh_bud[0]) == 0.0

    v_clash = v_full._clash_result(0.2)
    assert np.isnan(v_clash.spin_contamination)
    v_scf = v_full._scf_fail_result(1.0, 1)
    assert np.isnan(v_scf.spin_contamination)

    # 11d. s2_valid=False exits immediately after SP (never wastes 6N Hessian + IRC calls!)
    class _NaNS2CountOracle(HarmonicSaddleMockOracle):
        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            return replace(res, s2_expectation=np.full_like(res.s2_expectation, np.nan))

    ora_s2 = _NaNS2CountOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    r_s2 = MatrixFreeSaddleVerifier(ora_s2, reward_cfg=cfg, use_exact_hessian=True, check_irc=True).verify_single_ended(
        mol_ts, mol_r
    )
    assert r_s2.status == "scf_fail" and r_s2.n_oracle_evals == 2 and ora_s2.total_calls == 2

    # 11e. Truncated Lanczos sets curvature_confirmed=False
    r_trunc = MatrixFreeSaddleVerifier(base, reward_cfg=cfg, use_exact_hessian=False, n_lanczos=2, check_irc=False).verify_single_ended(
        mol_ts, mol_r, e_r_eh=0.0
    )
    assert r_trunc.hessian_method == "lanczos" and r_trunc.curvature_confirmed is False

    # 11f. NaN forces with converged=True fail cleanly (no LinAlgError) in FD HVP & exact Hessian
    class _NaNForceOracle(HarmonicSaddleMockOracle):
        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            if want_forces and res.forces_eh_bohr is not None:
                bad_f = [np.full_like(f, np.nan) for f in res.forces_eh_bohr]
                return replace(res, forces_eh_bohr=bad_f)
            return res

    ora_nanf = _NaNForceOracle(r, ts, p)
    _, _, ok_l, _ = matrix_free_lowest_modes(ora_nanf, mol_ts, n_lanczos=3)
    assert ok_l is False
    _, _, ok_h, _ = exact_numerical_hessian_modes(ora_nanf, mol_ts)
    assert ok_h is False
    _, _, _, _, ok_qct_h, _ = qct_dyn.compute_exact_hessian_mw(ora_nanf, mol_ts)
    assert ok_qct_h is False


def test_phase2_pool_budget_delta_and_qct_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    z, r, ts, p = _asymmetric_h_transfer()

    # 12a. verifier/pool.py preserves exact consumed oracle calls on mid-run OracleBudgetExceededError
    #      AND closes prior oracle on re-init AND validates payload length
    closed_flags: list[bool] = []

    class _MidBudgetOracle(HarmonicSaddleMockOracle):
        def __init__(self, cap: int) -> None:
            super().__init__(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
            self._cap = cap

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            if self.total_calls + len(molecules) > self._cap:
                raise OracleBudgetExceededError("mid-run budget cap")
            return super().evaluate_batch(molecules, want_forces=want_forces)

        def close(self) -> None:
            closed_flags.append(True)

    monkeypatch.setattr(pool_mod, "build_oracle", lambda _name, **kw: _MidBudgetOracle(cap=kw.get("cap", 4)))
    pool_mod.init_verify_worker("mock", {"cap": 4}, {"use_exact_hessian": True, "check_irc": True})
    ver_mid = pool_mod.worker_verify_single((z, ts, r, 0.0, 1, None, None, None))
    assert ver_mid.status == "budget_exhausted"
    assert ver_mid.n_oracle_evals == 2  # SP batch of [mol_ts, mol_r] succeeded before Hessian hit cap=4!

    # Re-init closes prior worker oracle
    pool_mod.init_verify_worker("mock", {"cap": 4}, {"use_exact_hessian": True, "check_irc": True})
    assert len(closed_flags) >= 1

    # Payload length validation rejects wrong tuple size
    with pytest.raises(ValueError, match="expects 8 or 9"):
        pool_mod.worker_verify_single((z, ts, r, 0.0, 1, None, None, None, 10, None))
    with pytest.raises(ValueError, match="expects 9 or 10"):
        pool_mod.worker_gad_single((z, ts, r, 0.0, 1, None, None, None))

    # 12b. QCT: run_nve_qct_graph_ensemble requires explicit charge & uhf (no defaults)
    sig_g = inspect.signature(qct_dyn.run_nve_qct_graph_ensemble)
    assert sig_g.parameters["charge"].default is inspect.Parameter.empty
    assert sig_g.parameters["uhf"].default is inspect.Parameter.empty

    # 12c. QCT graph classifier uses unperturbed ts_coords_ang so ZPE product-side start is NOT "timeout"
    r_key, _ = canonical_graph_key(z, covalent_adjacency(z, r), charge=0.0, uhf=1)

    class _ZeroForcePOracle:
        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = want_forces
            return -10.0, np.zeros((mol.n_atoms, 3), dtype=np.float64), True, 0.75

    monkeypatch.setattr(qct_dyn, "_QCT_ORACLE", _ZeroForcePOracle())
    # pos0_b starts at product p (simulating ZPE kick across cutoff), while true unperturbed TS is ts
    res_p = qct_dyn._run_qct_graph_worker_task(
        (0, z, 0.0, 1, p * BOHR_PER_ANGSTROM, np.zeros_like(p), r_key, 0.5, 60, 12, ts)
    )
    assert res_p.outcome != "timeout" and res_p.outcome != "reactant"

    # 12d. QCT worker catches OracleBudgetExceededError cleanly
    class _BudgetQCTOracle:
        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = (mol, want_forces)
            raise OracleBudgetExceededError("qct budget cap")

    res_qct_bud = qct_dyn.run_single_nve_trajectory(
        _BudgetQCTOracle(),  # type: ignore[arg-type]
        z,
        0.0,
        1,
        ts * BOHR_PER_ANGSTROM,
        np.zeros_like(ts),
        lambda _x: None,
    )
    assert res_qct_bud.outcome == "budget_exhausted" and res_qct_bud.scf_failed is True

    # 12e. sample_zpe_thermal_phase_space rejects empty modes or real mode at index 0
    masses = atomic_masses_au(z)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="non-empty"):
        qct_dyn.sample_zpe_thermal_phase_space(
            ts * BOHR_PER_ANGSTROM, masses, np.zeros(0), np.zeros((12, 0)), np.zeros(0), 1.0, rng=rng
        )
    with pytest.raises(ValueError, match="imaginary"):
        qct_dyn.sample_zpe_thermal_phase_space(
            ts * BOHR_PER_ANGSTROM, masses, np.array([0.01]), np.ones((12, 1)), np.array([100.0]), 1.0, rng=rng
        )

    # 12f. _bond_rule_classifier supports <=, >= and rejects unknown operator
    assert qct_dyn._bond_rule_classifier(p, [{"label": "ok", "conditions": [{"i": 1, "j": 2, "op": "<=", "ang": 2.0}]}]) == "ok"
    with pytest.raises(ValueError, match="Unsupported bond-rule operator"):
        qct_dyn._bond_rule_classifier(p, [{"label": "bad", "conditions": [{"i": 1, "j": 2, "op": "==", "ang": 2.0}]}])

    # 12g. exact_binomial_pvalue lgamma fallback handles N >= 1200 without float64 underflow
    p_big = qct_dyn._exact_binomial_pvalue_lgamma(600, 1200, 0.5)
    assert np.isfinite(p_big) and abs(p_big - 1.0) < 1.0e-6
    p_skew = qct_dyn._exact_binomial_pvalue_lgamma(650, 1200, 0.5)
    assert np.isfinite(p_skew) and 0.0 < p_skew < 0.01

    # 12h. prfo_optimize_saddle: step-1 backtrack abort keeps steps_done=0 (no redundant final Hessian)
    #      and spin collapse (<S^2> < exact_s2) records positive abs spin contamination
    class _FailStep1Oracle:
        def __init__(self) -> None:
            self.n_batch = 0
            self.n_one = 0

        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = (mol, want_forces)
            self.n_one += 1
            if self.n_one == 1:
                # Non-zero gradient at init, spin collapse s2=0.50 < exact_s2=0.75
                f0 = np.full((len(z), 3), 0.02, dtype=np.float64)
                return -10.0, f0, True, 0.50
            return float("nan"), None, False, float("nan")

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            self.n_batch += 1
            return HarmonicSaddleMockOracle(r, ts, p).evaluate_batch(molecules, want_forces=want_forces)

    ora_f1 = _FailStep1Oracle()
    pr_f1 = prfo_optimize_saddle(
        ora_f1,  # type: ignore[arg-type]
        MoleculeInput(z, ts, charge=0.0, uhf=1),
        max_steps=5,
        final_hessian_on_fail=True,
    )
    assert pr_f1.steps_done == 0
    assert ora_f1.n_batch == 1  # only initial Hessian, NO redundant final Hessian!
    assert pr_f1.spin_contamination == pytest.approx(0.25, abs=1.0e-9)
