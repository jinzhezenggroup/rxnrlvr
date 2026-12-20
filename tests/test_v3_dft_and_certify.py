"""Unit tests for Issue #10 (Gate V3-G0): dual DFT engines, tblite <S^2>, and certify.py hardening.

Strictly torch-free at top level so these tests execute inside both minimal QC
environments (``xtbflow-qc`` / ``rxnrlvr-gqc``) and the full dev suite.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.crn import certify as certify_mod
from rxnrlvr.crn.certify import (
    ElementaryStep,
    assert_single_engine_no_cross_fallback,
    certify_step_full_dft,
    compute_hessian_mw_for_oracle,
    diagonalize_cartesian_hessian_mw,
    warm_started_lanczos_mw,
)
from rxnrlvr.data import make_synthetic_dataset
from rxnrlvr.generativeqc_oracle import GenerativeQCOracle, resolve_gqc_spin_methods
from rxnrlvr.geometry import ANGSTROM_PER_BOHR, AU_TO_CM1, BOHR_PER_ANGSTROM
from rxnrlvr.oracles import (
    CapabilityRoutedOracle,
    HarmonicSaddleMockOracle,
    HessianResult,
    HVPResult,
    MoleculeInput,
    OracleBudgetExceededError,
    OracleDiskCache,
    PySCFDftOracle,
    TbliteGFN2Oracle,
    build_oracle,
    compute_s2_from_density_overlap,
    compute_tblite_s2,
)
from rxnrlvr.qct.dynamics import compute_exact_hessian_mw


def _make_synthetic_step(seed: int = 0) -> tuple[Any, HarmonicSaddleMockOracle, ElementaryStep]:
    rec = make_synthetic_dataset(1, seed=seed)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    step = ElementaryStep(
        step_id="syn_step",
        source_key="R",
        target_key="P",
        channel_key="ch",
        generation=1,
        ts_coords_ang=rec.ts_coords_ang + 0.02,
        r_coords_ang=rec.r_coords_ang,
        p_coords_ang=rec.p_coords_ang,
        ts_energy_eh=0.05,
        r_energy_eh=0.0,
        p_energy_eh=0.0,
        barrier_fwd_kcal=31.0,
        barrier_rev_kcal=31.0,
        nu1_cm1=-500.0,
        nu2_cm1=200.0,
        grad_rms_eh_bohr=1.0e-3,
        charge=0.0,
        uhf=0,
        atomic_numbers=rec.atomic_numbers,
    )
    return rec, oracle, step


def _random_spd_overlap(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a non-orthogonal SPD overlap matrix ``S`` and an ``S``-orthonormal basis ``U``."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    s_mat = a @ a.T + 0.5 * np.eye(n)
    evals, evecs = np.linalg.eigh(s_mat)
    s_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    u = s_inv_sqrt @ q  # satisfies U^T S U = I
    return s_mat, u


# ---------------------------------------------------------------------------
# 1. Real tblite <S^2> tests
# ---------------------------------------------------------------------------


def test_compute_s2_exact_on_nonorthogonal_basis() -> None:
    s_mat, u = _random_spd_overlap(6, seed=101)
    assert float(np.max(np.abs(u.T @ s_mat @ u - np.eye(6)))) < 1.0e-12

    # 1. Restricted closed-shell singlet (N_a = N_b = 2) -> <S^2> = 0
    c_cs = u[:, :2]
    p_cs = c_cs @ c_cs.T
    s2, na, nb = compute_s2_from_density_overlap(p_cs, p_cs, s_mat)
    assert abs(na - 2.0) < 1e-12 and abs(nb - 2.0) < 1e-12
    assert abs(s2 - 0.0) < 1e-12

    # 2. Spin-pure ROHF doublet (N_a = 3, N_b = 2) -> <S^2> = 0.75
    pa_d = u[:, :3] @ u[:, :3].T
    pb_d = u[:, :2] @ u[:, :2].T
    s2, na, nb = compute_s2_from_density_overlap(pa_d, pb_d, s_mat)
    assert abs(na - 3.0) < 1e-12 and abs(nb - 2.0) < 1e-12
    assert abs(s2 - 0.75) < 1e-12

    # 3. Spin-pure triplet (N_a = 4, N_b = 2) -> <S^2> = 2.0
    pa_t = u[:, :4] @ u[:, :4].T
    pb_t = u[:, :2] @ u[:, :2].T
    s2, na, nb = compute_s2_from_density_overlap(pa_t, pb_t, s_mat)
    assert abs(na - 4.0) < 1e-12 and abs(nb - 2.0) < 1e-12
    assert abs(s2 - 2.0) < 1e-12

    # 4. Spin-contaminated UHF doublet: rotate 1 beta orbital by theta into virtual orbital
    theta = 0.42
    c_b_rot = np.cos(theta) * u[:, 1] + np.sin(theta) * u[:, 4]
    pb_sc = np.outer(u[:, 0], u[:, 0]) + np.outer(c_b_rot, c_b_rot)
    s2, na, nb = compute_s2_from_density_overlap(pa_d, pb_sc, s_mat)
    expected = 0.75 + np.sin(theta) ** 2
    assert abs(na - 3.0) < 1e-12 and abs(nb - 2.0) < 1e-12
    assert abs(s2 - expected) < 1e-12

    # 5. Alpha <-> beta swap symmetry
    s2_swap, na_s, nb_s = compute_s2_from_density_overlap(pb_sc, pa_d, s_mat)
    assert abs(na_s - 2.0) < 1e-12 and abs(nb_s - 3.0) < 1e-12
    assert abs(s2_swap - expected) < 1e-12

    # 6. Broken-symmetry open-shell singlet (N_a = 1, N_b = 1, orthogonal) -> <S^2> = 1.0
    pa_bs = np.outer(u[:, 0], u[:, 0])
    pb_bs = np.outer(u[:, 1], u[:, 1])
    s2_bs, _, _ = compute_s2_from_density_overlap(pa_bs, pb_bs, s_mat)
    assert abs(s2_bs - 1.0) < 1e-12


def test_tblite_oracle_real_s2_and_missing_integrals_never_substitutes_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s_mat, u = _random_spd_overlap(5, seed=7)  # OH-like: O(4) + H(1) = 5 AOs
    theta = 0.5
    pa = u[:, :4] @ u[:, :4].T
    c_b_rot = np.cos(theta) * u[:, 2] + np.sin(theta) * u[:, 4]
    pb = u[:, :2] @ u[:, :2].T + np.outer(c_b_rot, c_b_rot)
    expected_s2 = 0.75 + np.sin(theta) ** 2

    recorded_sets: list[tuple[str, Any]] = []
    recorded_adds: list[tuple[str, Any]] = []
    mode = {"kind": "full"}

    class _FakeRes:
        def dict(self) -> dict[str, Any]:
            if mode["kind"] == "raise":
                raise RuntimeError("SCF did not converge")
            base: dict[str, Any] = {
                "energy": -4.5,
                "gradient": np.zeros((2, 3), dtype=np.float64),
                "charges": np.array([-0.2, 0.2], dtype=np.float64),
                "bond-orders": np.array([[0.0, 0.9], [0.9, 0.0]], dtype=np.float64),
            }
            if mode["kind"] == "full":
                base["density-matrix"] = np.stack([pa, pb], axis=0)
                base["overlap-matrix"] = s_mat
            elif mode["kind"] == "no_overlap":
                base["density-matrix"] = np.stack([pa, pb], axis=0)
            elif mode["kind"] == "no_spin_dm":
                base["density-matrix"] = pa + pb
                base["overlap-matrix"] = s_mat
            return base

    class _FakeCalc:
        def __init__(self, method: str, z: Any, pos: Any, charge: float, uhf: int) -> None:
            self.uhf = uhf

        def set(self, k: str, v: Any) -> None:
            recorded_sets.append((k, v))

        def add(self, k: str, v: Any) -> None:
            recorded_adds.append((k, v))

        def singlepoint(self) -> _FakeRes:
            return _FakeRes()

    tblite_pkg = types.ModuleType("tblite")
    tblite_iface = types.ModuleType("tblite.interface")
    tblite_iface.Calculator = _FakeCalc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tblite", tblite_pkg)
    monkeypatch.setitem(sys.modules, "tblite.interface", tblite_iface)

    mol_oh = MoleculeInput(
        np.array([8, 1], np.int32),
        np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]),
        charge=0.0,
        uhf=1,
    )
    ora = TbliteGFN2Oracle()
    res = ora.evaluate_batch([mol_oh], want_forces=True)
    assert ("save-integrals", 1) in recorded_sets
    assert ("spin-polarization", 1.0) in recorded_adds
    assert bool(res.converged[0]) is True
    assert abs(float(res.s2_expectation[0]) - expected_s2) < 1e-12
    assert res.exact_s2 is not None and abs(float(res.exact_s2[0]) - 0.75) < 1e-12
    assert res.spin_contamination is not None
    assert abs(float(res.spin_contamination[0]) - (expected_s2 - 0.75)) < 1e-12
    assert res.s2_warnings == [None]

    # Missing overlap-matrix: MUST warn and return NaN, NEVER mol.exact_s2 (0.75)
    mode["kind"] = "no_overlap"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_no_ov = ora.evaluate_batch([mol_oh], want_forces=False)
    assert np.isnan(res_no_ov.s2_expectation[0])
    assert any("overlap-matrix" in str(w.message) for w in caught)
    assert res_no_ov.s2_warnings is not None and res_no_ov.s2_warnings[0] is not None

    # strict_s2=True raises explicitly when overlap is missing
    ora_strict = TbliteGFN2Oracle(strict_s2=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="overlap-matrix"):
            ora_strict.evaluate_batch([mol_oh], want_forces=False)

    # Non-spin-resolved density matrix on open-shell -> None + warning
    s2_opt, warn = compute_tblite_s2({"density-matrix": pa + pb, "overlap-matrix": s_mat}, uhf=1)
    assert s2_opt is None and warn is not None
    # Closed-shell restricted -> 0.0
    s2_cs, warn_cs = compute_tblite_s2({"density-matrix": pa + pb}, uhf=0)
    assert s2_cs == 0.0 and warn_cs is None

    # SCF failure -> converged=False and NaN s2 (not exact_s2)
    mode["kind"] = "raise"
    res_fail = ora.evaluate_batch([mol_oh], want_forces=True)
    assert bool(res_fail.converged[0]) is False
    assert np.isnan(res_fail.s2_expectation[0])

    # Non-finite energy under strict_s2=True -> converged=False, NaN s2 (no spurious missing-integral error)
    mode["kind"] = "no_overlap"
    orig_dict = _FakeRes.dict

    def _nan_dict(self: Any) -> dict[str, Any]:
        out = orig_dict(self)
        out["energy"] = float("nan")
        return out

    monkeypatch.setattr(_FakeRes, "dict", _nan_dict)
    res_nan_e = ora_strict.evaluate_batch([mol_oh], want_forces=False)
    assert bool(res_nan_e.converged[0]) is False
    assert np.isnan(res_nan_e.s2_expectation[0])


# ---------------------------------------------------------------------------
# 2. certify.py hardening tests
# ---------------------------------------------------------------------------


def test_certify_baseline_passes_and_records_bidirectional_connectivity_and_grads() -> None:
    _, oracle, step = _make_synthetic_step(seed=0)
    cert = certify_step_full_dft(
        oracle, step, max_prfo_steps=20, irc_steps=20, verify_endpoint_hessians=True
    )
    assert cert.passed_full_certification is True
    assert cert.failure_reason is None
    assert cert.connectivity_method == "bidirectional_endpoint_connectivity"
    assert cert.bidirectional_endpoint_connectivity_label == "one_R"
    assert cert.bidirectional_endpoint_connectivity_connects_r is True
    assert cert.bidirectional_endpoint_connectivity_connects_p is True
    assert cert.irc_label == "one_R"
    assert cert.irc_connects_discovered_r is True
    assert cert.irc_connects_discovered_p is True
    assert np.isfinite(cert.r_grad_rms_meh) and cert.r_grad_rms_meh <= 1.5
    assert np.isfinite(cert.p_grad_rms_meh) and cert.p_grad_rms_meh <= 1.5
    assert cert.r_grad_converged is True
    assert cert.p_grad_converged is True
    assert cert.engine_track == "mock"
    assert cert.hessian_method_ts == "fd_central"


def test_certify_enforces_endpoint_gradient_and_product_connectivity_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec, oracle, step = _make_synthetic_step(seed=0)
    mol_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=0.0, uhf=0)
    mol_p = MoleculeInput(rec.atomic_numbers, rec.p_coords_ang, charge=0.0, uhf=0)

    # Case A: R endpoint gradient 2.0 mEh/bohr > 1.5 mEh/bohr
    # Default always_verify_endpoint_hessians=False skips wasted endpoint Hessians!
    monkeypatch.setattr(
        certify_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: ((mol_r, 0.0, 2.0e-3, 5), (mol_p, 0.0, 0.5e-3, 5)),
    )
    c_r_skip = certify_step_full_dft(oracle, step, max_prfo_steps=20, verify_endpoint_hessians=True)
    assert c_r_skip.passed_full_certification is False
    assert c_r_skip.r_min_nu1_cm1 is None and c_r_skip.p_min_nu1_cm1 is None
    assert c_r_skip.hessian_method_r == "" and c_r_skip.hessian_method_p == ""
    assert c_r_skip.dft_calls_irc_minima == 10  # only the 5+5 connectivity calls; 0 endpoint Hessian calls
    assert c_r_skip.failure_reason == "endpoint_r_grad_unconverged"

    # With always_verify_endpoint_hessians=True, minima pass Hessian yet gradient gate still rejects
    c_r = certify_step_full_dft(
        oracle,
        step,
        max_prfo_steps=20,
        verify_endpoint_hessians=True,
        always_verify_endpoint_hessians=True,
    )
    assert c_r.passed_full_certification is False
    assert c_r.r_is_minimum is True and c_r.p_is_minimum is True
    assert c_r.irc_connects_discovered_p is True
    assert c_r.r_grad_rms_meh == pytest.approx(2.0)
    assert c_r.p_grad_rms_meh == pytest.approx(0.5)
    assert c_r.r_grad_converged is False and c_r.p_grad_converged is True
    assert c_r.failure_reason == "endpoint_r_grad_unconverged"

    # Case B: swapped branches (b is R, a is P) with P gradient 2.2 mEh/bohr > 1.5
    monkeypatch.setattr(
        certify_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: ((mol_p, 0.0, 2.2e-3, 4), (mol_r, 0.0, 0.4e-3, 4)),
    )
    c_p = certify_step_full_dft(oracle, step, max_prfo_steps=20, verify_endpoint_hessians=True)
    assert c_p.passed_full_certification is False
    assert c_p.r_grad_rms_meh == pytest.approx(0.4)
    assert c_p.p_grad_rms_meh == pytest.approx(2.2)
    assert c_p.r_grad_converged is True and c_p.p_grad_converged is False
    assert c_p.failure_reason == "endpoint_p_grad_unconverged"

    # Case C: wrong expected product topology -> irc_connects_discovered_p is False -> MUST FAIL
    monkeypatch.setattr(
        certify_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: ((mol_r, 0.0, 0.4e-3, 4), (mol_p, 0.0, 0.4e-3, 4)),
    )
    # Dissociate expected product so its canonical graph key differs from converged mol_p
    bad_p_step = replace(step, p_coords_ang=rec.p_coords_ang * 5.0)
    c_bad_p = certify_step_full_dft(oracle, bad_p_step, max_prfo_steps=20, verify_endpoint_hessians=True)
    assert c_bad_p.irc_label == "one_R"
    assert c_bad_p.irc_connects_discovered_r is True
    assert c_bad_p.irc_connects_discovered_p is False
    assert c_bad_p.r_grad_converged is True and c_bad_p.p_grad_converged is True
    assert c_bad_p.r_min_nu1_cm1 is None and c_bad_p.p_min_nu1_cm1 is None  # skipped wasted Hessians
    assert c_bad_p.passed_full_certification is False
    assert c_bad_p.failure_reason == "product_mismatch"

    # Case D: non-converged PRFO (even with is_index1_saddle=True) -> MUST FAIL
    from rxnrlvr.qct.dynamics import PRFOResult

    fake_prfo = PRFOResult(
        converged=False,
        is_index1_saddle=True,
        coords_ang=rec.ts_coords_ang,
        energy_eh=0.05,
        grad_rms_eh_bohr=1.3e-3,
        grad_max_eh_bohr=3.5e-3,
        nu1_cm1=-500.0,
        nu2_cm1=200.0,
        n_imag=1,
        freqs_cm1=np.array([-500.0, 200.0]),
        evals_int=np.array([-1e-5, 1e-6]),
        evecs_mw=np.eye(3 * len(rec.atomic_numbers))[:, :2],
        steps_done=35,
        oracle_calls=50,
        spin_contamination=0.0,
    )
    monkeypatch.setattr(certify_mod, "prfo_optimize_saddle", lambda *a, **kw: fake_prfo)
    c_nc = certify_step_full_dft(oracle, step)
    assert c_nc.passed_full_certification is False
    assert c_nc.ts_is_index1 is True and c_nc.optts_converged is False
    assert c_nc.irc_label == "not_run_non_converged"
    assert c_nc.failure_reason == "optts_non_converged"


def test_certify_pluggable_analytic_hessian_lanczos_and_budget() -> None:
    rec, base_oracle, step = _make_synthetic_step(seed=0)
    mol_ts = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)

    def _exact_cart_hess(mol: MoleculeInput, eps: float = 1.0e-4) -> np.ndarray:
        n = mol.n_atoms
        h = np.zeros((3 * n, 3 * n), dtype=np.float64)
        for ia in range(n):
            for ic in range(3):
                rp = mol.coords_ang.copy()
                rm = mol.coords_ang.copy()
                rp[ia, ic] += eps * ANGSTROM_PER_BOHR
                rm[ia, ic] -= eps * ANGSTROM_PER_BOHR
                _, fp, _, _ = base_oracle.evaluate_one(MoleculeInput(mol.atomic_numbers, rp, mol.charge, mol.uhf))
                _, fm, _, _ = base_oracle.evaluate_one(MoleculeInput(mol.atomic_numbers, rm, mol.charge, mol.uhf))
                assert fp is not None and fm is not None
                h[:, 3 * ia + ic] = -(fp.ravel() - fm.ravel()) / (2.0 * eps)
        return 0.5 * (h + h.T)

    class _AnalyticMockOracle(HarmonicSaddleMockOracle):
        engine_track = "gpu4pyscf"

        def __init__(self, max_calls: int | None = None) -> None:
            super().__init__(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
            self.capabilities = replace(
                super().capabilities,
                supports_analytic_hessian=True,
                supports_analytic_hvp=True,
                is_non_circular_auditor=True,
                engine_track="gpu4pyscf",
            )
            self.n_hessian_calls = 0
            self.n_hvp_calls = 0
            self.hessian_gpu_sec = 0.0
            self.max_calls = max_calls

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True):
            if self.max_calls is not None and self.total_calls + len(molecules) > self.max_calls:
                raise OracleBudgetExceededError("mock cap reached")
            return super().evaluate_batch(molecules, want_forces=want_forces)

        def compute_hessian_cart(self, mol: MoleculeInput) -> HessianResult:
            if self.max_calls is not None and self.total_calls + 1 > self.max_calls:
                raise OracleBudgetExceededError("mock hess cap reached")
            self.total_calls += 1
            self.n_hessian_calls += 1
            self.hessian_gpu_sec += 0.25
            return HessianResult(
                hessian_cart_eh_bohr2=_exact_cart_hess(mol),
                converged=True,
                method="analytic_mock",
                calls_consumed=1,
                hessian_calls_consumed=1,
                gpu_sec=0.25,
            )

        def compute_hvp_cart(self, mol: MoleculeInput, direction_bohr: np.ndarray) -> HVPResult:
            self.total_calls += 1
            self.n_hvp_calls += 1
            h = _exact_cart_hess(mol)
            return HVPResult(
                hvp_cart_eh_bohr2=(h @ direction_bohr.ravel()).reshape(mol.n_atoms, 3),
                converged=True,
                method="analytic_hvp_mock",
                calls_consumed=1,
                hvp_calls_consumed=1,
            )

        def get_accounting(self) -> dict[str, Any]:
            return {
                "total_calls": self.total_calls,
                "n_hessian_calls": self.n_hessian_calls,
                "n_hvp_calls": self.n_hvp_calls,
                "hessian_gpu_sec": self.hessian_gpu_sec,
                "hvp_gpu_sec": 0.0,
                "n_cache_hits": 0,
            }

    an_ora = _AnalyticMockOracle()
    cert = certify_step_full_dft(
        an_ora,
        step,
        max_prfo_steps=20,
        connectivity_steps=20,
        hessian_method="analytic",
        expected_track="gpu4pyscf",
    )
    assert cert.passed_full_certification is True
    assert cert.engine_track == "gpu4pyscf"
    assert cert.hessian_method_ts == "analytic_mock"
    assert cert.hessian_calls >= 3  # TS initial + TS final + R + P
    assert cert.hessian_gpu_sec == pytest.approx(0.25 * cert.hessian_calls)

    # Track mismatch raises ValueError
    with pytest.raises(ValueError, match="track mismatch"):
        assert_single_engine_no_cross_fallback(an_ora, expected_track="generativeqc")

    # Analytic Hessian fails closed when oracle lacks compute_hessian_cart (no silent FD fallback!)
    _, _, _, _, ok_h, calls_h, m_h, err_h = compute_hessian_mw_for_oracle(
        base_oracle, mol_ts, hessian_method="analytic"
    )
    assert ok_h is False and calls_h == 0 and m_h == "analytic_unavailable" and err_h is not None

    # Warm-started Lanczos matches full FD Hessian (< 1 cm^-1) with both FD HVP and analytic HVP
    _, _, evecs_fd, freqs_fd, ok_fd, _ = compute_exact_hessian_mw(base_oracle, mol_ts, eps_bohr=1e-4)
    assert ok_fd
    _, _, freqs_l_fd, ok_l1, _, m_l1 = warm_started_lanczos_mw(
        base_oracle, mol_ts, seed_vecs_mw=evecs_fd[:, :2], n_lanczos=6, delta_bohr=1e-4
    )
    assert ok_l1 and m_l1 == "lanczos_fd_hvp"
    assert abs(freqs_l_fd[0] - freqs_fd[0]) < 1.0
    assert abs(freqs_l_fd[1] - freqs_fd[1]) < 1.0

    _, _, freqs_l_an, ok_l2, _, m_l2 = warm_started_lanczos_mw(
        an_ora, mol_ts, seed_vecs_mw=evecs_fd[:, :2], n_lanczos=6, use_analytic_hvp=True
    )
    assert ok_l2 and m_l2 == "lanczos_analytic_hvp"
    assert abs(freqs_l_an[0] - freqs_fd[0]) < 1.0

    # Budget exhaustion yields clean budget_exhausted certification record
    tiny_ora = _AnalyticMockOracle(max_calls=2)
    c_bud = certify_step_full_dft(tiny_ora, step, hessian_method="analytic", expected_track="gpu4pyscf")
    assert c_bud.passed_full_certification is False
    assert c_bud.budget_exhausted is True
    assert c_bud.failure_reason == "budget_exhausted"


# ---------------------------------------------------------------------------
# 3. GenerativeQCOracle (Track B) tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeCaps:
    method: str
    family: str = "density_functional"
    available: bool = True
    supports_batch: bool = True
    supported_properties: frozenset[str] = field(default_factory=lambda: frozenset({"energy", "forces"}))
    supported_second_order: frozenset[str] = field(default_factory=lambda: frozenset({"hessian", "hvp"}))


@dataclass
class _FakeGQCRes:
    energy: float
    forces: np.ndarray | None
    converged: bool = True
    executed_backend: str = "cuda"


@dataclass
class _FakeBatchItem:
    index: int
    succeeded: bool
    converged: bool
    energy: float
    forces: np.ndarray | None
    warm_start_used: bool
    status_message: str = ""
    executed_backend: str = "cuda"


def test_generativeqc_bohr_units_spin_capabilities_batch_and_no_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resolve_gqc_spin_methods("wb97x") == ("wb97x-rks", "wb97x-uks")
    assert resolve_gqc_spin_methods("wb97m-v") == ("wb97m-v", "wb97m-v-uks")
    assert resolve_gqc_spin_methods("wb97m-v-rks") == ("wb97m-v", "wb97m-v-uks")
    assert resolve_gqc_spin_methods("wb97m-v-uks") == ("wb97m-v", "wb97m-v-uks")
    assert resolve_gqc_spin_methods("rhf") == ("rhf", "uhf")
    with pytest.raises(ValueError, match="restricted"):
        resolve_gqc_spin_methods("wb97x", uks_method="wb97x-rks")

    monkeypatch.setenv("RXNRLVR_GQC_METHOD", "wb97x")
    monkeypatch.setenv("RXNRLVR_GQC_BASIS", "def2-svp")
    monkeypatch.setenv("RXNRLVR_GQC_DEVICE", "cuda")

    created_methods: list[str] = []
    sp_calls: list[dict[str, Any]] = []
    batch_execs: list[dict[str, Any]] = []
    fail_next = {"sp": False}

    class _FakePreparedBatch:
        def __init__(self, systems: list[Any], charges: list[int], mults: list[int]) -> None:
            self.systems = systems
            self.charges = charges
            self.mults = mults
            self.count = 0
            self.closed = False

        def execute(self, coordinates=None, *, strict=False, properties=None):
            self.count += 1
            batch_execs.append(
                {
                    "coordinates": coordinates,
                    "properties": properties,
                    "charges": self.charges,
                    "mults": self.mults,
                    "count": self.count,
                }
            )
            want_f = properties is not None and "forces" in properties
            items = tuple(
                _FakeBatchItem(
                    index=i,
                    succeeded=True,
                    converged=True,
                    energy=-76.0 - 0.1 * self.count,
                    forces=np.ones((len(sys_i), 3), dtype=np.float64) * 0.05 if want_f else None,
                    warm_start_used=(self.count > 1),
                )
                for i, sys_i in enumerate(self.systems)
            )
            return types.SimpleNamespace(items=items)

        def close(self) -> None:
            self.closed = True

    class _FakeCalculator:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.method = kwargs["method"]
            created_methods.append(self.method)
            self._caps = _FakeCaps(method=self.method)

        @property
        def capabilities(self) -> _FakeCaps:
            return self._caps

        @property
        def second_order_capabilities(self) -> frozenset[str]:
            return self._caps.supported_second_order

        def singlepoint(self, atoms, *, charge=0, multiplicity=1, properties=None):
            sp_calls.append(
                {
                    "method": self.method,
                    "atoms": list(atoms),
                    "charge": charge,
                    "multiplicity": multiplicity,
                    "properties": properties,
                }
            )
            if fail_next["sp"]:
                raise RuntimeError("native CUDA SCF failure")
            n = len(atoms)
            want_f = properties is not None and "forces" in properties
            return _FakeGQCRes(
                energy=-75.5,
                forces=np.full((n, 3), -0.02, dtype=np.float64) if want_f else None,
            )

        def prepare_batch(self, systems, *, charges=None, multiplicities=None, warm_start=True):
            assert warm_start is True
            return _FakePreparedBatch(list(systems), list(charges), list(multiplicities))

        def hessian(self, atoms, *, charge=0, multiplicity=1, cache=".artifacts"):
            n3 = 3 * len(atoms)
            mat = np.eye(n3) * 0.3
            mat[0, 1] = 0.02
            mat[1, 0] = 0.01  # intentional asymmetry
            return types.SimpleNamespace(matrix=mat)

        def hessian_vector_product(self, atoms, direction, *, charge=0, multiplicity=1, cache=".artifacts"):
            return types.SimpleNamespace(value=np.asarray(direction, dtype=np.float64) * 0.3)

        def clear_cache(self) -> None:
            pass

    cache_b = tmp_path / "cache_gqc"
    ora = GenerativeQCOracle(
        cache_dir=cache_b,
        max_calls=10,
        use_prepare_batch=False,
        calculator_factory=lambda **kw: _FakeCalculator(**kw),
    )
    probe = ora.probe_capabilities()
    assert probe["rks"]["ok"] and probe["uks"]["ok"]
    assert "hessian" in probe["uks"]["supported_second_order"]
    assert ora.capabilities.supports_analytic_hessian is True
    assert ora.capabilities.supports_analytic_hvp is True
    assert ora.total_calls == 0  # capability probe costs 0 SCF calls

    coords_ang = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, -0.25]], dtype=np.float64)
    mol_oh = MoleculeInput(np.array([8, 1], np.int32), coords_ang, charge=0.0, uhf=1)
    mol_anion = MoleculeInput(np.array([8, 1], np.int32), coords_ang, charge=-1.0, uhf=0)

    res = ora.evaluate_batch([mol_oh, mol_anion], want_forces=True)
    assert res.converged.tolist() == [True, True]
    assert res.calls_consumed == 2
    assert ora.total_calls == 2
    # Open-shell s2 without native s2 field MUST be NaN (never silently 0.75)
    assert np.isnan(res.s2_expectation[0])
    assert float(res.s2_expectation[1]) == 0.0

    # Verify exact Bohr conversion, integer charge, multiplicity = uhf + 1, explicit properties
    by_method = {c["method"]: c for c in sp_calls}
    assert set(by_method) == {"wb97x-rks", "wb97x-uks"}
    uks_call = by_method["wb97x-uks"]
    assert uks_call["charge"] == 0 and isinstance(uks_call["charge"], int)
    assert uks_call["multiplicity"] == 2
    assert uks_call["properties"] == ("energy", "forces")
    got_xyz = np.array([xyz for _, xyz in uks_call["atoms"]], dtype=np.float64)
    assert np.allclose(got_xyz, coords_ang * BOHR_PER_ANGSTROM, atol=1e-12)

    rks_call = by_method["wb97x-rks"]
    assert rks_call["charge"] == -1 and rks_call["multiplicity"] == 1

    # Cache hit on repeated energy-only query does not burn a call
    res_hit = ora.evaluate_batch([mol_oh], want_forces=False)
    assert res_hit.cache_hits == 1 and res_hit.calls_consumed == 0 and ora.total_calls == 2

    # Fractional charge rejected
    with pytest.raises(ValueError, match="integer charge"):
        ora.evaluate_batch([MoleculeInput(np.array([8, 1], np.int32), coords_ang, charge=0.5, uhf=1)])

    # Analytic Hessian asymmetry recorded and symmetrized; HVP works
    h_res = ora.compute_hessian_cart(mol_oh)
    assert h_res.converged and h_res.hessian_cart_eh_bohr2 is not None
    assert h_res.raw_asymmetry_max == pytest.approx(0.01)
    assert np.allclose(h_res.hessian_cart_eh_bohr2, h_res.hessian_cart_eh_bohr2.T)
    assert ora.n_hessian_calls == 1 and ora.total_calls == 3

    hvp_res = ora.compute_hvp_cart(mol_oh, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert hvp_res.converged and hvp_res.hvp_cart_eh_bohr2 is not None
    assert np.allclose(hvp_res.hvp_cart_eh_bohr2[0], [0.3, 0.0, 0.0])
    assert ora.n_hvp_calls == 1 and ora.total_calls == 4

    # Failure in singlepoint: recorded as real failure, zero cross-fallback, counts toward budget
    fail_next["sp"] = True
    mol_moved = MoleculeInput(np.array([8, 1], np.int32), coords_ang + 0.3, charge=0.0, uhf=1)
    res_fail = ora.evaluate_batch([mol_moved], want_forces=True)
    assert bool(res_fail.converged[0]) is False
    assert ora.n_failures == 1 and ora.total_calls == 5
    assert "pyscf" not in sys.modules
    fail_next["sp"] = False

    # prepare_batch & warm-start reuse
    ora_b = GenerativeQCOracle(
        use_prepare_batch=True,
        calculator_factory=lambda **kw: _FakeCalculator(**kw),
    )
    ora_b.evaluate_batch([mol_oh], want_forces=True)
    ora_b.evaluate_batch([mol_moved], want_forces=True)
    assert len(batch_execs) == 2
    assert batch_execs[0]["coordinates"] is None  # initial prepare
    assert batch_execs[1]["coordinates"] is not None
    assert np.allclose(batch_execs[1]["coordinates"][0], (coords_ang + 0.3) * BOHR_PER_ANGSTROM)
    assert ora_b.n_warm_starts == 1 and ora_b.n_cold_starts == 1
    ora_b.close()

    # Unsupported capabilities fail closed without burning budget
    class _EnergyOnlyCalc(_FakeCalculator):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._caps = _FakeCaps(
                method=self.method,
                supported_properties=frozenset({"energy"}),
                supported_second_order=frozenset(),
            )

    ora_eo = GenerativeQCOracle(calculator_factory=lambda **kw: _EnergyOnlyCalc(**kw))
    with pytest.raises(ValueError, match="forces"):
        ora_eo.evaluate_batch([mol_oh], want_forces=True)
    assert ora_eo.total_calls == 0
    hr_eo = ora_eo.compute_hessian_cart(mol_oh)
    hvpr_eo = ora_eo.compute_hvp_cart(mol_oh, np.zeros((2, 3)))
    assert hr_eo.converged is False and hr_eo.calls_consumed == 0
    assert hvpr_eo.converged is False and hvpr_eo.calls_consumed == 0
    assert ora_eo.total_calls == 0

    # Cross-track cache collision rejected
    with pytest.raises(ValueError, match="Cross-track cache"):
        OracleDiskCache(cache_b, track="gpu4pyscf", namespace="pyscf_test")

    # CapabilityRoutedOracle refuses wrapping DFT auditors (zero cross-fallback)
    ora_a = PySCFDftOracle(cache_dir=tmp_path / "cache_pyscf")
    with pytest.raises(ValueError, match="forbidden"):
        CapabilityRoutedOracle(ora_a, ora)
    with pytest.raises(ValueError, match="forbidden"):
        CapabilityRoutedOracle(ora, ora_a)

    # Re-exported cleanly from rxnrlvr.oracles and constructible via build_oracle
    from rxnrlvr.oracles import GenerativeQCOracle as ReExportedGQC

    assert ReExportedGQC is GenerativeQCOracle
    built = build_oracle("generativeqc", method="pbe0", basis="def2-svp")
    assert isinstance(built, GenerativeQCOracle)
    assert built.rks_method == "pbe0-rks" and built.uks_method == "pbe0-uks"

    # Explicit second_order_device="cpu" opt-in (matching n2 v0.1.0+cu129 wheel: CUDA E/F, CPU 2nd-order)
    so_devices_used: list[tuple[str, str]] = []

    class _CudaEfCpuSoCalc(_FakeCalculator):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.dev = kwargs["device"]
            so_set = frozenset({"hessian", "hvp"}) if self.dev == "cpu" else frozenset()
            self._caps = _FakeCaps(
                method=self.method,
                supported_properties=frozenset({"energy", "forces"}),
                supported_second_order=so_set,
            )

        def singlepoint(self, atoms, **kw):
            so_devices_used.append(("sp", self.dev))
            return super().singlepoint(atoms, **kw)

        def hessian(self, atoms, *, charge=0, multiplicity=1, cache=".artifacts"):
            so_devices_used.append(("hessian", self.dev))
            return super().hessian(atoms, charge=charge, multiplicity=multiplicity, cache=cache)

    ora_cuda_only = GenerativeQCOracle(
        device="cuda",
        use_prepare_batch=False,
        calculator_factory=lambda **kw: _CudaEfCpuSoCalc(**kw),
    )
    assert ora_cuda_only.compute_hessian_cart(mol_oh).converged is False  # NO silent CPU fallback!
    assert so_devices_used == []

    ora_opt_cpu = GenerativeQCOracle(
        device="cuda",
        second_order_device="cpu",
        use_prepare_batch=False,
        max_hessian_calls=1,
        max_hvp_calls=1,
        calculator_factory=lambda **kw: _CudaEfCpuSoCalc(**kw),
    )
    ora_opt_cpu.evaluate_batch([mol_oh], want_forces=True)
    h_cpu = ora_opt_cpu.compute_hessian_cart(mol_oh)
    assert h_cpu.converged is True
    assert so_devices_used == [("sp", "cuda"), ("hessian", "cpu")]
    with pytest.raises(OracleBudgetExceededError, match="Hessian budget"):
        ora_opt_cpu.compute_hessian_cart(mol_oh)


# ---------------------------------------------------------------------------
# 4. PySCFDftOracle (Track A) analytic Hessian, cache & budget tests
# ---------------------------------------------------------------------------


def test_pyscf_oracle_analytic_hessian_accounting_cache_and_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported_hess_mods: list[str] = []
    seen_grid_response: list[bool] = []
    fail_scf = {"flag": False}

    class _FakeCupyArr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float64)

        def get(self) -> np.ndarray:
            return self._arr.copy()

    class _FakeHessObj:
        def __init__(self, n: int) -> None:
            self.n = n
            self.grid_response = False

        def kernel(self) -> _FakeCupyArr:
            seen_grid_response.append(bool(self.grid_response))
            # (N, N, 3, 3) layout; make diagonal 0.4 and slight asymmetry
            h4 = np.zeros((self.n, self.n, 3, 3), dtype=np.float64)
            for i in range(self.n):
                for c in range(3):
                    h4[i, i, c, c] = 0.4
            h4[0, 1, 0, 2] = 0.05
            h4[1, 0, 2, 0] = 0.03
            return _FakeCupyArr(h4)

    class _FakeMF:
        def __init__(self, mol: Any, xc: str = "wb97x") -> None:
            self.mol = mol
            self.xc = xc
            self.grids = types.SimpleNamespace(level=2)
            self.conv_tol = 1e-8
            self.max_cycle = 120
            self.converged = True

        def kernel(self) -> float:
            if fail_scf["flag"]:
                self.converged = False
                return float("nan")
            self.converged = True
            return -75.73

        def spin_square(self) -> tuple[_FakeCupyArr, float]:
            return _FakeCupyArr(np.array(0.761)), 2.01

        def nuc_grad_method(self) -> Any:
            return types.SimpleNamespace(
                kernel=lambda: _FakeCupyArr(np.full((self.mol.natm, 3), 0.01))
            )

        def Hessian(self) -> _FakeHessObj:
            return _FakeHessObj(self.mol.natm)

    pyscf_pkg = types.ModuleType("pyscf")
    pyscf_pkg.__version__ = "2.14.0-mock"  # type: ignore[attr-defined]
    pyscf_gto = types.ModuleType("pyscf.gto")
    pyscf_gto.M = lambda atom, basis, charge, spin, verbose=0: types.SimpleNamespace(  # type: ignore[attr-defined]
        natm=len(atom), atom=atom, charge=charge, spin=spin
    )
    pyscf_dft = types.ModuleType("pyscf.dft")
    pyscf_dft.RKS = _FakeMF  # type: ignore[attr-defined]
    pyscf_dft.UKS = _FakeMF  # type: ignore[attr-defined]
    pyscf_pkg.gto = pyscf_gto  # type: ignore[attr-defined]
    pyscf_pkg.dft = pyscf_dft  # type: ignore[attr-defined]

    g4p_pkg = types.ModuleType("gpu4pyscf")
    g4p_pkg.__version__ = "1.8.1-mock"  # type: ignore[attr-defined]
    g4p_dft = types.ModuleType("gpu4pyscf.dft")
    g4p_rks = types.ModuleType("gpu4pyscf.dft.rks")
    g4p_uks = types.ModuleType("gpu4pyscf.dft.uks")
    g4p_rks.RKS = _FakeMF  # type: ignore[attr-defined]
    g4p_uks.UKS = _FakeMF  # type: ignore[attr-defined]
    g4p_dft.rks = g4p_rks  # type: ignore[attr-defined]
    g4p_dft.uks = g4p_uks  # type: ignore[attr-defined]
    g4p_hess = types.ModuleType("gpu4pyscf.hessian")
    g4p_hess_uks = types.ModuleType("gpu4pyscf.hessian.uks")
    g4p_hess_rks = types.ModuleType("gpu4pyscf.hessian.rks")

    for name, mod in [
        ("pyscf", pyscf_pkg),
        ("pyscf.gto", pyscf_gto),
        ("pyscf.dft", pyscf_dft),
        ("gpu4pyscf", g4p_pkg),
        ("gpu4pyscf.dft", g4p_dft),
        ("gpu4pyscf.dft.rks", g4p_rks),
        ("gpu4pyscf.dft.uks", g4p_uks),
        ("gpu4pyscf.hessian", g4p_hess),
        ("gpu4pyscf.hessian.uks", g4p_hess_uks),
        ("gpu4pyscf.hessian.rks", g4p_hess_rks),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    orig_import = importlib.import_module

    def _spy_import(name: str, *a: Any, **kw: Any) -> Any:
        if name.startswith("gpu4pyscf.hessian"):
            imported_hess_mods.append(name)
        return orig_import(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _spy_import)

    ora = PySCFDftOracle(
        xc="wb97x",
        basis="def2-svp",
        use_gpu=True,
        cache_dir=tmp_path / "cache_a",
        max_calls=3,
        max_hessian_calls=1,
        hessian_grid_response=True,
    )
    mol_oh = MoleculeInput(
        np.array([8, 1], np.int32),
        np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]),
        charge=0.0,
        uhf=1,
    )
    res_sp = ora.evaluate_batch([mol_oh], want_forces=True)
    assert res_sp.converged.tolist() == [True]
    assert np.allclose(res_sp.forces_eh_bohr[0], -0.01)  # type: ignore[index]
    assert abs(float(res_sp.s2_expectation[0]) - 0.761) < 1e-12
    assert ora.total_calls == 1 and ora.n_force_calls == 1

    # Cache hit does not spend budget
    res_hit = ora.evaluate_batch([mol_oh], want_forces=False)
    assert res_hit.cache_hits == 1 and ora.total_calls == 1

    # Analytic UKS Hessian
    h_res = ora.compute_hessian_cart(mol_oh)
    assert "gpu4pyscf.hessian.uks" in imported_hess_mods
    assert seen_grid_response == [True]
    assert h_res.converged and h_res.hessian_cart_eh_bohr2 is not None
    assert h_res.hessian_cart_eh_bohr2.shape == (6, 6)
    assert h_res.hessian_cart_eh_bohr2[0, 5] == pytest.approx(0.04)  # symmetrized (0.05 + 0.03)/2
    assert h_res.raw_asymmetry_max == pytest.approx(0.02)
    assert h_res.method == "analytic_gpu4pyscf_uks"
    assert ora.n_hessian_calls == 1 and ora.total_calls == 2 and ora.hessian_gpu_sec > 0.0

    # Hessian cap fail-closed on a new geometry (does not increment total_calls or n_hessian_calls)
    mol2 = MoleculeInput(
        np.array([8, 1], np.int32),
        np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]]),
        charge=0.0,
        uhf=1,
    )
    with pytest.raises(OracleBudgetExceededError, match="Hessian budget"):
        ora.compute_hessian_cart(mol2)
    assert ora.total_calls == 2 and ora.n_hessian_calls == 1

    # Cached Hessian hit still succeeds even at Hessian cap!
    h_hit = ora.compute_hessian_cart(mol_oh)
    assert h_hit.from_cache is True and ora.n_hessian_calls == 1

    # Failed open-shell SCF records NaN s2 and still counts toward total_calls
    fail_scf["flag"] = True
    res_f = ora.evaluate_batch([mol2], want_forces=True)
    assert bool(res_f.converged[0]) is False
    assert np.isnan(res_f.s2_expectation[0])
    assert ora.n_failures == 1 and ora.total_calls == 3

    # Total call budget exhausted -> fail-closed BEFORE running
    mol3 = MoleculeInput(
        np.array([8, 1], np.int32),
        np.array([[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]]),
        charge=0.0,
        uhf=1,
    )
    with pytest.raises(OracleBudgetExceededError, match="DFT call budget"):
        ora.evaluate_batch([mol3], want_forces=False)
    assert ora.total_calls == 3

    acc = ora.get_accounting()
    assert acc["remaining_calls"] == 0 and acc["n_hessian_calls"] == 1
    assert "generativeqc" not in sys.modules


# ---------------------------------------------------------------------------
# 5. Torch-free import guard & pilot script smoke
# ---------------------------------------------------------------------------


def _env_with_src(repo_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    return env


def test_torch_free_qc_imports_in_subprocess() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = _env_with_src(repo_root)
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import rxnrlvr.oracles, rxnrlvr.generativeqc_oracle, rxnrlvr.crn.certify; "
        "assert 'pyscf' not in sys.modules and 'generativeqc' not in sys.modules; "
        "print('TORCH_FREE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "TORCH_FREE_OK" in proc.stdout


@pytest.mark.archive
def test_pilot_script_dry_run_cap_and_compare(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "archive" / "v3" / "v3_0_dft_pilot.py"
    env = _env_with_src(repo_root)

    # Refuses > 430 calls without explicit override
    bad = subprocess.run(
        [sys.executable, str(script), "--track", "gpu4pyscf", "--max-calls", "431", "--dry-run"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0

    # Dry run works for both tracks from a non-git directory
    for track in ("gpu4pyscf", "generativeqc"):
        ok = subprocess.run(
            [sys.executable, str(script), "--track", track, "--dry-run", "--dev-npz", str(tmp_path / "missing.npz"), "--dev-full-npz", str(tmp_path / "missing2.npz")],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(ok.stdout)
        assert data["track"] == track
        assert data["max_calls"] == 430

    # Post-hoc cross-engine concordance report helper
    rep_a = tmp_path / "a.json"
    rep_b = tmp_path / "b.json"
    out_c = tmp_path / "cmp.json"
    base_cert = {
        "passed_full_certification": True,
        "ts_coords_dft_ang": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "ts_nu1_cm1": -500.0,
        "ts_nu2_cm1": 200.0,
        "dft_barrier_fwd_kcal": 25.0,
        "dft_reaction_energy_kcal": -3.0,
        "total_dft_calls": 40,
        "wall_sec": 100.0,
    }
    rep_a.write_text(
        json.dumps({"provenance": {"method": "wb97x/def2-svp"}, "stages": {"cost_pilot": {"results": [{"reaction_id": "BH9_01_1TS", "certification": base_cert}]}}}),
        encoding="utf-8",
    )
    cert_b = {**base_cert, "ts_coords_dft_ang": [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "ts_nu1_cm1": -502.5, "wall_sec": 25.0}
    rep_b.write_text(
        json.dumps({"provenance": {"method": "wb97m-v/def2-svp"}, "stages": {"cost_pilot": {"results": [{"reaction_id": "BH9_01_1TS", "certification": cert_b}]}}}),
        encoding="utf-8",
    )
    cmp_proc = subprocess.run(
        [sys.executable, str(script), "--compare-json", str(rep_a), str(rep_b), "--out-json", str(out_c)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(cmp_proc.stdout)
    assert summary["n_common_radicals"] == 1
    assert summary["n_pass_agree"] == 1
    row = summary["per_radical"][0]
    assert row["ts_kabsch_rmsd_ang"] < 1e-12
    assert row["abs_d_nu1_cm1"] == pytest.approx(2.5)
    assert row["speedup_a_over_b"] == pytest.approx(4.0)


def test_review_regressions_none_energy_complement_shift_and_defaults(tmp_path: Path) -> None:
    # 1. PreparedBatch & singlepoint energy=None must NOT abort valid items or double-count
    class _MixedBatch:
        def execute(self, coordinates=None, *, strict=False, properties=None):
            return types.SimpleNamespace(
                items=(
                    _FakeBatchItem(0, True, True, -75.1, np.zeros((2, 3)), False),
                    _FakeBatchItem(1, False, False, None, None, False, status_message="scf_fail"),  # type: ignore[arg-type]
                    _FakeBatchItem(2, True, True, -75.2, np.ones((2, 3)), True),
                )
            )

        def close(self) -> None:
            pass

    class _MixedCalc:
        def __init__(self, **kw: Any) -> None:
            self.method = kw["method"]
            self.dev = kw["device"]
            so = frozenset({"hvp"}) if self.method.endswith("-rks") else frozenset()
            self._caps = _FakeCaps(method=self.method, supported_second_order=so)

        @property
        def capabilities(self) -> _FakeCaps:
            return self._caps

        def prepare_batch(self, systems, *, charges=None, multiplicities=None, warm_start=True):
            return _MixedBatch()

        def singlepoint(self, atoms, *, charge=0, multiplicity=1, properties=None):
            return types.SimpleNamespace(energy=None, forces=None, converged=False, executed_backend="cuda")

        def clear_cache(self) -> None:
            pass

    z = np.array([8, 1], np.int32)
    m0 = MoleculeInput(z, np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]), charge=0.0, uhf=1)
    m1 = MoleculeInput(z, np.array([[0.0, 0.0, 0.0], [1.05, 0.0, 0.0]]), charge=0.0, uhf=1)
    m2 = MoleculeInput(z, np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]]), charge=0.0, uhf=1)

    ora_b = GenerativeQCOracle(
        use_prepare_batch=True, calculator_factory=lambda **kw: _MixedCalc(**kw)
    )
    res_b = ora_b.evaluate_batch([m0, m1, m2], want_forces=True)
    assert res_b.converged.tolist() == [True, False, True]
    assert res_b.energies_eh[0] == pytest.approx(-75.1)
    assert np.isnan(res_b.energies_eh[1])
    assert res_b.energies_eh[2] == pytest.approx(-75.2)
    assert res_b.errors == [None, "scf_fail", None]
    assert ora_b.n_failures == 1
    assert ora_b.n_cold_starts == 2 and ora_b.n_warm_starts == 1
    assert len(ora_b.warm_call_secs) + (1 if ora_b.cold_call_sec is not None else 0) == 3

    ora_sp = GenerativeQCOracle(
        use_prepare_batch=False, calculator_factory=lambda **kw: _MixedCalc(**kw)
    )
    res_sp = ora_sp.evaluate_batch([m1], want_forces=True)
    assert res_sp.converged.tolist() == [False]
    assert np.isnan(res_sp.energies_eh[0])
    assert ora_sp.n_failures == 1 and ora_sp.n_cold_starts == 1
    assert len(ora_sp.warm_call_secs) == 0 and ora_sp.cold_call_sec is not None

    # 2. Aggregate capabilities use all(...) over second_order_device entries (rks has hvp, uks does not)
    ora_sp.probe_capabilities(("rks", "uks"))
    assert ora_sp.capabilities.supports_analytic_hvp is False

    # 3. Empty track lock in OracleDiskCache is rejected
    bad_cache = tmp_path / "empty_lock"
    bad_cache.mkdir()
    (bad_cache / ".track_lock.json").write_text('{"track": ""}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Cross-track cache"):
        OracleDiskCache(bad_cache, track="gpu4pyscf", namespace="test")

    # 4. Lanczos P-RFO complement damping equals exact 700 cm^-1 in Eh/(bohr^2 * m_e)
    rec, base_ora, _ = _make_synthetic_step(seed=0)
    mol_ts = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)
    h_approx, _, _, _, ok_h, _, _, _ = compute_hessian_mw_for_oracle(
        base_ora, mol_ts, hessian_method="lanczos", n_lanczos=2, eps_bohr=1e-4
    )
    assert ok_h
    from rxnrlvr.qct.dynamics import atomic_masses_au, project_tr_rot_basis

    q_int = project_tr_rot_basis(mol_ts.coords_ang * BOHR_PER_ANGSTROM, atomic_masses_au(mol_ts.atomic_numbers))
    int_evals = np.linalg.eigvalsh(q_int.T @ h_approx @ q_int)
    int_freqs = np.sign(int_evals) * np.sqrt(np.abs(int_evals)) * AU_TO_CM1
    # 4 atoms -> d_int = 6; n_lanczos = 2 -> 4 complement modes pinned exactly at 700.0 cm^-1
    n_at_700 = int(np.sum(np.isclose(int_freqs, 700.0, atol=1e-6)))
    assert n_at_700 == 4


@pytest.mark.archive
def test_archived_pilot_script_defaults_and_libcudart(tmp_path: Path) -> None:
    # 5. Track B default hessian_method is 'lanczos' on CUDA, 'auto' with --gqc-second-order-device cpu
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "archive" / "v3" / "v3_0_dft_pilot.py"
    env = _env_with_src(repo_root)
    d_cuda = json.loads(
        subprocess.check_output(
            [sys.executable, str(script), "--track", "generativeqc", "--dry-run"],
            env=env,
            cwd=tmp_path,
            text=True,
        )
    )
    assert d_cuda["hessian_method"] == "lanczos"
    d_cpu_so = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(script),
                "--track",
                "generativeqc",
                "--gqc-second-order-device",
                "cpu",
                "--dry-run",
            ],
            env=env,
            cwd=tmp_path,
            text=True,
        )
    )
    assert d_cpu_so["hessian_method"] == "auto"

    # 6. Fail-fast libcudart.so.12 check (only assert exit on hosts without libcudart.so.12)
    import ctypes

    try:
        ctypes.CDLL("libcudart.so.12")
        has_cudart = True
    except OSError:
        has_cudart = False
    if not has_cudart:
        proc_no_cu = subprocess.run(
            [sys.executable, str(script), "--track", "generativeqc", "--capabilities-only", "--no-cache"],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert proc_no_cu.returncode != 0
        assert "libcudart.so.12" in proc_no_cu.stderr and "LD_LIBRARY_PATH" in proc_no_cu.stderr


def test_gqc_second_order_budgets_and_uks_first_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rxnrlvr.generativeqc_oracle import DEFAULT_GQC_METHOD

    assert DEFAULT_GQC_METHOD == "wb97m-v"
    assert resolve_gqc_spin_methods("wb97m-v") == ("wb97m-v", "wb97m-v-uks")
    assert resolve_gqc_spin_methods("pbe0") == ("pbe0-rks", "pbe0-uks")
    assert resolve_gqc_spin_methods("pbe0-d3(bj)") == ("pbe0-d3(bj)-rks", "pbe0-d3(bj)-uks")
    assert resolve_gqc_spin_methods("b3lyp") == ("b3lyp-rks", "b3lyp-uks")
    assert resolve_gqc_spin_methods("b3lyp-d3(bj)") == ("b3lyp-d3(bj)-rks", "b3lyp-d3(bj)-uks")
    assert resolve_gqc_spin_methods("m06-2x") == ("m06-2x-rks", "m06-2x-uks")
    assert resolve_gqc_spin_methods("mn15") == ("mn15-rks", "mn15-uks")

    # Reject response_budget_bytes > numeric_budget_bytes
    with pytest.raises(ValueError, match="response_budget_bytes"):
        GenerativeQCOracle(numeric_budget_bytes=1024, response_budget_bytes=2048)

    # Budget kwargs forwarding: native CPU gets all 5; composite CPU (_native_cpu_second_order=False)
    # omits numeric_budget_bytes and response_budget_bytes (which Calculator rejects with NotImplementedError).
    seen_hess_kw: list[dict[str, Any]] = []
    seen_hvp_kw: list[dict[str, Any]] = []

    class _BudgetSpyCalc:
        def __init__(self, native_cpu: bool) -> None:
            self._native_cpu_second_order = native_cpu
            self._caps = _FakeCaps(method="wb97m-v-uks")

        @property
        def capabilities(self) -> _FakeCaps:
            return self._caps

        def hessian(
            self,
            atoms,
            *,
            charge=0,
            multiplicity=1,
            cache=".artifacts",
            grid_budget_bytes=0,
            integral_budget_bytes=0,
            output_budget_bytes=0,
            numeric_budget_bytes=None,
            response_budget_bytes=None,
        ):
            if (numeric_budget_bytes is not None or response_budget_bytes is not None) and not self._native_cpu_second_order:
                raise NotImplementedError("requires linked native CPU Hessian owner")
            seen_hess_kw.append(
                {
                    "grid": grid_budget_bytes,
                    "integral": integral_budget_bytes,
                    "output": output_budget_bytes,
                    "numeric": numeric_budget_bytes,
                    "response": response_budget_bytes,
                }
            )
            return types.SimpleNamespace(matrix=np.eye(3 * len(atoms)))

        def hessian_vector_product(
            self,
            atoms,
            direction,
            *,
            charge=0,
            multiplicity=1,
            cache=".artifacts",
            grid_budget_bytes=0,
            integral_budget_bytes=0,
            numeric_budget_bytes=None,
            response_budget_bytes=None,
        ):
            if (numeric_budget_bytes is not None or response_budget_bytes is not None) and not self._native_cpu_second_order:
                raise NotImplementedError("requires linked native CPU Hessian owner")
            seen_hvp_kw.append(
                {
                    "grid": grid_budget_bytes,
                    "integral": integral_budget_bytes,
                    "numeric": numeric_budget_bytes,
                    "response": response_budget_bytes,
                }
            )
            return types.SimpleNamespace(value=np.zeros((len(atoms), 3)))

        def clear_cache(self) -> None:
            pass

    mol_oh = MoleculeInput(
        np.array([8, 1], np.int32),
        np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]),
        charge=0.0,
        uhf=1,
    )
    ora_comp = GenerativeQCOracle(
        grid_budget_bytes=16 * 1024**3,
        integral_budget_bytes=4 * 1024**3,
        output_budget_bytes=2 * 1024**3,
        response_budget_bytes=3 * 1024**3,
        numeric_budget_bytes=5 * 1024**3,
        calculator_factory=lambda **kw: _BudgetSpyCalc(native_cpu=False),
    )
    assert ora_comp.compute_hessian_cart(mol_oh).converged is True
    assert ora_comp.compute_hvp_cart(mol_oh, np.ones((2, 3))).converged is True
    assert seen_hess_kw[-1] == {
        "grid": 16 * 1024**3,
        "integral": 4 * 1024**3,
        "output": 2 * 1024**3,
        "numeric": None,
        "response": None,
    }
    assert seen_hvp_kw[-1] == {
        "grid": 16 * 1024**3,
        "integral": 4 * 1024**3,
        "numeric": None,
        "response": None,
    }

    ora_nat = GenerativeQCOracle(
        grid_budget_bytes=8 * 1024**3,
        integral_budget_bytes=4 * 1024**3,
        output_budget_bytes=1 * 1024**3,
        response_budget_bytes=3 * 1024**3,
        numeric_budget_bytes=4 * 1024**3,
        calculator_factory=lambda **kw: _BudgetSpyCalc(native_cpu=True),
    )
    assert ora_nat.compute_hessian_cart(mol_oh).converged is True
    assert seen_hess_kw[-1]["numeric"] == 4 * 1024**3
    assert seen_hess_kw[-1]["response"] == 3 * 1024**3

    # Env var override
    monkeypatch.setenv("RXNRLVR_GQC_GRID_BUDGET_BYTES", str(12 * 1024**3))
    ora_env = GenerativeQCOracle(calculator_factory=lambda **kw: _BudgetSpyCalc(native_cpu=False))
    assert ora_env.grid_budget_bytes == 12 * 1024**3

    # PySCFDftOracle defaults hessian_grid_response=True (required on GPU4PySCF 1.8.1 wb97x)
    assert PySCFDftOracle().hessian_grid_response is True
    assert PySCFDftOracle(hessian_grid_response=False).hessian_grid_response is False

    # max_nonlocal_pairs forwarded to composite; max_eri_primitives & max_map_terms only to native CPU
    seen_caps: list[dict[str, Any]] = []

    class _CapSpyCalc:
        def __init__(self, native_cpu: bool) -> None:
            self._native_cpu_second_order = native_cpu
            self._caps = _FakeCaps(method="wb97m-v-uks")

        @property
        def capabilities(self) -> _FakeCaps:
            return self._caps

        def hessian(
            self,
            atoms,
            *,
            charge=0,
            multiplicity=1,
            cache=".artifacts",
            max_nonlocal_pairs=None,
            max_eri_primitives=None,
            max_map_terms=None,
            block_size=None,
        ):
            if (max_eri_primitives is not None or max_map_terms is not None) and not self._native_cpu_second_order:
                raise NotImplementedError("requires linked native CPU Hessian owner")
            seen_caps.append(
                {
                    "pairs": max_nonlocal_pairs,
                    "eri": max_eri_primitives,
                    "map": max_map_terms,
                    "block": block_size,
                }
            )
            return types.SimpleNamespace(matrix=np.eye(3 * len(atoms)))

        def clear_cache(self) -> None:
            pass

    monkeypatch.setenv("RXNRLVR_GQC_MAX_NONLOCAL_PAIRS", "500000000")
    o_c = GenerativeQCOracle(
        max_eri_primitives=10**10,
        max_map_terms=10**13,
        block_size=4,
        calculator_factory=lambda **kw: _CapSpyCalc(native_cpu=False),
    )
    assert o_c.compute_hessian_cart(mol_oh).converged is True
    assert seen_caps[-1] == {"pairs": 500_000_000, "eri": None, "map": None, "block": 4}

    o_n = GenerativeQCOracle(
        max_eri_primitives=10**10,
        max_map_terms=10**13,
        calculator_factory=lambda **kw: _CapSpyCalc(native_cpu=True),
    )
    assert o_n.compute_hessian_cart(mol_oh).converged is True
    assert seen_caps[-1] == {"pairs": 500_000_000, "eri": 10**10, "map": 10**13, "block": None}


@pytest.mark.archive
def test_archived_pilot_script_uks_first_fail_fast_and_prior_calls(tmp_path: Path) -> None:
    # UKS-first FD probe ordering & fail-fast abort spending 1 call total on NotImplementedError
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "archive" / "v3" / "v3_0_dft_pilot.py"
    spec = importlib.util.spec_from_file_location("v3_0_dft_pilot_mod", script_path)
    assert spec is not None and spec.loader is not None
    pilot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot_mod)

    probes = pilot_mod._fd_probe_molecules()
    assert [lbl for lbl, _ in probes] == ["OH_doublet", "CH3_doublet", "H2O_singlet", "OH_anion"]

    class _UksUnsupportedCalc:
        def __init__(self, **kw: Any) -> None:
            self.method = kw["method"]
            self._caps = _FakeCaps(method=self.method, supports_batch=False)

        @property
        def capabilities(self) -> _FakeCaps:
            return self._caps

        def singlepoint(self, atoms, *, charge=0, multiplicity=1, properties=None):
            if multiplicity > 1 and properties and "forces" in properties:
                raise NotImplementedError(
                    "automatic CUDA forces require a packaged native stationary profile"
                )
            return _FakeGQCRes(energy=-76.0, forces=np.zeros((len(atoms), 3)))

        def clear_cache(self) -> None:
            pass

    ns = types.SimpleNamespace(
        track="generativeqc",
        fd_delta_bohr=1e-3,
        fd_max_components=None,
        check_second_order_fd=False,
        hess_delta_bohr=2e-3,
        compare_grid_response=False,
        grid_response=False,
        run_lanczos_check=False,
        lanczos_m=14,
    )
    ora_fd = GenerativeQCOracle(
        method="wb97x",
        use_prepare_batch=False,
        calculator_factory=lambda **kw: _UksUnsupportedCalc(**kw),
    )
    fd_out = pilot_mod._stage_fd(ora_fd, ns)
    assert fd_out["pass"] is False
    assert fd_out["capability_aborted"] is True
    assert len(fd_out["probes"]) == 1 and fd_out["probes"][0]["label"] == "OH_doublet"
    assert ora_fd.total_calls == 1  # aborted immediately after 1 ref call (NOT 13 or 70!)

    ora_h = GenerativeQCOracle(
        method="wb97x",
        use_prepare_batch=False,
        calculator_factory=lambda **kw: _UksUnsupportedCalc(**kw),
    )
    h_out = pilot_mod._stage_hessian(ora_h, ns)
    assert h_out["capability_aborted"] is True
    assert len(h_out["comparisons"]) == 1 and h_out["comparisons"][0]["label"] == "OH_doublet_eq"
    assert ora_h.total_calls == 1  # aborted immediately after 1 ref call (NOT 12!)

    # --prior-track-calls-spent enforcement
    env = _env_with_src(repo_root)
    bad = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--track",
            "generativeqc",
            "--prior-track-calls-spent",
            "66",
            "--max-calls",
            "365",
            "--dry-run",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    ok = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--track",
            "generativeqc",
            "--prior-track-calls-spent",
            "66",
            "--max-calls",
            "364",
            "--dry-run",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_data = json.loads(ok.stdout)
    assert dry_data["fd_probes"][0] == "OH_doublet"
    assert dry_data["dry_run"] is True and type(dry_data["dry_run"]) is bool
    assert pilot_mod._json_sanitize(True) is True
    assert pilot_mod._json_sanitize(np.bool_(False)) is False
    assert type(pilot_mod._json_sanitize(np.int64(1))) is int
    rt = json.loads(
        json.dumps(pilot_mod._json_sanitize({"pass": True, "budget_exhausted": np.bool_(False), "n": np.int64(2)}))
    )
    assert rt["pass"] is True and rt["budget_exhausted"] is False and type(rt["n"]) is int


def test_connectivity_ridge_escape_and_provenance_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat TS ridge (g_rms < 1.5 mEh, dE < 0.5 kcal/mol) must escape into the true minimum."""
    from rxnrlvr.geometry import HARTREE_TO_KCAL_MOL

    z = np.array([1, 1], dtype=np.int64)
    r_ts_bohr = 2.0
    ts_ang = np.array([[0.0, 0.0, 0.0], [r_ts_bohr / BOHR_PER_ANGSTROM, 0.0, 0.0]], dtype=np.float64)
    mode_unit = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64) / np.sqrt(2.0)
    mol_ts = MoleculeInput(z, ts_ang, charge=0.0, uhf=0)

    class _DoubleWellBondOracle:
        name = "double_well_mock"
        supports_open_shell = True

        def __init__(self, a: float, u_min: float) -> None:
            self.a = float(a)
            self.b = float(a) / (float(u_min) ** 2)
            self.visited_ang: list[np.ndarray] = []

        def evaluate_one(self, mol: MoleculeInput, want_forces: bool = True):
            self.visited_ang.append(mol.coords_ang.copy())
            rb = mol.coords_ang * BOHR_PER_ANGSTROM
            diff = rb[1] - rb[0]
            dist = float(np.linalg.norm(diff))
            ehat = diff / max(dist, 1.0e-12)
            u = (dist - r_ts_bohr) / np.sqrt(2.0)
            e = -0.5 * self.a * u * u + 0.25 * self.b * (u**4)
            dedu = -self.a * u + self.b * (u**3)
            f = np.zeros_like(rb)
            f[1] = -dedu * ehat / np.sqrt(2.0)
            f[0] = +dedu * ehat / np.sqrt(2.0)
            return float(e), (f if want_forces else None), True, 0.0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True):
            from rxnrlvr.oracles import OracleBatchResult

            outs = [self.evaluate_one(m, want_forces=want_forces) for m in molecules]
            return OracleBatchResult(
                energies_eh=np.array([o[0] for o in outs], dtype=np.float64),
                forces_eh_bohr=[o[1] for o in outs] if want_forces else None,
                converged=np.array([o[2] for o in outs], dtype=bool),
                s2_expectation=np.array([o[3] for o in outs], dtype=np.float64),
                calls_consumed=len(molecules),
            )

    # 1. Flat TS ridge: at init_disp_bohr=0.08, g_rms ~ 0.816 mEh < 1.5 and dE ~ 0.05 kcal/mol < 0.5
    ridge_ora = _DoubleWellBondOracle(a=0.025, u_min=0.9)
    pos_0 = ts_ang + (0.08 / BOHR_PER_ANGSTROM) * mode_unit
    e0, f0, _, _ = ridge_ora.evaluate_one(MoleculeInput(z, pos_0, charge=0.0, uhf=0))
    assert float(np.sqrt(np.mean(f0 * f0))) < 1.5e-3
    assert (-e0) * HARTREE_TO_KCAL_MOL < 0.5
    ridge_ora.visited_ang.clear()

    mol_min, e_min, g_min, calls = certify_mod.bidirectional_endpoint_connectivity_direction(
        ridge_ora, mol_ts, mode_unit, +1.0, n_steps=36, e_ts_eh=0.0
    )
    assert calls > 2
    assert (-e_min) * HARTREE_TO_KCAL_MOL > 2.5
    assert g_min <= 1.5e-3
    _, _, _, freqs_min, ok_h, _ = compute_exact_hessian_mw(ridge_ora, mol_min)  # type: ignore[arg-type]
    assert ok_h and float(freqs_min[0]) > 0.0

    # 2. Post-L-BFGS guard also rescues when 1.5 < g_rms < 2.0 hands off to L-BFGS and L-BFGS
    # stops early while still on the ridge (dE < 0.5 kcal/mol), while preserving pos_0 handoff.
    border_ora = _DoubleWellBondOracle(a=0.050, u_min=0.9)
    e0_b, f0_b, _, _ = border_ora.evaluate_one(MoleculeInput(z, pos_0, charge=0.0, uhf=0))
    rms0_b = float(np.sqrt(np.mean(f0_b * f0_b)))
    assert 1.5e-3 < rms0_b < 2.0e-3 and (-e0_b) * HARTREE_TO_KCAL_MOL < 0.5
    real_lbfgs = certify_mod.relax_minimum_lbfgs
    lbfgs_starts: list[np.ndarray] = []

    def _early_stop_once(ora, mol_init, **kw):
        lbfgs_starts.append(mol_init.coords_ang.copy())
        if len(lbfgs_starts) == 1:
            e_s, _, _, _ = ora.evaluate_one(mol_init, want_forces=True)
            return mol_init, float(e_s), 1.0e-3, 2
        return real_lbfgs(ora, mol_init, **kw)

    monkeypatch.setattr(certify_mod, "relax_minimum_lbfgs", _early_stop_once)
    _, e_min_b, g_min_b, _ = certify_mod.bidirectional_endpoint_connectivity_direction(
        border_ora, mol_ts, mode_unit, +1.0, n_steps=64, e_ts_eh=0.0
    )
    monkeypatch.setattr(certify_mod, "relax_minimum_lbfgs", real_lbfgs)
    assert len(lbfgs_starts) >= 2
    np.testing.assert_allclose(lbfgs_starts[0], pos_0, atol=1.0e-12)
    assert (-e_min_b) * HARTREE_TO_KCAL_MOL > 0.5 and e_min_b < e0_b

    # 3. Genuine shallow minimum (barrier ~0.04 kcal/mol < 0.5) stops cleanly without burning all 36 steps
    shallow_ora = _DoubleWellBondOracle(a=0.004, u_min=0.25)
    _, _, _, calls_sh = certify_mod.bidirectional_endpoint_connectivity_direction(
        shallow_ora, mol_ts, mode_unit, +1.0, n_steps=36, e_ts_eh=0.0
    )
    assert calls_sh <= 16

    # 4. Steep descending branch (rms_f >= 2.0e-3) preserves exact first & second cached coordinates
    steep_ora = _DoubleWellBondOracle(a=0.5, u_min=0.8)
    _, f_steep0, _, _ = steep_ora.evaluate_one(MoleculeInput(z, pos_0, charge=0.0, uhf=0))
    assert float(np.sqrt(np.mean(f_steep0 * f_steep0))) >= 2.0e-3
    max_f0 = float(np.max(np.linalg.norm(f_steep0, axis=1)))
    expected_pos_1 = pos_0 + f_steep0 * min(0.07 / max(max_f0, 1.0e-12), 0.8)
    steep_ora.visited_ang.clear()
    certify_mod.bidirectional_endpoint_connectivity_direction(
        steep_ora, mol_ts, mode_unit, +1.0, n_steps=24, e_ts_eh=0.0
    )
    np.testing.assert_allclose(steep_ora.visited_ang[0], pos_0, atol=1.0e-12)
    np.testing.assert_allclose(steep_ora.visited_ang[1], expected_pos_1, atol=1.0e-12)

    # 5. certify_step_full_dft refreshes nested engine_provenance after execution
    _, syn_ora, syn_step = _make_synthetic_step(seed=0)
    backends: list[str] = []
    orig_eval = syn_ora.evaluate_one

    def _wrapped_eval(mol: MoleculeInput, want_forces: bool = True):
        if "cuda" not in backends:
            backends.append("cuda")
        return orig_eval(mol, want_forces=want_forces)

    syn_ora.evaluate_one = _wrapped_eval  # type: ignore[method-assign]
    syn_ora.get_provenance = lambda: {"method": "mock-dft", "executed_backends_seen": list(backends)}  # type: ignore[attr-defined]
    cert = certify_step_full_dft(syn_ora, syn_step, max_prfo_steps=20, irc_steps=20, verify_endpoint_hessians=False)
    assert cert.engine_provenance["executed_backends_seen"] == ["cuda"]
