"""Unit tests for V4-0 saddle/OptTS bugfixes, prfo_v4, geometric_tric, and solver benchmark.

Strictly torch-free at top level so these tests execute inside minimal offline QC
environments (``xtbflow-qc`` / ``rxnrlvr-gqc``) as well as ``xtbflow``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import rxnrlvr.geometry as geom_mod
from rxnrlvr.crn import certify as certify_mod
from rxnrlvr.crn.certify import (
    ElementaryStep,
    _geometric_tric_optimize_saddle,
    _prfo_optimize_saddle_pluggable,
    certify_step_full_dft,
)
from rxnrlvr.data import make_synthetic_dataset
from rxnrlvr.geometry import ANGSTROM_PER_BOHR, BOHR_PER_ANGSTROM, internal_mw_basis
from rxnrlvr.oracles import (
    HarmonicSaddleMockOracle,
    HessianResult,
    MoleculeInput,
    OracleBatchResult,
    OracleBudgetExceededError,
    OracleCapabilities,
)
from rxnrlvr.qct.dynamics import atomic_masses_au, compute_exact_hessian_mw, prfo_optimize_saddle
from rxnrlvr.verifier import saddle as saddle_mod
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    _compute_product_be,
    _run_bidirectional_descent,
    gentlest_ascent_search,
    matrix_free_lowest_modes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_step(seed: int = 0, pert: float = 0.02) -> tuple[Any, HarmonicSaddleMockOracle, ElementaryStep]:
    rec = make_synthetic_dataset(1, seed=seed)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    ora = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    rng = np.random.default_rng(seed + 17)
    ts_init = rec.ts_coords_ang + (rng.normal(0.0, pert, size=rec.ts_coords_ang.shape) if pert > 0 else 0.0)
    step = ElementaryStep(
        step_id=f"syn_{seed}",
        source_key="R",
        target_key="P",
        channel_key="ch",
        generation=1,
        ts_coords_ang=ts_init,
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
    return rec, ora, step


class _AnalyticWrapperOracle:
    """Single-engine analytic-Hessian mock wrapper with exact call accounting and budget cap."""

    engine_track = "gpu4pyscf"
    name = "mock_analytic_g4p"
    supports_open_shell = True

    def __init__(self, inner: HarmonicSaddleMockOracle, *, max_calls: int | None = None) -> None:
        self._inner = inner
        self.max_calls = max_calls
        self.total_calls = 0
        self.n_hessian_calls = 0
        self.eval_coords_ang: list[np.ndarray] = []
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=frozenset({1, 6, 7, 8, 9}),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            supports_analytic_hessian=True,
            supports_analytic_hvp=False,
            engine_track="gpu4pyscf",
        )

    def _charge(self, n: int = 1) -> None:
        if self.max_calls is not None and self.total_calls + n > self.max_calls:
            raise OracleBudgetExceededError("mock budget exhausted")
        self.total_calls += n

    def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
        self._charge(len(molecules))
        for m in molecules:
            self.eval_coords_ang.append(m.coords_ang.copy())
        return self._inner.evaluate_batch(molecules, want_forces=want_forces)

    def evaluate_one(self, molecule: MoleculeInput, *, want_forces: bool = True):
        self._charge(1)
        self.eval_coords_ang.append(molecule.coords_ang.copy())
        return self._inner.evaluate_one(molecule, want_forces=want_forces)

    def compute_hessian_cart(self, molecule: MoleculeInput, *, grid_response: bool | None = None) -> HessianResult:
        _ = grid_response
        self._charge(1)
        self.n_hessian_calls += 1
        h_mw, _, _, _, ok, _ = compute_exact_hessian_mw(self._inner, molecule, eps_bohr=1.0e-4)
        masses = atomic_masses_au(molecule.atomic_numbers)
        sqrt_m3 = np.repeat(np.sqrt(masses), 3)
        h_cart = (h_mw * sqrt_m3[:, None]) * sqrt_m3[None, :]
        h_cart = 0.5 * (h_cart + h_cart.T)
        return HessianResult(
            hessian_cart_eh_bohr2=h_cart,
            converged=bool(ok),
            method="mock_analytic",
            calls_consumed=1,
            hessian_calls_consumed=1,
            gpu_sec=0.1,
        )

    def get_accounting(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "n_hessian_calls": self.n_hessian_calls,
            "n_hvp_calls": 0,
            "hessian_gpu_sec": 0.1 * self.n_hessian_calls,
            "hvp_gpu_sec": 0.0,
            "n_cache_hits": 0,
        }


# ---------------------------------------------------------------------------
# 1. saddle.py bugfixes
# ---------------------------------------------------------------------------


def test_truncated_lanczos_returns_converged_false() -> None:
    rec, base_ora, _ = _make_step(seed=0, pert=0.0)
    mol_ts = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)

    class _FailOnKOracle(HarmonicSaddleMockOracle):
        def __init__(self, fail_call_idx: int) -> None:
            super().__init__(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
            self._fail_call_idx = fail_call_idx
            self._batch_count = 0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            res = super().evaluate_batch(molecules, want_forces=want_forces)
            idx = self._batch_count
            self._batch_count += 1
            if idx == self._fail_call_idx:
                conv = res.converged.copy()
                conv[1] = False
                return replace(res, converged=conv)
            return res

    # Failure at k=1 (after k=0 succeeds): must return converged=False (NOT True!)
    freqs, _, ok, n_ev = matrix_free_lowest_modes(_FailOnKOracle(1), mol_ts, n_lanczos=6)
    assert ok is False
    assert n_ev == 4
    assert len(freqs) == 1

    # Failure at k=0: converged=False, empty freqs
    freqs0, v0, ok0, n_ev0 = matrix_free_lowest_modes(_FailOnKOracle(0), mol_ts, n_lanczos=6)
    assert ok0 is False
    assert v0 is None
    assert n_ev0 == 2
    assert len(freqs0) == 0


def test_gad_snapshots_best_v_and_prefers_negative_curvature() -> None:
    z = np.array([6, 1, 8, 9], dtype=np.int32)
    x0 = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [2.4, -0.1, 0.3], [-0.9, -0.8, 0.6]],
        dtype=np.float64,
    )
    q_int = internal_mw_basis(x0 * BOHR_PER_ANGSTROM, np.ones(4, dtype=np.float64))
    e0 = q_int[:, 0]
    e1 = q_int[:, 1]
    e2 = q_int[:, 2]

    class _ScriptedGADOracle:
        """Serves scripted (f0, H) per GAD batch so we control step-by-step gradient & curvature."""

        def __init__(self, steps: list[tuple[np.ndarray, np.ndarray]]) -> None:
            self.steps = steps
            self.idx = 0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            _ = want_forces
            f_center, h_mat = self.steps[min(self.idx, len(self.steps) - 1)]
            self.idx += 1
            c0 = molecules[0].coords_ang.ravel()
            cp = molecules[1].coords_ang.ravel()
            dv_bohr = (cp - c0) * BOHR_PER_ANGSTROM
            hv = (h_mat @ dv_bohr).reshape(4, 3)
            fp = f_center - hv
            fm = f_center + hv
            return OracleBatchResult(
                energies_eh=np.zeros(3, dtype=np.float64),
                forces_eh_bohr=[f_center.copy(), fp, fm],
                converged=np.array([True, True, True], dtype=bool),
                s2_expectation=np.zeros(3, dtype=np.float64),
                calls_consumed=3,
            )

    mol0 = MoleculeInput(z, x0, charge=0.0, uhf=0)

    # Subtest A: step 0 has lower g_rms and negative curvature along e0; step 1 has huge g_rms
    # and rotates curvature strongly toward e2. Returned v1 must match e0 (step 0), NOT rotated v!
    h0 = -0.25 * np.outer(e0, e0) + 0.5 * (np.eye(12) - np.outer(e0, e0))
    # Rotate e0 strongly toward e1 on step 1
    h1 = -0.80 * np.outer(e1, e1) - 0.80 * np.outer(e0, e1) - 0.80 * np.outer(e1, e0) + 0.4 * np.outer(e2, e2)
    f0 = (0.01 * e0).reshape(4, 3)
    f1 = (0.20 * e1).reshape(4, 3)
    ora_a = _ScriptedGADOracle([(f0, h0), (f1, h1), (f1, h1)])
    mol_ret, v_ret, _ = gentlest_ascent_search(
        ora_a, mol0, seed_cart_dir=e0.reshape(4, 3), n_steps=3, grad_tol_eh_bohr=1.0e-5
    )
    assert v_ret is not None
    np.testing.assert_allclose(mol_ret.coords_ang, x0, atol=1.0e-12)
    assert abs(float(np.dot(v_ret.ravel(), e0))) > 1.0 - 1.0e-8

    # Subtest B: step 0 has higher g_rms (0.02) and rayleigh < 0; step 1 has tiny g_rms (1e-4)
    # at a local minimum (rayleigh > 0). prefer_negative_curvature=True must return step 0!
    h_min = 0.50 * np.eye(12)
    f_sad = (0.02 * e0).reshape(4, 3)
    f_min = (1.0e-4 * e0).reshape(4, 3)
    mol_pref, v_pref, _ = gentlest_ascent_search(
        _ScriptedGADOracle([(f_sad, h0), (f_min, h_min)]),
        mol0,
        seed_cart_dir=e0.reshape(4, 3),
        n_steps=2,
        grad_tol_eh_bohr=1.0e-3,
        prefer_negative_curvature=True,
    )
    np.testing.assert_allclose(mol_pref.coords_ang, x0, atol=1.0e-12)
    assert v_pref is not None and abs(float(np.dot(v_pref.ravel(), e0))) > 1.0 - 1.0e-8

    # With prefer_negative_curvature=False, GAD returns the lower-g_rms step 1 point
    mol_nopref, _, _ = gentlest_ascent_search(
        _ScriptedGADOracle([(f_sad, h0), (f_min, h_min)]),
        mol0,
        seed_cart_dir=e0.reshape(4, 3),
        n_steps=2,
        grad_tol_eh_bohr=1.0e-3,
        prefer_negative_curvature=False,
    )
    assert float(np.max(np.abs(mol_nopref.coords_ang - x0))) > 1.0e-4


def test_bidirectional_descent_skips_converged_branch_and_lbfgs_finish() -> None:
    z = np.array([1, 1], dtype=np.int32)
    ts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float64)
    v1 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    mol_ts = MoleculeInput(z, ts, charge=0.0, uhf=0)

    class _AsymBranchOracle:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.neg_calls = 0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            _ = want_forces
            self.batch_sizes.append(len(molecules))
            energies = []
            forces = []
            for m in molecules:
                x1 = float(m.coords_ang[1, 0])
                if x1 >= 1.5:
                    # +v1 branch: immediately converged on step 1
                    energies.append(-1.0)
                    forces.append(np.zeros((2, 3), dtype=np.float64))
                else:
                    # -v1 branch: stays active for 5 steps
                    self.neg_calls += 1
                    energies.append(-0.5 - 0.05 * self.neg_calls)
                    f = np.zeros((2, 3), dtype=np.float64)
                    if self.neg_calls < 5:
                        f[1, 0] = -0.05
                    forces.append(f)
            return OracleBatchResult(
                energies_eh=np.asarray(energies, dtype=np.float64),
                forces_eh_bohr=forces,
                converged=np.ones(len(molecules), dtype=bool),
                s2_expectation=np.zeros(len(molecules), dtype=np.float64),
                calls_consumed=len(molecules),
            )

    ora = _AsymBranchOracle()
    _, _, _, _, n_ev = _run_bidirectional_descent(
        ora, mol_ts, v1, n_steps=10, grad_tol_eh_bohr=5.0e-3  # type: ignore[arg-type]
    )
    assert ora.batch_sizes == [2, 1, 1, 1, 1]
    assert n_ev == 6

    # L-BFGS endpoint finish runs cleanly and lowers gradient on a harmonic saddle
    rec, h_ora, _ = _make_step(seed=0, pert=0.0)
    mt = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)
    _, _, evecs, _, ok_h, _ = compute_exact_hessian_mw(h_ora, mt)
    assert ok_h
    inv_sm3 = 1.0 / np.repeat(np.sqrt(atomic_masses_au(rec.atomic_numbers)), 3)
    vc = (evecs[:, 0] * inv_sm3).reshape(-1, 3)
    vc /= np.linalg.norm(vc)
    rp_sd, _, _, _, ev_sd = _run_bidirectional_descent(h_ora, mt, vc, n_steps=3, lbfgs_finish_steps=0)
    rp_lb, _, _, _, ev_lb = _run_bidirectional_descent(
        h_ora, mt, vc, n_steps=3, lbfgs_finish_steps=15, lbfgs_grad_tol_eh_bohr=1.0e-3
    )
    _, f_sd, _, _ = h_ora.evaluate_one(MoleculeInput(rec.atomic_numbers, rp_sd, charge=0.0, uhf=0))
    _, f_lb, _, _ = h_ora.evaluate_one(MoleculeInput(rec.atomic_numbers, rp_lb, charge=0.0, uhf=0))
    assert f_sd is not None and f_lb is not None
    assert float(np.sqrt(np.mean(f_lb * f_lb))) <= float(np.sqrt(np.mean(f_sd * f_sd)))
    assert ev_lb >= ev_sd


def test_saddle_verifier_stationary_gate_full_fd_and_kekule_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    rec, ora, _ = _make_step(seed=0, pert=0.0)
    mol_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=0.0, uhf=0)
    mol_ts_exact = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)
    # Small perturbation along reaction/perp so gradient > 2.5 mEh/bohr while still index-1 one_R
    pert = np.zeros_like(rec.ts_coords_ang)
    pert[0, 0] = 0.04
    mol_ts_pert = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang + pert, charge=0.0, uhf=0)

    v_open = MatrixFreeSaddleVerifier(ora, use_exact_hessian=True, require_stationary_grad=False)
    r_exact = v_open.verify_single_ended(mol_ts_exact, mol_r)
    assert r_exact.status == "verified_one_R" and r_exact.stationary_ok is True
    assert r_exact.ts_grad_rms_eh_bohr == pytest.approx(r_exact.grad_rms_eh_bohr)
    assert r_exact.ts_grad_max_eh_bohr == pytest.approx(r_exact.grad_max_eh_bohr)

    v_strict = MatrixFreeSaddleVerifier(ora, use_exact_hessian=True, require_stationary_grad=True)
    r_pert = v_strict.verify_single_ended(mol_ts_pert, mol_r)
    if r_pert.grad_rms_eh_bohr > 2.5e-3 or r_pert.grad_max_eh_bohr > 5.0e-3:
        assert r_pert.stationary_ok is False
        assert r_pert.status in ("non_stationary", "non_index1", "index1_no_R", "index1_both_R")
        assert r_pert.reward <= 0.0

    # full_fd_hessian_max_atoms dispatches to exact_numerical_hessian_modes
    called_exact: list[int] = []
    orig_exact = saddle_mod.exact_numerical_hessian_modes

    def _spy_exact(*a: Any, **kw: Any):
        called_exact.append(1)
        return orig_exact(*a, **kw)

    monkeypatch.setattr(saddle_mod, "exact_numerical_hessian_modes", _spy_exact)
    MatrixFreeSaddleVerifier(ora, full_fd_hessian_max_atoms=10, check_irc=False).verify_single_ended(
        mol_ts_exact, mol_r
    )
    assert len(called_exact) == 1

    # _compute_product_be calls compute_kekule_be_matrix when present, falls back when absent
    seen_kw: list[dict[str, Any]] = []
    z = np.array([6, 8], dtype=np.int32)
    coords = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    adj = np.array([[0, 1], [1, 0]], dtype=np.int8)
    sentinel = np.array([[2.0, 2.0], [2.0, 4.0]], dtype=np.float32)

    def _fake_kekule(z_in, *, coords_ang=None, adj=None, charge=0, uhf=0):
        seen_kw.append({"charge": charge, "uhf": uhf, "has_coords": coords_ang is not None})
        return sentinel, "fake_kekule"

    monkeypatch.setattr(geom_mod, "compute_kekule_be_matrix", _fake_kekule, raising=False)
    out = _compute_product_be(z, coords, adj, charge=0.0, uhf=1)
    assert np.array_equal(out, sentinel)
    assert seen_kw == [{"charge": 0, "uhf": 1, "has_coords": True}]

    monkeypatch.delattr(geom_mod, "compute_kekule_be_matrix", raising=False)
    fb = _compute_product_be(z, coords, adj, charge=0.0, uhf=1)
    assert fb.dtype == np.float32 and fb.shape == (2, 2)


# ---------------------------------------------------------------------------
# 2. qct/dynamics.py & certify.py bugfixes + prfo_v4
# ---------------------------------------------------------------------------


def test_qct_prfo_failed_scf_spin_contamination_nan() -> None:
    class _FailInitOracle:
        def evaluate_one(self, mol: MoleculeInput, *, want_forces: bool = True):
            _ = (mol, want_forces)
            return float("nan"), None, False, float("nan")

    mol = MoleculeInput(
        np.array([8, 1], dtype=np.int32),
        np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]),
        charge=0.0,
        uhf=1,
    )
    res = prfo_optimize_saddle(_FailInitOracle(), mol)  # type: ignore[arg-type]
    assert res.converged is False
    assert np.isnan(res.spin_contamination)


def test_prfo_v4_trust_region_rejection_and_convergence() -> None:
    rec, base_ora, _ = _make_step(seed=0, pert=0.08)
    rng = np.random.default_rng(7)
    x_start = rec.ts_coords_ang + rng.normal(0.0, 0.07, size=rec.ts_coords_ang.shape)
    mol_init = MoleculeInput(rec.atomic_numbers, x_start, charge=0.0, uhf=0)

    # Wrap oracle to inject a one-time huge spike on the very first trial step (> 0.04 bohr from start)
    an_ora = _AnalyticWrapperOracle(base_ora)
    spikes = {"fired": False, "rejected_calls": 0}
    orig_eval_one = an_ora.evaluate_one

    def _spiked_eval(mol: MoleculeInput, *, want_forces: bool = True):
        e, f, ok, s2 = orig_eval_one(mol, want_forces=want_forces)
        disp_b = float(np.max(np.linalg.norm((mol.coords_ang - x_start) * BOHR_PER_ANGSTROM, axis=1)))
        if (not spikes["fired"]) and disp_b > 0.04 and f is not None:
            spikes["fired"] = True
            spikes["rejected_calls"] += 1
            return e + 2.5, f * 10.0, True, s2
        return e, f, ok, s2

    an_ora.evaluate_one = _spiked_eval  # type: ignore[method-assign]
    res, _ = _prfo_optimize_saddle_pluggable(
        an_ora,  # type: ignore[arg-type]
        mol_init,
        hessian_method="analytic",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=True,
        max_steps=40,
        grad_rms_tol=1.0e-3,
        grad_max_tol=2.5e-3,
        trust_bohr_init=0.12,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo_v4",
        final_hessian_on_fail=False,
    )
    assert spikes["fired"] is True
    assert res.converged is True
    assert res.is_index1_saddle is True
    assert res.optimizer == "prfo_v4"
    assert np.isfinite(res.init_grad_rms_eh_bohr)
    assert np.isfinite(res.min_grad_rms_eh_bohr)
    assert res.final_grad_rms_eh_bohr == pytest.approx(res.grad_rms_eh_bohr)
    assert res.min_grad_rms_eh_bohr <= res.init_grad_rms_eh_bohr

    # Subtest B: when ALL 4 trials (bt=0..3) spike (> 2*rms_f), prfo_v4 MUST reject and keep pos_b unchanged
    an_all = _AnalyticWrapperOracle(base_ora)
    orig_eval_all = an_all.evaluate_one
    trial_count = {"n": 0}

    def _always_spike_eval(mol: MoleculeInput, *, want_forces: bool = True):
        e, f, ok, s2 = orig_eval_all(mol, want_forces=want_forces)
        disp_b = float(np.max(np.linalg.norm((mol.coords_ang - x_start) * BOHR_PER_ANGSTROM, axis=1)))
        if disp_b > 1.0e-12 and f is not None:
            trial_count["n"] += 1
            return e + 5.0, f * 10.0, True, s2
        return e, f, ok, s2

    an_all.evaluate_one = _always_spike_eval  # type: ignore[method-assign]
    res_rej, _ = _prfo_optimize_saddle_pluggable(
        an_all,  # type: ignore[arg-type]
        mol_init,
        hessian_method="analytic",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=True,
        max_steps=10,
        grad_rms_tol=1.0e-3,
        grad_max_tol=2.5e-3,
        trust_bohr_init=0.12,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo_v4",
        final_hessian_on_fail=False,
    )
    assert trial_count["n"] == 4
    assert res_rej.converged is False
    np.testing.assert_allclose(res_rej.coords_ang, x_start, atol=1.0e-12)

    # Subtest C: near-zero dE_pred with negative rho (-1.0) on a clean gradient-reducing step is accepted on bt=0
    an_cancel = _AnalyticWrapperOracle(base_ora)
    orig_eval_c = an_cancel.evaluate_one
    e0_c, f0_c, _, _ = base_ora.evaluate_one(mol_init)
    assert f0_c is not None
    c_calls = {"n": 0}

    def _cancel_eval(mol: MoleculeInput, *, want_forces: bool = True):
        disp_b = float(np.max(np.linalg.norm((mol.coords_ang - x_start) * BOHR_PER_ANGSTROM, axis=1)))
        if disp_b > 1.0e-12:
            c_calls["n"] += 1
            # Huge energy mismatch (|rho| >> 5.0) while cutting gradient RMS by 10x -> exercises rho_wild override
            return float(e0_c) + 1.0e3, f0_c * 0.1, True, 0.0
        return orig_eval_c(mol, want_forces=want_forces)

    an_cancel.evaluate_one = _cancel_eval  # type: ignore[method-assign]
    res_c, _ = _prfo_optimize_saddle_pluggable(
        an_cancel,  # type: ignore[arg-type]
        mol_init,
        hessian_method="analytic",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=True,
        max_steps=1,
        grad_rms_tol=1.0e-6,
        grad_max_tol=1.0e-6,
        trust_bohr_init=0.12,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo_v4",
        final_hessian_on_fail=False,
    )
    assert c_calls["n"] == 1
    assert float(np.max(np.abs(res_c.coords_ang - x_start))) > 1.0e-6


def test_final_hessian_on_fail_skips_wasted_hessian() -> None:
    rec, base_ora, _ = _make_step(seed=0, pert=0.0)
    # Large perturbation so 1 step cannot converge
    pert_far = np.zeros_like(rec.ts_coords_ang)
    pert_far[0] = np.array([0.18, -0.12, 0.09])
    mol_far = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang + pert_far, charge=0.0, uhf=0)

    ora_skip = _AnalyticWrapperOracle(base_ora)
    r_skip, _ = _prfo_optimize_saddle_pluggable(
        ora_skip,  # type: ignore[arg-type]
        mol_far,
        hessian_method="analytic",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=True,
        max_steps=1,
        grad_rms_tol=1.0e-4,
        grad_max_tol=2.0e-4,
        trust_bohr_init=0.05,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo_v4",
        final_hessian_on_fail=False,
    )
    assert r_skip.converged is False
    assert r_skip.is_index1_saddle is False
    assert r_skip.freqs_cm1.size == 0
    assert ora_skip.n_hessian_calls == 1

    ora_keep = _AnalyticWrapperOracle(base_ora)
    r_keep, _ = _prfo_optimize_saddle_pluggable(
        ora_keep,  # type: ignore[arg-type]
        mol_far,
        hessian_method="analytic",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=True,
        max_steps=1,
        grad_rms_tol=1.0e-4,
        grad_max_tol=2.0e-4,
        trust_bohr_init=0.05,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo",
        final_hessian_on_fail=True,
    )
    assert r_keep.converged is False
    assert ora_keep.n_hessian_calls == 2


def test_verify_endpoint_hessians_false_and_rerouted_certification() -> None:
    # Match test_v3_dft_and_certify.py:262 (unperturbed TS; make_synthetic_dataset(seed=0) is nearly
    # planar with signed volume ~0.036 A^3, so unaligned Gaussian jitter leaves a tiny flat torsion).
    rec, base_ora, step = _make_step(seed=0, pert=0.0)
    cert = certify_step_full_dft(base_ora, step, max_prfo_steps=20, irc_steps=20, verify_endpoint_hessians=False)
    assert cert.passed_full_certification is True
    assert cert.failure_reason is None
    assert cert.endpoint_hessians_verified is False
    assert cert.r_is_minimum is None and cert.p_is_minimum is None
    assert cert.r_min_nu1_cm1 is None and cert.p_min_nu1_cm1 is None

    # product_mismatch with certify_rerouted_endpoints=True records rerouted_certified
    # WITHOUT flipping passed_full_certification!
    bad_p = replace(step, p_coords_ang=rec.p_coords_ang * 5.0)
    an_ora = _AnalyticWrapperOracle(base_ora)
    c_rr = certify_step_full_dft(
        an_ora,  # type: ignore[arg-type]
        bad_p,
        max_prfo_steps=20,
        irc_steps=20,
        hessian_method="analytic",
        expected_track="gpu4pyscf",
        verify_endpoint_hessians=True,
        certify_rerouted_endpoints=True,
    )
    assert c_rr.irc_label == "one_R" and c_rr.irc_connects_discovered_p is False
    assert c_rr.passed_full_certification is False
    assert c_rr.failure_reason == "product_mismatch"
    assert c_rr.rerouted_certified is True
    assert c_rr.r_is_minimum is True and c_rr.p_is_minimum is True


# ---------------------------------------------------------------------------
# 3. geometric_tric engine adapter contract (mocked + optional real smoke)
# ---------------------------------------------------------------------------


def _install_fake_geometric(monkeypatch: pytest.MonkeyPatch, run_fn: Any) -> None:
    pkg = types.ModuleType("geometric")
    eng_mod = types.ModuleType("geometric.engine")
    err_mod = types.ModuleType("geometric.errors")
    mol_mod = types.ModuleType("geometric.molecule")
    opt_mod = types.ModuleType("geometric.optimize")

    class _FakeEngine:
        def __init__(self, molecule: Any) -> None:
            self.M = molecule

    class _FakeGeometricError(Exception):
        pass

    class _FakeEngineError(_FakeGeometricError):
        pass

    class _FakeNotConvError(_FakeGeometricError):
        pass

    class _FakeMolecule:
        def __init__(self) -> None:
            self.elem: list[str] = []
            self.xyzs: list[np.ndarray] = []

        def build_topology(self) -> None:
            pass

    eng_mod.Engine = _FakeEngine  # type: ignore[attr-defined]
    err_mod.Error = _FakeGeometricError  # type: ignore[attr-defined]
    err_mod.EngineError = _FakeEngineError  # type: ignore[attr-defined]
    err_mod.GeomOptNotConvergedError = _FakeNotConvError  # type: ignore[attr-defined]
    pkg.errors = err_mod  # type: ignore[attr-defined]
    mol_mod.Molecule = _FakeMolecule  # type: ignore[attr-defined]
    opt_mod.run_optimizer = run_fn  # type: ignore[attr-defined]

    for name, mod in [
        ("geometric", pkg),
        ("geometric.engine", eng_mod),
        ("geometric.errors", err_mod),
        ("geometric.molecule", mol_mod),
        ("geometric.optimize", opt_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def test_geometric_tric_engine_adapter_contract_and_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    rec, base_ora, step = _make_step(seed=0, pert=0.04)
    mol_init = MoleculeInput(rec.atomic_numbers, step.ts_coords_ang, charge=0.0, uhf=0)
    captured: dict[str, Any] = {}

    def _fake_run_optimizer(**kw: Any) -> Any:
        captured["kwargs"] = dict(kw)
        hess_arg = str(kw["hessian"])
        assert hess_arg.startswith("file:")
        captured["hess_file_mat"] = np.loadtxt(hess_arg[5:])
        eng = kw["customengine"]
        # Step 0 at exact initial coords (Bohr): must reuse cached E/F with 0 extra oracle calls
        r0 = eng.calc_new((step.ts_coords_ang * BOHR_PER_ANGSTROM).ravel(), kw["prefix"] + ".tmp")
        captured["r0"] = r0
        captured["extra_after_r0"] = eng.extra_calls
        # Step 1 jumps directly to exact TS (Bohr)
        r1 = eng.calc_new((rec.ts_coords_ang * BOHR_PER_ANGSTROM).ravel(), kw["prefix"] + ".tmp")
        captured["r1"] = r1
        return types.SimpleNamespace(xyzs=[step.ts_coords_ang.copy(), rec.ts_coords_ang.copy()])

    _install_fake_geometric(monkeypatch, _fake_run_optimizer)
    an_ora = _AnalyticWrapperOracle(base_ora)
    res, m_used = _geometric_tric_optimize_saddle(
        an_ora,  # type: ignore[arg-type]
        mol_init,
        hessian_method="analytic",
        max_steps=40,
        final_hessian_on_fail=False,
    )
    assert res.converged is True
    assert res.is_index1_saddle is True
    assert res.optimizer == "geometric_tric"
    assert m_used == "mock_analytic"
    assert captured["kwargs"]["transition"] is True
    assert captured["kwargs"]["coordsys"] == "tric"
    assert captured["kwargs"]["frequency"] is False
    assert captured["kwargs"]["convergence_drms"] == pytest.approx(1.0e-1)
    assert captured["kwargs"]["convergence_dmax"] == pytest.approx(2.0e-1)
    assert captured["kwargs"]["convergence_energy"] == pytest.approx(1.0e-2)
    assert captured["extra_after_r0"] == 0
    # Verify Hessian written is exact (3N, 3N) Cartesian Eh/bohr^2
    h_ref = _AnalyticWrapperOracle(base_ora).compute_hessian_cart(mol_init).hessian_cart_eh_bohr2
    assert h_ref is not None
    np.testing.assert_allclose(captured["hess_file_mat"], h_ref, atol=1.0e-10)
    # Verify Bohr -> Angstrom and gradient = -forces sign at step 1
    e_ts, f_ts, _, _ = base_ora.evaluate_one(MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0))
    assert f_ts is not None
    assert captured["r1"]["energy"] == pytest.approx(e_ts)
    np.testing.assert_allclose(captured["r1"]["gradient"], (-f_ts).ravel(), atol=1.0e-12)
    assert an_ora.n_hessian_calls == 2  # initial + final verification ONLY (no 6N FD!)

    # Budget exhaustion inside calc_new returns budget_exhausted=True cleanly
    tiny_ora = _AnalyticWrapperOracle(base_ora, max_calls=2)  # 1 initial E/F + 1 initial Hessian -> fails on step 1
    cert_b = certify_step_full_dft(
        tiny_ora,  # type: ignore[arg-type]
        step,
        hessian_method="analytic",
        expected_track="gpu4pyscf",
        optimizer="geometric_tric",
    )
    assert cert_b.budget_exhausted is True
    assert cert_b.passed_full_certification is False

    # Missing geometric fails closed with RuntimeError (zero silent fallback)
    monkeypatch.setitem(sys.modules, "geometric", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "geometric.engine", None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="geometric"):
        _geometric_tric_optimize_saddle(
            _AnalyticWrapperOracle(base_ora),  # type: ignore[arg-type]
            mol_init,
            hessian_method="analytic",
        )


def test_geometric_tric_real_smoke_if_installed() -> None:
    pytest.importorskip("geometric")
    # Strongly non-planar 4-atom H-transfer saddle (matches test_v3_saddle_and_mode.py convention)
    # so all 6 pairwise distances span the 6 internal DoFs with strictly positive nu2 (no near-planar
    # degenerate torsion from make_synthetic_dataset).
    z = np.array([6, 1, 8, 9], dtype=np.int32)
    r = np.array(
        [[-1.50, 0.00, 0.00], [-0.45, 0.45, 0.25], [1.45, 0.05, -0.10], [-2.10, -1.05, 0.85]],
        dtype=np.float64,
    )
    p = np.array(
        [[-1.55, -0.02, 0.02], [0.52, 0.35, -0.15], [1.42, 0.04, -0.06], [-2.15, -1.08, 0.88]],
        dtype=np.float64,
    )
    ts = 0.5 * (r + p)
    rng = np.random.default_rng(19)
    ts_pert = ts + rng.normal(0.0, 0.02, size=ts.shape)
    base_ora = HarmonicSaddleMockOracle(r, ts, p, barrier_eh=0.04, k_perp_eh_bohr2=0.35)
    an_ora = _AnalyticWrapperOracle(base_ora)
    res, _ = _geometric_tric_optimize_saddle(
        an_ora,  # type: ignore[arg-type]
        MoleculeInput(z, ts_pert, charge=0.0, uhf=1),
        hessian_method="analytic",
        max_steps=30,
        final_hessian_on_fail=False,
    )
    assert res.converged is True and res.is_index1_saddle is True and res.nu2_cm1 > 20.0
    assert an_ora.n_hessian_calls == 2


# ---------------------------------------------------------------------------
# 4. v3_2_blind_dft_audit v4 flags & v4_0_optts_solver_bench helpers
# ---------------------------------------------------------------------------


def test_v4_bench_blinding_selection_and_merge_split(tmp_path: Path) -> None:
    bench = _load_script("v4_0_optts_solver_bench_mod", "scripts/v4_0_optts_solver_bench.py")

    # Reject mapping_key filename & uuid_to_members payload
    mk = tmp_path / "v3_1_arm_mapping_key.json"
    mk.write_text('{"schema": "blind-quantum-audit-queue/v1", "candidates": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="mapping_key"):
        bench.load_anon_queue(mk)

    bad_q = tmp_path / "queue.json"
    bad_q.write_text(
        json.dumps({"schema": "blind-quantum-audit-queue/v1", "uuid_to_members": {}, "candidates": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden"):
        bench.load_anon_queue(bad_q)

    # Quartile stratified selection across 20 NC rows + 2 pass sanity
    q_map = {f"u{i:02d}": {"candidate_uuid": f"u{i:02d}"} for i in range(24)}
    v_map: dict[str, dict[str, Any]] = {}
    for i in range(20):
        v_map[f"u{i:02d}"] = {
            "candidate_uuid": f"u{i:02d}",
            "failure_reason": "optts_non_converged",
            "passed_full_certification": False,
            "ts_grad_rms_meh": 1.0 + 0.5 * i,
        }
    for i in range(20, 24):
        v_map[f"u{i:02d}"] = {
            "candidate_uuid": f"u{i:02d}",
            "failure_reason": None,
            "passed_full_certification": True,
            "priority_rank": i,
            "ts_grad_rms_meh": 0.4,
        }
    sel = bench.select_replay_candidates(v_map, q_map, max_candidates=8, selection="quartiles", n_pass_sanity=2)
    nc_sel = [s for s in sel if s["group"] == "nc_replay"]
    ps_sel = [s for s in sel if s["group"] == "pass_sanity"]
    assert len(nc_sel) == 8 and len(ps_sel) == 2
    assert {s["bin"] for s in nc_sel} == {"Q1", "Q2", "Q3", "Q4"}

    # Channel merge/split counts:
    # parent r0: (0,1) A,B -> A,A (merge); (2,3) C,C -> C,D (split)
    early = [
        {"reactant_id": "r0", "proposal_idx": 0, "status": "verified_one_R", "channel_key": "A", "has_bridging_h": True},
        {"reactant_id": "r0", "proposal_idx": 1, "status": "verified_one_R", "channel_key": "B", "has_bridging_h": False},
        {"reactant_id": "r0", "proposal_idx": 2, "status": "verified_one_R", "channel_key": "C", "has_bridging_h": False},
        {"reactant_id": "r0", "proposal_idx": 3, "status": "verified_one_R", "channel_key": "C", "has_bridging_h": False},
    ]
    late = [
        {"reactant_id": "r0", "proposal_idx": 0, "status": "verified_one_R", "channel_key": "A", "has_bridging_h": False},
        {"reactant_id": "r0", "proposal_idx": 1, "status": "verified_one_R", "channel_key": "A", "has_bridging_h": False},
        {"reactant_id": "r0", "proposal_idx": 2, "status": "verified_one_R", "channel_key": "C", "has_bridging_h": False},
        {"reactant_id": "r0", "proposal_idx": 3, "status": "verified_one_R", "channel_key": "D", "has_bridging_h": False},
    ]
    ms = bench.compute_channel_merge_split(early, late)
    assert ms["merged_count"] == 1
    assert ms["split_count"] == 1
    assert ms["stayed_diff"] == 4
    assert ms["bridging_h_resolved"] == 1
    assert ms["reassigned_channel"] == 2

    # Refuse mixing density_fit=True with density_fit=False archived verdicts
    q_ok = tmp_path / "anon_q.json"
    v_ok = tmp_path / "anon_v.json"
    q_ok.write_text(json.dumps({"schema": "blind-quantum-audit-queue/v1", "candidates": []}), encoding="utf-8")
    v_ok.write_text(json.dumps({"resume_fingerprint": {"density_fit": False}, "verdicts": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="density-fit"):
        bench.main(
            [
                "--mode",
                "dft_replay",
                "--queue-json",
                str(q_ok),
                "--verdicts-json",
                str(v_ok),
                "--density-fit",
                "--reuse-cached-prfo",
                "--solvers",
                "prfo,prfo_v4",
                "--dry-run",
            ]
        )


def test_v3_2_audit_v4_cli_flags_and_rerouted_endpoints() -> None:
    audit_mod = _load_script("v3_2_blind_dft_audit_v4_mod", "scripts/v3_2_blind_dft_audit.py")
    ap = audit_mod.build_arg_parser()
    ns_def = ap.parse_args([])
    assert ns_def.optimizer == "prfo"
    assert ns_def.no_final_hessian_on_fail is False
    assert ns_def.certify_rerouted_endpoints is False
    ns_v4 = ap.parse_args(["--optimizer", "prfo_v4", "--no-final-hessian-on-fail", "--certify-rerouted-endpoints"])
    assert ns_v4.optimizer == "prfo_v4"
    assert ns_v4.no_final_hessian_on_fail is True
    assert ns_v4.certify_rerouted_endpoints is True

    # Default resume fingerprint omits v4 keys (preserving v3 checkpoints); non-default adds them
    fp_v3 = audit_mod.make_resume_fingerprint(
        queue_sha256="a", track="gpu4pyscf", method="wb97x/def2-svp", basis="def2-svp",
        hessian_method="analytic", lanczos_m=10, connectivity_steps=48,
    )
    assert "optimizer" not in fp_v3 and "certify_rerouted_endpoints" not in fp_v3 and "final_hessian_on_fail" not in fp_v3
    fp_v4 = audit_mod.make_resume_fingerprint(
        queue_sha256="a", track="gpu4pyscf", method="wb97x/def2-svp", basis="def2-svp",
        hessian_method="analytic", lanczos_m=10, connectivity_steps=48,
        optimizer="geometric_tric", final_hessian_on_fail=False, certify_rerouted_endpoints=True,
    )
    assert fp_v4["optimizer"] == "geometric_tric"
    assert fp_v4["final_hessian_on_fail"] is False
    assert fp_v4["certify_rerouted_endpoints"] is True

    # certify_rerouted_endpoints=True certifies endpoints for product_mismatch without flipping passed
    rec, base_ora, _ = _make_step(seed=0, pert=0.0)
    z = rec.atomic_numbers
    cand = {
        "candidate_uuid": "00000000-0000-4000-8000-000000009999",
        "reactant_id": "rxn_rr",
        "atomic_numbers": [int(x) for x in z.tolist()],
        "charge": 0.0,
        "uhf": 0,
        "r_coords_ang": rec.r_coords_ang.tolist(),
        "ts_coords_ang": rec.ts_coords_ang.tolist(),
        "p_coords_ang": (rec.p_coords_ang * 5.0).tolist(),  # mismatched expected product
    }
    an_ora = _AnalyticWrapperOracle(base_ora)
    v_rr = audit_mod.audit_single_candidate(
        an_ora,  # type: ignore[arg-type]
        cand,
        expected_track="gpu4pyscf",
        priority_rank=0,
        shard_idx=0,
        hessian_method="analytic",
        optimizer="prfo_v4",
        certify_rerouted_endpoints=True,
    )
    assert v_rr["passed_full_certification"] is False
    assert v_rr["failure_reason"] == "product_mismatch"
    assert v_rr["rerouted_certified"] is True
    assert v_rr["r_is_minimum"] is True and v_rr["p_is_minimum"] is True
