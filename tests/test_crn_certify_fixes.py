"""Regression tests for CRN schema unification, certification hardening, and PR #15/#16 fixes.

Strictly torch-free at top level so all tests run cleanly in minimal QC environments as
well as full development environments.

Covers:
1. Unified ``ElementaryStep`` identity across ``crn`` modules + lossless v2/v4 JSON round-trip.
2. Torch-free CRN package imports & complete decoupling of ``crn/explorer.py`` from ``rlvr/trainer.py``.
3. PR #15 P0-3: 10-atom ``(-800, -120) cm^-1`` quadratic counterexample + fail-closed truncated
   Lanczos curvature gate (``curvature_unconfirmed=True`` blocks ``is_index1_saddle`` and
   ``passed_full_certification`` for both TS and endpoints, while full-space ``m >= d_int`` passes).
4. ``ts_nu2_min_cm1`` propagation across all P-RFO paths (including ``prfo`` + ``fd`` fast-path).
5. Diatomic (``len(freqs_cm1) == 1``, ``d_int == 1``) saddle/minimum support.
6. Step-vs-call ``rem_left`` fix in ``bidirectional_endpoint_connectivity_direction``.
7. Rerouted endpoint certification strictly separated from original-product strict fidelity.
8. PR #16: ``compute_root_reachable_strict_subgraph`` (2 failed root-incident edges -> 0 reachable
   strictly certified steps + connected multi-hop BFS + rerouted/unconfirmed exclusion).
9. PR #16: Common-reference vs local-reference ``compute_eyring_branching`` divergence
   (``99.48%`` local vs ``51.14%`` common on ``graph_5f``, ``45.25%`` vs ``1.25%`` on ``graph_b6``).
10. ``explorer.py`` ``bar_rev >= min_barrier_kcal`` admission gate & ``verifier.to_worker_kwargs()``.
"""
from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import rxnrlvr.crn as crn_pkg
from rxnrlvr.crn import certify as certify_mod
from rxnrlvr.crn import explorer as explorer_mod
from rxnrlvr.crn import geometric_opt as geom_opt_mod
from rxnrlvr.crn import routes as routes_mod
from rxnrlvr.crn import schema as schema_mod
from rxnrlvr.crn.certify import (
    DFTFullCertification,
    ElementaryStep,
    _geometric_tric_optimize_saddle,
    _prfo_optimize_saddle_pluggable,
    bidirectional_endpoint_connectivity_direction,
    certify_step_full_dft,
    is_full_space_curvature,
)
from rxnrlvr.crn.explorer import (
    CRNConfig,
    OpenCRNExplorer,
    _verifier_worker_kwargs,
)
from rxnrlvr.crn.routes import (
    compute_eyring_branching,
    compute_root_reachable_strict_subgraph,
)
from rxnrlvr.data import make_synthetic_dataset
from rxnrlvr.geometry import (
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    canonical_graph_key,
    covalent_adjacency,
)
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    QuantumOracle,
)
from rxnrlvr.qct.dynamics import atomic_masses_au, project_tr_rot_basis
from rxnrlvr.verifier.saddle import VerificationResult

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class _ExactQuadraticOracle(HarmonicSaddleMockOracle):
    """Exact Cartesian quadratic potential around ``x0`` with prescribed internal frequencies."""

    name = "quadratic_mock"
    engine_track = "mock"

    def __init__(self, z: np.ndarray, x0_ang: np.ndarray, freqs_cm1: np.ndarray) -> None:
        self.z = np.asarray(z, dtype=np.int32)
        self.x0_ang = np.asarray(x0_ang, dtype=np.float64).copy()
        self.total_calls = 0
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=PERIODIC_TABLE_ELEMENTS,
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            engine_track="mock",
        )
        mass = atomic_masses_au(self.z)
        self.q_int = project_tr_rot_basis(self.x0_ang * BOHR_PER_ANGSTROM, mass)
        freq_arr = np.asarray(freqs_cm1, dtype=np.float64)
        assert len(freq_arr) == self.q_int.shape[1]
        eig = np.sign(freq_arr) * (freq_arr / AU_TO_CM1) ** 2
        b = self.q_int * np.sqrt(mass).repeat(3)[:, None]
        self.h_cart = (b * eig) @ b.T
        self.h_cart = 0.5 * (self.h_cart + self.h_cart.T)

    def _eval_single(self, coords_ang: np.ndarray) -> tuple[float, np.ndarray]:
        dx_b = (np.asarray(coords_ang, dtype=np.float64) - self.x0_ang).ravel() * BOHR_PER_ANGSTROM
        e = float(0.5 * dx_b @ self.h_cart @ dx_b)
        f = (-self.h_cart @ dx_b).reshape(len(self.z), 3)
        return e, f


def _make_10_atom_quadratic(freqs_cm1: np.ndarray) -> tuple[np.ndarray, np.ndarray, MoleculeInput, _ExactQuadraticOracle]:
    n = 10
    z = np.array([6] * n, dtype=np.int32)
    x0 = np.random.default_rng(42).normal(size=(n, 3)) * 2.0
    mol = MoleculeInput(z, x0, charge=0.0, uhf=0)
    ora = _ExactQuadraticOracle(z, x0, freqs_cm1)
    assert ora.q_int.shape[1] == 24
    return z, x0, mol, ora


# ---------------------------------------------------------------------------
# 1. Unified ElementaryStep & torch-free package boundary
# ---------------------------------------------------------------------------
def test_unified_elementary_step_identity_and_json_roundtrip() -> None:
    assert crn_pkg.ElementaryStep is schema_mod.ElementaryStep
    assert certify_mod.ElementaryStep is schema_mod.ElementaryStep
    assert explorer_mod.ElementaryStep is schema_mod.ElementaryStep
    assert explorer_mod.CRNElementaryStep is schema_mod.ElementaryStep
    assert crn_pkg.compute_eyring_branching is routes_mod.compute_eyring_branching
    assert crn_pkg.compute_root_reachable_strict_subgraph is routes_mod.compute_root_reachable_strict_subgraph
    assert crn_pkg.export_intermediates_records is explorer_mod.export_intermediates_records

    z = np.array([6, 6, 8, 1], dtype=np.int32)
    r = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [-0.6, 0.8, 0.0]])
    ts = r + 0.05
    p = r + 0.2
    v1 = np.array([[0.1, 0.0, 0.0], [-0.1, 0.2, 0.0], [0.0, -0.2, 0.1], [0.0, 0.0, -0.1]])

    step_v4 = ElementaryStep(
        step_id="step_v4_0",
        source_key="graph_r",
        target_key="graph_p",
        channel_key="chan_x",
        generation=2,
        ts_coords_ang=ts,
        r_coords_ang=r,
        p_coords_ang=p,
        ts_energy_eh=-100.1,
        r_energy_eh=-100.15,
        p_energy_eh=-100.18,
        barrier_fwd_kcal=31.375,
        barrier_rev_kcal=50.201,
        nu1_cm1=-620.5,
        nu2_cm1=145.2,
        grad_rms_eh_bohr=4.2e-4,
        charge=0.0,
        uhf=1,
        atomic_numbers=z,
        is_dissociation=True,
        fragment_keys=["frag_rad", "frag_closed"],
        fragment_formulas=["C2H", "O"],
        fragment_charges=[0.0, 0.0],
        fragment_uhfs=[1, 0],
        spin_assignment_status="exact_parity",
        fragment_energies_eh=[-60.05, -40.12],
        cofragment_energy_offset_eh=-40.12,
        source_cofragment_energy_offset_eh=-10.0,
        reverse_step_id="step_v4_rev",
        barrier_consistency_kcal=0.12,
        rxn_energy_consistency_kcal=0.04,
        v1_mw_unit=v1,
    )
    payload = step_v4.to_json_dict()
    rt = certify_mod.ElementaryStep.from_json_dict(payload)
    assert type(rt) is ElementaryStep
    assert rt.is_dissociation is True
    assert rt.fragment_keys == ["frag_rad", "frag_closed"]
    assert rt.fragment_formulas == ["C2H", "O"]
    assert rt.fragment_charges == [0.0, 0.0]
    assert rt.fragment_uhfs == [1, 0]
    assert rt.spin_assignment_status == "exact_parity"
    assert rt.fragment_energies_eh == pytest.approx([-60.05, -40.12])
    assert rt.cofragment_energy_offset_eh == pytest.approx(-40.12)
    assert rt.source_cofragment_energy_offset_eh == pytest.approx(-10.0)
    assert rt.reverse_step_id == "step_v4_rev"
    assert rt.barrier_consistency_kcal == pytest.approx(0.12)
    assert rt.rxn_energy_consistency_kcal == pytest.approx(0.04)
    assert rt.v1_mw_unit is not None
    np.testing.assert_allclose(rt.v1_mw_unit, v1)

    # Legacy v2 payload (omitting all v4 keys) loads cleanly with exact v4 defaults
    v2_keys = {
        "step_id", "source_key", "target_key", "channel_key", "generation",
        "ts_coords_ang", "r_coords_ang", "p_coords_ang", "ts_energy_eh",
        "r_energy_eh", "p_energy_eh", "barrier_fwd_kcal", "barrier_rev_kcal",
        "nu1_cm1", "nu2_cm1", "grad_rms_eh_bohr", "charge", "uhf", "atomic_numbers",
    }
    rt_v2 = ElementaryStep.from_json_dict({k: payload[k] for k in v2_keys})
    assert rt_v2.step_id == "step_v4_0"
    assert rt_v2.is_dissociation is False
    assert rt_v2.fragment_keys == []
    assert rt_v2.spin_assignment_status == "unimolecular"
    assert rt_v2.cofragment_energy_offset_eh == 0.0
    assert rt_v2.reverse_step_id is None
    assert rt_v2.v1_mw_unit is None


def test_crn_package_torch_free_and_decoupled_from_trainer() -> None:
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import rxnrlvr.crn, rxnrlvr.crn.schema, rxnrlvr.crn.geometric_opt, "
        "rxnrlvr.crn.certify, rxnrlvr.crn.routes, rxnrlvr.crn.explorer; "
        "assert hasattr(rxnrlvr.crn, 'compute_root_reachable_strict_subgraph'); "
        "assert hasattr(rxnrlvr.crn, 'compute_eyring_branching'); "
        "assert hasattr(rxnrlvr.crn, 'export_intermediates_records'); "
        "assert rxnrlvr.crn.ElementaryStep is rxnrlvr.crn.explorer.ElementaryStep; "
        "print('CRN_TORCH_FREE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "CRN_TORCH_FREE_OK" in proc.stdout

    # explorer.py must have ZERO imports of rxnrlvr.rlvr.trainer anywhere (top-level or nested)
    tree = ast.parse((REPO_ROOT / "src/rxnrlvr/crn/explorer.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("rxnrlvr.rlvr.trainer")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("rxnrlvr.rlvr.trainer")


# ---------------------------------------------------------------------------
# 2. PR #15 P0-3: Truncated Lanczos fail-closed curvature gate
# ---------------------------------------------------------------------------
def test_pr15_p0_3_10atom_quadratic_truncated_lanczos_fail_closed() -> None:
    # Exact PR #15 counterexample: 10-atom quadratic with true (-800, -120) cm^-1 (index-2!)
    freq_idx2 = np.array([-800.0, *range(200, 2400, 100), -120.0], dtype=float)
    z, x0, mol, ora = _make_10_atom_quadratic(freq_idx2)
    seed_vec = ora.q_int[:, :1]

    res_fd, m_fd = _prfo_optimize_saddle_pluggable(
        ora, mol, hessian_method="fd", hessian_fn=None, seed_hessian_mw=None,
        seed_vecs_mw=seed_vec, n_lanczos=10, use_analytic_hvp=False, grid_response=None,
        max_steps=35, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
        recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0,
    )
    assert m_fd == "fd_central"
    assert res_fd.converged is True
    assert res_fd.freqs_cm1[0] == pytest.approx(-800.0, abs=1.0)
    assert res_fd.freqs_cm1[1] == pytest.approx(-120.0, abs=1.0)
    assert res_fd.is_index1_saddle is False
    assert getattr(res_fd, "curvature_unconfirmed") is False

    # Truncated Lanczos m=10 < d_int=24 returns Ritz (-800, +200), MUST fail closed!
    res_trunc, m_trunc = _prfo_optimize_saddle_pluggable(
        ora, mol, hessian_method="lanczos", hessian_fn=None, seed_hessian_mw=None,
        seed_vecs_mw=seed_vec, n_lanczos=10, use_analytic_hvp=False, grid_response=None,
        max_steps=35, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
        recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0,
    )
    assert m_trunc == "lanczos_fd_hvp"
    assert res_trunc.converged is True
    assert len(res_trunc.freqs_cm1) == 10
    assert res_trunc.freqs_cm1[0] == pytest.approx(-800.0, abs=1.0)
    assert res_trunc.freqs_cm1[1] == pytest.approx(+200.0, abs=1.0)
    assert res_trunc.is_index1_saddle is False
    assert getattr(res_trunc, "curvature_unconfirmed") is True

    # Full-space Lanczos m=24 == d_int=24 confirms full spectrum (-800, -120)
    res_full_l, _ = _prfo_optimize_saddle_pluggable(
        ora, mol, hessian_method="lanczos", hessian_fn=None, seed_hessian_mw=None,
        seed_vecs_mw=seed_vec, n_lanczos=24, use_analytic_hvp=False, grid_response=None,
        max_steps=35, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
        recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0,
    )
    assert len(res_full_l.freqs_cm1) == 24
    assert res_full_l.freqs_cm1[0] == pytest.approx(-800.0, abs=1.0)
    assert res_full_l.freqs_cm1[1] == pytest.approx(-120.0, abs=1.0)
    assert res_full_l.is_index1_saddle is False
    assert getattr(res_full_l, "curvature_unconfirmed") is False

    # End-to-end certify_step_full_dft with truncated Lanczos m=10 -> curvature_unconfirmed=True
    step10 = ElementaryStep(
        step_id="quad10_idx2",
        source_key="R",
        target_key="P",
        channel_key="ch",
        generation=1,
        ts_coords_ang=x0.copy(),
        r_coords_ang=x0.copy(),
        p_coords_ang=x0.copy(),
        ts_energy_eh=0.0,
        r_energy_eh=-0.05,
        p_energy_eh=-0.05,
        barrier_fwd_kcal=30.0,
        barrier_rev_kcal=30.0,
        nu1_cm1=-800.0,
        nu2_cm1=200.0,
        grad_rms_eh_bohr=0.0,
        charge=0.0,
        uhf=0,
        atomic_numbers=z,
    )
    cert_trunc = certify_step_full_dft(
        ora, step10, hessian_method="lanczos", seed_vecs_mw=seed_vec, n_lanczos=10, ts_nu2_min_cm1=0.0
    )
    assert cert_trunc.optts_converged is True
    assert cert_trunc.curvature_unconfirmed is True
    assert cert_trunc.ts_is_index1 is False
    assert cert_trunc.passed_full_certification is False
    assert cert_trunc.rerouted_certified is False
    assert cert_trunc.failure_reason == "curvature_unconfirmed"

    # Even on a TRUE 10-atom index-1 saddle, truncated Lanczos m=10 < 24 MUST still fail closed,
    # while full-space Lanczos m=24 == 24 confirms index-1!
    freq_idx1 = np.array([-800.0, *range(200, 2500, 100)], dtype=float)
    _, _, mol1, ora1 = _make_10_atom_quadratic(freq_idx1)
    res1_trunc, _ = _prfo_optimize_saddle_pluggable(
        ora1, mol1, hessian_method="lanczos", hessian_fn=None, seed_hessian_mw=None,
        seed_vecs_mw=ora1.q_int[:, :1], n_lanczos=10, use_analytic_hvp=False, grid_response=None,
        max_steps=10, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
        recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0,
    )
    assert res1_trunc.is_index1_saddle is False
    assert getattr(res1_trunc, "curvature_unconfirmed") is True

    res1_full, _ = _prfo_optimize_saddle_pluggable(
        ora1, mol1, hessian_method="lanczos", hessian_fn=None, seed_hessian_mw=None,
        seed_vecs_mw=ora1.q_int[:, :1], n_lanczos=24, use_analytic_hvp=False, grid_response=None,
        max_steps=10, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
        recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0,
    )
    assert res1_full.is_index1_saddle is True
    assert getattr(res1_full, "curvature_unconfirmed") is False

    # Direct unit test of is_full_space_curvature helper
    assert is_full_space_curvature(np.zeros(10), 24, "lanczos_fd_hvp") is False
    assert is_full_space_curvature(np.zeros(24), 24, "lanczos_fd_hvp") is True
    assert is_full_space_curvature(np.zeros(24), 24, "fd_central") is True
    assert is_full_space_curvature(np.zeros(24), 24, "seed_hessian_for_prfo") is False


def test_truncated_lanczos_blocks_endpoint_and_rerouted_certification() -> None:
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    ora = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    step = ElementaryStep(
        step_id="ep_trunc",
        source_key="R",
        target_key="P",
        channel_key="ch",
        generation=1,
        ts_coords_ang=rec.ts_coords_ang.copy(),
        r_coords_ang=rec.r_coords_ang.copy(),
        p_coords_ang=rec.p_coords_ang.copy(),
        ts_energy_eh=0.05,
        r_energy_eh=0.0,
        p_energy_eh=0.0,
        barrier_fwd_kcal=31.0,
        barrier_rev_kcal=31.0,
        nu1_cm1=-500.0,
        nu2_cm1=200.0,
        grad_rms_eh_bohr=0.0,
        charge=0.0,
        uhf=0,
        atomic_numbers=rec.atomic_numbers,
    )
    # 4 atoms -> d_int = 6; n_lanczos=2 is truncated -> MUST fail closed
    c_trunc = certify_step_full_dft(ora, step, hessian_method="lanczos", n_lanczos=2, max_prfo_steps=15)
    assert c_trunc.curvature_unconfirmed is True
    assert c_trunc.ts_is_index1 is False
    assert c_trunc.passed_full_certification is False
    assert c_trunc.rerouted_certified is False
    assert c_trunc.failure_reason == "curvature_unconfirmed"

    # Full-space Lanczos n_lanczos=6 == d_int=6 passes cleanly on 4-atom molecule!
    c_full = certify_step_full_dft(ora, step, hessian_method="lanczos", n_lanczos=6, max_prfo_steps=15)
    assert c_full.curvature_unconfirmed is False
    assert c_full.ts_is_index1 is True
    assert c_full.passed_full_certification is True
    assert c_full.rerouted_certified is False

    # Rerouted product with certify_rerouted_endpoints=True stays strictly separated from passed_full_certification
    step_rr = ElementaryStep.from_json_dict({**step.to_json_dict(), "p_coords_ang": (rec.p_coords_ang * 5.0).tolist()})
    c_rr = certify_step_full_dft(
        ora, step_rr, hessian_method="fd", max_prfo_steps=15, certify_rerouted_endpoints=True
    )
    assert c_rr.passed_full_certification is False
    assert c_rr.rerouted_certified is True
    assert c_rr.failure_reason == "product_mismatch"
    assert c_rr.curvature_unconfirmed is False


# ---------------------------------------------------------------------------
# 3. ts_nu2_min_cm1 propagation across ALL P-RFO paths (including prfo + fd)
# ---------------------------------------------------------------------------
def test_ts_nu2_min_cm1_honored_on_prfo_fd_fastpath() -> None:
    z = np.array([6, 1, 8, 9], dtype=np.int32)
    x0 = np.array(
        [[-1.50, 0.00, 0.00], [-0.45, 0.45, 0.25], [1.45, 0.05, -0.10], [-2.10, -1.05, 0.85]],
        dtype=np.float64,
    )
    # Soft second imaginary mode at -10 cm^-1: fails ts_nu2_min_cm1=0.0, passes ts_nu2_min_cm1=-20.0
    ora = _ExactQuadraticOracle(z, x0, np.array([-600.0, -10.0, 200.0, 350.0, 500.0, 700.0]))
    step = ElementaryStep(
        step_id="soft_nu2",
        source_key="R",
        target_key="P",
        channel_key="ch",
        generation=1,
        ts_coords_ang=x0.copy(),
        r_coords_ang=x0.copy(),
        p_coords_ang=x0.copy(),
        ts_energy_eh=0.0,
        r_energy_eh=-0.05,
        p_energy_eh=-0.05,
        barrier_fwd_kcal=30.0,
        barrier_rev_kcal=30.0,
        nu1_cm1=-600.0,
        nu2_cm1=-10.0,
        grad_rms_eh_bohr=0.0,
        charge=0.0,
        uhf=0,
        atomic_numbers=z,
    )

    for opt in ("prfo", "prfo_v4"):
        c_strict = certify_step_full_dft(
            ora, step, optimizer=opt, hessian_method="fd", ts_nu2_min_cm1=0.0, max_prfo_steps=10
        )
        assert c_strict.optts_converged is True
        assert c_strict.ts_nu2_cm1 == pytest.approx(-10.0, abs=1.0)
        assert c_strict.ts_is_index1 is False
        assert c_strict.passed_full_certification is False
        assert c_strict.failure_reason == "non_index1"

        c_loose = certify_step_full_dft(
            ora, step, optimizer=opt, hessian_method="fd", ts_nu2_min_cm1=-20.0, max_prfo_steps=10, irc_steps=4
        )
        assert c_loose.optts_converged is True
        assert c_loose.ts_is_index1 is True


# ---------------------------------------------------------------------------
# 4. Diatomic support (len(freqs_cm1) == 1, d_int == 1)
# ---------------------------------------------------------------------------
def test_diatomic_index1_saddle_and_minimum_support(monkeypatch: pytest.MonkeyPatch) -> None:
    z = np.array([1, 1], dtype=np.int32)
    x0 = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    mol = MoleculeInput(z, x0, charge=0.0, uhf=0)

    ora_ts = _ExactQuadraticOracle(z, x0, np.array([-550.0]))
    assert ora_ts.q_int.shape[1] == 1

    for opt in ("prfo", "prfo_v4"):
        res, _ = _prfo_optimize_saddle_pluggable(
            ora_ts, mol, hessian_method="fd", hessian_fn=None, seed_hessian_mw=None,
            seed_vecs_mw=None, n_lanczos=4, use_analytic_hvp=False, grid_response=None,
            max_steps=10, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
            recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0, optimizer=opt,
        )
        assert res.converged is True
        assert len(res.freqs_cm1) == 1
        assert res.nu1_cm1 == pytest.approx(-550.0, abs=1.0)
        assert res.n_imag == 1
        assert res.is_index1_saddle is True
        assert getattr(res, "curvature_unconfirmed") is False

    # Diatomic minimum (+550 cm^-1) MUST NOT classify as index-1 saddle
    ora_min = _ExactQuadraticOracle(z, x0, np.array([+550.0]))
    res_min, _ = _prfo_optimize_saddle_pluggable(
        ora_min, mol, hessian_method="fd", hessian_fn=None, seed_hessian_mw=None,
        seed_vecs_mw=None, n_lanczos=4, use_analytic_hvp=False, grid_response=None,
        max_steps=10, grad_rms_tol=1.0e-3, grad_max_tol=2.5e-3, trust_bohr_init=0.1,
        recompute_hessian_every=0, eps_bohr=2.0e-3, ts_nu2_min_cm1=0.0, optimizer="prfo",
    )
    assert res_min.converged is True
    assert res_min.is_index1_saddle is False
    assert res_min.n_imag == 0

    # Mocked geometric_tric path also handles diatomics cleanly
    pkg = types.ModuleType("geometric")
    eng_mod = types.ModuleType("geometric.engine")
    err_mod = types.ModuleType("geometric.errors")
    mol_mod = types.ModuleType("geometric.molecule")
    opt_mod = types.ModuleType("geometric.optimize")
    eng_mod.Engine = type("_E", (), {"__init__": lambda self, m: None})  # type: ignore[attr-defined]
    err_mod.Error = type("_Err", (Exception,), {})  # type: ignore[attr-defined]
    err_mod.EngineError = type("_EErr", (err_mod.Error,), {})  # type: ignore[attr-defined]
    err_mod.GeomOptNotConvergedError = type("_NCErr", (err_mod.Error,), {})  # type: ignore[attr-defined]
    pkg.errors = err_mod  # type: ignore[attr-defined]
    mol_mod.Molecule = type("_M", (), {"build_topology": lambda self: None})  # type: ignore[attr-defined]
    opt_mod.run_optimizer = lambda **kw: types.SimpleNamespace(xyzs=[x0.copy()])  # type: ignore[attr-defined]
    for nm, md in [
        ("geometric", pkg), ("geometric.engine", eng_mod), ("geometric.errors", err_mod),
        ("geometric.molecule", mol_mod), ("geometric.optimize", opt_mod),
    ]:
        monkeypatch.setitem(sys.modules, nm, md)

    res_gt, _ = _geometric_tric_optimize_saddle(
        ora_ts, mol, hessian_method="fd", max_steps=10, ts_nu2_min_cm1=0.0
    )
    assert res_gt.converged is True
    assert len(res_gt.freqs_cm1) == 1
    assert res_gt.is_index1_saddle is True
    assert getattr(res_gt, "curvature_unconfirmed") is False
    assert hasattr(geom_opt_mod, "geometric_tric_optimize_saddle")


# ---------------------------------------------------------------------------
# 5. Step-vs-call rem_left fix in bidirectional_endpoint_connectivity_direction
# ---------------------------------------------------------------------------
def test_connectivity_rem_left_tracks_steps_not_oracle_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    z = np.array([1, 1], dtype=np.int32)
    r_ts_bohr = 2.0
    ts_ang = np.array([[0.0, 0.0, 0.0], [r_ts_bohr / BOHR_PER_ANGSTROM, 0.0, 0.0]], dtype=np.float64)
    mode_unit = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64) / np.sqrt(2.0)
    mol_ts = MoleculeInput(z, ts_ang, charge=0.0, uhf=0)

    class _DoubleWellOracle:
        def __init__(self, a: float = 0.050, u_min: float = 0.9) -> None:
            self.a = a
            self.b = a / (u_min ** 2)

        def evaluate_one(self, mol: MoleculeInput, want_forces: bool = True):
            rb = mol.coords_ang * BOHR_PER_ANGSTROM
            diff = rb[1] - rb[0]
            dist = float(np.linalg.norm(diff))
            ehat = diff / max(dist, 1.0e-12)
            u = (dist - r_ts_bohr) / np.sqrt(2.0)
            e = -0.5 * self.a * u * u + 0.25 * self.b * (u ** 4)
            dedu = -self.a * u + self.b * (u ** 3)
            f = np.zeros_like(rb)
            f[1] = -dedu * ehat / np.sqrt(2.0)
            f[0] = +dedu * ehat / np.sqrt(2.0)
            return float(e), (f if want_forces else None), True, 0.0

    ora = _DoubleWellOracle()
    real_lbfgs = certify_mod.relax_minimum_lbfgs
    relax_calls: list[dict[str, Any]] = []

    def _backtracking_early_stop(o: Any, m_in: MoleculeInput, **kw: Any):
        relax_calls.append({"max_steps": kw.get("max_steps"), "coords": m_in.coords_ang.copy()})
        if len(relax_calls) == 1:
            # Simulate 7 L-BFGS steps with 4x backtracking each -> 29 oracle calls (> rem = 26 steps!)
            # stopping early on the flat ridge with g_min = 1.0e-3 > flat_tol = 2.5e-4.
            pos_tiny = m_in.coords_ang + 1.0e-3 * mode_unit
            m_tiny = MoleculeInput(m_in.atomic_numbers, pos_tiny, charge=m_in.charge, uhf=m_in.uhf)
            e_s, _, _, _ = o.evaluate_one(m_tiny, want_forces=True)
            return m_tiny, float(e_s), 1.0e-3, 29
        return real_lbfgs(o, m_in, **kw)

    monkeypatch.setattr(certify_mod, "relax_minimum_lbfgs", _backtracking_early_stop)
    # n_steps = 34 -> rem = max(34 - 8, 8) = 26 steps.
    # Old buggy code: rem_left = max(26 - 29, 0) = 0 -> rescue NEVER triggered (len(relax_calls) == 1)!
    # Fixed code: steps_rel = ceil((29 - 1) / 4) = 7 -> rem_left = 19 > 0 -> rescue escapes ridge!
    _, e_min, g_min, total_calls = bidirectional_endpoint_connectivity_direction(
        ora, mol_ts, mode_unit, +1.0, n_steps=34, e_ts_eh=0.0  # type: ignore[arg-type]
    )
    assert len(relax_calls) >= 2
    assert relax_calls[1]["max_steps"] == 19
    assert (-e_min) * HARTREE_TO_KCAL_MOL > 0.5
    assert g_min <= 1.5e-3
    assert total_calls > 29


# ---------------------------------------------------------------------------
# 6. PR #16: compute_root_reachable_strict_subgraph
# ---------------------------------------------------------------------------
def test_pr16_root_reachable_strict_subgraph_zero_reachable_and_bfs() -> None:
    # Exact reproduction of PR #16's rdb7_rad_p_000576_0 DFT certification graph:
    # 12 audited steps, 6 strictly pass, BOTH root-incident edges fail non_index1 -> 0 reachable!
    root = "graph_df8d72f53314064e"
    pr16_certs = [
        {"step_id": "graph_76_to_graph_e6_ts0", "r_key": "graph_76e4", "p_key": "graph_e6e6", "passed_full_certification": False, "failure_reason": "endpoint_r_not_minimum"},
        {"step_id": "graph_76_to_graph_5f_ts0", "r_key": "graph_76e4", "p_key": "graph_5f0c", "passed_full_certification": True, "failure_reason": None},
        {"step_id": "graph_76_to_graph_4f_ts0", "r_key": "graph_76e4", "p_key": "graph_4ff2", "passed_full_certification": False, "failure_reason": "endpoint_r_not_minimum"},
        {"step_id": "graph_5f_to_graph_49_ts0", "r_key": "graph_5f0c", "p_key": "graph_49d3", "passed_full_certification": True, "failure_reason": None},
        {"step_id": "graph_b6_to_graph_76_ts0", "r_key": "graph_b620", "p_key": "graph_76e4", "passed_full_certification": False, "failure_reason": "endpoint_r_not_minimum"},
        {"step_id": "graph_76_to_graph_b6_ts0", "r_key": "graph_76e4", "p_key": "graph_b620", "passed_full_certification": False, "failure_reason": "endpoint_p_not_minimum"},
        {"step_id": "graph_df_to_graph_76_ts0", "r_key": root, "p_key": "graph_76e4", "passed_full_certification": False, "failure_reason": "non_index1", "ts_nu2_cm1": -25.878292421845945},
        {"step_id": "graph_b6_to_graph_76_ts1", "r_key": "graph_b620", "p_key": "graph_76e4", "passed_full_certification": True, "failure_reason": None},
        {"step_id": "graph_b6_to_graph_36_ts0", "r_key": "graph_b620", "p_key": "graph_364d", "passed_full_certification": True, "failure_reason": None},
        {"step_id": "graph_4f_to_graph_5d_ts0", "r_key": "graph_4ff2", "p_key": "graph_5dcb", "passed_full_certification": True, "failure_reason": None},
        {"step_id": "graph_5f_to_graph_9e_ts0", "r_key": "graph_5f0c", "p_key": "graph_9ef3", "passed_full_certification": True, "failure_reason": None},
        {"step_id": "graph_76_to_graph_df_ts0", "r_key": "graph_76e4", "p_key": root, "passed_full_certification": False, "failure_reason": "non_index1", "ts_nu2_cm1": -22.336403865647554},
    ]
    sub = compute_root_reachable_strict_subgraph(pr16_certs, root)
    assert sub["n_total_steps"] == 12
    assert sub["n_strict_steps_total"] == 6
    assert sub["n_strict_steps_reachable_from_root"] == 0
    assert sub["n_strict_steps_unreachable_from_root"] == 6
    assert sub["reachable_step_ids"] == []
    assert sub["reachable_nodes"] == [root]
    assert sub["max_reachable_depth"] == 0
    assert sub["root_disconnected"] is True
    assert sub["root_incident_total"] == 2
    assert sub["root_incident_failed_count"] == 2
    assert sub["root_incident_all_failed"] is True
    assert sub["warning"] is not None
    assert {f["step_id"] for f in sub["root_incident_failed_steps"]} == {
        "graph_df_to_graph_76_ts0",
        "graph_76_to_graph_df_ts0",
    }

    # Connected multi-hop BFS with ElementaryStep + cert_rows_by_step_id, excluding rerouted & unconfirmed
    z = np.array([6, 1], dtype=np.int32)
    x = np.zeros((2, 3), dtype=np.float64)

    def _mk_step(sid: str, s: str, t: str) -> ElementaryStep:
        return ElementaryStep(
            sid, s, t, f"ch_{sid}", 1, x, x, x, 0.0, -0.05, -0.05, 30.0, 30.0, -500.0, 100.0, 1e-4, 0.0, 0, z
        )

    steps_map = {
        "s_ra": _mk_step("s_ra", "R", "A"),
        "s_ab": _mk_step("s_ab", "A", "B"),
        "s_bc_fail": _mk_step("s_bc_fail", "B", "C"),
        "s_xy_disc": _mk_step("s_xy_disc", "X", "Y"),
        "s_rz_reroute": _mk_step("s_rz_reroute", "R", "Z"),
        "s_rw_unconf": _mk_step("s_rw_unconf", "R", "W"),
    }
    certs_by_id = {
        "s_ra": {"step_id": "s_ra", "passed_full_certification": True, "curvature_unconfirmed": False},
        "s_ab": {"step_id": "s_ab", "passed_full_certification": True, "curvature_unconfirmed": False},
        "s_bc_fail": {"step_id": "s_bc_fail", "passed_full_certification": False, "failure_reason": "non_index1"},
        "s_xy_disc": {"step_id": "s_xy_disc", "passed_full_certification": True, "curvature_unconfirmed": False},
        "s_rz_reroute": {"step_id": "s_rz_reroute", "passed_full_certification": False, "rerouted_certified": True, "failure_reason": "product_mismatch"},
        "s_rw_unconf": {"step_id": "s_rw_unconf", "passed_full_certification": True, "curvature_unconfirmed": True},
    }
    sub2 = compute_root_reachable_strict_subgraph(steps_map, "R", cert_rows_by_step_id=certs_by_id)
    assert sub2["n_strict_steps_total"] == 3  # s_ra, s_ab, s_xy_disc (s_rw_unconf excluded!)
    assert sub2["n_strict_steps_reachable_from_root"] == 2
    assert sub2["reachable_step_ids"] == ["s_ra", "s_ab"]
    assert sub2["unreachable_strict_step_ids"] == ["s_xy_disc"]
    assert sub2["reachable_nodes"] == ["R", "A", "B"]
    assert sub2["node_depths"] == {"R": 0, "A": 1, "B": 2}
    assert sub2["max_reachable_depth"] == 2
    assert sub2["root_disconnected"] is False
    assert sub2["root_incident_all_failed"] is False


# ---------------------------------------------------------------------------
# 7. PR #16: Common-reference vs local-reference Eyring branching divergence
# ---------------------------------------------------------------------------
def test_pr16_eyring_common_reference_vs_local_divergence() -> None:
    # Exact PR #16 two-exit DFT rows from docs/evidence/v4_2_crn_dft_and_optts_replay.json
    src_5f = "graph_5f0c703746451d92"
    src_b6 = "graph_b620b1a1b39eaad7"
    steps = [
        {
            "step_id": "graph_5f_to_graph_49_ts0",
            "r_key": src_5f,
            "p_key": "graph_49d3",
            "r_dft_energy_eh": -247.5478742615869,
            "ts_energy_eh": -247.50842104796675,
            "dft_barrier_fwd_kcal": 24.757265328887804,
        },
        {
            "step_id": "graph_5f_to_graph_9e_ts0",
            "r_key": src_5f,
            "p_key": "graph_9ef3",
            "r_dft_energy_eh": -247.55278827463584,
            "ts_energy_eh": -247.50837800047051,
            "dft_barrier_fwd_kcal": 27.867867784484062,
        },
        {
            "step_id": "graph_b6_to_graph_76_ts1",
            "r_key": src_b6,
            "p_key": "graph_76e4",
            "r_dft_energy_eh": -247.58387834645248,
            "ts_energy_eh": -247.52518928241892,
            "dft_barrier_fwd_kcal": 36.82794370495372,
        },
        {
            "step_id": "graph_b6_to_graph_36_ts0",
            "r_key": src_b6,
            "p_key": "graph_364d",
            "r_dft_energy_eh": -247.58782477779894,
            "ts_energy_eh": -247.52931557615986,
            "dft_barrier_fwd_kcal": 36.71507834839292,
        },
    ]

    # Default mode: common reactant-state energy reference
    res_common = compute_eyring_branching({"root_species_key": src_5f, "steps": steps}, temperatures_k=(298.15,))
    assert res_common["reference_mode"] == "common_reactant"
    assert res_common["any_local_ref_divergence_warning"] is True
    assert len(res_common["warnings"]) == 2

    blk_5f = res_common["by_temperature_k"]["298.15"]["by_source"][src_5f]
    assert blk_5f["energy_reference_mode_used"] == "common_reactant"
    assert blk_5f["local_ref_divergence_kcal"] == pytest.approx(3.0835897438745423, abs=1.0e-5)
    assert blk_5f["local_ref_divergence_warning"] is True
    ch_5f = {c["step_id"]: c for c in blk_5f["channels"]}
    # Common reference swings graph_5f_to_graph_49_ts0 from 99.48% -> 51.14%
    assert ch_5f["graph_5f_to_graph_49_ts0"]["branching_fraction"] == pytest.approx(0.5113960842123348, abs=1.0e-6)
    assert ch_5f["graph_5f_to_graph_49_ts0"]["local_branching_fraction"] == pytest.approx(0.9947803692148719, abs=1.0e-6)

    blk_b6 = res_common["by_temperature_k"]["298.15"]["by_source"][src_b6]
    assert blk_b6["local_ref_divergence_kcal"] == pytest.approx(2.476423058645406, abs=1.0e-5)
    assert blk_b6["local_ref_divergence_warning"] is True
    ch_b6 = {c["step_id"]: c for c in blk_b6["channels"]}
    # Common reference swings graph_b6_to_graph_76_ts1 from 45.25% -> 1.25%
    assert ch_b6["graph_b6_to_graph_76_ts1"]["branching_fraction"] == pytest.approx(0.012490496575934956, abs=1.0e-6)
    assert ch_b6["graph_b6_to_graph_76_ts1"]["local_branching_fraction"] == pytest.approx(0.4525197716267284, abs=1.0e-6)

    # Local-barrier mode reproduces 99.48% while still emitting local_ref_divergence_warning + common sensitivity
    res_local = compute_eyring_branching(
        {"root_species_key": src_5f, "steps": steps},
        temperatures_k=(298.15,),
        reference_mode="local_barrier",
    )
    blk_5f_loc = res_local["by_temperature_k"]["298.15"]["by_source"][src_5f]
    assert blk_5f_loc["energy_reference_mode_used"] == "local_barrier"
    assert blk_5f_loc["local_ref_divergence_warning"] is True
    ch_5f_loc = {c["step_id"]: c for c in blk_5f_loc["channels"]}
    assert ch_5f_loc["graph_5f_to_graph_49_ts0"]["branching_fraction"] == pytest.approx(0.9947803692148719, abs=1.0e-6)
    assert ch_5f_loc["graph_5f_to_graph_49_ts0"]["common_ref_branching_fraction"] == pytest.approx(
        0.5113960842123348, abs=1.0e-6
    )

    # Explicit common_reactant_energy_eh and direct E_TS Boltzmann mode (no r_energy_eh) both give 51.14%
    res_explicit = compute_eyring_branching(
        {"root_species_key": src_5f, "steps": steps[:2]},
        temperatures_k=(298.15,),
        common_reactant_energy_eh={src_5f: -247.560},
    )
    assert res_explicit["root_summary"]["298.15"]["graph_5f_to_graph_49_ts0"] == pytest.approx(
        0.5113960842123348, abs=1.0e-6
    )

    ts_only_steps = [
        {"step_id": s["step_id"], "source_key": s["r_key"], "target_key": s["p_key"], "ts_energy_eh": s["ts_energy_eh"]}
        for s in steps[:2]
    ]
    res_ts_only = compute_eyring_branching(
        {"root_species_key": src_5f, "steps": ts_only_steps},
        temperatures_k=(298.15,),
    )
    blk_ts = res_ts_only["by_temperature_k"]["298.15"]["by_source"][src_5f]
    assert blk_ts["energy_reference_mode_used"] == "direct_ts_boltzmann"
    assert res_ts_only["root_summary"]["298.15"]["graph_5f_to_graph_49_ts0"] == pytest.approx(
        0.5113960842123348, abs=1.0e-6
    )


# ---------------------------------------------------------------------------
# 8. explorer.py bar_rev admission gate & to_worker_kwargs() delegation
# ---------------------------------------------------------------------------
def test_explorer_bar_rev_admission_and_to_worker_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    z = np.array([6, 6, 8, 1, 1, 1, 1, 1], dtype=np.int32)
    coords_a = np.array(
        [
            [0.00, 0.00, 0.00], [1.52, 0.00, 0.00], [2.10, 1.30, 0.00],
            [-0.50, 0.85, 0.40], [-0.50, -0.85, 0.40], [-0.50, 0.00, -0.95],
            [1.90, -0.60, 0.80], [1.90, -0.60, -0.80],
        ],
        dtype=np.float64,
    )
    coords_b = coords_a.copy()
    coords_b[7] = [3.06, 1.30, 0.00]
    coords_c = coords_a.copy()
    coords_c[3] = [3.06, 1.30, 0.00]
    key_a, _ = canonical_graph_key(z, covalent_adjacency(z, coords_a, scale=1.25), charge=0.0, uhf=1)
    key_b, _ = canonical_graph_key(z, covalent_adjacency(z, coords_b, scale=1.25), charge=0.0, uhf=1)
    key_c, _ = canonical_graph_key(z, covalent_adjacency(z, coords_c, scale=1.25), charge=0.0, uhf=1)

    class _ZeroForceOra(QuantumOracle):
        name = "zf_bar_rev_mock"
        capabilities = OracleCapabilities(
            name="zf_bar_rev_mock",
            supported_elements=PERIODIC_TABLE_ELEMENTS,
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            engine_track="mock",
        )

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            es = []
            fs = []
            for m in molecules:
                k, _ = canonical_graph_key(m.atomic_numbers, covalent_adjacency(m.atomic_numbers, m.coords_ang, scale=1.25), charge=m.charge, uhf=m.uhf)
                if k == key_a:
                    es.append(-100.00)
                elif k == key_b:
                    # Higher than TS (-99.96) by +0.02 Eh -> bar_rev = -12.55 kcal/mol < min_barrier_kcal (-5.0)!
                    es.append(-99.94)
                else:
                    # Lower than TS (-99.96) by -0.02 Eh -> bar_rev = +12.55 kcal/mol >= -5.0
                    es.append(-99.98)
                fs.append(np.zeros((m.n_atoms, 3), dtype=np.float64))
            return OracleBatchResult(
                energies_eh=np.asarray(es, dtype=np.float64),
                forces_eh_bohr=fs if want_forces else None,
                converged=np.ones(len(molecules), dtype=bool),
                s2_expectation=np.array([m.exact_s2 for m in molecules], dtype=np.float64),
                calls_consumed=len(molecules),
            )

    def _vr(ch: str, x_p: np.ndarray, e_p: float) -> VerificationResult:
        return VerificationResult(
            status="verified_one_R", converged=True, energy_eh=-99.96,
            barrier_fwd_kcal=0.04 * HARTREE_TO_KCAL_MOL,
            barrier_rev_kcal=(-99.96 - e_p) * HARTREE_TO_KCAL_MOL,
            grad_rms_eh_bohr=1.0e-3, grad_max_eh_bohr=2.0e-3, min_dist_ang=0.95,
            nu1_cm1=-500.0, nu2_cm1=120.0, n_imag=1, is_index1_saddle=True,
            v1_cart_unit=None, irc_label="one_R", irc_connected=True, irc_score=1.0,
            channel_key=ch, channel_display=ch, x_p_irc_ang=x_p.copy(), b_p_irc=None,
            spin_contamination=0.0, reward=1.0, n_oracle_evals=1,
        )

    ora = _ZeroForceOra()
    exp = OpenCRNExplorer(
        None,
        ora,
        cfg=CRNConfig(
            proposal_mode="classical_se_gad",
            max_generations=1,
            max_species_to_expand=1,
            samples_per_species=2,
            gad_steps=1,
            n_workers=1,
            min_barrier_kcal=-5.0,
        ),
    )
    seq = [
        (coords_a.copy(), _vr("ch_bad_rev", coords_b, -99.94)),
        (coords_a.copy(), _vr("ch_good_rev", coords_c, -99.98)),
    ]
    idx = {"i": 0}

    def _fake_gad(mol_ts: MoleculeInput, mol_r: MoleculeInput, **kw: Any):
        _ = (mol_ts, kw)
        x_t, v = seq[idx["i"]]
        idx["i"] += 1
        return MoleculeInput(mol_r.atomic_numbers, x_t, charge=mol_r.charge, uhf=mol_r.uhf), v

    monkeypatch.setattr(exp.verifier, "search_and_verify_single_ended", _fake_gad)
    crn = exp.explore(z, coords_a, charge=0.0, uhf=1, root_name="A")
    # Bad reverse-barrier step (bar_rev = -12.55 < -5.0) MUST be rejected; good step admitted
    assert len(crn.steps) == 1
    admitted = next(iter(crn.steps.values()))
    assert admitted.target_key == key_c
    assert admitted.barrier_rev_kcal >= -5.0

    # _verifier_worker_kwargs delegates to verifier.to_worker_kwargs() when available
    sentinel = {"n_lanczos": 99, "custom_flag": True}
    monkeypatch.setattr(exp.verifier, "to_worker_kwargs", lambda: sentinel, raising=False)
    assert _verifier_worker_kwargs(exp.verifier) == sentinel


# ---------------------------------------------------------------------------
# 9. P0 #5/#6/#8 & P1 #15/#16: Curvature guards, non-finite forces, budget preservation, auto Hessian
# ---------------------------------------------------------------------------
def test_p0_certify_curvature_nonfinite_budget_and_auto_hessian(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import asdict
    from rxnrlvr.oracles import (
        HarmonicSaddleMockOracle,
        HessianResult,
        MoleculeInput,
        OracleBatchResult,
        OracleBudgetExceededError,
        OracleCapabilities,
        QuantumOracle,
    )
    from rxnrlvr.qct.dynamics import PRFOResult

    # (a) P0 #5: is_full_space_curvature unconditionally checks n_freqs >= d_int AND finite freqs
    assert is_full_space_curvature(np.array([-500.0, 120.0]), 6, "custom") is False
    assert is_full_space_curvature(np.array([-500.0, 120.0]), 6, "fd_central") is False
    assert is_full_space_curvature(np.array([-500.0, 120.0, np.nan, 200.0, 300.0, 400.0]), 6, "fd_central") is False
    nu1, nu2, n_imag, is_idx1, curv_unconf = certify_mod._classify_saddle_curvature(
        np.array([-500.0, 120.0, float("nan"), 200.0, 300.0, 400.0]),
        h_ok=True,
        d_int=6,
        method_used="fd_central",
        ts_nu2_min_cm1=-20.0,
    )
    assert math.isnan(nu1) and math.isnan(nu2)
    assert n_imag == 0 and is_idx1 is False and curv_unconf is True

    # PRFOResult.curvature_unconfirmed is a real dataclass field preserved by asdict()
    pr_field = PRFOResult(
        converged=True,
        is_index1_saddle=False,
        coords_ang=np.zeros((2, 3)),
        energy_eh=-1.0,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=1.0e-4,
        nu1_cm1=-500.0,
        nu2_cm1=100.0,
        n_imag=1,
        freqs_cm1=np.array([-500.0, 100.0]),
        evals_int=np.array([-1e-5, 1e-6]),
        evecs_mw=np.zeros((6, 2)),
        steps_done=1,
        oracle_calls=2,
        spin_contamination=0.0,
        curvature_unconfirmed=True,
    )
    assert asdict(pr_field)["curvature_unconfirmed"] is True

    # Public aliases promoted in certify & crn package
    assert certify_mod.prfo_optimize_saddle_pluggable is _prfo_optimize_saddle_pluggable
    assert crn_pkg.prfo_optimize_saddle_pluggable is _prfo_optimize_saddle_pluggable
    assert crn_pkg.oracle_accounting_snapshot is certify_mod._oracle_accounting_snapshot
    assert crn_pkg.oracle_provenance is certify_mod._oracle_provenance

    # (b) P0 #6: non-finite forces at step 0 in P-RFO fail cleanly (no LinAlgError)
    rec = make_synthetic_dataset(1, seed=71)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    mol_ts = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=rec.charge, uhf=rec.uhf)

    class _NaNForceOracle(QuantumOracle):
        name = "nan_force_mock"
        capabilities = OracleCapabilities(
            name="nan_force_mock",
            supported_elements=frozenset(range(1, 119)),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            engine_track="mock",
        )

        def __init__(self) -> None:
            self.total_calls = 0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            self.total_calls += len(molecules)
            fs = [np.full((m.n_atoms, 3), float("nan"), dtype=np.float64) for m in molecules] if want_forces else None
            return OracleBatchResult(
                energies_eh=np.zeros(len(molecules), dtype=np.float64),
                forces_eh_bohr=fs,
                converged=np.ones(len(molecules), dtype=bool),
                s2_expectation=np.zeros(len(molecules), dtype=np.float64),
                calls_consumed=len(molecules),
            )

    res_nan, _ = _prfo_optimize_saddle_pluggable(
        _NaNForceOracle(),
        mol_ts,
        hessian_method="fd",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=None,
        max_steps=5,
        grad_rms_tol=1.0e-3,
        grad_max_tol=2.5e-3,
        trust_bohr_init=0.1,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo",
    )
    assert res_nan.converged is False
    assert math.isnan(res_nan.energy_eh)

    # (c) P0 #6: bidirectional_endpoint_connectivity_direction rolls back pos on non-kick SCF failure
    #     and does NOT overwrite valid (e_min, g_min) with worse/NaN rescue result
    class _RollbackRescueOracle(QuantumOracle):
        name = "rollback_rescue_mock"
        capabilities = OracleCapabilities(
            name="rollback_rescue_mock",
            supported_elements=frozenset(range(1, 119)),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            engine_track="mock",
        )

        def __init__(self) -> None:
            self.total_calls = 0
            self.eval_i = 0

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            self.total_calls += len(molecules)
            es: list[float] = []
            fs: list[np.ndarray] = []
            convs: list[bool] = []
            for m in molecules:
                self.eval_i += 1
                if self.eval_i == 1:
                    # Step 0 SD: finite energy and force
                    es.append(-10.0)
                    f0 = np.zeros((m.n_atoms, 3), dtype=np.float64)
                    f0[0, 0] = 0.01
                    fs.append(f0)
                    convs.append(True)
                elif self.eval_i == 2:
                    # Step 1 SD (non-kick): SCF failure with NaN forces -> must roll back to step 0 pos!
                    es.append(float("nan"))
                    fs.append(np.full((m.n_atoms, 3), float("nan"), dtype=np.float64))
                    convs.append(False)
                else:
                    es.append(-10.0001)
                    f_small = np.zeros((m.n_atoms, 3), dtype=np.float64)
                    f_small[0, 0] = 1.0e-3  # > flat_tol so rescue fires
                    fs.append(f_small)
                    convs.append(True)
            return OracleBatchResult(
                energies_eh=np.asarray(es, dtype=np.float64),
                forces_eh_bohr=fs if want_forces else None,
                converged=np.asarray(convs, dtype=bool),
                s2_expectation=np.zeros(len(molecules), dtype=np.float64),
                calls_consumed=len(molecules),
            )

    ora_rb = _RollbackRescueOracle()
    mode_u = np.zeros((mol_ts.n_atoms, 3), dtype=np.float64)
    mode_u[0, 0] = 1.0
    relax_calls = {"n": 0}
    seen_first_relax_coords: list[np.ndarray] = []

    def _spy_lbfgs(oracle_in, mol_in, **kw):
        _ = (oracle_in, kw)
        relax_calls["n"] += 1
        if relax_calls["n"] == 1:
            seen_first_relax_coords.append(mol_in.coords_ang.copy())
            return mol_in, -10.0001, 1.0e-3, 2
        # Rescue returns WORSE energy (must be rejected!)
        return mol_in, -9.5, 5.0e-3, 2

    monkeypatch.setattr(certify_mod, "relax_minimum_lbfgs", _spy_lbfgs)
    _, e_rb, g_rb, _ = bidirectional_endpoint_connectivity_direction(
        ora_rb, mol_ts, mode_u, +1.0, n_steps=16, e_ts_eh=-10.0, min_energy_drop_kcal=5.0
    )
    expected_pos0 = mol_ts.coords_ang + (0.08 / BOHR_PER_ANGSTROM) * mode_u
    np.testing.assert_allclose(seen_first_relax_coords[0], expected_pos0, atol=1.0e-12)
    assert e_rb == pytest.approx(-10.0001)
    assert g_rb == pytest.approx(1.0e-3)
    monkeypatch.undo()

    # (d) P1 #15: hessian_method="auto" picks "fd" when n_lanczos < d_int and lazily probes capabilities
    class _LazyProbeOracle(HarmonicSaddleMockOracle):
        def __init__(self, r_c, ts_c, p_c, *, enable_analytic_after_probe: bool) -> None:
            super().__init__(r_c, ts_c, p_c)
            self.enable_analytic_after_probe = enable_analytic_after_probe
            self.probe_calls = 0
            self.capability_metadata: dict[str, Any] = {}
            self.capabilities = OracleCapabilities(
                name="lazy_probe_mock",
                supported_elements=frozenset(range(1, 119)),
                supports_open_shell=True,
                supports_charged=True,
                supports_electronic_features=False,
                variational_forces=True,
                supports_analytic_hessian=False,
                supports_analytic_hvp=False,
                engine_track="mock",
            )

        def probe_capabilities(self, spin_keys: tuple[str, ...] = ("rks", "uks")) -> dict[str, Any]:
            self.probe_calls += 1
            for sk in spin_keys:
                self.capability_metadata[sk] = {"ok": True}
            if self.enable_analytic_after_probe:
                self.capabilities = OracleCapabilities(
                    name="lazy_probe_mock",
                    supported_elements=frozenset(range(1, 119)),
                    supports_open_shell=True,
                    supports_charged=True,
                    supports_electronic_features=False,
                    variational_forces=True,
                    supports_analytic_hessian=True,
                    supports_analytic_hvp=False,
                    engine_track="mock",
                )
            return dict(self.capability_metadata)

        def compute_hessian_cart(self, mol: MoleculeInput) -> HessianResult:
            n_dof = 3 * mol.n_atoms
            h_eye = np.eye(n_dof, dtype=np.float64) * 0.05
            h_eye[0, 0] = -0.05
            return HessianResult(
                hessian_cart_eh_bohr2=h_eye,
                converged=True,
                calls_consumed=1,
                method="analytic_mock",
            )

    # 4-atom synthetic mol has d_int=6; with seed_vecs_mw and n_lanczos=2 (< 6), "auto" MUST pick "fd"
    ora_no_an = _LazyProbeOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang, enable_analytic_after_probe=False)
    seed_v = np.eye(3 * mol_ts.n_atoms, 2)
    _, _, _, freqs_auto_fd, ok_fd, _, m_auto_fd, _ = certify_mod.compute_hessian_mw_for_oracle(
        ora_no_an, mol_ts, hessian_method="auto", seed_vecs_mw=seed_v, n_lanczos=2
    )
    assert ora_no_an.probe_calls == 1
    assert ok_fd is True and m_auto_fd == "fd_central" and len(freqs_auto_fd) == 6

    # When probe_capabilities() reveals analytic Hessian, "auto" picks "analytic" lazily!
    ora_yes_an = _LazyProbeOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang, enable_analytic_after_probe=True)
    _, _, _, freqs_auto_an, ok_an, _, m_auto_an, _ = certify_mod.compute_hessian_mw_for_oracle(
        ora_yes_an, mol_ts, hessian_method="auto", seed_vecs_mw=seed_v, n_lanczos=2
    )
    assert ora_yes_an.probe_calls == 1
    assert ok_an is True and m_auto_an == "analytic_mock" and len(freqs_auto_an) == 6

    # (e) P0 #8: OracleBudgetExceededError preserves calls_optts, branch A c_a, and partial prfo diagnostics
    class _BudgetMidOracle(HarmonicSaddleMockOracle):
        def __init__(self, r_c, ts_c, p_c, *, max_evals: int) -> None:
            super().__init__(r_c, ts_c, p_c)
            self.max_evals = int(max_evals)

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            if self.total_calls + len(molecules) > self.max_evals:
                raise OracleBudgetExceededError("hard cap reached")
            return super().evaluate_batch(molecules, want_forces=want_forces)

    # Budget exhausts mid-OptTS: _prfo_optimize_saddle_pluggable catches it and preserves oracle_calls & init_grad_rms
    ora_b1 = _BudgetMidOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang, max_evals=5)
    pr_bud, _ = _prfo_optimize_saddle_pluggable(
        ora_b1,
        mol_ts,
        hessian_method="fd",
        hessian_fn=None,
        seed_hessian_mw=None,
        seed_vecs_mw=None,
        n_lanczos=6,
        use_analytic_hvp=False,
        grid_response=None,
        max_steps=10,
        grad_rms_tol=1.0e-3,
        grad_max_tol=2.5e-3,
        trust_bohr_init=0.1,
        recompute_hessian_every=10,
        eps_bohr=2.0e-3,
        ts_nu2_min_cm1=-20.0,
        optimizer="prfo_v4",
    )
    assert pr_bud.budget_exhausted is True
    assert pr_bud.oracle_calls >= 1
    assert math.isfinite(pr_bud.init_grad_rms_eh_bohr)

    # Budget exhausts on branch B of bidirectional_endpoint_connectivity: preserves branch A calls & prfo diagnostics
    step = ElementaryStep(
        step_id="bud_step",
        source_key="R",
        target_key="P",
        channel_key="ch0",
        generation=1,
        ts_coords_ang=rec.ts_coords_ang.copy(),
        r_coords_ang=rec.r_coords_ang.copy(),
        p_coords_ang=rec.p_coords_ang.copy(),
        ts_energy_eh=0.05,
        r_energy_eh=0.0,
        p_energy_eh=-0.01,
        barrier_fwd_kcal=30.0,
        barrier_rev_kcal=36.0,
        nu1_cm1=-500.0,
        nu2_cm1=120.0,
        grad_rms_eh_bohr=1.0e-4,
        charge=rec.charge,
        uhf=rec.uhf,
        atomic_numbers=rec.atomic_numbers.copy(),
    )
    ora_base = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    good_prfo = PRFOResult(
        converged=True,
        is_index1_saddle=True,
        coords_ang=rec.ts_coords_ang.copy(),
        energy_eh=0.05,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=-500.0,
        nu2_cm1=150.0,
        n_imag=1,
        freqs_cm1=np.array([-500.0, 150.0, 200.0, 300.0, 400.0, 500.0]),
        evals_int=np.array([-1e-5, 1e-6, 2e-6, 3e-6, 4e-6, 5e-6]),
        evecs_mw=np.eye(3 * mol_ts.n_atoms, 6),
        steps_done=2,
        oracle_calls=25,
        spin_contamination=0.0,
        init_grad_rms_eh_bohr=5.0e-3,
        min_grad_rms_eh_bohr=1.0e-4,
    )
    monkeypatch.setattr(certify_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (good_prfo, "fd_central"))
    dir_calls = {"n": 0}

    def _branch_a_ok_branch_b_boom(ora_i, mol_i, mode_i, direction, **kw):
        _ = (ora_i, mode_i, kw)
        dir_calls["n"] += 1
        if direction > 0:
            return mol_i, 0.0, 1.0e-4, 7
        err = OracleBudgetExceededError("branch B boom")
        setattr(err, "_completed_calls", 3)
        raise err

    monkeypatch.setattr(certify_mod, "bidirectional_endpoint_connectivity_direction", _branch_a_ok_branch_b_boom)
    cert_b = certify_step_full_dft(ora_base, step, optimizer="prfo_v4", hessian_method="fd")
    assert cert_b.budget_exhausted is True
    assert cert_b.dft_calls_optts_hess == 25
    assert cert_b.dft_calls_irc_minima == 10  # 7 (branch A) + 3 (branch B before cap)
    assert cert_b.ts_energy_eh == pytest.approx(0.05)
    assert cert_b.init_grad_rms_meh == pytest.approx(5.0)
    monkeypatch.undo()

    # (f) P1 #16: empty freqs_cm1 after converged P-RFO reports ts_hessian_failed (not non_index1),
    #     and failed endpoint Hessian reports endpoint_hessians_verified=False
    empty_freq_prfo = PRFOResult(
        converged=True,
        is_index1_saddle=False,
        coords_ang=rec.ts_coords_ang.copy(),
        energy_eh=0.05,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=0.0,
        nu2_cm1=0.0,
        n_imag=0,
        freqs_cm1=np.zeros(0),
        evals_int=np.zeros(0),
        evecs_mw=np.zeros((3 * mol_ts.n_atoms, 0)),
        steps_done=2,
        oracle_calls=12,
        spin_contamination=0.0,
    )
    monkeypatch.setattr(certify_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (empty_freq_prfo, "fd_central"))
    cert_hf = certify_step_full_dft(ora_base, step, optimizer="prfo_v4", hessian_method="fd")
    assert cert_hf.curvature_unconfirmed is True
    assert cert_hf.failure_reason == "ts_hessian_failed"
    assert cert_hf.irc_label == "not_run_curvature_unconfirmed"

    mol_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=rec.charge, uhf=rec.uhf)
    mol_p = MoleculeInput(rec.atomic_numbers, rec.p_coords_ang, charge=rec.charge, uhf=rec.uhf)
    monkeypatch.setattr(certify_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (good_prfo, "fd_central"))
    monkeypatch.setattr(
        certify_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: ((mol_r, 0.0, 1.0e-4, 4), (mol_p, -0.01, 1.0e-4, 4)),
    )
    monkeypatch.setattr(
        certify_mod,
        "compute_hessian_mw_for_oracle",
        lambda *a, **kw: (np.zeros((12, 12)), np.zeros(0), np.zeros((12, 0)), np.zeros(0), False, 2, "fd_central", "scf_fail"),
    )
    cert_ep_fail = certify_step_full_dft(ora_base, step, optimizer="prfo_v4", hessian_method="fd", verify_endpoint_hessians=True)
    assert cert_ep_fail.passed_full_certification is False
    assert cert_ep_fail.endpoint_hessians_verified is False
    assert cert_ep_fail.curvature_unconfirmed is True


# ---------------------------------------------------------------------------
# 10. P0 #7 & P1 #22: Eyring scalar guard, mixed protocols w/ None, fragment BFS, explorer edge cases
# ---------------------------------------------------------------------------
def test_p0_routes_eyring_scalar_guard_mixed_protocols_and_fragment_bfs() -> None:
    # (a) P0 #7: Scalar common_reactant_energy_eh on multi-source CRN
    multi_steps = [
        {"step_id": "r1", "source_key": "R", "target_key": "P1", "ts_energy_eh": -100.00, "r_energy_eh": -100.05, "barrier_fwd_kcal": 31.38},
        {"step_id": "r2", "source_key": "R", "target_key": "P2", "ts_energy_eh": -100.01, "r_energy_eh": -100.05, "barrier_fwd_kcal": 25.10},
        {"step_id": "f1", "source_key": "F", "target_key": "Q1", "ts_energy_eh": -50.00, "r_energy_eh": -50.04, "barrier_fwd_kcal": 25.10},
        {"step_id": "f2", "source_key": "F", "target_key": "Q2", "ts_energy_eh": -50.01, "r_energy_eh": -50.04, "barrier_fwd_kcal": 18.83},
    ]
    # Ambiguous multi-source without matching root_key raises ValueError
    with pytest.raises(ValueError, match="Scalar common_reactant_energy_eh"):
        compute_eyring_branching({"steps": multi_steps}, temperatures_k=(298.15,), common_reactant_energy_eh=-100.06)

    # With root_key="R", scalar applies ONLY to "R"; "F" keeps its own -50.04 reference!
    res_multi = compute_eyring_branching(
        {"root_species_key": "R", "steps": multi_steps},
        temperatures_k=(298.15,),
        common_reactant_energy_eh=-100.06,
    )
    by_src = res_multi["by_temperature_k"]["298.15"]["by_source"]
    assert by_src["R"]["common_reactant_energy_eh"] == pytest.approx(-100.06)
    assert by_src["F"]["common_reactant_energy_eh"] == pytest.approx(-50.04)

    # (b) Mixed protocols (one signed, one None) falls back to local_barrier + explicit barrier_fwd_kcal=None fallback
    proto_steps = [
        {"step_id": "p1", "source_key": "R", "target_key": "P1", "ts_energy_eh": -100.00, "r_energy_eh": -100.05, "barrier_fwd_kcal": None, "dft_barrier_fwd_kcal": 20.0, "protocol_signature": {"method": "wb97x"}},
        {"step_id": "p2", "source_key": "R", "target_key": "P2", "ts_energy_eh": -100.01, "r_energy_eh": -100.05, "barrier_fwd_kcal": 22.0, "protocol_signature": None},
    ]
    res_proto = compute_eyring_branching({"root_species_key": "R", "steps": proto_steps}, temperatures_k=(298.15, 600.0))
    blk_p = res_proto["by_temperature_k"]["298.15"]["by_source"]["R"]
    assert blk_p["energy_reference_mode_used"] == "local_barrier"
    assert blk_p["n_valid_channels"] == 2  # explicit None fell back cleanly to dft_barrier_fwd_kcal=20.0

    # Divergence warning includes temperature label across multiple temperatures
    div_steps = [
        {"step_id": "d1", "source_key": "R", "target_key": "P1", "ts_energy_eh": -100.00, "r_energy_eh": -100.05, "barrier_fwd_kcal": 31.38},
        {"step_id": "d2", "source_key": "R", "target_key": "P2", "ts_energy_eh": -100.01, "r_energy_eh": -100.04, "barrier_fwd_kcal": 18.83},
    ]
    res_div = compute_eyring_branching({"root_species_key": "R", "steps": div_steps}, temperatures_k=(298.15, 600.0))
    assert any("at 298.15 K" in w for w in res_div["warnings"])
    assert any("at 600.00 K" in w for w in res_div["warnings"])

    # (c) P1 #22: compute_root_reachable_strict_subgraph traverses exact_parity dissociation fragment_keys
    frag_steps = [
        {
            "step_id": "s_dissoc",
            "source_key": "ROOT",
            "target_key": "COMPOSITE",
            "is_dissociation": True,
            "spin_assignment_status": "exact_parity",
            "fragment_keys": ["FRAG_RAD", "FRAG_CLOSED"],
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
        },
        {
            "step_id": "s_frag_child",
            "source_key": "FRAG_RAD",
            "target_key": "FRAG_PROD",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
        },
    ]
    sg = compute_root_reachable_strict_subgraph(frag_steps, "ROOT")
    assert sg["n_strict_steps_reachable_from_root"] == 2
    assert sg["n_strict_steps_unreachable_from_root"] == 0
    assert "FRAG_RAD" in sg["reachable_nodes"]
    assert "FRAG_PROD" in sg["reachable_nodes"]

    # (d) Explorer rejects bool charge/uhf before pre-casting
    z2 = np.array([1, 1], dtype=np.int32)
    x2 = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], dtype=np.float64)
    x2_ts = np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]], dtype=np.float64)
    x2_p = np.array([[0.0, 0.0, 0.0], [1.60, 0.0, 0.0]], dtype=np.float64)
    from rxnrlvr.oracles import HarmonicSaddleMockOracle
    exp_chk = OpenCRNExplorer(
        None,
        HarmonicSaddleMockOracle(x2, x2_ts, x2_p),
        cfg=CRNConfig(proposal_mode="classical_se_gad", n_workers=1),
    )
    with pytest.raises(ValueError, match="bool"):
        exp_chk.explore(z2, x2, charge=False, uhf=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        exp_chk.explore(z2, x2, charge=0.0, uhf=True)  # type: ignore[arg-type]
