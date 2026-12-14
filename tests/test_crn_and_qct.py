"""Clean-room physics and contract unit tests for rxnrlvr.qct and rxnrlvr.crn."""
from __future__ import annotations

import numpy as np
import torch

from rxnrlvr.crn.explorer import (
    CRNConfig,
    ElementaryStep,
    OpenCRNExplorer,
    certify_step_full_dft,
)
from rxnrlvr.data import make_synthetic_dataset
from rxnrlvr.geometry import BOHR_PER_ANGSTROM
from rxnrlvr.models.flow import ConservedSaddleConfig, ConservedSaddleFlow
from rxnrlvr.oracles import HarmonicSaddleMockOracle, MoleculeInput
from rxnrlvr.qct.dynamics import (
    atomic_masses_au,
    compute_exact_hessian_mw,
    exact_binomial_pvalue,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
    run_nve_qct_ensemble,
    sample_zpe_thermal_phase_space,
)


def test_prfo_exact_hessian_and_nve_qct_conservation() -> None:
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)

    # Perturb TS and verify P-RFO converges cleanly to exact Morse index-1 saddle
    rng = np.random.default_rng(11)
    x_pert = rec.ts_coords_ang + rng.normal(0.0, 0.04, size=rec.ts_coords_ang.shape)
    prfo = prfo_optimize_saddle(
        oracle,
        MoleculeInput(rec.atomic_numbers, x_pert, charge=0.0, uhf=0),
        max_steps=25,
        grad_rms_tol=5.0e-4,
        grad_max_tol=1.5e-3,
    )
    assert prfo.converged is True
    assert prfo.is_index1_saddle is True
    assert prfo.n_imag == 1
    assert prfo.nu1_cm1 < -100.0 and prfo.nu2_cm1 > 50.0
    assert prfo.grad_rms_eh_bohr < 5.0e-4

    # Verify zero linear & zero angular momentum after ZPE+298K phase-space initialization
    masses_au = atomic_masses_au(rec.atomic_numbers)
    pos0_b, vel0_au = sample_zpe_thermal_phase_space(
        prfo.coords_ang * BOHR_PER_ANGSTROM,
        masses_au,
        prfo.evals_int,
        prfo.evecs_mw,
        prfo.freqs_cm1,
        rc_sign=1.0,
        temperature_k=298.15,
        rng=np.random.default_rng(5),
    )
    p_lin = np.sum(masses_au[:, None] * vel0_au, axis=0)
    com = np.sum(masses_au[:, None] * pos0_b, axis=0) / np.sum(masses_au)
    ang_mom = np.sum(masses_au[:, None] * np.cross(pos0_b - com[None, :], vel0_au), axis=0)
    assert float(np.linalg.norm(p_lin)) < 1.0e-12
    assert float(np.linalg.norm(ang_mom)) < 1.0e-12

    # Run a 20-trajectory conservative NVE QCT ensemble and verify tight energy conservation
    rules = [
        {"label": "prod_A", "conditions": [{"i": 1, "j": 2, "op": "<", "ang": 1.45}]},
        {"label": "reactant", "conditions": [{"i": 1, "j": 2, "op": ">", "ang": 1.68}]},
    ]
    ens = run_nve_qct_ensemble(
        prfo,
        rec.atomic_numbers,
        charge=0.0,
        uhf=0,
        rc_sign=1.0,
        rules=rules,
        product_labels=("prod_A", "prod_B"),
        n_trajectories=20,
        dt_fs=0.5,
        max_steps=80,
        temperature_k=298.15,
        seed=13,
        oracle=oracle,
        n_workers=1,
    )
    assert ens.n_trajectories == 20
    assert ens.scf_fail_rate == 0.0
    assert ens.median_rms_nve_drift_kcal < 0.15
    assert ens.total_oracle_calls > 20
    # Verify O(dt^2) symplectic velocity-Verlet scaling when halving dt
    ens_half = run_nve_qct_ensemble(
        prfo,
        rec.atomic_numbers,
        charge=0.0,
        uhf=0,
        rc_sign=1.0,
        rules=rules,
        product_labels=("prod_A", "prod_B"),
        n_trajectories=5,
        dt_fs=0.25,
        max_steps=160,
        temperature_k=298.15,
        seed=13,
        oracle=oracle,
        n_workers=1,
    )
    assert ens_half.median_rms_nve_drift_kcal < 0.40 * ens.median_rms_nve_drift_kcal
    assert 0.0 <= exact_binomial_pvalue(15, 20, 0.5) < 0.05


def test_full_dft_style_certification_and_open_crn_smoke() -> None:
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)

    # Relax minimum check
    mol_r, e_r, g_r, _ = relax_minimum_lbfgs(
        oracle,
        MoleculeInput(rec.atomic_numbers, rec.r_coords_ang + 0.03, charge=0.0, uhf=0),
        max_steps=30,
    )
    assert np.isfinite(e_r) and g_r < 1.0e-2
    _, _, _, freqs_r, ok_r, _ = compute_exact_hessian_mw(oracle, mol_r)
    assert ok_r and float(freqs_r[0]) > 0.0

    # Full certification (OptTS + exact Hessian + bidirectional IRC + endpoint minima Hessians)
    step = ElementaryStep(
        step_id="test_step",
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
    cert = certify_step_full_dft(
        oracle, step, max_prfo_steps=20, irc_steps=20, verify_endpoint_hessians=True
    )
    assert cert.passed_full_certification is True
    assert cert.ts_is_index1 is True
    assert cert.irc_label == "one_R"
    assert cert.irc_connects_discovered_r is True
    assert cert.irc_connects_discovered_p is True
    assert cert.r_is_minimum is True
    assert cert.p_is_minimum is True
    assert cert.dft_barrier_fwd_kcal > 10.0

    # OpenCRNExplorer product-free contract smoke test
    torch.manual_seed(0)
    model = ConservedSaddleFlow(
        ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=4, edge_dim=8, n_layers=1)
    )
    explorer = OpenCRNExplorer(
        model,
        oracle,
        cfg=CRNConfig(
            max_generations=1,
            max_species_to_expand=1,
            samples_per_species=2,
            ode_steps=4,
            gad_top_k=0,
            n_workers=1,
        ),
        device="cpu",
    )
    crn = explorer.explore(rec.atomic_numbers, rec.r_coords_ang, charge=0.0, uhf=0, root_name="R0")
    assert crn.root_species_key in crn.species
    assert crn.total_oracle_calls > 0
