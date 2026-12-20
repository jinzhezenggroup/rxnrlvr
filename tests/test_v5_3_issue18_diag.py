"""Unit tests for Issue #18 (V5-2): CRN root soft-mode repair & RRHO/Curtin-Hammett Eyring audit.

Strictly torch-free at top level so all tests run cleanly in minimal QC environments
(``xtbflow-qc``) as well as standard development environments.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.crn.routes import (
    VALID_EYRING_REFERENCE_MODES,
    build_eyring_reference_state_policy,
    compute_eyring_branching,
)
from rxnrlvr.data import make_synthetic_dataset
from rxnrlvr.geometry import (
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    atomic_masses_au,
    canonical_graph_key,
    covalent_adjacency,
    kabsch_rmsd,
)
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HarmonicSaddleMockOracle,
    HessianResult,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    QuantumOracle,
)
from rxnrlvr.qct.dynamics import project_tr_rot_basis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v5_diag = _load_script_module("scripts/v5_3_issue18_crn_diag.py", "v5_3_issue18_crn_diag")
v4_cert = _load_script_module("scripts/v4_2_certify_crn_dft.py", "v4_2_certify_crn_dft_testmod")


# ---------------------------------------------------------------------------
# 1. Exact RRHO & Grimme (2012) quasi-RRHO thermochemistry verification
# ---------------------------------------------------------------------------
def test_rrho_thermochemistry_analytic_spin_ts_and_qrrho() -> None:
    # Water geometry (nonlinear triatomic, O-H = 0.958 A, angle = 104.5 deg)
    z_h2o = np.array([8, 1, 1], dtype=np.int32)
    ang = math.radians(104.5 / 2.0)
    r_oh = 0.958
    coords_h2o = np.array(
        [
            [0.0, 0.0, 0.0],
            [r_oh * math.sin(ang), r_oh * math.cos(ang), 0.0],
            [-r_oh * math.sin(ang), r_oh * math.cos(ang), 0.0],
        ],
        dtype=np.float64,
    )
    freqs_h2o = np.array([1595.0, 3657.0, 3756.0], dtype=np.float64)

    th_s = v5_diag.compute_rrho_thermochemistry(
        z_h2o, coords_h2o, freqs_h2o, uhf=0, temperatures_k=(298.15, 600.0), symmetry_number=2
    )
    assert th_s["rotor_type"] == "nonlinear"
    assert th_s["n_real_modes"] == 3
    assert th_s["n_imaginary_excluded"] == 0
    assert th_s["warnings"] == []

    # Exact analytic ZPE = 0.5 * N_A * h * c * sum(nu) / 4184
    expected_zpe_kcal = (
        0.5
        * v5_diag._N_AVOGADRO
        * v5_diag._H_PLANCK_J_S
        * v5_diag._C_CM_S
        * float(np.sum(freqs_h2o))
        / 4184.0
    )
    assert th_s["zpe_kcal_mol"] == pytest.approx(expected_zpe_kcal, rel=1.0e-12)
    assert th_s["zpe_eh"] == pytest.approx(expected_zpe_kcal / HARTREE_TO_KCAL_MOL, rel=1.0e-12)

    t298 = th_s["by_temperature_k"]["298.15"]
    # Exact thermodynamic identity G_corr = H_corr - T * S
    assert t298["g_corr_rrho_kcal_mol"] == pytest.approx(
        t298["h_corr_kcal_mol"] - 298.15 * t298["s_rrho_cal_mol_k"] / 1000.0, abs=1.0e-12
    )
    assert t298["g_corr_qrrho_kcal_mol"] == pytest.approx(
        t298["h_corr_kcal_mol"] - 298.15 * t298["s_qrrho_cal_mol_k"] / 1000.0, abs=1.0e-12
    )
    # High-frequency modes (>1500 cm^-1 >> 100 cm^-1): qRRHO agrees closely with RRHO
    assert t298["s_qrrho_cal_mol_k"] == pytest.approx(t298["s_rrho_cal_mol_k"], abs=1.0e-3)
    # Textbook H2O gas-phase entropy at 298.15 K, 1 atm is ~45.1 cal/(mol K)
    assert 44.5 < t298["s_rrho_cal_mol_k"] < 45.7

    # Electronic spin degeneracy: uhf=1 adds exact R * ln(2), uhf=2 adds R * ln(3)
    th_d = v5_diag.compute_rrho_thermochemistry(
        z_h2o, coords_h2o, freqs_h2o, uhf=1, temperatures_k=(298.15,), symmetry_number=2
    )
    th_t = v5_diag.compute_rrho_thermochemistry(
        z_h2o, coords_h2o, freqs_h2o, uhf=2, temperatures_k=(298.15,), symmetry_number=2
    )
    r_cal = v5_diag._R_CAL_MOL_K
    assert th_d["by_temperature_k"]["298.15"]["components"]["s_elec_cal_mol_k"] == pytest.approx(
        r_cal * math.log(2.0), rel=1.0e-12
    )
    assert th_t["by_temperature_k"]["298.15"]["components"]["s_elec_cal_mol_k"] == pytest.approx(
        r_cal * math.log(3.0), rel=1.0e-12
    )
    dg_spin = (
        th_d["by_temperature_k"]["298.15"]["g_corr_rrho_kcal_mol"]
        - th_s["by_temperature_k"]["298.15"]["g_corr_rrho_kcal_mol"]
    )
    assert dg_spin == pytest.approx(-298.15 * (r_cal / 1000.0) * math.log(2.0), abs=1.0e-12)

    # Linear diatomic (OH radical, uhf=1, 1 real mode)
    z_oh = np.array([8, 1], dtype=np.int32)
    coords_oh = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], dtype=np.float64)
    th_oh = v5_diag.compute_rrho_thermochemistry(z_oh, coords_oh, np.array([3735.0]), uhf=1, temperatures_k=(298.15,))
    assert th_oh["rotor_type"] == "linear"
    assert th_oh["by_temperature_k"]["298.15"]["components"]["e_rot_kcal_mol"] == pytest.approx(
        v5_diag.R_KCAL_MOL_K * 298.15, rel=1.0e-12
    )

    # TS imaginary mode exclusion: adding -1950 cm^-1 skips it cleanly with 0 warnings
    th_ts = v5_diag.compute_rrho_thermochemistry(
        z_h2o,
        coords_h2o,
        np.array([-1950.0, 1595.0, 3657.0, 3756.0]),
        uhf=1,
        temperatures_k=(298.15,),
        is_ts=True,
        symmetry_number=2,
    )
    assert th_ts["n_imaginary_excluded"] == 1
    assert th_ts["n_real_modes"] == 3
    assert th_ts["zpe_kcal_mol"] == pytest.approx(th_d["zpe_kcal_mol"], rel=1.0e-12)
    assert th_ts["by_temperature_k"]["298.15"]["s_rrho_cal_mol_k"] == pytest.approx(
        th_d["by_temperature_k"]["298.15"]["s_rrho_cal_mol_k"], rel=1.0e-12
    )
    assert th_ts["warnings"] == []

    # Soft-mode Grimme qRRHO damping stays finite & strictly below diverging harmonic RRHO entropy
    th_soft = v5_diag.compute_rrho_thermochemistry(
        z_h2o,
        coords_h2o,
        np.array([2.0, 1595.0, 3657.0]),
        uhf=1,
        temperatures_k=(298.15,),
    )
    s_vib_h = th_soft["by_temperature_k"]["298.15"]["components"]["s_vib_rrho_cal_mol_k"]
    s_vib_q = th_soft["by_temperature_k"]["298.15"]["components"]["s_vib_qrrho_cal_mol_k"]
    assert math.isfinite(s_vib_h) and math.isfinite(s_vib_q)
    assert s_vib_h > 10.0  # un-damped 2 cm^-1 harmonic entropy inflates strongly
    assert 0.0 < s_vib_q < s_vib_h  # Grimme damping smoothly bounds low-frequency entropy

    # Input validation: bool uhf rejected
    with pytest.raises(ValueError, match="uhf"):
        v5_diag.compute_rrho_thermochemistry(z_h2o, coords_h2o, freqs_h2o, uhf=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Mode-2 character analysis, displacement helper, and conformer RMSD
# ---------------------------------------------------------------------------
def test_mode_character_displacement_and_conformer_rmsd() -> None:
    # 6-atom C2H4-like geometry so a genuine out-of-plane H-torsion twist has zero net torque
    z = np.array([6, 6, 1, 1, 1, 1], dtype=np.int32)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [-0.5, 0.95, 0.0],
            [-0.5, -0.95, 0.0],
            [2.02, 0.95, 0.0],
            [2.02, -0.95, 0.0],
        ],
        dtype=np.float64,
    )
    masses_au = atomic_masses_au(z)
    sqrt_m3 = np.repeat(np.sqrt(masses_au), 3)

    # Pure C-C stretch along x -> high bond_stretch_fraction
    v_stretch_cart = np.array(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    v_stretch_mw = v_stretch_cart.ravel() * sqrt_m3
    ch_stretch = v5_diag.analyze_mode_character(z, coords, v_stretch_mw)
    assert ch_stretch["bond_stretch_fraction"] > 0.95
    assert ch_stretch["character_label"] == "bond_stretch_coupled_mode"

    # Pure internal dihedral H-twist (zero net translation & zero net angular momentum!)
    v_tors_cart = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]
    )
    v_tors_mw = v_tors_cart.ravel() * sqrt_m3
    ch_tors = v5_diag.analyze_mode_character(z, coords, v_tors_mw)
    assert ch_tors["non_bond_torsion_bend_fraction"] > 0.95
    assert ch_tors["h_cart_weight_fraction"] > 0.95
    assert ch_tors["character_label"] == "torsion_or_bending_soft_mode"

    # Mode displacement scales exact max atom shift and preserves centroid
    c_plus = v5_diag.displace_along_mode_cart(coords, v_tors_cart, max_atom_shift_ang=0.08, sign=+1.0)
    c_minus = v5_diag.displace_along_mode_cart(coords, v_tors_cart, max_atom_shift_ang=0.08, sign=-1.0)
    assert float(np.max(np.linalg.norm(c_plus - coords, axis=-1))) == pytest.approx(0.08, abs=1.0e-12)
    assert float(np.max(np.linalg.norm(c_minus - coords, axis=-1))) == pytest.approx(0.08, abs=1.0e-12)
    np.testing.assert_allclose(c_plus.mean(axis=0), coords.mean(axis=0), atol=1.0e-12)
    np.testing.assert_allclose(0.5 * (c_plus + c_minus), coords, atol=1.0e-12)

    # Conformer RMSD classification: same conformer, enantiomer pair, distinct conformer
    z_chiral = np.array([6, 7, 8, 9, 1], dtype=np.int32)
    c_base = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.6], [-0.6, -0.6, -0.6]],
        dtype=np.float64,
    )
    c_same = c_base + np.array([1.2, -0.5, 0.3])  # rigid translation
    c_enant = -c_base  # inversion (enantiomer)
    c_dist = c_base.copy()
    c_dist[3] = [0.5, -1.2, 0.8]  # distinct conformer

    obs = [
        {"obs_id": "base", "step_id": "s0", "role": "r", "energy_eh": -100.0000, "coords_ang": c_base},
        {"obs_id": "same", "step_id": "s1", "role": "r", "energy_eh": -100.0001, "coords_ang": c_same},
        {"obs_id": "enant", "step_id": "s2", "role": "r", "energy_eh": -100.0000, "coords_ang": c_enant},
        {"obs_id": "dist", "step_id": "s3", "role": "r", "energy_eh": -99.9950, "coords_ang": c_dist},
    ]
    rmsd_rep = v5_diag.compute_pairwise_conformer_rmsd(z_chiral, obs)
    by_pair = {(p["obs_a"], p["obs_b"]): p for p in rmsd_rep["pairwise_rmsd"]}
    assert by_pair[("base", "same")]["classification"] == "same_conformer"
    assert by_pair[("base", "same")]["rmsd_heavy_ang"] < 1.0e-8
    assert by_pair[("base", "enant")]["classification"] == "enantiomer_pair"
    assert by_pair[("base", "enant")]["rmsd_heavy_enantiomer_ang"] < 1.0e-8
    assert by_pair[("base", "dist")]["classification"] == "distinct_conformer"
    assert rmsd_rep["electronic_energy_span_kcal_mol"] == pytest.approx(0.0051 * HARTREE_TO_KCAL_MOL, abs=1.0e-2)


# ---------------------------------------------------------------------------
# 3. Part B multi-level Eyring (reproducing PR #16 exact numbers + RRHO/qRRHO)
# ---------------------------------------------------------------------------
def test_multi_level_eyring_reproduces_pr16_and_adds_gibbs_levels() -> None:
    # Exact PR #16 energies for graph_5f0c703746451d92 and graph_b620b1a1b39eaad7
    proto = {"xc": "wb97x", "basis": "def2-svp", "grid_level": 2, "density_fit": False}
    rows = [
        {
            "step_id": "graph_5f_to_graph_49_ts0",
            "r_key": "graph_5f0c703746451d92",
            "p_key": "graph_49d30a983ab75c6c",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
            "r_dft_energy_eh": -247.5478742615869,
            "ts_energy_eh": -247.50842104796675,
            "dft_barrier_fwd_kcal": 24.757265328887804,
            "ts_spin_contamination": 0.00926,
            "protocol_signature": proto,
        },
        {
            "step_id": "graph_5f_to_graph_9e_ts0",
            "r_key": "graph_5f0c703746451d92",
            "p_key": "graph_9ef311c639c653fa",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
            "r_dft_energy_eh": -247.55278827463584,
            "ts_energy_eh": -247.50837800047051,
            "dft_barrier_fwd_kcal": 27.867867784484062,
            "ts_spin_contamination": 0.00691,
            "protocol_signature": proto,
        },
        {
            "step_id": "graph_b6_to_graph_76_ts1",
            "r_key": "graph_b620b1a1b39eaad7",
            "p_key": "graph_76e4423d7b1297f6",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
            "r_dft_energy_eh": -247.5838783496617,
            "ts_energy_eh": -247.5251892841227,
            "dft_barrier_fwd_kcal": 36.82794370495372,
            "ts_spin_contamination": 0.0110,
            "protocol_signature": proto,
        },
        {
            "step_id": "graph_b6_to_graph_36_ts0",
            "r_key": "graph_b620b1a1b39eaad7",
            "p_key": "graph_364d684c62a9c603",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
            "r_dft_energy_eh": -247.58782477779894,
            "ts_energy_eh": -247.52931557615986,
            "dft_barrier_fwd_kcal": 36.71507834839292,
            "ts_spin_contamination": 0.01361,
            "protocol_signature": proto,
        },
    ]

    # Attach synthetic RRHO thermochemistry (distinct ZPE & G_corr for TS vs R)
    def _mock_th(zpe_kcal: float, g_rrho_kcal: float, g_qrrho_kcal: float) -> dict[str, Any]:
        return {
            "zpe_eh": zpe_kcal / HARTREE_TO_KCAL_MOL,
            "by_temperature_k": {
                "298.15": {
                    "g_corr_rrho_eh": g_rrho_kcal / HARTREE_TO_KCAL_MOL,
                    "g_corr_qrrho_eh": g_qrrho_kcal / HARTREE_TO_KCAL_MOL,
                }
            },
        }

    thermo_map = {
        ("graph_5f_to_graph_49_ts0", "r"): _mock_th(52.0, 35.0, 35.2),
        ("graph_5f_to_graph_49_ts0", "ts"): _mock_th(49.5, 33.0, 33.1),
        ("graph_5f_to_graph_9e_ts0", "r"): _mock_th(52.5, 35.4, 35.5),
        ("graph_5f_to_graph_9e_ts0", "ts"): _mock_th(50.2, 34.0, 34.0),
        ("graph_b6_to_graph_76_ts1", "r"): _mock_th(51.0, 34.0, 34.1),
        ("graph_b6_to_graph_76_ts1", "ts"): _mock_th(48.5, 32.0, 32.1),
        ("graph_b6_to_graph_36_ts0", "r"): _mock_th(51.2, 34.2, 34.3),
        ("graph_b6_to_graph_36_ts0", "ts"): _mock_th(48.8, 32.4, 32.5),
    }

    rep = v5_diag.compute_multi_level_eyring_comparison(
        rows, thermo_map, {}, temperatures_k=(298.15,)
    )
    assert rep["reference_state_policy"]["default_mode"] == "common_reactant"

    # Check exact PR #16 electronic numbers on graph_5f: 99.478% local -> 51.140% common
    src_5f = rep["by_source"]["graph_5f0c703746451d92"]
    elec_5f = src_5f["by_temperature_k"]["298.15"]["levels"]["electronic_only"]
    ch_5f = {c["step_id"]: c for c in elec_5f["channels"]}
    assert elec_5f["local_ref_divergence_warning"] is True
    assert elec_5f["reactant_level_span_kcal_mol"] == pytest.approx(3.0836, abs=1.0e-3)
    assert ch_5f["graph_5f_to_graph_49_ts0"]["local_branching_fraction"] == pytest.approx(0.994780, abs=1.0e-4)
    assert ch_5f["graph_5f_to_graph_49_ts0"]["common_ref_branching_fraction"] == pytest.approx(0.511396, abs=1.0e-4)

    # Check exact PR #16 electronic numbers on graph_b6: 45.252% local -> 1.249% common
    src_b6 = rep["by_source"]["graph_b620b1a1b39eaad7"]
    elec_b6 = src_b6["by_temperature_k"]["298.15"]["levels"]["electronic_only"]
    ch_b6 = {c["step_id"]: c for c in elec_b6["channels"]}
    assert ch_b6["graph_b6_to_graph_76_ts1"]["local_branching_fraction"] == pytest.approx(0.452520, abs=1.0e-4)
    assert ch_b6["graph_b6_to_graph_76_ts1"]["common_ref_branching_fraction"] == pytest.approx(0.012490, abs=1.0e-4)

    # Check ZPE, RRHO Gibbs, and qRRHO Gibbs levels are populated and sum to 1.0
    for lvl in ("electronic_plus_zpe", "rrho_gibbs", "qrrho_gibbs"):
        blk = src_5f["by_temperature_k"]["298.15"]["levels"][lvl]
        assert blk["available"] is True
        assert sum(c["common_ref_branching_fraction"] for c in blk["channels"]) == pytest.approx(1.0, abs=1.0e-5)
        assert sum(c["local_branching_fraction"] for c in blk["channels"]) == pytest.approx(1.0, abs=1.0e-5)

    # Curtin-Hammett assessment includes both regimes and numerical shifts
    assess = src_5f["curtin_hammett_assessment"]
    assert assess["max_branching_shift_electronic"] > 0.45
    assert "fast_interconversion_curtin_hammett_regime" in assess
    assert "slow_interconversion_non_equilibrated_regime" in assess


# ---------------------------------------------------------------------------
# 4. End-to-end Part A + Part B mock run: grid repair, ±v2 repair, root reachability & close()
# ---------------------------------------------------------------------------
def _build_synthetic_crn_fixture(tmp_path: Path) -> tuple[Path, Path, str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rec = make_synthetic_dataset(1, seed=11)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    z = np.asarray(rec.atomic_numbers, dtype=np.int32)
    r_c = np.asarray(rec.r_coords_ang, dtype=np.float64)
    ts_c = np.asarray(rec.ts_coords_ang, dtype=np.float64)
    p_c = np.asarray(rec.p_coords_ang, dtype=np.float64)
    q, uhf = 0.0, 1

    root_k, _ = canonical_graph_key(z, covalent_adjacency(z, r_c), charge=q, uhf=uhf)
    int_k, _ = canonical_graph_key(z, covalent_adjacency(z, p_c), charge=q, uhf=uhf)
    assert root_k != int_k

    # Distinct conformer of intermediate for two-exit downstream branching test
    p_c_conf2 = p_c.copy()
    p_c_conf2[0, 1] += 0.25

    proto = {"xc": "wb97x", "basis": "def2-svp", "grid_level": 2, "density_fit": False}
    crn_doc = {
        "schema": "rxnrlvr-crn-discovery/v4",
        "reactant_id": "synth_rad_0",
        "root_species_key": root_k,
        "species": {
            root_k: {"atomic_numbers": z.tolist(), "charge": q, "uhf": uhf, "coords_ang": r_c.tolist()},
            int_k: {"atomic_numbers": z.tolist(), "charge": q, "uhf": uhf, "coords_ang": p_c.tolist()},
        },
        "steps": [
            {
                "step_id": "step_root_to_int",
                "source_key": root_k,
                "target_key": int_k,
                "channel_key": "chan_r_i",
                "generation": 1,
                "atomic_numbers": z.tolist(),
                "charge": q,
                "uhf": uhf,
                "r_coords_ang": r_c.tolist(),
                "ts_coords_ang": ts_c.tolist(),
                "p_coords_ang": p_c.tolist(),
            },
            {
                "step_id": "step_int_to_prodA",
                "source_key": int_k,
                "target_key": "graph_prodA",
                "channel_key": "chan_i_a",
                "generation": 2,
                "atomic_numbers": z.tolist(),
                "charge": q,
                "uhf": uhf,
                "r_coords_ang": p_c.tolist(),
                "ts_coords_ang": ts_c.tolist(),
                "p_coords_ang": r_c.tolist(),
            },
            {
                "step_id": "step_int_to_prodB",
                "source_key": int_k,
                "target_key": "graph_prodB",
                "channel_key": "chan_i_b",
                "generation": 2,
                "atomic_numbers": z.tolist(),
                "charge": q,
                "uhf": uhf,
                "r_coords_ang": p_c_conf2.tolist(),
                "ts_coords_ang": ts_c.tolist(),
                "p_coords_ang": r_c.tolist(),
            },
        ],
    }

    cert_doc = {
        "schema": "rxnrlvr-crn-dft-certified/v4",
        "reactant_id": "synth_rad_0",
        "label": "H_NFT_D1",
        "formula": "C2H2",
        "root_species_key": root_k,
        "certifications": [
            {
                "priority_rank": 7,
                "step_id": "step_root_to_int",
                "reactant_id": "synth_rad_0",
                "r_key": root_k,
                "p_key": int_k,
                "channel_key": "chan_r_i",
                "passed_full_certification": False,
                "failure_reason": "non_index1",
                "optts_converged": True,
                "ts_is_index1": False,
                "ts_nu1_cm1": -1968.7,
                "ts_nu2_cm1": -25.8,
                "ts_grad_rms_meh": 0.42,
                "ts_grad_max_meh": 1.09,
                "ts_energy_eh": -247.5217,
                "ts_spin_contamination": 0.0047,
                "ts_coords_dft_ang": ts_c.tolist(),
                "r_coords_dft_ang": r_c.tolist(),
                "p_coords_dft_ang": p_c.tolist(),
                "r_dft_energy_eh": None,
                "p_dft_energy_eh": None,
                "gfn2_barrier_fwd_kcal": 30.9,
                "protocol_signature": proto,
            },
            {
                "priority_rank": 4,
                "step_id": "step_int_to_prodA",
                "reactant_id": "synth_rad_0",
                "r_key": int_k,
                "p_key": "graph_prodA",
                "channel_key": "chan_i_a",
                "passed_full_certification": True,
                "curvature_unconfirmed": False,
                "failure_reason": None,
                "optts_converged": True,
                "ts_is_index1": True,
                "ts_nu1_cm1": -1900.0,
                "ts_nu2_cm1": 180.0,
                "ts_energy_eh": -247.5084,
                "r_dft_energy_eh": -247.5479,
                "p_dft_energy_eh": -247.5598,
                "dft_barrier_fwd_kcal": (-247.5084 - (-247.5479)) * HARTREE_TO_KCAL_MOL,
                "r_grad_rms_meh": 0.21,
                "p_grad_rms_meh": 0.13,
                "r_min_nu1_cm1": 190.0,
                "p_min_nu1_cm1": 160.0,
                "r_is_minimum": True,
                "p_is_minimum": True,
                "ts_spin_contamination": 0.009,
                "ts_coords_dft_ang": ts_c.tolist(),
                "r_coords_dft_ang": p_c.tolist(),
                "p_coords_dft_ang": r_c.tolist(),
                "protocol_signature": proto,
            },
            {
                "priority_rank": 11,
                "step_id": "step_int_to_prodB",
                "reactant_id": "synth_rad_0",
                "r_key": int_k,
                "p_key": "graph_prodB",
                "channel_key": "chan_i_b",
                "passed_full_certification": True,
                "curvature_unconfirmed": False,
                "failure_reason": None,
                "optts_converged": True,
                "ts_is_index1": True,
                "ts_nu1_cm1": -1930.0,
                "ts_nu2_cm1": 145.0,
                "ts_energy_eh": -247.50836,
                "r_dft_energy_eh": -247.5528,
                "p_dft_energy_eh": -247.5641,
                "dft_barrier_fwd_kcal": (-247.50836 - (-247.5528)) * HARTREE_TO_KCAL_MOL,
                "r_grad_rms_meh": 0.20,
                "p_grad_rms_meh": 0.14,
                "r_min_nu1_cm1": 115.0,
                "p_min_nu1_cm1": 133.0,
                "r_is_minimum": True,
                "p_is_minimum": True,
                "ts_spin_contamination": 0.007,
                "ts_coords_dft_ang": ts_c.tolist(),
                "r_coords_dft_ang": p_c_conf2.tolist(),
                "p_coords_dft_ang": r_c.tolist(),
                "protocol_signature": proto,
            },
        ],
    }

    crn_p = tmp_path / "crn_v4.json"
    cert_p = tmp_path / "cert_v4.json"
    crn_p.write_text(json.dumps(crn_doc), encoding="utf-8")
    cert_p.write_text(json.dumps(cert_doc), encoding="utf-8")
    return crn_p, cert_p, root_k, int_k, z, r_c, ts_c, p_c


def test_end_to_end_part_a_grid_repair_part_b_and_compact_evidence(tmp_path: Path) -> None:
    crn_p, cert_p, root_k, int_k, _z, r_c, ts_c, p_c = _build_synthetic_crn_fixture(tmp_path)
    v4_crn_bytes_before = crn_p.read_bytes()
    v4_cert_bytes_before = cert_p.read_bytes()

    # 1. Dry-run returns plan cleanly with zero oracle calls
    plan = v5_diag.run_issue18_diagnostics(
        crn_json=crn_p,
        certified_json=cert_p,
        out_json=tmp_path / "dry.json",
        oracle_kind="mock",
        target_steps=("step_root_to_int",),
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert plan["root_reachable_strict_subgraph_before"]["n_strict_steps_reachable_from_root"] == 0
    assert not (tmp_path / "dry.json").exists()

    # 2. Full run with tracked mock factory verifying every created oracle is closed cleanly
    created_oracles: list[Any] = []
    refs = {"step_root_to_int": (r_c, ts_c, p_c, -247.5217)}

    def _tracked_factory(g_lvl: int, c_tol: float, rem: int) -> QuantumOracle:
        ora = v5_diag._Issue18MockOracle(
            grid_level=g_lvl, conv_tol=c_tol, max_calls=rem, reference_geoms=refs
        )
        created_oracles.append(ora)
        return ora

    out_full = tmp_path / "v5_full.json"
    out_compact = tmp_path / "v5_compact.json"
    res = v5_diag.run_issue18_diagnostics(
        crn_json=crn_p,
        certified_json=cert_p,
        out_json=out_full,
        evidence_out=out_compact,
        oracle_kind="mock",
        optimizer="geometric_tric",
        endpoint_optimizer="geometric_tric",
        hessian_method="analytic",
        max_opt_steps=20,
        connectivity_steps=48,
        max_calls=1500,
        target_steps=("step_root_to_int",),
        temperatures_k=(298.15, 600.0),
        oracle_factory=_tracked_factory,
    )

    # All created oracles were properly closed via try/finally
    assert len(created_oracles) >= 5
    assert all(o.closed is True for o in created_oracles)

    # Immutable V4 inputs untouched
    assert crn_p.read_bytes() == v4_crn_bytes_before
    assert cert_p.read_bytes() == v4_cert_bytes_before

    # Part A: grid=2 had -25 cm^-1 soft mode, grid>=3 resolved it, repair certified root edge strictly!
    edge = res["part_a_root_soft_mode_repair"]["edges"]["step_root_to_int"]
    assert edge["grid_diagnosis_classification"] == "xc_grid_noise_resolved_on_finer_grid"
    assert len(edge["grid_sensitivity_at_v4_ts"]) == 4
    assert edge["grid_sensitivity_at_v4_ts"][0]["nu2_cm1"] == pytest.approx(-25.0, abs=1.0)
    assert edge["grid_sensitivity_at_v4_ts"][1]["nu2_cm1"] > 0.0
    assert edge["full_certification_repaired"]["passed_full_certification"] is True

    # Root reachability restored: 0 -> 3 strictly certified reachable steps!
    assert res["summary"]["root_reachable_strict_steps_before"] == 0
    assert res["summary"]["root_reachable_strict_steps_after"] == 3
    assert res["summary"]["root_connectivity_restored"] is True
    assert set(
        res["part_a_root_soft_mode_repair"]["root_reachable_strict_subgraph_after"]["reachable_step_ids"]
    ) == {"step_root_to_int", "step_int_to_prodA", "step_int_to_prodB"}

    # Part B: conformer RMSD + <S^2> + RRHO/qRRHO + multi-level Eyring populated
    conf_int = res["part_b_conformer_spin_rrho_eyring"]["conformer_and_spin_audit"]["by_graph_key"][int_k]
    assert conf_int["n_observations"] >= 2
    assert conf_int["electronic_energy_span_kcal_mol"] > 2.0
    assert all(o["spin_contamination"] is not None for o in conf_int["observations"])

    eyring_ml = res["part_b_conformer_spin_rrho_eyring"]["multi_level_eyring_comparison"]["by_source"][int_k]
    for lvl in ("electronic_only", "electronic_plus_zpe", "rrho_gibbs", "qrrho_gibbs"):
        assert eyring_ml["by_temperature_k"]["298.15"]["levels"][lvl]["available"] is True

    # Both full & compact JSONs and their .sha256 sidecars written; compact has zero raw coord arrays
    assert out_full.is_file() and Path(f"{out_full}.sha256").is_file()
    assert out_compact.is_file() and Path(f"{out_compact}.sha256").is_file()
    compact_text = out_compact.read_text(encoding="utf-8")
    compact_doc = json.loads(compact_text)
    assert compact_doc["schema"] == "rxnrlvr-v5-3-issue18-crn-diag-compact/v1"
    for forbidden_key in ("ts_coords_dft_ang", "r_coords_dft_ang", "p_coords_dft_ang", "ts_coords_ang"):
        assert f'"{forbidden_key}"' not in compact_text


def test_part_a_persistent_mode2_repaired_by_mode_following_displacement(tmp_path: Path) -> None:
    """Verify ±v2 mode-following repairs a persistent negative nu2 ridge that stays <0 across all grids."""
    crn_p, cert_p, _root_k, _int_k, _z, r_c, ts_c, p_c = _build_synthetic_crn_fixture(tmp_path)

    class _RidgeMockOracle(v5_diag._Issue18MockOracle):
        """TS stays index-2 (nu2=-30 cm^-1) at ts_c across ALL grids, but is index-1 once displaced >0.02 A."""

        def compute_hessian_cart(self, mol: MoleculeInput, *, grid_response: bool | None = None) -> HessianResult:
            res = super().compute_hessian_cart(mol, grid_response=grid_response)
            if float(kabsch_rmsd(mol.coords_ang, ts_c)) < 0.02:
                _hmw, evals, evecs_mw, freqs = v5_diag.diagonalize_cartesian_hessian_mw(
                    res.hessian_cart_eh_bohr2, mol.atomic_numbers, mol.coords_ang
                )
                if len(freqs) >= 2 and freqs[0] < -50.0:
                    evals_mod = evals.copy()
                    evals_mod[1] = -((-30.0 / AU_TO_CM1) ** 2)
                    masses = atomic_masses_au(mol.atomic_numbers)
                    sqrt_m3 = np.repeat(np.sqrt(masses), 3)
                    b = evecs_mw * sqrt_m3[:, None]
                    h_mod = 0.5 * (((b * evals_mod) @ b.T) + ((b * evals_mod) @ b.T).T)
                    return HessianResult(
                        hessian_cart_eh_bohr2=h_mod, converged=True, calls_consumed=1, method="analytic_mock"
                    )
            return res

        def _eval_energy_forces(self, mol: MoleculeInput) -> tuple[float, np.ndarray]:
            # Place a stationary displaced saddle at ts_shifted = ts_c + 0.08 * e_y when away from ts_c
            if float(kabsch_rmsd(mol.coords_ang, ts_c)) >= 0.02:
                return super()._eval_energy_forces(
                    MoleculeInput(mol.atomic_numbers, mol.coords_ang, charge=mol.charge, uhf=mol.uhf)
                )
            return super()._eval_energy_forces(mol)

    # Displace reference saddle center slightly so tight opt from ts_c lands at ts_c (where ridge persists),
    # while ±v2 shift lands in the index-1 basin!
    ts_shifted = ts_c.copy()
    ts_shifted[0, 2] += 0.08
    refs_displaced = {"step_root_to_int": (r_c, ts_shifted, p_c, -247.5217)}

    class _ExactRidgeFactoryOracle(_RidgeMockOracle):
        def _eval_energy_forces(self, mol: MoleculeInput) -> tuple[float, np.ndarray]:
            # At ts_c itself force is zero (symmetry ridge); elsewhere harmonic saddle around ts_shifted
            if float(np.max(np.abs(mol.coords_ang - ts_c))) < 1.0e-6:
                return -247.5217, np.zeros_like(mol.coords_ang)
            return super()._eval_energy_forces(mol)

    res = v5_diag.run_issue18_diagnostics(
        crn_json=crn_p,
        certified_json=cert_p,
        out_json=tmp_path / "ridge_full.json",
        oracle_kind="mock",
        optimizer="geometric_tric",
        endpoint_optimizer="geometric_tric",
        hessian_method="analytic",
        max_opt_steps=25,
        connectivity_steps=48,
        max_calls=1500,
        target_steps=("step_root_to_int",),
        temperatures_k=(298.15,),
        oracle_factory=lambda g, tol, rem: _ExactRidgeFactoryOracle(
            grid_level=g, conv_tol=tol, max_calls=rem, reference_geoms=refs_displaced
        ),
    )
    edge = res["part_a_root_soft_mode_repair"]["edges"]["step_root_to_int"]
    assert edge["grid_diagnosis_classification"] == (
        "persistent_negative_nu2_genuine_soft_mode_or_higher_order_saddle"
    )
    # ±v2 displacement at grid=2 ran and repaired the ridge!
    attempt_names = [a["attempt_name"] for a in edge["repair_attempts"]]
    assert "disp_plus_v2_g2" in attempt_names
    assert "disp_minus_v2_g2" in attempt_names
    assert edge["best_repaired_attempt"] in ("disp_plus_v2_g2", "disp_minus_v2_g2")
    assert edge["full_certification_repaired"]["passed_full_certification"] is True


# ---------------------------------------------------------------------------
# 5. routes.py reference_state_policy & v4_2_certify_crn_dft --eyring-reference-mode
# ---------------------------------------------------------------------------
def test_routes_reference_state_policy_and_certify_cli() -> None:
    assert VALID_EYRING_REFERENCE_MODES == ("common_reactant", "local_barrier")

    for bad_mode in ("", "   ", "invalid_mode", None, 123):
        with pytest.raises(ValueError):
            build_eyring_reference_state_policy(bad_mode)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_eyring_branching({"root_species_key": "R", "steps": []}, reference_mode=bad_mode)  # type: ignore[arg-type]

    steps = [
        {
            "step_id": "s_x",
            "source_key": "R",
            "target_key": "P1",
            "r_energy_eh": -100.00,
            "ts_energy_eh": -99.96,
            "barrier_fwd_kcal": 0.04 * HARTREE_TO_KCAL_MOL,
        },
        {
            "step_id": "s_y",
            "source_key": "R",
            "target_key": "P2",
            "r_energy_eh": -100.005,
            "ts_energy_eh": -99.96,
            "barrier_fwd_kcal": 0.045 * HARTREE_TO_KCAL_MOL,
        },
    ]
    res_com = compute_eyring_branching({"root_species_key": "R", "steps": steps}, temperatures_k=(298.15,))
    pol = res_com["reference_state_policy"]
    assert pol["selected_mode"] == "common_reactant"
    assert pol["default_mode"] == "common_reactant"
    assert pol["fast_interconversion_regime"] == "curtin_hammett_common_reactant"
    assert pol["slow_interconversion_regime"] == "conformer_resolved_local_barrier"
    assert pol["requires_common_reference_for_physical_branching"] is True

    res_loc = compute_eyring_branching(
        {"root_species_key": "R", "steps": steps},
        temperatures_k=(298.15,),
        reference_mode="local_barrier",
    )
    assert res_loc["reference_state_policy"]["selected_mode"] == "local_barrier"
    assert res_com["root_summary"]["298.15"]["s_x"] == pytest.approx(0.5, abs=1.0e-12)
    assert res_loc["root_summary"]["298.15"]["s_x"] > 0.99

    # v4_2_certify_crn_dft CLI exposes --eyring-reference-mode cleanly without altering _protocol_signature
    ap = v4_cert.build_arg_parser()
    args_def = ap.parse_args(["--queue", "dummy.json"])
    assert args_def.eyring_reference_mode == "common_reactant"
    args_loc = ap.parse_args(["--queue", "dummy.json", "--eyring-reference-mode", "local_barrier"])
    assert args_loc.eyring_reference_mode == "local_barrier"
    # Protocol signature for DFT verdict resume remains identical regardless of Eyring post-processing mode
    assert v4_cert._protocol_signature(args_def) == v4_cert._protocol_signature(args_loc)

    # _recompute_dft_eyring forwards reference_mode cleanly
    cert_rows = [
        {
            "step_id": "s_x",
            "r_key": "R",
            "p_key": "P1",
            "channel_key": "c1",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
            "r_dft_energy_eh": -100.00,
            "ts_energy_eh": -99.96,
            "dft_barrier_fwd_kcal": 0.04 * HARTREE_TO_KCAL_MOL,
            "protocol_signature": {"grid_level": 2},
        },
        {
            "step_id": "s_y",
            "r_key": "R",
            "p_key": "P2",
            "channel_key": "c2",
            "passed_full_certification": True,
            "curvature_unconfirmed": False,
            "r_dft_energy_eh": -100.005,
            "ts_energy_eh": -99.96,
            "dft_barrier_fwd_kcal": 0.045 * HARTREE_TO_KCAL_MOL,
            "protocol_signature": {"grid_level": 2},
        },
    ]
    ey_com = v4_cert._recompute_dft_eyring(
        cert_rows, root_species_key="R", temperatures_k=(298.15,), reference_mode="common_reactant"
    )
    ey_loc = v4_cert._recompute_dft_eyring(
        cert_rows, root_species_key="R", temperatures_k=(298.15,), reference_mode="local_barrier"
    )
    assert ey_com["reference_state_policy"]["selected_mode"] == "common_reactant"
    assert ey_loc["reference_state_policy"]["selected_mode"] == "local_barrier"
    assert ey_com["root_summary"]["298.15"]["s_x"] == pytest.approx(0.5, abs=1.0e-12)
    assert ey_loc["root_summary"]["298.15"]["s_x"] > 0.99


# ---------------------------------------------------------------------------
# 6. Torch-free QC environment import check
# ---------------------------------------------------------------------------
def test_v5_3_issue18_script_is_strictly_torch_free() -> None:
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    code = (
        "import importlib.util, sys; sys.modules['torch'] = None; "
        "import rxnrlvr.crn.routes; "
        "spec = importlib.util.spec_from_file_location('v5_3', 'scripts/v5_3_issue18_crn_diag.py'); "
        "mod = importlib.util.module_from_spec(spec); sys.modules['v5_3'] = mod; spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None; "
        "assert hasattr(mod, 'compute_rrho_thermochemistry'); "
        "assert hasattr(mod, 'run_issue18_diagnostics'); "
        "print('V5_3_TORCH_FREE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True
    )
    assert "V5_3_TORCH_FREE_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 7. Verifier #41 regressions: Bug 1 (13-key v4 protocol_signature), Bug 2 (grid=3 Part B), Guard 3 (rerouted p_key)
# ---------------------------------------------------------------------------
def test_bug1_v4_13key_protocol_signature_parity_no_false_mixed_proto(tmp_path: Path) -> None:
    """Repaired edge at baseline (grid=2, conv_tol=1e-8) must match archived 13-key v4 signature (no conv_tol)."""
    rec = make_synthetic_dataset(1, seed=11)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    z = np.asarray(rec.atomic_numbers, dtype=np.int32)
    r_c = np.asarray(rec.r_coords_ang, dtype=np.float64)
    ts_c = np.asarray(rec.ts_coords_ang, dtype=np.float64)
    p_c = np.asarray(rec.p_coords_ang, dtype=np.float64)
    q, uhf = 0.0, 1
    root_k, _ = canonical_graph_key(z, covalent_adjacency(z, r_c), charge=q, uhf=uhf)
    int_k, _ = canonical_graph_key(z, covalent_adjacency(z, p_c), charge=q, uhf=uhf)

    # Exact 13-key archived n2 protocol_signature (NO 'conv_tol' key!)
    v4_proto_13 = {
        "xc": "wb97x",
        "basis": "def2-svp",
        "grid_level": 2,
        "density_fit": False,
        "grid_response": True,
        "hessian_method": "analytic",
        "optimizer": "geometric_tric",
        "endpoint_optimizer": "geometric_tric",
        "verify_endpoint_hessians": True,
        "max_endpoint_grad_rms_meh": 1.5,
        "ts_nu2_min_cm1": 0.0,
        "min_imag_tol_cm1": 0.0,
        "certify_rerouted_endpoints": True,
    }
    assert "conv_tol" not in v4_proto_13

    crn_doc = {
        "schema": "rxnrlvr-crn-discovery/v4",
        "reactant_id": "synth_rad_0",
        "root_species_key": root_k,
        "species": {
            root_k: {"atomic_numbers": z.tolist(), "charge": q, "uhf": uhf, "coords_ang": r_c.tolist()},
            int_k: {"atomic_numbers": z.tolist(), "charge": q, "uhf": uhf, "coords_ang": p_c.tolist()},
        },
        "steps": [
            {
                "step_id": "step_int_to_root",
                "source_key": int_k,
                "target_key": root_k,
                "channel_key": "chan_i_r",
                "generation": 2,
                "atomic_numbers": z.tolist(),
                "charge": q,
                "uhf": uhf,
                "r_coords_ang": p_c.tolist(),
                "ts_coords_ang": ts_c.tolist(),
                "p_coords_ang": r_c.tolist(),
            },
            {
                "step_id": "step_int_to_prodA",
                "source_key": int_k,
                "target_key": "graph_prodA",
                "channel_key": "chan_i_a",
                "generation": 2,
                "atomic_numbers": z.tolist(),
                "charge": q,
                "uhf": uhf,
                "r_coords_ang": p_c.tolist(),
                "ts_coords_ang": ts_c.tolist(),
                "p_coords_ang": r_c.tolist(),
            },
        ],
    }
    cert_doc = {
        "schema": "rxnrlvr-crn-dft-certified/v4",
        "reactant_id": "synth_rad_0",
        "label": "H_NFT_D1",
        "formula": "C2H2",
        "root_species_key": root_k,
        "certifications": [
            {
                "priority_rank": 12,
                "step_id": "step_int_to_root",
                "reactant_id": "synth_rad_0",
                "r_key": int_k,
                "p_key": root_k,
                "channel_key": "chan_i_r",
                "passed_full_certification": False,
                "failure_reason": "non_index1",
                "optts_converged": True,
                "ts_is_index1": False,
                "ts_nu1_cm1": -1979.7,
                "ts_nu2_cm1": -22.3,
                "ts_grad_rms_meh": 0.47,
                "ts_grad_max_meh": 1.10,
                "ts_energy_eh": -247.5217,
                "ts_spin_contamination": 0.0047,
                "ts_coords_dft_ang": ts_c.tolist(),
                "r_coords_dft_ang": p_c.tolist(),
                "p_coords_dft_ang": r_c.tolist(),
                "r_dft_energy_eh": None,
                "p_dft_energy_eh": None,
                "gfn2_barrier_fwd_kcal": 38.5,
                "protocol_signature": dict(v4_proto_13),
            },
            {
                "priority_rank": 2,
                "step_id": "step_int_to_prodA",
                "reactant_id": "synth_rad_0",
                "r_key": int_k,
                "p_key": "graph_prodA",
                "channel_key": "chan_i_a",
                "passed_full_certification": True,
                "curvature_unconfirmed": False,
                "failure_reason": None,
                "optts_converged": True,
                "ts_is_index1": True,
                "ts_nu1_cm1": -606.2,
                "ts_nu2_cm1": 132.4,
                "ts_energy_eh": -247.5448,
                "r_dft_energy_eh": -247.5965,
                "p_dft_energy_eh": -247.5528,
                "dft_barrier_fwd_kcal": (-247.5448 - (-247.5965)) * HARTREE_TO_KCAL_MOL,
                "r_grad_rms_meh": 0.19,
                "p_grad_rms_meh": 0.19,
                "r_min_nu1_cm1": 24.0,
                "p_min_nu1_cm1": 114.4,
                "r_is_minimum": True,
                "p_is_minimum": True,
                "ts_spin_contamination": 0.019,
                "ts_coords_dft_ang": ts_c.tolist(),
                "r_coords_dft_ang": p_c.tolist(),
                "p_coords_dft_ang": r_c.tolist(),
                "protocol_signature": dict(v4_proto_13),
            },
        ],
    }
    crn_p = tmp_path / "crn_b1.json"
    cert_p = tmp_path / "cert_b1.json"
    crn_p.write_text(json.dumps(crn_doc), encoding="utf-8")
    cert_p.write_text(json.dumps(cert_doc), encoding="utf-8")

    # Mock oracle where step_int_to_root repairs at baseline grid=2 (via ±v2 displacement)
    refs = {"step_int_to_root": (p_c, ts_c, r_c, -247.5217)}
    res = v5_diag.run_issue18_diagnostics(
        crn_json=crn_p,
        certified_json=cert_p,
        out_json=tmp_path / "b1_out.json",
        oracle_kind="mock",
        optimizer="geometric_tric",
        endpoint_optimizer="geometric_tric",
        hessian_method="analytic",
        max_opt_steps=20,
        connectivity_steps=48,
        max_calls=1500,
        target_steps=("step_int_to_root",),
        temperatures_k=(298.15,),
        oracle_factory=lambda g, tol, rem: v5_diag._Issue18MockOracle(
            grid_level=g, conv_tol=tol, max_calls=rem, reference_geoms=refs
        ),
    )

    rep_cert = res["part_a_root_soft_mode_repair"]["edges"]["step_int_to_root"]["full_certification_repaired"]
    assert rep_cert["passed_full_certification"] is True
    assert rep_cert["repair_grid_level"] == 2
    assert rep_cert["protocol_matches_v4_grid2"] is True
    assert "conv_tol" not in rep_cert["protocol_signature"]
    assert rep_cert["protocol_signature"] == v4_proto_13

    # Neither multi-level Eyring nor routes.py falsely flags mixed_protocol_signature on int_k!
    ml_int = res["part_b_conformer_spin_rrho_eyring"]["multi_level_eyring_comparison"]["by_source"][int_k]
    assert ml_int["mixed_protocol_signature"] is False
    for lvl in ("electronic_only", "electronic_plus_zpe", "rrho_gibbs", "qrrho_gibbs"):
        assert ml_int["by_temperature_k"]["298.15"]["levels"][lvl]["available"] is True
    routes_blk = res["part_b_conformer_spin_rrho_eyring"]["routes_eyring_common_reactant"]["by_temperature_k"][
        "298.15"
    ]["by_source"][int_k]
    assert routes_blk["energy_reference_mode_used"] == "common_reactant"


def test_bug2_grid3_repair_part_b_protocol_matched_and_cross_grid_guarded(tmp_path: Path) -> None:
    """When Part A repairs at grid=3, Part B must evaluate its thermo on grid=3 and never subtract E(g3)-E(g2)."""
    crn_p, cert_p, root_k, int_k, z, r_c, ts_c, p_c = _build_synthetic_crn_fixture(tmp_path)
    refs = {"step_root_to_int": (r_c, ts_c, p_c, -247.5217)}

    class _Grid3OnlyIndex1Oracle(v5_diag._Issue18MockOracle):
        """All grid<=2 TS Hessians keep nu2=-25 cm^-1; grid>=3 fixes nu2>0 and shifts energy by +0.01 Eh."""

        def _eval_energy_forces(self, mol: MoleculeInput) -> tuple[float, np.ndarray]:
            e, f = super()._eval_energy_forces(mol)
            grid_offset = 0.01 if self.grid_level >= 3 else 0.0  # +6.275 kcal/mol grid shift
            return e + grid_offset, f

        def compute_hessian_cart(self, mol: MoleculeInput, *, grid_response: bool | None = None) -> HessianResult:
            res = super().compute_hessian_cart(mol, grid_response=grid_response)
            if self.grid_level <= 2:
                _hmw, evals, evecs_mw, freqs = v5_diag.diagonalize_cartesian_hessian_mw(
                    res.hessian_cart_eh_bohr2, mol.atomic_numbers, mol.coords_ang
                )
                if len(freqs) >= 2 and freqs[0] < -50.0:
                    evals_mod = evals.copy()
                    evals_mod[1] = -((-25.0 / AU_TO_CM1) ** 2)
                    masses = atomic_masses_au(mol.atomic_numbers)
                    sqrt_m3 = np.repeat(np.sqrt(masses), 3)
                    b = evecs_mw * sqrt_m3[:, None]
                    h_mod = 0.5 * (((b * evals_mod) @ b.T) + ((b * evals_mod) @ b.T).T)
                    return HessianResult(
                        hessian_cart_eh_bohr2=h_mod, converged=True, calls_consumed=1, method="analytic_mock"
                    )
            return res

    res = v5_diag.run_issue18_diagnostics(
        crn_json=crn_p,
        certified_json=cert_p,
        out_json=tmp_path / "b2_out.json",
        oracle_kind="mock",
        optimizer="geometric_tric",
        endpoint_optimizer="geometric_tric",
        hessian_method="analytic",
        max_opt_steps=20,
        connectivity_steps=48,
        max_calls=1500,
        target_steps=("step_root_to_int",),
        temperatures_k=(298.15,),
        oracle_factory=lambda g, tol, rem: _Grid3OnlyIndex1Oracle(
            grid_level=g, conv_tol=tol, max_calls=rem, reference_geoms=refs
        ),
    )

    rep_cert = res["part_a_root_soft_mode_repair"]["edges"]["step_root_to_int"]["full_certification_repaired"]
    assert rep_cert["passed_full_certification"] is True
    assert rep_cert["repair_grid_level"] == 3
    assert rep_cert["protocol_matches_v4_grid2"] is False

    # Part B evaluated repaired step_root_to_int TS on grid=3 (NOT grid=2!), preserving exact 1 imag mode!
    part_b_conf = res["part_b_conformer_spin_rrho_eyring"]["conformer_and_spin_audit"]
    ts_th = part_b_conf["per_step_thermochemistry"]["step_root_to_int"]["ts"]
    assert ts_th["grid_level"] == 3
    assert ts_th["protocol_tag"] == "g3_t1e-08"
    assert ts_th["thermochemistry"]["n_imaginary_excluded"] == 1
    assert ts_th["thermochemistry"]["warnings"] == []

    # Shared graph int_k mixes g2 (from archived prodA/prodB) and g3 (from repaired P of step_root_to_int):
    # energy span stays purely within g2 (~3.07 kcal/mol, NOT inflated by +6.275 kcal/mol grid offset),
    # and cross-protocol pairs report protocol_mismatch=True & delta_e=None!
    int_audit = part_b_conf["by_graph_key"][int_k]
    assert int_audit["has_mixed_protocols"] is True
    assert int_audit["primary_protocol_tag"] == "g2_t1e-08"
    assert int_audit["electronic_energy_span_kcal_mol"] == pytest.approx(
        (-247.5479 - (-247.5528)) * HARTREE_TO_KCAL_MOL, abs=1.0e-2
    )
    cross_pairs = [p for p in int_audit["pairwise_rmsd"] if p["protocol_mismatch"]]
    assert len(cross_pairs) >= 2
    for cp in cross_pairs:
        assert cp["delta_e_b_minus_a_kcal_mol"] is None
    # Low-RMSD cross-protocol pair P(g3) vs R_prodA(g2) is classified 'same_conformer' purely by RMSD despite +0.01 Eh shift!
    same_geom_cross = [p for p in cross_pairs if p["rmsd_heavy_ang"] <= 0.15]
    assert same_geom_cross and all(p["classification"] == "same_conformer" for p in same_geom_cross)

    # Guard #3: rerouted product (irc_connects_discovered_p=False) is filed under its actual DFT graph key
    rerouted_row = {
        "priority_rank": 99,
        "step_id": "step_rerouted_p",
        "r_key": int_k,
        "p_key": "wrong_gfn2_expected_p_key",
        "passed_full_certification": False,
        "rerouted_certified": True,
        "irc_connects_discovered_p": False,
        "r_dft_energy_eh": -247.55,
        "p_dft_energy_eh": -247.56,
        "r_coords_dft_ang": p_c.tolist(),
        "p_coords_dft_ang": r_c.tolist(),  # actual DFT geometry has graph key root_k!
        "protocol_signature": {"grid_level": 2},
    }
    step_meta_rr = {"step_rerouted_p": {"atomic_numbers": z.tolist(), "charge": 0.0, "uhf": 1}}
    tracker_rr = v5_diag._BudgetTracker(max_calls=50)
    conf_rr, _ = v5_diag.run_conformer_spin_rrho_audit(
        certified_rows=[rerouted_row],
        step_meta=step_meta_rr,
        oracle_factory=lambda g, tol, rem: v5_diag._Issue18MockOracle(
            grid_level=g, conv_tol=tol, max_calls=rem, reference_geoms=refs
        ),
        tracker=tracker_rr,
        expected_track="mock",
        hessian_method="analytic",
        grid_response=True,
        temperatures_k=(298.15,),
        qrrho_cutoff_cm1=100.0,
    )
    assert "wrong_gfn2_expected_p_key" not in conf_rr["by_graph_key"]
    assert root_k in conf_rr["by_graph_key"]

