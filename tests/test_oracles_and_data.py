"""Clean-room unit tests for rxnrlvr geometry, capability-gated oracles, and zero-leakage datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rxnrlvr.data import (
    audit_zero_overlap,
    load_records_npz,
    make_synthetic_dataset,
    molecular_formula,
    precompute_reactant_electronic_features,
    read_refdata_xyz,
    save_records_npz,
    split_zero_overlap_by_reactant_and_formula,
)
from rxnrlvr.geometry import (
    approximate_be_from_graph,
    be_change_reaction_seed,
    canonical_channel_key,
    canonical_graph_key,
    covalent_adjacency,
    harmonic_laplacian_factor,
    kabsch_align,
    kabsch_rmsd,
)
from rxnrlvr.oracles import (
    AIMNet2Oracle,
    CapabilityRoutedOracle,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    build_oracle,
)


def test_harmonic_mock_oracle_fd_force_parity_and_e3_invariance() -> None:
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    mol = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang + 0.04, charge=0.0, uhf=0)

    fd = oracle.verify_finite_difference(mol, delta_bohr=1.0e-4)
    assert fd["converged"] is True
    assert fd["max_abs_err_eh_bohr"] < 1.0e-7

    # Random orthogonal transform (including reflection) + translation
    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q_mat[:, 0] *= -1.0  # reflection det=-1
    t_vec = np.array([3.2, -1.7, 0.9])
    mol_rot = MoleculeInput(rec.atomic_numbers, mol.coords_ang @ q_mat.T + t_vec, charge=0.0, uhf=0)
    e1, f1, ok1, _ = oracle.evaluate_one(mol)
    e2, f2, ok2, _ = oracle.evaluate_one(mol_rot)
    assert ok1 and ok2 and f1 is not None and f2 is not None
    assert abs(e1 - e2) < 1.0e-12
    assert float(np.max(np.abs(f1 @ q_mat.T - f2))) < 1.0e-11


def test_aimnet2_strict_open_shell_and_element_capability_gating(tmp_path: Path) -> None:
    dummy_pt = tmp_path / "dummy.pt"
    dummy_pt.write_bytes(b"placeholder")
    ora = AIMNet2Oracle(model_path=dummy_pt, variant="aimnet2_wb97m_d3")
    assert ora.capabilities.supports_open_shell is False
    assert ora.capabilities.supports_charged is True

    rad = MoleculeInput(np.array([8, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]), charge=0.0, uhf=1)
    with pytest.raises(ValueError, match="open-shell"):
        ora.validate_molecule(rad)

    metal = MoleculeInput(np.array([26, 1], np.int32), np.array([[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]]), charge=0.0, uhf=0)
    with pytest.raises(ValueError, match="atomic numbers"):
        ora.validate_molecule(metal)

    with pytest.raises(RuntimeError, match="not installed"):
        build_oracle("sc_rxn_xtb_cc")


def test_capability_routed_oracle_dispatch(tmp_path: Path) -> None:
    from dataclasses import replace

    rec = make_synthetic_dataset(1, seed=4)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None

    class _ClosedOnlyMock(HarmonicSaddleMockOracle):
        @property
        def capabilities(self):  # type: ignore[override]
            return replace(
                super().capabilities,
                name="mock_closed_only",
                supports_open_shell=False,
                supported_elements=frozenset({1, 6, 8}),
            )

    primary = _ClosedOnlyMock(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    fallback = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    routed = CapabilityRoutedOracle(primary, fallback)
    m_closed = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)
    m_open = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=1)
    res = routed.evaluate_batch([m_closed, m_open], want_forces=True)
    assert res.converged.tolist() == [True, True]
    assert routed.primary_calls == 1
    assert routed.fallback_calls == 1
    assert routed.total_calls == 2


def test_single_ended_firewall_and_npz_roundtrip(tmp_path: Path) -> None:
    recs = make_synthetic_dataset(6, seed=3)
    rec0 = recs[0]
    assert rec0.ts_coords_ang is not None and rec0.p_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec0.r_coords_ang, rec0.ts_coords_ang, rec0.p_coords_ang)
    stats = precompute_reactant_electronic_features(recs, oracle, include_product=False)
    assert stats["r_converged"] == 6
    assert all(r.r_elec_cond is not None and r.r_elec_cond.shape == (4, 4) for r in recs)
    assert all(r.r_energy_eh is not None for r in recs)

    stripped = [r.strip_targets_for_single_ended() for r in recs]
    for sr in stripped:
        assert sr.p_coords_ang is None
        assert sr.ts_coords_ang is None
        assert sr.b_p is None
        assert sr.p_elec_cond is None
        assert sr.ref_barrier_fwd_kcal is None

    npz_file = tmp_path / "stripped.npz"
    sha = save_records_npz(stripped, npz_file)
    assert len(sha) == 64
    reloaded = load_records_npz(npz_file)
    assert len(reloaded) == 6
    assert all(r.p_coords_ang is None and r.ts_coords_ang is None for r in reloaded)
    assert reloaded[0].parent_group == stripped[0].parent_group


def test_canonical_keys_permutation_invariance_and_be_seed() -> None:
    rec = make_synthetic_dataset(1, seed=1)[0]
    assert rec.p_coords_ang is not None and rec.b_r is not None and rec.b_p is not None
    z = rec.atomic_numbers
    adj_r = covalent_adjacency(z, rec.r_coords_ang)
    adj_p = covalent_adjacency(z, rec.p_coords_ang)
    k1, _ = canonical_channel_key(z, adj_r, adj_p, charge=0.0, uhf=0)

    perm = np.array([2, 3, 0, 1], dtype=np.int64)
    k2, _ = canonical_channel_key(z[perm], adj_r[np.ix_(perm, perm)], adj_p[np.ix_(perm, perm)], charge=0.0, uhf=0)
    assert k1 == k2

    # Different electronic state changes canonical graph key
    g_neut, _ = canonical_graph_key(z, adj_r, charge=0.0, uhf=0)
    g_rad, _ = canonical_graph_key(z, adj_r, charge=0.0, uhf=2)
    assert g_neut != g_rad

    # Conserved BE sum matches valence electrons - charge
    be = approximate_be_from_graph(z, adj_r, charge=-1.0, uhf=0)
    assert np.allclose(be, be.T, atol=0.0)
    assert abs(float(be.sum()) - (4 + 1 + 6 + 1 + 1)) < 1.0e-12

    # Product-free BE reaction seed is unit norm and zero centroid
    seed = be_change_reaction_seed(rec.ts_coords_ang, rec.b_p - rec.b_r)  # type: ignore[arg-type]
    assert seed is not None
    assert abs(float(np.linalg.norm(seed)) - 1.0) < 1.0e-12
    assert float(np.max(np.abs(seed.mean(axis=0)))) < 1.0e-12

    # Harmonic Laplacian factor is symmetric and well-conditioned
    hf = harmonic_laplacian_factor(adj_r)
    assert np.allclose(hf, hf.T, atol=1.0e-12)


def test_refdata_xyz_explicit_state_parsing_and_quarantine(tmp_path: Path) -> None:
    p_bh9 = tmp_path / "bh9.xyz"
    p_bh9.write_text("2\n-1 2\nO 0.0 0.0 0.0\nH 0.97 0.0 0.0\n", encoding="utf-8")
    z, pos, q, uhf = read_refdata_xyz(p_bh9)
    assert z.tolist() == [8, 1] and q == -1.0 and uhf == 1 and pos.shape == (2, 3)

    p_cyc = tmp_path / "cyc.xyz"
    p_cyc.write_text("2\ncharge = 1 mult = 3\nO 0.0 0.0 0.0\nH 0.97 0.0 0.0\n", encoding="utf-8")
    _, _, q2, uhf2 = read_refdata_xyz(p_cyc)
    assert q2 == 1.0 and uhf2 == 2

    p_bad = tmp_path / "missing_state.xyz"
    p_bad.write_text("2\n\nO 0.0 0.0 0.0\nH 0.97 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing explicit charge/multiplicity"):
        read_refdata_xyz(p_bad)


def test_zero_overlap_split_and_kabsch() -> None:
    recs = make_synthetic_dataset(8, seed=2)
    # Assign distinct formulas and reactant graphs so grouped split separates cleanly
    for i, r in enumerate(recs):
        r.formula = f"F{i % 4}"
        r.reactant_graph_key = f"graph_{i % 4}"
    pool, blind = split_zero_overlap_by_reactant_and_formula(recs, pool_fraction=0.5, seed=0)
    audit = audit_zero_overlap(pool, blind)
    assert audit["zero_leakage_pass"] is True
    assert molecular_formula(np.array([6, 1, 1, 1, 1, 8])) == "CH4O"

    a = recs[0].r_coords_ang
    ang = 0.7
    rot = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    b = a @ rot.T + np.array([2.5, -1.0, 4.0])
    assert kabsch_rmsd(kabsch_align(b, a), a) < 1.0e-12


def test_molecule_input_requires_explicit_electronic_state() -> None:
    cls = MoleculeInput
    z = np.array([1, 1], np.int32)
    x = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    with pytest.raises(TypeError):
        cls(z, x)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        cls(z, x, charge=0.0)  # type: ignore[call-arg]


def test_saddle_verifier_fails_closed_on_endpoint_scf_failure() -> None:
    from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier

    rec = make_synthetic_dataset(1, seed=5)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None

    class _EndpointFailOracle(HarmonicSaddleMockOracle):
        def __init__(self, fail_idx: int) -> None:
            super().__init__(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
            self._fail_idx = fail_idx

        def evaluate_batch(self, molecules, **kwargs):  # type: ignore[override]
            res = super().evaluate_batch(molecules, **kwargs)
            conv = res.converged.copy()
            if self._fail_idx < len(conv):
                conv[self._fail_idx] = False
            from dataclasses import replace

            return replace(res, converged=conv)

    m_ts = MoleculeInput(rec.atomic_numbers, rec.ts_coords_ang, charge=0.0, uhf=0)
    m_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=0.0, uhf=0)
    m_p = MoleculeInput(rec.atomic_numbers, rec.p_coords_ang, charge=0.0, uhf=0)

    r_se = MatrixFreeSaddleVerifier(_EndpointFailOracle(1)).verify_single_ended(m_ts, m_r)
    assert r_se.status == "scf_fail" and not r_se.converged and np.isnan(r_se.barrier_fwd_kcal)

    r_de_r = MatrixFreeSaddleVerifier(_EndpointFailOracle(1)).verify_double_ended(m_ts, m_r, m_p)
    assert r_de_r.status == "scf_fail" and np.isnan(r_de_r.barrier_fwd_kcal)

    r_de_p = MatrixFreeSaddleVerifier(_EndpointFailOracle(2)).verify_double_ended(m_ts, m_r, m_p)
    assert r_de_p.status == "scf_fail" and np.isnan(r_de_p.barrier_rev_kcal)
