"""Unit and regression tests for core geometry, data, oracle, and io_utils fixes."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr import (
    CapabilityRoutedOracle,
    GenerativeQCOracle,
    OracleBudgetExceededError,
)
from rxnrlvr.data import (
    connected_components_from_be,
    load_records_npz,
    make_synthetic_dataset,
    parse_qchem_reactant_log,
    precompute_reactant_electronic_features,
    save_records_npz,
    validate_manifest_split_role,
)
from rxnrlvr.geometry import (
    ATOMIC_MASS_AMU,
    COVALENT_RADII_ANG,
    VALENCE_ELECTRONS,
    Z_TO_SYMBOL,
    atomic_masses_au,
    canonical_channel_key,
    canonical_graph_key,
    covalent_adjacency,
    graph_is_same_topology,
)
from rxnrlvr.io_utils import (
    DEFAULT_DATA_DIR,
    assert_no_blind_key_fields,
    assert_not_mapping_key_path,
    atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_bytes,
    sha256_file,
)
from rxnrlvr.oracles import (
    _GFN2_NORB_BY_Z,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    PySCFDftOracle,
    QuantumOracle,
    build_oracle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. geometry.py: PR #15 P0-4 canonical_channel_key, Z=1..86 tables, backend
# ---------------------------------------------------------------------------


def _build_explicit_h_npentane() -> tuple[np.ndarray, np.ndarray]:
    """Explicit-H n-pentane (C0-C1-C2-C3-C4 + 12 H), matching scripts/rxnrlvr_review.py."""
    z = np.array([6] * 5 + [1] * 12, dtype=np.int32)
    r = np.zeros((17, 17), dtype=bool)
    for i in range(4):
        r[i, i + 1] = r[i + 1, i] = True
    for h_idx, c_idx in enumerate([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4], start=5):
        r[h_idx, c_idx] = r[c_idx, h_idx] = True
    return z, r


def _set_edge(adj: np.ndarray, i: int, j: int, val: bool) -> None:
    adj[i, j] = adj[j, i] = val


def test_canonical_channel_key_npentane_site_distinction_and_automorphism_invariance() -> None:
    """PR #15 P0-4: terminal (1,2) vs internal (2,2) C-C cleavage must differ; (1,2) vs (4,5) must match."""
    z, r = _build_explicit_h_npentane()

    # Terminal (1,2) C0-C1 break: break C0-C1, form C0-C2, migrate H10 from C2 to C1
    p_term_12 = r.copy()
    _set_edge(p_term_12, 0, 1, False)
    _set_edge(p_term_12, 0, 2, True)
    _set_edge(p_term_12, 2, 10, False)
    _set_edge(p_term_12, 1, 10, True)

    # Internal (2,2) C1-C2 break: break C1-C2, form C1-C3, migrate H12 from C3 to C2
    p_internal_22 = r.copy()
    _set_edge(p_internal_22, 1, 2, False)
    _set_edge(p_internal_22, 1, 3, True)
    _set_edge(p_internal_22, 3, 12, False)
    _set_edge(p_internal_22, 2, 12, True)

    # Symmetry-equivalent terminal (4,5) C4-C3 break: break C4-C3, form C4-C2, migrate H11 from C2 to C3
    p_term_45 = r.copy()
    _set_edge(p_term_45, 4, 3, False)
    _set_edge(p_term_45, 4, 2, True)
    _set_edge(p_term_45, 2, 11, False)
    _set_edge(p_term_45, 3, 11, True)

    # Symmetry-equivalent internal (3,2) C3-C2 break: break C3-C2, form C3-C1, migrate H8 from C1 to C2
    p_internal_32 = r.copy()
    _set_edge(p_internal_32, 3, 2, False)
    _set_edge(p_internal_32, 3, 1, True)
    _set_edge(p_internal_32, 1, 8, False)
    _set_edge(p_internal_32, 2, 8, True)

    # All four products are isomorphic isopentane and distinct from n-pentane.
    for p in (p_term_12, p_internal_22, p_term_45, p_internal_32):
        assert np.array_equal(p.sum(1), r.sum(1))
        assert not graph_is_same_topology(z, r, p)
        assert graph_is_same_topology(z, p_term_12, p)

    k_12, disp_12 = canonical_channel_key(z, r, p_term_12)
    k_22, _ = canonical_channel_key(z, r, p_internal_22)
    k_45, _ = canonical_channel_key(z, r, p_term_45)
    k_32, _ = canonical_channel_key(z, r, p_internal_32)

    assert re.fullmatch(r"chan_[0-9a-f]{16}", k_12)
    assert "[B=[(1, 6), (6, 6)]|F=[(1, 6), (6, 6)]]" in disp_12
    assert k_12 != k_22, "Non-equivalent terminal (1,2) and internal (2,2) C-C breaks collided!"
    assert k_12 == k_45, "Symmetry-equivalent terminal (1,2) and (4,5) C-C breaks must share key!"
    assert k_22 == k_32, "Symmetry-equivalent internal (2,2) and (3,2) C-C breaks must share key!"

    # Random atom permutations must preserve the channel key.
    rng = np.random.default_rng(2026)
    for _ in range(5):
        perm = rng.permutation(len(z))
        k_perm, _ = canonical_channel_key(z[perm], r[np.ix_(perm, perm)], p_term_12[np.ix_(perm, perm)])
        assert k_perm == k_12
        k_perm_int, _ = canonical_channel_key(
            z[perm], r[np.ix_(perm, perm)], p_internal_22[np.ix_(perm, perm)]
        )
        assert k_perm_int == k_22

    # Different electronic state yields distinct channel key.
    k_rad, _ = canonical_channel_key(z, r, p_term_12, charge=1.0, uhf=1)
    assert k_rad != k_12


def test_canonical_channel_key_symmetric_ring_distinction() -> None:
    """Distinguish non-equivalent multi-bond cleavages on symmetric C6 ring while preserving rotations."""
    z = np.array([6] * 6, dtype=np.int32)
    ring = np.zeros((6, 6), dtype=bool)
    for i in range(6):
        _set_edge(ring, i, (i + 1) % 6, True)

    # Break adjacent-separated (0,1) & (2,3) vs opposite (0,1) & (3,4)
    p_meta = ring.copy()
    _set_edge(p_meta, 0, 1, False)
    _set_edge(p_meta, 2, 3, False)

    p_meta_rot = ring.copy()
    _set_edge(p_meta_rot, 1, 2, False)
    _set_edge(p_meta_rot, 3, 4, False)

    p_para = ring.copy()
    _set_edge(p_para, 0, 1, False)
    _set_edge(p_para, 3, 4, False)

    k_meta, _ = canonical_channel_key(z, ring, p_meta)
    k_meta_rot, _ = canonical_channel_key(z, ring, p_meta_rot)
    k_para, _ = canonical_channel_key(z, ring, p_para)

    assert k_meta == k_meta_rot
    assert k_meta != k_para


def test_element_tables_complete_z1_to_86_and_gfn2_norb() -> None:
    expected = set(range(1, 87))
    assert set(Z_TO_SYMBOL.keys()) == expected
    assert set(ATOMIC_MASS_AMU.keys()) == expected
    assert set(COVALENT_RADII_ANG.keys()) == expected
    assert set(VALENCE_ELECTRONS.keys()) == expected
    assert expected.issubset(set(_GFN2_NORB_BY_Z.keys()))

    for z in range(1, 87):
        assert np.isfinite(ATOMIC_MASS_AMU[z]) and ATOMIC_MASS_AMU[z] > 0.0
        assert np.isfinite(COVALENT_RADII_ANG[z]) and 0.2 <= COVALENT_RADII_ANG[z] <= 3.0
        assert VALENCE_ELECTRONS[z] >= 1
        assert VALENCE_ELECTRONS[z] % 2 == z % 2, f"Parity mismatch for Z={z}"
        assert _GFN2_NORB_BY_Z[z] in (1, 4, 9), f"Unexpected GFN2 norb for Z={z}"

    # Spot-check transition metals & heavy elements in atomic_masses_au
    masses = atomic_masses_au(np.array([22, 24, 26, 42, 46, 78, 79, 86], dtype=np.int32))
    assert np.all(np.isfinite(masses)) and np.all(masses > 0.0)


def test_canonical_graph_key_backend_option() -> None:
    rec = make_synthetic_dataset(1, seed=11)[0]
    z = rec.atomic_numbers
    adj = covalent_adjacency(z, rec.r_coords_ang)

    k_wl, d_wl = canonical_graph_key(z, adj, charge=0.0, uhf=0, backend="wl")
    assert k_wl.startswith("graph_") and d_wl.startswith("WL3:")

    perm = np.array([3, 1, 0, 2], dtype=np.int64)
    k_wl_p, d_wl_p = canonical_graph_key(z[perm], adj[np.ix_(perm, perm)], charge=0.0, uhf=0, backend="wl")
    assert k_wl == k_wl_p and d_wl == d_wl_p

    k_auto, d_auto = canonical_graph_key(z, adj, charge=0.0, uhf=0, backend="auto")
    k_default, d_default = canonical_graph_key(z, adj, charge=0.0, uhf=0)
    assert (k_auto, d_auto) == (k_default, d_default)

    try:
        import rdkit  # noqa: F401

        has_rdkit = True
    except ImportError:
        has_rdkit = False
    if has_rdkit:
        k_rd, d_rd = canonical_graph_key(z, adj, charge=0.0, uhf=0, backend="rdkit")
        assert (k_rd, d_rd) == (k_auto, d_auto)
        assert not d_rd.startswith("WL3:")

    with pytest.raises(ValueError, match="Unsupported canonical_graph_key backend"):
        canonical_graph_key(z, adj, backend="invalid_backend")


# ---------------------------------------------------------------------------
# 2. data.py: float64 NPZ, parse_qchem_reactant_log, BE components, manifest
# ---------------------------------------------------------------------------


def test_save_records_npz_preserves_float64_coordinates(tmp_path: Path) -> None:
    recs = make_synthetic_dataset(2, seed=9)
    # Inject sub-float32 precision perturbations (~1e-11 Å) that float32 would destroy
    delta = np.array(
        [
            [1.234567890123e-9, -9.876543210987e-10, 4.567890123456e-11],
            [-2.345678901234e-9, 8.765432109876e-10, -5.678901234567e-11],
            [3.456789012345e-9, -7.654321098765e-10, 6.789012345678e-11],
            [-2.345678901234e-9, 8.765432109876e-10, -5.678901234567e-11],
        ],
        dtype=np.float64,
    )
    recs[0].r_coords_ang = recs[0].r_coords_ang + delta
    assert recs[0].p_coords_ang is not None and recs[0].ts_coords_ang is not None
    recs[0].p_coords_ang = recs[0].p_coords_ang + 2.0 * delta
    recs[0].ts_coords_ang = recs[0].ts_coords_ang - 3.0 * delta

    full_path = tmp_path / "full_f64.npz"
    save_records_npz(recs, full_path, single_ended_only=False)
    with np.load(full_path, allow_pickle=True) as raw:
        assert raw["r_coords_ang"].dtype == np.float64
        assert raw["p_coords_ang"].dtype == np.float64
        assert raw["ts_coords_ang"].dtype == np.float64

    reloaded = load_records_npz(full_path)
    assert np.max(np.abs(reloaded[0].r_coords_ang - recs[0].r_coords_ang)) == 0.0
    assert reloaded[0].p_coords_ang is not None and reloaded[0].ts_coords_ang is not None
    assert np.max(np.abs(reloaded[0].p_coords_ang - recs[0].p_coords_ang)) == 0.0
    assert np.max(np.abs(reloaded[0].ts_coords_ang - recs[0].ts_coords_ang)) == 0.0

    se_recs = [r.strip_targets_for_single_ended() for r in recs]
    se_path = tmp_path / "se_f64.npz"
    save_records_npz(se_recs, se_path, single_ended_only=True)
    with np.load(se_path, allow_pickle=True) as raw_se:
        assert raw_se["r_coords_ang"].dtype == np.float64
    reloaded_se = load_records_npz(se_path, require_single_ended=True)
    assert np.max(np.abs(reloaded_se[0].r_coords_ang - se_recs[0].r_coords_ang)) == 0.0


def test_parse_qchem_reactant_log_ported_to_data() -> None:
    good_log = """
$molecule
0 2
C  0.000000  0.000000  0.000000
H  1.080000  0.000000  0.000000
H -0.540000  0.935307  0.000000
H -0.540000 -0.935307  0.000000
$end

**  OPTIMIZATION CONVERGED  **

Coordinates (Angstroms)
  ATOM                X               Y               Z
   1  C       0.0000000000    0.0000000000    0.0000000000
   2  H       1.0800000000    0.0000000000    0.0000000000
   3  H      -0.5400000000    0.9353070000    0.0000000000
   4  H      -0.5400000000   -0.9353070000    0.0000000000

Standard Nuclear Orientation (Angstroms)
   I     Atom           X                Y                Z
------------------------------------------------------------
   1      C       0.0000000000    0.0000000000    0.0000000000
   2      H       1.0800000000    0.0000000000    0.0000000000
   3      H      -0.5400000000    0.9353070000    0.0000000000
   4      H      -0.5400000000   -0.9353070000    0.0000000000
------------------------------------------------------------
"""
    z, coords, chg, uhf = parse_qchem_reactant_log(good_log, label="ch3.log")
    assert z.tolist() == [6, 1, 1, 1]
    assert coords.shape == (4, 3) and coords.dtype == np.float64
    assert chg == 0.0 and uhf == 1

    # Fail closed on missing convergence
    with pytest.raises(ValueError, match="OPTIMIZATION CONVERGED"):
        parse_qchem_reactant_log(good_log.replace("OPTIMIZATION CONVERGED", "NOT DONE"), label="bad.log")

    # Fail closed on unexpected state without allow_other_states
    cation_log = good_log.replace("0 2", "1 1")
    with pytest.raises(ValueError, match="unexpected electronic state"):
        parse_qchem_reactant_log(cation_log, label="cat.log")
    z2, _, chg2, uhf2 = parse_qchem_reactant_log(cation_log, label="cat.log", allow_other_states=True)
    assert z2.tolist() == [6, 1, 1, 1] and chg2 == 1.0 and uhf2 == 0

    # Fail closed on SNO disagreement
    bad_sno = good_log.replace("   2      H       1.0800000000", "   2      H       1.5800000000")
    with pytest.raises(ValueError, match="SNO geometry differs"):
        parse_qchem_reactant_log(bad_sno, label="sno.log")


def test_connected_components_from_be() -> None:
    # Two fragments: {0, 1, 2} and {3, 4}, with non-zero diagonal lone/unpaired electrons
    b = np.array(
        [
            [2.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 2.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 6.0],
        ],
        dtype=np.float64,
    )
    comps = connected_components_from_be(b)
    assert comps == [[0, 1, 2], [3, 4]]

    # Monoatomic species with diagonal lone electrons only -> 2 isolated atoms
    b_iso = np.diag([5.0, 1.0])
    assert connected_components_from_be(b_iso) == [[0], [1]]
    assert connected_components_from_be(np.zeros((0, 0))) == []

    with pytest.raises(ValueError, match="square 2D"):
        connected_components_from_be(np.zeros((2, 3)))


def test_validate_manifest_split_role(tmp_path: Path) -> None:
    # 1. Real repository manifests validate cleanly for expected roles
    v3_manifest = REPO_ROOT / "manifests" / "v3_radical_splits_v1.json"
    v4_manifest = REPO_ROOT / "manifests" / "v4_radical_splits_v1.json"
    res_v3 = validate_manifest_split_role(v3_manifest, expected_role="rl_pool")
    assert res_v3["valid"] is True
    assert "v3_radical_rl_pool" in res_v3["matched_splits"]

    res_v4 = validate_manifest_split_role(v4_manifest, expected_role="blind_test")
    assert res_v4["valid"] is True
    assert "v4_radical_blind_test" in res_v4["matched_splits"]

    # 2. Runtime SHA-256 + role verification against synthetic frozen split files
    rl_file = tmp_path / "v4_radical_rl_pool.npz"
    blind_file = tmp_path / "v4_radical_blind_test.npz"
    rl_file.write_bytes(b"rl_pool_payload_v1")
    blind_file.write_bytes(b"blind_test_payload_v1")
    rl_sha = hashlib.sha256(rl_file.read_bytes()).hexdigest()
    blind_sha = hashlib.sha256(blind_file.read_bytes()).hexdigest()

    mf_path = tmp_path / "manifest.json"
    mf_obj = {
        "schema": "rxnrlvr-v4-radical-splits/v1",
        "dry_run": False,
        "v4_gate_pass": True,
        "gate_failures": [],
        "splits": {
            "v4_radical_rl_pool": {"path": str(rl_file), "sha256": rl_sha, "n_records": 10},
            "v4_radical_blind_test": {"path": str(blind_file), "sha256": blind_sha, "n_records": 5},
        },
    }
    mf_path.write_text(json.dumps(mf_obj), encoding="utf-8")

    # Passes with matching file path or literal 64-hex SHA-256
    ok_path = validate_manifest_split_role(
        mf_path, expected_role="rl_pool", file_sha256_map={"v4_radical_rl_pool": rl_file}
    )
    assert ok_path["verified_files"]["v4_radical_rl_pool"]["sha256"] == rl_sha

    ok_hex = validate_manifest_split_role(
        mf_path, expected_role="blind_test", file_sha256_map={"v4_radical_blind_test": blind_sha}
    )
    assert ok_hex["verified_files"]["v4_radical_blind_test"]["role"] == "blind_test"

    # Cross-role violation rejected fail-closed (blind split passed where rl_pool expected)
    with pytest.raises(ValueError, match="role mismatch"):
        validate_manifest_split_role(
            mf_path, expected_role="rl_pool", file_sha256_map={"v4_radical_blind_test": blind_file}
        )

    # Swapped file content under rl_pool key caught via SHA-256 mismatch + role-confusion hint
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_manifest_split_role(
            mf_path, expected_role="rl_pool", file_sha256_map={"v4_radical_rl_pool": blind_file}
        )

    # Tampered file fails SHA-256 check
    bad_file = tmp_path / "tampered.npz"
    bad_file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_manifest_split_role(
            mf_path, expected_role="rl_pool", file_sha256_map={"v4_radical_rl_pool": bad_file}
        )

    # dry_run or failed gate manifest rejected fail-closed
    bad_mf = tmp_path / "dry_manifest.json"
    bad_mf.write_text(json.dumps({**mf_obj, "dry_run": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="dry_run"):
        validate_manifest_split_role(bad_mf, expected_role="rl_pool")


# ---------------------------------------------------------------------------
# 3. oracles.py & generativeqc_oracle.py fixes
# ---------------------------------------------------------------------------


class _StubDescriptorOracle(QuantumOracle):
    def __init__(
        self,
        *,
        name: str,
        supports_open_shell: bool,
        supports_electronic_features: bool,
        provide_full_descriptors: bool = True,
        provide_q_only: bool = False,
        energy_offset: float = 0.0,
        error_msg: str | None = None,
    ) -> None:
        self.name = name
        self._provide_full = provide_full_descriptors
        self._provide_q_only = provide_q_only
        self._energy_offset = energy_offset
        self._error_msg = error_msg
        self.capabilities = OracleCapabilities(
            name=name,
            supported_elements=frozenset({1, 6, 7, 8}),
            supports_open_shell=supports_open_shell,
            supports_charged=True,
            supports_electronic_features=supports_electronic_features,
            variational_forces=True,
        )

    def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
        n = len(molecules)
        energies = np.array([self._energy_offset - 0.1 * i for i in range(n)], dtype=np.float64)
        forces = (
            [np.full((m.n_atoms, 3), self._energy_offset, dtype=np.float64) for m in molecules]
            if want_forces
            else None
        )
        conv = np.array([self._error_msg is None] * n, dtype=bool)
        exact_s2 = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        s2 = exact_s2 + (0.05 if self._energy_offset < 0 else 0.0)
        q_list = (
            [np.full(m.n_atoms, 0.25 + self._energy_offset, dtype=np.float64) for m in molecules]
            if (self._provide_full or self._provide_q_only)
            else None
        )
        s_list = (
            [np.full(m.n_atoms, 0.50 + float(m.uhf), dtype=np.float64) for m in molecules]
            if self._provide_full
            else None
        )
        w_val = (
            [np.full(m.n_atoms, 1.5 + float(i), dtype=np.float64) for i, m in enumerate(molecules)]
            if self._provide_full
            else None
        )
        w_mat = (
            [np.full((m.n_atoms, m.n_atoms), 0.5, dtype=np.float64) for m in molecules]
            if self._provide_full
            else None
        )
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces,
            converged=conv,
            s2_expectation=s2,
            q_atomic=q_list,
            s_atomic=s_list,
            wiberg_val=w_val,
            wiberg_mat=w_mat,
            calls_consumed=n,
            exact_s2=exact_s2,
            spin_contamination=s2 - exact_s2,
            errors=[self._error_msg] * n,
        )


def test_capability_routed_oracle_electronic_descriptors_and_capabilities() -> None:
    """Critical #3: merge electronic descriptors & errors; never advertise supports_electronic_features when primary lacks it."""
    z = np.array([6, 1], dtype=np.int32)
    coords = np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0]], dtype=np.float64)
    m_closed = MoleculeInput(z, coords, charge=0.0, uhf=0)
    m_open = MoleculeInput(z, coords, charge=0.0, uhf=1)

    # 1. Primary lacks electronic features -> routed must advertise supports_electronic_features=False!
    p_no_elec = _StubDescriptorOracle(
        name="prim_no_elec",
        supports_open_shell=False,
        supports_electronic_features=False,
        provide_full_descriptors=False,
        provide_q_only=True,
        energy_offset=1.0,
    )
    f_full = _StubDescriptorOracle(
        name="fb_full",
        supports_open_shell=True,
        supports_electronic_features=True,
        provide_full_descriptors=True,
        energy_offset=-2.0,
        error_msg="fb_warn_err",
    )
    routed_no_elec = CapabilityRoutedOracle(p_no_elec, f_full)
    assert routed_no_elec.capabilities.supports_electronic_features is False

    res_mix = routed_no_elec.evaluate_batch([m_open, m_closed], want_forces=True)
    # q_atomic provided by both -> merged accurately; s_atomic/wiberg_val missing on primary -> stay None (no fake zeros)
    assert res_mix.q_atomic is not None and len(res_mix.q_atomic) == 2
    assert np.allclose(res_mix.q_atomic[0], -1.75)  # open -> fallback (-2.0 + 0.25)
    assert np.allclose(res_mix.q_atomic[1], 1.25)   # closed -> primary (1.0 + 0.25)
    assert res_mix.s_atomic is None and res_mix.wiberg_val is None and res_mix.wiberg_mat is None
    assert res_mix.errors == ["fb_warn_err", None]
    assert res_mix.exact_s2 is not None and np.allclose(res_mix.exact_s2, [0.75, 0.0])
    assert res_mix.spin_contamination is not None and np.allclose(res_mix.spin_contamination, [0.05, 0.0])

    # 2. Both primary and fallback provide full descriptors -> ALL descriptors merged in original order
    p_full = _StubDescriptorOracle(
        name="prim_full",
        supports_open_shell=False,
        supports_electronic_features=True,
        provide_full_descriptors=True,
        energy_offset=1.0,
    )
    f_ok = _StubDescriptorOracle(
        name="fb_ok",
        supports_open_shell=True,
        supports_electronic_features=True,
        provide_full_descriptors=True,
        energy_offset=-2.0,
    )
    routed_full = CapabilityRoutedOracle(p_full, f_ok)
    assert routed_full.capabilities.supports_electronic_features is True

    res_full = routed_full.evaluate_batch([m_open, m_closed], want_forces=True)
    assert res_full.q_atomic is not None and res_full.s_atomic is not None
    assert res_full.wiberg_val is not None and res_full.wiberg_mat is not None
    assert np.allclose(res_full.q_atomic[0], -1.75) and np.allclose(res_full.q_atomic[1], 1.25)
    assert np.allclose(res_full.s_atomic[0], 1.50) and np.allclose(res_full.s_atomic[1], 0.50)
    assert np.allclose(res_full.wiberg_val[0], 1.5) and np.allclose(res_full.wiberg_val[1], 1.5)
    assert res_full.wiberg_mat[0].shape == (2, 2) and res_full.wiberg_mat[1].shape == (2, 2)
    assert res_full.errors == [None, None]

    # Verify deduplicated precompute_reactant_electronic_features picks up merged descriptors cleanly
    recs = make_synthetic_dataset(2, seed=4)
    recs[0].uhf = 0
    recs[1].uhf = 1
    stats = precompute_reactant_electronic_features(recs, routed_full)
    assert stats["r_converged"] == 2
    assert recs[0].r_elec_cond is not None and recs[1].r_elec_cond is not None
    assert np.allclose(recs[0].r_elec_cond[:, 0], np.tanh(1.25 / 2.0), atol=1e-6)
    assert np.allclose(recs[1].r_elec_cond[:, 0], np.tanh(-1.75 / 2.0), atol=1e-6)


def test_pyscf_subprocess_called_process_error_handled_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_py = tmp_path / "fake_qc_python"
    fake_py.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    ora = PySCFDftOracle(use_gpu=False, qc_python=fake_py)
    monkeypatch.setattr(ora, "_can_run_in_process", lambda: False)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.CalledProcessError(
            returncode=137,
            cmd=[str(fake_py)],
            output="",
            stderr="CUDA out of memory: simulated worker crash",
        )

    monkeypatch.setattr(subprocess, "run", _boom)

    z = np.array([8, 1], dtype=np.int32)
    x = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], dtype=np.float64)
    mols = [MoleculeInput(z, x, charge=0.0, uhf=1), MoleculeInput(z, x + 0.01, charge=0.0, uhf=1)]

    res = ora.evaluate_batch(mols, want_forces=True)
    assert res.converged.tolist() == [False, False]
    assert np.all(np.isnan(res.energies_eh))
    assert res.forces_eh_bohr is not None and all(np.all(np.isnan(f)) for f in res.forces_eh_bohr)
    assert res.errors is not None and all("CUDA out of memory" in str(e) for e in res.errors)
    assert ora.n_failures == 2
    assert ora.last_error is not None and "CUDA out of memory" in ora.last_error

    # Hessian subprocess failure also fails closed without crashing
    h_res = ora.compute_hessian_cart(mols[0])
    assert h_res.converged is False and h_res.hessian_cart_eh_bohr2 is None
    assert h_res.error is not None and "CUDA out of memory" in h_res.error
    assert ora.n_failures == 3


def test_molecule_input_post_init_validation() -> None:
    z = np.array([8, 1], dtype=np.int32)
    x = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], dtype=np.float64)

    # Valid inputs pass (including NaN coordinates for downstream clash detection)
    m_ok = MoleculeInput(z, x, charge=-1.0, uhf=1)
    assert m_ok.n_atoms == 2 and m_ok.multiplicity == 2
    x_nan = x.copy()
    x_nan[0, 0] = np.nan
    assert MoleculeInput(z, x_nan, charge=0, uhf=np.int32(0)).n_atoms == 2

    # Bool / non-finite charge rejected
    for bad_q in (True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), "bad"):
        with pytest.raises(ValueError, match="charge"):
            MoleculeInput(z, x, charge=bad_q, uhf=0)  # type: ignore[arg-type]

    # Bool / non-integer / negative / non-finite uhf rejected
    for bad_u in (True, False, np.bool_(False), -1, 1.5, float("nan"), float("inf"), "bad"):
        with pytest.raises(ValueError, match="uhf"):
            MoleculeInput(z, x, charge=0.0, uhf=bad_u)  # type: ignore[arg-type]

    # Non-(N, 3) coords or non-1D atomic_numbers rejected
    for bad_x in (np.zeros((2, 2)), np.zeros((6,)), np.zeros((3, 3)), np.zeros((2, 3, 1))):
        with pytest.raises(ValueError, match="coords_ang"):
            MoleculeInput(z, bad_x, charge=0.0, uhf=0)

    with pytest.raises(ValueError, match="atomic_numbers"):
        MoleculeInput(z.reshape(2, 1), x, charge=0.0, uhf=0)


def test_no_circular_import_gqc_artifacts_dir_and_torch_free_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Verify AST of oracles.py has no module-level import of generativeqc_oracle
    oracles_src = (REPO_ROOT / "src" / "rxnrlvr" / "oracles.py").read_text(encoding="utf-8")
    tree = ast.parse(oracles_src)
    top_imports = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and "generativeqc_oracle" in ast.dump(node)
    ]
    assert top_imports == [], "oracles.py must not import generativeqc_oracle at top level"

    # 2. Subprocess check: top-level rxnrlvr exports are torch-free and lazy build_oracle works
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    code = (
        "import sys; "
        "import rxnrlvr; "
        "assert 'torch' not in sys.modules; "
        "from rxnrlvr import GenerativeQCOracle, CapabilityRoutedOracle, OracleBudgetExceededError; "
        "from rxnrlvr.oracles import build_oracle, GenerativeQCOracle as LazyGQC; "
        "assert LazyGQC is GenerativeQCOracle; "
        "assert isinstance(build_oracle('generativeqc'), GenerativeQCOracle); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"

    # 3. artifact_cache_dir never defaults to CWD '.artifacts' and is user-scoped under tmp
    monkeypatch.delenv("RXNRLVR_GQC_ARTIFACT_CACHE_DIR", raising=False)
    monkeypatch.delenv("RXNRLVR_GQC_CACHE_DIR", raising=False)
    ora_no_cache = GenerativeQCOracle()
    user_tag = str(os.getuid()) if hasattr(os, "getuid") else os.environ.get("USER", "user")
    expected_tmp = Path(tempfile.gettempdir()) / f"rxnrlvr_gqc_artifacts_{user_tag}"
    assert ora_no_cache.artifact_cache_dir == expected_tmp
    assert ora_no_cache.artifact_cache_dir != Path(".artifacts")

    ora_with_cache = GenerativeQCOracle(cache_dir=tmp_path / "gqc_cache")
    assert ora_with_cache.artifact_cache_dir == (tmp_path / "gqc_cache" / "gqc_artifacts")

    # Sanity check direct top-level imports match oracle classes
    assert issubclass(OracleBudgetExceededError, RuntimeError)
    assert build_oracle("generativeqc").name.startswith("generativeqc_")


# ---------------------------------------------------------------------------
# 4. io_utils.py
# ---------------------------------------------------------------------------


def test_io_utils_helpers_and_blinding_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # safe_git_sha honors RXNRLVR_GIT_SHA, then git rev-parse HEAD, else "unknown"
    monkeypatch.setenv("RXNRLVR_GIT_SHA", "deadbeef1234")
    assert safe_git_sha(tmp_path) == "deadbeef1234"
    monkeypatch.delenv("RXNRLVR_GIT_SHA", raising=False)
    repo_sha = safe_git_sha(REPO_ROOT)
    assert len(repo_sha) >= 7 and repo_sha != "unknown"
    assert safe_git_sha(tmp_path) == "unknown"

    # default_data_dir honors RXNRLVR_DATA_DIR with fallback /data/lhshen/rxnrlvr
    monkeypatch.delenv("RXNRLVR_DATA_DIR", raising=False)
    assert default_data_dir() == DEFAULT_DATA_DIR == Path("/data/lhshen/rxnrlvr")
    monkeypatch.setenv("RXNRLVR_DATA_DIR", str(tmp_path / "custom_data"))
    assert default_data_dir() == tmp_path / "custom_data"

    # sanitize_json_obj: bool before int, NaN/Inf -> None, ndarray & Path
    sanitized = sanitize_json_obj(
        {
            "flag_py": True,
            "flag_np": np.bool_(False),
            "int_np": np.int64(7),
            "nan_v": float("nan"),
            "inf_v": np.float64(np.inf),
            "arr": np.array([1.0, np.nan]),
            "path": Path("/tmp/example"),
        }
    )
    assert sanitized["flag_py"] is True and type(sanitized["flag_py"]) is bool
    assert sanitized["flag_np"] is False and type(sanitized["flag_np"]) is bool
    assert sanitized["int_np"] == 7 and type(sanitized["int_np"]) is int
    assert sanitized["nan_v"] is None and sanitized["inf_v"] is None
    assert sanitized["arr"] == [1.0, None]
    assert sanitized["path"] == "/tmp/example"

    # atomic_write_json + sha256_bytes + sha256_file + .sha256 sidecar
    out_json = tmp_path / "sub" / "report.json"
    digest = atomic_write_json(out_json, {"ok": np.bool_(True), "bad": float("nan")}, write_sha256=True)
    assert digest == sha256_file(out_json) == sha256_bytes(out_json.read_bytes())
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"ok": True, "bad": None}
    sidecar = Path(f"{out_json}.sha256")
    assert sidecar.is_file()
    assert sidecar.read_text(encoding="utf-8") == f"{digest}  report.json\n"
    # No lingering temporary files
    assert sorted(p.name for p in out_json.parent.iterdir()) == ["report.json", "report.json.sha256"]

    # Blinding path & payload guards
    assert_not_mapping_key_path(tmp_path / "blind_queue_anon.json")
    for bad_path in (
        tmp_path / "v3_1_arm_mapping_key.json",
        tmp_path / "anon_mapping_key_v4_blind.json",
        tmp_path / "arm_mapping.json",
        tmp_path / "blind_key.json",
    ):
        with pytest.raises(ValueError, match="Blinding violation"):
            assert_not_mapping_key_path(bad_path)

    clean_payload = {
        "schema": "blind-quantum-audit-queue/v1",
        "candidates": [{"candidate_uuid": "abc", "canonical_channel_key": "chan_0123456789abcdef"}],
    }
    assert_no_blind_key_fields(clean_payload)

    for bad_payload in (
        {"uuid_to_members": {"u1": []}},
        {"candidates": [{"candidate_uuid": "u1", "arm": "D1"}]},
        {"nested": {"mapping_key_sha256": "deadbeef"}},
    ):
        with pytest.raises(ValueError, match="Blinding violation"):
            assert_no_blind_key_fields(bad_payload)


def test_thread_env_stdlib_only_and_spawn_worker_bootstrap() -> None:
    """P0 #11: rxnrlvr.thread_env imports zero numeric libs and pins threads before target import."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "16"
    code = "\n".join(
        [
            "import os, sys, multiprocessing as mp",
            "from concurrent.futures import ProcessPoolExecutor",
            "import rxnrlvr.thread_env as te",
            "assert not any(m in sys.modules for m in ('numpy', 'scipy', 'torch', 'tblite'))",
            "te.pin_single_thread_blas('1', force=False)",
            "assert os.environ['OMP_NUM_THREADS'] == '16'",
            "te.pin_single_thread_blas('2', force=True)",
            "assert all(os.environ[k] == '2' for k in te.THREAD_ENV_VARS)",
            "ctx = mp.get_context('spawn')",
            "with ProcessPoolExecutor(",
            "    max_workers=1,",
            "    mp_context=ctx,",
            "    initializer=te.spawn_worker_init,",
            "    initargs=('rxnrlvr.thread_env:pin_single_thread_blas', (), '1'),",
            ") as ex:",
            "    fut = ex.submit(os.getenv, 'OMP_NUM_THREADS')",
            "    assert fut.result() == '1'",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_phase2_core_io_data_oracle_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression coverage for P0 #12/#13 and P1 #17/#26 in io_utils, data, oracles, and gqc."""
    import inspect
    from dataclasses import dataclass
    from types import SimpleNamespace
    import torch
    from rxnrlvr.oracles import AIMNet2Oracle

    # 1. io_utils.assert_not_mapping_key_path rejects blind_key / blind-key in parent directory segments
    for bad_parent in (
        tmp_path / "blind_key" / "queue.json",
        tmp_path / "nested" / "blind-key" / "anon.json",
    ):
        with pytest.raises(ValueError, match="Blinding violation"):
            assert_not_mapping_key_path(bad_parent)

    # 2. validate_manifest_split_role recursively rejects nested zero_leakage_pass=False
    bad_nested = tmp_path / "nested_fail_manifest.json"
    bad_nested.write_text(
        json.dumps(
            {
                "schema": "test/v1",
                "splits": {"rl_pool": {"sha256": "a" * 64, "role": "rl_pool"}},
                "zero_overlap_audits": {"sub_check": {"zero_leakage_pass": False}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="zero_overlap_audits.sub_check.zero_leakage_pass=False"):
        validate_manifest_split_role(bad_nested)

    # Real legacy manifests/ood_splits_v1.json has nested zero_leakage_pass=False and must fail closed
    legacy_ood = REPO_ROOT / "manifests" / "ood_splits_v1.json"
    if legacy_ood.is_file():
        with pytest.raises(ValueError, match="zero_leakage_pass=False"):
            validate_manifest_split_role(legacy_ood)

    # 3. strip_ts_for_double_ended_rlvr removes ts_*/ref_*/barrier*/_adj_ts metadata keys
    rec = make_synthetic_dataset(1, seed=11)[0]
    rec.metadata.update({"ts_tag": "leak", "ref_ea": 12.3, "barrier_note": "x", "_adj_ts": "y", "p_keep": "ok"})
    de_rec = rec.strip_ts_for_double_ended_rlvr()
    assert not any(k in de_rec.metadata for k in ("ts_tag", "ref_ea", "barrier_note", "_adj_ts"))
    assert de_rec.metadata.get("p_keep") == "ok"

    # 4. Mixed batch on CapabilityRoutedOracle(charges-only primary, full-descriptor fallback):
    #    open-shell fallback molecule MUST retain real s_atomic & wiberg_val!
    p_q_only = _StubDescriptorOracle(
        name="aimnet_like",
        supports_open_shell=False,
        supports_electronic_features=False,
        provide_full_descriptors=False,
        provide_q_only=True,
        energy_offset=1.0,
    )
    f_full = _StubDescriptorOracle(
        name="tblite_like",
        supports_open_shell=True,
        supports_electronic_features=True,
        provide_full_descriptors=True,
        energy_offset=-2.0,
    )
    routed = CapabilityRoutedOracle(p_q_only, f_full)
    recs_mix = make_synthetic_dataset(2, seed=12)
    recs_mix[0].uhf = 0
    recs_mix[1].uhf = 1
    stats = precompute_reactant_electronic_features(recs_mix, routed, batch_size=8)
    assert stats["r_converged"] == 2
    assert recs_mix[0].r_elec_cond is not None and recs_mix[1].r_elec_cond is not None
    # Closed-shell primary retains real q_atomic
    assert np.allclose(recs_mix[0].r_elec_cond[:, 0], np.tanh(1.25 / 2.0), atol=1e-6)
    # Open-shell fallback retains real q_atomic, s_atomic (1.50), AND wiberg_val (1.50)
    assert np.allclose(recs_mix[1].r_elec_cond[:, 0], np.tanh(-1.75 / 2.0), atol=1e-6)
    assert np.allclose(recs_mix[1].r_elec_cond[:, 1], np.tanh(1.50 / 2.0), atol=1e-6)
    assert np.allclose(recs_mix[1].r_elec_cond[:, 2], np.tanh(1.50 / 4.0), atol=1e-6)

    # 5. AIMNet2Oracle capability, tensor handling in _eval_in_process, and clean _eval_subprocess sig
    dummy_pt = tmp_path / "aimnet.pt"
    dummy_pt.write_bytes(b"stub")
    aim = AIMNet2Oracle(model_path=dummy_pt, variant="aimnet2_wb97m_d3")
    assert aim.capabilities.supports_electronic_features is False
    assert "_count_failures" not in inspect.signature(aim._eval_subprocess).parameters

    class _FakeTorchAIMNetCalc:
        def __call__(self, inp: dict[str, Any], *, forces: bool = False) -> dict[str, Any]:
            n = len(inp["numbers"])
            out: dict[str, Any] = {
                "energy": torch.tensor(-10.0, dtype=torch.float64, requires_grad=True),
                "charges": torch.full((n,), 0.1, dtype=torch.float64, requires_grad=True),
            }
            if forces:
                out["forces"] = torch.full((n, 3), 0.2, dtype=torch.float64, requires_grad=True)
            return out

    fake_mod = SimpleNamespace(AIMNet2Calculator=lambda _p: _FakeTorchAIMNetCalc())
    monkeypatch.setitem(sys.modules, "aimnet", SimpleNamespace(calculators=fake_mod))
    monkeypatch.setitem(sys.modules, "aimnet.calculators", fake_mod)
    m_h2 = MoleculeInput(np.array([1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]), charge=0.0, uhf=0)
    res_aim = aim._eval_in_process([m_h2], want_forces=True)
    assert bool(res_aim.converged[0]) is True and res_aim.errors == [None]
    assert res_aim.forces_eh_bohr is not None and np.all(np.isfinite(res_aim.forces_eh_bohr[0]))

    # 6. PySCFDftOracle rejects fractional charge fail-closed before touching budget
    pyscf_ora = PySCFDftOracle(use_gpu=False, max_calls=1)
    m_frac = MoleculeInput(np.array([1, 1], np.int32), np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]), charge=0.5, uhf=0)
    with pytest.raises(ValueError, match="integer charge"):
        pyscf_ora.evaluate_batch([m_frac], want_forces=False)
    assert pyscf_ora.total_calls == 0

    # 7. GenerativeQCOracle includes ks_options in cache signature & provenance and rejects unconverged Hessian/HVP
    @dataclass
    class _KSOpt:
        grid: int

    class _FakeGqcCalc:
        def __init__(self, **_kw: Any) -> None:
            self.capabilities = SimpleNamespace(
                method="pbe0-rks",
                family="dft",
                available=True,
                supports_batch=False,
                supported_properties=("energy", "forces"),
                supported_second_order=("hessian", "hvp"),
            )

        def hessian(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(converged=False, status_message="cphf_failed", matrix=np.zeros((6, 6)))

        def hessian_vector_product(self, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(converged=False, status_message="hvp_cphf_failed", value=np.zeros((2, 3)))

    gqc1 = GenerativeQCOracle(method="pbe0", device="cpu", ks_options=_KSOpt(grid=2), cache_dir=tmp_path / "gqc_c", calculator_factory=_FakeGqcCalc)
    gqc2 = GenerativeQCOracle(method="pbe0", device="cpu", ks_options=_KSOpt(grid=4), cache_dir=tmp_path / "gqc_c", calculator_factory=_FakeGqcCalc)
    assert gqc1._method_signature("rks") != gqc2._method_signature("rks")
    assert gqc1.get_provenance()["ks_options"] == {"grid": 2}
    h_bad = gqc1.compute_hessian_cart(m_h2)
    assert h_bad.converged is False and h_bad.error == "cphf_failed" and gqc1.n_failures == 1
    hvp_bad = gqc1.compute_hvp_cart(m_h2, np.ones((2, 3)))
    assert hvp_bad.converged is False and hvp_bad.error == "hvp_cphf_failed" and gqc1.n_failures == 2
