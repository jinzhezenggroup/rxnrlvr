"""Unit tests for v4 Kekulé + open-shell Dugundji-Ugi BE encoding and radical pool builder."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.data import (
    FORBIDDEN_SINGLE_ENDED_NPZ_KEYS,
    ReactionRecord,
    audit_single_ended_npz,
    load_records_npz,
    save_records_npz,
)
from rxnrlvr.geometry import (
    COVALENT_RADII_ANG,
    Z_TO_SYMBOL,
    approximate_be_from_graph,
    be_matrix_from_rdkit_mol,
    center_coords,
    compute_kekule_be_matrix,
    covalent_adjacency,
    is_valid_integer_be_matrix,
    valence_electrons,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rxnrlvr_test_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_be_invariants(
    z: np.ndarray,
    b: np.ndarray,
    *,
    charge: int,
    uhf: int,
    expected_max_bo: int | None = None,
    expected_diag_sorted: list[int] | None = None,
) -> None:
    n = len(z)
    assert b.shape == (n, n)
    assert is_valid_integer_be_matrix(z, b, charge=charge)
    assert np.allclose(b, b.T, atol=0.0)
    b_i = np.rint(b).astype(np.int64)
    assert np.max(np.abs(b - b_i)) < 1.0e-6
    diag = np.diag(b_i)
    assert np.all(diag >= 0) and np.all(diag <= 8)
    off = b_i.copy()
    np.fill_diagonal(off, 0)
    assert np.all((off >= 0) & (off <= 3))
    target_e = sum(valence_electrons(int(zi)) for zi in z.tolist()) - int(charge)
    assert int(b_i.sum()) == target_e
    n_odd = int(np.sum(diag % 2))
    assert n_odd % 2 == int(uhf) % 2
    assert n_odd == int(uhf), f"Expected {uhf} odd diagonals, got {n_odd} (diag={diag.tolist()})"
    if expected_max_bo is not None:
        assert (int(off.max()) if n > 1 else 0) == expected_max_bo
    if expected_diag_sorted is not None:
        assert sorted(diag.tolist()) == sorted(expected_diag_sorted)


def _adj_from_edges(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        a[i, j] = True
        a[j, i] = True
    return a


def _sample_geometries() -> dict[str, dict[str, Any]]:
    """Curated realistic 3D geometries for closed-shell, radical, charged, and zwitterionic tests."""
    return {
        "CH3_rad": {
            "z": np.array([6, 1, 1, 1], dtype=np.int32),
            "coords": np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.08, 0.0, 0.0],
                    [-0.54, 0.935, 0.0],
                    [-0.54, -0.935, 0.0],
                ],
                dtype=np.float64,
            ),
            "charge": 0,
            "uhf": 1,
            "smiles": "[CH3]",
            "inchi": "InChI=1S/CH3/h1H3",
            "max_bo": 1,
            "diag": [0, 0, 0, 1],
        },
        "OH_rad": {
            "z": np.array([8, 1], dtype=np.int32),
            "coords": np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], dtype=np.float64),
            "charge": 0,
            "uhf": 1,
            "smiles": "[OH]",
            "inchi": "InChI=1S/HO/h1H",
            "max_bo": 1,
            "diag": [0, 5],
        },
        "H2CO": {
            "z": np.array([6, 8, 1, 1], dtype=np.int32),
            "coords": np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.21, 0.0, 0.0],
                    [-0.55, 0.94, 0.0],
                    [-0.55, -0.94, 0.0],
                ],
                dtype=np.float64,
            ),
            "charge": 0,
            "uhf": 0,
            "smiles": "C=O",
            "inchi": "InChI=1S/CH2O/c1-2/h1H2",
            "max_bo": 2,
            "diag": [0, 0, 0, 4],
        },
        "NH4_plus": {
            "z": np.array([7, 1, 1, 1, 1], dtype=np.int32),
            "coords": np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.60, 0.60, 0.60],
                    [-0.60, -0.60, 0.60],
                    [-0.60, 0.60, -0.60],
                    [0.60, -0.60, -0.60],
                ],
                dtype=np.float64,
            ),
            "charge": 1,
            "uhf": 0,
            "smiles": "[NH4+]",
            "inchi": "InChI=1S/H3N/h1H3/p+1",
            "max_bo": 1,
            "diag": [0, 0, 0, 0, 0],
        },
        "CH3COO_minus": {
            "z": np.array([6, 6, 8, 8, 1, 1, 1], dtype=np.int32),
            # O2 (idx 2) is shorter C=O (1.22 Å); O3 (idx 3) is longer C-O- (1.33 Å).
            "coords": np.array(
                [
                    [-1.52, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.61, 1.056, 0.0],
                    [0.665, -1.152, 0.0],
                    [-1.88, 1.03, 0.0],
                    [-1.88, -0.515, 0.892],
                    [-1.88, -0.515, -0.892],
                ],
                dtype=np.float64,
            ),
            "charge": -1,
            "uhf": 0,
            "smiles": "CC(=O)[O-]",
            "inchi": "InChI=1S/C2H4O2/c1-2(3)4/h1H3,(H,3,4)/p-1",
            "max_bo": 2,
            "diag": [0, 0, 0, 0, 0, 4, 6],
        },
        "C2H4": {
            "z": np.array([6, 6, 1, 1, 1, 1], dtype=np.int32),
            "coords": np.array(
                [
                    [-0.67, 0.0, 0.0],
                    [0.67, 0.0, 0.0],
                    [-1.23, 0.93, 0.0],
                    [-1.23, -0.93, 0.0],
                    [1.23, 0.93, 0.0],
                    [1.23, -0.93, 0.0],
                ],
                dtype=np.float64,
            ),
            "charge": 0,
            "uhf": 0,
            "smiles": "C=C",
            "inchi": "InChI=1S/C2H4/c1-2/h1-2H2",
            "max_bo": 2,
            "diag": [0] * 6,
        },
        "HCN": {
            "z": np.array([1, 6, 7], dtype=np.int32),
            "coords": np.array([[-1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]], dtype=np.float64),
            "charge": 0,
            "uhf": 0,
            "smiles": "C#N",
            "inchi": "InChI=1S/CHN/c1-2/h1H",
            "max_bo": 3,
            "diag": [0, 0, 2],
        },
        "N2": {
            "z": np.array([7, 7], dtype=np.int32),
            "coords": np.array([[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]], dtype=np.float64),
            "charge": 0,
            "uhf": 0,
            "smiles": "N#N",
            "inchi": "InChI=1S/N2/c1-2",
            "max_bo": 3,
            "diag": [2, 2],
        },
        "allyl_C3H5_rad": {
            "z": np.array([6, 6, 6, 1, 1, 1, 1, 1], dtype=np.int32),
            # C0-C1 is shorter (1.33 Å -> double); C1-C2 is longer (1.46 Å -> single, radical on C2).
            "coords": np.array(
                [
                    [-1.15, -0.66, 0.0],
                    [0.0, 0.0, 0.0],
                    [1.26, -0.73, 0.0],
                    [-2.10, -0.15, 0.0],
                    [-1.15, -1.74, 0.0],
                    [0.0, 1.09, 0.0],
                    [2.20, -0.20, 0.0],
                    [1.26, -1.81, 0.0],
                ],
                dtype=np.float64,
            ),
            "charge": 0,
            "uhf": 1,
            "smiles": "C=C[CH2]",
            "inchi": "InChI=1S/C3H5/c1-3-2/h3H,1-2H2",
            "max_bo": 2,
            "diag": [0] * 7 + [1],
        },
        "butenyl_C4H7_rad": {
            "z": np.array([6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1], dtype=np.int32),
            "edges": [
                (0, 1), (1, 2), (2, 3),
                (0, 4), (0, 5),
                (1, 6),
                (2, 7), (2, 8),
                (3, 9), (3, 10),
            ],
            "charge": 0,
            "uhf": 1,
            "smiles": "C=CC[CH2]",
            "inchi": "InChI=1S/C4H7/c1-3-4-2/h3H,1-2,4H2",
            "max_bo": 2,
            "diag": [0] * 10 + [1],
        },
        "cpm_C4H7_rad": {
            "z": np.array([6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1], dtype=np.int32),
            "edges": [
                (0, 1), (1, 2), (2, 0), (2, 3),
                (0, 4), (0, 5),
                (1, 6), (1, 7),
                (2, 8),
                (3, 9), (3, 10),
            ],
            "charge": 0,
            "uhf": 1,
            "smiles": "[CH2]C1CC1",
            "inchi": "InChI=1S/C4H7/c1-4-2-3-4/h4H,1-3H2",
            "max_bo": 1,
            "diag": [0] * 10 + [1],
        },
    }


def _linear_chain(z_list: list[int]) -> np.ndarray:
    coords = np.zeros((len(z_list), 3), dtype=np.float64)
    for i in range(1, len(z_list)):
        r_prev = COVALENT_RADII_ANG.get(int(z_list[i - 1]), 0.75)
        r_cur = COVALENT_RADII_ANG.get(int(z_list[i]), 0.75)
        coords[i, 0] = coords[i - 1, 0] + (r_prev + r_cur)
    return center_coords(coords)


def test_graph_fallback_kekule_be_core_species() -> None:
    """Pure-NumPy graph fallback (no RDKit strings) yields exact Kekulé & radical BE matrices."""
    for name, spec in _sample_geometries().items():
        z = spec["z"]
        coords = spec.get("coords")
        adj = _adj_from_edges(len(z), spec["edges"]) if "edges" in spec else covalent_adjacency(z, coords)
        b = approximate_be_from_graph(
            z, adj, charge=spec["charge"], uhf=spec["uhf"], coords_ang=coords
        )
        assert b.dtype == np.float64, name
        _check_be_invariants(
            z,
            b,
            charge=spec["charge"],
            uhf=spec["uhf"],
            expected_max_bo=spec["max_bo"],
            expected_diag_sorted=spec["diag"],
        )

    # Extra chemical edge cases: CO (zwitterion C-≡O+), CN-, O2 triplet vs singlet,
    # benzene (Kekulé {1, 2}, never 1.5), nitromethane (CH3-NO2), 1,3-butadiene.
    b_co = approximate_be_from_graph(np.array([6, 8], np.int32), _adj_from_edges(2, [(0, 1)]), charge=0, uhf=0)
    _check_be_invariants(np.array([6, 8], np.int32), b_co, charge=0, uhf=0, expected_max_bo=3, expected_diag_sorted=[2, 2])

    b_cn = approximate_be_from_graph(np.array([6, 7], np.int32), _adj_from_edges(2, [(0, 1)]), charge=-1, uhf=0)
    _check_be_invariants(np.array([6, 7], np.int32), b_cn, charge=-1, uhf=0, expected_max_bo=3, expected_diag_sorted=[2, 2])

    b_o2_t = approximate_be_from_graph(np.array([8, 8], np.int32), _adj_from_edges(2, [(0, 1)]), charge=0, uhf=2)
    _check_be_invariants(np.array([8, 8], np.int32), b_o2_t, charge=0, uhf=2, expected_max_bo=1, expected_diag_sorted=[5, 5])

    b_o2_s = approximate_be_from_graph(np.array([8, 8], np.int32), _adj_from_edges(2, [(0, 1)]), charge=0, uhf=0)
    _check_be_invariants(np.array([8, 8], np.int32), b_o2_s, charge=0, uhf=0, expected_max_bo=2, expected_diag_sorted=[4, 4])

    z_benz = np.array([6] * 6 + [1] * 6, np.int32)
    e_benz = [(i, (i + 1) % 6) for i in range(6)] + [(i, 6 + i) for i in range(6)]
    b_benz = approximate_be_from_graph(z_benz, _adj_from_edges(12, e_benz), charge=0, uhf=0)
    _check_be_invariants(z_benz, b_benz, charge=0, uhf=0, expected_max_bo=2, expected_diag_sorted=[0] * 12)
    assert int(np.sum(np.rint(np.triu(b_benz, 1)) == 2)) == 3

    # Nitromethane CH3-NO2: zwitterionic [N+](=O)[O-] -> diag N=0, O==4, O-=6.
    z_no2 = np.array([6, 7, 8, 8, 1, 1, 1], np.int32)
    e_no2 = [(0, 1), (1, 2), (1, 3), (0, 4), (0, 5), (0, 6)]
    b_no2 = approximate_be_from_graph(z_no2, _adj_from_edges(7, e_no2), charge=0, uhf=0)
    _check_be_invariants(z_no2, b_no2, charge=0, uhf=0, expected_max_bo=2, expected_diag_sorted=[0, 0, 0, 0, 0, 4, 6])

    # 1,3-butadiene: even if middle bond is slightly shorter, must find 2 double bonds (not diradical).
    z_bd = np.array([6, 6, 6, 6, 1, 1, 1, 1, 1, 1], np.int32)
    e_bd = [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (1, 6), (2, 7), (3, 8), (3, 9)]
    b_bd = approximate_be_from_graph(z_bd, _adj_from_edges(10, e_bd), charge=0, uhf=0)
    _check_be_invariants(z_bd, b_bd, charge=0, uhf=0, expected_max_bo=2, expected_diag_sorted=[0] * 10)
    assert int(np.sum(np.rint(np.triu(b_bd, 1)) == 2)) == 2

    # CH3COO- places double bond on shorter O2 (idx 2) and -1 on longer O3 (idx 3).
    ac = _sample_geometries()["CH3COO_minus"]
    b_ac = approximate_be_from_graph(ac["z"], covalent_adjacency(ac["z"], ac["coords"]), charge=-1, uhf=0, coords_ang=ac["coords"])
    assert int(round(b_ac[1, 2])) == 2 and int(round(b_ac[2, 2])) == 4
    assert int(round(b_ac[1, 3])) == 1 and int(round(b_ac[3, 3])) == 6

    # Legacy binary opt-in remains backward-compatible and emits strictly {0, 1} off-diagonal.
    h2co = _sample_geometries()["H2CO"]
    b_leg = approximate_be_from_graph(h2co["z"], covalent_adjacency(h2co["z"], h2co["coords"]), allow_legacy_binary=True)
    off_leg = b_leg.copy()
    np.fill_diagonal(off_leg, 0.0)
    assert set(np.unique(off_leg).tolist()) <= {0.0, 1.0}

    # Impossible spin-parity synthetic input does not crash and preserves exact electron sum.
    z_imp = np.array([6, 6, 6, 8], np.int32)
    b_imp, _ = compute_kekule_be_matrix(z_imp, coords_ang=_linear_chain(z_imp.tolist()), charge=0, uhf=1)
    assert is_valid_integer_be_matrix(z_imp, b_imp, charge=0)


def test_rdkit_kekule_be_species_and_permuted_atom_orders() -> None:
    rdkit = pytest.importorskip("rdkit")
    _ = rdkit
    from rdkit import Chem

    specs = _sample_geometries()
    for name, spec in specs.items():
        z = spec["z"]
        coords = spec.get("coords")
        adj = _adj_from_edges(len(z), spec["edges"]) if "edges" in spec else None

        b_in, src_in = compute_kekule_be_matrix(
            z, coords_ang=coords, adj=adj, charge=spec["charge"], uhf=spec["uhf"], inchi=spec["inchi"]
        )
        assert src_in == "rdkit_inchi", f"{name}: got {src_in}"
        _check_be_invariants(
            z, b_in, charge=spec["charge"], uhf=spec["uhf"],
            expected_max_bo=spec["max_bo"], expected_diag_sorted=spec["diag"],
        )

        b_sm, src_sm = compute_kekule_be_matrix(
            z, coords_ang=coords, adj=adj, charge=spec["charge"], uhf=spec["uhf"], smiles=spec["smiles"]
        )
        assert src_sm == "rdkit_smiles", f"{name}: got {src_sm}"
        _check_be_invariants(
            z, b_sm, charge=spec["charge"], uhf=spec["uhf"],
            expected_max_bo=spec["max_bo"], expected_diag_sorted=spec["diag"],
        )

        if coords is not None:
            b_3d, src_3d = compute_kekule_be_matrix(
                z, coords_ang=coords, adj=None, charge=spec["charge"], uhf=spec["uhf"]
            )
            assert src_3d in ("rdkit_determine_bonds", "graph_valence_fallback"), f"{name}: got {src_3d}"
            _check_be_invariants(
                z, b_3d, charge=spec["charge"], uhf=spec["uhf"],
                expected_max_bo=spec["max_bo"], expected_diag_sorted=spec["diag"],
            )

    # Benzene SMILES kekulizes aromatic 1.5 -> integer {1, 2}.
    z_benz = np.array([6] * 6 + [1] * 6, np.int32)
    a_benz = _adj_from_edges(12, [(i, (i + 1) % 6) for i in range(6)] + [(i, 6 + i) for i in range(6)])
    b_benz, src_b = compute_kekule_be_matrix(z_benz, adj=a_benz, charge=0, uhf=0, smiles="c1ccccc1")
    assert src_b == "rdkit_smiles"
    _check_be_invariants(z_benz, b_benz, charge=0, uhf=0, expected_max_bo=2, expected_diag_sorted=[0] * 12)

    # Aromatic phenyl radical & zwitterionic nitromethane via be_matrix_from_rdkit_mol.
    mol_no2 = Chem.AddHs(Chem.MolFromSmiles("C[N+](=O)[O-]"))
    b_no2 = be_matrix_from_rdkit_mol(mol_no2, charge=0, uhf=0, strict_parity=True, require_exact_radicals=True)
    z_no2 = np.array([a.GetAtomicNum() for a in mol_no2.GetAtoms()], np.int32)
    _check_be_invariants(z_no2, b_no2, charge=0, uhf=0, expected_max_bo=2, expected_diag_sorted=[0, 0, 0, 0, 0, 4, 6])

    # Exact radical count check catches singlet InChI when triplet uhf=2 is requested for O2.
    b_o2, _src_o2 = compute_kekule_be_matrix(
        np.array([8, 8], np.int32),
        adj=_adj_from_edges(2, [(0, 1)]),
        charge=0,
        uhf=2,
        inchi="InChI=1S/O2/c1-2",
    )
    _check_be_invariants(np.array([8, 8], np.int32), b_o2, charge=0, uhf=2, expected_max_bo=1, expected_diag_sorted=[5, 5])

    # Permuted XYZ vs SMILES/InChI atom ordering: exact permutation equivariance!
    rng = np.random.default_rng(42)
    for name in ("H2CO", "HCN", "CH3COO_minus", "allyl_C3H5_rad"):
        spec = specs[name]
        z = spec["z"]
        coords = spec["coords"]
        b_ref, _ = compute_kekule_be_matrix(
            z, coords_ang=coords, charge=spec["charge"], uhf=spec["uhf"],
            smiles=spec["smiles"], inchi=spec["inchi"],
        )
        for _ in range(4):
            perm = rng.permutation(len(z))
            b_p, src_p = compute_kekule_be_matrix(
                z[perm], coords_ang=coords[perm], charge=spec["charge"], uhf=spec["uhf"],
                smiles=spec["smiles"], inchi=spec["inchi"],
            )
            assert src_p in ("rdkit_inchi", "rdkit_smiles")
            assert np.array_equal(np.rint(b_p), np.rint(b_ref[np.ix_(perm, perm)])), f"{name} perm mismatch"

    # Also test atom-order permutation on 3-buten-1-yl radical (radical stays on CH2 terminal, C=C on C0-C1).
    but = specs["butenyl_C4H7_rad"]
    a_but = _adj_from_edges(11, but["edges"])
    perm_b = rng.permutation(11)
    b_bp, _ = compute_kekule_be_matrix(
        but["z"][perm_b], adj=a_but[np.ix_(perm_b, perm_b)], charge=0, uhf=1, inchi=but["inchi"]
    )
    inv_b = np.argsort(perm_b)
    assert int(round(b_bp[inv_b[0], inv_b[1]])) == 2
    assert int(round(b_bp[inv_b[3], inv_b[3]])) == 1

    # Atom-mapped explicit-H SMILES (RDB7-Rad format) maps cleanly.
    ch3 = specs["CH3_rad"]
    b_am, src_am = compute_kekule_be_matrix(
        ch3["z"], coords_ang=ch3["coords"], charge=0, uhf=1, smiles="[H:1][C:2]([H:3])[H:4]"
    )
    assert src_am == "rdkit_smiles"
    assert int(round(b_am[0, 0])) == 1 and sorted(np.rint(np.diag(b_am)).astype(int).tolist()) == [0, 0, 0, 1]


def test_data_ensure_metadata_preserves_exact_and_persists_b_r_source(tmp_path: Path) -> None:
    h2co = _sample_geometries()["H2CO"]
    rec = ReactionRecord(
        reaction_id="h2co_1",
        dataset="test",
        atomic_numbers=h2co["z"].copy(),
        r_coords_ang=center_coords(h2co["coords"].copy()),
        charge=0.0,
        uhf=0,
        metadata={"pinchi": "SECRET_PINCHI", "psmi": "SECRET_PSMI", "rinchi": h2co["inchi"]},
    )
    rec.ensure_reactant_metadata()
    assert rec.b_r is not None
    assert int(round(float(rec.b_r[0, 1]))) == 2
    assert int(round(float(rec.b_r[1, 1]))) == 4
    assert "b_r_source" in rec.metadata and rec.metadata["b_r_source"]

    stripped = rec.strip_targets_for_single_ended(require_unimolecular=True)
    assert "pinchi" not in stripped.metadata and "psmi" not in stripped.metadata
    assert stripped.metadata["b_r_source"] == rec.metadata["b_r_source"]

    npz_p = tmp_path / "h2co.npz"
    save_records_npz([stripped], npz_p, single_ended_only=True, require_unimolecular=True)
    reloaded = load_records_npz(npz_p, require_single_ended=True)
    assert reloaded[0].metadata["b_r_source"] == stripped.metadata["b_r_source"]

    # Existing valid integer BE (and T1x sentinel) must NOT be mutated.
    custom_b = np.array([[1, 1, 1, 1], [1, 5, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    rec_keep = ReactionRecord(
        reaction_id="t1x_keep",
        dataset="Transition1x_train",
        atomic_numbers=h2co["z"].copy(),
        r_coords_ang=center_coords(h2co["coords"].copy()),
        charge=0.0,
        uhf=0,
        b_r=custom_b.copy(),
        metadata={"b_r_source": "precomputed_t1x"},
    )
    rec_keep.ensure_reactant_metadata()
    assert np.array_equal(rec_keep.b_r, custom_b)
    assert rec_keep.metadata["b_r_source"] == "precomputed_t1x"

    # Without sentinel, any valid integer BE with exact electron sum is also preserved untouched.
    rec_keep2 = ReactionRecord(
        reaction_id="exact_keep",
        dataset="synth",
        atomic_numbers=h2co["z"].copy(),
        r_coords_ang=center_coords(h2co["coords"].copy()),
        charge=0.0,
        uhf=0,
        b_r=custom_b.copy(),
    )
    rec_keep2.ensure_reactant_metadata()
    assert np.array_equal(rec_keep2.b_r, custom_b)
    assert rec_keep2.metadata["b_r_source"] == "precomputed_exact"

    # Legacy fractional/negative charged BE IS automatically upgraded.
    ac = _sample_geometries()["CH3COO_minus"]
    b_bad = approximate_be_from_graph(
        ac["z"], covalent_adjacency(ac["z"], ac["coords"]), charge=-1.0, uhf=0, allow_legacy_binary=True
    ).astype(np.float32)
    assert not is_valid_integer_be_matrix(ac["z"], b_bad, charge=-1.0)
    rec_ac = ReactionRecord(
        reaction_id="ac_fix",
        dataset="bh9",
        atomic_numbers=ac["z"].copy(),
        r_coords_ang=center_coords(ac["coords"].copy()),
        charge=-1.0,
        uhf=0,
        b_r=b_bad,
    )
    rec_ac.ensure_reactant_metadata()
    assert is_valid_integer_be_matrix(ac["z"], rec_ac.b_r, charge=-1.0)


def _format_qchem_log(z_list: list[int], coords: np.ndarray, *, state: str = "0 2") -> bytes:
    lines = ["$molecule", state]
    for zi, xyz in zip(z_list, coords, strict=True):
        lines.append(f"{Z_TO_SYMBOL[zi]} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f}")
    lines.extend(["$end", "  **  OPTIMIZATION CONVERGED  **", "  Coordinates (Angstroms)", "  ATOM X Y Z"])
    for idx, (zi, xyz) in enumerate(zip(z_list, coords, strict=True), start=1):
        lines.append(f"  {idx:2d} {Z_TO_SYMBOL[zi]} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def _make_binary_rec(rid: str, z: np.ndarray, coords: np.ndarray, *, charge: float = 0.0, uhf: int = 1, fam: str = "fam") -> ReactionRecord:
    adj = covalent_adjacency(z, coords)
    b_bin = approximate_be_from_graph(z, adj, charge=charge, uhf=uhf, allow_legacy_binary=True).astype(np.float32)
    return ReactionRecord(
        reaction_id=rid,
        dataset="synth",
        atomic_numbers=z.astype(np.int32).copy(),
        r_coords_ang=center_coords(coords.astype(np.float64).copy()),
        charge=charge,
        uhf=uhf,
        b_r=b_bin,
        r_elec_cond=np.full((len(z), 4), 0.125, dtype=np.float32),
        reaction_family=fam,
        mechanism_class=fam,
    ).strip_targets_for_single_ended(require_unimolecular=True)


def test_v4_build_radical_pool_upgrade_and_expanded_zero_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script("v4_0_build_radical_pool")

    v3_dir = tmp_path / "frozen_v3"
    out_dir = tmp_path / "frozen_v4"
    out_man = tmp_path / "v4_manifest.json"
    v3_dir.mkdir()

    # World A (T1x): H2CO (CH2O)
    t1x_dir = tmp_path / "t1x"
    h2co = _sample_geometries()["H2CO"]
    for sp, z_l in [("train", h2co["z"].tolist()), ("val", [7, 7]), ("test", [6, 8])]:
        c = h2co["coords"] if sp == "train" else _linear_chain(z_l)
        r_a = ReactionRecord(
            reaction_id=f"T1x::{sp}::0",
            dataset=f"Transition1x_{sp}",
            atomic_numbers=np.array(z_l, np.int32),
            r_coords_ang=center_coords(c),
            charge=0.0,
            uhf=0,
        )
        r_a.ensure_reactant_metadata()
        save_records_npz([r_a], t1x_dir / f"t1x_elec_{sp}.npz")

    # World B (47 analog): allyl C3H5• as rdb7_rad_000001 (stored with binary {0,1} b_r in v3!)
    allyl = _sample_geometries()["allyl_C3H5_rad"]
    wb_rec = _make_binary_rec("rdb7_rad_000001", allyl["z"], allyl["coords"], fam="rdb7_rad:intra_r_add_exocyclic")
    save_records_npz([wb_rec], v3_dir / "v3_radical_rl_pool.npz", single_ended_only=True, require_unimolecular=True)

    # World C (32 analog): C2N (linear C-C-N)
    z_wc = np.array([6, 6, 7], np.int32)
    c_wc = _linear_chain(z_wc.tolist())
    wc_rec = _make_binary_rec("rdb7_rad_000002", z_wc, c_wc, fam="rdb7_rad:intra_h_migration")
    save_records_npz([wc_rec], v3_dir / "v3_radical_blind_test.npz", single_ended_only=True, require_unimolecular=True)

    # dev15: CF
    z_dev = np.array([6, 9], np.int32)
    c_dev = _linear_chain(z_dev.tolist())
    save_records_npz(
        [_make_binary_rec("BH9_01_1TS", z_dev, c_dev, fam="bh9_01")],
        v3_dir / "dev_hypothesis_radicals.npz",
        single_ended_only=True,
        require_unimolecular=True,
    )

    # v3_bh9_04: CCl
    z_bh04 = np.array([6, 17], np.int32)
    c_bh04 = _linear_chain(z_bh04.tolist())
    save_records_npz(
        [_make_binary_rec("BH9_04_1TS", z_bh04, c_bh04, fam="bh9_04")],
        v3_dir / "v3_bh9_04_external_ood.npz",
        single_ended_only=True,
        require_unimolecular=True,
    )

    # Quarantined CYCLO70: disconnected C2 + C2
    z_qc = np.array([6, 6, 6, 6], np.int32)
    c_qc = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 0.0, 20.0], [1.4, 0.0, 20.0]])
    q_rec = ReactionRecord(
        reaction_id="CYCLO70::TS_bi",
        dataset="CYCLO70_refdata",
        atomic_numbers=z_qc,
        r_coords_ang=center_coords(c_qc),
        charge=0.0,
        uhf=0,
        quarantined=True,
        quarantine_reason="bimolecular_cyclo70_quarantined",
    )
    q_rec.ensure_reactant_metadata()
    save_records_npz([q_rec], v3_dir / "quarantined_cyclo70_bimolecular.npz", single_ended_only=False)

    v3_shas_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in v3_dir.glob("*.npz")}

    # Construct a C3H5• cyclopropyl radical isomer (same formula C3H5 as World B, different WL4!)
    z_cp = np.array([6, 6, 6, 1, 1, 1, 1, 1], np.int32)
    c_cp = np.array(
        [
            [0.0, 0.87, 0.0],
            [-0.75, -0.43, 0.0],
            [0.75, -0.43, 0.0],
            [0.0, 1.95, 0.0],
            [-1.30, -0.75, 0.90],
            [-1.30, -0.75, -0.90],
            [1.30, -0.75, 0.90],
            [1.30, -0.75, -0.90],
        ],
        dtype=np.float64,
    )

    # Multi-fragment odd-electron radical fragment (n=7, C2H5•) from a World-B parent (C3H5 -> C2H5• + CH0? Use C4H7 -> C2H5• + C2H2!).
    # Wait: use C3H5 parent for row 1, C4H7 (new formula) for row 3, C2N (World C parent) for row 4!
    z_c2h5 = np.array([6, 6, 1, 1, 1, 1, 1], np.int32)
    c_c2h5 = np.array(
        [
            [-0.75, 0.0, 0.0],
            [0.75, 0.0, 0.0],
            [-1.12, 1.02, 0.0],
            [-1.12, -0.51, 0.88],
            [-1.12, -0.51, -0.88],
            [1.25, 0.93, 0.0],
            [1.25, -0.93, 0.0],
        ],
        dtype=np.float64,
    )
    z_c2h2 = np.array([6, 6, 1, 1], np.int32)
    c_c2h2 = np.array([[-0.60, 0.0, 0.0], [0.60, 0.0, 0.0], [-1.67, 0.0, 0.0], [1.67, 0.0, 0.0]])

    # Row 4: World C parent (C2N) splitting into C2H3• (n=5) -> wait use C2H5O• (n=8) so size filter wouldn't hide the parent check.
    z_c2h5o = np.array([6, 6, 8, 1, 1, 1, 1, 1], np.int32)
    c_c2h5o = np.array(
        [
            [-1.50, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.70, 1.20, 0.0],
            [-1.87, 1.02, 0.0],
            [-1.87, -0.51, 0.88],
            [-1.87, -0.51, -0.88],
            [0.37, -0.51, 0.88],
            [0.37, -0.51, -0.88],
        ],
        dtype=np.float64,
    )

    csv_p = tmp_path / "wb97xd3_rad.csv"
    rows = [
        # idx 1: World B parent C3H5 -> cyclopropyl C3H5 (must be pinned to v4_rl!)
        {
            "idx": "1",
            "rsmi": allyl["smiles"],
            "psmi": "[CH]1CC1",
            "rinchi": allyl["inchi"],
            "pinchi": "InChI=1S/C3H5/c1-2-3-1/h1H,2-3H2",
            "dE0": "25.0",
            "dH0": "1.0",
            "RMG_family": "Intra_R_Add_Exocyclic",
        },
        # idx 5: duplicate of World B allyl (same WL4 -> must be deduplicated!)
        {
            "idx": "5",
            "rsmi": "[CH]1CC1",
            "psmi": allyl["smiles"],
            "rinchi": "InChI=1S/C3H5/c1-2-3-1/h1H,2-3H2",
            "pinchi": allyl["inchi"],
            "dE0": "24.0",
            "dH0": "-1.0",
            "RMG_family": "Intra_R_Add_Exocyclic",
        },
        # idx 2: World C formula C2N -> must be skipped WITHOUT opening p000002.log!
        {
            "idx": "2",
            "rsmi": "[C]=[C]=[N]",
            "psmi": "POISON_WC_PSMI",
            "rinchi": "InChI=1S/C2N/c1-2-3",
            "pinchi": "InChI=1S/C2N/c1-3-2",
            "dE0": "10.0",
            "dH0": "0.0",
            "RMG_family": "intra_H_migration",
        },
        # idx 3: multi-frag beta-scission from non-World-C parent -> C2H5• (blind!) + C2H2 (closed-shell co-frag skipped)
        {
            "idx": "3",
            "rsmi": "C=CC[CH2]",
            "psmi": "[CH2]C.C#C",
            "rinchi": "InChI=1S/C4H7/c1-3-4-2/h3H,1-2,4H2",
            "pinchi": "InChI=1S/C2H5.C2H2/c2*1-2/h1H2,2H3;1-2H",
            "dE0": "30.0",
            "dH0": "5.0",
            "RMG_family": "Non_RMG_Family",
        },
        # idx 4: multi-frag whose parent formula is World C (C2N) -> MUST be excluded from BOTH RL & blind!
        {
            "idx": "4",
            "rsmi": "[C]=[C]=[N]",
            "psmi": "CC[O].C#C",
            "rinchi": "InChI=1S/C2N/c1-2-3",
            "pinchi": "InChI=1S/C2H5O.C2H2/c1-2-3;1-2/h2H2,1H3;1-2H",
            "dE0": "31.0",
            "dH0": "6.0",
            "RMG_family": "Non_RMG_Family",
        },
    ]
    with csv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["idx", "rsmi", "psmi", "rinchi", "pinchi", "dE0", "dH0", "RMG_family"])
        w.writeheader()
        w.writerows(rows)

    poison = b"\xff\xfePOISON_NEVER_OPEN"
    tar_p = tmp_path / "wb97xd3_rad.tar.gz"
    _write_tar(
        tar_p,
        {
            "wb97xd3_rad/rxn000001/p000001.log": _format_qchem_log(z_cp.tolist(), c_cp),
            "wb97xd3_rad/rxn000001/ts000001.log": poison,
            "wb97xd3_rad/rxn000001/r000001.log": poison,
            "wb97xd3_rad/rxn000005/p000005.log": _format_qchem_log(allyl["z"].tolist(), allyl["coords"]),
            "wb97xd3_rad/rxn000002/p000002.log": poison,
            "wb97xd3_rad/rxn000003/p000003_0.log": _format_qchem_log(z_c2h5.tolist(), c_c2h5, state="0 2"),
            "wb97xd3_rad/rxn000003/p000003_1.log": _format_qchem_log(z_c2h2.tolist(), c_c2h2, state="0 1"),
            "wb97xd3_rad/rxn000003/ts000003.log": poison,
            "wb97xd3_rad/rxn000004/p000004_0.log": _format_qchem_log(z_c2h5o.tolist(), c_c2h5o, state="0 2"),
            "wb97xd3_rad/rxn000004/p000004_0_poison": poison,
        },
    )

    opened: list[str] = []
    orig_extract = tarfile.TarFile.extractfile

    def _spy(self: tarfile.TarFile, member: Any) -> Any:
        name = member.name if hasattr(member, "name") else str(member)
        opened.append(name)
        assert re.fullmatch(r"p\d{6}(?:_\d+)?\.log", Path(name).name), f"Opened forbidden member: {name}"
        return orig_extract(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", _spy)

    # Guardrail: refuses to overwrite frozen_v3 or v3_* manifest.
    with pytest.raises(ValueError, match="frozen_v3"):
        mod.main(["--upgrade-v3-splits", "--v3-dir", str(v3_dir), "--out-dir", str(v3_dir), "--out-manifest", str(out_man)])
    with pytest.raises(ValueError, match="v3 manifest"):
        mod.main(["--upgrade-v3-splits", "--v3-dir", str(v3_dir), "--out-dir", str(out_dir), "--out-manifest", str(tmp_path / "v3_bad.json")])

    # Dry-run writes .dry_run.json and creates zero NPZs.
    rc_dry = mod.main(
        [
            "--upgrade-v3-splits",
            "--build-expanded-pool",
            "--v3-dir", str(v3_dir),
            "--out-dir", str(out_dir),
            "--out-manifest", str(out_man),
            "--t1x-dir", str(t1x_dir),
            "--rdb7-csv", str(csv_p),
            "--rdb7-tar", str(tar_p),
            "--bh9-frozen-dir", str(tmp_path / "no_bh9"),
            "--v2-manifest", str(tmp_path / "no_v2.json"),
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert not out_dir.exists()
    assert not out_man.exists()
    assert out_man.with_suffix(".dry_run.json").exists()

    # Full run (Mode A + Mode B).
    opened.clear()
    rc = mod.main(
        [
            "--upgrade-v3-splits",
            "--build-expanded-pool",
            "--v3-dir", str(v3_dir),
            "--out-dir", str(out_dir),
            "--out-manifest", str(out_man),
            "--t1x-dir", str(t1x_dir),
            "--rdb7-csv", str(csv_p),
            "--rdb7-tar", str(tar_p),
            "--bh9-frozen-dir", str(tmp_path / "no_bh9"),
            "--v2-manifest", str(tmp_path / "no_v2.json"),
        ]
    )
    assert rc == 0
    assert "wb97xd3_rad/rxn000002/p000002.log" not in opened
    assert "wb97xd3_rad/rxn000004/p000004_0.log" not in opened

    # Original frozen_v3 files are byte-identical (untouched!).
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in v3_dir.glob("*.npz")} == v3_shas_before

    man = json.loads(out_man.read_text(encoding="utf-8"))
    assert man["v4_gate_pass"] is True, man["gate_failures"]
    assert man["multi_split_zero_overlap_audit"]["zero_overlap_pass"] is True
    assert man["reloaded_multi_split_zero_overlap_audit"]["zero_overlap_pass"] is True
    assert man["expanded_pool_build"]["rdb7_products"]["n_ts_logs_opened"] == 0
    assert man["v3_be_encoding_before_upgrade"]["v3_radical_rl_pool"]["frac_has_multi_bond"] == 0.0
    assert man["splits"]["v3_radical_rl_pool"]["be_encoding_audit"]["frac_has_multi_bond"] == 1.0
    assert man["splits"]["v3_radical_rl_pool"]["be_encoding_audit"]["frac_odd_diag_matches_uhf"] == 1.0

    # Verify v4_rl has World B (rdb7_rad_000001) + cyclopropyl isomer (rdb7_rad_p_000001), deduping allyl dup (idx 5).
    v4_rl = load_records_npz(out_dir / "v4_radical_rl_pool.npz", require_single_ended=True)
    v4_bl = load_records_npz(out_dir / "v4_radical_blind_test.npz", require_single_ended=True)
    assert sorted(r.reaction_id for r in v4_rl) == ["rdb7_rad_000001", "rdb7_rad_p_000001"]
    assert [r.reaction_id for r in v4_bl] == ["rdb7_rad_p_000003_0"]
    assert man["splits"]["v4_radical_rl_pool"]["summary_label"] == "2 isomers / 1 formulas"
    assert man["splits"]["v4_radical_blind_test"]["summary_label"] == "1 isomers / 1 formulas"

    # Preserved exact r_elec_cond on upgraded World B record.
    wb_up = load_records_npz(out_dir / "v3_radical_rl_pool.npz", require_single_ended=True)[0]
    assert wb_up.r_elec_cond is not None and np.allclose(wb_up.r_elec_cond, 0.125)
    assert wb_up.b_r is not None and int(np.rint(wb_up.b_r - np.diag(np.diag(wb_up.b_r))).max()) == 2

    # Zero forbidden target keys or leaked strings in all emitted NPZs.
    for npz_f in out_dir.glob("*.npz"):
        fw = audit_single_ended_npz(npz_f, forbid_target_keys=True, require_unimolecular=True, require_open_shell=True)
        assert fw["firewall_pass"] is True, f"{npz_f}: {fw['failures']}"
        with np.load(npz_f, allow_pickle=True) as d:
            assert set(d.files).isdisjoint(FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)
            for k in d.files:
                if d[k].dtype == object:
                    assert "POISON_" not in " ".join(str(v) for v in d[k].ravel())

    # Torch-free import guard for v4_0_build_radical_pool.py.
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    code = (
        "import importlib.util, sys\n"
        "sys.modules['torch'] = None\n"
        "spec = importlib.util.spec_from_file_location('v4', "
        f"{str(REPO_ROOT / 'scripts' / 'v4_0_build_radical_pool.py')!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "print('TORCH_FREE_V4_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TORCH_FREE_V4_OK" in proc.stdout
