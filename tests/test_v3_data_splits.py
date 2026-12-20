"""Unit tests for Milestone v3 radical split freeze, bimolecular quarantine, and 4-way firewall."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.data import (
    FORBIDDEN_SINGLE_ENDED_NPZ_KEYS,
    QUARANTINE_BIMOL_CYCLO70,
    QUARANTINE_BIMOL_PRODUCT_ALIGNED,
    V2_DEV_HYPOTHESIS_RADICAL_IDS,
    ReactionRecord,
    audit_four_way_zero_overlap,
    audit_single_ended_npz,
    canonical_parent_formula,
    canonical_reactant_topology_key,
    is_quarantined_record,
    load_bh9_refdata_reactants_single_ended,
    load_bh9_refdata_unimolecular,
    load_cyclo70_refdata,
    load_records_npz,
    normalize_reaction_family,
    precompute_reactant_electronic_features,
    reactant_molecularity,
    read_refdata_xyz,
    save_records_npz,
    split_radical_worlds,
)
from rxnrlvr.geometry import COVALENT_RADII_ANG, Z_TO_SYMBOL, center_coords, covalent_adjacency

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_freeze_script_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "archive" / "v3" / "v3_0_freeze_splits.py"
    spec = importlib.util.spec_from_file_location("v3_0_freeze_splits", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _linear_chain_coords(atomic_numbers: list[int]) -> np.ndarray:
    """Build a strictly connected 1-component linear chain along +x with covalent spacing."""
    coords = np.zeros((len(atomic_numbers), 3), dtype=np.float64)
    for i in range(1, len(atomic_numbers)):
        r_prev = COVALENT_RADII_ANG.get(int(atomic_numbers[i - 1]), 0.75)
        r_cur = COVALENT_RADII_ANG.get(int(atomic_numbers[i]), 0.75)
        coords[i, 0] = coords[i - 1, 0] + (r_prev + r_cur)
    return center_coords(coords)


def _make_record(
    rid: str,
    z_list: list[int],
    *,
    dataset: str = "synth",
    charge: float = 0.0,
    uhf: int = 1,
    family: str = "fam_a",
    mechanism_class: str = "",
    coords: np.ndarray | None = None,
    with_targets: bool = False,
    quarantined: bool = False,
    quarantine_reason: str = "",
    metadata: dict[str, Any] | None = None,
) -> ReactionRecord:
    z = np.asarray(z_list, dtype=np.int32)
    r_c = center_coords(coords) if coords is not None else _linear_chain_coords(z_list)
    n = len(z)
    rec = ReactionRecord(
        reaction_id=rid,
        dataset=dataset,
        atomic_numbers=z,
        r_coords_ang=r_c,
        charge=charge,
        uhf=uhf,
        p_coords_ang=(r_c + 0.1) if with_targets else None,
        ts_coords_ang=(r_c + 0.05) if with_targets else None,
        b_p=np.zeros((n, n), dtype=np.float32) if with_targets else None,
        mid_coords_ang=(r_c + 0.02) if with_targets else None,
        ref_barrier_fwd_kcal=18.5 if with_targets else None,
        ref_barrier_rev_kcal=22.0 if with_targets else None,
        p_elec_cond=np.zeros((n, 4), dtype=np.float32) if with_targets else None,
        p_energy_eh=-10.5 if with_targets else None,
        mechanism_class=mechanism_class or family,
        reaction_family=family,
        quarantined=quarantined,
        quarantine_reason=quarantine_reason,
        metadata=dict(metadata or {}),
    )
    rec.ensure_reactant_metadata()
    return rec


def _write_xyz(path: Path, header: str, z_list: list[int], coords: np.ndarray) -> None:
    lines = [str(len(z_list)), header]
    for zi, xyz in zip(z_list, coords, strict=True):
        sym = Z_TO_SYMBOL[int(zi)]
        lines.append(f"{sym} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_synthetic_cyclo70_refdata(root: Path) -> None:
    xyz_dir = root / "20_cyclo70"
    din_path = root / "10_din" / "cyclo70_bh.din"
    din_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Unimolecular: 4-atom linear C4 -> square C4 (F1 = 6/7 = 0.857 >= 0.78)
    z4 = [6, 6, 6, 6]
    r_uni = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]])
    ts_uni = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0], [0.0, 1.7, 0.0]])
    p_uni = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0], [0.0, 1.5, 0.0]])
    _write_xyz(xyz_dir / "R_uni.xyz", "charge = 0 mult = 1", z4, r_uni)
    _write_xyz(xyz_dir / "TS_uni.xyz", "charge = 0 mult = 1", z4, ts_uni)
    _write_xyz(xyz_dir / "P_uni.xyz", "charge = 0 mult = 1", z4, p_uni)

    # 2. Bimolecular: C2 + C2 -> square C4 (MUST be quarantined, NO product-subgraph Kabsch alignment)
    z2 = [6, 6]
    ra = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    rb = np.array([[0.0, 0.0, 0.0], [0.0, 1.4, 0.0]])
    _write_xyz(xyz_dir / "R_bi_a.xyz", "charge = 0 mult = 1", z2, ra)
    _write_xyz(xyz_dir / "R_bi_b.xyz", "charge = 0 mult = 1", z2, rb)
    _write_xyz(xyz_dir / "TS_bi.xyz", "charge = 0 mult = 1", z4, p_uni)
    _write_xyz(xyz_dir / "P_bi.xyz", "charge = 0 mult = 1", z4, p_uni)

    # 3. Bimolecular with missing charge/mult header -> quarantined_missing_state_or_elem
    _write_xyz(xyz_dir / "R_bad.xyz", "comment without state", z2, ra)
    _write_xyz(xyz_dir / "TS_bad.xyz", "charge = 0 mult = 1", z4, p_uni)
    _write_xyz(xyz_dir / "P_bad.xyz", "charge = 0 mult = 1", z4, p_uni)

    din_text = "\n".join(
        [
            "1", "TS_uni", "-1", "R_uni", "0", "25.0 uni forward",
            "1", "TS_uni", "-1", "P_uni", "0", "35.0 uni reverse",
            "1", "TS_bi", "-1", "R_bi_a", "-1", "R_bi_b", "0", "20.0 bi forward",
            "1", "TS_bi", "-1", "P_bi", "0", "40.0 bi reverse",
            "1", "TS_bad", "-1", "R_bad", "-1", "R_bi_b", "0", "20.0 bad forward",
            "1", "TS_bad", "-1", "P_bad", "0", "40.0 bad reverse",
        ]
    )
    din_path.write_text(din_text + "\n", encoding="utf-8")


def test_cyclo70_bimolecular_quarantine_and_no_product_alignment(tmp_path: Path) -> None:
    _build_synthetic_cyclo70_refdata(tmp_path)

    # Default load: ONLY unimolecular is returned; bimolecular is completely quarantined.
    kept, stats = load_cyclo70_refdata(tmp_path)
    assert [r.reaction_id for r in kept] == ["CYCLO70::TS_uni"]
    assert kept[0].quarantined is False
    assert kept[0].n_components_r == 1
    assert stats["kept"] == 1
    assert stats["quarantined_bimolecular"] == 1
    assert stats["quarantined_missing_state_or_elem"] == 1

    # Explicit quarantined_out bucket: bimolecular routed with NO product-subgraph Kabsch alignment.
    q_bucket: list[ReactionRecord] = []
    kept2, stats2 = load_cyclo70_refdata(tmp_path, quarantined_out=q_bucket)
    assert len(kept2) == 1
    assert len(q_bucket) == 1
    assert stats2["quarantined_bimolecular"] == 1
    qr = q_bucket[0]
    assert qr.reaction_id == "CYCLO70::TS_bi"
    assert qr.quarantined is True
    assert qr.quarantine_reason == QUARANTINE_BIMOL_CYCLO70
    assert qr.metadata["product_aligned_reactant"] is False
    assert qr.metadata["stoich_n_reactants"] == 2
    assert qr.n_components_r == 2
    assert qr.p_coords_ang is None and qr.ts_coords_ang is None and qr.b_p is None

    # Fragments stay rigidly separated (~20 Å along z), NOT pulled to ~1.6 Å product geometry.
    frag0 = qr.r_coords_ang[:2]
    frag1 = qr.r_coords_ang[2:]
    inter_dists = np.linalg.norm(frag0[:, None, :] - frag1[None, :, :], axis=-1)
    assert float(np.min(inter_dists)) >= 19.0

    # Quarantined bimolecular record is rejected by single-ended firewall & strict NPZ save.
    with pytest.raises(ValueError, match="quarantined"):
        qr.strip_targets_for_single_ended()
    with pytest.raises(ValueError, match="quarantined"):
        save_records_npz([qr], tmp_path / "bad_se.npz", single_ended_only=True)

    # Legacy NPZ with mechanism_class='cycloaddition_bimol' (no quarantined array) auto-quarantines on load.
    legacy_path = tmp_path / "legacy_cyclo.npz"
    save_records_npz(
        [
            replace(
                qr,
                quarantined=False,
                quarantine_reason="",
                mechanism_class="cycloaddition_bimol",
            )
        ],
        legacy_path,
        single_ended_only=False,
    )
    with np.load(legacy_path, allow_pickle=True) as d:
        stripped_legacy = {k: d[k] for k in d.files if k not in ("quarantined", "quarantine_reasons", "n_components_r")}
    legacy_v2_path = tmp_path / "legacy_v2_cyclo.npz"
    np.savez_compressed(legacy_v2_path, **stripped_legacy)
    reloaded = load_records_npz(legacy_v2_path)
    assert len(reloaded) == 1
    assert reloaded[0].quarantined is True
    assert reloaded[0].quarantine_reason == QUARANTINE_BIMOL_PRODUCT_ALIGNED
    with pytest.raises(ValueError, match="forbidden keys"):
        load_records_npz(legacy_v2_path, require_single_ended=True)

    # Even without forbidden target keys, legacy cycloaddition_bimol auto-quarantines and fails require_single_ended.
    legacy_v2_se = {k: v for k, v in stripped_legacy.items() if k not in FORBIDDEN_SINGLE_ENDED_NPZ_KEYS}
    legacy_v2_se_path = tmp_path / "legacy_v2_cyclo_se.npz"
    np.savez_compressed(legacy_v2_se_path, **legacy_v2_se)
    with pytest.raises(ValueError, match="quarantined"):
        load_records_npz(legacy_v2_se_path, require_single_ended=True)


def test_pure_reactant_molecularity_and_bh9_single_ended_loader(tmp_path: Path) -> None:
    xyz_dir = tmp_path / "20_bh9"
    din_path = tmp_path / "10_din" / "bh9_bh.din"
    din_path.parent.mkdir(parents=True, exist_ok=True)

    # Valid unimolecular open-shell radical (NO P/TS XYZ written — single-ended loader must not touch them!)
    z_rad = [6, 6, 7]
    r_rad = _linear_chain_coords(z_rad)
    _write_xyz(xyz_dir / "BH9_04_1R.xyz", "0 2", z_rad, r_rad)

    # Closed-shell unimolecular (must be skipped when open_shell_only=True)
    _write_xyz(xyz_dir / "BH9_02_1R.xyz", "0 1", [6, 8], _linear_chain_coords([6, 8]))

    # Disconnected non-covalent 2-component radical complex (must be quarantined strictly from R!)
    r_disc = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [10.0, 0.0, 0.0]])
    _write_xyz(xyz_dir / "BH9_04_2R.xyz", "0 2", z_rad, r_disc)

    # Missing state header -> quarantined_missing_state_or_elem
    _write_xyz(xyz_dir / "BH9_04_3R.xyz", "", z_rad, r_rad)

    din_text = "\n".join(
        [
            "1", "BH9_04_1TS", "-1", "BH9_04_1R", "0", "15.0 BH9_1_forward",
            "1", "BH9_02_1TS", "-1", "BH9_02_1R", "0", "12.0 BH9_2_forward",
            "1", "BH9_04_2TS", "-1", "BH9_04_2R", "0", "10.0 BH9_3_forward",
            "1", "BH9_04_3TS", "-1", "BH9_04_3R", "0", "11.0 BH9_4_forward",
            "1", "BH9_04_4TS", "-1", "BH9_04_1R", "-1", "BH9_02_1R", "0", "9.0 BH9_5_forward",
        ]
    )
    din_path.write_text(din_text + "\n", encoding="utf-8")

    assert reactant_molecularity(np.array(z_rad, np.int32), r_rad) == 1
    assert reactant_molecularity(np.array(z_rad, np.int32), r_disc) == 2

    q_out: list[ReactionRecord] = []
    recs, stats = load_bh9_refdata_reactants_single_ended(tmp_path, open_shell_only=True, quarantined_out=q_out)
    assert [r.reaction_id for r in recs] == ["BH9_04_1TS"]
    assert recs[0].reaction_family == "bh9_04"
    assert recs[0].p_coords_ang is None and recs[0].ts_coords_ang is None
    assert recs[0].ref_barrier_fwd_kcal is None and recs[0].ref_barrier_rev_kcal is None
    assert stats["kept"] == 1
    assert stats["skipped_closed_shell"] == 1
    assert stats["quarantined_non_unimolecular_reactant"] == 1
    assert stats["quarantined_missing_state_or_elem"] == 1
    assert stats["quarantined_bimolecular_stoich"] == 1
    assert [q.reaction_id for q in q_out] == ["BH9_04_2TS"]
    assert q_out[0].quarantined is True and q_out[0].n_components_r == 2

    # Verify full loader also quarantines disconnected reactant even when P and TS are connected 1-component!
    _write_xyz(xyz_dir / "BH9_04_2P.xyz", "0 2", z_rad, r_rad)
    _write_xyz(xyz_dir / "BH9_04_2TS.xyz", "0 2", z_rad, r_rad)
    din_path.write_text(
        din_text + "\n1\nBH9_04_2TS\n-1\nBH9_04_2P\n0\n20.0 BH9_3_reverse\n",
        encoding="utf-8",
    )
    q_full: list[ReactionRecord] = []
    recs_full, stats_full = load_bh9_refdata_unimolecular(tmp_path, quarantined_out=q_full)
    assert recs_full == []
    assert stats_full["quarantined_non_unimolecular_reactant"] == 1
    assert [q.reaction_id for q in q_full] == ["BH9_04_2TS"]


def test_explicit_charge_and_uhf_never_defaulted(tmp_path: Path) -> None:
    z = np.array([8, 1], dtype=np.int32)
    x = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], dtype=np.float64)

    with pytest.raises(TypeError):
        ReactionRecord("r0", "ds", z, x)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ReactionRecord("r0", "ds", z, x, charge=0.0)  # type: ignore[call-arg]

    for bad_q in (None, float("nan"), float("inf"), True, "abc"):
        with pytest.raises(ValueError, match="charge"):
            ReactionRecord("r0", "ds", z, x, charge=bad_q, uhf=1)  # type: ignore[arg-type]

    for bad_u in (None, -1, 1.5, float("nan"), False, "1.5"):
        with pytest.raises(ValueError, match="uhf"):
            ReactionRecord("r0", "ds", z, x, charge=0.0, uhf=bad_u)  # type: ignore[arg-type]

    # XYZ header checks
    for name, hdr in [("empty.xyz", ""), ("partial.xyz", "charge = 0"), ("zero_mult.xyz", "0 0")]:
        p = tmp_path / name
        _write_xyz(p, hdr, [8, 1], x)
        with pytest.raises(ValueError):
            read_refdata_xyz(p)

    # NPZ missing charges/uhfs or invalid values
    good = _make_record("ok", [8, 1], charge=0.0, uhf=1, family="fam_x")
    base_npz = tmp_path / "base.npz"
    save_records_npz([good.strip_targets_for_single_ended()], base_npz, single_ended_only=True)
    with np.load(base_npz, allow_pickle=True) as d:
        raw = {k: d[k] for k in d.files}

    no_chg = {k: v for k, v in raw.items() if k != "charges"}
    p_no_chg = tmp_path / "no_chg.npz"
    np.savez_compressed(p_no_chg, **no_chg)
    with pytest.raises(ValueError, match="charges"):
        load_records_npz(p_no_chg)

    nan_chg = dict(raw)
    nan_chg["charges"] = np.array([np.nan], dtype=np.float32)
    p_nan_chg = tmp_path / "nan_chg.npz"
    np.savez_compressed(p_nan_chg, **nan_chg)
    with pytest.raises(ValueError, match="charge"):
        load_records_npz(p_nan_chg)

    bool_uhf = dict(raw)
    bool_uhf["uhfs"] = np.array([True], dtype=bool)
    p_bool_uhf = tmp_path / "bool_uhf.npz"
    np.savez_compressed(p_bool_uhf, **bool_uhf)
    with pytest.raises(ValueError, match="uhf"):
        load_records_npz(p_bool_uhf)


def test_single_ended_r_only_firewall_omits_forbidden_keys(tmp_path: Path) -> None:
    rec = _make_record(
        "rad_1",
        [6, 6, 7],
        family="fam_a",
        with_targets=True,
        metadata={"reactant_xyz": "r.xyz", "product_smiles": "C#N", "p_label": "P1", "barrier_kcal": 12.0},
    )
    # Unstripped record fails single_ended_only save
    with pytest.raises(ValueError, match="Single-ended firewall violation"):
        save_records_npz([rec], tmp_path / "unstripped.npz", single_ended_only=True)

    stripped = rec.strip_targets_for_single_ended(require_unimolecular=True)
    for attr in (
        "p_coords_ang",
        "ts_coords_ang",
        "b_p",
        "mid_coords_ang",
        "ref_barrier_fwd_kcal",
        "ref_barrier_rev_kcal",
        "p_elec_cond",
        "p_energy_eh",
    ):
        assert getattr(stripped, attr) is None
    assert "reactant_xyz" in stripped.metadata
    assert "product_smiles" not in stripped.metadata
    assert "p_label" not in stripped.metadata
    assert "barrier_kcal" not in stripped.metadata

    # Strict single-ended save completely omits all forbidden NPZ keys
    strict_p = tmp_path / "strict_se.npz"
    save_records_npz([stripped], strict_p, single_ended_only=True, require_unimolecular=True)
    with np.load(strict_p, allow_pickle=True) as d:
        assert set(d.files).isdisjoint(FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)
        assert bool(d["single_ended_firewall"]) is True

    fw_ok = audit_single_ended_npz(strict_p, forbid_target_keys=True, require_unimolecular=True, require_open_shell=True)
    assert fw_ok["firewall_pass"] is True
    assert fw_ok["forbidden_keys_present"] == []
    reloaded = load_records_npz(strict_p, require_single_ended=True)
    assert len(reloaded) == 1 and reloaded[0].reaction_family == "fam_a"

    # Legacy-style save (single_ended_only=False) leaves forbidden keys and fails strict audit
    legacy_p = tmp_path / "legacy_se.npz"
    save_records_npz([stripped], legacy_p, single_ended_only=False)
    fw_bad = audit_single_ended_npz(legacy_p, forbid_target_keys=True, require_unimolecular=True)
    assert fw_bad["firewall_pass"] is False
    assert "p_coords_ang" in fw_bad["forbidden_keys_present"]
    with pytest.raises(ValueError, match="forbidden keys"):
        load_records_npz(legacy_p, require_single_ended=True)

    # Disconnected record fails require_unimolecular=True
    disc = _make_record(
        "disc_1",
        [6, 7],
        coords=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        family="fam_a",
    )
    with pytest.raises(ValueError, match="non-unimolecular"):
        disc.strip_targets_for_single_ended(require_unimolecular=True)
    with pytest.raises(ValueError, match="non-unimolecular"):
        save_records_npz([disc], tmp_path / "disc.npz", single_ended_only=True, require_unimolecular=True)


def _clean_four_worlds() -> tuple[list[ReactionRecord], list[ReactionRecord], list[ReactionRecord], list[ReactionRecord]]:
    # Distinct Hill formulas, distinct graphs, distinct IDs, distinct families
    world_a = [_make_record("T1x::train::001", [6, 8], dataset="Transition1x_train", charge=0.0, uhf=0, family="t1x_closed_shell_formula:co")]
    world_b = [_make_record("EXT_B_1", [6, 7], dataset="ext_b", charge=0.0, uhf=1, family="fam_b")]
    world_c = [_make_record("EXT_C_1", [6, 9], dataset="ext_c", charge=0.0, uhf=1, family="fam_c")]
    dev = [_make_record("BH9_01_1TS", [6, 6, 7], dataset="BH9_refdata", charge=0.0, uhf=1, family="bh9_01")]
    return world_a, world_b, world_c, dev


def test_four_way_audit_passes_clean_and_catches_every_leak_type() -> None:
    wa, wb, wc, dev = _clean_four_worlds()
    clean = audit_four_way_zero_overlap(wa, wb, wc, dev)
    assert clean["zero_leakage_pass"] is True, clean["failures"]
    assert len(clean["pairwise"]) == 6

    # 1. ID-only leak (World B vs World C)
    wb_id = [_make_record("DUP_ID", [6, 7], family="fam_b")]
    wc_id = [_make_record("DUP_ID", [6, 9], family="fam_c")]
    r_id = audit_four_way_zero_overlap(wa, wb_id, wc_id, dev)
    assert r_id["zero_leakage_pass"] is False
    assert r_id["checks"]["all_pairwise_zero_id_overlap"] is False
    assert r_id["checks"]["all_pairwise_zero_graph_overlap"] is True
    assert r_id["checks"]["all_pairwise_zero_formula_overlap"] is True
    assert r_id["checks"]["all_pairwise_zero_family_overlap"] is True

    # 2a. Reactant graph leak with atom permutation + 3D rotation (and spoofed stored reactant_graph_key)
    z_orig = [6, 6, 6, 8]
    c_orig = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.4, 0.0, 0.0]])
    perm = [3, 1, 0, 2]
    theta = 1.1
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    c_perm = c_orig[perm] @ rot.T + np.array([5.0, -3.0, 2.0])
    z_perm = [z_orig[i] for i in perm]
    rec_b_g = _make_record("B_G", z_orig, coords=c_orig, family="fam_b")
    rec_c_g = _make_record("C_G", z_perm, coords=c_perm, family="fam_c")
    rec_c_g.reactant_graph_key = "spoofed_different_key"
    k1 = canonical_reactant_topology_key(np.array(z_orig, np.int32), covalent_adjacency(np.array(z_orig, np.int32), c_orig))
    k2 = canonical_reactant_topology_key(np.array(z_perm, np.int32), covalent_adjacency(np.array(z_perm, np.int32), c_perm))
    assert k1 == k2
    r_g = audit_four_way_zero_overlap(wa, [rec_b_g], [rec_c_g], dev)
    assert r_g["zero_leakage_pass"] is False
    assert r_g["checks"]["all_pairwise_zero_graph_overlap"] is False
    assert r_g["pairwise"]["world_b__vs__world_c"]["reactant_topology_overlap"] == 1

    # 2b. Stored graph-key-only leak (distinct formulas/geometries, colliding stored reactant_graph_key)
    rec_b_sk = _make_record("B_SK", [6, 7], family="fam_b")
    rec_c_sk = _make_record("C_SK", [6, 9], family="fam_c")
    rec_c_sk.reactant_graph_key = rec_b_sk.reactant_graph_key
    r_sk = audit_four_way_zero_overlap(wa, [rec_b_sk], [rec_c_sk], dev)
    assert r_sk["zero_leakage_pass"] is False
    assert r_sk["checks"]["all_pairwise_zero_graph_overlap"] is False
    assert r_sk["checks"]["all_pairwise_zero_formula_overlap"] is True

    # 3a. Parent formula-only leak via genuine structural isomers (linear C-C-C-O vs branched C(C)(C)O)
    c_star = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-0.75, 1.299, 0.0], [-0.70, -1.212, 0.0]])
    rec_b_iso = _make_record("B_ISO", z_orig, coords=c_orig, family="fam_b")
    rec_c_iso = _make_record("C_ISO", z_orig, coords=c_star, family="fam_c")
    assert canonical_parent_formula(rec_b_iso.atomic_numbers) == "C3O"
    assert canonical_parent_formula(rec_c_iso.atomic_numbers) == "C3O"
    r_iso = audit_four_way_zero_overlap(wa, [rec_b_iso], [rec_c_iso], dev)
    assert r_iso["zero_leakage_pass"] is False
    assert r_iso["checks"]["all_pairwise_zero_formula_overlap"] is False
    assert r_iso["pairwise"]["world_b__vs__world_c"]["reactant_topology_overlap"] == 0
    assert r_iso["pairwise"]["world_b__vs__world_c"]["parent_formula_overlap"] == 1

    # 3b. Cross-electronic-state leak (World A closed-shell neutral vs World C radical cation of same Z/graph)
    wa_co = [_make_record("T1x::train::co", [6, 8], dataset="Transition1x_train", charge=0.0, uhf=0, family="t1x_closed_shell_formula:co")]
    wc_co_plus = [_make_record("C_CO_PLUS", [6, 8], charge=1.0, uhf=1, family="fam_c")]
    r_cs = audit_four_way_zero_overlap(wa_co, wb, wc_co_plus, dev)
    assert r_cs["zero_leakage_pass"] is False
    pair_ac = r_cs["pairwise"]["world_a__vs__world_c"]
    assert pair_ac["parent_formula_overlap"] == 1
    assert pair_ac["reactant_topology_overlap"] == 1
    assert pair_ac["reactant_state_graph_overlap"] == 0

    # 4. Reaction family-only leak (case/punctuation normalization)
    wb_fam = [_make_record("B_F", [6, 7], family="H-Shift 1,4")]
    wc_fam = [_make_record("C_F", [6, 9], family="h_shift_1_4")]
    assert normalize_reaction_family("H-Shift 1,4") == normalize_reaction_family("h_shift_1_4")
    r_fam = audit_four_way_zero_overlap(wa, wb_fam, wc_fam, dev)
    assert r_fam["zero_leakage_pass"] is False
    assert r_fam["checks"]["all_pairwise_zero_family_overlap"] is False
    assert r_fam["checks"]["all_pairwise_zero_id_overlap"] is True
    assert r_fam["checks"]["all_pairwise_zero_graph_overlap"] is True
    assert r_fam["checks"]["all_pairwise_zero_formula_overlap"] is True

    # World A explicit family leak vs World B
    wa_fam = [_make_record("T1x::train::f", [6, 8], dataset="Transition1x_train", charge=0.0, uhf=0, family="fam_b")]
    r_waf = audit_four_way_zero_overlap(wa_fam, wb, wc, dev)
    assert r_waf["zero_leakage_pass"] is False
    assert r_waf["pairwise"]["world_a__vs__world_b"]["reaction_family_overlap"] == 1

    # 5. dev vs World C overlap, bimolecular, closed-shell, missing family, duplicate ID
    r_dev_c = audit_four_way_zero_overlap(wa, wb, [_make_record("C_D", [6, 16], family="BH9_01")], dev)
    assert r_dev_c["zero_leakage_pass"] is False
    assert r_dev_c["pairwise"]["world_c__vs__dev_hypothesis_radicals"]["reaction_family_overlap"] == 1

    wc_bi = [_make_record("C_BI", [6, 9], coords=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]), family="fam_c")]
    r_bi = audit_four_way_zero_overlap(wa, wb, wc_bi, dev)
    assert r_bi["checks"]["zero_bimolecular_in_required_splits"] is False

    wc_cs = [_make_record("C_CS", [6, 9], charge=0.0, uhf=0, family="fam_c")]
    r_closed = audit_four_way_zero_overlap(wa, wb, wc_cs, dev)
    assert r_closed["checks"]["all_open_shell_in_required_splits"] is False

    wc_nf = _make_record("C_NF", [6, 9], family="fam_c")
    wc_nf.reaction_family = ""
    wc_nf.mechanism_class = ""
    r_nf = audit_four_way_zero_overlap(wa, wb, [wc_nf], dev)
    assert r_nf["checks"]["zero_missing_families_in_required_splits"] is False

    wb_dup = [_make_record("SAME", [6, 7], family="fam_b"), _make_record("SAME", [6, 16], family="fam_b2")]
    r_dup = audit_four_way_zero_overlap(wa, wb_dup, wc, dev)
    assert r_dup["checks"]["zero_duplicate_ids_within_splits"] is False

    # BH9 quarantine metadata helper checks
    q_flag, _ = is_quarantined_record(_make_record("Q1", [6, 9], metadata={"product_aligned_reactant": True}))
    assert q_flag is True


def test_split_radical_worlds_and_v2_dev_ids_constant() -> None:
    assert len(V2_DEV_HYPOTHESIS_RADICAL_IDS) == 15
    assert len(set(V2_DEV_HYPOTHESIS_RADICAL_IDS)) == 15
    assert "BH9_01_1TS" in V2_DEV_HYPOTHESIS_RADICAL_IDS

    wa = [_make_record("T1x::train::0", [6, 8], dataset="Transition1x_train", charge=0.0, uhf=0, family="t1x_closed_shell_formula:co")]
    dev = [_make_record("BH9_01_1TS", [6, 6, 7], family="bh9_01")]
    candidates = [
        _make_record("BH9_01_99TS", [6, 6, 6, 7], family="bh9_01"),  # collides with dev family -> excluded
        _make_record("A_COLLIDE", [6, 8], charge=1.0, uhf=1, family="fam_new"),  # collides with World A formula -> excluded
        _make_record("CLOSED_1", [6, 16], charge=0.0, uhf=0, family="fam_s"),  # closed shell -> excluded
        _make_record("BIMOL_1", [6, 17], coords=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]), family="fam_cl"),  # bimol -> excluded
        _make_record("V2_POOL_1", [6, 7], family="fam_b_only"),  # forbidden in World C -> forced to World B
        _make_record("V2_POOL_SIB", [6, 6, 9], family="fam_b_only"),  # same family as V2_POOL_1 -> stays in World B
        _make_record("FREE_C1", [6, 9], family="fam_c1"),
        _make_record("FREE_C2", [6, 16], family="fam_c2"),
    ]
    wb1, wc1, excl1 = split_radical_worlds(
        candidates,
        world_a=wa,
        dev_radicals=dev,
        world_b_fraction=0.5,
        seed=20261218,
        forbidden_world_c_ids={"V2_POOL_1"},
    )
    wb2, wc2, excl2 = split_radical_worlds(
        candidates,
        world_a=wa,
        dev_radicals=dev,
        world_b_fraction=0.5,
        seed=20261218,
        forbidden_world_c_ids={"V2_POOL_1"},
    )
    assert [r.reaction_id for r in wb1] == [r.reaction_id for r in wb2]
    assert [r.reaction_id for r in wc1] == [r.reaction_id for r in wc2]
    assert excl1 == excl2
    assert "V2_POOL_1" not in {r.reaction_id for r in wc1}
    assert "V2_POOL_SIB" not in {r.reaction_id for r in wc1}
    assert {"V2_POOL_1", "V2_POOL_SIB"} <= {r.reaction_id for r in wb1}
    assert "BH9_01_99TS" in excl1["overlap_dev:family"]
    assert "CLOSED_1" in excl1["closed_shell_uhf_eq_0"]

    audit = audit_four_way_zero_overlap(wa, wb1, wc1, dev)
    assert audit["zero_leakage_pass"] is True, audit["failures"]

    # Forced family conflict raises ValueError
    with pytest.raises(ValueError, match="Conflicting forced family"):
        split_radical_worlds(
            candidates,
            world_a=wa,
            dev_radicals=dev,
            force_world_b_families={"fam_c1"},
            force_world_c_families={"fam_c1"},
        )


@pytest.mark.archive
def test_freeze_script_end_to_end_and_fail_closed(tmp_path: Path) -> None:
    mod = _load_freeze_script_module()
    assert mod._safe_git_sha(tmp_path) == "unknown"

    # Build tiny World A t1x_elec_*.npz directory
    t1x_dir = tmp_path / "t1x"
    for sp, z_l in [("train", [6, 8]), ("val", [6, 6, 8]), ("test", [7, 7])]:
        rec = _make_record(f"T1x::{sp}::0", z_l, dataset=f"Transition1x_{sp}", charge=0.0, uhf=0, family=f"t1x_closed_shell_formula:{sp}")
        save_records_npz([rec], t1x_dir / f"t1x_elec_{sp}.npz")

    # Build extra radical NPZ + CYCLO70 refdata for quarantine check
    ext_recs = [
        _make_record("BH9_01_1TS", [6, 6, 7], family="bh9_01", with_targets=True),
        _make_record("BH9_01_2TS", [6, 6, 6, 7], family="bh9_01", with_targets=True),
        _make_record("BH9_01_EXTRA", [6, 6, 6, 6, 7], family="bh9_01", with_targets=True),  # shares dev family -> excluded
        _make_record("EXT_B1", [6, 7], family="ext_fam_b", with_targets=True),
        _make_record("EXT_C1", [6, 9], family="ext_fam_c", with_targets=True),
        _make_record("EXT_CLOSED", [6, 16], charge=0.0, uhf=0, family="ext_fam_s"),
    ]
    ext_npz = tmp_path / "extra_rads.npz"
    save_records_npz(ext_recs, ext_npz)

    refdata_dir = tmp_path / "refdata"
    _build_synthetic_cyclo70_refdata(refdata_dir)

    dev_file = tmp_path / "dev_ids.json"
    dev_file.write_text(json.dumps(["BH9_01_1TS", "BH9_01_2TS"]), encoding="utf-8")

    out_dir = tmp_path / "frozen_v3"
    out_manifest = tmp_path / "v3_manifest.json"
    v2_manifest = tmp_path / "v2_manifest.json"
    v2_manifest.write_text(json.dumps({"split_reaction_ids": {"bh9_rl_pool": ["EXT_B1"]}}), encoding="utf-8")

    rc = mod.main(
        [
            "--out-dir", str(out_dir),
            "--out-manifest", str(out_manifest),
            "--t1x-dir", str(t1x_dir),
            "--bh9-source", "none",
            "--bh9-frozen-dir", str(tmp_path / "nonexistent_frozen"),
            "--refdata-root", str(refdata_dir),
            "--extra-radical-npz", f"synth_ext={ext_npz}",
            "--v2-manifest", str(v2_manifest),
            "--dev-ids-file", str(dev_file),
            "--expected-dev-count", "2",
            "--min-world-b", "1",
            "--min-world-c", "1",
        ]
    )
    assert rc == 0
    assert out_manifest.exists()
    m = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert m["gate_v3_g0_data_pass"] is True
    assert m["splits"]["dev_hypothesis_radicals"]["n_records"] == 2
    assert m["splits"]["v3_radical_rl_pool"]["n_records"] == 1
    assert m["splits"]["v3_radical_blind_test"]["n_records"] == 1
    assert m["split_reaction_ids"]["v3_radical_rl_pool"] == ["EXT_B1"]
    assert m["split_reaction_ids"]["v3_radical_blind_test"] == ["EXT_C1"]
    assert m["cyclo70_quarantine"]["raw_cyclo70"]["n_bimolecular_or_non_unimol_quarantined"] == 1
    assert m["cyclo70_quarantine"]["raw_cyclo70"]["admitted_to_v3_radicals"] == 0
    for sname in ("dev_hypothesis_radicals", "v3_radical_rl_pool", "v3_radical_blind_test"):
        p = out_dir / f"{sname}.npz"
        assert p.exists()
        assert len(m["splits"][sname]["sha256"]) == 64
        with np.load(p, allow_pickle=True) as d:
            assert set(d.files).isdisjoint(FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)

    # Fail-closed when min-world-c cannot be satisfied (e.g. BH9-like family crunch)
    bad_dir = tmp_path / "frozen_v3_fail"
    bad_manifest = tmp_path / "v3_manifest_fail.json"
    rc_fail = mod.main(
        [
            "--out-dir", str(bad_dir),
            "--out-manifest", str(bad_manifest),
            "--t1x-dir", str(t1x_dir),
            "--bh9-source", "none",
            "--bh9-frozen-dir", str(tmp_path / "nonexistent_frozen"),
            "--refdata-root", str(refdata_dir),
            "--extra-radical-npz", f"synth_ext={ext_npz}",
            "--v2-manifest", str(v2_manifest),
            "--dev-ids-file", str(dev_file),
            "--expected-dev-count", "2",
            "--min-world-c", "5",
        ]
    )
    assert rc_fail == 1
    assert not bad_manifest.exists()
    assert not (bad_dir / "v3_radical_blind_test.npz").exists()
    diag = bad_manifest.with_suffix(".failed.json")
    assert diag.exists()
    dm = json.loads(diag.read_text(encoding="utf-8"))
    assert dm["gate_v3_g0_data_pass"] is False

    # Dry-run writes .dry_run.json, creates zero NPZ files, and never overwrites canonical manifest
    dry_dir = tmp_path / "frozen_v3_dry"
    dry_manifest = tmp_path / "v3_manifest_dry.json"
    dry_manifest.write_text('{"sentinel": true}\n', encoding="utf-8")
    rc_dry = mod.main(
        [
            "--out-dir", str(dry_dir),
            "--out-manifest", str(dry_manifest),
            "--t1x-dir", str(t1x_dir),
            "--bh9-source", "none",
            "--bh9-frozen-dir", str(tmp_path / "nonexistent_frozen"),
            "--refdata-root", str(refdata_dir),
            "--extra-radical-npz", f"synth_ext={ext_npz}",
            "--v2-manifest", str(v2_manifest),
            "--dev-ids-file", str(dev_file),
            "--expected-dev-count", "2",
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert json.loads(dry_manifest.read_text(encoding="utf-8")) == {"sentinel": True}
    dry_written = dry_manifest.with_suffix(".dry_run.json")
    assert dry_written.exists()
    assert json.loads(dry_written.read_text(encoding="utf-8"))["dry_run"] is True
    assert not dry_dir.exists()

    # Disk-cap enforcement fails closed without leaving staged NPZs or canonical manifest
    cap_dir = tmp_path / "frozen_v3_cap"
    cap_manifest = tmp_path / "v3_manifest_cap.json"
    rc_cap = mod.main(
        [
            "--out-dir", str(cap_dir),
            "--out-manifest", str(cap_manifest),
            "--t1x-dir", str(t1x_dir),
            "--bh9-source", "none",
            "--bh9-frozen-dir", str(tmp_path / "nonexistent_frozen"),
            "--refdata-root", str(refdata_dir),
            "--extra-radical-npz", f"synth_ext={ext_npz}",
            "--v2-manifest", str(v2_manifest),
            "--dev-ids-file", str(dev_file),
            "--expected-dev-count", "2",
            "--max-output-bytes", "16",
        ]
    )
    assert rc_cap == 1
    assert not cap_manifest.exists()
    assert not (cap_dir / "v3_radical_rl_pool.npz").exists()
    assert cap_manifest.with_suffix(".failed.json").exists()


def test_every_target_field_and_homodimer_and_evidence_contract(tmp_path: Path) -> None:
    # 1. Every single one of the 8 target fields is rejected individually by single_ended_only=True
    base = _make_record("rad_clean", [6, 7], family="fam_a").strip_targets_for_single_ended(require_unimolecular=True)
    n = base.n_atoms
    target_payloads: list[tuple[str, Any]] = [
        ("p_coords_ang", np.zeros((n, 3), dtype=np.float64)),
        ("ts_coords_ang", np.zeros((n, 3), dtype=np.float64)),
        ("b_p", np.zeros((n, n), dtype=np.float32)),
        ("mid_coords_ang", np.zeros((n, 3), dtype=np.float64)),
        ("p_elec_cond", np.zeros((n, 4), dtype=np.float32)),
        ("p_energy_eh", -1.23),
        ("ref_barrier_fwd_kcal", 12.0),
        ("ref_barrier_rev_kcal", 15.0),
    ]
    for attr, val in target_payloads:
        dirty = replace(base, **{attr: val})
        with pytest.raises(ValueError, match=attr):
            save_records_npz([dirty], tmp_path / f"dirty_{attr}.npz", single_ended_only=True)

    # 2. Homodimerization (-2 A -> 1 TS) is quarantined as bimolecular in both CYCLO70 and BH9 loaders
    _build_synthetic_cyclo70_refdata(tmp_path)
    cyc_din = tmp_path / "10_din" / "cyclo70_bh.din"
    cyc_din.write_text(
        cyc_din.read_text(encoding="utf-8")
        + "1\nTS_dimer\n-2\nR_bi_a\n0\n22.0 dimer forward\n"
        + "1\nTS_dimer\n-1\nP_bi\n0\n38.0 dimer reverse\n",
        encoding="utf-8",
    )
    _write_xyz(
        tmp_path / "20_cyclo70" / "TS_dimer.xyz",
        "charge = 0 mult = 1",
        [6, 6, 6, 6],
        np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.4, 1.4, 0.0], [0.0, 1.4, 0.0]]),
    )
    q_cyc: list[ReactionRecord] = []
    kept_cyc, stats_cyc = load_cyclo70_refdata(tmp_path, quarantined_out=q_cyc)
    assert [r.reaction_id for r in kept_cyc] == ["CYCLO70::TS_uni"]
    assert stats_cyc["quarantined_bimolecular"] == 2
    assert "CYCLO70::TS_dimer" in {q.reaction_id for q in q_cyc}

    # 3. include_bimolecular_quarantined=True exposes records still flagged quarantined=True
    all_cyc, _ = load_cyclo70_refdata(tmp_path, include_bimolecular_quarantined=True)
    by_id_cyc = {r.reaction_id: r for r in all_cyc}
    assert by_id_cyc["CYCLO70::TS_uni"].quarantined is False
    assert by_id_cyc["CYCLO70::TS_bi"].quarantined is True
    assert by_id_cyc["CYCLO70::TS_dimer"].quarantined is True

    # 4. V2_DEV_HYPOTHESIS_RADICAL_IDS matches archived repo evidence and manifests/ood_splits_v1.json
    ev_3b = REPO_ROOT / "docs" / "evidence" / "v2_3b_blackbox_dft_audit_20261215.json"
    ev_4a = REPO_ROOT / "docs" / "evidence" / "v2_4_flagship_a_crn_dft_20261217.json"
    v2_man = REPO_ROOT / "manifests" / "ood_splits_v1.json"
    if ev_3b.exists() and ev_4a.exists() and v2_man.exists():
        d3b = json.loads(ev_3b.read_text(encoding="utf-8"))
        d4a = json.loads(ev_4a.read_text(encoding="utf-8"))
        dm2 = json.loads(v2_man.read_text(encoding="utf-8"))
        rad14 = {r["reaction_id"] for r in d3b["per_target_records"] if r.get("uhf", 0) > 0}
        flag_a = d4a["discovery_summary"]["target_reaction_id"]
        assert len(rad14) == 14
        assert flag_a == "BH9_01_1TS"
        assert set(V2_DEV_HYPOTHESIS_RADICAL_IDS) == (rad14 | {flag_a})
        assert set(V2_DEV_HYPOTHESIS_RADICAL_IDS) <= set(dm2["split_reaction_ids"]["bh9_blind_test"])
        assert set(V2_DEV_HYPOTHESIS_RADICAL_IDS).isdisjoint(set(dm2["split_reaction_ids"]["bh9_rl_pool"]))

    # 5. Torch-free import guard for rxnrlvr.data
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "import rxnrlvr.data\n"
        "print('TORCH_FREE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TORCH_FREE_OK" in proc.stdout


@pytest.mark.archive
def test_archived_freeze_script_is_torch_free() -> None:
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    code = (
        "import importlib.util, sys\n"
        "sys.modules['torch'] = None\n"
        "spec = importlib.util.spec_from_file_location('s', "
        f"{str(REPO_ROOT / 'scripts' / 'archive' / 'v3' / 'v3_0_freeze_splits.py')!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "print('TORCH_FREE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TORCH_FREE_OK" in proc.stdout


def test_review_regressions_cascade_drop_workers1_and_covalent_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rxnrlvr.data as data_mod
    from rxnrlvr.oracles import OracleBatchResult

    # 1. Per-record pre-filtering: RDB7-Rad-style dev/World-A formula collision must NOT cascade to clean siblings
    wa = [_make_record("T1x::train::0", [6, 8], dataset="Transition1x_train", charge=0.0, uhf=0, family="t1x_closed_shell_formula:co")]
    dev = [_make_record("DEV1", [6, 7], family="bh9_01")]
    cands = [
        _make_record("R1_CN", [6, 7], family="intra_h_migration"),         # collides with DEV1 formula only
        _make_record("R2_CF", [6, 9], family="intra_h_migration"),         # clean sibling in same family -> MUST survive
        _make_record("R3_CO_PLUS", [6, 8], charge=1.0, uhf=1, family="ring_open"),  # collides with World A formula
        _make_record("R4_CS", [6, 16], family="ring_open"),                # clean sibling in same family -> MUST survive
        _make_record("R5_DEV_FAM", [6, 17], family="bh9_01"),              # directly shares dev family -> MUST drop
    ]
    wb, wc, excl = split_radical_worlds(cands, world_a=wa, dev_radicals=dev, world_b_fraction=0.5, seed=0)
    surviving = {r.reaction_id for r in wb + wc}
    assert surviving == {"R2_CF", "R4_CS"}
    assert "R1_CN" in [rid for k, v in excl.items() if k.startswith("overlap_dev:") for rid in v]
    assert "R3_CO_PLUS" in [rid for k, v in excl.items() if k.startswith("overlap_world_a:") for rid in v]
    assert "R5_DEV_FAM" in excl["overlap_dev:family"]
    assert audit_four_way_zero_overlap(wa, wb, wc, dev)["zero_leakage_pass"] is True

    # 2. drop_forbidden_world_c=True drops only the forbidden IDs, preserving unseen same-family siblings
    bh9_04_cands = [
        _make_record("BH9_04_old", [6, 6, 7], family="bh9_04"),
        _make_record("BH9_04_new", [6, 6, 9], family="bh9_04"),
        _make_record("EXT_B", [6, 16], family="ext_fam_b"),
    ]
    wb_d, wc_d, excl_d = split_radical_worlds(
        bh9_04_cands,
        world_a=wa,
        dev_radicals=dev,
        forbidden_world_c_ids={"BH9_04_old"},
        drop_forbidden_world_c=True,
        force_world_c_families={"bh9_04"},
    )
    assert excl_d["forbidden_world_c_dropped"] == ["BH9_04_old"]
    assert [r.reaction_id for r in wc_d] == ["BH9_04_new"]
    assert [r.reaction_id for r in wb_d] == ["EXT_B"]
    assert audit_four_way_zero_overlap(wa, wb_d, wc_d, dev)["zero_leakage_pass"] is True

    # When drop_forbidden_world_c=False, the whole cluster is constrained out of World C
    wb_k, wc_k, excl_k = split_radical_worlds(
        bh9_04_cands,
        world_a=wa,
        dev_radicals=dev,
        forbidden_world_c_ids={"BH9_04_old"},
        drop_forbidden_world_c=False,
        force_world_b_families={"ext_fam_b"},
        force_world_c_families={"bh9_04"},
    )
    assert wc_k == []
    assert [r.reaction_id for r in wb_k] == ["EXT_B"]
    assert sorted(excl_k["forbidden_world_c_conflicts_with_forced_world_c"]) == ["BH9_04_new", "BH9_04_old"]

    wb_b, wc_b, excl_b = split_radical_worlds(
        bh9_04_cands,
        world_a=wa,
        dev_radicals=dev,
        forbidden_world_c_ids={"BH9_04_old"},
        drop_forbidden_world_c=False,
    )
    assert sorted(r.reaction_id for r in wb_b) == ["BH9_04_new", "BH9_04_old"]
    assert [r.reaction_id for r in wc_b] == ["EXT_B"]
    assert "forbidden_world_c_dropped" not in excl_b

    # 3. precompute_reactant_electronic_features(..., n_workers=1, oracle_worker_name=...) + r_failed accounting
    build_calls: list[tuple[str, dict[str, Any]]] = []

    class _StubOracle:
        def evaluate_batch(self, mols: list[Any], *, want_forces: bool = False) -> OracleBatchResult:
            n_m = len(mols)
            conv = np.array([i % 2 == 0 for i in range(n_m)], dtype=bool)
            e = np.array([-1.0 if ok else np.nan for ok in conv], dtype=np.float64)
            return OracleBatchResult(
                energies_eh=e,
                forces_eh_bohr=None,
                converged=conv,
                s2_expectation=np.zeros(n_m, dtype=np.float64),
                q_atomic=[np.zeros(m.n_atoms) for m in mols],
                s_atomic=[np.zeros(m.n_atoms) for m in mols],
                wiberg_val=[np.ones(m.n_atoms) for m in mols],
            )

    def _fake_build(name: str, **kwargs: Any) -> _StubOracle:
        build_calls.append((name, kwargs))
        return _StubOracle()

    monkeypatch.setattr(data_mod, "build_oracle", _fake_build)
    r_pair = [_make_record("E1", [6, 7], family="f1"), _make_record("E2", [6, 9], family="f2")]
    st = precompute_reactant_electronic_features(
        r_pair, n_workers=1, oracle_worker_name="tblite_gfn2_xtb", include_product=False
    )
    assert len(build_calls) == 1 and build_calls[0][0] == "tblite_gfn2_xtb"
    assert st["n_records"] == 2 and st["r_converged"] == 1 and st["r_failed"] == 1
    assert r_pair[0].r_energy_eh == -1.0 and r_pair[1].r_energy_eh is None

    # 4. Non-default covalent_scale=1.35 threaded through strip, save, and CLI (C-C=1.95 Å: dimol@1.25, unimol@1.35)
    c_border = np.array([[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [3.41, 0.0, 0.0]])
    rec_border = _make_record("BORD_1", [6, 6, 7], coords=c_border, family="fam_b", with_targets=True)
    with pytest.raises(ValueError, match="non-unimolecular"):
        rec_border.strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=1.25)
    stripped_b = rec_border.strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=1.35)
    assert stripped_b.n_components_r == 1
    p_bord = tmp_path / "bord.npz"
    save_records_npz([stripped_b], p_bord, single_ended_only=True, require_unimolecular=True, covalent_scale=1.35)


@pytest.mark.archive
def test_archived_freeze_script_covalent_scale_and_workers1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rxnrlvr.data as data_mod
    from rxnrlvr.oracles import OracleBatchResult

    class _StubOracle:
        def evaluate_batch(self, mols: list[Any], *, want_forces: bool = False) -> OracleBatchResult:
            n_m = len(mols)
            conv = np.array([i % 2 == 0 for i in range(n_m)], dtype=bool)
            e = np.array([-1.0 if ok else np.nan for ok in conv], dtype=np.float64)
            return OracleBatchResult(
                energies_eh=e,
                forces_eh_bohr=None,
                converged=conv,
                s2_expectation=np.zeros(n_m, dtype=np.float64),
                q_atomic=[np.zeros(m.n_atoms) for m in mols],
                s_atomic=[np.zeros(m.n_atoms) for m in mols],
                wiberg_val=[np.ones(m.n_atoms) for m in mols],
            )

    monkeypatch.setattr(data_mod, "build_oracle", lambda _name, **_kw: _StubOracle())
    c_border = np.array([[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [3.41, 0.0, 0.0]])
    rec_border = _make_record("BORD_1", [6, 6, 7], coords=c_border, family="fam_b", with_targets=True)
    mod = _load_freeze_script_module()
    ext_recs = [
        _make_record("BH9_01_1TS", [6, 6, 9], family="bh9_01", with_targets=True),
        rec_border,
        _make_record("C_OK", [6, 16], family="fam_c", with_targets=True),
    ]
    ext_npz = tmp_path / "ext_bord.npz"
    save_records_npz(ext_recs, ext_npz)
    dev_f = tmp_path / "dev1.json"
    dev_f.write_text(json.dumps(["BH9_01_1TS"]), encoding="utf-8")
    out_dir = tmp_path / "frozen_bord"
    out_man = tmp_path / "man_bord.json"
    rc = mod.main(
        [
            "--out-dir", str(out_dir),
            "--out-manifest", str(out_man),
            "--skip-world-a",
            "--bh9-source", "none",
            "--bh9-frozen-dir", str(tmp_path / "none_f"),
            "--refdata-root", str(tmp_path / "none_r"),
            "--extra-radical-npz", f"ext={ext_npz}",
            "--v2-manifest", str(tmp_path / "none_v2.json"),
            "--dev-ids-file", str(dev_f),
            "--expected-dev-count", "1",
            "--covalent-scale", "1.35",
            "--precompute-elec",
            "--workers", "1",
        ]
    )
    assert rc == 0
    m_b = json.loads(out_man.read_text(encoding="utf-8"))
    assert m_b["gate_v3_g0_data_pass"] is True
    assert m_b["electronic_feature_precompute"]["n_computed"] == 3
    assert m_b["electronic_feature_precompute"]["r_converged"] == 2
    assert m_b["electronic_feature_precompute"]["r_failed"] == 1


@pytest.mark.archive
def test_freeze_exclude_family_and_extra_provenance_fail_closed(tmp_path: Path) -> None:
    mod = _load_freeze_script_module()
    ext_recs = [
        _make_record("BH9_01_1TS", [6, 6, 9], family="bh9_01"),
        _make_record("BH9_03_25TS", [6, 7], family="bh9_03"),       # excluded by --exclude-family
        _make_record("EXT_B_SAME_FORM", [6, 7], family="fam_b"),    # shares formula with BH9_03_25TS -> MUST survive (pre-UF drop)
        _make_record("EXT_C", [6, 16], family="fam_c"),
    ]
    ext_npz = tmp_path / "rdb7_rad.npz"
    save_records_npz(ext_recs, ext_npz)
    dev_f = tmp_path / "dev1.json"
    dev_f.write_text(json.dumps(["BH9_01_1TS"]), encoding="utf-8")

    # 1. Missing NAME in --extra-provenance-json (e.g. raw converter summary JSON) raises ValueError (no silent drop)
    bad_prov = tmp_path / "bad_prov.json"
    bad_prov.write_text(json.dumps({"schema": "rxnrlvr-rdb7-rad-convert/v1", "source": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required top-level"):
        mod.main(
            [
                "--dry-run", "--skip-world-a", "--bh9-source", "none",
                "--bh9-frozen-dir", str(tmp_path / "nf"), "--refdata-root", str(tmp_path / "nr"),
                "--v2-manifest", str(tmp_path / "nv2"),
                "--extra-radical-npz", f"rdb7_rad={ext_npz}",
                "--extra-provenance-json", str(bad_prov),
                "--dev-ids-file", str(dev_f), "--expected-dev-count", "1",
                "--out-manifest", str(tmp_path / "m_bad.json"),
            ]
        )

    # 2. Conflicting --exclude-family and --force-world-c-family raises ValueError
    with pytest.raises(ValueError, match="Conflicting --exclude-family"):
        mod.main(
            [
                "--dry-run", "--skip-world-a", "--bh9-source", "none",
                "--bh9-frozen-dir", str(tmp_path / "nf"), "--refdata-root", str(tmp_path / "nr"),
                "--v2-manifest", str(tmp_path / "nv2"),
                "--extra-radical-npz", f"rdb7_rad={ext_npz}",
                "--dev-ids-file", str(dev_f), "--expected-dev-count", "1",
                "--exclude-family", "BH9_03",
                "--force-world-c-family", "bh9_03",
                "--out-manifest", str(tmp_path / "m_conf.json"),
            ]
        )

    # 3. --exclude-family drops pre-UF without cascading, logs excluded_family:bh9_03, and valid wrapped provenance is embedded
    good_prov = tmp_path / "good_prov.json"
    good_prov.write_text(
        json.dumps({"rdb7_rad": {"source": {"doi": "10.5281/zenodo.8199849"}, "family_scheme": "test"}}),
        encoding="utf-8",
    )
    out_m = tmp_path / "m_ok.json"
    rc = mod.main(
        [
            "--dry-run", "--skip-world-a", "--bh9-source", "none",
            "--bh9-frozen-dir", str(tmp_path / "nf"), "--refdata-root", str(tmp_path / "nr"),
            "--v2-manifest", str(tmp_path / "nv2"),
            "--extra-radical-npz", f"rdb7_rad={ext_npz}",
            "--extra-provenance-json", str(good_prov),
            "--dev-ids-file", str(dev_f), "--expected-dev-count", "1",
            "--exclude-family", "BH9_03",
            "--force-world-b-family", "fam_b",
            "--force-world-c-family", "fam_c",
            "--out-manifest", str(out_m),
        ]
    )
    assert rc == 0
    m = json.loads(out_m.with_suffix(".dry_run.json").read_text(encoding="utf-8"))
    assert m["gate_v3_g0_data_pass"] is True
    assert m["excluded_by_reason"]["excluded_family:bh9_03"] == ["BH9_03_25TS"]
    assert m["split_reaction_ids"]["v3_radical_rl_pool"] == ["EXT_B_SAME_FORM"]
    assert m["split_reaction_ids"]["v3_radical_blind_test"] == ["EXT_C"]
    assert m["config"]["exclude_families"] == ["bh9_03"]
    assert m["sources"]["extra::rdb7_rad"]["source"]["doi"] == "10.5281/zenodo.8199849"


def test_load_records_npz_hoists_keys_once_and_skips_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import Counter
    from numpy.lib.npyio import NpzFile

    recs = [
        _make_record(f"rec_{i:02d}", [6, 7], family=f"fam_{i % 3}", with_targets=True)
        for i in range(12)
    ]
    full_npz = tmp_path / "full.npz"
    save_records_npz(recs, full_npz, single_ended_only=False)

    se_recs = [r.strip_targets_for_single_ended(require_unimolecular=True) for r in recs]
    se_npz = tmp_path / "se.npz"
    save_records_npz(se_recs, se_npz, single_ended_only=True, require_unimolecular=True)

    counts: Counter[str] = Counter()
    orig_getitem = NpzFile.__getitem__

    def _spy_getitem(self: NpzFile, key: str) -> Any:
        counts[key] += 1
        return orig_getitem(self, key)

    monkeypatch.setattr(NpzFile, "__getitem__", _spy_getitem)

    # 1. Full load (include_targets=True): every accessed key is read at most once across 12 records
    counts.clear()
    loaded_full = load_records_npz(full_npz)
    assert len(loaded_full) == 12
    assert all(r.p_coords_ang is not None and r.ts_coords_ang is not None for r in loaded_full)
    assert all(c == 1 for c in counts.values()), f"Repeated NpzFile reads: {dict(counts)}"
    assert counts["r_coords_ang"] == 1 and counts["charges"] == 1 and counts["p_coords_ang"] == 1

    # 2. include_targets=False on a full NPZ: target/forbidden keys are NEVER read, all fields None
    counts.clear()
    loaded_no_t = load_records_npz(full_npz, include_targets=False)
    assert len(loaded_no_t) == 12
    assert set(counts.keys()).isdisjoint(FORBIDDEN_SINGLE_ENDED_NPZ_KEYS), (
        f"Target keys read when include_targets=False: {sorted(set(counts) & FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)}"
    )
    assert all(c == 1 for c in counts.values()), f"Repeated NpzFile reads: {dict(counts)}"
    for r in loaded_no_t:
        assert r.p_coords_ang is None and r.ts_coords_ang is None and r.b_p is None
        assert r.p_elec_cond is None and r.p_energy_eh is None
        assert r.ref_barrier_fwd_kcal is None and r.ref_barrier_rev_kcal is None

    # 3. require_single_ended=True on a strict single-ended NPZ: each key read once, zero forbidden keys
    counts.clear()
    loaded_se = load_records_npz(se_npz, require_single_ended=True)
    assert len(loaded_se) == 12
    assert set(counts.keys()).isdisjoint(FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)
    assert all(c == 1 for c in counts.values()), f"Repeated NpzFile reads: {dict(counts)}"

    # 4. Empty slice (max_reactions=0) returns [] without reading payload arrays
    counts.clear()
    assert load_records_npz(full_npz, max_reactions=0) == []
    assert "r_coords_ang" not in counts and "p_coords_ang" not in counts

    # 5. All-False has_p/has_ts/has_bp in a legacy-style NPZ skips decompressing p_coords_ang/ts_coords_ang/b_p
    legacy_stripped = tmp_path / "legacy_stripped.npz"
    save_records_npz(se_recs, legacy_stripped, single_ended_only=False)
    counts.clear()
    loaded_ls = load_records_npz(legacy_stripped)
    assert len(loaded_ls) == 12
    assert "p_coords_ang" not in counts and "ts_coords_ang" not in counts and "b_p" not in counts




