"""End-to-end and unit tests for V4-2 blinded v4_blind DFT queue & decode pipeline.

Strictly torch-free at top level so all tests run cleanly in minimal offline QC
environments (``xtbflow-qc`` / ``rxnrlvr-gqc``) as well as ``xtbflow``.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.data import ReactionRecord, save_records_npz
from rxnrlvr.geometry import approximate_be_from_graph, canonical_channel_key, covalent_adjacency
from rxnrlvr.rlvr.metrics import exact_mcnemar_pvalue, paired_wilcoxon_pvalue

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipe_mod = _load_script_module("v4_2_blind_v4blind_pipeline_mod", "scripts/v4_2_blind_v4blind_pipeline.py")
audit_mod = _load_script_module("v3_2_blind_dft_audit_for_v4_mod", "scripts/v3_2_blind_dft_audit.py")


# ---------------------------------------------------------------------------
# Synthetic geometry & v4_1_train_and_eval.py-format fixture builders
# ---------------------------------------------------------------------------


def _make_7atom_radical(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a valid 7-atom (C2O + 4H, 3 heavy atoms) single-component radical with R, TS, P."""
    rng = np.random.default_rng(seed)
    z = np.array([6, 6, 8, 1, 1, 1, 1], dtype=np.int32)
    # Clean C-C-O backbone + 4 hydrogens
    r = np.array(
        [
            [0.00, 0.00, 0.00],   # C0
            [1.48, 0.00, 0.00],   # C1
            [2.15, 1.18, 0.00],   # O2
            [-0.45, 0.96, 0.00],  # H3 on C0
            [-0.45, -0.48, 0.83], # H4 on C0
            [-0.45, -0.48, -0.83],# H5 on C0
            [1.92, -0.98, 0.00],  # H6 on C1
        ],
        dtype=np.float64,
    )
    r += rng.normal(0.0, 0.02, size=r.shape)
    r -= r.mean(axis=0, keepdims=True)
    ts = r.copy()
    ts[6] = ts[6] + np.array([-0.6, 0.9, 0.15])
    ts[2] = ts[2] + np.array([0.12, -0.15, 0.05])
    ts -= ts.mean(axis=0, keepdims=True)
    p = r.copy()
    p[6] = p[2] + np.array([0.85, 0.45, 0.0])
    p -= p.mean(axis=0, keepdims=True)
    b_r = approximate_be_from_graph(z, covalent_adjacency(z, r), charge=0.0, uhf=1)
    b_p = approximate_be_from_graph(z, covalent_adjacency(z, p), charge=0.0, uhf=1)
    return z, r, ts, p, b_r, b_p  # type: ignore[return-value]


def _make_v41_anon_candidate(
    *,
    reactant_id: str,
    z: np.ndarray,
    r_coords: np.ndarray,
    ts_coords: np.ndarray,
    b_r: np.ndarray,
    b_p: np.ndarray,
    channel_key: str,
    channel_display: str = "WL3:test_channel",
    charge: float = 0.0,
    uhf: int = 1,
    barrier_fwd: float = 22.0,
    barrier_rev: float = 30.0,
    grad_rms: float = 0.0012,
    grad_max: float = 0.0024,
    nu1: float = -620.0,
    nu2: float = 110.0,
    k_idx: int | None = 0,
    cand_uuid: str | None = None,
) -> dict[str, Any]:
    """Return a candidate dict matching exact ``scripts/v4_1_train_and_eval.py`` anon export schema."""
    n = len(z)
    v1_mw = np.zeros((n, 3), dtype=np.float64)
    v1_mw[0, 0] = 1.0
    obj: dict[str, Any] = {
        "candidate_uuid": cand_uuid or str(uuid.uuid4()),
        "reactant_id": reactant_id,
        "atomic_numbers": [int(v) for v in z.tolist()],
        "n_atoms": int(n),
        "charge": float(charge),
        "uhf": int(uhf),
        "multiplicity": int(uhf) + 1,
        "r_coords_ang": np.asarray(r_coords, dtype=np.float64).tolist(),
        "ts_coords_ang": np.asarray(ts_coords, dtype=np.float64).tolist(),
        "b_r": np.asarray(b_r, dtype=np.float64).tolist(),
        "canonical_channel_key": str(channel_key),
        "channel_display": str(channel_display),
        "b_p_discovered": np.asarray(b_p, dtype=np.float64).tolist(),
        "delta_b_discovered": (np.asarray(b_p, dtype=np.float64) - np.asarray(b_r, dtype=np.float64)).tolist(),
        "v1_mw_unit": v1_mw.tolist(),
        "v1_cart_unit": v1_mw.tolist(),
        "mode_metric": "mass_weighted",
        "gfn2_barrier_fwd_kcal": float(barrier_fwd),
        "gfn2_barrier_rev_kcal": float(barrier_rev),
        "gfn2_energy_eh": -15.4321,
        "gfn2_nu1_cm1": float(nu1),
        "gfn2_nu2_cm1": float(nu2),
        "gfn2_grad_rms_eh_bohr": float(grad_rms),
        "gfn2_grad_max_eh_bohr": float(grad_max),
        "gfn2_spin_contamination": 0.008,
    }
    if k_idx is not None:
        obj["k_idx"] = int(k_idx)
    return obj


def _write_v41_anon_export(
    anon_dir: Path,
    split_name: str,
    token: str,
    candidates: list[dict[str, Any]],
) -> tuple[Path, str]:
    reactants = {str(c["reactant_id"]) for c in candidates}
    payload = {
        "schema": "blind-quantum-audit-queue/v1",
        "engine_agnostic": True,
        "units": {
            "coords": "angstrom",
            "energy": "hartree",
            "barrier": "kcal/mol",
            "gradient": "hartree/bohr",
            "frequency": "cm^-1",
            "mode_vector": "mass_weighted_unit",
        },
        "n_candidates": len(candidates),
        "n_reactants": len(reactants),
        "candidates": candidates,
    }
    path = anon_dir / f"anon_candidates_{split_name}_{token}.json"
    sha = pipe_mod.atomic_write_json(path, payload)
    return path, sha


def _write_v41_mapping_key(
    runs_dir: Path,
    arm_subdir: str,
    raw_arm: str,
    split_name: str,
    anon_path: Path,
    anon_sha: str,
    uuid_to_member: dict[str, dict[str, Any]],
    *,
    seed: int = 42,
    zero_spin_cond: bool = True,
) -> Path:
    arm_dir = runs_dir / arm_subdir
    arm_dir.mkdir(parents=True, exist_ok=True)
    key_payload = {
        "schema": "blind-quantum-audit-key/v1",
        "split": split_name,
        "anon_file": anon_path.name,
        "anon_sha256": anon_sha,
        "arm": raw_arm,
        "seed": int(seed),
        "uuid_to_member": uuid_to_member,
    }
    key_path = arm_dir / f"anon_mapping_key_{split_name}.json"
    pipe_mod.atomic_write_json(key_path, key_payload)
    pipe_mod.atomic_write_json(
        arm_dir / "summary.json",
        {"arm": raw_arm, "zero_spin_cond": bool(zero_spin_cond), "seed": int(seed)},
    )
    return key_path


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Static safety checks (torch-free + OMP_NUM_THREADS=1 before numeric imports)
# ---------------------------------------------------------------------------


def test_script_is_torch_free_and_sets_omp_first() -> None:
    script_path = REPO_ROOT / "scripts" / "v4_2_blind_v4blind_pipeline.py"
    src = script_path.read_text(encoding="utf-8")
    assert "import torch" not in src and "from torch" not in src

    tree = ast.parse(src, filename=str(script_path))
    first_omp: int | None = None
    first_num: int | None = None
    for node in tree.body:
        if first_omp is None and "OMP_NUM_THREADS" in ast.dump(node):
            first_omp = node.lineno
        if first_num is None:
            if isinstance(node, ast.Import):
                if any(a.name.split(".")[0] in ("numpy", "scipy", "torch", "rxnrlvr") for a in node.names):
                    first_num = node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in ("numpy", "scipy", "torch", "rxnrlvr"):
                    first_num = node.lineno
    assert first_omp is not None and first_num is not None and first_omp < first_num


# ---------------------------------------------------------------------------
# 2. Strict blinding guards
# ---------------------------------------------------------------------------


def test_build_queue_blinding_guards(tmp_path: Path) -> None:
    z, r, ts, _p, b_r, b_p = _make_7atom_radical(1)
    ch_key = hashlib.sha256(b"chan_0").hexdigest()[:24]
    base_cand = _make_v41_anon_candidate(
        reactant_id="rdb7_rad_p_000010_0",
        z=z,
        r_coords=r,
        ts_coords=ts,
        b_r=b_r,
        b_p=b_p,
        channel_key=ch_key,
    )

    # Case 1: forbidden mapping_key file present in anon_dir
    d1 = tmp_path / "case_mapping_key"
    d1.mkdir()
    _write_v41_anon_export(d1, "v4_blind", "a1b2c3d4e5f6", [base_cand])
    (d1 / "anon_mapping_key_v4_blind.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping_key"):
        pipe_mod.build_blind_queue(anon_dir=d1, split_name="v4_blind", out_dir=tmp_path / "out1")

    # Case 2: forbidden arm_mapping file present in anon_dir
    d2 = tmp_path / "case_arm_mapping"
    d2.mkdir()
    _write_v41_anon_export(d2, "v4_blind", "a1b2c3d4e5f6", [base_cand])
    (d2 / "v3_1_arm_mapping_key.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping_key|arm_mapping"):
        pipe_mod.build_blind_queue(anon_dir=d2, split_name="v4_blind", out_dir=tmp_path / "out2")

    # Case 3: forbidden JSON keys (arm, arm_name, label, tag) inside candidate or top-level
    for bad_key in ("arm", "arm_name", "label", "tag"):
        d_bad = tmp_path / f"case_key_{bad_key}"
        d_bad.mkdir()
        c_bad = dict(base_cand)
        c_bad[bad_key] = "opaque_val"
        _write_v41_anon_export(d_bad, "v4_blind", "a1b2c3d4e5f6", [c_bad])
        with pytest.raises(ValueError, match="Blinding violation"):
            pipe_mod.build_blind_queue(anon_dir=d_bad, split_name="v4_blind", out_dir=tmp_path / f"out_{bad_key}")

    # Case 4: arm-labeled filename token rejected
    d4 = tmp_path / "case_bad_token"
    d4.mkdir()
    _write_v41_anon_export(d4, "v4_blind", "H_NFT_D1", [base_cand])
    with pytest.raises(ValueError, match="Blinding violation"):
        pipe_mod.build_blind_queue(anon_dir=d4, split_name="v4_blind", out_dir=tmp_path / "out4")

    # Case 5: arm/method string value leaked inside JSON field
    d5 = tmp_path / "case_bad_value"
    d5.mkdir()
    c_val = dict(base_cand)
    c_val["channel_display"] = "Classical_SE_GAD_channel"
    _write_v41_anon_export(d5, "v4_blind", "a1b2c3d4e5f6", [c_val])
    with pytest.raises(ValueError, match="Blinding violation"):
        pipe_mod.build_blind_queue(anon_dir=d5, split_name="v4_blind", out_dir=tmp_path / "out5")


# ---------------------------------------------------------------------------
# 3. Heavy-atom TS RMSD deduplication, representative choice, and determinism
# ---------------------------------------------------------------------------


def test_build_queue_heavy_atom_dedup_and_determinism(tmp_path: Path) -> None:
    z, r, ts, _p, b_r, b_p = _make_7atom_radical(7)
    ch_a = hashlib.sha256(b"chan_a").hexdigest()[:24]
    ch_b = hashlib.sha256(b"chan_b").hexdigest()[:24]

    # Rotated + translated + H-perturbed copy: heavy-atom RMSD = 0.015 Å <= 0.05 Å,
    # even though H atoms move by 0.30 Å (all-atom RMSD > 0.15 Å).
    ts_rot_h = ts.copy()
    ts_rot_h[0] += np.array([0.02, 0.0, 0.0])  # tiny heavy-atom shift
    ts_rot_h[3:] += np.array([0.0, 0.30, 0.0])  # large H shift
    ts_rot_h = (ts_rot_h @ _rot_z(0.85).T) + np.array([2.5, -1.2, 0.7])
    heavy_rmsd = pipe_mod.aligned_heavy_atom_ts_rmsd(z, ts, ts_rot_h)
    assert heavy_rmsd <= 0.05

    # Distinct conformer of same channel: heavy-atom shift > 0.20 Å
    ts_far = ts.copy()
    ts_far[2] += np.array([0.0, 0.45, 0.35])
    assert pipe_mod.aligned_heavy_atom_ts_rmsd(z, ts, ts_far) > 0.05

    c_tok1 = _make_v41_anon_candidate(
        reactant_id="rdb7_rad_p_000010_0",
        z=z,
        r_coords=r,
        ts_coords=ts,
        b_r=b_r,
        b_p=b_p,
        channel_key=ch_a,
        barrier_fwd=24.0,
        grad_rms=0.0020,
        grad_max=0.0040,
    )
    # Better grad_rms -> MUST be chosen as representative of the merged cluster!
    c_tok2_dup = _make_v41_anon_candidate(
        reactant_id="rdb7_rad_p_000010_0",
        z=z,
        r_coords=r,
        ts_coords=ts_rot_h,
        b_r=b_r,
        b_p=b_p,
        channel_key=ch_a,
        barrier_fwd=25.5,
        grad_rms=0.0007,
        grad_max=0.0015,
    )
    c_tok2_far = _make_v41_anon_candidate(
        reactant_id="rdb7_rad_p_000010_0",
        z=z,
        r_coords=r,
        ts_coords=ts_far,
        b_r=b_r,
        b_p=b_p,
        channel_key=ch_a,
        barrier_fwd=31.0,
        grad_rms=0.0011,
        grad_max=0.0022,
    )
    c_tok1_chb = _make_v41_anon_candidate(
        reactant_id="rdb7_rad_p_000010_0",
        z=z,
        r_coords=r,
        ts_coords=ts,
        b_r=b_r,
        b_p=b_p,
        channel_key=ch_b,
        barrier_fwd=19.0,
        grad_rms=0.0014,
        grad_max=0.0028,
    )

    dir_a = tmp_path / "anon_a"
    dir_a.mkdir()
    _write_v41_anon_export(dir_a, "v4_blind", "11111111aaaa", [c_tok1, c_tok1_chb])
    _write_v41_anon_export(dir_a, "v4_blind", "22222222bbbb", [c_tok2_dup, c_tok2_far])

    out_a = tmp_path / "out_a"
    res_a = pipe_mod.build_blind_queue(
        anon_dir=dir_a,
        split_name="v4_blind",
        out_dir=out_a,
        dedup_rmsd_tol=0.05,
        prefix_freeze=False,
        dedup_scope="cross_token",
    )
    assert res_a["n_raw_candidates"] == 4
    assert res_a["n_dedup_candidates"] == 3
    assert res_a["n_queue_candidates"] == 3

    q_a = json.loads(Path(res_a["queue_path"]).read_text(encoding="utf-8"))
    m_a = json.loads(Path(res_a["membership_path"]).read_text(encoding="utf-8"))
    # Representative of merged ch_a cluster must be c_tok2_dup (grad_rms=0.0007, barrier=25.5)
    ch_a_cands = [c for c in q_a["candidates"] if c["canonical_channel_key"] == ch_a]
    assert len(ch_a_cands) == 2
    assert any(abs(c["gfn2_grad_rms_eh_bohr"] - 0.0007) < 1e-12 and abs(c["gfn2_barrier_fwd_kcal"] - 25.5) < 1e-12 for c in ch_a_cands)

    # Both tokens point to the same merged candidate_uuid
    merged_uuid = [c["candidate_uuid"] for c in ch_a_cands if abs(c["gfn2_grad_rms_eh_bohr"] - 0.0007) < 1e-12][0]
    u_tok1 = {e["candidate_uuid"] for e in m_a["token_to_members"]["11111111aaaa"]}
    u_tok2 = {e["candidate_uuid"] for e in m_a["token_to_members"]["22222222bbbb"]}
    assert merged_uuid in u_tok1 and merged_uuid in u_tok2

    # Order-invariance: swap token names & reverse candidate order -> exact same queue JSON!
    dir_b = tmp_path / "anon_b"
    dir_b.mkdir()
    _write_v41_anon_export(dir_b, "v4_blind", "99999999ffff", [c_tok2_far, c_tok2_dup])
    _write_v41_anon_export(dir_b, "v4_blind", "88888888eeee", [c_tok1_chb, c_tok1])
    out_b = tmp_path / "out_b"
    res_b = pipe_mod.build_blind_queue(
        anon_dir=dir_b,
        split_name="v4_blind",
        out_dir=out_b,
        dedup_rmsd_tol=0.05,
        prefix_freeze=False,
        dedup_scope="cross_token",
    )
    assert res_a["queue_sha256"] == res_b["queue_sha256"]


# ---------------------------------------------------------------------------
# 4. Zero-K=1-bias ordering & v3_2_blind_dft_audit.py loader compatibility
# ---------------------------------------------------------------------------


def test_zero_k1_bias_ordering_and_audit_loader_compat(tmp_path: Path) -> None:
    z, r, ts, _p, b_r, b_p = _make_7atom_radical(13)
    anon_dir = tmp_path / "anon"
    anon_dir.mkdir()

    # 5 distinct channels with varying K=1..4, barrier (<=40 vs >40), and stationary_ok
    specs = [
        ("c_k1_high_nonstat", 0, 55.0, 0.0050, 0.0090),
        ("c_k1_high_stat",    0, 41.5, 0.0005, 0.0010),
        ("c_k2_low_nonstat",  1, 36.0, 0.0040, 0.0080),
        ("c_k3_low_stat",     2, 39.9, 0.0015, 0.0030),
        ("c_k4_low_stat",     3, 18.0, 0.0010, 0.0020),
    ]
    cands_t1: list[dict[str, Any]] = []
    cands_t2: list[dict[str, Any]] = []
    for idx, (name, k0, bar, grms, gmax) in enumerate(specs):
        ck = hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]
        ts_i = ts.copy()
        ts_i[2, 0] += 0.15 * (idx + 1)
        c = _make_v41_anon_candidate(
            reactant_id="rdb7_rad_p_000026_0",
            z=z,
            r_coords=r,
            ts_coords=ts_i,
            b_r=b_r,
            b_p=b_p,
            channel_key=ck,
            barrier_fwd=bar,
            grad_rms=grms,
            grad_max=gmax,
        )
        c["k_idx"] = k0  # optional input k_idx must NOT bias queue ordering or leak into queue JSON!
        (cands_t1 if idx % 2 == 0 else cands_t2).append(c)

    _write_v41_anon_export(anon_dir, "v4_blind", "aaaa1111bbbb", cands_t1)
    _write_v41_anon_export(anon_dir, "v4_blind", "cccc2222dddd", cands_t2)

    out_full = tmp_path / "out_full"
    res_full = pipe_mod.build_blind_queue(
        anon_dir=anon_dir,
        split_name="v4_blind",
        out_dir=out_full,
        low_barrier_max_kcal=40.0,
        max_queue=64,
    )
    q_path = Path(res_full["queue_path"])
    assert q_path.name == "v4_1_v4blind_dft_queue_anon.json"
    assert Path(res_full["membership_path"]).name == "v4_1_v4blind_queue_membership_opaque.json"
    assert pipe_mod.read_sha256_sidecar(Path(res_full["queue_sha256_path"])) == res_full["queue_sha256"]

    # 100% live compatibility with scripts/v3_2_blind_dft_audit.py loader!
    q_data, validated, loaded_sha = audit_mod.load_and_validate_blind_queue(q_path)
    assert loaded_sha == res_full["queue_sha256"]
    assert q_data["n_candidates"] == 5

    # Exact ordering: ALL <= 40.0 (K=4 stat 18.0, K=3 stat 39.9, K=2 nonstat 36.0)
    # strictly BEFORE ANY > 40.0 (K=1 stat 41.5, K=1 nonstat 55.0)!
    bars_ordered = [c["gfn2_barrier_fwd_kcal"] for c in validated]
    stats_ordered = [c["stationary_ok"] for c in validated]
    assert bars_ordered == [18.0, 39.9, 36.0, 41.5, 55.0]
    assert stats_ordered == [True, True, False, True, False]
    # Zero k_idx / k_index / k_min_first_seen leaked into queue candidates!
    for c in validated:
        assert "k_idx" not in c and "k_index" not in c and "k_min_first_seen" not in c

    # Even if v3_2_blind_dft_audit runs with --no-priority-order OR default --priority-order,
    # zero K=1 bias holds (all <= 40.0 precede all > 40.0)!
    ord_no_prio = audit_mod.order_candidates(validated, priority_order=False)
    assert [c["gfn2_barrier_fwd_kcal"] for c in ord_no_prio] == [18.0, 39.9, 36.0, 41.5, 55.0]
    ord_prio = audit_mod.order_candidates(validated, priority_order=True)
    assert [c["gfn2_barrier_fwd_kcal"] for c in ord_prio] == [18.0, 36.0, 39.9, 41.5, 55.0]

    # Truncation --max-queue 3 keeps ONLY the 3 <= 40.0 candidates (K=2..4) and tracks 2 unaudited in membership
    out_cap = tmp_path / "out_cap"
    res_cap = pipe_mod.build_blind_queue(
        anon_dir=anon_dir,
        split_name="v4_blind",
        out_dir=out_cap,
        low_barrier_max_kcal=40.0,
        max_queue=3,
    )
    q_cap = json.loads(Path(res_cap["queue_path"]).read_text(encoding="utf-8"))
    m_cap = json.loads(Path(res_cap["membership_path"]).read_text(encoding="utf-8"))
    assert [c["gfn2_barrier_fwd_kcal"] for c in q_cap["candidates"]] == [18.0, 39.9, 36.0]
    all_mems = [m for lst in m_cap["token_to_members"].values() for m in lst]
    assert len(all_mems) == 5
    assert sum(1 for m in all_mems if m["in_dft_queue"]) == 3
    assert sum(1 for m in all_mems if not m["in_dft_queue"]) == 2


# ---------------------------------------------------------------------------
# 5. End-to-end synthetic build-queue -> fail-closed SHA-256 -> decode + paired stats
# ---------------------------------------------------------------------------


def _make_split_npz(npz_path: Path, n_parents: int = 8) -> tuple[list[str], dict[str, tuple[Any, ...]]]:
    records: list[ReactionRecord] = []
    geoms: dict[str, tuple[Any, ...]] = {}
    parent_ids: list[str] = []
    for i in range(n_parents):
        rid = f"rdb7_rad_p_{i:06d}_0"
        z, r, ts, p, b_r, b_p = _make_7atom_radical(100 + i)
        rec = ReactionRecord(
            reaction_id=rid,
            dataset="rdb7_rad_v4_test",
            atomic_numbers=z,
            r_coords_ang=r,
            charge=0.0,
            uhf=1,
            b_r=b_r.astype(np.float32),
            formula="C2H4O",
            mechanism_class="radical_unimol",
            reaction_family=f"fam_{i}",
        )
        rec.strip_targets_for_single_ended()
        records.append(rec)
        parent_ids.append(rid)
        geoms[rid] = (z, r, ts, p, b_r, b_p)
    save_records_npz(records, npz_path, single_ended_only=True)
    return parent_ids, geoms


def _make_verdict(
    cand: dict[str, Any],
    *,
    passed_full: bool,
    rerouted_certified: bool = False,
    budget_exhausted: bool = False,
    failure_reason: str | None = None,
    dft_barrier_fwd: float | None = None,
    dft_channel_key: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate_uuid": cand["candidate_uuid"],
        "reactant_id": cand["reactant_id"],
        "passed_full_certification": bool(passed_full),
        "rerouted_certified": bool(rerouted_certified),
        "budget_exhausted": bool(budget_exhausted),
        "failure_reason": (
            None
            if passed_full
            else (failure_reason or ("budget_exhausted" if budget_exhausted else ("product_mismatch" if rerouted_certified else "optts_non_converged")))
        ),
        "dft_channel_key": dft_channel_key if (passed_full or rerouted_certified) else None,
        "dft_channel_display": "WL3:dft_cert" if (passed_full or rerouted_certified) else None,
        "dft_barrier_fwd_kcal": dft_barrier_fwd,
        "dft_barrier_rev_kcal": (dft_barrier_fwd + 8.0) if dft_barrier_fwd is not None else None,
        "dft_reaction_energy_kcal": -8.0 if dft_barrier_fwd is not None else None,
        "ts_nu1_cm1": -650.0 if (passed_full or rerouted_certified) else -20.0,
        "dft_calls_uncached": 0 if budget_exhausted else 35,
        "gpu_sec": 0.0 if budget_exhausted else 12.5,
        "engine_track": "gpu4pyscf",
        "finished_utc": "2026-12-19T12:00:00Z",
    }


def test_end_to_end_build_queue_and_decode_exact_stats_and_fail_closed_lock(tmp_path: Path) -> None:
    split_npz = tmp_path / "v4_radical_blind_test.npz"
    parent_ids, geoms = _make_split_npz(split_npz, n_parents=8)

    anon_dir = tmp_path / "v4_1_anon_export"
    runs_dir = tmp_path / "v4_1_runs"
    queue_dir = tmp_path / "queue_out"
    anon_dir.mkdir()
    runs_dir.mkdir()

    def _chan(name: str) -> str:
        return hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]

    # Track per-arm candidates and mapping-key entries (matching exact v4_1_train_and_eval.py format)
    # 3 arms: A_kekule_zs, Classical_SE_GAD, H_NFT_D1_spin
    arm_cands: dict[str, list[dict[str, Any]]] = {
        "A_kekule_zs": [],
        "Classical_SE_GAD": [],
        "H_NFT_D1_spin": [],
    }
    arm_u2m: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in arm_cands}

    def _add(
        arm_tag: str,
        raw_arm: str,
        p_idx: int,
        k_index: int,
        chan_name: str,
        *,
        gfn2_bar: float,
        grms: float = 0.0010,
        ts_offset: float = 0.0,
    ) -> str:
        rid = parent_ids[p_idx]
        z, r, ts, _p, b_r, b_p = geoms[rid]
        ts_use = ts.copy()
        if ts_offset != 0.0:
            ts_use[2, 0] += ts_offset
        ck = _chan(f"{rid}:{chan_name}")
        c = _make_v41_anon_candidate(
            reactant_id=rid,
            z=z,
            r_coords=r,
            ts_coords=ts_use,
            b_r=b_r,
            b_p=b_p,
            channel_key=ck,
            barrier_fwd=gfn2_bar,
            grad_rms=grms,
            grad_max=grms * 2.0,
            k_idx=int(k_index),
        )
        arm_cands[arm_tag].append(c)
        arm_u2m[arm_tag][c["candidate_uuid"]] = {
            "arm": raw_arm,
            "seed": 42,
            "reactant_id": rid,
            "canonical_channel_key": ck,
            "k_index": int(k_index),
            "parent_rank": 0,
        }
        return ck

    # Parent 0: Shared channel ch0 found at K=1 by BOTH A_kekule_zs and H_NFT_D1_spin (will dedup!)
    ck_p0_ch0 = _add("A_kekule_zs", "A", 0, 0, "ch0", gfn2_bar=34.0, grms=0.0014)
    _add("H_NFT_D1_spin", "H_NFT_D1", 0, 0, "ch0", gfn2_bar=34.0, grms=0.0009)
    # Parent 0: Second distinct channel ch1 found ONLY by H_NFT_D1_spin at K=3 (gives ge2!)
    ck_p0_ch1 = _add("H_NFT_D1_spin", "H_NFT_D1", 0, 2, "ch1", gfn2_bar=21.0, ts_offset=0.35)

    # Parent 1: A_kekule_zs has rerouted_certified (product_mismatch) at K=1; H_NFT_D1_spin passes strict at K=2 (<=30)
    ck_p1_rr = _add("A_kekule_zs", "A", 1, 0, "ch_rr", gfn2_bar=26.0)
    ck_p1_ok = _add("H_NFT_D1_spin", "H_NFT_D1", 1, 1, "ch_ok", gfn2_bar=24.0, ts_offset=0.25)

    # Parent 2: A_kekule_zs hits budget_exhausted at K=2; H_NFT_D1_spin passes strict at K=4 (<=30)
    ck_p2_bud = _add("A_kekule_zs", "A", 2, 1, "ch_bud", gfn2_bar=38.0)
    ck_p2_ok = _add("H_NFT_D1_spin", "H_NFT_D1", 2, 3, "ch_ok", gfn2_bar=22.0, ts_offset=0.30)

    # Parent 3: Classical_SE_GAD passes strict (barrier=48.0 > 40) at K=1; H_NFT_D1_spin passes strict (<=40, >30) at K=1
    ck_p3_sg = _add("Classical_SE_GAD", "Classical_SE_GAD", 3, 0, "ch_sg", gfn2_bar=46.0)
    ck_p3_ok = _add("H_NFT_D1_spin", "H_NFT_D1", 3, 0, "ch_ok", gfn2_bar=33.0, ts_offset=0.30)

    # Parent 4: Classical_SE_GAD fails optts_non_converged at K=2; H_NFT_D1_spin passes strict (<=30) at K=2
    ck_p4_fail = _add("Classical_SE_GAD", "Classical_SE_GAD", 4, 1, "ch_fail", gfn2_bar=29.0)
    ck_p4_ok = _add("H_NFT_D1_spin", "H_NFT_D1", 4, 1, "ch_ok", gfn2_bar=19.0, ts_offset=0.30)

    # Parent 5: H_NFT_D1_spin passes strict (<=30) at K=3; A_kekule_zs has high-barrier candidate truncated by --max-queue!
    ck_p5_ok = _add("H_NFT_D1_spin", "H_NFT_D1", 5, 2, "ch_ok", gfn2_bar=27.0)
    _add("A_kekule_zs", "A", 5, 0, "ch_trunc", gfn2_bar=72.0, grms=0.0045, ts_offset=0.40)

    # Parents 6 & 7: No arm finds a candidate -> stay 0/1 in all 8-parent denominators & breakdown!

    tokens = {
        "A_kekule_zs": ("10aa20bb30cc", "A", True),
        "Classical_SE_GAD": ("40dd50ee60ff", "Classical_SE_GAD", False),
        "H_NFT_D1_spin": ("70aa80bb90cc", "H_NFT_D1", False),
    }
    for arm_tag, (tok, raw_arm, zsc) in tokens.items():
        ap, asha = _write_v41_anon_export(anon_dir, "v4_blind", tok, arm_cands[arm_tag])
        _write_v41_mapping_key(
            runs_dir, arm_tag, raw_arm, "v4_blind", ap, asha, arm_u2m[arm_tag], zero_spin_cond=zsc
        )

    # Total raw = 13; under default per_token prefix_freeze, A & H stay isolated on p0 ch0 -> dedup = 13.
    # Set --max-queue 12 so the 72.0 kcal candidate is truncated (unaudited=1)!
    rc_build = pipe_mod.run_cli(
        [
            "build-queue",
            "--anon-dir",
            str(anon_dir),
            "--split",
            "v4_blind",
            "--out-dir",
            str(queue_dir),
            "--dedup-rmsd-tol",
            "0.05",
            "--low-barrier-max-kcal",
            "40.0",
            "--max-queue",
            "12",
        ]
    )
    assert rc_build == 0

    queue_path = queue_dir / "v4_1_v4blind_dft_queue_anon.json"
    membership_path = queue_dir / "v4_1_v4blind_queue_membership_opaque.json"
    q_data, q_cands, q_sha = audit_mod.load_and_validate_blind_queue(queue_path)
    assert len(q_cands) == 12
    assert q_data["n_raw_candidates_total"] == 13
    assert q_data["n_dedup_candidates_total"] == 13
    assert q_data["dedup_scope_effective"] == "per_token"

    # Verify the truncated candidate was the 72.0 kcal/mol one
    assert all(c["gfn2_barrier_fwd_kcal"] < 70.0 for c in q_cands)

    # Construct blinded DFT verdicts matching v3_2_blind_dft_audit.py schema
    verdicts: list[dict[str, Any]] = []
    for c in q_cands:
        ck = c["canonical_channel_key"]
        if ck == ck_p0_ch0:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=35.0, dft_channel_key=ck))
        elif ck == ck_p0_ch1:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=22.0, dft_channel_key=ck))
        elif ck == ck_p1_rr:
            verdicts.append(
                _make_verdict(
                    c,
                    passed_full=False,
                    rerouted_certified=True,
                    failure_reason="product_mismatch",
                    dft_barrier_fwd=25.0,
                    dft_channel_key=_chan("p1_rerouted_alt"),
                )
            )
        elif ck == ck_p1_ok:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=24.0, dft_channel_key=ck))
        elif ck == ck_p2_bud:
            verdicts.append(_make_verdict(c, passed_full=False, budget_exhausted=True, failure_reason="budget_exhausted"))
        elif ck == ck_p2_ok:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=23.0, dft_channel_key=ck))
        elif ck == ck_p3_sg:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=48.0, dft_channel_key=ck))
        elif ck == ck_p3_ok:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=34.0, dft_channel_key=ck))
        elif ck == ck_p4_fail:
            verdicts.append(_make_verdict(c, passed_full=False, failure_reason="optts_non_converged"))
        elif ck == ck_p4_ok:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=18.0, dft_channel_key=ck))
        elif ck == ck_p5_ok:
            verdicts.append(_make_verdict(c, passed_full=True, dft_barrier_fwd=28.0, dft_channel_key=ck))
        else:
            raise AssertionError(f"Unexpected candidate channel {ck}")

    verdicts_path = tmp_path / "v4_2_anon_verdicts_gpu4pyscf.json"
    verdicts_payload = {
        "schema": audit_mod.ANON_VERDICTS_SCHEMA,
        "track": "gpu4pyscf",
        "method": "wb97x/def2-svp",
        "basis": "def2-svp",
        "hessian_method": "analytic",
        "queue_sha256": q_sha,
        "cross_fallback_allowed": False,
        "dry_run": False,
        "budget_exhausted": True,
        "n_verdicts": len(verdicts),
        "accounting": {"total_calls": 315, "total_gpu_sec": 112.5},
        "finished_utc": "2026-12-19T12:30:00Z",
        "verdicts": verdicts,
    }
    verdicts_sha = pipe_mod.atomic_write_json(verdicts_path, verdicts_payload)
    verdicts_sha_path = pipe_mod.write_sha256_sidecar(verdicts_path, verdicts_sha)

    # ------------------------------------------------------------------
    # FAIL-CLOSED CHECK: Mismatched SHA-256 MUST fail BEFORE opening any mapping key!
    # ------------------------------------------------------------------
    trap_runs_dir = tmp_path / "trap_runs"
    (trap_runs_dir / "A_kekule_zs").mkdir(parents=True)
    (trap_runs_dir / "A_kekule_zs" / "anon_mapping_key_v4_blind.json").write_text("{CORRUPT JSON", encoding="utf-8")

    bad_sha = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 lock verification FAILED"):
        pipe_mod.decode_blind_verdicts(
            verdicts_json=verdicts_path,
            verdicts_sha256=bad_sha,
            membership_json=membership_path,
            runs_dir=trap_runs_dir,
            split_npz=split_npz,
            low_barrier_max_kcal=40.0,
            baseline_arm="A_kekule_zs",
            out_json=tmp_path / "should_not_exist.json",
        )
    assert not (tmp_path / "should_not_exist.json").exists()

    # Also test mismatched sidecar file passed to --verdicts-sha256
    bad_sidecar = tmp_path / "bad.sha256"
    bad_sidecar.write_text(f"{bad_sha}  {verdicts_path.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 lock verification FAILED"):
        pipe_mod.decode_blind_verdicts(
            verdicts_json=verdicts_path,
            verdicts_sha256=str(bad_sidecar),
            membership_json=membership_path,
            runs_dir=trap_runs_dir,
            split_npz=split_npz,
            low_barrier_max_kcal=40.0,
            baseline_arm="A_kekule_zs",
            out_json=tmp_path / "should_not_exist2.json",
        )

    # ------------------------------------------------------------------
    # VALID DECODE (via literal hex SHA-256 AND via .sha256 sidecar path)
    # ------------------------------------------------------------------
    out_decode_hex = tmp_path / "decoded_hex.json"
    rc_dec1 = pipe_mod.run_cli(
        [
            "decode",
            "--verdicts-json",
            str(verdicts_path),
            "--verdicts-sha256",
            verdicts_sha,
            "--membership-json",
            str(membership_path),
            "--runs-dir",
            str(runs_dir),
            "--split-npz",
            str(split_npz),
            "--low-barrier-max-kcal",
            "40.0",
            "--baseline-arm",
            "A_kekule_zs",
            "--out-json",
            str(out_decode_hex),
        ]
    )
    assert rc_dec1 == 0
    assert pipe_mod.read_sha256_sidecar(Path(f"{out_decode_hex}.sha256")) == pipe_mod.file_sha256(out_decode_hex)

    out_decode_sc = tmp_path / "decoded_sidecar.json"
    rc_dec2 = pipe_mod.run_cli(
        [
            "decode",
            "--verdicts-json",
            str(verdicts_path),
            "--verdicts-sha256",
            str(verdicts_sha_path),
            "--membership-json",
            str(membership_path),
            "--runs-dir",
            str(runs_dir),
            "--split-npz",
            str(split_npz),
            "--low-barrier-max-kcal",
            "40.0",
            "--baseline-arm",
            "A_kekule_zs",
            "--out-json",
            str(out_decode_sc),
        ]
    )
    assert rc_dec2 == 0

    rep = json.loads(out_decode_hex.read_text(encoding="utf-8"))
    assert rep["sha256_lock"]["verified_before_opening_mapping_keys"] is True
    assert rep["bootstrap_resamples"] == 10_000
    assert rep["bootstrap_seed"] == 2026
    assert rep["parent_universe"]["n_parents"] == 8
    assert rep["k_values"] == [1, 2, 3, 4]

    # Exact A_kekule_zs metrics at K=4
    a_k4 = rep["arms"]["A_kekule_zs"]["metrics_by_k"]["K=4"]
    assert a_k4["audited"] == 2  # p0_ch0 (pass) + p1_rr (rerouted fail)
    assert a_k4["passed"] == 1
    assert a_k4["passed_full_certification"] == 1
    assert a_k4["rerouted_certified"] == 1
    assert a_k4["failed"] == 1
    assert a_k4["failed_non_rerouted"] == 0
    assert a_k4["budget_exhausted"] == 1  # p2_bud
    assert a_k4["unaudited"] == 1         # p5_trunc (truncated by --max-queue 10)
    assert a_k4["ge1_count"] == 1 and a_k4["ge1"] == pytest.approx(1 / 8)
    assert a_k4["ge2_count"] == 0
    assert a_k4["uniq_channels"] == 1
    assert a_k4["low_barrier_40_ge1_count"] == 1 and a_k4["low_barrier_40_ge1"] == pytest.approx(1 / 8)
    assert a_k4["low_barrier_30_ge1_count"] == 0
    assert a_k4["med_dft_barrier_fwd"] == pytest.approx(35.0)
    assert a_k4["failure_reason_counts"] == {
        "budget_exhausted": 1,
        "product_mismatch": 1,
        "unaudited": 1,
    }
    # Rerouted kept cleanly separate from strict passed_full_certification!
    assert a_k4["including_rerouted"]["ge1_count"] == 2
    assert a_k4["including_rerouted"]["low_barrier_40_ge1_count"] == 2
    assert a_k4["including_rerouted"]["low_barrier_30_ge1_count"] == 1

    # Exact Classical_SE_GAD metrics at K=4
    sg_k4 = rep["arms"]["Classical_SE_GAD"]["metrics_by_k"]["K=4"]
    assert sg_k4["audited"] == 2
    assert sg_k4["passed"] == 1
    assert sg_k4["failed"] == 1
    assert sg_k4["rerouted_certified"] == 0
    assert sg_k4["budget_exhausted"] == 0
    assert sg_k4["unaudited"] == 0
    assert sg_k4["ge1_count"] == 1
    assert sg_k4["low_barrier_40_ge1_count"] == 0  # barrier=48.0 > 40.0!
    assert sg_k4["low_barrier_30_ge1_count"] == 0
    assert sg_k4["med_dft_barrier_fwd"] == pytest.approx(48.0)
    assert sg_k4["failure_reason_counts"] == {"optts_non_converged": 1}

    # Exact H_NFT_D1_spin progression across K=1..4
    h_mk = rep["arms"]["H_NFT_D1_spin"]["metrics_by_k"]
    assert h_mk["K=1"]["ge1_count"] == 2 and h_mk["K=1"]["uniq_channels"] == 2  # p0(ch0), p3
    assert h_mk["K=2"]["ge1_count"] == 4 and h_mk["K=2"]["uniq_channels"] == 4  # + p1, p4
    assert h_mk["K=3"]["ge1_count"] == 5 and h_mk["K=3"]["ge2_count"] == 1 and h_mk["K=3"]["uniq_channels"] == 6  # + p0(ch1), p5
    h_k4 = h_mk["K=4"]
    assert h_k4["audited"] == 7 and h_k4["passed"] == 7 and h_k4["failed"] == 0
    assert h_k4["ge1_count"] == 6 and h_k4["ge1"] == pytest.approx(6 / 8)
    assert h_k4["ge2_count"] == 1 and h_k4["ge2"] == pytest.approx(1 / 8)
    assert h_k4["uniq_channels"] == 7
    assert h_k4["low_barrier_40_ge1_count"] == 6 and h_k4["low_barrier_40_ge1"] == pytest.approx(6 / 8)
    assert h_k4["low_barrier_30_ge1_count"] == 5 and h_k4["low_barrier_30_ge1"] == pytest.approx(5 / 8)
    # Per-parent min barriers for H_NFT_D1_spin: [22.0, 24.0, 23.0, 34.0, 18.0, 28.0] -> median(18,22,23,24,28,34) = 23.5
    assert h_k4["med_dft_barrier_fwd"] == pytest.approx(23.5)

    # Exact paired statistics at K=4 vs A_kekule_zs and vs Classical_SE_GAD
    p_k4 = rep["paired_comparisons"]["K=4"]
    h_vs_a = p_k4["vs_baseline"]["H_NFT_D1_spin"]
    exp_mcn_a_ge1 = exact_mcnemar_pvalue(
        [True, False, False, False, False, False, False, False],
        [True, True, True, True, True, True, False, False],
    )
    assert h_vs_a["ge1"]["delta"] == pytest.approx(5 / 8)
    assert h_vs_a["ge1"]["mcnemar"]["p_value"] == pytest.approx(exp_mcn_a_ge1["p_value"])
    assert h_vs_a["ge1"]["ci95"][0] > 0.0
    assert h_vs_a["low_barrier_40_ge1"]["delta"] == pytest.approx(5 / 8)
    assert h_vs_a["low_barrier_40_ge1"]["mcnemar"]["p_value"] == pytest.approx(exp_mcn_a_ge1["p_value"])

    exp_wil_a_ch = paired_wilcoxon_pvalue([1, 0, 0, 0, 0, 0, 0, 0], [2, 1, 1, 1, 1, 1, 0, 0])
    assert h_vs_a["uniq_channels"]["delta"] == pytest.approx(6 / 8)
    assert h_vs_a["uniq_channels"]["wilcoxon"]["p_value"] == pytest.approx(exp_wil_a_ch["p_value"])

    h_vs_sg = p_k4["vs_classical_se_gad"]["H_NFT_D1_spin"]
    exp_mcn_sg_lb40 = exact_mcnemar_pvalue(
        [False, False, False, False, False, False, False, False],
        [True, True, True, True, True, True, False, False],
    )
    assert h_vs_sg["low_barrier_40_ge1"]["delta"] == pytest.approx(6 / 8)
    assert h_vs_sg["low_barrier_40_ge1"]["mcnemar"]["p_value"] == pytest.approx(exp_mcn_sg_lb40["p_value"])
    assert h_vs_sg["low_barrier_40_ge1"]["mcnemar_p_lt_005"] is True

    # Per-parent breakdown: all 8 parents present, zero cross-parent conflation
    ppb = rep["per_parent_breakdown"]
    assert len(ppb) == 8
    assert [row["reactant_id"] for row in ppb] == parent_ids
    # Parent 0: 2 distinct strict channels in union; A found 1 (ch0), H found 2 (ch0, ch1)
    assert ppb[0]["n_distinct_dft_channels_union_strict"] == 2
    assert ppb[0]["by_arm"]["A_kekule_zs"]["n_unique_channels"] == 1
    assert ppb[0]["by_arm"]["H_NFT_D1_spin"]["n_unique_channels"] == 2
    assert ppb[0]["by_arm"]["Classical_SE_GAD"]["n_unique_channels"] == 0
    # Parent 1: A has 0 strict channels and 1 rerouted channel; H has 1 strict channel
    assert ppb[1]["by_arm"]["A_kekule_zs"]["n_unique_channels"] == 0
    assert len(ppb[1]["by_arm"]["A_kekule_zs"]["rerouted_channels"]) == 1
    assert ppb[1]["by_arm"]["H_NFT_D1_spin"]["n_unique_channels"] == 1
    # Parents 6 & 7: 0 channels across all arms
    assert ppb[6]["n_distinct_dft_channels_union_strict"] == 0
    assert ppb[7]["n_distinct_dft_channels_union_strict"] == 0


def test_real_channel_key_cross_split_isolation_empty_arm_and_intra_arm_dup(tmp_path: Path) -> None:
    """Verify real canonical_channel_key ('chan_...'), cross-split isolation, 0-candidate arm, and intra-arm K dedup."""
    split_npz = tmp_path / "v4_blind_small.npz"
    parent_ids, geoms = _make_split_npz(split_npz, n_parents=3)
    rid0 = parent_ids[0]
    z, r, ts, p, b_r, b_p = geoms[rid0]
    real_ck, real_disp = canonical_channel_key(
        z, covalent_adjacency(z, r), covalent_adjacency(z, p), charge=0.0, uhf=1
    )
    assert real_ck.startswith("chan_")

    anon_dir = tmp_path / "anon"
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "queue"
    anon_dir.mkdir()
    runs_dir.mkdir()

    # Same arm finds identical TS at k_index=0 AND k_index=2 -> intra-arm dedup must preserve both k occurrences!
    c_k0 = _make_v41_anon_candidate(
        reactant_id=rid0,
        z=z,
        r_coords=r,
        ts_coords=ts,
        b_r=b_r,
        b_p=b_p,
        channel_key=real_ck,
        channel_display=real_disp,
        barrier_fwd=20.0,
        grad_rms=0.0010,
        k_idx=0,
    )
    c_k2 = _make_v41_anon_candidate(
        reactant_id=rid0,
        z=z,
        r_coords=r,
        ts_coords=ts + 1e-4,
        b_r=b_r,
        b_p=b_p,
        channel_key=real_ck,
        channel_display=real_disp,
        barrier_fwd=20.1,
        grad_rms=0.0015,
        k_idx=2,
    )

    ap_h, sha_h = _write_v41_anon_export(anon_dir, "v4_blind", "abc012345678", [c_k0, c_k2])
    ap_a, sha_a = _write_v41_anon_export(anon_dir, "v4_blind", "def012345678", [])  # 0-candidate arm!
    # Unrelated split in same --anon-dir MUST be ignored cleanly
    _write_v41_anon_export(anon_dir, "world_c", "999012345678", [c_k0])

    _write_v41_mapping_key(
        runs_dir,
        "H_NFT_D1",
        "H_NFT_D1",
        "v4_blind",
        ap_h,
        sha_h,
        {
            c_k0["candidate_uuid"]: {
                "arm": "H_NFT_D1",
                "seed": 42,
                "reactant_id": rid0,
                "canonical_channel_key": real_ck,
                "k_index": 0,
                "parent_rank": 0,
            },
            c_k2["candidate_uuid"]: {
                "arm": "H_NFT_D1",
                "seed": 42,
                "reactant_id": rid0,
                "canonical_channel_key": real_ck,
                "k_index": 2,
                "parent_rank": 1,
            },
        },
    )
    _write_v41_mapping_key(runs_dir, "A_kekule_zs", "A", "v4_blind", ap_a, sha_a, {})

    res = pipe_mod.build_blind_queue(anon_dir=anon_dir, split_name="v4_blind", out_dir=out_dir)
    assert res["n_tokens"] == 2
    assert res["n_raw_candidates"] == 2
    assert res["n_dedup_candidates"] == 1

    q_path = Path(res["queue_path"])
    _, q_cands, q_sha = audit_mod.load_and_validate_blind_queue(q_path)
    assert len(q_cands) == 1

    verdicts_path = tmp_path / "verdicts.json"
    v_sha = pipe_mod.atomic_write_json(
        verdicts_path,
        {
            "schema": audit_mod.ANON_VERDICTS_SCHEMA,
            "track": "gpu4pyscf",
            "method": "wb97x/def2-svp",
            "basis": "def2-svp",
            "hessian_method": "analytic",
            "queue_sha256": q_sha,
            "cross_fallback_allowed": False,
            "dry_run": False,
            "budget_exhausted": False,
            "n_verdicts": 1,
            "verdicts": [
                _make_verdict(q_cands[0], passed_full=True, dft_barrier_fwd=21.5, dft_channel_key=real_ck)
            ],
        },
    )
    rep = pipe_mod.decode_blind_verdicts(
        verdicts_json=verdicts_path,
        verdicts_sha256=v_sha,
        membership_json=Path(res["membership_path"]),
        runs_dir=runs_dir,
        split_npz=split_npz,
        out_json=tmp_path / "decoded.json",
    )
    h_k1 = rep["arms"]["H_NFT_D1"]["metrics_by_k"]["K=1"]
    h_k4 = rep["arms"]["H_NFT_D1"]["metrics_by_k"]["K=4"]
    assert h_k1["raw_counts"]["passed"] == 1 and h_k1["passed"] == 1
    assert h_k4["raw_counts"]["passed"] == 2 and h_k4["passed"] == 1 and h_k4["uniq_channels"] == 1
    assert rep["arms"]["A_kekule_zs"]["metrics_by_k"]["K=4"]["ge1_count"] == 0
    assert rep["arms"]["A_kekule_zs"]["metrics_by_k"]["K=4"]["med_dft_barrier_fwd"] is None

