"""Unit tests for scripts/v5_2_issue14_gad_merge_pilot.py (Issue #14 paired GAD 30 vs 50 DFT pilot)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "v5_2_issue14_gad_merge_pilot.py"
AUDIT_SCRIPT_PATH = REPO_ROOT / "scripts" / "v3_2_blind_dft_audit.py"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pilot = _load_module(SCRIPT_PATH, "v5_2_issue14_gad_merge_pilot")
blind_audit = _load_module(AUDIT_SCRIPT_PATH, "v3_2_blind_dft_audit")

from rxnrlvr.geometry import HARTREE_TO_KCAL_MOL, canonical_channel_key, covalent_adjacency
from rxnrlvr.io_utils import atomic_write_json, sha256_file
from rxnrlvr.oracles import MoleculeInput
from rxnrlvr.verifier.saddle import gentlest_ascent_search


# ---------------------------------------------------------------------------
# Helpers for realistic multi-channel synthetic DFT geometries
# ---------------------------------------------------------------------------


def _make_n_pentane_skeleton_coords() -> tuple[np.ndarray, np.ndarray]:
    """5-carbon chain + 1 H (6 atoms, uhf=1) with non-equivalent terminal (0-1) vs internal (1-2) C-C bonds."""
    # Linear zig-zag C5 chain (C0-C1-C2-C3-C4) + 1 H on C0 -> Z=[6,6,6,6,6,1], sum(Z)=31 (odd -> neutral doublet uhf=1)
    z = np.array([6, 6, 6, 6, 6, 1], dtype=np.int32)
    r = np.array(
        [
            [0.00, 0.00, 0.00],  # C0 (deg 2: C1, H5; heavy_deg 1)
            [1.52, 0.00, 0.00],  # C1 (deg 2: C0, C2; heavy_deg 2)
            [2.28, 1.32, 0.00],  # C2 (deg 2: C1, C3; heavy_deg 2)
            [3.80, 1.32, 0.00],  # C3 (deg 2: C2, C4; heavy_deg 2)
            [4.56, 0.00, 0.00],  # C4 (deg 1: C3; heavy_deg 1)
            [-0.55, 0.92, 0.00],  # H5 bonded to C0
        ],
        dtype=np.float64,
    )
    r -= r.mean(axis=0, keepdims=True)
    return z, r


def _make_product_geoms(r: np.ndarray) -> dict[str, np.ndarray]:
    """Build 4 distinct product geometries from the 6-atom skeleton for multi-channel testing."""
    # Chan A: break C0-H5 bond (H elimination from C0)
    p_a = r.copy()
    p_a[5] += np.array([-2.2, 1.2, 0.0])

    # Chan B: break internal C1-C2 bond
    p_b = r.copy()
    p_b[2:5] += np.array([2.4, 1.8, 0.0])

    # Chan C: break terminal C3-C4 bond
    p_c = r.copy()
    p_c[4] += np.array([2.6, -1.5, 0.0])

    # Chan D: H-transfer from C0 to C4 (break C0-H5, form C4-H5)
    p_d = r.copy()
    p_d[5] = p_d[4] + np.array([0.85, -0.65, 0.0])

    return {"A": p_a, "B": p_b, "C": p_c, "D": p_d}


def _make_fake_dft_verdict(
    uuid_str: str,
    z: np.ndarray,
    r_coords: np.ndarray,
    p_coords: np.ndarray,
    *,
    ts_offset: float = 0.15,
    e_r: float = -195.0000,
    e_ts: float = -194.9500,
    e_p: float = -195.0200,
    passed: bool = True,
    rerouted: bool = False,
    curvature_unconfirmed: bool = False,
    budget_exhausted: bool = False,
    failure_reason: str | None = None,
    connects_p: bool = True,
    nu1: float = -950.0,
    nu2: float = 85.0,
) -> dict[str, Any]:
    ts_coords = 0.5 * (r_coords + p_coords) + np.array([ts_offset, 0.0, 0.0])
    adj_r = covalent_adjacency(z, r_coords)
    adj_p = covalent_adjacency(z, p_coords)
    ch_key, ch_disp = canonical_channel_key(z, adj_r, adj_p, charge=0.0, uhf=1)
    bar_fwd = (e_ts - e_r) * HARTREE_TO_KCAL_MOL
    bar_rev = (e_ts - e_p) * HARTREE_TO_KCAL_MOL
    d_rxn = (e_p - e_r) * HARTREE_TO_KCAL_MOL
    return {
        "candidate_uuid": uuid_str,
        "reactant_id": "BH9_01_25TS",
        "atomic_numbers": [int(x) for x in z.tolist()],
        "n_atoms": int(len(z)),
        "charge": 0.0,
        "uhf": 1,
        "multiplicity": 2,
        "passed_full_certification": passed,
        "rerouted_certified": rerouted,
        "curvature_unconfirmed": curvature_unconfirmed,
        "budget_exhausted": budget_exhausted,
        "failure_reason": failure_reason,
        "optts_converged": True,
        "ts_is_index1": not curvature_unconfirmed and nu2 > 0.0,
        "ts_nu1_cm1": nu1,
        "ts_nu2_cm1": nu2,
        "ts_grad_rms_meh": 0.35,
        "ts_grad_max_meh": 0.90,
        "ts_energy_eh": e_ts,
        "ts_spin_contamination": 0.025,
        "bidirectional_endpoint_connectivity_label": "one_R",
        "irc_label": "one_R",
        "irc_connects_discovered_r": True,
        "irc_connects_discovered_p": connects_p,
        "r_dft_energy_eh": e_r,
        "p_dft_energy_eh": e_p,
        "r_grad_rms_meh": 0.20,
        "p_grad_rms_meh": 0.18,
        "r_min_nu1_cm1": 75.0,
        "p_min_nu1_cm1": 62.0,
        "r_is_minimum": True,
        "p_is_minimum": True,
        "dft_barrier_fwd_kcal": bar_fwd,
        "dft_barrier_rev_kcal": bar_rev,
        "dft_reaction_energy_kcal": d_rxn,
        "dft_channel_key": ch_key,
        "dft_channel_display": ch_disp,
        "ts_coords_ang": ts_coords.tolist(),
        "r_coords_dft_ang": r_coords.tolist(),
        "p_coords_dft_ang": p_coords.tolist(),
        "dft_calls_uncached": 42,
        "hessian_calls": 3,
        "wall_sec": 120.5,
    }


def _build_synthetic_mapping_and_verdicts(
    tmp_path: Path,
    branch_specs: list[tuple[int, int, str, dict[str, Any]]],
    *,
    dedup_prop1: bool = True,
) -> tuple[Path, Path, str]:
    """Write paired synthetic mapping_key + verdicts JSON (+ sidecar .sha256) for decode tests."""
    z, r_base = _make_n_pentane_skeleton_coords()
    prods = _make_product_geoms(r_base)
    queue_sha = "a" * 64

    uuid_map: dict[tuple[int, int], str] = {}
    verdicts_list: list[dict[str, Any]] = []
    branches_meta: list[dict[str, Any]] = []

    for idx, (p_idx, g_steps, prod_tag, v_overrides) in enumerate(branch_specs):
        reused = False
        if dedup_prop1 and p_idx == 1 and g_steps == 50 and (1, 30) in uuid_map:
            u = uuid_map[(1, 30)]
            reused = True
        else:
            u = f"00000000-0000-4000-8000-{idx + 1:012x}"
            uuid_map[(p_idx, g_steps)] = u
            r_shift = r_base + np.array([0.0, 0.0, 0.002 * idx])
            p_coords = prods[prod_tag]
            v = _make_fake_dft_verdict(u, z, r_shift, p_coords, **v_overrides)
            verdicts_list.append(v)

        gfn2_p = prods[prod_tag]
        adj_r = covalent_adjacency(z, r_base)
        adj_p = covalent_adjacency(z, gfn2_p)
        g_ck, g_disp = canonical_channel_key(z, adj_r, adj_p, charge=0.0, uhf=1)
        branches_meta.append(
            {
                "candidate_uuid": u,
                "reactant_id": "BH9_01_25TS",
                "proposal_idx": p_idx,
                "gad_steps": g_steps,
                "best_step": min(g_steps, 18 if (dedup_prop1 and p_idx == 1) else g_steps - 2),
                "reused_identical_snapshot": reused,
                "geometry_changed_30_to_50": not (dedup_prop1 and p_idx == 1),
                "blind_queue_rank": idx,
                "gfn2_status": "verified_one_R",
                "gfn2_barrier_fwd_kcal": 35.0,
                "gfn2_joint_channel_key": g_ck,
                "gfn2_channel_display": g_disp,
            }
        )

    mapping_payload = {
        "schema": pilot.MAPPING_KEY_SCHEMA,
        "sealed": True,
        "reactant_id": "BH9_01_25TS",
        "step_budgets": [30, 50],
        "proposal_indices": [0, 1, 2, 3],
        "target_merge_pair": [0, 2],
        "primary_control_pair": [1, 3],
        "control_pairs": [[1, 3], [0, 1], [0, 3], [1, 2], [2, 3]],
        "all_pairs": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        "dedup_identical": dedup_prop1,
        "n_total_branches": len(branches_meta),
        "n_unique_dft_candidates": len(verdicts_list),
        "n_proposals_changed_early_to_late": 3 if dedup_prop1 else 4,
        "n_proposals_unchanged_early_to_late": 1 if dedup_prop1 else 0,
        "blind_queue_sha256": queue_sha,
        "per_proposal_trajectory_summary": {},
        "branches": branches_meta,
    }
    verdicts_payload = {
        "schema": "rxnrlvr-v3-2-anon-verdicts/v1",
        "track": "gpu4pyscf",
        "method": "wb97x/def2-svp",
        "basis": "def2-svp",
        "hessian_method": "analytic",
        "cross_fallback_allowed": False,
        "queue_sha256": queue_sha,
        "thresholds": {"ts_nu1_max_cm1": -50.0, "ts_nu2_min_cm1": 0.0},
        "resume_fingerprint": {"optimizer": "geometric_tric", "endpoint_optimizer": "geometric_tric"},
        "provenance": {"engine_track": "gpu4pyscf"},
        "accounting": {"uncached_calls": 294},
        "verdicts": verdicts_list,
    }

    mapping_path = tmp_path / "v5_2_issue14_mapping_key.json"
    verdicts_path = tmp_path / "v5_2_issue14_verdicts.json"
    atomic_write_json(mapping_path, mapping_payload, write_sha256=True)
    v_sha = atomic_write_json(verdicts_path, verdicts_payload, write_sha256=True)
    return verdicts_path, mapping_path, v_sha


# ---------------------------------------------------------------------------
# 1. Torch-free import & static guard compliance
# ---------------------------------------------------------------------------


def test_torch_free_import_in_isolated_subprocess() -> None:
    """Importing scripts/v5_2_issue14_gad_merge_pilot.py must succeed with torch completely blocked."""
    code = f"""
import importlib.abc, importlib.util, sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch.") or fullname.startswith("rxnrlvr.models") or fullname == "rxnrlvr.rlvr.trainer":
            raise ImportError(f"Blocked torch import: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockTorch())
spec = importlib.util.spec_from_file_location("v5_2_pilot_notorch", {str(SCRIPT_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["v5_2_pilot_notorch"] = mod
spec.loader.exec_module(mod)
assert "torch" not in sys.modules
assert "rxnrlvr.models" not in sys.modules
assert "rxnrlvr.rlvr.trainer" not in sys.modules
assert hasattr(mod, "decode_pilot_verdicts")
assert hasattr(mod, "extract_branch_snapshots")
print("TORCH_FREE_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "TORCH_FREE_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Continuous GAD prefix snapshots parity with gentlest_ascent_search
# ---------------------------------------------------------------------------


def test_gad_prefix_snapshots_exact_parity_with_gentlest_ascent_search() -> None:
    """Prefix snapshots at [4, 8] must match independent gentlest_ascent_search(n_steps=4/8) bit-for-bit."""
    reactant_info, proposals = pilot._build_synthetic_proposals("SYNTH_TEST", k_samples=2, seed=7)
    z = reactant_info["atomic_numbers"]
    r_ang = reactant_info["r_coords_ang"]
    x0 = proposals[0]["x0_ang"]
    oracle_a = pilot.PilotMockOracle([(z, r_ang)])
    oracle_b = pilot.PilotMockOracle([(z, r_ang)])
    oracle_c = pilot.PilotMockOracle([(z, r_ang)])

    mol_init = MoleculeInput(z, x0, charge=0.0, uhf=1)
    seed_dir = x0 - r_ang

    snaps, trace = pilot.run_gad_prefix_snapshots(
        oracle_a,
        mol_init,
        [4, 8],
        seed_cart_dir=seed_dir,
        prefer_negative_curvature=True,
    )
    mol4, v4, evals4 = gentlest_ascent_search(
        oracle_b, mol_init, seed_cart_dir=seed_dir, n_steps=4, prefer_negative_curvature=True
    )
    mol8, v8, evals8 = gentlest_ascent_search(
        oracle_c, mol_init, seed_cart_dir=seed_dir, n_steps=8, prefer_negative_curvature=True
    )

    assert np.array_equal(snaps[4].best_coords_ang, mol4.coords_ang)
    assert np.array_equal(snaps[8].best_coords_ang, mol8.coords_ang)
    assert snaps[4].n_gad_evals == evals4
    assert snaps[8].n_gad_evals == evals8
    assert 1 <= snaps[4].best_step <= 4
    assert 1 <= snaps[8].best_step <= 8
    assert len(trace) == snaps[8].steps_executed
    if v4 is not None:
        assert snaps[4].best_v_cart_unit is not None
        assert np.allclose(snaps[4].best_v_cart_unit, v4, atol=1e-12)
    if v8 is not None:
        assert snaps[8].best_v_cart_unit is not None
        assert np.allclose(snaps[8].best_v_cart_unit, v8, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Mock extract CLI, blind queue validation, bit-identical dedup & parity
# ---------------------------------------------------------------------------


def test_extract_cli_mock_and_blind_queue_validator_compat(tmp_path: Path) -> None:
    """Mock extract produces a zero-leakage queue accepted by v3_2_blind_dft_audit.load_and_validate_blind_queue."""
    rc = pilot.main(
        [
            "extract",
            "--rxn-id",
            "SYNTH_BH9_25",
            "--synthetic-proposals",
            "--oracle",
            "mock",
            "--k-samples",
            "4",
            "--proposals",
            "0,1,2,3",
            "--step-budgets",
            "4,8",
            "--irc-steps",
            "8",
            "--lbfgs-finish-steps",
            "0",
            "--n-lanczos",
            "6",
            "--blind-seed",
            "12345",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0

    q_path = tmp_path / "v5_2_issue14_dft_queue_anon.json"
    mk_path = tmp_path / "v5_2_issue14_mapping_key.json"
    rep_path = tmp_path / "v5_2_issue14_extract_report.json"
    assert q_path.is_file() and Path(f"{q_path}.sha256").is_file()
    assert mk_path.is_file() and Path(f"{mk_path}.sha256").is_file()
    assert rep_path.is_file()

    # Validate directly with v3_2_blind_dft_audit's strict loader!
    q_data, cands, q_sha = blind_audit.load_and_validate_blind_queue(q_path)
    assert q_data["schema"] == "blind-quantum-audit-queue/v1"
    assert len(cands) >= 1
    assert sha256_file(q_path) == q_sha

    # Ensure zero timepoint or proposal-index leakage keys exist in blinded queue
    raw_q = json.loads(q_path.read_text(encoding="utf-8"))
    pilot.validate_blinded_queue_payload(raw_q)
    for c in raw_q["candidates"]:
        for forbidden in ("gad_steps", "best_step", "proposal_idx", "timepoint", "early", "late", "arm", "source_uuid"):
            assert forbidden not in c
        assert c["v1_mw_unit"] is not None

    mk_data = json.loads(mk_path.read_text(encoding="utf-8"))
    assert mk_data["blind_queue_sha256"] == q_sha
    assert mk_data["n_total_branches"] == 8
    assert mk_data["target_merge_pair"] == [0, 2]
    assert mk_data["primary_control_pair"] == [1, 3]


def test_blind_queue_validator_rejects_leakage_keys() -> None:
    """validate_blinded_queue_payload fails closed on arm or Issue #14 timepoint/proposal leakage keys."""
    z, r = _make_n_pentane_skeleton_coords()
    good_cand = {
        "candidate_uuid": "uuid-1",
        "reactant_id": "BH9_01_25TS",
        "atomic_numbers": z.tolist(),
        "charge": 0.0,
        "uhf": 1,
        "r_coords_ang": r.tolist(),
        "ts_coords_ang": r.tolist(),
    }
    good_payload = {"schema": pilot.BLIND_QUEUE_SCHEMA, "candidates": [good_cand]}
    pilot.validate_blinded_queue_payload(good_payload)

    for bad_key in ("gad_steps", "best_step", "proposal_idx", "timepoint", "early_label", "arm", "source_uuid"):
        bad_cand = dict(good_cand)
        bad_cand[bad_key] = 30
        with pytest.raises(ValueError, match="forbidden"):
            pilot.validate_blinded_queue_payload({"schema": pilot.BLIND_QUEUE_SCHEMA, "candidates": [bad_cand]})


def test_bit_identical_snapshot_dedup_maps_both_horizons_to_one_uuid() -> None:
    """When proposal 1 has identical (30, 50) snapshots and proposals 0,2,3 differ, emit 7 unique UUIDs for 8 branches."""
    z, r = _make_n_pentane_skeleton_coords()
    adj_r = covalent_adjacency(z, r).astype(np.float64)
    v1 = np.zeros_like(r)
    v1[0, 0] = 1.0

    branches: list[dict[str, Any]] = []
    per_prop_meta: dict[int, dict[str, Any]] = {}
    for p_idx in range(4):
        unchanged = p_idx == 1
        per_prop_meta[p_idx] = {"proposal_idx": p_idx, "geometry_changed": not unchanged}
        for b in (30, 50):
            shift = 0.0 if (unchanged or b == 30) else 0.05
            ts = r + np.array([shift + 0.01 * p_idx, 0.0, 0.0])
            branches.append(
                {
                    "reactant_id": "BH9_01_25TS",
                    "proposal_idx": p_idx,
                    "gad_steps": b,
                    "best_step": 14 if unchanged else b,
                    "selected_via_neg_curv": True,
                    "steps_executed": 14 if unchanged else b,
                    "early_stopped": unchanged,
                    "early_stop_step": 14 if unchanged else None,
                    "aborted_reason": None,
                    "best_rayleigh": -0.05,
                    "n_gad_evals": 42 if unchanged else 3 * b,
                    "n_oracle_evals_total": 111 if unchanged else 140 + b,
                    "gfn2_status": "verified_one_R",
                    "gfn2_converged": True,
                    "gfn2_is_index1_saddle": True,
                    "gfn2_irc_label": "one_R",
                    "gfn2_stationary_ok": unchanged,
                    "gfn2_energy_eh": -10.0,
                    "gfn2_barrier_fwd_kcal": 40.0,
                    "gfn2_barrier_rev_kcal": 20.0,
                    "gfn2_grad_rms_eh_bohr": 0.001,
                    "gfn2_grad_max_eh_bohr": 0.003,
                    "gfn2_nu1_cm1": -800.0,
                    "gfn2_nu2_cm1": 150.0,
                    "gfn2_spin_contamination": 0.01,
                    "gfn2_joint_channel_key": f"chan_p{p_idx}",
                    "gfn2_channel_display": f"disp_p{p_idx}",
                    "gfn2_bond_edits": None,
                    "v1_recompute_method": "recomputed_lanczos_at_best_coords",
                    "v4_sweep_parity": None,
                    "_atomic_numbers": z,
                    "_charge": 0.0,
                    "_uhf": 1,
                    "_r_coords_ang": r,
                    "_ts_coords_ang": ts,
                    "_p_coords_ang": r + np.array([0.2, 0.0, 0.0]),
                    "_b_r": adj_r,
                    "_b_p_discovered": adj_r,
                    "_v1_mw_unit": v1,
                    "_v1_cart_unit": v1,
                }
            )

    q_payload, mk_payload = pilot.build_blinded_queue_and_mapping(
        branches,
        per_prop_meta,
        step_budgets=[30, 50],
        target_merge_pair=(0, 2),
        control_pair=(1, 3),
        blind_seed=99,
        dedup_identical=True,
    )
    assert q_payload["n_candidates"] == 7
    assert mk_payload["n_total_branches"] == 8
    assert mk_payload["n_unique_dft_candidates"] == 7
    assert mk_payload["n_proposals_changed_early_to_late"] == 3
    assert mk_payload["n_proposals_unchanged_early_to_late"] == 1

    by_key = {(b["proposal_idx"], b["gad_steps"]): b for b in mk_payload["branches"]}
    assert by_key[(1, 30)]["candidate_uuid"] == by_key[(1, 50)]["candidate_uuid"]
    assert by_key[(1, 30)]["reused_identical_snapshot"] is False
    assert by_key[(1, 50)]["reused_identical_snapshot"] is True
    assert by_key[(1, 50)]["geometry_changed_30_to_50"] is False
    assert by_key[(0, 30)]["candidate_uuid"] != by_key[(0, 50)]["candidate_uuid"]


# ---------------------------------------------------------------------------
# 4. SHA-256 lock enforcement BEFORE opening mapping key (Redline 4)
# ---------------------------------------------------------------------------


def test_decode_enforces_sha256_lock_before_opening_mapping_key(tmp_path: Path) -> None:
    """Missing or mismatched verdicts SHA-256 must fail BEFORE mapping_key_json is ever opened."""
    verdicts_path = tmp_path / "verdicts.json"
    verdicts_path.write_text(json.dumps({"verdicts": []}), encoding="utf-8")
    # Deliberately pass a non-existent mapping key: if decode tried to open it first, FileNotFoundError would raise!
    nonexistent_mk = tmp_path / "does_not_exist_mapping_key.json"

    # (a) Missing sidecar & no CLI --verdicts-sha256 -> ValueError (NOT FileNotFoundError!)
    with pytest.raises(ValueError, match="SHA-256 lock missing"):
        pilot.decode_pilot_verdicts(verdicts_path, nonexistent_mk)

    # (b) Tampered sidecar -> ValueError (NOT FileNotFoundError!)
    Path(f"{verdicts_path}.sha256").write_text(f"{'0' * 64}  {verdicts_path.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 lock MISMATCH"):
        pilot.decode_pilot_verdicts(verdicts_path, nonexistent_mk)

    # (c) Queue SHA-256 mismatch between verdicts and mapping key -> ValueError
    real_sha = sha256_file(verdicts_path)
    Path(f"{verdicts_path}.sha256").write_text(f"{real_sha}  {verdicts_path.name}\n", encoding="utf-8")
    v_path2, mk_path2, _ = _build_synthetic_mapping_and_verdicts(
        tmp_path,
        [(0, 30, "A", {}), (0, 50, "A", {}), (2, 30, "B", {}), (2, 50, "A", {}),
         (1, 30, "C", {}), (1, 50, "C", {}), (3, 30, "D", {}), (3, 50, "D", {})],
    )
    v_doc = json.loads(v_path2.read_text(encoding="utf-8"))
    v_doc["queue_sha256"] = "b" * 64
    atomic_write_json(v_path2, v_doc, write_sha256=True)
    with pytest.raises(ValueError, match="Queue SHA-256 mismatch"):
        pilot.decode_pilot_verdicts(v_path2, mk_path2)


# ---------------------------------------------------------------------------
# 5. Strict 4/4 merge pass, control distinct, rerouted separation, failure cases
# ---------------------------------------------------------------------------


def test_decode_confirmed_4_of_4_merge_and_distinct_control_and_compact_evidence(tmp_path: Path) -> None:
    """All 4 strict pass + early distinct + late same -> MERGE_CONFIRMED_NEEDS_SOLVER2_CHECK; [1,3] distinct."""
    specs = [
        (0, 30, "A", {"e_r": -195.0000, "e_ts": -194.9500}),
        (0, 50, "A", {"e_r": -195.0002, "e_ts": -194.9505}),
        (1, 30, "C", {"e_r": -195.0010, "e_ts": -194.9400}),  # deduped across 30 & 50!
        (1, 50, "C", {"e_r": -195.0010, "e_ts": -194.9400}),
        (2, 30, "B", {"e_r": -195.0005, "e_ts": -194.9450}),
        (2, 50, "A", {"e_r": -195.0001, "e_ts": -194.9503}),
        (3, 30, "D", {"e_r": -195.0000, "e_ts": -194.9300}),
        (3, 50, "D", {"e_r": -195.0000, "e_ts": -194.9305}),
    ]
    v_path, mk_path, v_sha = _build_synthetic_mapping_and_verdicts(tmp_path, specs, dedup_prop1=True)
    out_json = tmp_path / "decoded_full.json"
    ev_json = tmp_path / "decoded_compact.json"

    rc = pilot.main(
        [
            "decode",
            "--verdicts-json",
            str(v_path),
            "--mapping-key-json",
            str(mk_path),
            "--out-json",
            str(out_json),
            "--evidence-out",
            str(ev_json),
        ]
    )
    assert rc == 0

    full = json.loads(out_json.read_text(encoding="utf-8"))
    compact = json.loads(ev_json.read_text(encoding="utf-8"))

    assert full["sha256_lock"]["verified_before_opening_mapping_key"] is True
    assert full["sha256_lock"]["verdicts_sha256_actual"] == v_sha
    assert full["target_pair_analysis"]["primary_verdict"] == "MERGE_CONFIRMED_NEEDS_SOLVER2_CHECK"
    assert full["target_pair_analysis"]["all_4_strict_passed"] is True
    assert full["primary_control_analysis"]["primary_verdict"] == "NO_MERGE_DFT_DISTINCT"
    assert full["decision_summary"]["supports_channel_merging_hypothesis"] is True
    assert full["decision_summary"]["requires_second_solver_check"] is True
    assert full["decision_summary"]["n_unique_dft_candidates"] == 7
    assert full["decision_summary"]["n_total_branches"] == 8
    assert full["decision_summary"]["gfn2_product_agreement_among_certified"]["rate"] == 1.0

    # Verify non-equivalent C-C cleavage channels B (internal C1-C2) vs C (terminal C3-C4) get distinct joint= keys!
    by_key = {(b["proposal_idx"], b["gad_steps"]): b for b in full["branches"]}
    assert by_key[(2, 30)]["dft_joint_channel_key"] != by_key[(1, 30)]["dft_joint_channel_key"]
    assert by_key[(2, 30)]["dft_bond_edits"]["broken_bonds"][0]["atoms"] == [1, 2]
    assert by_key[(1, 30)]["dft_bond_edits"]["broken_bonds"][0]["atoms"] == [3, 4]
    assert by_key[(3, 30)]["dft_bond_edits"]["n_broken"] == 1 and by_key[(3, 30)]["dft_bond_edits"]["n_formed"] == 1

    # Unified reactant conformer baseline & RMSD check (deduped proposal_1 must have exact 0.0 RMSD)
    assert full["reactant_conformer_baseline"]["r_ref_min_eh"] == pytest.approx(-195.0010)
    assert full["reactant_conformer_baseline"]["r_conformer_span_kcal"] > 0.5
    assert full["within_proposal_dft_rmsd_ang"]["proposal_1"]["ts_dft"]["all_atom_rmsd_ang"] == pytest.approx(0.0, abs=1e-12)

    # Compact evidence JSON must have zero raw coordinate arrays
    assert compact["compact_evidence"] is True
    for cb in compact["branches"]:
        assert "ts_coords_dft_ang" not in cb
        assert "r_coords_dft_ang" not in cb
        assert "p_coords_dft_ang" not in cb


def test_decode_separates_rerouted_certified_from_strict_pass(tmp_path: Path) -> None:
    """Rerouted product_mismatch at step 30 MUST NOT be promoted to strict pass, but surfaces in diagnostic."""
    specs = [
        (0, 30, "A", {}),
        (0, 50, "A", {}),
        (1, 30, "C", {}),
        (1, 50, "C", {}),
        # Proposal 2 at step 30 reroutes on DFT to Chan A (failed strict product_mismatch, rerouted_certified=True)
        (
            2,
            30,
            "A",
            {
                "passed": False,
                "rerouted": True,
                "failure_reason": "product_mismatch",
                "connects_p": False,
            },
        ),
        (2, 50, "A", {}),
        (3, 30, "D", {}),
        (3, 50, "D", {}),
    ]
    v_path, mk_path, _ = _build_synthetic_mapping_and_verdicts(tmp_path, specs, dedup_prop1=True)
    report = pilot.decode_pilot_verdicts(v_path, mk_path)

    tpa = report["target_pair_analysis"]
    assert tpa["primary_verdict"] == "INCONCLUSIVE_DFT_FAIL"
    assert tpa["all_4_strict_passed"] is False
    assert tpa["n_strict_passed"] == 3
    assert tpa["n_rerouted_strict"] == 1
    assert tpa["including_rerouted_diagnostic_verdict"] == "REROUTED_DIAG_ALREADY_SAME"
    assert report["decision_summary"]["supports_channel_merging_hypothesis"] is False
    assert report["failure_ledger_unique_candidates"]["rerouted_certified"] == 1
    assert report["decision_summary"]["gfn2_product_agreement_among_certified"]["n_matching_strict"] == 7
    assert report["decision_summary"]["gfn2_product_agreement_among_certified"]["n_certified_incl_rerouted"] == 8


def test_decode_rejects_curvature_unconfirmed_and_handles_already_same(tmp_path: Path) -> None:
    """Curvature-unconfirmed branch fails closed; 4/4 strict already-same returns NO_MERGE_DFT_ALREADY_SAME."""
    # Case A: curvature_unconfirmed=True on (0, 50)
    specs_unconf = [
        (0, 30, "A", {}),
        (0, 50, "A", {"passed": True, "curvature_unconfirmed": True}),
        (1, 30, "C", {}),
        (1, 50, "C", {}),
        (2, 30, "B", {}),
        (2, 50, "A", {}),
        (3, 30, "D", {}),
        (3, 50, "D", {}),
    ]
    vp1, mkp1, _ = _build_synthetic_mapping_and_verdicts(tmp_path / "case_a", specs_unconf)
    rep_a = pilot.decode_pilot_verdicts(vp1, mkp1)
    assert rep_a["target_pair_analysis"]["primary_verdict"] == "INCONCLUSIVE_DFT_FAIL"
    assert rep_a["decision_summary"]["supports_channel_merging_hypothesis"] is False
    assert rep_a["failure_ledger_unique_candidates"]["curvature_unconfirmed"] == 1

    # Case B: all 4 strict pass, but step 30 already yields Chan A for both proposals 0 and 2
    specs_same = [
        (0, 30, "A", {}),
        (0, 50, "A", {}),
        (1, 30, "C", {}),
        (1, 50, "C", {}),
        (2, 30, "A", {}),
        (2, 50, "A", {}),
        (3, 30, "D", {}),
        (3, 50, "D", {}),
    ]
    vp2, mkp2, _ = _build_synthetic_mapping_and_verdicts(tmp_path / "case_b", specs_same)
    rep_b = pilot.decode_pilot_verdicts(vp2, mkp2)
    assert rep_b["target_pair_analysis"]["primary_verdict"] == "NO_MERGE_DFT_ALREADY_SAME"
    assert rep_b["decision_summary"]["supports_channel_merging_hypothesis"] is False

    # Case C: split (same at 30, distinct at 50) & budget_exhausted fail-closed
    specs_split = [
        (0, 30, "A", {}),
        (0, 50, "A", {}),
        (1, 30, "C", {}),
        (1, 50, "C", {}),
        (2, 30, "A", {}),
        (2, 50, "B", {}),
        (3, 30, "D", {"passed": False, "budget_exhausted": True, "failure_reason": "budget_exhausted"}),
        (3, 50, "D", {}),
    ]
    vp3, mkp3, _ = _build_synthetic_mapping_and_verdicts(tmp_path / "case_c", specs_split)
    rep_c = pilot.decode_pilot_verdicts(vp3, mkp3)
    assert rep_c["target_pair_analysis"]["primary_verdict"] == "SPLIT_CONFIRMED_NEEDS_SOLVER2_CHECK"
    assert rep_c["primary_control_analysis"]["primary_verdict"] == "INCONCLUSIVE_DFT_FAIL"
    assert rep_c["failure_ledger_unique_candidates"]["budget_exhausted"] == 1
    assert rep_c["decision_summary"]["supports_channel_merging_hypothesis"] is False


def test_v4_sweep_parity_crosscheck_exact_and_none_safe(tmp_path: Path) -> None:
    """extract_branch_snapshots cross-checks against --v4-sweep-summary cleanly, including None fields."""
    reactant_info, proposals = pilot._build_synthetic_proposals("SYNTH_PARITY", k_samples=2, seed=11)
    oracle1 = pilot.PilotMockOracle([(reactant_info["atomic_numbers"], reactant_info["r_coords_ang"])])
    b_ref, _ = pilot.extract_branch_snapshots(
        oracle1,
        reactant_info,
        proposals,
        step_budgets=[4, 8],
        irc_steps=8,
        lbfgs_finish_steps=0,
        n_lanczos=6,
    )
    # Build a matching v4_sweep_summary dict (with one row intentionally carrying None barrier to test safety)
    pcr: dict[str, list[dict[str, Any]]] = {"gad4_irc8_lb0": [], "gad8_irc8_lb0": []}
    for br in b_ref:
        tag = f"gad{br['gad_steps']}_irc8_lb0"
        row = {
            "reactant_id": br["reactant_id"],
            "proposal_idx": br["proposal_idx"],
            "status": br["gfn2_status"],
            "channel_key": "chan_archived_v4_dummy",
            "channel_display": br["gfn2_channel_display"],
            "grad_rms_meh": (br["gfn2_grad_rms_eh_bohr"] or 0.0) * 1000.0,
            "barrier_fwd_kcal": None if (br["proposal_idx"] == 1 and br["gad_steps"] == 8) else br["gfn2_barrier_fwd_kcal"],
            "nu1_cm1": br["gfn2_nu1_cm1"],
            "n_oracle_evals": br["n_oracle_evals_total"],
        }
        pcr[tag].append(row)

    oracle2 = pilot.PilotMockOracle([(reactant_info["atomic_numbers"], reactant_info["r_coords_ang"])])
    b_checked, _ = pilot.extract_branch_snapshots(
        oracle2,
        reactant_info,
        proposals,
        step_budgets=[4, 8],
        irc_steps=8,
        lbfgs_finish_steps=0,
        n_lanczos=6,
        v4_sweep_summary={"per_config_rows": pcr},
    )
    by_k = {(b["proposal_idx"], b["gad_steps"]): b["v4_sweep_parity"] for b in b_checked}
    assert by_k[(0, 4)]["parity_ok"] is True
    assert by_k[(0, 4)]["delta_n_oracle_evals"] == 0
    assert by_k[(0, 8)]["parity_ok"] is True
    assert by_k[(1, 8)]["delta_barrier_fwd_kcal"] is None

