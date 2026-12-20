"""Focused regression tests for Wave 2 v4 script fixes and PR #15/#16 blind protocol integrity.

Covers:
1. PR #15 P0-2: Sequential prefix-K freeze invariance in ``v4_2_blind_v4blind_pipeline.py``
   (neither a later K=4 proposal nor another arm's lower-gradient geometry retroactively
   replaces an earlier K=1/2 representative; plus post-hoc decode contamination rejection).
2. PR #15 P0-1: Missingness-sensitivity & joint-parent coverage guard in
   ``v4_2_blind_v4blind_pipeline.py`` (``joint_audited_parents``, ``missing_parents``,
   ``worst_case_flip_sensitive``, refusing definitive ``PIVOT_INIT``/``GO_*`` with
   ``INCONCLUSIVE_UNDERCOVERED`` when undercovered or 1-parent flip reverses verdict).
3. PR #15 P1-6 & P1-7: Optional ``--manifest`` runtime split-role validation (fail-closed)
   and explicit ``n_star_hit_parents`` vs ``n_star_input_parents`` disambiguation.
4. PR #15 P0-3: Truncated Lanczos strict gate in ``v3_2_blind_dft_audit.py`` propagating
   ``curvature_unconfirmed=True`` and refusing ``ts_is_index1=True`` /
   ``passed_full_certification=True`` for ``m < d_int`` (TS and endpoints).
5. ``v4_1_train_and_eval.py`` fixes: ``--stationary-grad-{rms,max}-tol`` wired to
   ``MatrixFreeSaddleVerifier`` & worker kwargs, ``--t1x-anchor-weight`` wired to non-V4
   arms (``B``, ``D1``, ``E``) and V4 arms, ``arm_tag`` in ``anon_mapping_key_<split>.json``,
   ``DEFAULT_RL_POOL`` pointing to ``frozen_v4/v4_radical_rl_pool.npz``, and ``--manifest``.
6. ``v4_0_optts_solver_bench.py`` fixes: ``OMP_NUM_THREADS=1`` hard clamp overriding
   Slurm-inherited env, full 11-field ``--resume`` fingerprint validation, and
   ``require_single_ended=True`` on ``--dev-npz``.
7. ``v4_2_certify_crn_dft.py`` fixes: full certified-row schema parity on
   ``_budget_skipped_row``, ``max_hessian_calls`` pre-loop budget guard,
   ``compute_root_reachable_strict_subgraph``, and common-reference ``compute_eyring_branching``.
8. ``v4_0_build_radical_pool.py`` & ``io_utils`` deduplication: direct import of
   ``parse_qchem_reactant_log`` from ``rxnrlvr.data`` (zero dependency on archived
   ``v3_0_convert_rdb7_rad.py``) and ``RXNRLVR_DATA_DIR`` / ``RXNRLVR_GIT_SHA`` wiring.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.crn.schema import DFTFullCertification
from rxnrlvr.data import ReactionRecord, make_synthetic_dataset, save_records_npz
from rxnrlvr.geometry import (
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    approximate_be_from_graph,
    covalent_adjacency,
)
from rxnrlvr.oracles import (
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleCapabilities,
)
from rxnrlvr.qct.dynamics import PRFOResult, atomic_masses_au, project_tr_rot_basis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pipe_mod = _load_script_module("v4_2_blind_pipe_fixes_mod", "scripts/v4_2_blind_v4blind_pipeline.py")
audit_mod = _load_script_module("v3_2_blind_audit_fixes_mod", "scripts/v3_2_blind_dft_audit.py")
bench_mod = _load_script_module("v4_0_solver_bench_fixes_mod", "scripts/v4_0_optts_solver_bench.py")
crn_cert_mod = _load_script_module("v4_2_certify_crn_fixes_mod", "scripts/v4_2_certify_crn_dft.py")
pool_mod = _load_script_module("v4_0_build_pool_fixes_mod", "scripts/v4_0_build_radical_pool.py")


# ---------------------------------------------------------------------------
# Helpers for synthetic blind pipeline fixtures
# ---------------------------------------------------------------------------


def _make_7atom_geom(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = np.array([6, 6, 8, 1, 1, 1, 1], dtype=np.int32)
    r = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.48, 0.00, 0.00],
            [2.15, 1.18, 0.00],
            [-0.45, 0.96, 0.00],
            [-0.45, -0.48, 0.83],
            [-0.45, -0.48, -0.83],
            [1.92, -0.98, 0.00],
        ],
        dtype=np.float64,
    ) + rng.normal(0.0, 0.01, size=(7, 3))
    r -= r.mean(axis=0, keepdims=True)
    ts = r.copy()
    ts[6] += np.array([-0.55, 0.85, 0.12])
    ts -= ts.mean(axis=0, keepdims=True)
    p = r.copy()
    p[6] = p[2] + np.array([0.85, 0.45, 0.0])
    p -= p.mean(axis=0, keepdims=True)
    b_r = approximate_be_from_graph(z, covalent_adjacency(z, r), charge=0.0, uhf=1)
    b_p = approximate_be_from_graph(z, covalent_adjacency(z, p), charge=0.0, uhf=1)
    return z, r, ts, b_r, b_p


def _make_cand(
    *,
    reactant_id: str,
    z: np.ndarray,
    r: np.ndarray,
    ts: np.ndarray,
    b_r: np.ndarray,
    b_p: np.ndarray,
    channel_key: str,
    grad_rms: float,
    grad_max: float | None = None,
    barrier_fwd: float = 20.0,
    k_idx: int | None = None,
    cand_uuid: str | None = None,
) -> dict[str, Any]:
    n = len(z)
    v1 = np.zeros((n, 3), dtype=np.float64)
    v1[0, 0] = 1.0
    obj: dict[str, Any] = {
        "candidate_uuid": cand_uuid or str(uuid.uuid4()),
        "reactant_id": reactant_id,
        "atomic_numbers": [int(v) for v in z.tolist()],
        "n_atoms": n,
        "charge": 0.0,
        "uhf": 1,
        "multiplicity": 2,
        "r_coords_ang": r.tolist(),
        "ts_coords_ang": ts.tolist(),
        "b_r": b_r.tolist(),
        "canonical_channel_key": channel_key,
        "channel_display": "WL3:test",
        "b_p_discovered": b_p.tolist(),
        "delta_b_discovered": (b_p - b_r).tolist(),
        "v1_mw_unit": v1.tolist(),
        "v1_cart_unit": v1.tolist(),
        "mode_metric": "mass_weighted",
        "gfn2_barrier_fwd_kcal": float(barrier_fwd),
        "gfn2_barrier_rev_kcal": float(barrier_fwd + 6.0),
        "gfn2_energy_eh": -15.4,
        "gfn2_nu1_cm1": -610.0,
        "gfn2_nu2_cm1": 115.0,
        "gfn2_grad_rms_eh_bohr": float(grad_rms),
        "gfn2_grad_max_eh_bohr": float(grad_max if grad_max is not None else grad_rms * 2.0),
        "gfn2_spin_contamination": 0.005,
    }
    if k_idx is not None:
        obj["k_idx"] = int(k_idx)
    return obj


def _write_anon(anon_dir: Path, split: str, tok: str, cands: list[dict[str, Any]]) -> tuple[Path, str]:
    payload = {
        "schema": "blind-quantum-audit-queue/v1",
        "engine_agnostic": True,
        "n_candidates": len(cands),
        "n_reactants": len({c["reactant_id"] for c in cands}),
        "candidates": cands,
    }
    p = anon_dir / f"anon_candidates_{split}_{tok}.json"
    sha = pipe_mod.atomic_write_json(p, payload)
    return p, sha


def _write_key(
    runs_dir: Path,
    subdir: str,
    arm_tag: str,
    raw_arm: str,
    split: str,
    anon_path: Path,
    anon_sha: str,
    u2m: dict[str, dict[str, Any]],
    *,
    train_calls: int | None = None,
    eval_calls: int | None = None,
) -> Path:
    d = runs_dir / subdir
    d.mkdir(parents=True, exist_ok=True)
    kp = d / f"anon_mapping_key_{split}.json"
    pipe_mod.atomic_write_json(
        kp,
        {
            "schema": "blind-quantum-audit-key/v1",
            "split": split,
            "anon_file": anon_path.name,
            "anon_sha256": anon_sha,
            "arm": raw_arm,
            "arm_tag": arm_tag,
            "seed": 42,
            "uuid_to_member": u2m,
        },
    )
    summary: dict[str, Any] = {"arm": raw_arm, "zero_spin_cond": False, "seed": 42}
    if train_calls is not None:
        summary["train_oracle_calls_used"] = int(train_calls)
    if eval_calls is not None:
        summary["eval_splits"] = {split: {"oracle_calls": int(eval_calls)}}
    pipe_mod.atomic_write_json(d / "summary.json", summary)
    return kp


def _make_split_npz(npz_path: Path, n_parents: int) -> tuple[list[str], dict[str, tuple[Any, ...]]]:
    recs: list[ReactionRecord] = []
    geoms: dict[str, tuple[Any, ...]] = {}
    pids: list[str] = []
    for i in range(n_parents):
        rid = f"rdb7_rad_p_{i:06d}_0"
        z, r, ts, b_r, b_p = _make_7atom_geom(500 + i)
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
        recs.append(rec)
        pids.append(rid)
        geoms[rid] = (z, r, ts, b_r, b_p)
    save_records_npz(recs, npz_path, single_ended_only=True)
    return pids, geoms


# ---------------------------------------------------------------------------
# 1. PR #15 P0-2: Prefix-freeze invariance (build-queue + post-hoc decode guard)
# ---------------------------------------------------------------------------


def test_p0_2_prefix_freeze_invariance_build_and_decode(tmp_path: Path) -> None:
    z, r, ts_early, b_r, b_p = _make_7atom_geom(11)
    # Perturbed geometry within dedup_rmsd_tol=0.05 Å (heavy RMSD ~0.018 Å) with much lower gradient
    ts_late = ts_early.copy()
    ts_late[1, 0] += 0.032
    ts_late -= ts_late.mean(axis=0, keepdims=True)
    rmsd = pipe_mod.aligned_heavy_atom_ts_rmsd(z, ts_early, ts_late)
    assert 0.005 < rmsd <= 0.05

    ck = hashlib.sha256(b"p0_2_chan").hexdigest()[:24]
    c_early = _make_cand(
        reactant_id="rdb7_rad_p_000000_0",
        z=z,
        r=r,
        ts=ts_early,
        b_r=b_r,
        b_p=b_p,
        channel_key=ck,
        grad_rms=0.0060,
        grad_max=0.0120,
        barrier_fwd=15.0,
        k_idx=0,  # K=1
    )
    c_late_same_arm = _make_cand(
        reactant_id="rdb7_rad_p_000000_0",
        z=z,
        r=r,
        ts=ts_late,
        b_r=b_r,
        b_p=b_p,
        channel_key=ck,
        grad_rms=0.0006,
        grad_max=0.0012,
        barrier_fwd=14.0,
        k_idx=3,  # K=4
    )
    c_other_arm_lowgrad = _make_cand(
        reactant_id="rdb7_rad_p_000000_0",
        z=z,
        r=r,
        ts=ts_late,
        b_r=b_r,
        b_p=b_p,
        channel_key=ck,
        grad_rms=0.0005,
        grad_max=0.0010,
        barrier_fwd=14.0,
        k_idx=0,  # Even at K=1 on another arm, must NOT replace token 1's representative!
    )

    # Baseline: only Token 1 with K=1 (early)
    d_prefix1 = tmp_path / "prefix1"
    d_prefix1.mkdir()
    _write_anon(d_prefix1, "v4_blind", "aaaa11110001", [c_early])
    res1 = pipe_mod.build_blind_queue(anon_dir=d_prefix1, split_name="v4_blind", out_dir=tmp_path / "out1")
    q1 = json.loads(Path(res1["queue_path"]).read_text(encoding="utf-8"))
    assert res1["dedup_scope_effective"] == "per_token"
    assert len(q1["candidates"]) == 1
    rep_early_uuid = q1["candidates"][0]["candidate_uuid"]
    rep_early_grms = q1["candidates"][0]["gfn2_grad_rms_eh_bohr"]
    assert abs(rep_early_grms - 0.0060) < 1e-12

    # Case A: Same arm adds K=4 lower-gradient proposal within 0.05 Å -> K=1 representative stays FROZEN!
    d_same = tmp_path / "same_arm_k4"
    d_same.mkdir()
    _write_anon(d_same, "v4_blind", "aaaa11110001", [c_early, c_late_same_arm])
    res_same = pipe_mod.build_blind_queue(anon_dir=d_same, split_name="v4_blind", out_dir=tmp_path / "out_same")
    q_same = json.loads(Path(res_same["queue_path"]).read_text(encoding="utf-8"))
    assert len(q_same["candidates"]) == 1
    assert q_same["candidates"][0]["candidate_uuid"] == rep_early_uuid
    assert abs(q_same["candidates"][0]["gfn2_grad_rms_eh_bohr"] - 0.0060) < 1e-12
    assert pipe_mod.aligned_heavy_atom_ts_rmsd(z, ts_early, np.asarray(q_same["candidates"][0]["ts_coords_ang"])) < 1e-10

    # Case B: Another arm adds lower-gradient proposal (at K=4 AND at K=1) -> Token 1's representative stays FROZEN!
    d_cross = tmp_path / "cross_arm"
    d_cross.mkdir()
    _write_anon(d_cross, "v4_blind", "aaaa11110001", [c_early])
    _write_anon(d_cross, "v4_blind", "bbbb22220002", [c_other_arm_lowgrad])
    res_cross = pipe_mod.build_blind_queue(anon_dir=d_cross, split_name="v4_blind", out_dir=tmp_path / "out_cross")
    q_cross = json.loads(Path(res_cross["queue_path"]).read_text(encoding="utf-8"))
    m_cross = json.loads(Path(res_cross["membership_path"]).read_text(encoding="utf-8"))
    assert len(q_cross["candidates"]) == 2
    tok1_uuids = {m["candidate_uuid"] for m in m_cross["token_to_members"]["aaaa11110001"]}
    assert tok1_uuids == {rep_early_uuid}
    tok1_cand = next(c for c in q_cross["candidates"] if c["candidate_uuid"] == rep_early_uuid)
    assert abs(tok1_cand["gfn2_grad_rms_eh_bohr"] - 0.0060) < 1e-12

    # Case C: Post-hoc decode guard catches retroactive K=4 / cross-arm replacement even on legacy cross_token queue
    split_npz = tmp_path / "split.npz"
    pids, geoms = _make_split_npz(split_npz, n_parents=2)
    z0, r0, ts0, br0, bp0 = geoms[pids[0]]
    ts0_late = ts0.copy()
    ts0_late[1, 0] += 0.030
    ts0_late -= ts0_late.mean(axis=0, keepdims=True)
    assert 0.005 < pipe_mod.aligned_heavy_atom_ts_rmsd(z0, ts0, ts0_late) <= 0.05

    c_a_legacy = _make_cand(
        reactant_id=pids[0], z=z0, r=r0, ts=ts0, b_r=br0, b_p=bp0,
        channel_key=ck, grad_rms=0.0060, grad_max=0.0120, k_idx=None,
    )
    c_d_legacy = _make_cand(
        reactant_id=pids[0], z=z0, r=r0, ts=ts0_late, b_r=br0, b_p=bp0,
        channel_key=ck, grad_rms=0.0005, grad_max=0.0010, k_idx=None,
    )
    d_leg = tmp_path / "legacy_anon"
    runs_leg = tmp_path / "legacy_runs"
    d_leg.mkdir()
    ap_a, sha_a = _write_anon(d_leg, "v4_blind", "1111aaaa0001", [c_a_legacy])
    ap_d, sha_d = _write_anon(d_leg, "v4_blind", "2222bbbb0002", [c_d_legacy])
    _write_key(
        runs_leg, "A_kekule_zs", "A_kekule_zs", "A", "v4_blind", ap_a, sha_a,
        {c_a_legacy["candidate_uuid"]: {"arm": "A", "seed": 42, "reactant_id": pids[0], "canonical_channel_key": ck, "k_index": 0, "parent_rank": 0}},
    )
    _write_key(
        runs_leg, "D1_v4", "D1_v4", "D1_v4", "v4_blind", ap_d, sha_d,
        {c_d_legacy["candidate_uuid"]: {"arm": "D1_v4", "seed": 42, "reactant_id": pids[0], "canonical_channel_key": ck, "k_index": 3, "parent_rank": 0}},
    )
    res_leg = pipe_mod.build_blind_queue(
        anon_dir=d_leg,
        split_name="v4_blind",
        out_dir=tmp_path / "out_leg",
        prefix_freeze=False,
        dedup_scope="cross_token",
    )
    # Fail-closed check: prefix_freeze=True MUST refuse exports missing k_idx!
    with pytest.raises(ValueError, match="prefix_freeze=True requires explicit 'k_idx'"):
        pipe_mod.build_blind_queue(
            anon_dir=d_leg,
            split_name="v4_blind",
            out_dir=tmp_path / "out_leg_fail",
            prefix_freeze=True,
        )
    q_leg = json.loads(Path(res_leg["queue_path"]).read_text(encoding="utf-8"))
    assert len(q_leg["candidates"]) == 1
    u_merged = q_leg["candidates"][0]["candidate_uuid"]

    verdicts_p = tmp_path / "leg_verdicts.json"
    v_sha = pipe_mod.atomic_write_json(
        verdicts_p,
        {
            "schema": audit_mod.ANON_VERDICTS_SCHEMA,
            "track": "gpu4pyscf",
            "queue_sha256": res_leg["queue_sha256"],
            "cross_fallback_allowed": False,
            "dry_run": False,
            "budget_exhausted": False,
            "n_verdicts": 1,
            "verdicts": [
                {
                    "candidate_uuid": u_merged,
                    "reactant_id": pids[0],
                    "passed_full_certification": True,
                    "rerouted_certified": False,
                    "budget_exhausted": False,
                    "failure_reason": None,
                    "dft_channel_key": ck,
                    "dft_barrier_fwd_kcal": 18.0,
                    "dft_barrier_rev_kcal": 24.0,
                    "dft_reaction_energy_kcal": -6.0,
                    "ts_nu1_cm1": -620.0,
                    "engine_track": "gpu4pyscf",
                }
            ],
        },
    )
    rep = pipe_mod.decode_blind_verdicts(
        verdicts_json=verdicts_p,
        verdicts_sha256=v_sha,
        membership_json=Path(res_leg["membership_path"]),
        runs_dir=runs_leg,
        split_npz=split_npz,
        out_json=tmp_path / "decoded_leg.json",
        n_boot=500,
    )
    # D1_v4 (the true representative at K=4) gets credited at K=4, NOT at K=2
    assert rep["arms"]["D1_v4"]["metrics_by_k"]["K=2"]["ge1_count"] == 0
    assert rep["arms"]["D1_v4"]["metrics_by_k"]["K=4"]["ge1_count"] == 1
    # A_kekule_zs MUST NOT be retroactively credited with D1_v4@K=4's geometry!
    assert rep["arms"]["A_kekule_zs"]["metrics_by_k"]["K=2"]["ge1_count"] == 0
    assert rep["arms"]["A_kekule_zs"]["metrics_by_k"]["K=4"]["ge1_count"] == 0
    assert rep["prefix_contamination_audit"]["contaminated"] is True
    assert rep["prefix_contamination_audit"]["n_retroactive_k_leaks"] >= 1
    assert rep["prefix_contamination_audit"]["n_cross_arm_rep_replacements"] >= 1


# ---------------------------------------------------------------------------
# 2. PR #15 P0-1: Missingness/Coverage Verdict Guard -> INCONCLUSIVE_UNDERCOVERED
# ---------------------------------------------------------------------------


def _make_arm_eval_inputs(
    parent_ids: list[str],
    hits: set[str],
    missing: set[str],
    audited: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    aud_set = audited if audited is not None else (set(parent_ids) - missing)
    per_parent: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for p in parent_ids:
        h = p in hits
        m = p in missing
        a = p in aud_set
        per_parent.append(
            {
                "reactant_id": p,
                "n_unique_channels": 1 if h else 0,
                "has_ge_1": h,
                "has_ge_2": False,
                "has_low_barrier_40": h,
                "has_low_barrier_30": h,
                "min_dft_barrier_fwd_kcal": 20.0 if h else None,
                "n_unique_channels_incl_rerouted": 1 if h else 0,
                "has_ge_1_incl_rerouted": h,
                "has_ge_2_incl_rerouted": False,
                "has_low_barrier_40_incl_rerouted": h,
                "has_low_barrier_30_incl_rerouted": h,
                "min_dft_barrier_fwd_incl_rerouted_kcal": 20.0 if h else None,
            }
        )
        details[p] = {
            "n_unique_channels": 1 if h else 0,
            "n_audited": 1 if a else 0,
            "n_passed": 1 if h else 0,
            "n_failed": 1 if (a and not h) else 0,
            "n_budget_exhausted": 1 if m else 0,
            "n_unaudited": 0,
            "n_prefix_contaminated": 0,
        }
    return {"per_parent": per_parent}, details


def test_p0_1_missingness_coverage_verdict_guard() -> None:
    pids = [f"R{i:02d}" for i in range(32)]

    # Case 1: PR #15 Track-B 1-parent flip sensitivity on PIVOT_INIT EVEN WHEN coverage is 31/32 (96.9% >= 80%)!
    # A hits {R00, R01, R02}, D0 hits {R00, R01, R03}; only R04 is missing for D0.
    # Observed D0 - A = 0, CI95 upper bound = +3/32 = +0.09375 <= 0.10 -> raw PIVOT_INIT,
    # BUT flipping that single missing parent R04 for D0 pushes CI95 upper bound to +4/32 = +0.125 > 0.10!
    blk_a, det_a = _make_arm_eval_inputs(pids, hits={"R00", "R01", "R02"}, missing=set())
    blk_d, det_d = _make_arm_eval_inputs(pids, hits={"R00", "R01", "R03"}, missing={"R04"})
    comp_d_a = pipe_mod._compare_arms_at_k("A", blk_a, "D0", blk_d, parent_ids=pids, n_boot=4000, seed=2026, k_label="K=4")
    v1 = pipe_mod.compute_coverage_and_verdict(
        arm_list=["A", "D0"],
        baseline_arm="A",
        segad_arm="Classical_SE_GAD",
        parent_ids=pids,
        primary_parent_details={"A": det_a, "D0": det_d},
        arms_primary_blocks={"A": blk_a, "D0": blk_d},
        paired_primary={"vs_baseline": {"D0": comp_d_a}},
        primary_k=4,
        delta_eq=0.10,
        min_joint_coverage_frac=0.80,
        n_boot=4000,
        seed=2026,
    )
    assert v1["raw_verdict"] == "PIVOT_INIT"
    assert v1["undercovered"] is False
    assert v1["joint_audited_parents"] == 31
    assert v1["missing_parents"] == ["R04"]
    assert v1["one_parent_flip_reverses_verdict"] is True
    assert v1["worst_case_flip_sensitive"] is True
    assert v1["verdict"] == "INCONCLUSIVE_UNDERCOVERED"
    assert v1["verdict_downgraded_for_coverage"] is True

    # Case 2: PR #15 coverage() counterexample — E has 8 audited passes, A has 32 budget_exhausted ->
    # raw GO_RL_GAIN MUST be refused with INCONCLUSIVE_UNDERCOVERED!
    blk_a2, det_a2 = _make_arm_eval_inputs(pids, hits=set(), missing=set(pids), audited=set())
    blk_e2, det_e2 = _make_arm_eval_inputs(
        pids, hits=set(pids[:8]), missing=set(pids[8:]), audited=set(pids[:8])
    )
    comp_e_a = pipe_mod._compare_arms_at_k("A", blk_a2, "E", blk_e2, parent_ids=pids, n_boot=4000, seed=2026, k_label="K=4")
    v2 = pipe_mod.compute_coverage_and_verdict(
        arm_list=["A", "E"],
        baseline_arm="A",
        segad_arm="Classical_SE_GAD",
        parent_ids=pids,
        primary_parent_details={"A": det_a2, "E": det_e2},
        arms_primary_blocks={"A": blk_a2, "E": blk_e2},
        paired_primary={"vs_baseline": {"E": comp_e_a}},
        primary_k=4,
        delta_eq=0.10,
        min_joint_coverage_frac=0.80,
        n_boot=4000,
        seed=2026,
    )
    assert v2["raw_verdict"] == "GO_RL_GAIN"
    assert v2["joint_audited_parents"] == 0
    assert len(v2["missing_parents"]) == 32
    assert v2["undercovered"] is True
    assert v2["worst_case_flip_sensitive"] is True
    assert v2["verdict"] == "INCONCLUSIVE_UNDERCOVERED"

    # Case 3: Complete audit (0 missing parents, 32/32 jointly audited) with clear gain -> definitive GO_NFT_GAIN!
    blk_a3, det_a3 = _make_arm_eval_inputs(pids, hits=set(pids[:4]), missing=set())
    blk_h3, det_h3 = _make_arm_eval_inputs(pids, hits=set(pids[:20]), missing=set())
    comp_h_a = pipe_mod._compare_arms_at_k("A", blk_a3, "H_NFT_D1", blk_h3, parent_ids=pids, n_boot=4000, seed=2026, k_label="K=4")
    v3 = pipe_mod.compute_coverage_and_verdict(
        arm_list=["A", "H_NFT_D1"],
        baseline_arm="A",
        segad_arm="Classical_SE_GAD",
        parent_ids=pids,
        primary_parent_details={"A": det_a3, "H_NFT_D1": det_h3},
        arms_primary_blocks={"A": blk_a3, "H_NFT_D1": blk_h3},
        paired_primary={"vs_baseline": {"H_NFT_D1": comp_h_a}},
        primary_k=4,
        delta_eq=0.10,
        min_joint_coverage_frac=0.80,
        n_boot=4000,
        seed=2026,
    )
    assert v3["joint_audited_parents"] == 32
    assert v3["missing_parents"] == []
    assert v3["undercovered"] is False
    assert v3["worst_case_flip_sensitive"] is False
    assert v3["verdict"] == "GO_NFT_GAIN"
    assert v3["verdict_downgraded_for_coverage"] is False


# ---------------------------------------------------------------------------
# 3. PR #15 P1-6 (--manifest validation) & P1-7 (n_star_hit_parents vs n_star_input_parents)
# ---------------------------------------------------------------------------


def test_p1_6_manifest_validation_and_p1_7_n_star_units(tmp_path: Path) -> None:
    # P1-7: Verify exact PR #15 unit separation (hit parents vs input parents)
    ns = pipe_mod.compute_breakeven_n_star(
        baseline_arm="A",
        arm_tag="C",
        primary_k=4,
        n_parents=32,
        c_train_ef_calls=44_902,
        ref_test_ef_calls=10_013,
        arm_test_ef_calls=10_000,
        ref_ge1_count=3,
        arm_ge1_count=3,
    )
    assert "n_star_hit_parents" in ns and "n_star_input_parents" in ns
    assert "n_star_parents" not in ns
    assert ns["n_star_hit_parents"] == pytest.approx(44_902 * 3 / 13.0)
    assert ns["n_star_input_parents"] == pytest.approx(44_902 * 32 / 13.0)
    assert ns["n_star_input_parents"] / ns["n_star_hit_parents"] == pytest.approx(32.0 / 3.0)

    # P1-6: End-to-end --manifest validation in decode_blind_verdicts (accepts valid blind_test, rejects rl_pool role)
    split_npz = tmp_path / "v4_radical_blind_test.npz"
    pids, geoms = _make_split_npz(split_npz, n_parents=2)
    split_sha = pipe_mod.file_sha256(split_npz)

    manifest_path = tmp_path / "manifest.json"
    pipe_mod.atomic_write_json(
        manifest_path,
        {
            "schema": "rxnrlvr-v4-radical-splits/v1",
            "dry_run": False,
            "v4_gate_pass": True,
            "gate_failures": [],
            "splits": {
                "v4_radical_blind_test": {"path": str(split_npz), "sha256": split_sha, "n_records": 2},
                "v4_radical_rl_pool": {"path": str(tmp_path / "v4_radical_rl_pool.npz"), "sha256": "b" * 64, "n_records": 2},
            },
        },
    )

    z0, r0, ts0, br0, bp0 = geoms[pids[0]]
    ck = hashlib.sha256(b"p16_chan").hexdigest()[:24]
    c0 = _make_cand(
        reactant_id=pids[0], z=z0, r=r0, ts=ts0, b_r=br0, b_p=bp0, channel_key=ck, grad_rms=0.001, k_idx=0
    )
    anon_dir = tmp_path / "anon"
    runs_dir = tmp_path / "runs"
    anon_dir.mkdir()
    ap, asha = _write_anon(anon_dir, "v4_blind", "aaaa12345678", [c0])
    _write_key(
        runs_dir, "A_kekule_zs", "A_kekule_zs", "A", "v4_blind", ap, asha,
        {c0["candidate_uuid"]: {"arm": "A", "seed": 42, "reactant_id": pids[0], "canonical_channel_key": ck, "k_index": 0, "parent_rank": 0}},
        train_calls=0, eval_calls=100,
    )
    res_q = pipe_mod.build_blind_queue(anon_dir=anon_dir, split_name="v4_blind", out_dir=tmp_path / "q")
    q_obj = json.loads(Path(res_q["queue_path"]).read_text(encoding="utf-8"))
    verdicts_p = tmp_path / "v.json"
    v_sha = pipe_mod.atomic_write_json(
        verdicts_p,
        {
            "schema": audit_mod.ANON_VERDICTS_SCHEMA,
            "track": "gpu4pyscf",
            "queue_sha256": res_q["queue_sha256"],
            "cross_fallback_allowed": False,
            "dry_run": False,
            "budget_exhausted": False,
            "n_verdicts": 1,
            "verdicts": [
                {
                    "candidate_uuid": q_obj["candidates"][0]["candidate_uuid"],
                    "reactant_id": pids[0],
                    "passed_full_certification": True,
                    "budget_exhausted": False,
                    "dft_channel_key": ck,
                    "dft_barrier_fwd_kcal": 20.0,
                    "engine_track": "gpu4pyscf",
                }
            ],
        },
    )

    # Valid blind_test manifest passes
    rep = pipe_mod.decode_blind_verdicts(
        verdicts_json=verdicts_p,
        verdicts_sha256=v_sha,
        membership_json=Path(res_q["membership_path"]),
        runs_dir=runs_dir,
        split_npz=split_npz,
        out_json=tmp_path / "dec_ok.json",
        manifest_json=manifest_path,
        manifest_expected_role="blind_test",
        n_boot=200,
    )
    assert rep["manifest_validation"]["valid"] is True
    assert "n_star_hit_parents" in rep["arms"]["A_kekule_zs"]["breakeven_n_star"]
    assert "n_star_input_parents" in rep["arms"]["A_kekule_zs"]["breakeven_n_star"]

    # Wrong expected_role (e.g. rl_pool instead of blind_test) fails closed
    with pytest.raises(ValueError, match="role mismatch"):
        pipe_mod.decode_blind_verdicts(
            verdicts_json=verdicts_p,
            verdicts_sha256=v_sha,
            membership_json=Path(res_q["membership_path"]),
            runs_dir=runs_dir,
            split_npz=split_npz,
            out_json=tmp_path / "dec_bad.json",
            manifest_json=manifest_path,
            manifest_expected_role="rl_pool",
            n_boot=200,
        )


# ---------------------------------------------------------------------------
# 4. PR #15 P0-3: v3_2_blind_dft_audit truncated Lanczos curvature_unconfirmed gate
# ---------------------------------------------------------------------------


def test_p0_3_v3_2_blind_dft_audit_truncated_lanczos_curvature_unconfirmed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exact PR #15 10-atom (d_int=24) quadratic potential with TWO negative modes (-800, -120 cm^-1)
    n = 10
    z = np.array([6] * n, dtype=np.int32)
    x0 = np.random.default_rng(42).normal(size=(n, 3)) * 2.0
    masses = atomic_masses_au(z)
    q = project_tr_rot_basis(x0 * BOHR_PER_ANGSTROM, masses)
    assert q.shape[1] == 24
    freq = np.array([-800.0, *range(200, 2400, 100), -120.0], dtype=np.float64)
    eig = np.sign(freq) * (freq / AU_TO_CM1) ** 2
    b = q * np.sqrt(masses).repeat(3)[:, None]
    h = (b * eig) @ b.T

    class _QuadraticTrackB(HarmonicSaddleMockOracle):
        name = "mock_generativeqc"
        engine_track = "generativeqc"
        supports_open_shell = True
        is_non_circular_auditor = True

        def __init__(self) -> None:
            self.total_calls = 0
            self.n_hessian_calls = 0
            self.n_hvp_calls = 0
            self.n_cache_hits = 0
            self.capabilities = OracleCapabilities(
                name=self.name,
                supported_elements=frozenset({1, 6, 7, 8}),
                supports_open_shell=True,
                supports_charged=True,
                supports_electronic_features=False,
                variational_forces=True,
                is_non_circular_auditor=True,
                supports_analytic_hessian=False,
                supports_analytic_hvp=False,
                engine_track="generativeqc",
            )

        def _eval_single(self, x: np.ndarray):
            dx = (x - x0).flatten() * BOHR_PER_ANGSTROM
            return float(dx @ h @ dx / 2.0), (-h @ dx).reshape(n, 3)

    cand = {
        "candidate_uuid": "00000000-0000-4000-8000-000000000042",
        "reactant_id": "quad_10atom",
        "atomic_numbers": z.tolist(),
        "charge": 0.0,
        "uhf": 0,
        "r_coords_ang": x0.tolist(),
        "ts_coords_ang": x0.tolist(),
        "v1_mw_unit": q[:, 0].reshape(n, 3).tolist(),
    }

    # Truncated Lanczos m=10 < d_int=24: masks -120 cm^-1 -> MUST fail closed with curvature_unconfirmed=True!
    v_trunc = audit_mod.audit_single_candidate(
        _QuadraticTrackB(),
        cand,
        expected_track="generativeqc",
        priority_rank=0,
        shard_idx=0,
        hessian_method="lanczos",
        lanczos_m=10,
        max_prfo_steps=5,
    )
    assert v_trunc["curvature_unconfirmed"] is True
    assert v_trunc["ts_is_index1"] is False
    assert v_trunc["passed_full_certification"] is False
    assert v_trunc["failure_reason"] == "curvature_unconfirmed"
    assert v_trunc["bidirectional_endpoint_connectivity_label"] == "not_run_curvature_unconfirmed"

    # Full-space Lanczos m=24 == d_int=24: exposes true second imaginary mode (-120 cm^-1) -> confirmed non-index1!
    v_full = audit_mod.audit_single_candidate(
        _QuadraticTrackB(),
        cand,
        expected_track="generativeqc",
        priority_rank=0,
        shard_idx=0,
        hessian_method="lanczos",
        lanczos_m=24,
        max_prfo_steps=5,
    )
    assert v_full["curvature_unconfirmed"] is False
    assert v_full["ts_is_index1"] is False
    assert v_full["passed_full_certification"] is False
    assert v_full["failure_reason"] == "ts_nu2_not_positive"

    # Endpoint truncated Lanczos (m < d_int with positive nu1 > 0) MUST also fail closed with curvature_unconfirmed!
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    z4 = rec.atomic_numbers
    n4 = len(z4)
    ora4 = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    ora4.engine_track = "generativeqc"  # type: ignore[attr-defined]
    ora4.capabilities = OracleCapabilities(
        name="mock_gqc4",
        supported_elements=frozenset({1, 6, 7, 8}),
        supports_open_shell=True,
        supports_charged=True,
        supports_electronic_features=False,
        variational_forces=True,
        is_non_circular_auditor=True,
        engine_track="generativeqc",
    )
    cand4 = {
        "candidate_uuid": "00000000-0000-4000-8000-000000000043",
        "reactant_id": "synth_ep",
        "atomic_numbers": z4.tolist(),
        "charge": float(rec.charge),
        "uhf": int(rec.uhf),
        "r_coords_ang": rec.r_coords_ang.tolist(),
        "ts_coords_ang": rec.ts_coords_ang.tolist(),
        "p_coords_ang": rec.p_coords_ang.tolist(),
    }
    good_ts = PRFOResult(
        converged=True,
        is_index1_saddle=True,
        coords_ang=rec.ts_coords_ang,
        energy_eh=-10.0,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=-500.0,
        nu2_cm1=120.0,
        n_imag=1,
        freqs_cm1=np.array([-500.0, 120.0, 200.0, 300.0, 400.0, 500.0]),
        evals_int=np.array([-1e-5, 1e-6, 2e-6, 3e-6, 4e-6, 5e-6]),
        evecs_mw=np.eye(3 * n4, 6),
        steps_done=1,
        oracle_calls=2,
        spin_contamination=0.0,
    )
    mol_r4 = MoleculeInput(z4, rec.r_coords_ang, charge=float(rec.charge), uhf=int(rec.uhf))
    mol_p4 = MoleculeInput(z4, rec.p_coords_ang, charge=float(rec.charge), uhf=int(rec.uhf))
    monkeypatch.setattr(audit_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (good_ts, "fd_central"))
    monkeypatch.setattr(
        audit_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: ((mol_r4, -10.02, 1.0e-4, 4), (mol_p4, -10.03, 1.0e-4, 4)),
    )
    # Truncated Lanczos endpoint returns only 2 < d_int=6 positive frequencies!
    monkeypatch.setattr(
        audit_mod,
        "compute_hessian_mw_for_oracle",
        lambda *a, **kw: (None, np.array([1e-6, 2e-6]), np.eye(3 * n4, 2), np.array([80.0, 150.0]), True, 4, "lanczos_fd_hvp", 0.0),
    )
    v_ep_trunc = audit_mod.audit_single_candidate(
        ora4,
        cand4,
        expected_track="generativeqc",
        priority_rank=0,
        shard_idx=0,
        hessian_method="lanczos",
        lanczos_m=2,
    )
    assert v_ep_trunc["curvature_unconfirmed"] is True
    assert v_ep_trunc["r_is_minimum"] is False
    assert v_ep_trunc["passed_full_certification"] is False
    assert v_ep_trunc["failure_reason"] == "curvature_unconfirmed"


# ---------------------------------------------------------------------------
# 5. v4_1_train_and_eval.py fixes: stationary tol, non-V4 anchor weight, arm_tag, DEFAULT_RL_POOL, --manifest
# ---------------------------------------------------------------------------


def test_v4_1_stationary_tol_anchor_weight_arm_tag_default_pool_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rxnrlvr.models.flow import ConservedSaddleConfig, ConservedSaddleFlow
    from rxnrlvr.rlvr.trainer import save_checkpoint

    v41_mod = _load_script_module("v4_1_train_eval_fixes_mod", "scripts/v4_1_train_and_eval.py")

    # 1. DEFAULT_RL_POOL points to frozen_v4/v4_radical_rl_pool.npz
    assert v41_mod.DEFAULT_RL_POOL.parts[-2:] == ("frozen_v4", "v4_radical_rl_pool.npz")

    recs = make_synthetic_dataset(2, seed=3)
    se_recs = [r.strip_targets_for_single_ended() for r in recs]
    rl_npz = tmp_path / "v4_radical_rl_pool.npz"
    blind_npz = tmp_path / "v4_radical_blind_test.npz"
    save_records_npz(se_recs[:1], rl_npz, single_ended_only=True)
    save_records_npz(se_recs[1:], blind_npz, single_ended_only=True)

    cfg_m = ConservedSaddleConfig(hidden_dim=16, n_layers=1, n_rbf=8, mode="single_ended")
    ckpt_path = save_checkpoint(tmp_path / "init.pt", ConservedSaddleFlow(cfg_m))

    # 2. Spy on MatrixFreeSaddleVerifier to verify CLI --stationary-grad-{rms,max}-tol are forwarded
    captured_verifiers: list[Any] = []
    orig_ver_cls = v41_mod.MatrixFreeSaddleVerifier

    def _spy_ver(*a: Any, **kw: Any):
        v = orig_ver_cls(*a, **kw)
        captured_verifiers.append(v)
        return v

    monkeypatch.setattr(v41_mod, "MatrixFreeSaddleVerifier", _spy_ver)

    # 3. Non-V4 arms (B, D1, E) MUST honor --t1x-anchor-weight on BOTH anchor_loss_weight and t1x_anchor_weight,
    #    and omitting --t1x-anchor-weight must preserve arm presets (0.15 for V3 arms, 0.05 for V4 arms).
    #    Run real training on B once (verifying full end-to-end trainer+verifier loop) and stub the inner
    #    train loop on D1/E/G_NFT to keep runtime crisp without sacrificing config/verifier coverage.
    orig_train_fn = v41_mod.SingleEndedRLVRTrainer.train_single_ended_rlvr

    def _fast_stub_train(self_tr: Any, *a: Any, **kw: Any) -> dict[str, Any]:
        return {
            "total_oracle_calls": 0,
            "iterations_completed": 1,
            "elite_buffer_size": 0,
            "n_mixed_non_one_r_pos_adv": 0,
            "n_stationary_one_r": 0,
            "max_all_fail_non_one_r_pos_adv_frac": 0.0,
            "cumulative_status_counts": {k: 0 for k in v41_mod.ALL_STATUS_KEYS},
            "history": [],
            "milestone_checkpoints": [],
        }

    for arm_name in ("B", "D1", "E"):
        if arm_name != "B":
            monkeypatch.setattr(v41_mod.SingleEndedRLVRTrainer, "train_single_ended_rlvr", _fast_stub_train)
        out_dir = tmp_path / f"run_{arm_name}"
        rc = v41_mod.run(
            [
                "--arm", arm_name,
                "--oracle", "mock",
                "--init-ckpt", str(ckpt_path),
                "--rl-pool", str(rl_npz),
                "--rl-iterations", "1",
                "--reactants-per-iter", "1",
                "--group-size", "2",
                "--t1x-anchor-weight", "0.275",
                "--stationary-grad-rms-tol", "0.0011",
                "--stationary-grad-max-tol", "0.0029",
                "--n-lanczos", "2",
                "--gad-steps-train", "2",
                "--irc-steps", "4",
                "--irc-lbfgs-finish-steps", "0",
                "--max-train-oracle-calls", "5000",
                "--save-milestones", "",
                "--out-dir", str(out_dir),
                "--device", "cpu",
            ]
        )
        assert rc == 0
        summ = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summ["train_config"]["anchor_loss_weight"] == pytest.approx(0.275)
        assert summ["train_config"]["t1x_anchor_weight"] == pytest.approx(0.275)
        assert captured_verifiers[-1].stationary_grad_rms_tol == pytest.approx(0.0011)
        assert captured_verifiers[-1].stationary_grad_max_tol == pytest.approx(0.0029)
        wk = captured_verifiers[-1].to_worker_kwargs()
        assert wk["stationary_grad_rms_tol"] == pytest.approx(0.0011)
        assert wk["stationary_grad_max_tol"] == pytest.approx(0.0029)

    # Default (no --t1x-anchor-weight): V3 arm B preserves 0.15, V4 arm G_NFT preserves 0.05
    for arm_name, expected_w in (("B", 0.15), ("G_NFT", 0.05)):
        out_def = tmp_path / f"run_default_anchor_{arm_name}"
        assert (
            v41_mod.run(
                [
                    "--arm", arm_name,
                    "--oracle", "mock",
                    "--init-ckpt", str(ckpt_path),
                    "--rl-pool", str(rl_npz),
                    "--rl-iterations", "1",
                    "--reactants-per-iter", "1",
                    "--group-size", "2",
                    "--n-lanczos", "2",
                    "--gad-steps-train", "2",
                    "--irc-steps", "4",
                    "--irc-lbfgs-finish-steps", "0",
                    "--max-train-oracle-calls", "5000",
                    "--save-milestones", "",
                    "--out-dir", str(out_def),
                    "--device", "cpu",
                ]
            )
            == 0
        )
        summ_def = json.loads((out_def / "summary.json").read_text(encoding="utf-8"))
        assert summ_def["train_config"]["anchor_loss_weight"] == pytest.approx(expected_w)
        assert summ_def["train_config"]["t1x_anchor_weight"] == pytest.approx(expected_w)
    monkeypatch.setattr(v41_mod.SingleEndedRLVRTrainer, "train_single_ended_rlvr", orig_train_fn)

    # 4. --tag populates "arm_tag" inside anon_mapping_key_<split>.json
    out_tag = tmp_path / "run_tagged_dir"
    anon_dir = tmp_path / "anon_export"
    rc_tag = v41_mod.run(
        [
            "--arm", "A",
            "--eval-only",
            "--tag", "A_kekule_zs_custom",
            "--oracle", "mock",
            "--init-ckpt", str(ckpt_path),
            "--eval-splits", f"v4_blind={blind_npz}",
            "--eval-k", "1",
            "--eval-n-ode-steps", "2",
            "--gad-steps-eval", "2",
            "--n-lanczos", "2",
            "--irc-steps", "4",
            "--out-dir", str(out_tag),
            "--export-anon-dir", str(anon_dir),
            "--device", "cpu",
        ]
    )
    assert rc_tag == 0
    key_payload = json.loads((out_tag / "anon_mapping_key_v4_blind.json").read_text(encoding="utf-8"))
    assert key_payload["arm_tag"] == "A_kekule_zs_custom"
    assert key_payload["arm"] == "A"

    # 5. Optional --manifest runtime split-role validation blocks loading blind_test as --rl-pool
    manifest_p = tmp_path / "splits_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema": "rxnrlvr-v4-radical-splits/v1",
                "dry_run": False,
                "v4_gate_pass": True,
                "gate_failures": [],
                "splits": {
                    "v4_radical_rl_pool": {"path": str(rl_npz), "sha256": v41_mod.file_sha256(rl_npz), "n_records": 1},
                    "v4_radical_blind_test": {"path": str(blind_npz), "sha256": v41_mod.file_sha256(blind_npz), "n_records": 1},
                },
            }
        ),
        encoding="utf-8",
    )
    # Valid rl_pool + blind_test passes dry-run
    assert (
        v41_mod.run(
            [
                "--arm", "G_NFT",
                "--oracle", "mock",
                "--init-ckpt", str(ckpt_path),
                "--rl-pool", str(rl_npz),
                "--eval-splits", f"v4_blind={blind_npz}",
                "--manifest", str(manifest_p),
                "--dry-run",
            ]
        )
        == 0
    )
    # Accidentally passing blind_npz as --rl-pool fails closed!
    with pytest.raises(ValueError, match="role mismatch"):
        v41_mod.run(
            [
                "--arm", "G_NFT",
                "--oracle", "mock",
                "--init-ckpt", str(ckpt_path),
                "--rl-pool", str(blind_npz),
                "--manifest", str(manifest_p),
                "--dry-run",
            ]
        )


# ---------------------------------------------------------------------------
# 6. v4_0_optts_solver_bench.py fixes: OMP hard clamp, 11-field resume guard, require_single_ended
# ---------------------------------------------------------------------------


def test_v4_0_optts_solver_bench_omp_clamp_resume_guard_and_single_ended(tmp_path: Path) -> None:
    # 1. Hard OMP_NUM_THREADS=1 clamp overrides Slurm-inherited OMP_NUM_THREADS=64
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    env["OMP_NUM_THREADS"] = "64"
    env["OPENBLAS_NUM_THREADS"] = "32"
    env["MKL_NUM_THREADS"] = "16"
    code = (
        "import importlib.util, os\n"
        f"spec = importlib.util.spec_from_file_location('b', {str(REPO_ROOT / 'scripts' / 'v4_0_optts_solver_bench.py')!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "print(os.environ['OMP_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'], os.environ['MKL_NUM_THREADS'], os.environ['NUMEXPR_NUM_THREADS'])\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("1 1 1 1")

    # 2. Expanded --resume fingerprint validation checks all 11 protocol fields fail-closed
    ap = bench_mod.build_arg_parser()
    base_args = ap.parse_args(["--mode", "dft_replay"])
    base_fp = bench_mod._make_replay_resume_fingerprint(base_args)
    expected_keys = {
        "density_fit",
        "endpoint_optimizer",
        "max_prfo_steps",
        "connectivity_steps",
        "xc",
        "basis",
        "grid_level",
        "grid_response",
        "seed_target_mode",
        "final_hessian_on_fail",
        "certify_rerouted_endpoints",
    }
    assert expected_keys.issubset(base_fp.keys())

    prog = tmp_path / "progress.jsonl"
    prog.write_text(
        json.dumps(
            {
                "solver": "geometric_tric",
                "candidate_uuid": "u0",
                "budget_exhausted": False,
                "density_fit": False,
                "resume_fingerprint": base_fp,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = bench_mod._load_replay_resume_progress(prog, base_fp)
    assert ("geometric_tric", "u0") in loaded

    # Mutating ANY of the 9 newly-added fields MUST raise ValueError on resume!
    mutations: list[tuple[str, Any]] = [
        ("max_prfo_steps", 40),
        ("connectivity_steps", 24),
        ("xc", "pbe0"),
        ("basis", "def2-tzvp"),
        ("grid_level", 3),
        ("grid_response", False),
        ("seed_target_mode", True),
        ("final_hessian_on_fail", True),
        ("certify_rerouted_endpoints", True),
    ]
    for field, val in mutations:
        mut_fp = dict(base_fp)
        mut_fp[field] = val
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            bench_mod._load_replay_resume_progress(prog, mut_fp)

    # Missing resume_fingerprint on live row also fails closed
    prog_legacy = tmp_path / "progress_legacy.jsonl"
    prog_legacy.write_text(
        json.dumps({"solver": "geometric_tric", "candidate_uuid": "u0", "density_fit": False}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing 'resume_fingerprint'"):
        bench_mod._load_replay_resume_progress(prog_legacy, base_fp)

    # 3. _build_xtb_proposals passes require_single_ended=True -> rejects target-bearing NPZ!
    recs_with_targets = make_synthetic_dataset(1, seed=9)
    leaky_npz = tmp_path / "leaky_dev.npz"
    save_records_npz(recs_with_targets, leaky_npz, single_ended_only=False)
    args_xtb = ap.parse_args(["--mode", "xtb_gad_sweep", "--dev-npz", str(leaky_npz)])
    with pytest.raises(ValueError, match="single-ended firewall"):
        bench_mod._build_xtb_proposals(args_xtb)


# ---------------------------------------------------------------------------
# 7. v4_2_certify_crn_dft.py fixes: skipped-row schema, max_hessian_calls guard,
#    root-reachable strict subgraph, and common-reference Eyring branching
# ---------------------------------------------------------------------------


def test_v4_2_certify_crn_dft_skipped_schema_hess_guard_subgraph_and_eyring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ap = crn_cert_mod.build_arg_parser()
    q_path = tmp_path / "crn_dft_queue_case.json"
    out_dir = tmp_path / "out_dft"

    # 1. Verify _budget_skipped_row populates ALL certified-row schema columns (superset of DFTFullCertification)
    ns = ap.parse_args(["--queue", str(q_path), "--out-dir", str(out_dir)])
    proto_sig = crn_cert_mod._protocol_signature(ns)
    sample_cand = {
        "priority_rank": 1,
        "step_id": "step_root_fail_1",
        "reactant_id": "rad_0",
        "r_key": "R_root",
        "p_key": "I_1",
        "channel_key": "ch_1",
        "is_dissociation": False,
        "gfn2_barrier_fwd_kcal": 22.5,
        "z": [6, 1, 8, 1],
        "charge": 0.0,
        "uhf": 0,
        "r_coords_ang": [[0.0, 0.0, 0.0]] * 4,
        "ts_coords_ang": [[0.0, 0.0, 0.0]] * 4,
        "p_coords_ang": [[0.0, 0.0, 0.0]] * 4,
    }
    skipped = crn_cert_mod._budget_skipped_row(sample_cand, proto_sig, "mock_gpu4pyscf")
    cert_dataclass_keys = set(DFTFullCertification.__dataclass_fields__.keys())
    extra_cert_keys = {
        "priority_rank",
        "reactant_id",
        "r_key",
        "p_key",
        "channel_key",
        "is_dissociation",
        "spin_assignment_status",
        "fragment_formulas",
        "reverse_step_id",
        "cofragment_energy_offset_eh",
        "gfn2_barrier_fwd_kcal",
        "dft_minus_gfn2_barrier_kcal",
        "density_fit",
        "protocol_signature",
        "finished_utc",
    }
    missing_cols = (cert_dataclass_keys | extra_cert_keys) - set(skipped.keys())
    assert missing_cols == set(), f"_budget_skipped_row missing columns: {sorted(missing_cols)}"
    assert skipped["priority_rank"] == 1
    assert skipped["bidirectional_endpoint_connectivity_label"] == "budget_exhausted"
    assert skipped["budget_exhausted"] is True

    # 2. Verify PR #16 root-reachable strict subgraph (0 reachable when root edges fail) +
    #    PR #16 common-reference Eyring (local 99.48% vs common-ref 51.14%) + max_hessian_calls pre-loop guard!
    # Construct 4 candidates:
    # - step_root_fail: R_root -> I_1 fails non_index1 (nu2=-25.9)
    # - step_5f_a & step_5f_b: disconnected downstream source I_1 -> P_a, P_b both pass strict,
    #   with dE_R = -3.084 kcal/mol, dE_TS = +0.027 kcal/mol (exact PR #16 graph_5f divergence!)
    # - step_hess_skip: skipped by pre-loop max_hessian_calls guard!
    e_r_a = -100.0
    e_r_b = e_r_a - (3.084 / HARTREE_TO_KCAL_MOL)
    e_ts_a = e_r_a + (20.0 / HARTREE_TO_KCAL_MOL)
    e_ts_b = e_ts_a + (0.027 / HARTREE_TO_KCAL_MOL)
    bar_a = float((e_ts_a - e_r_a) * HARTREE_TO_KCAL_MOL)
    bar_b = float((e_ts_b - e_r_b) * HARTREE_TO_KCAL_MOL)

    cands = [
        {**sample_cand, "priority_rank": 1, "step_id": "step_root_fail", "r_key": "R_root", "p_key": "I_1", "channel_key": "ch_r1"},
        {**sample_cand, "priority_rank": 2, "step_id": "step_5f_a", "r_key": "I_1", "p_key": "P_a", "channel_key": "ch_a"},
        {**sample_cand, "priority_rank": 3, "step_id": "step_5f_b", "r_key": "I_1", "p_key": "P_b", "channel_key": "ch_b"},
        {**sample_cand, "priority_rank": 4, "step_id": "step_hess_skip", "r_key": "I_1", "p_key": "P_c", "channel_key": "ch_c"},
    ]
    q_path.write_text(
        json.dumps(
            {
                "schema": "rxnrlvr-crn-dft-queue/v4",
                "label": "test_arm",
                "mode": "model",
                "reactant_id": "rad_0",
                "formula": "CH2O",
                "root_species_key": "R_root",
                "candidates": cands,
            }
        ),
        encoding="utf-8",
    )

    class _FakeOracle:
        name = "gpu4pyscf_mock"
        engine_track = "gpu4pyscf"
        cache_dir = None
        total_calls = 0
        n_hessian_calls = 0
        n_hvp_calls = 0
        hessian_gpu_sec = 0.0
        hvp_gpu_sec = 0.0
        n_cache_hits = 0
        capabilities = OracleCapabilities(
            name="gpu4pyscf_mock",
            supported_elements=frozenset({1, 6, 7, 8}),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            engine_track="gpu4pyscf",
        )

    fake_oracle = _FakeOracle()

    def _make_cert(step_id: str, *, passed: bool, e_ts: float, e_r: float, bar_f: float, nu2: float, reason: str | None):
        return DFTFullCertification(
            step_id=step_id,
            passed_full_certification=passed,
            optts_converged=True,
            ts_is_index1=passed,
            ts_nu1_cm1=-600.0,
            ts_nu2_cm1=nu2,
            ts_n_imag=1 if passed else 2,
            ts_grad_rms_meh=0.2,
            ts_grad_max_meh=0.5,
            ts_energy_eh=e_ts,
            ts_spin_contamination=0.0,
            irc_label="one_R" if passed else "not_run_non_index1",
            irc_connects_discovered_r=passed,
            irc_connects_discovered_p=passed,
            endpoint_a_key="I_1" if passed else "",
            endpoint_b_key="P" if passed else "",
            r_dft_energy_eh=e_r,
            p_dft_energy_eh=e_r - 0.01,
            r_min_nu1_cm1=50.0 if passed else None,
            p_min_nu1_cm1=60.0 if passed else None,
            r_is_minimum=passed,
            p_is_minimum=passed,
            dft_barrier_fwd_kcal=bar_f,
            dft_barrier_rev_kcal=bar_f + 5.0,
            dft_reaction_energy_kcal=-5.0,
            ts_coords_dft_ang=[[0.0, 0.0, 0.0]] * 4,
            r_coords_dft_ang=[[0.0, 0.0, 0.0]] * 4,
            p_coords_dft_ang=[[0.0, 0.0, 0.0]] * 4,
            dft_calls_optts_hess=5,
            dft_calls_irc_minima=5,
            total_dft_calls=10,
            wall_sec=0.1,
            bidirectional_endpoint_connectivity_label="one_R" if passed else "not_run_non_index1",
            engine_track="gpu4pyscf",
            engine_name="gpu4pyscf_mock",
            failure_reason=reason,
            curvature_unconfirmed=False,
        )

    called_ids: list[str] = []

    def _fake_certify(oracle_obj: Any, step: Any, **kw: Any) -> DFTFullCertification:
        called_ids.append(step.step_id)
        oracle_obj.total_calls += 5
        oracle_obj.n_hessian_calls += 1  # Hits max_hessian_calls=3 right after step_5f_b!
        if step.step_id == "step_root_fail":
            return _make_cert(step.step_id, passed=False, e_ts=-99.9, e_r=-100.0, bar_f=float("nan"), nu2=-25.88, reason="non_index1")
        if step.step_id == "step_5f_a":
            return _make_cert(step.step_id, passed=True, e_ts=e_ts_a, e_r=e_r_a, bar_f=bar_a, nu2=80.0, reason=None)
        if step.step_id == "step_5f_b":
            return _make_cert(step.step_id, passed=True, e_ts=e_ts_b, e_r=e_r_b, bar_f=bar_b, nu2=85.0, reason=None)
        raise AssertionError(f"Should have been skipped by max_hessian_calls guard: {step.step_id}")

    monkeypatch.setattr(crn_cert_mod, "certify_step_full_dft", _fake_certify)

    args_run = ap.parse_args(
        [
            "--queue", str(q_path),
            "--out-dir", str(out_dir),
            "--max-calls", "1000",
            "--max-hessian-calls", "3",
            "--no-resume",
        ]
    )
    out_p, payload = crn_cert_mod._certify_queue(
        q_path,
        oracle=fake_oracle,  # type: ignore[arg-type]
        args=args_run,
        proto_sig=crn_cert_mod._protocol_signature(args_run),
        temps=(298.15,),
    )
    assert out_p.is_file()
    # Pre-loop max_hessian_calls=3 guard skipped step_hess_skip!
    assert called_ids == ["step_root_fail", "step_5f_a", "step_5f_b"]
    rows_by_id = {r["step_id"]: r for r in payload["certifications"]}
    assert rows_by_id["step_hess_skip"]["budget_exhausted"] is True
    assert set(rows_by_id["step_hess_skip"].keys()) == set(rows_by_id["step_5f_a"].keys())

    # Root-reachable strict subgraph: 2 strict steps exist, but 0 reachable from R_root!
    sub = payload["root_reachable_strict_subgraph"]
    assert sub["n_strict_steps_total"] == 2
    assert sub["n_strict_steps_reachable_from_root"] == 0
    assert sub["root_disconnected"] is True
    assert sub["root_incident_all_failed"] is True
    assert payload["summary"]["n_strict_steps_reachable_from_root"] == 0
    assert payload["summary"]["root_disconnected"] is True

    # Common-reference Eyring branching: switches from ~99.48% local to ~51.14% common-ref!
    eyr = payload["eyring_branching_dft"]
    assert eyr["reference_mode"] == "common_reactant"
    src_i1 = eyr["by_temperature_k"]["298.15"]["by_source"]["I_1"]
    assert src_i1["energy_reference_mode_used"] == "common_reactant"
    assert src_i1["local_ref_divergence_warning"] is True
    assert src_i1["local_ref_divergence_kcal"] == pytest.approx(3.084, abs=1e-3)
    ch_a = next(c for c in src_i1["channels"] if c["step_id"] == "step_5f_a")
    assert ch_a["branching_fraction"] == pytest.approx(0.5114, abs=2e-3)
    assert ch_a["local_branching_fraction"] == pytest.approx(0.9948, abs=2e-3)


# ---------------------------------------------------------------------------
# 8. v4_0_build_radical_pool.py: imports parse_qchem_reactant_log from rxnrlvr.data
# ---------------------------------------------------------------------------


def test_v4_0_build_radical_pool_uses_rxnrlvr_data_parser_and_io_utils(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rxnrlvr.data import parse_qchem_reactant_log

    src_path = REPO_ROOT / "scripts" / "v4_0_build_radical_pool.py"
    raw = src_path.read_text(encoding="utf-8")
    assert "v3_0_convert_rdb7_rad" not in raw
    assert "/data/lhshen/xtbflow-v2" not in raw

    tree = ast.parse(raw, filename=str(src_path))
    imported_from_data: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "rxnrlvr.data":
            for alias in node.names:
                imported_from_data.add(alias.name)
    assert "parse_qchem_reactant_log" in imported_from_data
    assert pool_mod.parse_qchem_reactant_log is parse_qchem_reactant_log
    assert not hasattr(pool_mod, "_load_rdb7_converter_module")

    # Behavioral check: CLI defaults honor RXNRLVR_DATA_DIR and dedicated env overrides
    custom_data = tmp_path / "rxn_data"
    monkeypatch.setenv("RXNRLVR_DATA_DIR", str(custom_data))
    monkeypatch.delenv("RXNRLVR_REFDATA_ROOT", raising=False)
    monkeypatch.delenv("RXNRLVR_BH9_FROZEN_DIR", raising=False)
    monkeypatch.delenv("RXNRLVR_T1X_NPZ", raising=False)
    ns_base = pool_mod.build_arg_parser().parse_args([])
    assert ns_base.v3_dir == custom_data / "frozen_v3"
    assert ns_base.out_dir == custom_data / "frozen_v4"
    assert ns_base.refdata_root == custom_data / "external" / "refdata"
    assert ns_base.bh9_frozen_dir == custom_data / "frozen_bh9"
    assert ns_base.t1x_m0_npz == custom_data / "t1x" / "t1x_m0_v1.npz"

    monkeypatch.setenv("RXNRLVR_REFDATA_ROOT", str(tmp_path / "custom_ref"))
    monkeypatch.setenv("RXNRLVR_BH9_FROZEN_DIR", str(tmp_path / "custom_bh9"))
    monkeypatch.setenv("RXNRLVR_T1X_NPZ", str(tmp_path / "custom_t1x.npz"))
    ns_env = pool_mod.build_arg_parser().parse_args([])
    assert ns_env.refdata_root == tmp_path / "custom_ref"
    assert ns_env.bh9_frozen_dir == tmp_path / "custom_bh9"
    assert ns_env.t1x_m0_npz == tmp_path / "custom_t1x.npz"


# ---------------------------------------------------------------------------
# 9. Phase 2 fixes: real v4_1 -> v4_2 prefix_freeze integration, GO subset label,
#    xtb_gad_sweep --oracle mock, crash-safe resume & oracle.close, v4_2_run_crn_discovery,
#    and v3_2/v4_0 DFT script parity
# ---------------------------------------------------------------------------


def test_real_v4_1_export_to_v4_2_build_queue_and_decode_prefix_freeze(tmp_path: Path) -> None:
    """P0 #1: Real v4_1_train_and_eval._export_anonymous_candidates -> v4_2 build-queue -> decode."""
    v41_mod = _load_script_module("v4_1_export_e2e_mod", "scripts/v4_1_train_and_eval.py")
    split_npz = tmp_path / "v4_radical_blind_test.npz"
    pids, geoms = _make_split_npz(split_npz, n_parents=2)
    z0, r0, ts_early, br0, bp0 = geoms[pids[0]]

    # Later K=4 geometry within 0.05 A with much lower gradient than K=1!
    ts_late = ts_early.copy()
    ts_late[1, 0] += 0.030
    ts_late -= ts_late.mean(axis=0, keepdims=True)
    assert 0.005 < pipe_mod.aligned_heavy_atom_ts_rmsd(z0, ts_early, ts_late) <= 0.05

    ck = hashlib.sha256(b"real_v41_v42_e2e").hexdigest()[:24]
    n0 = len(z0)
    v1 = np.zeros((n0, 3), dtype=np.float64)
    v1[0, 0] = 1.0

    def _raw_v41_cand(arm: str, ts_arr: np.ndarray, grms: float, k_index: int) -> dict[str, Any]:
        return {
            "arm": arm,
            "reactant_id": pids[0],
            "atomic_numbers": [int(v) for v in z0.tolist()],
            "n_atoms": n0,
            "charge": 0.0,
            "uhf": 1,
            "multiplicity": 2,
            "r_coords_ang": r0.tolist(),
            "ts_coords_ang": ts_arr.tolist(),
            "b_r": br0.tolist(),
            "canonical_channel_key": ck,
            "channel_display": "WL3:e2e",
            "b_p_discovered": bp0.tolist(),
            "delta_b_discovered": (bp0 - br0).tolist(),
            "v1_mw_unit": v1.tolist(),
            "v1_cart_unit": v1.tolist(),
            "mode_metric": "mass_weighted",
            "gfn2_barrier_fwd_kcal": 18.0,
            "gfn2_barrier_rev_kcal": 24.0,
            "gfn2_energy_eh": -15.4,
            "gfn2_nu1_cm1": -610.0,
            "gfn2_nu2_cm1": 120.0,
            "gfn2_grad_rms_eh_bohr": float(grms),
            "gfn2_grad_max_eh_bohr": float(grms * 2.0),
            "gfn2_spin_contamination": 0.004,
            "k_index": int(k_index),
            "parent_rank": int(k_index),
            "search_cost_evals": 12,
        }

    anon_dir = tmp_path / "anon_exports"
    runs_dir = tmp_path / "runs"
    (runs_dir / "A_kekule_zs").mkdir(parents=True)
    (runs_dir / "H_NFT_D1").mkdir(parents=True)

    exp_a = v41_mod._export_anonymous_candidates(
        "v4_blind",
        "A",
        [_raw_v41_cand("A", ts_early, 0.0060, 0), _raw_v41_cand("A", ts_late, 0.0005, 3)],
        export_anon_dir=anon_dir,
        mapping_key_dir=runs_dir / "A_kekule_zs",
        seed=42,
        arm_tag="A_kekule_zs",
    )
    exp_h = v41_mod._export_anonymous_candidates(
        "v4_blind",
        "H_NFT_D1",
        [_raw_v41_cand("H_NFT_D1", ts_late, 0.0004, 0)],
        export_anon_dir=anon_dir,
        mapping_key_dir=runs_dir / "H_NFT_D1",
        seed=42,
        arm_tag="H_NFT_D1",
    )

    # 1. Exported anon JSON carries blinded k_idx (and zero arm/k_index fields)
    a_raw = json.loads(Path(exp_a["anon_path"]).read_text(encoding="utf-8"))
    assert sorted(c["k_idx"] for c in a_raw["candidates"]) == [0, 3]
    assert all("k_index" not in c and "arm" not in c for c in a_raw["candidates"])

    # 2. build-queue defaults to per_token + sequential prefix_freeze -> keeps A@K=1 frozen AND H separate!
    res_q = pipe_mod.build_blind_queue(anon_dir=anon_dir, split_name="v4_blind", out_dir=tmp_path / "queue")
    assert res_q["dedup_scope_effective"] == "per_token"
    assert res_q["n_dedup_candidates"] == 2
    q_path = Path(res_q["queue_path"])
    _, validated, q_sha = audit_mod.load_and_validate_blind_queue(q_path)
    assert len(validated) == 2
    # k_idx MUST be strictly stripped from the DFT audit queue!
    assert all("k_idx" not in c and "sample_idx" not in c for c in validated)

    # v3_2_blind_dft_audit must also fail closed if k_idx ever leaked into a queue
    bad_q = tmp_path / "leaky_k_idx.json"
    bad_q.write_text(
        json.dumps({"schema": "blind-quantum-audit-queue/v1", "candidates": [{**validated[0], "k_idx": 0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden arm-identifying keys"):
        audit_mod.load_and_validate_blind_queue(bad_q)

    # A's representative MUST be its frozen K=1 geometry (grms=0.0060), NOT its K=4 (0.0005) or H's (0.0004)!
    grms_vals = sorted(round(c["gfn2_grad_rms_eh_bohr"], 4) for c in validated)
    assert grms_vals == [0.0004, 0.0060]

    # 3. Decode with both passing -> ZERO prefix contamination events!
    verdicts_p = tmp_path / "verdicts.json"
    v_sha = pipe_mod.atomic_write_json(
        verdicts_p,
        {
            "schema": audit_mod.ANON_VERDICTS_SCHEMA,
            "track": "gpu4pyscf",
            "queue_sha256": q_sha,
            "cross_fallback_allowed": False,
            "dry_run": False,
            "budget_exhausted": False,
            "n_verdicts": 2,
            "verdicts": [
                {
                    "candidate_uuid": c["candidate_uuid"],
                    "reactant_id": pids[0],
                    "passed_full_certification": True,
                    "rerouted_certified": False,
                    "budget_exhausted": False,
                    "failure_reason": None,
                    "dft_channel_key": ck,
                    "dft_barrier_fwd_kcal": 18.0,
                    "dft_barrier_rev_kcal": 24.0,
                    "dft_reaction_energy_kcal": -6.0,
                    "ts_nu1_cm1": -610.0,
                    "engine_track": "gpu4pyscf",
                }
                for c in validated
            ],
        },
        write_sha256=True,
    )
    rep = pipe_mod.decode_blind_verdicts(
        verdicts_json=verdicts_p,
        verdicts_sha256=v_sha,
        membership_json=Path(res_q["membership_path"]),
        runs_dir=runs_dir,
        split_npz=split_npz,
        out_json=tmp_path / "decoded_e2e.json",
        n_boot=200,
    )
    assert rep["prefix_contamination_audit"]["contaminated"] is False
    assert rep["arms"]["A_kekule_zs"]["metrics_by_k"]["K=1"]["ge1_count"] == 1
    assert rep["arms"]["H_NFT_D1"]["metrics_by_k"]["K=1"]["ge1_count"] == 1
    assert Path(f"{tmp_path / 'decoded_e2e.json'}.sha256").is_file()


def test_p1_9_go_label_recomputed_on_surviving_robust_winners() -> None:
    """P1 #9: When G_NFT flips under 1-parent sensitivity but D1_v4 stays robust, verdict becomes GO_DISTILL_GAIN."""
    pids = [f"R{i:02d}" for i in range(32)]
    # Baseline A has 1 missing parent (R31, coverage=31/32 = 96.9% >= 80%).
    # G_NFT barely crosses McNemar p<0.05 (6 only-G vs 0 only-A -> p=0.03125); flipping R31 gives 6 vs 1 -> p=0.125 (flips!).
    # D1_v4 strongly wins (12 only-D1 vs 0 only-A); even flipping R31 gives 12 vs 1 -> p=0.0034 (stays robust!).
    blk_a, det_a = _make_arm_eval_inputs(pids, hits=set(pids[:2]), missing={"R31"})
    blk_g, det_g = _make_arm_eval_inputs(pids, hits=set(pids[:8]), missing=set())
    blk_d, det_d = _make_arm_eval_inputs(pids, hits=set(pids[:14]), missing=set())

    comp_g = pipe_mod._compare_arms_at_k("A", blk_a, "G_NFT", blk_g, parent_ids=pids, n_boot=4000, seed=2026, k_label="K=4")
    comp_d = pipe_mod._compare_arms_at_k("A", blk_a, "D1_v4", blk_d, parent_ids=pids, n_boot=4000, seed=2026, k_label="K=4")

    ver = pipe_mod.compute_coverage_and_verdict(
        arm_list=["A", "D1_v4", "G_NFT"],
        baseline_arm="A",
        segad_arm="Classical_SE_GAD",
        parent_ids=pids,
        primary_parent_details={"A": det_a, "D1_v4": det_d, "G_NFT": det_g},
        arms_primary_blocks={"A": blk_a, "D1_v4": blk_d, "G_NFT": blk_g},
        paired_primary={"vs_baseline": {"D1_v4": comp_d, "G_NFT": comp_g}},
        primary_k=4,
        delta_eq=0.10,
        min_joint_coverage_frac=0.80,
        n_boot=4000,
        seed=2026,
    )
    assert ver["raw_verdict"] == "GO_NFT_GAIN"
    assert ver["by_contrast"]["G_NFT"]["one_parent_flip_reverses_verdict"] is True
    assert ver["by_contrast"]["D1_v4"]["one_parent_flip_reverses_verdict"] is False
    assert ver["winning_arms_robust"] == ["D1_v4"]
    assert ver["verdict"] == "GO_DISTILL_GAIN"
    assert ver["formal_gate"] == "GO"


def test_v4_0_xtb_gad_sweep_mock_execution_and_dft_replay_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 #2 + P1 #3/#5: xtb_gad_sweep --oracle mock executes cleanly; replay resume & cached v3 checks fail closed."""
    dev_npz = tmp_path / "dev_se.npz"
    recs = [r.strip_targets_for_single_ended() for r in make_synthetic_dataset(2, seed=5)]
    save_records_npz(recs, dev_npz, single_ended_only=True)

    fx_items = [
        {
            "reactant_id": str(r.reaction_id),
            "x0_coords_ang": (np.asarray(r.r_coords_ang, dtype=np.float64) + 0.05).tolist(),
        }
        for r in recs
    ]
    fx_path = tmp_path / "fixed_x0.json"
    fx_path.write_text(json.dumps({"items": fx_items}), encoding="utf-8")

    out_sweep = tmp_path / "sweep_out"
    rc = bench_mod.main(
        [
            "--mode", "xtb_gad_sweep",
            "--dev-npz", str(dev_npz),
            "--fixed-x0-json", str(fx_path),
            "--oracle", "mock",
            "--gad-steps-list", "2",
            "--irc-steps-list", "4",
            "--lbfgs-finish-list", "0",
            "--n-lanczos", "2",
            "--out-dir", str(out_sweep),
        ]
    )
    assert rc == 0
    out_json = out_sweep / "v4_0_xtb_gad_sweep_summary.json"
    assert out_json.is_file() and Path(f"{out_json}.sha256").is_file()
    summ = json.loads(out_json.read_text(encoding="utf-8"))
    assert summ["configs"]["gad2_irc4_lb0"]["n_proposals"] == 2
    assert summ["configs"]["gad2_irc4_lb0"]["total_oracle_evals"] > 0

    # P1 #3: Crash-safe trailing partial line truncation in _load_replay_resume_progress
    ap = bench_mod.build_arg_parser()
    base_args = ap.parse_args(["--mode", "dft_replay"])
    fp = bench_mod._make_replay_resume_fingerprint(base_args)
    prog = tmp_path / "replay_trunc.jsonl"
    good_line = json.dumps({"solver": "prfo_v4", "candidate_uuid": "u1", "budget_exhausted": False, "resume_fingerprint": fp})
    prog.write_bytes((good_line + '\n{"solver": "prfo_v4", "broken').encode("utf-8"))
    loaded = bench_mod._load_replay_resume_progress(prog, fp)
    assert ("prfo_v4", "u1") in loaded
    assert prog.read_bytes().endswith(b"\n")
    # Corrupt non-trailing line still fails closed
    prog_bad = tmp_path / "replay_corrupt_mid.jsonl"
    prog_bad.write_bytes(b'{"broken\n' + (good_line + "\n").encode("utf-8"))
    with pytest.raises(ValueError, match="Corrupt JSONL line 1"):
        bench_mod._load_replay_resume_progress(prog_bad, fp)

    # P1 #5: _validate_cached_v3_protocol rejects endpoint_optimizer/xc/grid mismatches
    q_ok = tmp_path / "q.json"
    v_ok = tmp_path / "v.json"
    q_ok.write_text(json.dumps({"schema": "blind-quantum-audit-queue/v1", "candidates": []}), encoding="utf-8")
    v_ok.write_text(
        json.dumps(
            {
                "resume_fingerprint": {
                    "density_fit": False,
                    "method": "wb97x/def2-svp",
                    "basis": "def2-svp",
                    "grid_level": 2,
                    "grid_response": True,
                },
                "verdicts": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="endpoint-optimizer"):
        bench_mod.main(
            [
                "--mode", "dft_replay", "--queue-json", str(q_ok), "--verdicts-json", str(v_ok),
                "--solvers", "prfo,prfo_v4", "--endpoint-optimizer", "geometric_tric", "--reuse-cached-prfo", "--dry-run",
            ]
        )
    with pytest.raises(ValueError, match="mismatched DFT protocol"):
        bench_mod.main(
            [
                "--mode", "dft_replay", "--queue-json", str(q_ok), "--verdicts-json", str(v_ok),
                "--solvers", "prfo,prfo_v4", "--xc", "pbe0", "--reuse-cached-prfo", "--dry-run",
            ]
        )

    # P1 #5: _run_one_dft_replay diatomic (d_int=1) allowed & truncated/unconfirmed polyatomic curvature fails closed
    class _DummyReplayOracle:
        name = "gpu4pyscf_dummy"
        engine_track = "gpu4pyscf"
        total_calls = 0
        n_hessian_calls = 0
        n_cache_hits = 0
        capabilities = OracleCapabilities(
            name="gpu4pyscf_dummy",
            supported_elements=frozenset({1, 6, 7, 8}),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            engine_track="gpu4pyscf",
        )

    z2 = np.array([8, 1], dtype=np.int64)
    r2 = np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]], dtype=np.float64)
    ts2 = np.array([[0.0, 0.0, 0.0], [1.45, 0.0, 0.0]], dtype=np.float64)
    p2 = np.array([[0.0, 0.0, 0.0], [2.80, 0.0, 0.0]], dtype=np.float64)
    cand_diatomic = {
        "candidate_uuid": "diat-1",
        "reactant_id": "oh_0",
        "atomic_numbers": z2.tolist(),
        "charge": 0.0,
        "uhf": 1,
        "r_coords_ang": r2.tolist(),
        "ts_coords_ang": ts2.tolist(),
        "b_p_discovered": [[0.0, 0.0], [0.0, 0.0]],
        "gfn2_grad_rms_eh_bohr": 0.002,
    }
    prfo_diat = PRFOResult(
        converged=True,
        is_index1_saddle=True,
        coords_ang=ts2,
        energy_eh=-75.5,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=-420.0,
        nu2_cm1=float("nan"),
        n_imag=1,
        freqs_cm1=np.array([-420.0]),
        evals_int=np.array([-1.0e-5]),
        evecs_mw=np.eye(6, 1),
        steps_done=3,
        oracle_calls=4,
        spin_contamination=0.0,
    )
    monkeypatch.setattr(bench_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (prfo_diat, "analytic"))
    monkeypatch.setattr(
        bench_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: (
            (MoleculeInput(z2, r2, charge=0.0, uhf=1), -75.6, 1.0e-4, 2),
            (MoleculeInput(z2, p2, charge=0.0, uhf=1), -75.55, 1.0e-4, 2),
        ),
    )
    monkeypatch.setattr(
        bench_mod,
        "compute_hessian_mw_for_oracle",
        lambda *a, **kw: (None, np.array([1.0e-4]), np.eye(6, 1), np.array([3500.0]), True, 1, "analytic", 0.0),
    )
    row_diat = bench_mod._run_one_dft_replay(
        _DummyReplayOracle(),
        cand_diatomic,
        group="g",
        bin_label="b",
        solver="prfo_v4",
        density_fit=False,
        grid_response=True,
        max_prfo_steps=10,
        connectivity_steps=6,
        final_hessian_on_fail=False,
        seed_target_mode=False,
        certify_rerouted_endpoints=False,
    )
    assert row_diat["curvature_unconfirmed"] is False
    assert row_diat["ts_is_index1"] is True
    assert row_diat["passed_full_certification"] is True

    # Polyatomic (4 atoms, d_int=6) with truncated Lanczos spectrum (2 < 6 freqs) MUST fail curvature_unconfirmed
    rec4 = make_synthetic_dataset(1, seed=29)[0]
    z4 = np.asarray(rec4.atomic_numbers, dtype=np.int64)
    cand_poly = {
        "candidate_uuid": "poly-1",
        "reactant_id": "r4_0",
        "atomic_numbers": z4.tolist(),
        "charge": float(rec4.charge),
        "uhf": int(rec4.uhf),
        "r_coords_ang": np.asarray(rec4.r_coords_ang, dtype=np.float64).tolist(),
        "ts_coords_ang": np.asarray(rec4.ts_coords_ang, dtype=np.float64).tolist(),
        "gfn2_grad_rms_eh_bohr": 0.002,
    }
    prfo_trunc = PRFOResult(
        converged=True,
        is_index1_saddle=True,
        coords_ang=np.asarray(rec4.ts_coords_ang, dtype=np.float64),
        energy_eh=-100.0,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=-500.0,
        nu2_cm1=120.0,
        n_imag=1,
        freqs_cm1=np.array([-500.0, 120.0]),
        evals_int=np.array([-1.0e-5, 1.0e-6]),
        evecs_mw=np.eye(3 * len(z4), 2),
        steps_done=3,
        oracle_calls=4,
        spin_contamination=0.0,
    )
    monkeypatch.setattr(bench_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (prfo_trunc, "lanczos_fd_hvp"))
    row_trunc = bench_mod._run_one_dft_replay(
        _DummyReplayOracle(),
        cand_poly,
        group="g",
        bin_label="b",
        solver="prfo_v4",
        density_fit=False,
        grid_response=True,
        max_prfo_steps=10,
        connectivity_steps=6,
        final_hessian_on_fail=False,
        seed_target_mode=False,
        certify_rerouted_endpoints=False,
    )
    assert row_trunc["curvature_unconfirmed"] is True
    assert row_trunc["ts_is_index1"] is False
    assert row_trunc["passed_full_certification"] is False
    assert row_trunc["failure_reason"] == "curvature_unconfirmed"


def test_v4_2_certify_crn_dft_close_protocol_sig_and_crash_safe_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #3: main() always closes oracle; _protocol_signature covers PRFO/SCF settings; JSONL resume truncates tail."""
    ap = crn_cert_mod.build_arg_parser()
    q_path = tmp_path / "crn_dft_queue_close.json"
    q_path.write_text(
        json.dumps({"schema": "rxnrlvr-crn-dft-queue/v4", "label": "t", "mode": "model", "reactant_id": "r0", "candidates": []}),
        encoding="utf-8",
    )
    ns_a = ap.parse_args(["--queue", str(q_path), "--max-prfo-steps", "80", "--conv-tol", "1e-8"])
    ns_b = ap.parse_args(["--queue", str(q_path), "--max-prfo-steps", "40", "--conv-tol", "1e-8"])
    sig_a = crn_cert_mod._protocol_signature(ns_a)
    sig_b = crn_cert_mod._protocol_signature(ns_b)
    for k in ("max_prfo_steps", "irc_steps", "conv_tol", "max_cycle", "final_hessian_on_fail", "seed_target_mode"):
        assert k in sig_a
    assert sig_a != sig_b

    # Crash-safe trailing partial line truncation
    ckpt = tmp_path / "ckpt.jsonl"
    ckpt.write_bytes((json.dumps({"step_id": "s0", "protocol_signature": sig_a}) + '\n{"step_id": "s1", "broken').encode("utf-8"))
    resumed = crn_cert_mod._load_resume_checkpoint(ckpt, sig_a)
    assert set(resumed.keys()) == {"s0"}
    assert ckpt.read_bytes().endswith(b"\n")
    with pytest.raises(ValueError, match="protocol mismatch"):
        crn_cert_mod._load_resume_checkpoint(ckpt, sig_b)

    # main() closes oracle even if _certify_queue raises
    closed = {"n": 0}

    class _SpyCloseOracle:
        name = "gpu4pyscf_spy"
        engine_track = "gpu4pyscf"
        total_calls = 0
        cache_dir = None
        capabilities = OracleCapabilities(
            name="gpu4pyscf_spy",
            supported_elements=frozenset({1, 6, 7, 8}),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            engine_track="gpu4pyscf",
        )

        def __init__(self, **kw: Any) -> None:
            pass

        def close(self) -> None:
            closed["n"] += 1

    monkeypatch.setattr(crn_cert_mod, "PySCFDftOracle", _SpyCloseOracle)
    monkeypatch.setattr(
        crn_cert_mod,
        "_certify_queue",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        crn_cert_mod.main(["--queue", str(q_path), "--out-dir", str(tmp_path / "out")])
    assert closed["n"] == 1


def test_v4_2_run_crn_discovery_oracle_guard_manifest_and_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1 #4: v4_2_run_crn_discovery rejects DFT oracles, validates --manifest, and supports --dry-run."""
    disc_mod = _load_script_module("v4_2_run_crn_disc_mod", "scripts/v4_2_run_crn_discovery.py")

    # Rejects DFT / non-circular auditor oracles
    for bad in ("gpu4pyscf", "pyscf", "generativeqc", "gqc", "aimnet2", "hybrid_dft"):
        with pytest.raises(ValueError, match="forbids DFT"):
            disc_mod.validate_online_oracle_name(bad)
    assert disc_mod.validate_online_oracle_name("tblite_gfn2_xtb") == "tblite_gfn2_xtb"
    assert disc_mod.validate_online_oracle_name("mock") == "mock"

    # Prepare single-ended NPZ + manifest
    recs = [r.strip_targets_for_single_ended() for r in make_synthetic_dataset(2, seed=17)]
    rl_npz = tmp_path / "v4_radical_rl_pool.npz"
    blind_npz = tmp_path / "v4_radical_blind_test.npz"
    save_records_npz(recs[:1], rl_npz, single_ended_only=True)
    save_records_npz(recs[1:], blind_npz, single_ended_only=True)

    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema": "rxnrlvr-v4-radical-splits/v1",
                "dry_run": False,
                "v4_gate_pass": True,
                "gate_failures": [],
                "splits": {
                    "v4_radical_rl_pool": {"path": str(rl_npz), "sha256": disc_mod._sha256_file(rl_npz), "n_records": 1},
                    "v4_radical_blind_test": {"path": str(blind_npz), "sha256": disc_mod._sha256_file(blind_npz), "n_records": 1},
                },
            }
        ),
        encoding="utf-8",
    )

    # Dry-run with valid manifest passes
    rc = disc_mod.main(
        [
            "--npz", str(blind_npz),
            "--mode", "classical_se_gad",
            "--oracle-name", "mock",
            "--manifest", str(manifest_p),
            "--manifest-expected-role", "blind_test",
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True and plan["dft_calls_used"] == 0
    assert plan["n_targets"] == 1
    assert plan["manifest_validation"]["valid"] is True

    # Cross-role manifest mismatch fails closed
    with pytest.raises(ValueError, match="role mismatch"):
        disc_mod.main(
            [
                "--npz", str(rl_npz),
                "--mode", "classical_se_gad",
                "--oracle-name", "mock",
                "--manifest", str(manifest_p),
                "--manifest-expected-role", "blind_test",
                "--dry-run",
            ]
        )

    # Rejects DFT oracle via CLI before doing any work
    with pytest.raises(ValueError, match="forbids DFT"):
        disc_mod.main(["--npz", str(blind_npz), "--mode", "classical_se_gad", "--oracle-name", "gpu4pyscf", "--dry-run"])

    # --xyz requires explicit --charge and --uhf and supports --dry-run
    xyz_p = tmp_path / "oh.xyz"
    xyz_p.write_text("2\nOH\nO 0.0 0.0 0.0\nH 0.97 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires explicit --charge and --uhf"):
        disc_mod.main(["--xyz", str(xyz_p), "--mode", "classical_se_gad", "--dry-run"])
    rc_xyz = disc_mod.main(
        ["--xyz", str(xyz_p), "--charge", "0", "--uhf", "1", "--mode", "classical_se_gad", "--oracle-name", "mock", "--dry-run"]
    )
    assert rc_xyz == 0
    plan_xyz = json.loads(capsys.readouterr().out)
    assert plan_xyz["reactant_ids"] == ["oh"]


def test_v3_2_blind_dft_audit_skipped_schema_final_hess_and_numexpr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1 #5: make_skipped_budget_verdict includes all 4 keys; final_hess_on_fail works for prfo_v4/geometric_tric."""
    cand = {
        "candidate_uuid": "00000000-0000-4000-8000-000000000099",
        "reactant_id": "r0",
        "atomic_numbers": [8, 1],
        "charge": 0.0,
        "uhf": 1,
        "r_coords_ang": [[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]],
        "ts_coords_ang": [[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]],
    }
    sk = audit_mod.make_skipped_budget_verdict(
        cand,
        priority_rank=0,
        shard_idx=0,
        track="gpu4pyscf",
        engine_name="pyscf",
        engine_method="wb97x/def2-svp",
        n_seed_modes_used=1,
        optimizer="geometric_tric",
        endpoint_optimizer="geometric_tric",
    )
    assert sk["n_seed_modes_used"] == 1
    assert sk["optimizer"] == "geometric_tric"
    assert sk["endpoint_optimizer"] == "geometric_tric"
    assert sk["rerouted_certified"] is False

    # final_hess_on_fail defaults to True for geometric_tric unless --no-final-hessian-on-fail is passed
    q_p = tmp_path / "q.json"
    q_p.write_text(json.dumps({"schema": "blind-quantum-audit-queue/v1", "candidates": [cand]}), encoding="utf-8")
    assert (
        audit_mod.run_audit(
            ["--track", "gpu4pyscf", "--queue-json", str(q_p), "--optimizer", "geometric_tric", "--dry-run"]
        )
        == 0
    )
    plan_on = json.loads(capsys.readouterr().out)
    assert "final_hessian_on_fail" not in plan_on["resume_fingerprint"]  # True is default (omitted)

    assert (
        audit_mod.run_audit(
            [
                "--track", "gpu4pyscf", "--queue-json", str(q_p),
                "--optimizer", "geometric_tric", "--no-final-hessian-on-fail", "--dry-run",
            ]
        )
        == 0
    )
    plan_off = json.loads(capsys.readouterr().out)
    assert plan_off["resume_fingerprint"]["final_hessian_on_fail"] is False
    assert "NUMEXPR_NUM_THREADS" in os.environ
