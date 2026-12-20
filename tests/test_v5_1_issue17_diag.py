"""Unit tests for V5-1 (Issue #17) post-hoc v4_blind 5-UUID audit & 000565_0 diagnostics."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.geometry import (
    HARTREE_TO_KCAL_MOL,
    canonical_channel_key,
    canonical_graph_key,
    covalent_adjacency,
)
from rxnrlvr.io_utils import atomic_write_json, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "v5_1_issue17_posthoc_diag.py"
AUDIT_SCRIPT_PATH = REPO_ROOT / "scripts" / "v3_2_blind_dft_audit.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


v51 = _load_module("v5_1_issue17_posthoc_diag", SCRIPT_PATH)
v32_audit = _load_module("v3_2_blind_dft_audit_for_v51_test", AUDIT_SCRIPT_PATH)


# ---------------------------------------------------------------------------
# Synthetic 3D chemistry helpers (small realistic open-shell molecules)
# ---------------------------------------------------------------------------


def _make_chain_geom(
    z: list[int],
    *,
    ring_close: bool = False,
    h_shift: bool = False,
    break_bond_01: bool = False,
    break_bond_12: bool = False,
    perturb: float = 0.0,
) -> np.ndarray:
    """Create simple deterministic 3D geometries with clean covalent_adjacency topologies."""
    # Default 6-atom C-C-C-H-H-H radical chain:
    # 0(C) - 1(C) - 2(C), 3(H) on C0, 4(H) on C1, 5(H) on C2
    coords = np.array(
        [
            [0.00, 0.00, 0.00],  # 0: C0
            [1.50, 0.00, 0.00],  # 1: C1
            [2.40, 1.20, 0.00],  # 2: C2 (d(C0,C2)=2.68 > 1.875)
            [-0.60, -0.85, 0.00],  # 3: H3 on C0 (d=1.04)
            [1.50, -1.05, 0.00],  # 4: H4 on C1 (d=1.05)
            [3.45, 1.20, 0.00],  # 5: H5 on C2 (d=1.05)
        ],
        dtype=np.float64,
    )
    if len(z) > 6:
        extra = np.array([[4.5 + 1.5 * i, 0.0, 0.0] for i in range(len(z) - 6)], dtype=np.float64)
        coords = np.vstack([coords, extra])
    coords = coords[: len(z)].copy()

    if ring_close:
        # Bring C0-C2 to 1.52 A (forms C0-C2 bond -> 3-membered ring)
        coords[2] = np.array([0.75, 1.32, 0.00])
        coords[5] = np.array([0.75, 2.38, 0.00])
    if h_shift:
        # Move H3 from C0 onto C2 (breaks C0-H3, forms C2-H3)
        coords[3] = coords[2] + np.array([0.0, 1.04, 0.0])
    if break_bond_01:
        # Stretch C0-C1 to 3.2 A (breaks C0-C1)
        coords[0] = np.array([-1.70, 0.00, 0.00])
        coords[3] = np.array([-2.30, -0.85, 0.00])
    if break_bond_12:
        # Stretch C1-C2 to 3.2 A (breaks C1-C2)
        coords[2] = np.array([4.00, 2.40, 0.00])
        coords[5] = np.array([5.05, 2.40, 0.00])
    if perturb != 0.0:
        coords = coords + np.array(
            [[perturb * ((i % 3) - 1), perturb * (((i + 1) % 3) - 1), perturb * 0.5] for i in range(len(z))]
        )
    return coords


def _rot_z(coords: np.ndarray, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return coords @ r.T + np.array([2.5, -1.2, 0.7])


def _make_anon_candidate(
    *,
    cand_uuid: str,
    reactant_id: str,
    z: list[int],
    r_coords: np.ndarray,
    ts_coords: np.ndarray,
    p_coords: np.ndarray,
    archived_chan_key: str,
    gfn2_barrier: float,
    gfn2_grad_rms: float = 0.0015,
    stationary_ok: bool = True,
    charge: float = 0.0,
    uhf: int = 1,
) -> dict[str, Any]:
    z_arr = np.asarray(z, dtype=np.int32)
    adj_r = covalent_adjacency(z_arr, r_coords)
    adj_p = covalent_adjacency(z_arr, p_coords)
    b_r = adj_r.astype(np.float64).tolist()
    b_p = adj_p.astype(np.float64).tolist()
    delta_b = (adj_p.astype(np.int64) - adj_r.astype(np.int64)).tolist()
    v1 = np.zeros((len(z), 3), dtype=np.float64)
    v1[0, 0] = 1.0
    return {
        "candidate_uuid": cand_uuid,
        "reactant_id": reactant_id,
        "atomic_numbers": list(z),
        "n_atoms": len(z),
        "charge": float(charge),
        "uhf": int(uhf),
        "multiplicity": int(uhf) + 1,
        "r_coords_ang": r_coords.tolist(),
        "ts_coords_ang": ts_coords.tolist(),
        "b_r": b_r,
        "b_p_discovered": b_p,
        "delta_b_discovered": delta_b,
        "canonical_channel_key": archived_chan_key,
        "channel_display": f"archived:{archived_chan_key}",
        "v1_mw_unit": v1.tolist(),
        "v1_cart_unit": v1.tolist(),
        "mode_metric": "mass_weighted",
        "gfn2_barrier_fwd_kcal": float(gfn2_barrier),
        "gfn2_barrier_rev_kcal": float(gfn2_barrier + 5.0),
        "gfn2_energy_eh": -15.0,
        "gfn2_nu1_cm1": -950.0,
        "gfn2_nu2_cm1": 120.0,
        "gfn2_grad_rms_eh_bohr": float(gfn2_grad_rms),
        "gfn2_grad_max_eh_bohr": float(gfn2_grad_rms * 2.0),
        "gfn2_spin_contamination": 0.02,
        "stationary_ok": bool(stationary_ok),
    }


def _make_dft_verdict(
    *,
    cand_uuid: str,
    reactant_id: str,
    z: list[int],
    r_coords: np.ndarray,
    ts_coords: np.ndarray,
    p_coords: np.ndarray | None,
    passed: bool,
    failure_reason: str | None = None,
    rerouted: bool = False,
    curvature_unconfirmed: bool = False,
    budget_exhausted: bool = False,
    conn_label: str = "one_R",
    priority_rank: int = 0,
    r_energy_eh: float = -172.368850,
    barrier_fwd_kcal: float = 25.0,
    barrier_rev_kcal: float = 40.0,
    discovered_chan_key: str = "chan_arch_disc",
    archived_dft_chan_key: str = "chan_arch_dft",
    ts_nu1: float = -1200.0,
    ts_nu2: float = 150.0,
    ts_s2: float = 0.03,
    charge: float = 0.0,
    uhf: int = 1,
) -> dict[str, Any]:
    e_ts = r_energy_eh + barrier_fwd_kcal / HARTREE_TO_KCAL_MOL
    e_p = e_ts - barrier_rev_kcal / HARTREE_TO_KCAL_MOL
    return {
        "candidate_uuid": cand_uuid,
        "reactant_id": reactant_id,
        "atomic_numbers": list(z),
        "n_atoms": len(z),
        "charge": float(charge),
        "uhf": int(uhf),
        "multiplicity": int(uhf) + 1,
        "priority_rank": int(priority_rank),
        "gfn2_barrier_fwd_kcal": float(barrier_fwd_kcal - 2.0),
        "discovered_channel_key": discovered_chan_key,
        "passed_full_certification": bool(passed),
        "rerouted_certified": bool(rerouted),
        "curvature_unconfirmed": bool(curvature_unconfirmed),
        "budget_exhausted": bool(budget_exhausted),
        "failure_reason": failure_reason,
        "optts_converged": not budget_exhausted and failure_reason not in ("scf_fail", "clash", "optts_non_converged"),
        "ts_is_index1": passed or rerouted or conn_label in ("one_R", "both_R", "no_R"),
        "ts_nu1_cm1": ts_nu1,
        "ts_nu2_cm1": ts_nu2,
        "ts_n_imag": 1 if ts_nu2 > 0 else 2,
        "ts_grad_rms_meh": 0.4,
        "ts_grad_max_meh": 1.1,
        "ts_energy_eh": e_ts,
        "ts_spin_contamination": ts_s2,
        "ts_coords_ang": ts_coords.tolist(),
        "r_coords_dft_ang": r_coords.tolist(),
        "p_coords_dft_ang": p_coords.tolist() if p_coords is not None else None,
        "bidirectional_endpoint_connectivity_label": conn_label,
        "irc_label": conn_label,
        "irc_connects_discovered_r": conn_label in ("one_R", "both_R"),
        "irc_connects_discovered_p": bool(passed),
        "dft_channel_key": archived_dft_chan_key if p_coords is not None else None,
        "dft_channel_display": f"disp:{archived_dft_chan_key}",
        "r_dft_energy_eh": r_energy_eh,
        "p_dft_energy_eh": e_p if p_coords is not None else None,
        "r_grad_rms_meh": 0.2,
        "p_grad_rms_meh": 0.2,
        "r_min_nu1_cm1": 95.0,
        "p_min_nu1_cm1": 130.0,
        "r_is_minimum": True,
        "p_is_minimum": bool(passed or rerouted),
        "dft_barrier_fwd_kcal": float(barrier_fwd_kcal) if p_coords is not None else None,
        "dft_barrier_rev_kcal": float(barrier_rev_kcal) if p_coords is not None else None,
        "dft_reaction_energy_kcal": float(barrier_fwd_kcal - barrier_rev_kcal) if p_coords is not None else None,
        "dft_calls_uncached": 42,
        "hessian_calls": 3,
        "cache_hits": 2,
        "wall_sec": 350.0,
        "gpu_sec": 340.0,
        "engine_track": "gpu4pyscf",
        "engine_method": "wb97x/def2-svp",
        "optimizer": "geometric_tric",
        "endpoint_optimizer": "geometric_tric",
    }


def _build_synthetic_v4_workspace(tmp_path: Path) -> dict[str, Path]:
    """Create a complete realistic V4 artifact tree matching #17's exact 5 target UUIDs & 000565_0."""
    v4_dir = tmp_path / "v4"
    q_dir = v4_dir / "v4_2_blind_queue"
    dft_dir = v4_dir / "v4_2_blind_dft"
    anon_dir = v4_dir / "v4_1_anon_export"
    for d in (q_dir, dft_dir, anon_dir):
        d.mkdir(parents=True, exist_ok=True)

    z = [6, 6, 6, 1, 1, 1]
    r0 = _make_chain_geom(z)
    p_ring = _make_chain_geom(z, ring_close=True)
    p_hshift = _make_chain_geom(z, h_shift=True)
    p_brk01 = _make_chain_geom(z, break_bond_01=True)
    p_brk12 = _make_chain_geom(z, break_bond_12=True)
    ts_ring = 0.5 * (r0 + p_ring)
    ts_hshift = 0.5 * (r0 + p_hshift)
    ts_brk01 = 0.5 * (r0 + p_brk01)
    ts_brk12 = 0.5 * (r0 + p_brk12)

    tokens = {
        "A_kekule_zs": "fceff7a65026",
        "B_v4": "40870ca866dc",
        "D1_v4": "47cb53f2ddeb",
        "G_NFT": "8f95f757e745",
        "H_NFT_D1": "c204fddeca44",
    }
    token_to_arm = {tok: arm for arm, tok in tokens.items()}

    # 5 parents:
    # - rdb7_rad_p_000582_0: H hits in frozen; A has 2 unaudited (u1 in queue, u2 outside top-64 rep in B)
    # - rdb7_rad_p_000838_0: H hits in frozen; A has 2 unaudited outside top-64 (u3 A-only, u4 shared A/B/G/H)
    # - rdb7_rad_p_000530_0: A hits in frozen; H has 1 unaudited in queue (u5 shared D1/H)
    # - rdb7_rad_p_000266_0: A hits in frozen; H has 0 candidates (zero-candidate discordant parent)
    # - rdb7_rad_p_000565_0: both hit (focus parent with 4 focal verdicts: H pass, 2x ring pass, G rerouted)
    parents = [
        "rdb7_rad_p_000266_0",
        "rdb7_rad_p_000530_0",
        "rdb7_rad_p_000565_0",
        "rdb7_rad_p_000582_0",
        "rdb7_rad_p_000838_0",
    ]
    u1, u2, u3, u4, u5 = v51.DEFAULT_TARGET_UUIDS
    f_h, f_r1, f_r2, f_g = v51.DEFAULT_FOCUS_PARENT_TARGET_UUIDS

    # Frozen audited UUIDs
    u_582_h = "d46b1b66f5a998caa6bf6dd8ec77185a"
    u_838_h = "8b5e2e3c2b780b6b5144d2de3fd0b988"
    u_530_a = "70426a375e35458b8b1bfe86810d19cf"
    u_266_a = "aaaa1111bbbb2222cccc3333dddd4444"

    # Build per-token anon export files (containing source_candidate_uuids for outside-top64 resolution)
    anon_exports: dict[str, list[dict[str, Any]]] = {tok: [] for tok in token_to_arm}
    # u2 rep lives in B_v4 anon export; A has a non-rep member
    anon_exports[tokens["B_v4"]].append(
        _make_anon_candidate(
            cand_uuid="src-u2-rep-B",
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_brk01,
            p_coords=p_brk01,
            archived_chan_key="chan_old_u2",
            gfn2_barrier=41.7,
            gfn2_grad_rms=0.00199,
            stationary_ok=False,
        )
    )
    anon_exports[tokens["A_kekule_zs"]].append(
        _make_anon_candidate(
            cand_uuid="src-u2-nonrep-A",
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_brk01 + 0.005,
            p_coords=p_brk01,
            archived_chan_key="chan_old_u2",
            gfn2_barrier=42.0,
            gfn2_grad_rms=0.00222,
            stationary_ok=False,
        )
    )
    # u3 rep in A anon export
    anon_exports[tokens["A_kekule_zs"]].append(
        _make_anon_candidate(
            cand_uuid="src-u3-rep-A",
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_brk12,
            p_coords=p_brk12,
            archived_chan_key="chan_old_u3",
            gfn2_barrier=62.58,
            gfn2_grad_rms=0.00180,
            stationary_ok=True,
        )
    )
    # u4 rep in A anon export (shared by A, B, G, H)
    anon_exports[tokens["A_kekule_zs"]].append(
        _make_anon_candidate(
            cand_uuid="src-u4-rep-A",
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            archived_chan_key="chan_old_u4",
            gfn2_barrier=59.86,
            gfn2_grad_rms=0.00116,
            stationary_ok=True,
        )
    )
    anon_exports[tokens["H_NFT_D1"]].append(
        _make_anon_candidate(
            cand_uuid="src-u4-nonrep-H",
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring + 0.004,
            p_coords=p_ring,
            archived_chan_key="chan_old_u4",
            gfn2_barrier=60.0,
            gfn2_grad_rms=0.0014,
            stationary_ok=True,
        )
    )

    token_files_meta: dict[str, dict[str, Any]] = {}
    for tok, cands in anon_exports.items():
        fname = f"anon_candidates_v4_blind_{tok}.json"
        fpath = anon_dir / fname
        sha = atomic_write_json(
            fpath,
            {
                "schema": "blind-quantum-audit-queue/v1",
                "engine_agnostic": True,
                "n_candidates": len(cands),
                "candidates": cands,
            },
        )
        token_files_meta[tok] = {
            "anon_file": fname,
            "anon_sha256": sha,
            "n_raw_candidates": len(cands),
        }

    # Top-64 queue contains all frozen audited + u1 (rank 49) and u5 (rank 41), NOT u2/u3/u4!
    queue_cands = [
        _make_anon_candidate(
            cand_uuid=f_h,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            archived_chan_key="chan_a55a80327126f8fb",
            gfn2_barrier=20.0,
        ),
        _make_anon_candidate(
            cand_uuid=f_r1,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            archived_chan_key="chan_244dfb07b54fd6ed",
            gfn2_barrier=24.0,
        ),
        _make_anon_candidate(
            cand_uuid=f_r2,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0,
            ts_coords=_rot_z(ts_ring, 0.7),
            p_coords=_rot_z(p_ring, 0.7),
            archived_chan_key="chan_244dfb07b54fd6ed",
            gfn2_barrier=24.1,
        ),
        _make_anon_candidate(
            cand_uuid=f_g,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift + 0.01,
            p_coords=p_brk01,  # GFN2 expected different product, DFT rerouted to hshift!
            archived_chan_key="chan_6e04d3368bf73278",
            gfn2_barrier=21.0,
        ),
        _make_anon_candidate(
            cand_uuid=u_582_h,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            archived_chan_key="chan_dd1e04463d17744f",
            gfn2_barrier=25.0,
        ),
        _make_anon_candidate(
            cand_uuid=u_838_h,
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            archived_chan_key="chan_09f2825a551d700a",
            gfn2_barrier=44.0,
        ),
        _make_anon_candidate(
            cand_uuid=u_530_a,
            reactant_id="rdb7_rad_p_000530_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            archived_chan_key="chan_7c75611f2ab83f1e",
            gfn2_barrier=21.0,
        ),
        _make_anon_candidate(
            cand_uuid=u_266_a,
            reactant_id="rdb7_rad_p_000266_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            archived_chan_key="chan_266_a",
            gfn2_barrier=19.0,
        ),
        # Unaudited in-queue targets u5 (rank 8 in mini queue) and u1 (rank 9 in mini queue)
        _make_anon_candidate(
            cand_uuid=u5,
            reactant_id="rdb7_rad_p_000530_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            archived_chan_key="chan_952e07cb8c9913c8",
            gfn2_barrier=29.79,
            gfn2_grad_rms=0.00155,
            stationary_ok=False,
        ),
        _make_anon_candidate(
            cand_uuid=u1,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            archived_chan_key="chan_dd1e04463d17744f",
            gfn2_barrier=34.25,
            gfn2_grad_rms=0.00445,
            stationary_ok=False,
        ),
    ]
    queue_path = q_dir / "v4_1_v4blind_dft_queue_anon.json"
    q_sha = atomic_write_json(
        queue_path,
        {
            "schema": "blind-quantum-audit-queue/v1",
            "engine_agnostic": True,
            "split": "v4_blind",
            "n_candidates": len(queue_cands),
            "candidates": queue_cands,
        },
        write_sha256=True,
    )

    def _mem(
        u: str,
        su: str,
        rid: str,
        ch: str,
        *,
        is_rep: bool = True,
        in_q: bool = True,
        q_rank: int | None = 0,
        rmsd: float = 0.0,
        ea: float = 30.0,
    ) -> dict[str, Any]:
        return {
            "candidate_uuid": u,
            "source_candidate_uuid": su,
            "reactant_id": rid,
            "canonical_channel_key": ch,
            "k_idx": None,
            "gfn2_barrier_fwd_kcal": ea,
            "gfn2_grad_rms_eh_bohr": 0.0015,
            "stationary_ok": True,
            "rmsd_to_rep_ang": rmsd,
            "is_representative": is_rep,
            "in_dft_queue": in_q,
            "queue_priority_rank": q_rank,
        }

    token_to_members = {
        tokens["A_kekule_zs"]: [
            _mem(f_r1, "src-fr1-A", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=False, q_rank=1),
            _mem(f_r2, "src-fr2-A", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=False, q_rank=2),
            _mem(u_530_a, "src-530-A", "rdb7_rad_p_000530_0", "chan_7c75611f2ab83f1e", is_rep=True, q_rank=6),
            _mem(u_266_a, "src-266-A", "rdb7_rad_p_000266_0", "chan_266_a", is_rep=True, q_rank=7),
            # 4 unaudited discordant A memberships (2 on 000582_0, 2 unique on 000838_0 with duplicate raw member on u4)
            _mem(u1, "src-u1-A", "rdb7_rad_p_000582_0", "chan_dd1e04463d17744f", is_rep=True, in_q=True, q_rank=9, ea=34.25),
            _mem(u2, "src-u2-nonrep-A", "rdb7_rad_p_000582_0", "chan_old_u2", is_rep=False, in_q=False, q_rank=None, rmsd=0.0091, ea=42.0),
            _mem(u3, "src-u3-rep-A", "rdb7_rad_p_000838_0", "chan_old_u3", is_rep=True, in_q=False, q_rank=None, ea=62.58),
            _mem(u4, "src-u4-rep-A", "rdb7_rad_p_000838_0", "chan_old_u4", is_rep=True, in_q=False, q_rank=None, ea=59.86),
            _mem(u4, "src-u4-dup-A", "rdb7_rad_p_000838_0", "chan_old_u4", is_rep=False, in_q=False, q_rank=None, rmsd=0.024, ea=60.02),
        ],
        tokens["B_v4"]: [
            _mem(f_r1, "src-fr1-B", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=False, q_rank=1),
            _mem(f_r2, "src-fr2-B", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=True, q_rank=2),
            _mem(u2, "src-u2-rep-B", "rdb7_rad_p_000582_0", "chan_old_u2", is_rep=True, in_q=False, q_rank=None, ea=41.7),
            _mem(u4, "src-u4-B", "rdb7_rad_p_000838_0", "chan_old_u4", is_rep=False, in_q=False, q_rank=None, rmsd=0.01, ea=60.2),
        ],
        tokens["D1_v4"]: [
            _mem(f_r1, "src-fr1-D1", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=False, q_rank=1),
            _mem(u5, "src-u5-rep-D1", "rdb7_rad_p_000530_0", "chan_952e07cb8c9913c8", is_rep=True, in_q=True, q_rank=8, ea=29.79),
        ],
        tokens["G_NFT"]: [
            _mem(f_r1, "src-fr1-G", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=True, q_rank=1),
            _mem(f_g, "src-fg-G", "rdb7_rad_p_000565_0", "chan_6e04d3368bf73278", is_rep=True, q_rank=3),
            _mem(u2, "src-u2-G", "rdb7_rad_p_000582_0", "chan_old_u2", is_rep=False, in_q=False, q_rank=None, rmsd=0.015, ea=41.87),
            _mem(u4, "src-u4-G", "rdb7_rad_p_000838_0", "chan_old_u4", is_rep=False, in_q=False, q_rank=None, rmsd=0.012, ea=59.59),
        ],
        tokens["H_NFT_D1"]: [
            _mem(f_h, "src-fh-H", "rdb7_rad_p_000565_0", "chan_a55a80327126f8fb", is_rep=True, q_rank=0),
            _mem(f_r1, "src-fr1-H", "rdb7_rad_p_000565_0", "chan_244dfb07b54fd6ed", is_rep=False, q_rank=1),
            _mem(u_582_h, "src-582-H", "rdb7_rad_p_000582_0", "chan_dd1e04463d17744f", is_rep=True, q_rank=4),
            _mem(u_838_h, "src-838-H", "rdb7_rad_p_000838_0", "chan_09f2825a551d700a", is_rep=True, q_rank=5),
            # Shared u4 on 000838_0 (where H ALREADY hits) and target u5 on 000530_0 (where A hits)
            _mem(u4, "src-u4-nonrep-H", "rdb7_rad_p_000838_0", "chan_old_u4", is_rep=False, in_q=False, q_rank=None, rmsd=0.02, ea=60.0),
            _mem(u5, "src-u5-nonrep-H", "rdb7_rad_p_000530_0", "chan_952e07cb8c9913c8", is_rep=False, in_q=True, q_rank=8, rmsd=0.0329, ea=29.78),
        ],
    }

    membership_path = q_dir / "v4_1_v4blind_queue_membership_opaque.json"
    atomic_write_json(
        membership_path,
        {
            "schema": "rxnrlvr-v4-1-queue-membership-opaque/v1",
            "split": "v4_blind",
            "queue_file": str(queue_path),
            "queue_sha256": q_sha,
            "token_files": token_files_meta,
            "token_to_members": token_to_members,
        },
        write_sha256=True,
    )

    # Frozen top-40 verdicts (8 verdicts here: 4 on 000565_0 + 4 on discordant parents)
    # On 000565_0: f_r2 is rigidly rotated/translated copy of f_r1 with -0.00005 Eh lower R energy (~0.0314 kcal/mol)
    frozen_verdicts = [
        _make_dft_verdict(
            cand_uuid=f_h,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            passed=True,
            priority_rank=0,
            r_energy_eh=-172.3688508,
            barrier_fwd_kcal=22.7751,
            barrier_rev_kcal=57.6564,
            discovered_chan_key="chan_a55a80327126f8fb",
            archived_dft_chan_key="chan_a55a80327126f8fb",
            ts_s2=0.0278,
        ),
        _make_dft_verdict(
            cand_uuid=f_r1,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            passed=True,
            priority_rank=1,
            r_energy_eh=-172.3688189,
            barrier_fwd_kcal=26.6234,
            barrier_rev_kcal=44.4973,
            discovered_chan_key="chan_244dfb07b54fd6ed",
            archived_dft_chan_key="chan_244dfb07b54fd6ed",
            ts_s2=0.0828,
        ),
        _make_dft_verdict(
            cand_uuid=f_r2,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=_rot_z(r0, 0.7),
            ts_coords=_rot_z(ts_ring, 0.7),
            p_coords=_rot_z(p_ring, 0.7),
            passed=True,
            priority_rank=2,
            r_energy_eh=-172.3688706,
            barrier_fwd_kcal=26.6050,
            barrier_rev_kcal=44.4486,
            discovered_chan_key="chan_244dfb07b54fd6ed",
            archived_dft_chan_key="chan_244dfb07b54fd6ed",
            ts_s2=0.0860,
        ),
        _make_dft_verdict(
            cand_uuid=f_g,
            reactant_id="rdb7_rad_p_000565_0",
            z=z,
            r_coords=r0 + 0.002,
            ts_coords=ts_hshift + 0.003,
            p_coords=p_hshift + 0.002,
            passed=False,
            failure_reason="product_mismatch",
            rerouted=True,
            priority_rank=3,
            r_energy_eh=-172.3688684,
            barrier_fwd_kcal=22.7778,
            barrier_rev_kcal=57.6483,
            discovered_chan_key="chan_6e04d3368bf73278",
            archived_dft_chan_key="chan_a55a80327126f8fb",
            ts_s2=0.0273,
        ),
        _make_dft_verdict(
            cand_uuid=u_582_h,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            passed=True,
            priority_rank=4,
            r_energy_eh=-208.257672,
            barrier_fwd_kcal=25.5284,
            discovered_chan_key="chan_dd1e04463d17744f",
            archived_dft_chan_key="chan_dd1e04463d17744f",
        ),
        _make_dft_verdict(
            cand_uuid=u_838_h,
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            passed=True,
            priority_rank=5,
            r_energy_eh=-247.541543,
            barrier_fwd_kcal=46.8940,
            discovered_chan_key="chan_09f2825a551d700a",
            archived_dft_chan_key="chan_09f2825a551d700a",
        ),
        _make_dft_verdict(
            cand_uuid=u_530_a,
            reactant_id="rdb7_rad_p_000530_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            passed=True,
            priority_rank=6,
            r_energy_eh=-318.538199,
            barrier_fwd_kcal=21.2500,
            discovered_chan_key="chan_7c75611f2ab83f1e",
            archived_dft_chan_key="chan_7c75611f2ab83f1e",
        ),
        _make_dft_verdict(
            cand_uuid=u_266_a,
            reactant_id="rdb7_rad_p_000266_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            passed=True,
            priority_rank=7,
            r_energy_eh=-210.100000,
            barrier_fwd_kcal=18.5000,
            discovered_chan_key="chan_266_a",
            archived_dft_chan_key="chan_266_a",
        ),
    ]
    verdicts_path = dft_dir / "v4_2_anon_verdicts_gpu4pyscf.json"
    atomic_write_json(
        verdicts_path,
        {
            "schema": "rxnrlvr-v3-2-anon-verdicts/v1",
            "track": "gpu4pyscf",
            "method": "wb97x/def2-svp",
            "basis": "def2-svp",
            "hessian_method": "analytic",
            "n_verdicts": len(frozen_verdicts),
            "verdicts": frozen_verdicts,
        },
        write_sha256=True,
    )

    decoded_path = dft_dir / "v4_2_decoded_v4blind_gpu4pyscf.json"
    atomic_write_json(
        decoded_path,
        {
            "schema": "rxnrlvr-v4-2-blind-decode/v1",
            "split": "v4_blind",
            "track": "gpu4pyscf",
            "arm_order": ["A_kekule_zs", "B_v4", "D1_v4", "G_NFT", "H_NFT_D1"],
            "token_to_arm": token_to_arm,
            "parent_universe": {"n_parents": len(parents), "reactant_ids": parents},
            "arms": {
                "A_kekule_zs": {
                    "metrics_by_k": {
                        "K=1": {"audited": 2, "unaudited": 2, "passed": 2, "ge1_count": 2, "low_barrier_40_ge1_count": 2},
                        "K=4": {"audited": 4, "unaudited": 4, "passed": 4, "ge1_count": 3, "low_barrier_40_ge1_count": 3},
                    }
                },
                "H_NFT_D1": {
                    "metrics_by_k": {
                        "K=1": {"audited": 2, "unaudited": 1, "passed": 2, "ge1_count": 2, "low_barrier_40_ge1_count": 2},
                        "K=4": {"audited": 4, "unaudited": 2, "passed": 4, "ge1_count": 3, "low_barrier_40_ge1_count": 2},
                    }
                },
            },
            "per_parent_breakdown": [{"reactant_id": p} for p in parents],
        },
        write_sha256=True,
    )

    return {
        "v4_queue": queue_path,
        "v4_membership": membership_path,
        "v4_verdicts": verdicts_path,
        "v4_decoded": decoded_path,
        "v4_anon_dir": anon_dir,
        "out_dir": tmp_path / "v5_1_out",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_build_queue_resolves_queue_and_anon_export_and_passes_live_audit_guard(tmp_path: Path) -> None:
    ws = _build_synthetic_v4_workspace(tmp_path)
    pre_shas = {k: sha256_file(ws[k]) for k in ("v4_queue", "v4_membership", "v4_verdicts", "v4_decoded")}

    rc = v51.main(
        [
            "build-queue",
            "--v4-queue-json",
            str(ws["v4_queue"]),
            "--v4-membership-json",
            str(ws["v4_membership"]),
            "--v4-verdicts-json",
            str(ws["v4_verdicts"]),
            "--v4-decoded-json",
            str(ws["v4_decoded"]),
            "--v4-anon-dir",
            str(ws["v4_anon_dir"]),
            "--out-dir",
            str(ws["out_dir"]),
        ]
    )
    assert rc == 0

    # Zero mutation of any V4 input file
    for k, old_sha in pre_shas.items():
        assert sha256_file(ws[k]) == old_sha

    q_out = ws["out_dir"] / "v5_1_issue17_blind_queue_anon.json"
    m_out = ws["out_dir"] / "v5_1_issue17_queue_manifest.json"
    assert q_out.is_file() and Path(f"{q_out}.sha256").is_file()
    assert m_out.is_file() and Path(f"{m_out}.sha256").is_file()
    assert v51.read_sha256_sidecar(Path(f"{q_out}.sha256")) == sha256_file(q_out)
    assert v51.read_sha256_sidecar(Path(f"{m_out}.sha256")) == sha256_file(m_out)

    # Live validation through scripts/v3_2_blind_dft_audit.py's strict loader!
    q_data, q_cands, _q_sha = v32_audit.load_and_validate_blind_queue(q_out)
    assert q_data["schema"] == "blind-quantum-audit-queue/v1"
    assert len(q_cands) == 5
    assert {c["candidate_uuid"] for c in q_cands} == set(v51.DEFAULT_TARGET_UUIDS)

    # Verify zero arm/k/source leakage anywhere in the blinded queue
    raw_text = q_out.read_text(encoding="utf-8")
    for leaked in ("A_kekule_zs", "H_NFT_D1", "B_v4", "D1_v4", "G_NFT", "source_candidate_uuid", "k_idx"):
        assert leaked not in raw_text

    # Verify manifest records exact resolution sources (2 from v4_top64_queue, 3 from v4_anon_export)
    manifest = json.loads(m_out.read_text(encoding="utf-8"))
    assert manifest["n_candidates"] == 5
    assert manifest["n_from_v4_top64_queue"] == 2
    assert manifest["n_from_v4_anon_export_outside_top64"] == 3
    by_u = {e["candidate_uuid"]: e for e in manifest["entries"]}
    assert by_u["d606eeb4385d2b481c8781840463da52"]["source_resolution"] == "v4_top64_queue"
    assert by_u["119ab284874b060c9eee82f2830733ee"]["source_resolution"] == "v4_top64_queue"
    assert by_u["c5f120400179f29098ed69ac618d9fd0"]["source_resolution"] == "v4_anon_export"
    assert by_u["c5f120400179f29098ed69ac618d9fd0"]["rep_arm"] == "B_v4"
    assert by_u["91b4e7299a4ec714f7dbb86486c9b6f2"]["credited_arms"] == [
        "A_kekule_zs",
        "B_v4",
        "G_NFT",
        "H_NFT_D1",
    ]
    # Verify joint= key recomputed into blinded queue while archived key preserved in manifest
    q_by_u = {c["candidate_uuid"]: c for c in q_cands}
    for u, entry in by_u.items():
        assert entry["recomputed_joint_channel_key"] is not None
        assert q_by_u[u]["canonical_channel_key"] == entry["recomputed_joint_channel_key"]
        assert entry["archived_v4_channel_key"] is not None

    # Expected-UUID mismatch fails closed
    with pytest.raises(ValueError, match="do not match expected"):
        v51.build_issue17_queue(
            v4_queue_json=ws["v4_queue"],
            v4_membership_json=ws["v4_membership"],
            v4_verdicts_json=ws["v4_verdicts"],
            v4_decoded_json=ws["v4_decoded"],
            v4_anon_dir=ws["v4_anon_dir"],
            out_dir=tmp_path / "mismatch_out",
            expected_uuids=("wrong_uuid_only",),
        )


def test_analyze_sha256_lock_shared_crediting_000565_and_compact_evidence(tmp_path: Path) -> None:
    ws = _build_synthetic_v4_workspace(tmp_path)
    v51.build_issue17_queue(
        v4_queue_json=ws["v4_queue"],
        v4_membership_json=ws["v4_membership"],
        v4_verdicts_json=ws["v4_verdicts"],
        v4_decoded_json=ws["v4_decoded"],
        v4_anon_dir=ws["v4_anon_dir"],
        out_dir=ws["out_dir"],
    )
    manifest_p = ws["out_dir"] / "v5_1_issue17_queue_manifest.json"
    z = [6, 6, 6, 1, 1, 1]
    r0 = _make_chain_geom(z)
    p_ring = _make_chain_geom(z, ring_close=True)
    p_hshift = _make_chain_geom(z, h_shift=True)
    p_brk01 = _make_chain_geom(z, break_bond_01=True)
    ts_ring = 0.5 * (r0 + p_ring)
    ts_hshift = 0.5 * (r0 + p_hshift)
    ts_brk01 = 0.5 * (r0 + p_brk01)

    u1, u2, u3, u4, u5 = v51.DEFAULT_TARGET_UUIDS
    new_verdicts = [
        # u1 (000582_0, A): PASS (low barrier 25.5 kcal/mol -> flips 000582_0 to both_hit!)
        _make_dft_verdict(
            cand_uuid=u1,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            passed=True,
            priority_rank=0,
            barrier_fwd_kcal=25.5,
            archived_dft_chan_key="chan_new_u1",
        ),
        # u2 (000582_0, A/B/G): FAIL ts_nu2_not_positive -> non_index1
        _make_dft_verdict(
            cand_uuid=u2,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_brk01,
            p_coords=None,
            passed=False,
            failure_reason="ts_nu2_not_positive",
            conn_label="not_run_non_index1",
            ts_nu2=-45.0,
            priority_rank=1,
        ),
        # u3 (000838_0, A): FAIL index1_both_R
        _make_dft_verdict(
            cand_uuid=u3,
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_brk01,
            p_coords=r0,
            passed=False,
            failure_reason="index1_both_R",
            conn_label="both_R",
            priority_rank=2,
        ),
        # u4 (000838_0, SHARED A/B/G/H!): PASS at 55.0 kcal/mol (>40 kcal/mol)
        # -> flips 000838_0 to both_hit for A & H, gives H ge2 on 000838_0, and credits B & G too!
        _make_dft_verdict(
            cand_uuid=u4,
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_ring,
            p_coords=p_ring,
            passed=True,
            priority_rank=3,
            barrier_fwd_kcal=55.0,
            archived_dft_chan_key="chan_new_u4",
        ),
        # u5 (000530_0, shared D1/H): rerouted_certified (NOT strict pass -> 000530_0 does NOT flip!)
        _make_dft_verdict(
            cand_uuid=u5,
            reactant_id="rdb7_rad_p_000530_0",
            z=z,
            r_coords=r0,
            ts_coords=ts_hshift,
            p_coords=p_hshift,
            passed=False,
            failure_reason="product_mismatch",
            rerouted=True,
            priority_rank=4,
            barrier_fwd_kcal=29.0,
            archived_dft_chan_key="chan_new_u5",
        ),
    ]
    new_v_path = ws["out_dir"] / "v5_1_anon_verdicts_gpu4pyscf.json"
    atomic_write_json(
        new_v_path,
        {
            "schema": "rxnrlvr-v3-2-anon-verdicts/v1",
            "track": "gpu4pyscf",
            "method": "wb97x/def2-svp",
            "basis": "def2-svp",
            "hessian_method": "analytic",
            "n_verdicts": len(new_verdicts),
            "verdicts": new_verdicts,
        },
        write_sha256=False,  # intentionally omitted first to test fail-closed lock
    )

    out_diag = ws["out_dir"] / "v5_1_issue17_diag.json"
    out_ev = ws["out_dir"] / "v5_1_issue17_diag_compact.json"

    # 1. Fail-closed when SHA-256 sidecar missing
    with pytest.raises(FileNotFoundError, match="SHA-256 sidecar missing"):
        v51.analyze_issue17_posthoc(
            new_verdicts_json=new_v_path,
            queue_manifest_json=manifest_p,
            v4_queue_json=ws["v4_queue"],
            v4_membership_json=ws["v4_membership"],
            v4_verdicts_json=ws["v4_verdicts"],
            v4_decoded_json=ws["v4_decoded"],
            out_json=out_diag,
        )

    # 2. Explicit allow-missing-sha256 succeeds and records sha256_verified=False
    v51.analyze_issue17_posthoc(
        new_verdicts_json=new_v_path,
        allow_missing_sha256=True,
        queue_manifest_json=manifest_p,
        v4_queue_json=ws["v4_queue"],
        v4_membership_json=ws["v4_membership"],
        v4_verdicts_json=ws["v4_verdicts"],
        v4_decoded_json=ws["v4_decoded"],
        out_json=out_diag,
        bootstrap_resamples=200,
    )
    assert json.loads(out_diag.read_text(encoding="utf-8"))["sha256_lock"]["sha256_verified"] is False

    # 3. Corrupted sidecar fails closed with ValueError
    sidecar = Path(f"{new_v_path}.sha256")
    sidecar.write_text(f"{'0' * 64}  {new_v_path.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        v51.analyze_issue17_posthoc(
            new_verdicts_json=new_v_path,
            queue_manifest_json=manifest_p,
            v4_queue_json=ws["v4_queue"],
            v4_membership_json=ws["v4_membership"],
            v4_verdicts_json=ws["v4_verdicts"],
            v4_decoded_json=ws["v4_decoded"],
            out_json=out_diag,
        )

    # 4. Valid SHA-256 sidecar -> full CLI analyze + compact evidence output
    actual_sha = sha256_file(new_v_path)
    sidecar.write_text(f"{actual_sha}  {new_v_path.name}\n", encoding="utf-8")
    v4_dec_sha_before = sha256_file(ws["v4_decoded"])

    rc = v51.main(
        [
            "analyze",
            "--new-verdicts-json",
            str(new_v_path),
            "--queue-manifest-json",
            str(manifest_p),
            "--v4-queue-json",
            str(ws["v4_queue"]),
            "--v4-membership-json",
            str(ws["v4_membership"]),
            "--v4-verdicts-json",
            str(ws["v4_verdicts"]),
            "--v4-decoded-json",
            str(ws["v4_decoded"]),
            "--out-json",
            str(out_diag),
            "--evidence-out",
            str(out_ev),
            "--bootstrap-resamples",
            "500",
        ]
    )
    assert rc == 0
    assert sha256_file(ws["v4_decoded"]) == v4_dec_sha_before

    diag = json.loads(out_diag.read_text(encoding="utf-8"))
    assert diag["v4_archive_modified"] is False
    assert diag["sha256_lock"]["sha256_verified"] is True

    # Failure ledger check
    supp_ledger = diag["failure_bucket_ledger"]["supplemental_only"]
    assert supp_ledger["n_verdicts"] == 5
    cb = supp_ledger["canonical_buckets"]
    assert cb["verified_one_R"] == 2
    assert cb["non_index1"] == 1
    assert cb["index1_both_R"] == 1
    assert cb["rerouted_certified"] == 1
    assert cb["clash"] == 0 and cb["scf_fail"] == 0 and cb["budget_exhausted"] == 0

    # Shared-UUID crediting check:
    # - A_kekule_zs: frozen ge1=3 (000565, 000530, 000266) -> post-hoc ge1=5 (+u1 on 000582, +u4 on 000838)
    #   low_barrier_40: frozen=3 -> post-hoc=4 (+u1 at 25.5; u4 is 55.0 > 40!)
    # - H_NFT_D1: frozen ge1=3 (000565, 000582, 000838), ge2=1 (000565)
    #   -> post-hoc ge1=3 (u5 is rerouted only, not strict!), ge2=2 (+u4 on 000838 gives 2nd distinct channel!), passed_uuids 4->5
    # - B_v4 & G_NFT: BOTH also credited by shared u4 on 000838_0 (ge1 1->2)!
    arms = diag["all_arms_frozen_vs_post_hoc"]
    assert arms["A_kekule_zs"]["frozen_top40"]["ge1_count"] == 3
    assert arms["A_kekule_zs"]["post_hoc_supplemental"]["ge1_count"] == 5
    assert arms["A_kekule_zs"]["post_hoc_supplemental"]["low_barrier_ge1_count"] == 4
    assert arms["H_NFT_D1"]["frozen_top40"]["ge1_count"] == 3
    assert arms["H_NFT_D1"]["post_hoc_supplemental"]["ge1_count"] == 3
    assert arms["H_NFT_D1"]["frozen_top40"]["ge2_count"] == 1
    assert arms["H_NFT_D1"]["post_hoc_supplemental"]["ge2_count"] == 2
    assert arms["H_NFT_D1"]["post_hoc_supplemental"]["passed_uuids"] == 5
    assert arms["B_v4"]["delta_ge1_count"] == 1
    assert arms["G_NFT"]["delta_ge1_count"] == 1

    # Paired contrast & flip table
    pc = diag["paired_comparison_baseline_vs_compare"]
    assert pc["frozen_top40"]["ge1"]["delta_count"] == 0  # H(3) - A(3)
    assert pc["post_hoc_supplemental"]["ge1"]["delta_count"] == -2  # H(3) - A(5)
    assert pc["post_hoc_supplemental"]["ge1"]["mcnemar"]["n_a_only"] == 2
    assert pc["post_hoc_supplemental"]["ge1"]["mcnemar"]["n_b_only"] == 0
    assert pc["post_hoc_supplemental"]["low_barrier_ge1"]["delta_count"] == -2  # H(2) - A(4)

    flips = {r["reactant_id"]: r for r in pc["per_parent_flip_table"]}
    assert flips["rdb7_rad_p_000582_0"]["flipped_to_concordant"] is True
    assert flips["rdb7_rad_p_000838_0"]["flipped_to_concordant"] is True
    assert flips["rdb7_rad_p_000530_0"]["flipped_to_concordant"] is False
    assert flips["rdb7_rad_p_000266_0"]["flipped_to_concordant"] is False
    assert flips["rdb7_rad_p_000266_0"]["n_supplemental_uuids_audited"] == 0

    verdict = diag["coverage_bias_vs_complementarity_verdict"]
    assert verdict["classification"] == "mixed_coverage_bias_and_complementarity"
    assert verdict["n_flipped_to_concordant"] == 2
    assert verdict["n_remained_discordant_after_supplemental_audit"] == 1
    assert verdict["n_discordant_zero_candidate_other_arm"] == 1

    # Focus parent 000565_0 deep audit checks
    f565 = diag["focus_parent_000565_audit"]
    assert f565["new_dft_calls_used"] == 0
    assert f565["n_focal_verdicts"] == 4
    assert f565["n_distinct_strict_joint_channels"] == 2
    assert f565["non_equivalent_site_merging_detected"] is False
    # Spread between -172.3688189 and -172.3688706 Eh = 0.0000517 * 627.509474 = 0.03244 kcal/mol
    spread = f565["unified_reactant_reference"]["r_conformer_energy_spread_kcal"]
    assert spread is not None and math.isclose(spread, 0.032442, abs_tol=1e-3)
    assert f565["unified_reactant_reference"]["conformer_baseline_consistent_within_0p1_kcal"] is True

    # Check rotated ring-closure pair (f_r1 vs f_r2) has ~0 Kabsch RMSD & identical joint channel
    f_h, f_r1, f_r2, f_g = v51.DEFAULT_FOCUS_PARENT_TARGET_UUIDS
    pair_map = {(p["uuid_a"], p["uuid_b"]): p for p in f565["pairwise_kabsch_rmsds"]}
    ring_pair = pair_map.get((f_r1, f_r2)) or pair_map[(f_r2, f_r1)]
    assert ring_pair["same_recomputed_joint_channel"] is True
    assert ring_pair["ts_rmsd"]["all_atom_ang"] < 1e-5
    assert ring_pair["r_rmsd"]["all_atom_ang"] < 1e-5

    # Check rerouted G vs strict H comparison (f_g vs f_h)
    rv = [c for c in f565["rerouted_vs_strict_comparisons"] if c["strict_uuid"] == f_h]
    assert len(rv) == 1
    assert rv[0]["rerouted_uuid"] == f_g
    assert rv[0]["same_recomputed_joint_channel"] is True
    assert rv[0]["exact_same_atom_indexed_edits"] is True
    assert rv[0]["ts_rmsd"]["all_atom_ang"] < 0.01

    # Check explicit atom-mapped bond edits & exact canonical_channel_key / canonical_graph_key parity on f_h
    v565_by_u = {r["candidate_uuid"]: r for r in f565["verdicts"]}
    edits_h = v565_by_u[f_h]["atom_mapped_edits"]
    assert edits_h["n_broken"] == 1 and edits_h["broken_bonds"][0]["atoms"] == [0, 3]
    assert edits_h["broken_bonds"][0]["involves_h"] is True
    assert edits_h["n_formed"] == 1 and edits_h["formed_bonds"][0]["atoms"] == [2, 3]
    z_arr = np.asarray(z, dtype=np.int32)
    exp_joint_key, _ = canonical_channel_key(
        z_arr, covalent_adjacency(z_arr, r0), covalent_adjacency(z_arr, p_hshift), charge=0.0, uhf=1
    )
    exp_p_gkey, _ = canonical_graph_key(z_arr, covalent_adjacency(z_arr, p_hshift), charge=0.0, uhf=1)
    assert v565_by_u[f_h]["recomputed_joint_channel_key"] == exp_joint_key
    assert v565_by_u[f_h]["recomputed_p_graph_key"] == exp_p_gkey
    assert v565_by_u[f_h]["r_dft_matches_queue_r_topology"] is True
    assert v565_by_u[f_h]["r_dft_exact_atom_adj_matches_queue_r"] is True

    # Missing manifest UUID and overlap with frozen top-40 both fail closed
    partial_v_path = ws["out_dir"] / "v5_1_partial.json"
    atomic_write_json(partial_v_path, {"verdicts": new_verdicts[:4]}, write_sha256=True)
    with pytest.raises(ValueError, match="missing 1 expected manifest UUID"):
        v51.analyze_issue17_posthoc(
            new_verdicts_json=partial_v_path,
            queue_manifest_json=manifest_p,
            v4_queue_json=ws["v4_queue"],
            v4_membership_json=ws["v4_membership"],
            v4_verdicts_json=ws["v4_verdicts"],
            v4_decoded_json=ws["v4_decoded"],
            out_json=tmp_path / "fail_partial.json",
        )

    overlap_v_path = ws["out_dir"] / "v5_1_overlap.json"
    frozen_first = json.loads(ws["v4_verdicts"].read_text(encoding="utf-8"))["verdicts"][0]
    atomic_write_json(overlap_v_path, {"verdicts": new_verdicts + [frozen_first]}, write_sha256=True)
    with pytest.raises(ValueError, match="overlap with frozen top-40"):
        v51.analyze_issue17_posthoc(
            new_verdicts_json=overlap_v_path,
            queue_manifest_json=manifest_p,
            v4_queue_json=ws["v4_queue"],
            v4_membership_json=ws["v4_membership"],
            v4_verdicts_json=ws["v4_verdicts"],
            v4_decoded_json=ws["v4_decoded"],
            out_json=tmp_path / "fail_overlap.json",
        )

    # Compact evidence JSON strips bulky coordinates while preserving analytical payloads
    compact = json.loads(out_ev.read_text(encoding="utf-8"))
    assert compact["schema"] == v51.COMPACT_EVIDENCE_SCHEMA
    assert compact["source_full_diag_sha256"] == sha256_file(out_diag)
    for row in compact["supplemental_verdicts"]:
        for stripped in ("ts_coords_ang", "r_coords_dft_ang", "p_coords_dft_ang"):
            assert stripped not in row
    assert compact["focus_parent_000565_audit"]["n_distinct_strict_joint_channels"] == 2


def test_focus_parent_detects_non_equivalent_site_merging_under_joint_key() -> None:
    """Two verdicts sharing a stale archived chan_* key but breaking non-equivalent sites MUST split."""
    # Asymmetric 4-heavy-atom chain C0-C1-C2-O3 (plus H's) so breaking C0-C1 vs C1-C2 are non-equivalent
    z = [6, 6, 6, 8, 1, 1]
    r0 = np.array(
        [
            [0.00, 0.00, 0.00],  # C0 (deg 2: C1, H4)
            [1.50, 0.00, 0.00],  # C1 (deg 2: C0, C2)
            [3.00, 0.00, 0.00],  # C2 (deg 3: C1, O3, H5)
            [4.35, 0.00, 0.00],  # O3 (deg 1: C2)
            [-0.90, 0.60, 0.00],  # H4 on C0
            [3.00, 1.05, 0.00],  # H5 on C2
        ],
        dtype=np.float64,
    )
    p_brk_c0c1 = r0.copy()
    p_brk_c0c1[0] += np.array([-2.0, 0.0, 0.0])
    p_brk_c0c1[4] += np.array([-2.0, 0.0, 0.0])
    p_brk_c1c2 = r0.copy()
    p_brk_c1c2[2] += np.array([2.0, 0.0, 0.0])
    p_brk_c1c2[3] += np.array([2.0, 0.0, 0.0])
    p_brk_c1c2[5] += np.array([2.0, 0.0, 0.0])

    # Intentionally assign the SAME stale archived_dft_chan_key to both non-equivalent cleavages
    verdicts_doc = {
        "verdicts": [
            _make_dft_verdict(
                cand_uuid="u_site_a",
                reactant_id="parent_asym",
                z=z,
                r_coords=r0,
                ts_coords=0.5 * (r0 + p_brk_c0c1),
                p_coords=p_brk_c0c1,
                passed=True,
                archived_dft_chan_key="chan_stale_merged",
            ),
            _make_dft_verdict(
                cand_uuid="u_site_b",
                reactant_id="parent_asym",
                z=z,
                r_coords=r0,
                ts_coords=0.5 * (r0 + p_brk_c1c2),
                p_coords=p_brk_c1c2,
                passed=True,
                archived_dft_chan_key="chan_stale_merged",
            ),
        ]
    }
    res = v51.analyze_focus_parent_000565(
        focus_parent="parent_asym",
        verdicts_doc=verdicts_doc,
        queue_doc={"candidates": []},
        uuid_to_members={"u_site_a": [{"arm": "A"}], "u_site_b": [{"arm": "H"}]},
        focus_target_uuids=("u_site_a", "u_site_b"),
    )
    assert res["non_equivalent_site_merging_detected"] is True
    assert "chan_stale_merged" in res["split_archived_channel_keys"]
    assert len(res["split_archived_channel_keys"]["chan_stale_merged"]) == 2
    assert res["n_distinct_strict_joint_channels"] == 2


def test_analyze_all_fail_confirms_real_complementarity_and_all_failure_buckets(tmp_path: Path) -> None:
    ws = _build_synthetic_v4_workspace(tmp_path)
    v51.build_issue17_queue(
        v4_queue_json=ws["v4_queue"],
        v4_membership_json=ws["v4_membership"],
        v4_verdicts_json=ws["v4_verdicts"],
        v4_decoded_json=ws["v4_decoded"],
        v4_anon_dir=ws["v4_anon_dir"],
        out_dir=ws["out_dir"],
    )
    manifest_p = ws["out_dir"] / "v5_1_issue17_queue_manifest.json"
    z = [6, 6, 6, 1, 1, 1]
    r0 = _make_chain_geom(z)
    u1, u2, u3, u4, u5 = v51.DEFAULT_TARGET_UUIDS

    all_fail_verdicts = [
        _make_dft_verdict(
            cand_uuid=u1,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=r0,
            p_coords=None,
            passed=False,
            failure_reason="clash",
            conn_label="not_run_clash",
        ),
        _make_dft_verdict(
            cand_uuid=u2,
            reactant_id="rdb7_rad_p_000582_0",
            z=z,
            r_coords=r0,
            ts_coords=r0,
            p_coords=None,
            passed=False,
            failure_reason="scf_fail",
            conn_label="not_run_scf_fail",
        ),
        _make_dft_verdict(
            cand_uuid=u3,
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=r0,
            p_coords=None,
            passed=False,
            failure_reason="curvature_unconfirmed",
            curvature_unconfirmed=True,
            conn_label="not_run_curvature_unconfirmed",
        ),
        _make_dft_verdict(
            cand_uuid=u4,
            reactant_id="rdb7_rad_p_000838_0",
            z=z,
            r_coords=r0,
            ts_coords=r0,
            p_coords=None,
            passed=False,
            failure_reason="budget_exhausted",
            budget_exhausted=True,
            conn_label="budget_exhausted",
        ),
        _make_dft_verdict(
            cand_uuid=u5,
            reactant_id="rdb7_rad_p_000530_0",
            z=z,
            r_coords=r0,
            ts_coords=r0,
            p_coords=None,
            passed=False,
            failure_reason="index1_no_R",
            conn_label="no_R",
        ),
    ]
    new_v_path = ws["out_dir"] / "v5_1_all_fail.json"
    atomic_write_json(
        new_v_path,
        {"schema": "rxnrlvr-v3-2-anon-verdicts/v1", "verdicts": all_fail_verdicts},
        write_sha256=True,
    )
    out_diag = ws["out_dir"] / "v5_1_all_fail_diag.json"
    v51.analyze_issue17_posthoc(
        new_verdicts_json=new_v_path,
        queue_manifest_json=manifest_p,
        v4_queue_json=ws["v4_queue"],
        v4_membership_json=ws["v4_membership"],
        v4_verdicts_json=ws["v4_verdicts"],
        v4_decoded_json=ws["v4_decoded"],
        out_json=out_diag,
        bootstrap_resamples=200,
    )
    diag = json.loads(out_diag.read_text(encoding="utf-8"))
    cb = diag["failure_bucket_ledger"]["supplemental_only"]["canonical_buckets"]
    assert cb["clash"] == 1
    assert cb["scf_fail"] == 1
    assert cb["curvature_unconfirmed"] == 1
    assert cb["budget_exhausted"] == 1
    assert cb["index1_no_R"] == 1
    assert cb["verified_one_R"] == 0
    assert diag["coverage_bias_vs_complementarity_verdict"]["classification"] == "real_complementarity_confirmed"
    assert diag["coverage_bias_vs_complementarity_verdict"]["n_flipped_to_concordant"] == 0


def test_v5_1_script_is_torch_free_and_pins_threads() -> None:
    code = (
        "import importlib.util, os, sys\n"
        "sys.modules['torch'] = None\n"
        f"spec = importlib.util.spec_from_file_location('v51_chk', {str(SCRIPT_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['v51_chk'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "assert os.environ.get('OMP_NUM_THREADS') == '1'\n"
        "assert sys.modules.get('torch') is None\n"
        "print('TORCH_FREE_OK')\n"
    )
    env = {"PATH": "", "PYTHONPATH": str(REPO_ROOT / "src")}
    out = subprocess.check_output([sys.executable, "-c", code], text=True, env=env)
    assert "TORCH_FREE_OK" in out
