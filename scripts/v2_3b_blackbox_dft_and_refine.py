#!/usr/bin/env python3
"""V2-3B (#217): Strictly non-circular black-box hybrid DFT audit across all 5 frozen V2-3A arms,
plus downstream 10-step hybrid DFT GAD refinement speedup benchmark.

Runs in the independent ``xtbflow-qc`` environment (GPU4PySCF wB97X/def2-SVP, grid_level=2).
Supports parallel GPU sharding (--shard-idx / --num-shards) and deterministic aggregation (--merge).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import HARTREE_TO_KCAL_MOL, min_interatomic_distance
from rxnrlvr.oracles import MoleculeInput, PySCFDftOracle
from rxnrlvr.rlvr.metrics import exact_mcnemar_pvalue, paired_wilcoxon_pvalue, wilson_ci
from rxnrlvr.verifier.saddle import gentlest_ascent_search, matrix_free_lowest_modes

ARMS_ORDER: tuple[str, ...] = (
    "SFT",
    "SE-RLVR_no_search",
    "SE-RLVR_no_diversity",
    "SE-RLVR_GFN2_Full",
    "SE-RLVR_HybridMLIP_Full",
)
REFINE_ARMS: tuple[str, ...] = (
    "SFT",
    "SE-RLVR_GFN2_Full",
    "SE-RLVR_HybridMLIP_Full",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _bootstrap_ci(
    values: list[float],
    *,
    stat: str = "mean",
    n_resamples: int = 4_000,
    seed: int = 2026,
) -> dict[str, float | None]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "n": 0}
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boots = fn(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": point, "ci_low": float(lo), "ci_high": float(hi), "n": int(arr.size)}


def _select_audit_targets(
    export_data: dict[str, list[dict[str, Any]]],
    *,
    max_t1x: int = 8,
    max_bh9_rad: int = 14,
    max_bh9_chg: int = 10,
    max_cyclo: int = 8,
) -> list[dict[str, Any]]:
    """Deterministically select balanced cross-quadrant blind targets BEFORE any DFT call."""
    ref_arm = "SFT" if "SFT" in export_data else next(iter(export_data.keys()))
    rows = export_data[ref_arm]
    caps = {
        "t1x_test_phys": max_t1x,
        "bh9_blind_radicals": max_bh9_rad,
        "bh9_blind_charged_heavy": max_bh9_chg,
        "cyclo70_blind_large": max_cyclo,
    }
    counts = {k: 0 for k in caps}
    selected: list[dict[str, Any]] = []
    for row in rows:
        q = row["quadrant"]
        if q in caps and counts[q] < caps[q]:
            selected.append(
                {
                    "quadrant": q,
                    "reaction_id": row["reaction_id"],
                    "atomic_numbers": row["atomic_numbers"],
                    "r_coords_ang": row["r_coords_ang"],
                    "charge": float(row["charge"]),
                    "uhf": int(row["uhf"]),
                    "ref_barrier_fwd_kcal": row.get("ref_barrier_fwd_kcal"),
                }
            )
            counts[q] += 1
    return selected


def _select_refine_ids(targets: list[dict[str, Any]]) -> set[str]:
    """Deterministically pick 12 cross-quadrant targets (3 T1x + 4 BH9 rad + 3 BH9 chg + 2 CYCLO70)."""
    caps = {
        "t1x_test_phys": 3,
        "bh9_blind_radicals": 4,
        "bh9_blind_charged_heavy": 3,
        "cyclo70_blind_large": 2,
    }
    counts = {k: 0 for k in caps}
    chosen: set[str] = set()
    for t in targets:
        q = t["quadrant"]
        if counts.get(q, 0) < caps.get(q, 0):
            chosen.add(t["reaction_id"])
            counts[q] += 1
    return chosen


def _audit_candidate_dft(
    oracle: PySCFDftOracle,
    z: np.ndarray,
    x_ts: np.ndarray,
    charge: float,
    uhf: int,
    e_r_dft: float | None,
    ref_bar: float | None,
    *,
    n_lanczos: int = 4,
) -> dict[str, Any]:
    if min_interatomic_distance(x_ts) < 0.50:
        return {
            "status": "clash",
            "converged": False,
            "is_index1": False,
            "grad_rms_meh_bohr": None,
            "nu1_cm1": None,
            "nu2_cm1": None,
            "n_imag": None,
            "dft_barrier_fwd_kcal": None,
            "barrier_abs_err_kcal": None,
            "spin_contamination": None,
            "dft_calls": 0,
        }
    mol = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    e_ts, f_ts, conv, s2 = oracle.evaluate_one(mol, want_forces=True)
    calls = 1
    if (not conv) or f_ts is None or (not np.isfinite(e_ts)):
        return {
            "status": "scf_fail",
            "converged": False,
            "is_index1": False,
            "grad_rms_meh_bohr": None,
            "nu1_cm1": None,
            "nu2_cm1": None,
            "n_imag": None,
            "dft_barrier_fwd_kcal": None,
            "barrier_abs_err_kcal": None,
            "spin_contamination": None,
            "dft_calls": calls,
        }
    grms_meh = float(np.sqrt(np.mean(f_ts * f_ts)) * 1000.0)
    spin_contam = max(0.0, float(s2 - mol.exact_s2))
    bar_kcal = (
        float((e_ts - e_r_dft) * HARTREE_TO_KCAL_MOL)
        if (e_r_dft is not None and np.isfinite(e_r_dft))
        else None
    )
    bar_err = (
        abs(bar_kcal - float(ref_bar))
        if (bar_kcal is not None and ref_bar is not None and np.isfinite(ref_bar))
        else None
    )

    freqs, _v1, l_ok, l_calls = matrix_free_lowest_modes(
        oracle, mol, n_lanczos=n_lanczos, delta_bohr=1.5e-3
    )
    calls += l_calls
    if (not l_ok) or len(freqs) < 2:
        return {
            "status": "scf_fail",
            "converged": False,
            "is_index1": False,
            "grad_rms_meh_bohr": grms_meh,
            "nu1_cm1": None,
            "nu2_cm1": None,
            "n_imag": None,
            "dft_barrier_fwd_kcal": bar_kcal,
            "barrier_abs_err_kcal": bar_err,
            "spin_contamination": spin_contam,
            "dft_calls": calls,
        }
    nu1 = float(freqs[0])
    nu2 = float(freqs[1])
    n_imag = int(np.sum(freqs < -20.0))
    is_idx1 = bool(nu1 < -50.0 and nu2 > -20.0)
    return {
        "status": "index1" if is_idx1 else "non_index1",
        "converged": True,
        "is_index1": is_idx1,
        "grad_rms_meh_bohr": grms_meh,
        "nu1_cm1": nu1,
        "nu2_cm1": nu2,
        "n_imag": n_imag,
        "dft_barrier_fwd_kcal": bar_kcal,
        "barrier_abs_err_kcal": bar_err,
        "spin_contamination": spin_contam,
        "dft_calls": calls,
        "_v1_cart": _v1,
    }


def _run_10step_dft_refinement(
    oracle: PySCFDftOracle,
    z: np.ndarray,
    x_init: np.ndarray,
    charge: float,
    uhf: int,
    *,
    seed_mode_cart: np.ndarray | None = None,
    init_grad_rms_meh: float | None = None,
    max_steps: int = 10,
    target_meh: float = 5.0,
) -> dict[str, Any]:
    """Run up to 10 steps of adaptive hybrid-DFT GAD refinement (3 DFT calls/step) tracking force drop."""
    from rxnrlvr.geometry import ANGSTROM_PER_BOHR, BOHR_PER_ANGSTROM
    from rxnrlvr.verifier.saddle import internal_mw_basis

    n_at = len(z)
    unit_masses = np.ones(n_at, dtype=np.float64)
    coords_ang = np.asarray(x_init, dtype=np.float64).copy()
    q_int = internal_mw_basis(coords_ang * BOHR_PER_ANGSTROM, unit_masses)
    if seed_mode_cart is not None:
        v = q_int @ (q_int.T @ np.asarray(seed_mode_cart, dtype=np.float64).ravel())
    else:
        v = q_int[:, 0].copy()
    vn = float(np.linalg.norm(v))
    v = v / vn if vn > 1.0e-12 else q_int[:, 0].copy()

    calls = 0
    g0: float | None = float(init_grad_rms_meh) if (init_grad_rms_meh is not None and np.isfinite(init_grad_rms_meh)) else None
    g_best = g0 if g0 is not None else float("inf")
    prev_g = float("inf")
    cur_step_scale = 0.35
    delta_bohr = 2.0e-3
    calls_5 = 0 if (g0 is not None and g0 <= target_meh) else None
    calls_10 = 0 if (g0 is not None and g0 <= 10.0) else None
    steps_done = 0

    if calls_5 is None:
        for st in range(1, max_steps + 1):
            q_int = internal_mw_basis(coords_ang * BOHR_PER_ANGSTROM, unit_masses)
            v = q_int @ (q_int.T @ v)
            vn = float(np.linalg.norm(v))
            if vn < 1.0e-12:
                break
            v /= vn

            dv_ang = (v.reshape(n_at, 3) * delta_bohr) * ANGSTROM_PER_BOHR
            res = oracle.evaluate_batch(
                [
                    MoleculeInput(z, coords_ang, charge, uhf),
                    MoleculeInput(z, coords_ang + dv_ang, charge, uhf),
                    MoleculeInput(z, coords_ang - dv_ang, charge, uhf),
                ],
                want_forces=True,
            )
            calls += res.calls_consumed
            if (not bool(np.all(res.converged))) or res.forces_eh_bohr is None:
                if g0 is None:
                    return {
                        "status": "scf_fail",
                        "init_grad_rms_meh": None,
                        "final_grad_rms_meh": None,
                        "reached_5meh": False,
                        "reached_10meh": False,
                        "calls_to_5meh": None,
                        "calls_to_10meh": None,
                        "total_calls": calls,
                        "steps_executed": steps_done,
                    }
                break

            f0 = res.forces_eh_bohr[0]
            g_meh = float(np.sqrt(np.mean(f0 * f0)) * 1000.0)
            if g0 is None:
                g0 = g_meh
            g_best = min(g_best, g_meh)
            if calls_10 is None and g_meh <= 10.0:
                calls_10 = calls
            if g_meh <= target_meh:
                calls_5 = calls
                steps_done = st
                break

            if np.isfinite(prev_g):
                if g_meh > prev_g * 1.02:
                    cur_step_scale = max(cur_step_scale * 0.5, 0.04)
                elif g_meh < prev_g * 0.98:
                    cur_step_scale = min(cur_step_scale * 1.15, 0.90)
            prev_g = g_meh

            hv_raw = -(res.forces_eh_bohr[1].ravel() - res.forces_eh_bohr[2].ravel()) / (2.0 * delta_bohr)
            hv = q_int @ (q_int.T @ hv_raw)
            rayleigh = float(np.dot(v, hv))
            mode_grad = hv - rayleigh * v
            mg_norm = float(np.linalg.norm(mode_grad))
            if mg_norm > 1.0e-12:
                angle = min(0.45, 0.5 * mg_norm / (abs(rayleigh) + mg_norm + 1.0e-12))
                v = v - angle * (mode_grad / mg_norm)
                v = q_int @ (q_int.T @ v)
                v /= max(float(np.linalg.norm(v)), 1.0e-12)

            u_cart = v.reshape(n_at, 3)
            f_int = (q_int @ (q_int.T @ f0.ravel())).reshape(n_at, 3)
            f_gad = f_int - 2.0 * float(np.sum(f_int * u_cart)) * u_cart
            f_gad = f_gad - np.mean(f_gad, axis=0, keepdims=True)
            dx_ang = f_gad * (cur_step_scale * ANGSTROM_PER_BOHR)
            max_atom = float(np.max(np.linalg.norm(dx_ang, axis=-1)))
            if max_atom > 0.05:
                dx_ang *= 0.05 / max_atom
            cand = coords_ang + dx_ang
            if min_interatomic_distance(cand) < 0.55:
                cur_step_scale *= 0.5
                continue
            coords_ang = cand
            steps_done = st

        # Final force evaluation at post-step geometry if we didn't already converge
        if calls_5 is None and steps_done > 0:
            _, f_fin, ok_fin, _ = oracle.evaluate_one(
                MoleculeInput(z, coords_ang, charge, uhf), want_forces=True
            )
            calls += 1
            if ok_fin and f_fin is not None:
                g_fin = float(np.sqrt(np.mean(f_fin * f_fin)) * 1000.0)
                g_best = min(g_best, g_fin)
                if calls_10 is None and g_fin <= 10.0:
                    calls_10 = calls
                if g_fin <= target_meh:
                    calls_5 = calls

    assert g0 is not None
    return {
        "status": "converged" if calls_5 is not None else "max_steps",
        "init_grad_rms_meh": g0,
        "final_grad_rms_meh": g_best,
        "grad_reduction_ratio": float(g0 / max(g_best, 1.0e-6)),
        "reached_5meh": calls_5 is not None,
        "reached_10meh": calls_10 is not None,
        "calls_to_5meh": calls_5,
        "calls_to_10meh": calls_10,
        "total_calls": calls,
        "steps_executed": steps_done,
    }


def _run_shard(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    export_data = json.loads(args.candidates_json.read_text(encoding="utf-8"))
    targets = _select_audit_targets(
        export_data,
        max_t1x=args.max_t1x,
        max_bh9_rad=args.max_bh9_rad,
        max_bh9_chg=args.max_bh9_chg,
        max_cyclo=args.max_cyclo,
    )
    refine_ids = _select_refine_ids(targets)

    # Index candidates by (arm, reaction_id)
    cand_map: dict[tuple[str, str], dict[str, Any]] = {}
    arms_present = [a for a in ARMS_ORDER if a in export_data]
    for arm in arms_present:
        for row in export_data[arm]:
            cand_map[(arm, row["reaction_id"])] = row

    shard_targets = [
        t for idx, t in enumerate(targets) if (idx % args.num_shards) == args.shard_idx
    ]
    oracle = PySCFDftOracle(
        xc=args.xc,
        basis=args.basis,
        grid_level=args.grid_level,
        use_gpu=not args.cpu_only,
        max_cycle=120,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.json"

    records_out: list[dict[str, Any]] = []
    refine_out: list[dict[str, Any]] = []
    total_dft_calls = 0
    done_ids: set[str] = set()
    if shard_path.exists():
        prev = json.loads(shard_path.read_text(encoding="utf-8"))
        records_out = list(prev.get("records", []))
        refine_out = list(prev.get("refinement", []))
        total_dft_calls = int(prev.get("total_dft_calls", 0))
        done_ids = {r["reaction_id"] for r in records_out}
        print(
            f"=== [V2-3B Shard {args.shard_idx}/{args.num_shards}] Resuming with {len(done_ids)} completed targets ({total_dft_calls} calls) ===",
            flush=True,
        )

    print(
        f"=== [V2-3B Shard {args.shard_idx}/{args.num_shards}] "
        f"targets={len(shard_targets)}/{len(targets)} arms={len(arms_present)} "
        f"xc={args.xc}/{args.basis} gpu={not args.cpu_only} ===",
        flush=True,
    )

    for ti, tgt in enumerate(shard_targets):
        rid = tgt["reaction_id"]
        if rid in done_ids:
            continue
        if total_dft_calls >= args.shard_call_cap:
            print(f"[Shard {args.shard_idx}] Hit shard_call_cap={args.shard_call_cap}, stopping.", flush=True)
            break
        z = np.asarray(tgt["atomic_numbers"], dtype=np.int32)
        x_r = np.asarray(tgt["r_coords_ang"], dtype=np.float64)
        q = float(tgt["charge"])
        uhf = int(tgt["uhf"])
        ref_bar = tgt.get("ref_barrier_fwd_kcal")

        # 1. Reactant DFT single-point energy (once per target)
        e_r, _, ok_r, s2_r = oracle.evaluate_one(
            MoleculeInput(z, x_r, charge=q, uhf=uhf), want_forces=False
        )
        total_dft_calls += 1
        e_r_val = float(e_r) if (ok_r and np.isfinite(e_r)) else None

        arm_audits: dict[str, Any] = {}
        arm_v1_seeds: dict[str, np.ndarray | None] = {}
        for arm in arms_present:
            row = cand_map[(arm, rid)]
            cands = row["candidates"][: args.top_m]
            c_res = []
            for cand in cands:
                x_ts = np.asarray(cand["ts_coords_ang"], dtype=np.float64)
                aud = _audit_candidate_dft(
                    oracle, z, x_ts, q, uhf, e_r_val, ref_bar, n_lanczos=args.n_lanczos
                )
                v1_s = aud.pop("_v1_cart", None)
                if len(c_res) == 0:
                    arm_v1_seeds[arm] = v1_s
                aud["rank"] = int(cand["rank"])
                aud["online_status"] = cand["online_status"]
                aud["online_barrier_fwd_kcal"] = cand.get("online_barrier_fwd_kcal")
                total_dft_calls += int(aud["dft_calls"])
                c_res.append(aud)
            arm_audits[arm] = c_res

        records_out.append(
            {
                "quadrant": tgt["quadrant"],
                "reaction_id": rid,
                "n_atoms": int(len(z)),
                "charge": q,
                "uhf": uhf,
                "ref_barrier_fwd_kcal": ref_bar,
                "r_dft_converged": bool(ok_r),
                "r_dft_energy_eh": e_r_val,
                "r_dft_s2": float(s2_r) if ok_r else None,
                "arms": arm_audits,
            }
        )

        # 2. Downstream 10-step hybrid DFT GAD refinement on the deterministic subset
        if (not args.skip_refine) and (rid in refine_ids) and (total_dft_calls + 130 <= args.shard_call_cap):
            ref_row: dict[str, Any] = {
                "quadrant": tgt["quadrant"],
                "reaction_id": rid,
                "n_atoms": int(len(z)),
                "charge": q,
                "uhf": uhf,
                "arms": {},
            }
            for r_arm in REFINE_ARMS:
                if r_arm not in arms_present:
                    continue
                top0 = cand_map[(r_arm, rid)]["candidates"][0]
                x_init = np.asarray(top0["ts_coords_ang"], dtype=np.float64)
                r_res = _run_10step_dft_refinement(
                    oracle,
                    z,
                    x_init,
                    q,
                    uhf,
                    seed_mode_cart=arm_v1_seeds.get(r_arm),
                    init_grad_rms_meh=arm_audits[r_arm][0].get("grad_rms_meh_bohr"),
                    max_steps=args.refine_steps,
                    target_meh=5.0,
                )
                total_dft_calls += int(r_res["total_calls"])
                ref_row["arms"][r_arm] = r_res
            refine_out.append(ref_row)

        # Incremental checkpoint save after every target (crash-resilient!)
        shard_payload = {
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "host": socket.gethostname(),
            "xc": args.xc,
            "basis": args.basis,
            "grid_level": args.grid_level,
            "n_lanczos": args.n_lanczos,
            "top_m": args.top_m,
            "total_dft_calls": total_dft_calls,
            "wall_sec": round(time.monotonic() - t0, 2),
            "targets_completed": len(records_out),
            "targets_assigned": len(shard_targets),
            "records": records_out,
            "refinement": refine_out,
        }
        shard_path.write_text(json.dumps(shard_payload, indent=2) + "\n", encoding="utf-8")
        idx1_summary = ", ".join(
            f"{a[:8]}:{int(arm_audits[a][0]['is_index1'])}" for a in arms_present
        )
        print(
            f"  [Shard {args.shard_idx} {ti+1}/{len(shard_targets)}] {rid} ({tgt['quadrant']}) "
            f"calls={total_dft_calls} wall={shard_payload['wall_sec']:.0f}s idx1={{{idx1_summary}}}",
            flush=True,
        )


def _summarize_arm(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    n = len(records)
    top1_idx1: list[bool] = []
    bestm_idx1: list[bool] = []
    scf_conv_flags: list[bool] = []
    grad_mehs: list[float] = []
    bar_errs_all: list[float] = []
    bar_errs_idx1: list[float] = []
    spin_contams: list[float] = []
    status_counts: dict[str, int] = {"clash": 0, "scf_fail": 0, "non_index1": 0, "index1": 0}
    outliers: list[dict[str, Any]] = []

    for rec in records:
        cands = rec["arms"][arm]
        c0 = cands[0]
        top1_idx1.append(bool(c0["is_index1"]))
        bestm_idx1.append(any(bool(c["is_index1"]) for c in cands))
        for c in cands:
            st = c["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            scf_conv_flags.append(bool(c["converged"]))
        if c0["grad_rms_meh_bohr"] is not None:
            grad_mehs.append(float(c0["grad_rms_meh_bohr"]))
        if c0["barrier_abs_err_kcal"] is not None:
            bar_errs_all.append(float(c0["barrier_abs_err_kcal"]))
            if c0["is_index1"]:
                bar_errs_idx1.append(float(c0["barrier_abs_err_kcal"]))
        if c0["spin_contamination"] is not None and rec["uhf"] > 0:
            spin_contams.append(float(c0["spin_contamination"]))
        if (not c0["is_index1"]) or (c0["barrier_abs_err_kcal"] is not None and c0["barrier_abs_err_kcal"] > 50.0):
            outliers.append(
                {
                    "reaction_id": rec["reaction_id"],
                    "quadrant": rec["quadrant"],
                    "n_atoms": rec["n_atoms"],
                    "charge": rec["charge"],
                    "uhf": rec["uhf"],
                    "status": c0["status"],
                    "nu1_cm1": c0["nu1_cm1"],
                    "nu2_cm1": c0["nu2_cm1"],
                    "grad_rms_meh_bohr": c0["grad_rms_meh_bohr"],
                    "dft_barrier_fwd_kcal": c0["dft_barrier_fwd_kcal"],
                    "ref_barrier_fwd_kcal": rec["ref_barrier_fwd_kcal"],
                    "barrier_abs_err_kcal": c0["barrier_abs_err_kcal"],
                    "spin_contamination": c0["spin_contamination"],
                }
            )

    n_top1 = sum(top1_idx1)
    n_bestm = sum(bestm_idx1)
    return {
        "n_targets": n,
        "status_counts_all_cands": status_counts,
        "scf_convergence_rate": float(sum(scf_conv_flags) / max(len(scf_conv_flags), 1)),
        "top1_index1_count": n_top1,
        "top1_index1_rate": float(n_top1 / max(n, 1)),
        "top1_index1_wilson95": wilson_ci(n_top1, n),
        "top1_index1_bootstrap95": _bootstrap_ci([float(x) for x in top1_idx1], stat="mean", n_resamples=4_000),
        "best_of_m_index1_count": n_bestm,
        "best_of_m_index1_rate": float(n_bestm / max(n, 1)),
        "best_of_m_index1_wilson95": wilson_ci(n_bestm, n),
        "top1_grad_rms_meh_median_bootstrap95": _bootstrap_ci(grad_mehs, stat="median", n_resamples=4_000),
        "top1_grad_rms_meh_mean": float(np.mean(grad_mehs)) if grad_mehs else None,
        "top1_barrier_mae_kcal": float(np.mean(bar_errs_all)) if bar_errs_all else None,
        "top1_barrier_medae_kcal_bootstrap95": _bootstrap_ci(bar_errs_all, stat="median", n_resamples=4_000),
        "idx1_barrier_medae_kcal": float(np.median(bar_errs_idx1)) if bar_errs_idx1 else None,
        "open_shell_spin_contam_median": float(np.median(spin_contams)) if spin_contams else None,
        "open_shell_spin_contam_max": float(np.max(spin_contams)) if spin_contams else None,
        "outliers": outliers,
    }


def _merge_shards(args: argparse.Namespace) -> None:
    shard_files = sorted(args.out_dir.glob("shard_*_of_*.json"))
    if not shard_files:
        raise FileNotFoundError(f"No shard JSONs found in {args.out_dir}")
    all_records: list[dict[str, Any]] = []
    all_refine: list[dict[str, Any]] = []
    total_dft_calls = 0
    shard_walls: list[float] = []
    meta_sample: dict[str, Any] = {}
    for sf in shard_files:
        d = json.loads(sf.read_text(encoding="utf-8"))
        meta_sample = d
        all_records.extend(d["records"])
        all_refine.extend(d["refinement"])
        total_dft_calls += int(d["total_dft_calls"])
        shard_walls.append(float(d["wall_sec"]))

    all_records.sort(key=lambda r: (r["quadrant"], r["reaction_id"]))
    all_refine.sort(key=lambda r: (r["quadrant"], r["reaction_id"]))
    arms_present = [a for a in ARMS_ORDER if a in all_records[0]["arms"]]

    overall_by_arm = {arm: _summarize_arm(all_records, arm) for arm in arms_present}
    quads = sorted({r["quadrant"] for r in all_records})
    by_quadrant = {
        q: {arm: _summarize_arm([r for r in all_records if r["quadrant"] == q], arm) for arm in arms_present}
        for q in quads
    }

    # Paired exact McNemar & Wilcoxon comparisons vs SFT and HybridMLIP vs GFN2
    paired: dict[str, Any] = {}
    pairs_to_test: list[tuple[str, str]] = []
    if "SFT" in arms_present:
        for arm in arms_present:
            if arm != "SFT":
                pairs_to_test.append((arm, "SFT"))
    if "SE-RLVR_HybridMLIP_Full" in arms_present and "SE-RLVR_GFN2_Full" in arms_present:
        pairs_to_test.append(("SE-RLVR_HybridMLIP_Full", "SE-RLVR_GFN2_Full"))

    for a_hi, a_lo in pairs_to_test:
        b_lo = [bool(r["arms"][a_lo][0]["is_index1"]) for r in all_records]
        b_hi = [bool(r["arms"][a_hi][0]["is_index1"]) for r in all_records]
        g_pairs = [
            (r["arms"][a_lo][0]["grad_rms_meh_bohr"], r["arms"][a_hi][0]["grad_rms_meh_bohr"])
            for r in all_records
            if r["arms"][a_lo][0]["grad_rms_meh_bohr"] is not None
            and r["arms"][a_hi][0]["grad_rms_meh_bohr"] is not None
        ]
        bar_pairs = [
            (r["arms"][a_lo][0]["barrier_abs_err_kcal"], r["arms"][a_hi][0]["barrier_abs_err_kcal"])
            for r in all_records
            if r["arms"][a_lo][0]["barrier_abs_err_kcal"] is not None
            and r["arms"][a_hi][0]["barrier_abs_err_kcal"] is not None
        ]
        paired[f"{a_hi}_vs_{a_lo}"] = {
            "mcnemar_top1_index1": exact_mcnemar_pvalue(b_lo, b_hi),
            "wilcoxon_grad_rms_meh": paired_wilcoxon_pvalue(
                [p[0] for p in g_pairs], [p[1] for p in g_pairs]
            )
            if g_pairs
            else None,
            "wilcoxon_barrier_abs_err": paired_wilcoxon_pvalue(
                [p[0] for p in bar_pairs], [p[1] for p in bar_pairs]
            )
            if bar_pairs
            else None,
        }

    # Summarize 10-step hybrid DFT GAD refinement benchmark
    refine_summary: dict[str, Any] = {}
    if all_refine:
        for r_arm in REFINE_ARMS:
            rows = [r["arms"][r_arm] for r in all_refine if r_arm in r["arms"]]
            if not rows:
                continue
            inits = [r["init_grad_rms_meh"] for r in rows if r["init_grad_rms_meh"] is not None]
            fins = [r["final_grad_rms_meh"] for r in rows if r["final_grad_rms_meh"] is not None]
            r5 = [bool(r["reached_5meh"]) for r in rows]
            r10 = [bool(r["reached_10meh"]) for r in rows]
            c_used = [int(r["total_calls"]) for r in rows]
            refine_summary[r_arm] = {
                "n_targets": len(rows),
                "median_init_grad_rms_meh": float(np.median(inits)) if inits else None,
                "median_final_grad_rms_meh": float(np.median(fins)) if fins else None,
                "reached_5meh_rate": float(sum(r5) / max(len(r5), 1)),
                "reached_10meh_rate": float(sum(r10) / max(len(r10), 1)),
                "mean_calls_10step_or_5meh": float(np.mean(c_used)),
                "total_calls": int(sum(c_used)),
            }

    # Verify frozen V2-3A checkpoint hashes
    g3_hashes: dict[str, Any] = {}
    if args.g3_evidence and args.g3_evidence.exists():
        g3_data = json.loads(args.g3_evidence.read_text(encoding="utf-8"))
        g3_hashes = g3_data.get("frozen_arm_checkpoints", {})

    # Check phase boundary / non-hacking signal
    sft_idx1 = overall_by_arm["SFT"]["top1_index1_rate"] if "SFT" in overall_by_arm else 0.0
    best_rlvr_arm = max(
        [a for a in arms_present if a != "SFT"],
        key=lambda a: (
            overall_by_arm[a]["top1_index1_rate"],
            -(overall_by_arm[a]["top1_grad_rms_meh_median_bootstrap95"]["point"] or 999.0),
        ),
    )
    best_rlvr_idx1 = overall_by_arm[best_rlvr_arm]["top1_index1_rate"]
    reward_hacking_signal = bool(best_rlvr_idx1 < sft_idx1)

    root = Path(__file__).resolve().parents[1]
    evidence = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#217 (V2-3B Non-Circular Black-Box Hybrid DFT Audit & 10-Step Refinement)",
        "host": socket.gethostname(),
        "repo_commit": _git_sha(root),
        "dft_protocol": {
            "engine": "GPU4PySCF (xtbflow-qc)",
            "xc": meta_sample.get("xc", args.xc),
            "basis": meta_sample.get("basis", args.basis),
            "grid_level": meta_sample.get("grid_level", args.grid_level),
            "n_lanczos": meta_sample.get("n_lanczos", args.n_lanczos),
            "top_m": meta_sample.get("top_m", args.top_m),
            "strictly_non_circular": True,
        },
        "frozen_v2_3a_checkpoints": g3_hashes,
        "candidates_json_sha256": _sha256(args.candidates_json) if args.candidates_json.exists() else None,
        "n_blind_targets_audited": len(all_records),
        "quadrant_counts": {q: sum(1 for r in all_records if r["quadrant"] == q) for q in quads},
        "overall_by_arm": overall_by_arm,
        "by_quadrant": by_quadrant,
        "paired_statistics": paired,
        "downstream_10step_dft_refinement": {
            "summary_by_arm": refine_summary,
            "per_target": all_refine,
        },
        "phase_boundary_and_hacking_verdict": {
            "best_rlvr_arm": best_rlvr_arm,
            "sft_top1_index1_rate": sft_idx1,
            "best_rlvr_top1_index1_rate": best_rlvr_idx1,
            "delta_top1_index1_pp": round((best_rlvr_idx1 - sft_idx1) * 100.0, 2),
            "reward_hacking_signal": reward_hacking_signal,
        },
        "resource_accounting": {
            "completed_dft_calls": total_dft_calls,
            "prior_failed_attempt_dft_calls": int(args.prior_lost_calls),
            "total_dft_calls": total_dft_calls + int(args.prior_lost_calls),
            "dft_calls_cap": 4_500,
            "within_dft_cap": (total_dft_calls + int(args.prior_lost_calls)) <= 4_500,
            "ef_semiempirical_calls": 0,
            "n_shards": len(shard_files),
            "shard_wall_sec": shard_walls,
            "max_shard_wall_sec": max(shard_walls),
            "sum_gpu_hours": round(sum(shard_walls) / 3600.0, 3),
        },
        "per_target_records": all_records,
        "claim_limits": [
            "Independent black-box GPU4PySCF wB97X/def2-SVP audit strictly excluded from all training, rewards, early stopping, and checkpoint selection.",
            "Matrix-free Lanczos (m=4) evaluates lowest Morse curvature modes without geometry optimization; full DFT OptTS + exact Hessian + bidirectional DFT IRC certification is performed in V2-4 (#218).",
            "GQC-Rxn-3c is not installed on n2; GPU4PySCF wB97X/def2-SVP serves as the independent hybrid DFT auditor.",
        ],
    }
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [V2-3B MERGED] targets={len(all_records)} total_dft_calls={total_dft_calls}/4500 "
        f"best_arm={best_rlvr_arm} ({best_rlvr_idx1*100:.1f}% vs SFT {sft_idx1*100:.1f}%) "
        f"hacking={reward_hacking_signal} -> {args.out_evidence} ===",
        flush=True,
    )


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    ap = argparse.ArgumentParser(description="V2-3B non-circular black-box hybrid DFT audit.")
    ap.add_argument(
        "--candidates-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_3a/v2_3a_blind_candidates_for_dft.json"),
    )
    ap.add_argument(
        "--g3-evidence",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / "v2_3a_gate_g3_20261214.json",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3b"))
    ap.add_argument(
        "--out-evidence",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / "v2_3b_blackbox_dft_audit_20261215.json",
    )
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--n-lanczos", type=int, default=4)
    ap.add_argument("--top-m", type=int, default=1)
    ap.add_argument("--max-t1x", type=int, default=8)
    ap.add_argument("--max-bh9-rad", type=int, default=14)
    ap.add_argument("--max-bh9-chg", type=int, default=10)
    ap.add_argument("--max-cyclo", type=int, default=8)
    ap.add_argument("--refine-steps", type=int, default=10)
    ap.add_argument("--skip-refine", action="store_true")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-call-cap", type=int, default=1_050)
    ap.add_argument("--prior-lost-calls", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    if args.merge:
        _merge_shards(args)
    else:
        _run_shard(args)


if __name__ == "__main__":
    main()
