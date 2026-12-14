#!/usr/bin/env python3
"""V2-2 (Gate G2): Strictly non-circular black-box hybrid DFT audit via GPU4PySCF (wB97X/def2-SVP).

Must be run in the independent QC environment (xtbflow-qc: PySCF 2.14.0 + GPU4PySCF 1.8.1).
Evaluates frozen SFT vs frozen SE-RLVR (Full-MVP) candidates exported by v2_2_run_rlvr_mvp.py
with hard DFT call budget & wall-time limits, zero post-selection, and full failure accounting.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import HARTREE_TO_KCAL_MOL, be_change_reaction_seed, min_interatomic_distance
from rxnrlvr.oracles import MoleculeInput, PySCFDftOracle
from rxnrlvr.rlvr.metrics import exact_mcnemar_pvalue, paired_wilcoxon_pvalue, wilson_ci
from rxnrlvr.verifier.saddle import matrix_free_lowest_modes


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "4"
    ap = argparse.ArgumentParser(description="Non-circular black-box GPU4PySCF hybrid DFT audit (V2-2).")
    ap.add_argument("--candidates-json", type=Path, required=True)
    ap.add_argument("--rlvr-results-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["SFT", "SE-RLVR_Full_MVP"])
    ap.add_argument("--top-m", type=int, default=1)
    ap.add_argument("--n-targets", type=int, default=18)
    ap.add_argument("--n-lanczos", type=int, default=4)
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--max-dft-calls", type=int, default=1150)
    ap.add_argument("--max-wall-sec", type=float, default=9600.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    exported = json.loads(args.candidates_json.read_text(encoding="utf-8"))
    rlvr_res = json.loads(args.rlvr_results_json.read_text(encoding="utf-8"))

    oracle = PySCFDftOracle(
        xc=args.xc, basis=args.basis, grid_level=args.grid_level, use_gpu=True, conv_tol=1.0e-7, max_cycle=120
    )

    ref_arm = args.arms[0]
    targets = exported[ref_arm][: args.n_targets]
    # Sort smallest-first so budget exhaustion (if any) still yields cleanly paired targets
    target_order = sorted(range(len(targets)), key=lambda i: len(targets[i]["atomic_numbers"]))
    ordered_ids = [targets[i]["reaction_id"] for i in target_order]

    # Map reaction_id -> reactant DFT energy (computed once per blind reactant)
    r_energy_cache: dict[str, float] = {}
    dft_calls = 0
    stop_reason = "completed"

    per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in args.arms}

    for rxn_id in ordered_ids:
        if dft_calls >= args.max_dft_calls:
            stop_reason = "budget_exhausted_dft_calls"
            break
        if (time.monotonic() - t0) >= args.max_wall_sec:
            stop_reason = "budget_exhausted_wall_time"
            break

        # Reactant SP energy once
        rec_ref = next(r for r in exported[ref_arm] if r["reaction_id"] == rxn_id)
        z = np.asarray(rec_ref["atomic_numbers"], dtype=np.int32)
        r_coords = np.asarray(rec_ref["r_coords_ang"], dtype=np.float64)
        b_r = np.asarray(rec_ref["b_r"], dtype=np.float64) if rec_ref["b_r"] is not None else None
        q = float(rec_ref["charge"])
        uhf = int(rec_ref["uhf"])

        mol_r = MoleculeInput(z, r_coords, q, uhf)
        e_r, _, ok_r, _ = oracle.evaluate_one(mol_r, want_forces=False)
        dft_calls += 1
        if ok_r and np.isfinite(e_r):
            r_energy_cache[rxn_id] = e_r

        for arm in args.arms:
            rec_a = next(r for r in exported[arm] if r["reaction_id"] == rxn_id)
            cands = rec_a["candidates"][: args.top_m]
            cand_audits: list[dict[str, Any]] = []
            for c in cands:
                if dft_calls + (1 + 2 * args.n_lanczos) > args.max_dft_calls:
                    stop_reason = "budget_exhausted_dft_calls"
                    break
                x_ts = np.asarray(c["ts_coords_ang"], dtype=np.float64)
                b_pred = np.asarray(c["b_pred"], dtype=np.float64)
                min_d = min_interatomic_distance(x_ts)
                if min_d < 0.65:
                    cand_audits.append({"status": "clash", "converged": False, "is_index1": False})
                    continue

                mol_ts = MoleculeInput(z, x_ts, q, uhf)
                e_ts, f_ts, ok_ts, s2_val = oracle.evaluate_one(mol_ts, want_forces=True)
                dft_calls += 1
                if (not ok_ts) or f_ts is None:
                    cand_audits.append({"status": "scf_fail", "converged": False, "is_index1": False})
                    continue

                g_rms = float(np.sqrt(np.mean(f_ts * f_ts)))
                g_max = float(np.max(np.abs(f_ts)))
                seed_dir = (
                    be_change_reaction_seed(x_ts, b_pred - b_r, fallback_disp=x_ts - r_coords)
                    if b_r is not None
                    else (x_ts - r_coords)
                )
                freqs, _v1, spec_ok, n_h = matrix_free_lowest_modes(
                    oracle, mol_ts, seed_cart_dir=seed_dir, n_lanczos=args.n_lanczos, delta_bohr=2.0e-3
                )
                dft_calls += n_h
                nu1 = float(freqs[0]) if (spec_ok and len(freqs) >= 1) else 0.0
                nu2 = float(freqs[1]) if (spec_ok and len(freqs) >= 2) else 100.0
                is_idx1 = bool(spec_ok and (nu1 < -50.0) and (nu2 > -35.0))
                bar_fwd = (
                    float((e_ts - r_energy_cache[rxn_id]) * HARTREE_TO_KCAL_MOL)
                    if rxn_id in r_energy_cache
                    else None
                )
                ref_bar = rec_ref.get("ref_barrier_fwd_kcal")
                bar_abs_err = (
                    abs(bar_fwd - float(ref_bar))
                    if (bar_fwd is not None and ref_bar is not None and np.isfinite(ref_bar))
                    else None
                )
                cand_audits.append(
                    {
                        "status": "dft_index1" if is_idx1 else "dft_non_index1",
                        "converged": True,
                        "is_index1": is_idx1,
                        "energy_eh": e_ts,
                        "grad_rms_eh_bohr": g_rms,
                        "grad_rms_meh_bohr": g_rms * 1000.0,
                        "grad_max_eh_bohr": g_max,
                        "nu1_cm1": nu1,
                        "nu2_cm1": nu2,
                        "s2_expectation": s2_val,
                        "s2_contam": abs(s2_val - mol_ts.exact_s2),
                        "dft_barrier_fwd_kcal": bar_fwd,
                        "ref_barrier_fwd_kcal": ref_bar,
                        "barrier_abs_err_kcal": bar_abs_err,
                        "online_status": c["online_status"],
                    }
                )
            per_arm_rows[arm].append(
                {
                    "reaction_id": rxn_id,
                    "n_atoms": int(len(z)),
                    "charge": q,
                    "uhf": uhf,
                    "any_dft_index1": any(ca.get("is_index1", False) for ca in cand_audits),
                    "any_converged": any(ca.get("converged", False) for ca in cand_audits),
                    "best_grad_rms_meh_bohr": min(
                        (ca["grad_rms_meh_bohr"] for ca in cand_audits if ca.get("converged")),
                        default=None,
                    ),
                    "best_barrier_abs_err_kcal": min(
                        (
                            ca["barrier_abs_err_kcal"]
                            for ca in cand_audits
                            if ca.get("is_index1") and ca.get("barrier_abs_err_kcal") is not None
                        ),
                        default=None,
                    ),
                    "candidates": cand_audits,
                }
            )
        print(
            f"[DFT audit] {rxn_id} (N={len(z)}, q={q:+.0f}, m={uhf+1}) calls={dft_calls}/{args.max_dft_calls} "
            + " | ".join(
                f"{a}: idx1={per_arm_rows[a][-1]['any_dft_index1']} g={per_arm_rows[a][-1]['best_grad_rms_meh_bohr']}"
                for a in args.arms
            ),
            flush=True,
        )

    # Summarize paired targets audited across all requested arms
    n_paired = min(len(per_arm_rows[a]) for a in args.arms)
    arm_summaries: dict[str, Any] = {}
    for arm in args.arms:
        rows = per_arm_rows[arm][:n_paired]
        n_idx1 = sum(1 for r in rows if r["any_dft_index1"])
        n_conv = sum(1 for r in rows if r["any_converged"])
        grads = [r["best_grad_rms_meh_bohr"] for r in rows if r["best_grad_rms_meh_bohr"] is not None]
        bar_errs = [r["best_barrier_abs_err_kcal"] for r in rows if r["best_barrier_abs_err_kcal"] is not None]
        st_counts: dict[str, int] = {}
        for r in rows:
            for c in r["candidates"]:
                st = c["status"]
                st_counts[st] = st_counts.get(st, 0) + 1
        arm_summaries[arm] = {
            "n_targets": n_paired,
            "dft_scf_converged_rate": float(n_conv / max(n_paired, 1)),
            "dft_index1_rate": float(n_idx1 / max(n_paired, 1)),
            "dft_index1_wilson95": wilson_ci(n_idx1, n_paired),
            "median_grad_rms_meh_bohr": float(np.median(grads)) if grads else None,
            "median_barrier_abs_err_kcal": float(np.median(bar_errs)) if bar_errs else None,
            "status_counts": st_counts,
            "rows": rows,
        }

    # Gate G2 Go/No-Go Evaluation (honest, non-circular)
    sft_rows = per_arm_rows["SFT"][:n_paired]
    full_rows = per_arm_rows["SE-RLVR_Full_MVP"][:n_paired]
    dft_mcnemar = exact_mcnemar_pvalue(
        [r["any_dft_index1"] for r in sft_rows],
        [r["any_dft_index1"] for r in full_rows],
    )
    both_g = [
        (rs["best_grad_rms_meh_bohr"], rf["best_grad_rms_meh_bohr"])
        for rs, rf in zip(sft_rows, full_rows, strict=True)
        if rs["best_grad_rms_meh_bohr"] is not None and rf["best_grad_rms_meh_bohr"] is not None
    ]
    dft_grad_wilcox = (
        paired_wilcoxon_pvalue([x[0] for x in both_g], [x[1] for x in both_g])
        if both_g
        else {"n_pairs": 0, "median_delta": 0.0, "p_value": 1.0}
    )

    sft_online = rlvr_res["arms"]["SFT"]["bh9_blind_online"]
    nodiv_online = rlvr_res["arms"]["SE-RLVR_no_diversity"]["bh9_blind_online"]
    full_online = rlvr_res["arms"]["SE-RLVR_Full_MVP"]["bh9_blind_online"]
    full_train = rlvr_res["arms"]["SE-RLVR_Full_MVP"]["train_summary"]
    sft_t1x_h01 = rlvr_res["arms"]["SFT"]["t1x_test_forgetting_check"]["hit_0.1"]["mean"]
    full_t1x_h01 = rlvr_res["arms"]["SE-RLVR_Full_MVP"]["t1x_test_forgetting_check"]["hit_0.1"]["mean"]

    gate_g2_checks = {
        "bootstrap_elites_nonzero": full_train["elite_archive_size"] >= 5,
        "online_unique_channels_gt_sft": (
            full_online["mean_unique_one_R_channels_per_reactant"]
            > sft_online["mean_unique_one_R_channels_per_reactant"]
        ),
        "online_unique_channels_gt_nodiv": (
            full_online["mean_unique_one_R_channels_per_reactant"]
            >= nodiv_online["mean_unique_one_R_channels_per_reactant"]
        ),
        "no_both_R_explosion": (
            full_online["sample_both_R_rate"] <= sft_online["sample_both_R_rate"] + 0.10
        ),
        "no_t1x_catastrophic_forgetting": full_t1x_h01 >= sft_t1x_h01 - 0.04,
        "blackbox_dft_index1_gt_sft": (
            arm_summaries["SE-RLVR_Full_MVP"]["dft_index1_rate"]
            > arm_summaries["SFT"]["dft_index1_rate"]
        ),
    }
    reward_hacking_detected = bool(
        (full_online["reactant_any_one_R_rate"] > sft_online["reactant_any_one_R_rate"])
        and (
            arm_summaries["SE-RLVR_Full_MVP"]["dft_index1_rate"]
            <= arm_summaries["SFT"]["dft_index1_rate"]
        )
    )

    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#215 (V2-2 Gate G2 Go/No-Go — RLVR MVP + Black-Box Hybrid DFT Audit)",
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(root),
        "auditor_protocol": {
            "oracle": oracle.name,
            "xc": args.xc,
            "basis": args.basis,
            "grid_level": args.grid_level,
            "n_lanczos": args.n_lanczos,
            "top_m": args.top_m,
            "is_non_circular_auditor": True,
        },
        "dft_audit_summaries": arm_summaries,
        "paired_dft_statistics": {
            "mcnemar_index1_full_vs_sft": dft_mcnemar,
            "wilcoxon_grad_rms_full_vs_sft": dft_grad_wilcox,
        },
        "online_mvp_summary_ref": {
            arm: {
                "checkpoint_sha256": rlvr_res["arms"][arm]["checkpoint_sha256"],
                "bh9_blind_any_one_R": rlvr_res["arms"][arm]["bh9_blind_online"]["reactant_any_one_R_rate"],
                "bh9_blind_uniq_chans": rlvr_res["arms"][arm]["bh9_blind_online"]["mean_unique_one_R_channels_per_reactant"],
                "bh9_blind_both_R": rlvr_res["arms"][arm]["bh9_blind_online"]["sample_both_R_rate"],
                "t1x_test_hit_0.1": rlvr_res["arms"][arm]["t1x_test_forgetting_check"]["hit_0.1"]["mean"],
            }
            for arm in ("SFT", "SE-RLVR_no_diversity", "SE-RLVR_Full_MVP")
        },
        "gate_g2_checks": gate_g2_checks,
        "gate_g2_pass": all(gate_g2_checks.values()),
        "single_ended_reward_hacking_signal": reward_hacking_detected,
        "resource_accounting": {
            "stop_reason": stop_reason,
            "dft_calls_consumed": dft_calls,
            "dft_calls_cap": 1200,
            "within_dft_cap": dft_calls <= 1200,
            "dft_wall_sec": round(time.monotonic() - t0, 2),
            "online_ef_calls_consumed": rlvr_res["resource_accounting"]["total_ef_calls"],
            "online_ef_cap": 150_000,
        },
        "claim_limits": [
            "Online RLVR used tblite GFN2-xTB; independent non-circular audit used GPU4PySCF wB97X/def2-SVP with m=4 matrix-free Lanczos (Level-1/DFT spectral audit, not full DFT OptTS+IRC).",
            "If single_ended_reward_hacking_signal is true, Gate G2 stops honestly and blocks scaling into V2-3A until a higher-fidelity online verifier (e.g., SC-Rxn-xTB-CC) is installed on n2.",
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_g2_pass": report["gate_g2_pass"],
                "reward_hacking_signal": reward_hacking_detected,
                "checks": gate_g2_checks,
                "dft_index1_by_arm": {a: arm_summaries[a]["dft_index1_rate"] for a in args.arms},
                "dft_med_grad_meh_by_arm": {a: arm_summaries[a]["median_grad_rms_meh_bohr"] for a in args.arms},
                "dft_calls": dft_calls,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
