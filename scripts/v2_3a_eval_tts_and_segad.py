#!/usr/bin/env python3
"""V2-3A (#216): 5-arm 4-quadrant blind evaluation, Test-Time Scaling (K=1..32),
equal-budget classical single-ended GAD baseline, and frozen DFT candidate export for V2-3B (#217).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rxnrlvr.data import load_records_npz
from rxnrlvr.geometry import covalent_adjacency, min_interatomic_distance
from rxnrlvr.models.flow import collate_records, extract_coords_and_be
from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle
from rxnrlvr.rlvr.metrics import exact_mcnemar_pvalue, paired_wilcoxon_pvalue, wilson_ci
from rxnrlvr.rlvr.trainer import (
    _init_verify_worker,
    _worker_gad_single,
    _worker_verify_single,
    load_checkpoint,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_1b_train_arm import evaluate_t1x_catalog  # noqa: E402

TTS_KS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _classical_se_gad_seeds(
    z: np.ndarray,
    r_coords: np.ndarray,
    n_trials: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Product-free classical single-ended reactant perturbations (bond-stretch + random internal kick)."""
    rng = np.random.default_rng(seed)
    n = len(z)
    adj = covalent_adjacency(z, r_coords)
    bonds = [(int(i), int(j)) for i in range(n) for j in range(i + 1, n) if adj[i, j]]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_trials):
        disp = np.zeros_like(r_coords)
        if bonds and rng.random() < 0.7:
            i, j = bonds[int(rng.integers(0, len(bonds)))]
            vec = r_coords[i] - r_coords[j]
            vn = float(np.linalg.norm(vec))
            if vn > 1.0e-6:
                u = vec / vn
                disp[i] += 0.35 * u
                disp[j] -= 0.35 * u
        disp += rng.normal(0.0, 0.14, size=r_coords.shape)
        disp -= disp.mean(axis=0, keepdims=True)
        cand = r_coords + disp
        if min_interatomic_distance(cand) < 0.65:
            cand = r_coords + 0.5 * disp
        d_unit = disp / max(float(np.linalg.norm(disp)), 1.0e-8)
        out.append((cand, d_unit))
    return out


def _summarize_tts_quadrant(
    records: list[Any],
    results: list[Any],
    rec_indices: list[int],
    k_values: tuple[int, ...] = TTS_KS,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n_rxn = max(len(records), 1)
    for k_eval in k_values:
        st_counts: dict[str, int] = {
            "clash": 0, "scf_fail": 0, "non_index1": 0,
            "index1_both_R": 0, "index1_no_R": 0, "verified_one_R": 0,
        }
        any_idx1 = 0
        any_one_r = 0
        uniq_chans: list[int] = []
        min_bars: list[float] = []
        n_cands = 0
        per_rxn: list[dict[str, Any]] = []
        for r_i, rec in enumerate(records):
            grp = [results[i] for i, ri in enumerate(rec_indices) if ri == r_i][:k_eval]
            n_cands += len(grp)
            for vr in grp:
                st_counts[vr.status] = st_counts.get(vr.status, 0) + 1
            chans = {
                vr.channel_key
                for vr in grp
                if vr.is_index1_saddle and vr.irc_label == "one_R" and vr.channel_key is not None
            }
            valid_bars = [
                vr.barrier_fwd_kcal
                for vr in grp
                if vr.status == "verified_one_R" and np.isfinite(vr.barrier_fwd_kcal)
            ]
            if valid_bars:
                min_bars.append(float(min(valid_bars)))
            has_idx1 = any(v.is_index1_saddle for v in grp)
            has_one_r = len(chans) > 0
            any_idx1 += int(has_idx1)
            any_one_r += int(has_one_r)
            uniq_chans.append(len(chans))
            per_rxn.append(
                {
                    "reaction_id": rec.reaction_id,
                    "any_index1": has_idx1,
                    "any_one_R": has_one_r,
                    "n_unique_channels": len(chans),
                }
            )
        calls_k = sum(
            results[i].n_oracle_evals
            for r_i in range(len(records))
            for i in [idx for idx, ri in enumerate(rec_indices) if ri == r_i][:k_eval]
        )
        total_uniq = int(sum(uniq_chans))
        out[f"K={k_eval}"] = {
            "n_reactants": len(records),
            "n_candidates": n_cands,
            "oracle_calls": calls_k,
            "sample_index1_rate": float(
                (st_counts["verified_one_R"] + st_counts["index1_both_R"] + st_counts["index1_no_R"])
                / max(n_cands, 1)
            ),
            "sample_verified_one_R_rate": float(st_counts["verified_one_R"] / max(n_cands, 1)),
            "sample_both_R_rate": float(st_counts["index1_both_R"] / max(n_cands, 1)),
            "reactant_any_index1_rate": float(any_idx1 / n_rxn),
            "reactant_any_one_R_rate": float(any_one_r / n_rxn),
            "reactant_any_one_R_wilson95": wilson_ci(any_one_r, len(records)),
            "mean_unique_channels_per_reactant": float(np.mean(uniq_chans)),
            "total_unique_channels": total_uniq,
            "unique_channels_per_1k_calls": float(1000.0 * total_uniq / max(calls_k, 1)),
            "median_min_barrier_kcal": float(np.median(min_bars)) if min_bars else None,
            "status_counts": st_counts,
            "per_reactant": per_rxn,
        }
    return out


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ap = argparse.ArgumentParser(description="V2-3A 5-arm TTS, 4-quadrant blind eval, and SE-GAD baseline.")
    ap.add_argument("--sft-ckpt", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_1b/se3d_seed0.pt"))
    ap.add_argument("--v2-3a-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3a"))
    ap.add_argument("--bh9-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_blind_test.npz"))
    ap.add_argument("--cyclo-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/cyclo70_blind_test.npz"))
    ap.add_argument("--t1x-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/frozen"))
    ap.add_argument("--k-max", type=int, default=32)
    ap.add_argument("--segad-trials", type=int, default=16)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--out-evidence",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / "v2_3a_gate_g3_20261214.json",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Build 4 strictly unseen blind quadrants (total 36 OOD + T1x-test)
    t1x_test = load_records_npz(args.t1x_dir / "t1x_elec_test.npz")
    bh9_blind_all = load_records_npz(args.bh9_blind)
    cyc_blind_all = load_records_npz(args.cyclo_blind)

    q_bh9_rad = [r for r in bh9_blind_all if r.uhf > 0 and r.n_atoms <= 32][:14]
    q_bh9_chg = (
        [r for r in bh9_blind_all if r.uhf == 0 and abs(r.charge) > 0.5 and r.n_atoms <= 32]
        + [r for r in bh9_blind_all if r.uhf == 0 and abs(r.charge) <= 0.5 and r.n_atoms <= 32]
    )[:10]
    q_cyclo = sorted(cyc_blind_all, key=lambda r: r.n_atoms)[:12]
    q_t1x_phys = t1x_test[:8]

    quadrants: dict[str, list[Any]] = {
        "t1x_test_phys": q_t1x_phys,
        "bh9_blind_radicals": q_bh9_rad,
        "bh9_blind_charged_heavy": q_bh9_chg,
        "cyclo70_blind_large": q_cyclo,
    }
    all_blind_recs: list[Any] = []
    quad_slices: dict[str, tuple[int, int]] = {}
    for qn, qrecs in quadrants.items():
        s0 = len(all_blind_recs)
        all_blind_recs.extend(qrecs)
        quad_slices[qn] = (s0, len(all_blind_recs))

    # Pre-cache reactant tblite energies once (strictly reactant-only!)
    ora = TbliteGFN2Oracle()
    ver = MatrixFreeSaddleVerifier(
        ora, reward_cfg=RewardConfig(both_r_penalty=0.35), n_lanczos=6, check_irc=True, irc_steps=24
    )
    e_res = ora.evaluate_batch(
        [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in all_blind_recs],
        want_forces=False,
    )
    total_eval_calls = len(all_blind_recs)
    for rec, ok, e_eh in zip(all_blind_recs, e_res.converged, e_res.energies_eh, strict=True):
        if bool(ok) and np.isfinite(e_eh):
            rec.r_energy_eh = float(e_eh)

    arm_ckpts: dict[str, Path] = {
        "SFT": args.sft_ckpt,
        "SE-RLVR_no_search": args.v2_3a_dir / "arm_no_search.pt",
        "SE-RLVR_no_diversity": args.v2_3a_dir / "arm_no_diversity.pt",
        "SE-RLVR_GFN2_Full": args.v2_3a_dir / "arm_gfn2_full.pt",
        "SE-RLVR_HybridMLIP_Full": args.v2_3a_dir / "arm_hybrid_mlip_full.pt",
    }
    arm_ckpts = {k: v for k, v in arm_ckpts.items() if v.exists()}

    v_kwargs = {
        "reward_cfg": asdict(ver.cfg),
        "n_lanczos": ver.n_lanczos,
        "use_exact_hessian": ver.use_exact_hessian,
        "check_irc": ver.check_irc,
        "irc_steps": ver.irc_steps,
        "delta_bohr": ver.delta_bohr,
    }
    ctx = mp.get_context("spawn")

    arm_reports: dict[str, Any] = {}
    dft_export: dict[str, list[dict[str, Any]]] = {}

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_init_verify_worker,
        initargs=("tblite_gfn2_xtb", {}, v_kwargs),
    ) as ex:
        for arm_name, ckpt_path in arm_ckpts.items():
            print(f"=== [V2-3A Eval] {arm_name} ({ckpt_path.name}) ===", flush=True)
            model, _ = load_checkpoint(ckpt_path, device=dev, use_ema=True)
            model.eval()

            # 1. T1x-test catalog anti-forgetting check (0 oracle calls)
            t1x_cat = evaluate_t1x_catalog(
                model, t1x_test, n_samples=32, nfe=50, batch_queries=16, seed=args.seed, device=dev
            )

            # 2. Sample K=32 once across all 44 blind reactants (4 quadrants)
            gen = torch.Generator(device=dev)
            gen.manual_seed(args.seed)
            payloads: list[tuple[Any, ...]] = []
            rec_indices: list[int] = []
            cand_xs: list[np.ndarray] = []
            cand_bs: list[np.ndarray] = []

            with torch.no_grad():
                for r_i, rec in enumerate(all_blind_recs):
                    se_rec = rec.strip_targets_for_single_ended()
                    b1 = collate_records([se_rec], device=dev, mode="single_ended", include_targets=False)
                    bk = b1.repeat_interleave(args.k_max)
                    xg, bg = model.sample_ode(bk, n_steps=30, deterministic_prior=False, generator=gen)
                    xs, bs = extract_coords_and_be(xg, bg, bk.mask)
                    for xc, bc in zip(xs, bs, strict=True):
                        payloads.append(
                            (se_rec.atomic_numbers, xc, se_rec.r_coords_ang, se_rec.charge, se_rec.uhf, se_rec.b_r, bc, rec.r_energy_eh)
                        )
                        rec_indices.append(r_i)
                        cand_xs.append(xc)
                        cand_bs.append(bc)

            results = list(ex.map(_worker_verify_single, payloads))
            arm_calls = sum(r.n_oracle_evals for r in results)
            total_eval_calls += arm_calls

            # Per-quadrant & overall TTS summaries
            quad_tts: dict[str, Any] = {}
            for qn, (s0, s1) in quad_slices.items():
                sub_idxs = [i for i, ri in enumerate(rec_indices) if s0 <= ri < s1]
                sub_res = [results[i] for i in sub_idxs]
                sub_ri = [rec_indices[i] - s0 for i in sub_idxs]
                quad_tts[qn] = _summarize_tts_quadrant(all_blind_recs[s0:s1], sub_res, sub_ri)
            overall_tts = _summarize_tts_quadrant(all_blind_recs, results, rec_indices)

            # Export Top-2 online-ranked candidates per blind target for V2-3B black-box DFT audit (#217)
            exp_rows: list[dict[str, Any]] = []
            for qn, (s0, s1) in quad_slices.items():
                for r_i in range(s0, s1):
                    rec = all_blind_recs[r_i]
                    idxs = [i for i, ri in enumerate(rec_indices) if ri == r_i]
                    ranked = sorted(
                        idxs,
                        key=lambda i: (
                            1 if results[i].status == "verified_one_R" else 0,
                            1 if results[i].is_index1_saddle else 0,
                            results[i].reward,
                        ),
                        reverse=True,
                    )
                    top2 = []
                    for rank_k, ci in enumerate(ranked[:2]):
                        vr = results[ci]
                        top2.append(
                            {
                                "rank": rank_k,
                                "ts_coords_ang": cand_xs[ci].tolist(),
                                "b_pred": cand_bs[ci].tolist(),
                                "online_status": vr.status,
                                "online_reward": vr.reward,
                                "online_nu1_cm1": vr.nu1_cm1,
                                "online_grad_rms": vr.grad_rms_eh_bohr if np.isfinite(vr.grad_rms_eh_bohr) else None,
                                "online_barrier_fwd_kcal": vr.barrier_fwd_kcal if np.isfinite(vr.barrier_fwd_kcal) else None,
                                "online_channel_key": vr.channel_key,
                            }
                        )
                    exp_rows.append(
                        {
                            "quadrant": qn,
                            "reaction_id": rec.reaction_id,
                            "atomic_numbers": rec.atomic_numbers.tolist(),
                            "r_coords_ang": rec.r_coords_ang.tolist(),
                            "b_r": rec.b_r.tolist() if rec.b_r is not None else None,
                            "charge": float(rec.charge),
                            "uhf": int(rec.uhf),
                            "ref_barrier_fwd_kcal": rec.ref_barrier_fwd_kcal,
                            "candidates": top2,
                        }
                    )
            dft_export[arm_name] = exp_rows

            k8 = overall_tts["K=8"]
            k32 = overall_tts["K=32"]
            arm_reports[arm_name] = {
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": _sha256(ckpt_path),
                "t1x_test_catalog": {
                    "hit_0.1": t1x_cat["parent_grouped_hit_0.1"],
                    "be_validity": t1x_cat["parent_grouped_be_validity"],
                    "medEv": t1x_cat["median_event_hit_rmsd_ang"],
                },
                "overall_tts": overall_tts,
                "by_quadrant_tts": quad_tts,
                "eval_oracle_calls": arm_calls,
            }
            print(
                f"[{arm_name}] T1x hit@0.1={t1x_cat['parent_grouped_hit_0.1']['mean']*100:.2f}% | "
                f"OOD+all K=8: one_R={k8['sample_verified_one_R_rate']*100:.1f}% "
                f"both_R={k8['sample_both_R_rate']*100:.1f}% "
                f"rxn_hit={k8['reactant_any_one_R_rate']*100:.1f}% "
                f"chans={k8['mean_unique_channels_per_reactant']:.2f} "
                f"chans/1k={k8['unique_channels_per_1k_calls']:.2f} | "
                f"K=32: rxn_hit={k32['reactant_any_one_R_rate']*100:.1f}% "
                f"chans={k32['mean_unique_channels_per_reactant']:.2f} calls={arm_calls}",
                flush=True,
            )

        # 3. Equal-budget classical single-ended GAD baseline (zero ML model!)
        print(f"=== [V2-3A Baseline] Classical Single-Ended GAD (trials={args.segad_trials}/rxn) ===", flush=True)
        segad_payloads: list[tuple[Any, ...]] = []
        segad_rec_idxs: list[int] = []
        for r_i, rec in enumerate(all_blind_recs):
            seeds = _classical_se_gad_seeds(rec.atomic_numbers, rec.r_coords_ang, args.segad_trials, seed=args.seed + r_i)
            for cand_x, _d_u in seeds:
                segad_payloads.append(
                    (rec.atomic_numbers, cand_x, rec.r_coords_ang, rec.charge, rec.uhf, rec.b_r, None, rec.r_energy_eh, 14)
                )
                segad_rec_idxs.append(r_i)
        segad_outs = list(ex.map(_worker_gad_single, segad_payloads))
        segad_vers = [o[1] for o in segad_outs]
        segad_calls = sum(v.n_oracle_evals for v in segad_vers)
        total_eval_calls += segad_calls
        segad_summary = _summarize_tts_quadrant(
            all_blind_recs, segad_vers, segad_rec_idxs, k_values=(4, 8, args.segad_trials)
        )
        segad_by_quad: dict[str, Any] = {}
        for qn, (s0, s1) in quad_slices.items():
            sub_idxs = [i for i, ri in enumerate(segad_rec_idxs) if s0 <= ri < s1]
            sub_res = [segad_vers[i] for i in sub_idxs]
            sub_ri = [segad_rec_idxs[i] - s0 for i in sub_idxs]
            segad_by_quad[qn] = _summarize_tts_quadrant(
                all_blind_recs[s0:s1], sub_res, sub_ri, k_values=(4, 8, args.segad_trials)
            )
        sg_k = segad_summary[f"K={args.segad_trials}"]
        print(
            f"[Classical SE-GAD] K={args.segad_trials}: one_R={sg_k['sample_verified_one_R_rate']*100:.1f}% "
            f"rxn_hit={sg_k['reactant_any_one_R_rate']*100:.1f}% "
            f"chans={sg_k['mean_unique_channels_per_reactant']:.2f} "
            f"chans/1k={sg_k['unique_channels_per_1k_calls']:.2f} calls={segad_calls}",
            flush=True,
        )

    # Paired statistical comparisons vs SFT (at K=8 and K=32)
    paired_stats: dict[str, Any] = {}
    if "SFT" in arm_reports:
        for k_lbl in ("K=8", "K=32"):
            sft_pr = arm_reports["SFT"]["overall_tts"][k_lbl]["per_reactant"]
            paired_stats[k_lbl] = {}
            for arm_name, rep in arm_reports.items():
                if arm_name == "SFT":
                    continue
                arm_pr = rep["overall_tts"][k_lbl]["per_reactant"]
                paired_stats[k_lbl][f"{arm_name}_vs_SFT"] = {
                    "mcnemar_any_one_R": exact_mcnemar_pvalue(
                        [d["any_one_R"] for d in sft_pr], [d["any_one_R"] for d in arm_pr]
                    ),
                    "wilcoxon_unique_channels": paired_wilcoxon_pvalue(
                        [float(d["n_unique_channels"]) for d in sft_pr],
                        [float(d["n_unique_channels"]) for d in arm_pr],
                    ),
                }

    # Aggregate training calls from arm_*_train.json files
    train_calls_by_arm: dict[str, int] = {}
    for arm_key in ("no_search", "no_diversity", "gfn2_full", "hybrid_mlip_full"):
        tj = args.v2_3a_dir / f"arm_{arm_key}_train.json"
        if tj.exists():
            train_calls_by_arm[arm_key] = int(json.loads(tj.read_text())["train_summary"]["total_oracle_calls"])
    grand_total_ef = sum(train_calls_by_arm.values()) + total_eval_calls

    cand_export_path = args.v2_3a_dir / "v2_3a_blind_candidates_for_dft.json"
    cand_export_path.write_text(json.dumps(dft_export, indent=2) + "\n", encoding="utf-8")

    root = Path(__file__).resolve().parents[1]
    evidence = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#216 (V2-3A 5-arm ablation, TTS & classical SE-GAD)",
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _git_sha(root),
        "frozen_arm_checkpoints": {
            arm: {
                "path": rep["checkpoint_path"],
                "sha256": rep["checkpoint_sha256"],
            }
            for arm, rep in arm_reports.items()
        },
        "quadrant_sizes": {qn: len(qrecs) for qn, qrecs in quadrants.items()},
        "arms": arm_reports,
        "classical_se_gad_baseline": {
            "overall": segad_summary,
            "by_quadrant": segad_by_quad,
        },
        "paired_statistics": paired_stats,
        "dft_candidates_export_path": str(cand_export_path),
        "dft_candidates_export_sha256": _sha256(cand_export_path),
        "resource_accounting": {
            "train_ef_calls_by_arm": train_calls_by_arm,
            "eval_and_segad_ef_calls": total_eval_calls,
            "grand_total_ef_calls": grand_total_ef,
            "ef_calls_cap": 1_200_000,
            "within_ef_cap": grand_total_ef <= 1_200_000,
            "dft_calls": 0,
            "eval_wall_sec": round(time.monotonic() - t0, 2),
        },
        "gate_g3_pass": bool(len(arm_reports) == 5 and grand_total_ef <= 1_200_000),
        "claim_limits": [
            "V2-3A metrics reflect online semi-empirical (tblite GFN2-xTB) verification only; independent non-circular hybrid DFT validation across all 5 frozen checkpoints is strictly deferred to V2-3B (#217) with zero post-hoc tuning.",
            "SC-Rxn-xTB-CC is not installed on n2; Arm 5 (SE-RLVR_HybridMLIP_Full) uses certified closed-shell AIMNet2 (wB97M-D3) routed with spin-polarized tblite GFN2-xTB for open-shell radicals.",
        ],
    }
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Saved V2-3A Gate G3 evidence to {args.out_evidence} (grand_total_ef={grand_total_ef}/1200000)", flush=True)


if __name__ == "__main__":
    main()
