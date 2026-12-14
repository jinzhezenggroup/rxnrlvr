#!/usr/bin/env python3
"""V2-2 (Gate G2 MVP): Single-ended zero-label Flow-GRPO + async BE-GAD on unseen BH9 reactants.

Compares three strictly controlled arms from the identical frozen Gate G1 SFT reference pi_ref:
  1. SFT (frozen baseline)
  2. SE-RLVR (no-diversity)  -- channel diversity disabled (mode-collapse control)
  3. SE-RLVR (Full-MVP)      -- one_R gating + canonical channel diversity + async BE-GAD + T1x anchor replay

Saves frozen checkpoints, full per-status ledgers, T1x-test anti-forgetting catalog metrics,
and held-out BH9-blind candidate packs for independent non-circular black-box hybrid DFT audit.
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
import torch

from rxnrlvr.data import audit_zero_overlap, load_records_npz
from rxnrlvr.models.flow import collate_records, extract_coords_and_be
from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle
from rxnrlvr.rlvr.metrics import exact_mcnemar_pvalue, paired_wilcoxon_pvalue, wilson_ci
from rxnrlvr.rlvr.trainer import (
    SingleEndedRLVRTrainer,
    TrainConfig,
    evaluate_single_ended_oracle,
    load_checkpoint,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_1b_train_arm import evaluate_t1x_catalog  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _select_bh9_ood_subset(records: list[Any], n_target: int, max_atoms: int = 40) -> list[Any]:
    """Deterministically select a balanced OOD mix of open-shell radicals and charged/heavy reactants."""
    elig = [r for r in records if r.n_atoms <= max_atoms]
    open_shell = [r for r in elig if r.uhf > 0]
    charged_closed = [r for r in elig if r.uhf == 0 and abs(r.charge) > 0.5]
    heavy_closed = [r for r in elig if r.uhf == 0 and abs(r.charge) <= 0.5]
    # Reserve up to ~1/4 of target slots for closed-shell charged ions, majority for open-shell radicals
    n_chg = min(len(charged_closed), max(1, n_target // 4)) if charged_closed else 0
    picked = charged_closed[:n_chg] + open_shell[: max(0, n_target - n_chg)]
    if len(picked) < n_target:
        seen = {r.reaction_id for r in picked}
        for r in open_shell + charged_closed + heavy_closed:
            if r.reaction_id not in seen:
                picked.append(r)
                seen.add(r.reaction_id)
                if len(picked) >= n_target:
                    break
    return picked[:n_target]


@torch.no_grad()
def export_blind_candidates_for_dft_audit(
    model: Any,
    blind_records: list[Any],
    verifier: MatrixFreeSaddleVerifier,
    *,
    k_samples: int = 8,
    top_m_export: int = 2,
    nfe: int = 30,
    seed: int = 123,
    device: torch.device,
    n_workers: int = 32,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample K single-ended candidates on blind targets, verify online, and export top-M for DFT audit.

    Strictly reactant-only: product/TS coordinates are never passed to the model or online selector.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict
    from rxnrlvr.rlvr.trainer import _init_verify_worker, _worker_verify_single

    model.eval()
    stripped = [r.strip_targets_for_single_ended() for r in blind_records]
    for rec in stripped:
        rec.ensure_reactant_metadata()

    oracle_calls = 0
    missing = [r for r in stripped if r.r_energy_eh is None]
    if missing:
        e_res = verifier.oracle.evaluate_batch(
            [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in missing],
            want_forces=False,
        )
        oracle_calls += len(missing)
        for rec, ok, e_eh in zip(missing, e_res.converged, e_res.energies_eh, strict=True):
            if bool(ok) and np.isfinite(e_eh):
                rec.r_energy_eh = float(e_eh)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    payloads: list[tuple[Any, ...]] = []
    rec_indices: list[int] = []
    cand_coords: list[np.ndarray] = []
    cand_bes: list[np.ndarray] = []

    for r_i, rec in enumerate(stripped):
        b1 = collate_records([rec], device=device, mode="single_ended", include_targets=False)
        bk = b1.repeat_interleave(k_samples)
        x_gen, b_gen = model.sample_ode(bk, n_steps=nfe, deterministic_prior=False, generator=gen)
        xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
        for x_c, b_c in zip(xs, bs, strict=True):
            payloads.append(
                (rec.atomic_numbers, x_c, rec.r_coords_ang, rec.charge, rec.uhf, rec.b_r, b_c, rec.r_energy_eh)
            )
            rec_indices.append(r_i)
            cand_coords.append(x_c)
            cand_bes.append(b_c)

    v_kwargs = {
        "reward_cfg": asdict(verifier.cfg),
        "n_lanczos": verifier.n_lanczos,
        "use_exact_hessian": verifier.use_exact_hessian,
        "check_irc": verifier.check_irc,
        "irc_steps": verifier.irc_steps,
        "delta_bohr": verifier.delta_bohr,
    }
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_verify_worker,
        initargs=("tblite_gfn2_xtb", {}, v_kwargs),
    ) as ex:
        results = list(ex.map(_worker_verify_single, payloads))

    oracle_calls += sum(r.n_oracle_evals for r in results)
    status_counts: dict[str, int] = {
        "clash": 0, "scf_fail": 0, "non_index1": 0,
        "index1_both_R": 0, "index1_no_R": 0, "verified_one_R": 0,
    }
    exported: list[dict[str, Any]] = []
    per_rxn_summary: list[dict[str, Any]] = []

    for r_i, rec in enumerate(stripped):
        idxs = [i for i, ri in enumerate(rec_indices) if ri == r_i]
        grp = [results[i] for i in idxs]
        for vr in grp:
            status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
        chans = {
            vr.channel_key
            for vr in grp
            if vr.is_index1_saddle and vr.irc_label == "one_R" and vr.channel_key is not None
        }
        # Rank candidates strictly by online verifier (prioritizing verified_one_R, then reward)
        ranked = sorted(
            idxs,
            key=lambda i: (
                1 if results[i].status == "verified_one_R" else 0,
                1 if results[i].is_index1_saddle else 0,
                results[i].reward,
            ),
            reverse=True,
        )
        top_cands = []
        for rank_idx, i in enumerate(ranked[:top_m_export]):
            vr = results[i]
            top_cands.append(
                {
                    "rank": rank_idx,
                    "ts_coords_ang": cand_coords[i].tolist(),
                    "b_pred": cand_bes[i].tolist(),
                    "online_status": vr.status,
                    "online_reward": vr.reward,
                    "online_nu1_cm1": vr.nu1_cm1,
                    "online_nu2_cm1": vr.nu2_cm1,
                    "online_grad_rms": vr.grad_rms_eh_bohr if np.isfinite(vr.grad_rms_eh_bohr) else None,
                    "online_barrier_fwd_kcal": vr.barrier_fwd_kcal if np.isfinite(vr.barrier_fwd_kcal) else None,
                    "online_channel_key": vr.channel_key,
                }
            )
        exported.append(
            {
                "reaction_id": rec.reaction_id,
                "atomic_numbers": rec.atomic_numbers.tolist(),
                "r_coords_ang": rec.r_coords_ang.tolist(),
                "b_r": rec.b_r.tolist() if rec.b_r is not None else None,
                "charge": float(rec.charge),
                "uhf": int(rec.uhf),
                "ref_barrier_fwd_kcal": blind_records[r_i].ref_barrier_fwd_kcal,
                "candidates": top_cands,
            }
        )
        per_rxn_summary.append(
            {
                "reaction_id": rec.reaction_id,
                "n_atoms": rec.n_atoms,
                "charge": rec.charge,
                "uhf": rec.uhf,
                "any_index1": any(v.is_index1_saddle for v in grp),
                "any_verified_one_R": len(chans) > 0,
                "n_unique_one_R_channels": len(chans),
                "n_verified_one_R_samples": sum(1 for v in grp if v.status == "verified_one_R"),
                "n_both_R_samples": sum(1 for v in grp if v.status == "index1_both_R"),
                "best_reward": float(max(v.reward for v in grp)),
            }
        )

    n_rxn = max(len(stripped), 1)
    n_tot = max(len(results), 1)
    n_any_one_r = sum(1 for d in per_rxn_summary if d["any_verified_one_R"])
    n_any_idx1 = sum(1 for d in per_rxn_summary if d["any_index1"])
    summary = {
        "n_reactants": len(stripped),
        "k_samples": k_samples,
        "total_oracle_calls": oracle_calls,
        "sample_index1_rate": float(sum(1 for r in results if r.is_index1_saddle) / n_tot),
        "sample_verified_one_R_rate": float(status_counts["verified_one_R"] / n_tot),
        "sample_both_R_rate": float(status_counts["index1_both_R"] / n_tot),
        "reactant_any_index1_rate": float(n_any_idx1 / n_rxn),
        "reactant_any_index1_wilson95": wilson_ci(n_any_idx1, n_rxn),
        "reactant_any_one_R_rate": float(n_any_one_r / n_rxn),
        "reactant_any_one_R_wilson95": wilson_ci(n_any_one_r, n_rxn),
        "mean_unique_one_R_channels_per_reactant": float(
            np.mean([d["n_unique_one_R_channels"] for d in per_rxn_summary])
        ),
        "status_counts": status_counts,
        "per_reactant": per_rxn_summary,
    }
    return exported, summary


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ap = argparse.ArgumentParser(description="Run V2-2 Gate G2 single-ended zero-label RLVR MVP.")
    ap.add_argument("--sft-ckpt", type=Path, required=True)
    ap.add_argument("--bh9-pool", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_rl_pool_single_ended.npz"))
    ap.add_argument("--bh9-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_blind_test.npz"))
    ap.add_argument("--t1x-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/frozen"))
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_2_mvp"))
    ap.add_argument("--n-pool", type=int, default=28)
    ap.add_argument("--n-blind", type=int, default=20)
    ap.add_argument("--rl-iters-full", type=int, default=30)
    ap.add_argument("--rl-iters-nodiv", type=int, default=20)
    ap.add_argument("--rxns-per-iter", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--cold-start-be-kick-ang", type=float, default=0.0)
    ap.add_argument("--max-calls-full", type=int, default=65_000)
    ap.add_argument("--max-calls-nodiv", type=int, default=45_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets & enforce zero-leakage audit
    pool_all = load_records_npz(args.bh9_pool)
    blind_all = load_records_npz(args.bh9_blind)
    pool_selected = _select_bh9_ood_subset(pool_all, args.n_pool, max_atoms=40)
    blind_selected = _select_bh9_ood_subset(blind_all, args.n_blind, max_atoms=28)
    overlap = audit_zero_overlap(pool_selected, blind_selected)
    if not overlap["zero_leakage_pass"]:
        raise RuntimeError(f"Zero-leakage audit FAILED between RL pool and blind test: {overlap}")

    t1x_train = load_records_npz(args.t1x_dir / "t1x_elec_train.npz")
    t1x_test = load_records_npz(args.t1x_dir / "t1x_elec_test.npz")

    oracle = TbliteGFN2Oracle()
    verifier = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=16)

    arms_results: dict[str, Any] = {}
    exported_for_dft: dict[str, Any] = {}
    total_ef_calls = 0

    # --- Arm 1: Frozen SFT baseline ---
    print("=== [V2-2] Evaluating Arm 1: SFT (frozen pi_ref) ===", flush=True)
    sft_model, _ = load_checkpoint(args.sft_ckpt, device=device, use_ema=True)
    sft_exp, sft_blind = export_blind_candidates_for_dft_audit(
        sft_model, blind_selected, verifier, k_samples=8, top_m_export=2, nfe=30,
        seed=args.seed, device=device, n_workers=args.workers,
    )
    total_ef_calls += sft_blind["total_oracle_calls"]
    sft_t1x = evaluate_t1x_catalog(sft_model, t1x_test, n_samples=32, nfe=50, seed=args.seed, device=device)
    exported_for_dft["SFT"] = sft_exp
    arms_results["SFT"] = {
        "checkpoint_path": str(args.sft_ckpt),
        "checkpoint_sha256": _sha256(args.sft_ckpt),
        "bh9_blind_online": sft_blind,
        "t1x_test_forgetting_check": {
            "hit_0.1": sft_t1x["parent_grouped_hit_0.1"],
            "be_validity": sft_t1x["parent_grouped_be_validity"],
            "medEv": sft_t1x["median_event_hit_rmsd_ang"],
        },
    }
    print(
        f"[SFT] BH9-blind any_one_R={sft_blind['reactant_any_one_R_rate']*100:.1f}% "
        f"uniq_chans={sft_blind['mean_unique_one_R_channels_per_reactant']:.2f} "
        f"both_R={sft_blind['sample_both_R_rate']*100:.1f}% "
        f"T1x hit@0.1={sft_t1x['parent_grouped_hit_0.1']['mean']*100:.2f}%",
        flush=True,
    )

    # --- Arm 2 (no-diversity) & Arm 3 (Full-MVP) ---
    arm_specs = [
        ("SE-RLVR_no_diversity", False, args.rl_iters_nodiv, args.max_calls_nodiv),
        ("SE-RLVR_Full_MVP", True, args.rl_iters_full, args.max_calls_full),
    ]
    for arm_name, enable_div, n_iters, max_calls in arm_specs:
        print(f"=== [V2-2] Training {arm_name} (diversity={enable_div}, iters={n_iters}, cap={max_calls}) ===", flush=True)
        model, _ = load_checkpoint(args.sft_ckpt, device=device, use_ema=True)
        tcfg = TrainConfig(
            rl_iterations=n_iters,
            rxns_per_iter=args.rxns_per_iter,
            group_size=args.group_size,
            sde_steps=12,
            noise_scale=0.30,
            rl_lr=2.5e-5,
            ppo_epochs=2,
            clip_eps=0.20,
            kl_beta=0.04,
            enable_diversity=enable_div,
            enable_gad_self_play=True,
            gad_top_k_per_rxn=1,
            gad_steps=12,
            cold_start_be_kick_ang=args.cold_start_be_kick_ang,
            elite_loss_weight=0.50,
            elite_batch_size=8,
            anchor_loss_weight=0.15,
            anchor_batch_size=8,
            scale_balanced_sampling=True,
            seed=args.seed,
            max_oracle_calls=max_calls,
            max_wall_sec=5400.0,
            n_verify_workers=args.workers,
            oracle_worker_name="tblite_gfn2_xtb",
        )
        ckpt_out = args.out_dir / f"{arm_name}.pt"
        trainer = SingleEndedRLVRTrainer(model, tcfg, device=device)
        train_out = trainer.train_single_ended_rlvr(
            pool_selected, verifier, anchor_records=t1x_train, checkpoint_path=ckpt_out
        )
        total_ef_calls += train_out["total_oracle_calls"]

        exp_cands, blind_out = export_blind_candidates_for_dft_audit(
            model, blind_selected, verifier, k_samples=8, top_m_export=2, nfe=30,
            seed=args.seed, device=device, n_workers=args.workers,
        )
        total_ef_calls += blind_out["total_oracle_calls"]
        t1x_out = evaluate_t1x_catalog(model, t1x_test, n_samples=32, nfe=50, seed=args.seed, device=device)
        exported_for_dft[arm_name] = exp_cands
        arms_results[arm_name] = {
            "checkpoint_path": str(ckpt_out),
            "checkpoint_sha256": _sha256(ckpt_out),
            "train_summary": train_out,
            "bh9_blind_online": blind_out,
            "t1x_test_forgetting_check": {
                "hit_0.1": t1x_out["parent_grouped_hit_0.1"],
                "be_validity": t1x_out["parent_grouped_be_validity"],
                "medEv": t1x_out["median_event_hit_rmsd_ang"],
            },
        }
        print(
            f"[{arm_name}] elites={train_out['elite_archive_size']} ({train_out['elite_unique_rxns']} rxns) "
            f"BH9-blind any_one_R={blind_out['reactant_any_one_R_rate']*100:.1f}% "
            f"uniq_chans={blind_out['mean_unique_one_R_channels_per_reactant']:.2f} "
            f"both_R={blind_out['sample_both_R_rate']*100:.1f}% "
            f"T1x hit@0.1={t1x_out['parent_grouped_hit_0.1']['mean']*100:.2f}% "
            f"calls={train_out['total_oracle_calls']}+{blind_out['total_oracle_calls']}",
            flush=True,
        )

    # Paired statistical tests (SFT vs Full-MVP, no-diversity vs Full-MVP)
    sft_pr = arms_results["SFT"]["bh9_blind_online"]["per_reactant"]
    nodiv_pr = arms_results["SE-RLVR_no_diversity"]["bh9_blind_online"]["per_reactant"]
    full_pr = arms_results["SE-RLVR_Full_MVP"]["bh9_blind_online"]["per_reactant"]

    stats = {
        "mcnemar_any_one_R_full_vs_sft": exact_mcnemar_pvalue(
            [d["any_verified_one_R"] for d in sft_pr],
            [d["any_verified_one_R"] for d in full_pr],
        ),
        "wilcoxon_unique_channels_full_vs_sft": paired_wilcoxon_pvalue(
            [float(d["n_unique_one_R_channels"]) for d in sft_pr],
            [float(d["n_unique_one_R_channels"]) for d in full_pr],
        ),
        "wilcoxon_unique_channels_full_vs_nodiv": paired_wilcoxon_pvalue(
            [float(d["n_unique_one_R_channels"]) for d in nodiv_pr],
            [float(d["n_unique_one_R_channels"]) for d in full_pr],
        ),
    }

    cand_path = args.out_dir / "bh9_blind_candidates_for_dft.json"
    cand_path.write_text(json.dumps(exported_for_dft, indent=2) + "\n", encoding="utf-8")

    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#215 (V2-2 MVP RLVR stage)",
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _git_sha(root),
        "zero_leakage_audit": overlap,
        "pool_summary": {
            "n_reactants": len(pool_selected),
            "n_open_shell": sum(1 for r in pool_selected if r.uhf > 0),
            "n_charged": sum(1 for r in pool_selected if abs(r.charge) > 0.5),
            "reaction_ids": [r.reaction_id for r in pool_selected],
        },
        "blind_summary": {
            "n_reactants": len(blind_selected),
            "n_open_shell": sum(1 for r in blind_selected if r.uhf > 0),
            "n_charged": sum(1 for r in blind_selected if abs(r.charge) > 0.5),
            "reaction_ids": [r.reaction_id for r in blind_selected],
        },
        "cold_start_be_kick_ang": args.cold_start_be_kick_ang,
        "arms": arms_results,
        "paired_online_statistics": stats,
        "dft_candidates_export_path": str(cand_path),
        "resource_accounting": {
            "total_ef_calls": total_ef_calls,
            "ef_cap": 150_000,
            "within_ef_cap": total_ef_calls <= 150_000,
            "wall_sec": round(time.monotonic() - t0, 2),
        },
    }
    out_json = args.out_dir / "v2_2_rlvr_mvp_results.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved V2-2 RLVR MVP report to {out_json} (total_ef_calls={total_ef_calls})", flush=True)


if __name__ == "__main__":
    main()
