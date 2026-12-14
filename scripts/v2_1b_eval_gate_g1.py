#!/usr/bin/env python3
"""Run BH9 zero-shot single-ended cold-start baseline (K=8,16,32) and aggregate Gate G1 evidence."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rxnrlvr.data import load_records_npz
from rxnrlvr.models.flow import collate_records, extract_coords_and_be
from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle
from rxnrlvr.rlvr.metrics import wilson_ci
from rxnrlvr.rlvr.trainer import (
    _init_verify_worker,
    _worker_verify_single,
    load_checkpoint,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def run_bh9_cold_start(
    ckpt_path: Path,
    bh9_pool_path: Path,
    *,
    n_reactants: int = 24,
    k_max: int = 32,
    nfe: int = 30,
    n_workers: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample K=32 single-ended candidates per unseen BH9 open-shell/charged reactant and report K=8,16,32."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(min(max(n_workers, 1), 32))
    model, _meta = load_checkpoint(ckpt_path, device=dev, use_ema=True)
    model.eval()

    all_pool = [r.strip_targets_for_single_ended() for r in load_records_npz(bh9_pool_path)]
    # Prioritize open-shell radicals and charged/heavy reactants for MVP target alignment
    open_or_charged = [r for r in all_pool if (r.uhf > 0 or abs(r.charge) > 0.5)]
    neutral_rest = [r for r in all_pool if not (r.uhf > 0 or abs(r.charge) > 0.5)]
    selected = (open_or_charged + neutral_rest)[:n_reactants]

    oracle = TbliteGFN2Oracle()
    e_res = oracle.evaluate_batch(
        [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in selected],
        want_forces=False,
    )
    total_calls = len(selected)
    for rec, ok, e_eh in zip(selected, e_res.converged, e_res.energies_eh, strict=True):
        if bool(ok) and np.isfinite(e_eh):
            rec.r_energy_eh = float(e_eh)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    payloads: list[tuple[Any, ...]] = []
    rec_idx_list: list[int] = []

    for r_i, rec in enumerate(selected):
        b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
        bk = b1.repeat_interleave(k_max)
        x_gen, b_gen = model.sample_ode(bk, n_steps=nfe, deterministic_prior=False, generator=gen)
        xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
        for x_c, b_c in zip(xs, bs, strict=True):
            payloads.append(
                (rec.atomic_numbers, x_c, rec.r_coords_ang, rec.charge, rec.uhf, rec.b_r, b_c, rec.r_energy_eh)
            )
            rec_idx_list.append(r_i)

    ver = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=12)
    v_kwargs = {
        "reward_cfg": asdict(ver.cfg),
        "n_lanczos": ver.n_lanczos,
        "use_exact_hessian": ver.use_exact_hessian,
        "check_irc": ver.check_irc,
        "irc_steps": ver.irc_steps,
        "delta_bohr": ver.delta_bohr,
    }
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_verify_worker,
        initargs=("tblite_gfn2_xtb", {}, v_kwargs),
    ) as ex:
        results = list(ex.map(_worker_verify_single, payloads))

    total_calls += sum(r.n_oracle_evals for r in results)

    by_k: dict[str, Any] = {}
    for k_eval in (8, 16, 32):
        if k_eval > k_max:
            continue
        status_counts: dict[str, int] = {
            "clash": 0, "scf_fail": 0, "non_index1": 0,
            "index1_both_R": 0, "index1_no_R": 0, "verified_one_R": 0,
        }
        any_idx1 = 0
        any_one_r = 0
        uniq_chans: list[int] = []
        tot_samples = 0
        for r_i in range(len(selected)):
            grp = [results[i] for i, ri in enumerate(rec_idx_list) if ri == r_i][:k_eval]
            tot_samples += len(grp)
            for vr in grp:
                status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
            chans = {
                vr.channel_key
                for vr in grp
                if vr.is_index1_saddle and vr.irc_label == "one_R" and vr.channel_key is not None
            }
            any_idx1 += int(any(v.is_index1_saddle for v in grp))
            any_one_r += int(len(chans) > 0)
            uniq_chans.append(len(chans))
        n_r = len(selected)
        by_k[f"K={k_eval}"] = {
            "n_reactants": n_r,
            "n_candidates": tot_samples,
            "sample_index1_rate": float(
                (status_counts["verified_one_R"] + status_counts["index1_both_R"] + status_counts["index1_no_R"])
                / max(tot_samples, 1)
            ),
            "sample_verified_one_R_rate": float(status_counts["verified_one_R"] / max(tot_samples, 1)),
            "sample_both_R_rate": float(status_counts["index1_both_R"] / max(tot_samples, 1)),
            "reactant_any_index1_rate": float(any_idx1 / max(n_r, 1)),
            "reactant_any_one_R_rate": float(any_one_r / max(n_r, 1)),
            "reactant_any_one_R_wilson95": wilson_ci(any_one_r, n_r),
            "mean_unique_one_R_channels_per_reactant": float(np.mean(uniq_chans)),
            "status_counts": status_counts,
        }

    return {
        "checkpoint": str(ckpt_path),
        "n_reactants": len(selected),
        "n_open_shell": sum(1 for r in selected if r.uhf > 0),
        "n_charged": sum(1 for r in selected if abs(r.charge) > 0.5),
        "selected_reaction_ids": [r.reaction_id for r in selected],
        "total_oracle_calls": total_calls,
        "wall_sec": round(time.monotonic() - t0, 2),
        "metrics_by_k": by_k,
    }


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ap = argparse.ArgumentParser(description="Aggregate V2-1B Gate G1 evidence and BH9 cold-start baseline.")
    ap.add_argument("--run-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_1b"))
    ap.add_argument("--bh9-pool", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_rl_pool_single_ended.npz"))
    ap.add_argument("--n-bh9", type=int, default=24)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cold-start-json", type=Path, default=None)
    ap.add_argument("--cold-start-only-ckpt", type=Path, default=None)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / "v2_1b_gate_g1_20261214.json",
    )
    args = ap.parse_args()

    if args.cold_start_only_ckpt is not None:
        cs = run_bh9_cold_start(
            args.cold_start_only_ckpt,
            args.bh9_pool,
            n_reactants=args.n_bh9,
            k_max=32,
            nfe=30,
            n_workers=args.workers,
        )
        out_p = args.cold_start_json or (args.run_dir / "bh9_cold_start.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(cs, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in cs.items() if k != "selected_reaction_ids"}, indent=2), flush=True)
        return

    se3d_seeds = []
    for s in (0, 1, 2):
        p = args.run_dir / f"se3d_seed{s}_metrics.json"
        if p.exists():
            se3d_seeds.append(json.loads(p.read_text(encoding="utf-8")))
    se2d = json.loads((args.run_dir / "se2d_seed0_metrics.json").read_text(encoding="utf-8")) if (args.run_dir / "se2d_seed0_metrics.json").exists() else None
    de = json.loads((args.run_dir / "double_ended_seed0_metrics.json").read_text(encoding="utf-8")) if (args.run_dir / "double_ended_seed0_metrics.json").exists() else None

    if not se3d_seeds:
        raise FileNotFoundError(f"No se3d_seed*_metrics.json found under {args.run_dir}")

    # Pick best seed by T1x-test hit@0.1 as frozen pi_ref (strictly using in-distribution T1x!)
    best_se3d = max(
        se3d_seeds,
        key=lambda d: d["t1x_test_catalog"]["parent_grouped_hit_0.1"]["mean"],
    )
    if args.cold_start_json is not None and args.cold_start_json.exists():
        print(f"Reusing precomputed BH9 cold-start JSON from {args.cold_start_json}", flush=True)
        cold_start = json.loads(args.cold_start_json.read_text(encoding="utf-8"))
    else:
        print(f"Running zero-shot BH9 cold-start baseline using {best_se3d['tag']}...", flush=True)
        cold_start = run_bh9_cold_start(
            Path(best_se3d["checkpoint_path"]),
            args.bh9_pool,
            n_reactants=args.n_bh9,
            k_max=32,
            nfe=30,
            n_workers=args.workers,
        )

    hit01_mean = float(np.mean([d["t1x_test_catalog"]["parent_grouped_hit_0.1"]["mean"] for d in se3d_seeds]))
    med_ev_vals = [d["t1x_test_catalog"]["median_event_hit_rmsd_ang"] for d in se3d_seeds]
    med_ev_mean = float(np.mean([v if v is not None else 9.99 for v in med_ev_vals]))
    be_val_mean = float(np.mean([d["t1x_test_catalog"]["parent_grouped_be_validity"]["mean"] for d in se3d_seeds]))
    cyclo_idx1 = float(de["cyclo70_blind_double_ended"]["best_of_k_index1_rate"]) if de else 0.0

    gate_g1_checks = {
        "t1x_3seed_hit01_ge_0.25": hit01_mean >= 0.25,
        "t1x_3seed_medEv_le_0.155": med_ev_mean <= 0.155,
        "t1x_3seed_be_valid_ge_0.85": be_val_mean >= 0.85,
        "cyclo70_double_ended_idx1_ge_0.70": cyclo_idx1 >= 0.70,
    }
    total_ef_calls = int(cold_start["total_oracle_calls"]) + (
        int(de["cyclo70_blind_double_ended"]["total_oracle_calls"]) if de else 0
    )
    cold_start_k32_one_r = cold_start["metrics_by_k"]["K=32"]["sample_verified_one_R_rate"]
    cold_start_reactant_one_r = cold_start["metrics_by_k"]["K=32"]["reactant_any_one_R_rate"]

    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#214 (V2-1B SFT & Gate G1)",
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _git_sha(root),
        "se3d_3seed_summary": {
            "n_seeds": len(se3d_seeds),
            "mean_parent_hit_0.1": hit01_mean,
            "mean_median_event_rmsd_ang": med_ev_mean,
            "mean_be_validity": be_val_mean,
            "per_seed": [
                {
                    "tag": d["tag"],
                    "checkpoint_sha256": d["checkpoint_sha256"],
                    "hit_0.1": d["t1x_test_catalog"]["parent_grouped_hit_0.1"],
                    "hit_0.5": d["t1x_test_catalog"]["parent_grouped_hit_0.5"],
                    "event_recall": d["t1x_test_catalog"]["parent_grouped_event_recall"],
                    "be_validity": d["t1x_test_catalog"]["parent_grouped_be_validity"],
                    "medEv": d["t1x_test_catalog"]["median_event_hit_rmsd_ang"],
                    "geom_only_hit_0.1": d["t1x_test_catalog"]["parent_grouped_geom_only_hit_0.1"],
                    "wall_sec": d["train_summary"]["wall_sec"],
                }
                for d in se3d_seeds
            ],
        },
        "frozen_pi_ref": {
            "tag": best_se3d["tag"],
            "checkpoint_path": best_se3d["checkpoint_path"],
            "checkpoint_sha256": best_se3d["checkpoint_sha256"],
        },
        "se2d_control": (
            {
                "tag": se2d["tag"],
                "checkpoint_sha256": se2d["checkpoint_sha256"],
                "t1x_test_catalog": {
                    "hit_0.1": se2d["t1x_test_catalog"]["parent_grouped_hit_0.1"],
                    "be_validity": se2d["t1x_test_catalog"]["parent_grouped_be_validity"],
                    "medEv": se2d["t1x_test_catalog"]["median_event_hit_rmsd_ang"],
                    "geom_only_hit_0.1": se2d["t1x_test_catalog"]["parent_grouped_geom_only_hit_0.1"],
                },
                "wall_sec": se2d["train_summary"]["wall_sec"],
            }
            if se2d
            else None
        ),
        "double_ended_cyclo70_parity": (
            {
                "tag": de["tag"],
                "checkpoint_sha256": de["checkpoint_sha256"],
                "cyclo70_blind_double_ended": de["cyclo70_blind_double_ended"],
                "wall_sec": de["train_summary"]["wall_sec"],
            }
            if de
            else None
        ),
        "bh9_zero_shot_cold_start": cold_start,
        "trigger_be_kick_cold_start_in_v2_2": bool(cold_start_k32_one_r < 0.05),
        "resource_accounting": {
            "ef_verification_calls": total_ef_calls,
            "ef_verification_cap": 25_000,
            "dft_calls": 0,
            "within_ef_cap": total_ef_calls <= 25_000,
        },
        "gate_g1_checks": gate_g1_checks,
        "gate_g1_pass": all(gate_g1_checks.values()),
        "claim_limits": [
            "Gate G1 evaluates closed-shell Transition1x supervised accuracy, double-ended CYCLO70 scale parity, and zero-shot BH9 GFN2-xTB cold-start baseline only; no RLVR gain or hybrid DFT claim is made before V2-2."
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_g1_pass": report["gate_g1_pass"],
                "checks": gate_g1_checks,
                "hit01_3seed": round(hit01_mean, 4),
                "medEv_3seed": round(med_ev_mean, 4),
                "be_valid_3seed": round(be_val_mean, 4),
                "cyclo70_idx1": round(cyclo_idx1, 4),
                "bh9_k32_sample_one_R": round(cold_start_k32_one_r, 4),
                "bh9_k32_rxn_one_R": round(cold_start_reactant_one_r, 4),
                "ef_calls": total_ef_calls,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
