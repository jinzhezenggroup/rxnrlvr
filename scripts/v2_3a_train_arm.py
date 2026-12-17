#!/usr/bin/env python3
"""V2-3A (#216): Train one controlled single-ended zero-label RLVR arm on the scale-balanced OOD pool.

Arms:
  - no_search:        On-policy Flow-GRPO (tblite GFN2-xTB), async BE-GAD disabled
  - no_diversity:     tblite GFN2-xTB + BE-GAD, group diversity disabled + single-slot elite archive
  - gfn2_full:        Full tblite GFN2-xTB + one_R/both_R suppression + canonical diversity + multi-channel BE-GAD
  - hybrid_mlip_full: Full capability-routed AIMNet2 (wB97M-D3 closed-shell) + tblite (open-shell) + multi-channel BE-GAD
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from rxnrlvr.data import audit_zero_overlap, load_records_npz
from rxnrlvr.oracles import build_oracle
from rxnrlvr.rlvr.trainer import SingleEndedRLVRTrainer, TrainConfig, load_checkpoint
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:

    ap = argparse.ArgumentParser(description="Train one V2-3A RLVR ablation arm.")
    ap.add_argument(
        "--arm",
        choices=("no_search", "no_diversity", "gfn2_full", "hybrid_mlip_full"),
        required=True,
    )
    ap.add_argument("--sft-ckpt", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_1b/se3d_seed0.pt"))
    ap.add_argument("--bh9-pool", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_rl_pool_single_ended.npz"))
    ap.add_argument("--bh9-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_blind_test.npz"))
    ap.add_argument("--cyclo-pool", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/cyclo70_rl_pool_single_ended.npz"))
    ap.add_argument("--cyclo-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/cyclo70_blind_test.npz"))
    ap.add_argument("--t1x-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/frozen"))
    ap.add_argument(
        "--aimnet-model",
        type=Path,
        default=Path(os.environ.get("RXNRLVR_AIMNET2_MODEL", str(Path.home() / "xtbflow-runs/review-align-20261009/tools/aimnet2_wb97m_d3_0.pt"))),
    )
    ap.add_argument(
        "--aimnet-python",
        type=Path,
        default=Path(os.environ.get("RXNRLVR_AIMNET2_PYTHON", str(Path.home() / "xtbflow-runs/review-align-20261009/envs/aimnet/bin/python"))),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3a"))
    ap.add_argument("--rl-iters", type=int, default=80)
    ap.add_argument("--rxns-per-iter", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-calls", type=int, default=120_000)
    ap.add_argument("--max-wall-sec", type=float, default=12_600.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Assemble strictly stripped multi-quadrant unlabeled OOD RL pool
    bh9_pool = [r.strip_targets_for_single_ended() for r in load_records_npz(args.bh9_pool)]
    cyc_pool = [r.strip_targets_for_single_ended() for r in load_records_npz(args.cyclo_pool)]
    t1x_val_pool = [
        r.strip_targets_for_single_ended()
        for r in load_records_npz(args.t1x_dir / "t1x_elec_val.npz", max_reactions=24, seed=args.seed)
    ]
    rl_pool = bh9_pool + cyc_pool + t1x_val_pool

    # Strict zero-overlap audit against blind splits before training
    bh9_blind = load_records_npz(args.bh9_blind)
    cyc_blind = load_records_npz(args.cyclo_blind)
    t1x_test = load_records_npz(args.t1x_dir / "t1x_elec_test.npz")
    ov_bh9 = audit_zero_overlap(bh9_pool, bh9_blind)
    ov_cyc = audit_zero_overlap(cyc_pool, cyc_blind)
    ov_t1x = audit_zero_overlap(t1x_val_pool, t1x_test)
    if not (ov_bh9["zero_leakage_pass"] and ov_cyc["zero_leakage_pass"] and ov_t1x["zero_leakage_pass"]):
        raise RuntimeError(f"Zero-leakage audit failed: bh9={ov_bh9}, cyc={ov_cyc}, t1x={ov_t1x}")

    t1x_train = load_records_npz(args.t1x_dir / "t1x_elec_train.npz")

    if args.arm == "hybrid_mlip_full":
        worker_name = "hybrid_aimnet2_tblite"
        worker_kwargs: dict[str, Any] = {
            "model_path": str(args.aimnet_model),
            "aimnet_python": str(args.aimnet_python),
        }
        oracle = build_oracle(worker_name, **worker_kwargs)
    else:
        worker_name = "tblite_gfn2_xtb"
        worker_kwargs = {}
        oracle = build_oracle(worker_name)

    verifier = MatrixFreeSaddleVerifier(
        oracle,
        reward_cfg=RewardConfig(both_r_penalty=0.35),
        n_lanczos=6,
        check_irc=True,
        irc_steps=22,
    )

    model, _ = load_checkpoint(args.sft_ckpt, device=dev, use_ema=True)
    enable_div = args.arm != "no_diversity"
    multi_elites = args.arm != "no_diversity"
    enable_gad = args.arm != "no_search"

    tcfg = TrainConfig(
        rl_iterations=args.rl_iters,
        rxns_per_iter=args.rxns_per_iter,
        group_size=args.group_size,
        sde_steps=12,
        noise_scale=0.30,
        rl_lr=2.5e-5,
        ppo_epochs=2,
        clip_eps=0.20,
        kl_beta=0.04,
        enable_diversity=enable_div,
        multi_channel_elites=multi_elites,
        enable_gad_self_play=enable_gad,
        gad_top_k_per_rxn=1,
        gad_steps=12,
        elite_loss_weight=0.50,
        elite_batch_size=8,
        anchor_loss_weight=0.15,
        anchor_batch_size=8,
        scale_balanced_sampling=True,
        seed=args.seed,
        max_oracle_calls=args.max_calls,
        max_wall_sec=args.max_wall_sec,
        n_verify_workers=args.workers,
        oracle_worker_name=worker_name,
        oracle_worker_kwargs=worker_kwargs,
    )

    print(
        f"=== [V2-3A] Arm={args.arm} oracle={worker_name} pool={len(rl_pool)} "
        f"(BH9={len(bh9_pool)}, CYCLO70={len(cyc_pool)}, T1x-val={len(t1x_val_pool)}) "
        f"div={enable_div} multi_elites={multi_elites} gad={enable_gad} cap={args.max_calls} ===",
        flush=True,
    )
    ckpt_path = args.out_dir / f"arm_{args.arm}.pt"
    trainer = SingleEndedRLVRTrainer(model, tcfg, device=dev)
    train_out = trainer.train_single_ended_rlvr(
        rl_pool, verifier, anchor_records=t1x_train, checkpoint_path=ckpt_path
    )
    ckpt_sha = _sha256(ckpt_path)

    root = Path(__file__).resolve().parents[1]
    meta = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#216 (V2-3A arm training)",
        "arm": args.arm,
        "oracle": worker_name,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _git_sha(root),
        "sft_ref_sha256": _sha256(args.sft_ckpt),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "pool_counts": {
            "bh9_pool": len(bh9_pool),
            "cyclo70_pool": len(cyc_pool),
            "t1x_val": len(t1x_val_pool),
            "total": len(rl_pool),
        },
        "train_summary": train_out,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    out_json = args.out_dir / f"arm_{args.arm}_train.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [V2-3A DONE] arm={args.arm} iters={train_out['iterations_completed']} "
        f"elites={train_out['elite_archive_size']} ({train_out['elite_unique_rxns']} rxns) "
        f"calls={train_out['total_oracle_calls']} sha={ckpt_sha[:12]} wall={meta['wall_sec']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
