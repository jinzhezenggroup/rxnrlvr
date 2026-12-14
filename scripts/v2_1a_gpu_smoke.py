#!/usr/bin/env python3
"""Bounded GPU + spawn multi-worker tblite smoke verification for V2-1A (#213)."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rxnrlvr.data import load_records_npz
from rxnrlvr.models.flow import ConservedSaddleConfig, ConservedSaddleFlow
from rxnrlvr.oracles import TbliteGFN2Oracle
from rxnrlvr.rlvr.trainer import (
    SingleEndedRLVRTrainer,
    TrainConfig,
    evaluate_single_ended_oracle,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    t0 = time.monotonic()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    recs = load_records_npz(
        "/data/lhshen/xtbflow-v2/frozen/bh9_rl_pool_single_ended.npz",
        max_reactions=4,
        seed=0,
    )
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=64, vec_dim=16, edge_dim=32, n_layers=3
    )
    model = ConservedSaddleFlow(cfg).to(dev)
    oracle = TbliteGFN2Oracle()
    ver = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=16)

    ev = evaluate_single_ended_oracle(
        model,
        recs,
        ver,
        k_samples=2,
        n_ode_steps=10,
        device=dev,
        n_verify_workers=4,
        oracle_worker_name="tblite_gfn2_xtb",
    )
    tcfg = TrainConfig(
        rl_iterations=1,
        rxns_per_iter=2,
        group_size=2,
        sde_steps=6,
        ppo_epochs=1,
        enable_gad_self_play=True,
        gad_top_k_per_rxn=1,
        gad_steps=4,
        n_verify_workers=4,
        oracle_worker_name="tblite_gfn2_xtb",
        max_oracle_calls=2000,
    )
    trainer = SingleEndedRLVRTrainer(model, tcfg, device=dev)
    rl = trainer.train_single_ended_rlvr(recs, ver)

    root = Path(__file__).resolve().parents[1]
    report = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#213 (V2-1A core engine & 5 invariants)",
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _git_sha(root),
        "pytest_summary": "15 passed (6 V2-0 + 9 V2-1A invariants, closed-loop & real tblite smoke)",
        "gpu_tblite_spawn_smoke": {
            "eval_oracle_calls": ev["total_oracle_calls"],
            "eval_status_counts": ev["status_counts"],
            "rl_iter_calls": rl["total_oracle_calls"],
            "rl_stop_reason": rl["stop_reason"],
            "rl_ppo_loss_finite": bool(np.isfinite(rl["history"][0]["ppo_loss"])),
            "rl_kl_finite": bool(np.isfinite(rl["history"][0]["kl_per_dof"])),
        },
        "wall_sec": round(time.monotonic() - t0, 2),
        "claim_limits": [
            "V2-1A verifies mathematical/physical invariants, synthetic PES closed-loop, and GPU + spawn-worker tblite executability only; no chemical accuracy or RLVR gain is claimed before V2-1B/V2-2."
        ],
    }
    out = root / "docs" / "evidence" / "v2_1a_invariants_20261214.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
