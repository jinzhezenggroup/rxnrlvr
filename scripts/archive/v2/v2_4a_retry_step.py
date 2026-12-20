#!/usr/bin/env python3
"""V2-4 Flagship A (#8): Single-retry DFT certification of a previously unconverged CRN step.

Torch-free (safe for xtbflow-qc GPU4PySCF). Restarts P-RFO OptTS from the last saved DFT TS
geometry with tighter trust radius and more frequent exact Hessian refresh, runs exact DFT
Hessian + bidirectional damped DFT IRC + endpoint minima Hessians, and writes the retry record
separately without overwriting prior evidence.
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import socket
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rxnrlvr.crn.certify import ElementaryStep, certify_step_full_dft
from rxnrlvr.oracles import PySCFDftOracle


def main() -> None:
    ap = argparse.ArgumentParser(description="Retry full hybrid-DFT certification for one CRN step.")
    ap.add_argument(
        "--crn-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4a/crn_discovered.json"),
    )
    ap.add_argument(
        "--prev-evidence",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/repo/docs/evidence/v2_4_flagship_a_crn_dft_20261215.json"),
    )
    ap.add_argument("--step-id", type=str, required=True)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4a/retry_step_dft.json"),
    )
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--max-prfo-steps", type=int, default=45)
    ap.add_argument("--trust-bohr-init", type=float, default=0.06)
    ap.add_argument("--recompute-hessian-every", type=int, default=12)
    ap.add_argument("--irc-steps", type=int, default=26)
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    disc = json.loads(args.crn_json.read_text(encoding="utf-8"))
    prev = json.loads(args.prev_evidence.read_text(encoding="utf-8"))
    step = ElementaryStep.from_json_dict(disc["steps"][args.step_id])

    prev_cert = next((c for c in prev["dft_certifications"] if c["step_id"] == args.step_id), None)
    if prev_cert is None:
        raise SystemExit(f"Step {args.step_id} not found in {args.prev_evidence}")
    if prev_cert.get("ts_coords_dft_ang"):
        step.ts_coords_ang = np.asarray(prev_cert["ts_coords_dft_ang"], dtype=np.float64)
        print(
            f"[Retry {args.step_id}] Restarting from prior DFT TS "
            f"(prev grms={prev_cert['ts_grad_rms_meh']:.2f} mEh, gmax={prev_cert['ts_grad_max_meh']:.2f} mEh, "
            f"nu1={prev_cert['ts_nu1_cm1']:.1f} cm^-1)",
            flush=True,
        )

    dft_oracle = PySCFDftOracle(
        xc=args.xc,
        basis=args.basis,
        grid_level=args.grid_level,
        use_gpu=not args.cpu_only,
        max_cycle=120,
    )
    cert = certify_step_full_dft(
        dft_oracle,
        step,
        max_prfo_steps=args.max_prfo_steps,
        irc_steps=args.irc_steps,
        verify_endpoint_hessians=True,
        eps_bohr=2.0e-3,
        trust_bohr_init=args.trust_bohr_init,
        recompute_hessian_every=args.recompute_hessian_every,
    )
    out = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#8 (V2-4 Flagship A single-retry DFT certification)",
        "host": socket.gethostname(),
        "step_id": args.step_id,
        "retry_number": 1,
        "prior_attempt_dft_calls": int(prev_cert["total_dft_calls"]),
        "certification": asdict(cert),
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [Retry {args.step_id} DONE] PASSED={cert.passed_full_certification} "
        f"conv={cert.optts_converged} idx1={cert.ts_is_index1} nu1={cert.ts_nu1_cm1:.1f} "
        f"nu2={cert.ts_nu2_cm1:.1f} grms={cert.ts_grad_rms_meh:.2f} gmax={cert.ts_grad_max_meh:.2f} "
        f"irc={cert.irc_label} R_min={cert.r_is_minimum} P_min={cert.p_is_minimum} "
        f"bar_fwd={cert.dft_barrier_fwd_kcal:.1f} bar_rev={cert.dft_barrier_rev_kcal:.1f} "
        f"retry_calls={cert.total_dft_calls} wall={out['wall_sec']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
