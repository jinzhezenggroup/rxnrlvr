#!/usr/bin/env python3
"""V2-4 Flagship B (#8): Independent GPU4PySCF wB97X/def2-SVP audit of the tight P-RFO TS and minima.

Torch-free (safe for xtbflow-qc). Evaluates R, tight P-RFO TS (with m=6 matrix-free Lanczos
lowest modes), and the verified major relaxed product minimum from flagship_b_relaxed_audit.json.
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import HARTREE_TO_KCAL_MOL
from rxnrlvr.oracles import MoleculeInput, PySCFDftOracle
from rxnrlvr.verifier.saddle import matrix_free_lowest_modes


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent wB97X/def2-SVP audit for Flagship B tight TS.")
    ap.add_argument(
        "--audit-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4b/flagship_b_relaxed_audit.json"),
    )
    ap.add_argument(
        "--orig-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4b/flagship_b_unimolecular_qct.json"),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4b/flagship_b_tight_dft_audit.json"),
    )
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    args = ap.parse_args()

    t0 = time.monotonic()
    aud = json.loads(args.audit_json.read_text(encoding="utf-8"))
    orig = json.loads(args.orig_json.read_text(encoding="utf-8"))
    z = np.asarray(orig["flagship_b_primary_qct"]["prfo_ts"]["atomic_numbers"], dtype=np.int32)
    x_r = np.asarray(orig["flagship_b_primary_qct"]["prfo_ts"]["r_coords_ang"], dtype=np.float64)
    x_ts = np.asarray(aud["ts_prfo_tight"]["coords_ang"], dtype=np.float64)

    oracle = PySCFDftOracle(xc=args.xc, basis=args.basis, grid_level=args.grid_level, use_gpu=True, max_cycle=120)
    e_r, _, ok_r, _ = oracle.evaluate_one(MoleculeInput(z, x_r, charge=0.0, uhf=0), want_forces=False)
    e_ts, f_ts, ok_ts, _ = oracle.evaluate_one(MoleculeInput(z, x_ts, charge=0.0, uhf=0), want_forces=True)
    calls = 2

    out: dict[str, Any] = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#8 (V2-4 Flagship B independent wB97X/def2-SVP tight-TS audit)",
        "host": socket.gethostname(),
        "system": aud["system"],
        "xc": args.xc,
        "basis": args.basis,
        "grid_level": args.grid_level,
        "r_converged": bool(ok_r),
        "ts_converged": bool(ok_ts),
        "r_energy_eh": float(e_r) if ok_r else float("nan"),
        "ts_energy_eh": float(e_ts) if ok_ts else float("nan"),
    }
    if ok_r and ok_ts and f_ts is not None:
        out["dft_barrier_fwd_kcal"] = float((e_ts - e_r) * HARTREE_TO_KCAL_MOL)
        out["dft_grad_rms_meh"] = float(np.sqrt(np.mean(f_ts * f_ts)) * 1000.0)
        out["dft_grad_max_meh"] = float(np.max(np.abs(f_ts)) * 1000.0)
        freqs, _, l_ok, l_calls = matrix_free_lowest_modes(
            oracle, MoleculeInput(z, x_ts, charge=0.0, uhf=0), n_lanczos=6, delta_bohr=1.5e-3
        )
        calls += int(l_calls)
        out["lanczos_converged"] = bool(l_ok)
        if l_ok and len(freqs) >= 2:
            out["dft_nu1_cm1"] = float(freqs[0])
            out["dft_nu2_cm1"] = float(freqs[1])
            out["dft_is_index1"] = bool(freqs[0] < -50.0 and freqs[1] > -20.0)

    prod_audits: dict[str, Any] = {}
    for lbl, pinfo in aud.get("verified_product_minima", {}).items():
        x_p = np.asarray(pinfo["coords_ang"], dtype=np.float64)
        e_p, f_p, ok_p, _ = oracle.evaluate_one(MoleculeInput(z, x_p, charge=0.0, uhf=0), want_forces=True)
        calls += 1
        prod_audits[lbl] = {
            "converged": bool(ok_p),
            "energy_eh": float(e_p) if ok_p else float("nan"),
            "rel_to_r_kcal": float((e_p - e_r) * HARTREE_TO_KCAL_MOL) if (ok_p and ok_r) else float("nan"),
            "grad_rms_meh": float(np.sqrt(np.mean(f_p * f_p)) * 1000.0) if (ok_p and f_p is not None) else float("nan"),
        }
    out["product_minima_dft_sp"] = prod_audits
    out["dft_calls"] = int(calls)
    out["wall_sec"] = round(time.monotonic() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== [Tight TS DFT Audit DONE] {json.dumps(out)} ===", flush=True)


if __name__ == "__main__":
    main()
