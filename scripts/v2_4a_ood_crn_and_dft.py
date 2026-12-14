#!/usr/bin/env python3
"""V2-4 Flagship A (#218): Clean-room OOD open-shell radical multi-step CRN discovery
(--phase discover in xtbflow) + full independent hybrid-DFT certification
(--phase certify-dft in xtbflow-qc: DFT OptTS + exact Hessian + bidirectional IRC + endpoint minima).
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
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.crn.certify import ElementaryStep, certify_step_full_dft
from rxnrlvr.oracles import PySCFDftOracle


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _phase_discover(args: argparse.Namespace) -> None:
    import torch

    from rxnrlvr.crn.explorer import CRNConfig, OpenCRNExplorer
    from rxnrlvr.data import load_records_npz
    from rxnrlvr.oracles import TbliteGFN2Oracle
    from rxnrlvr.rlvr.trainer import load_checkpoint

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load strictly unseen OOD open-shell radical reactant from BH9-blind (strip all P/TS targets!)
    blind_recs = load_records_npz(args.bh9_blind)
    matches = [r for r in blind_recs if r.reaction_id == args.target_id]
    if not matches:
        raise ValueError(f"Target {args.target_id!r} not found in {args.bh9_blind}")
    raw_rec = matches[0]
    se_rec = raw_rec.strip_targets_for_single_ended()
    assert se_rec.p_coords_ang is None and se_rec.ts_coords_ang is None

    model, _ = load_checkpoint(args.ckpt, device=dev, use_ema=True)
    oracle = TbliteGFN2Oracle()
    cfg = CRNConfig(
        max_generations=args.max_generations,
        max_species_to_expand=args.max_species_expand,
        samples_per_species=args.samples_per_species,
        ode_steps=30,
        gad_top_k=args.gad_top_k,
        gad_steps=16,
        max_barrier_kcal=args.max_barrier_kcal,
        max_oracle_calls=args.max_oracle_calls,
        n_workers=args.workers,
        oracle_worker_name="tblite_gfn2_xtb",
        seed=args.seed,
    )
    print(
        f"=== [Flagship A Discover] target={se_rec.reaction_id} formula={se_rec.formula} "
        f"n={se_rec.n_atoms} q={se_rec.charge:+.0f} uhf={se_rec.uhf} "
        f"gens={cfg.max_generations} K={cfg.samples_per_species} ckpt={args.ckpt.name} ===",
        flush=True,
    )
    explorer = OpenCRNExplorer(model, oracle, cfg=cfg, device=dev)
    crn = explorer.explore(
        se_rec.atomic_numbers,
        se_rec.r_coords_ang,
        charge=se_rec.charge,
        uhf=se_rec.uhf,
        root_name=se_rec.reaction_id,
    )

    # Pick top competing steps (prioritizing a full 2-step cascade + competing 1-step branch!)
    chosen_step_ids: list[str] = []
    two_step_routes = [r for r in crn.multistep_routes if r["n_steps"] == 2]
    if two_step_routes:
        for sid in two_step_routes[0]["step_ids"]:
            if sid not in chosen_step_ids:
                chosen_step_ids.append(sid)
    # Add lowest-barrier competing 1-step branches from root
    one_step_routes = [r for r in crn.multistep_routes if r["n_steps"] == 1]
    for r1 in one_step_routes:
        sid = r1["step_ids"][0]
        if sid not in chosen_step_ids and len(chosen_step_ids) < args.max_dft_steps:
            chosen_step_ids.append(sid)

    root = Path(__file__).resolve().parents[1]
    out = {
        "schema": "rxnrlvr-crn/v1",
        "issue": "#218 (Flagship A: OOD Open-Shell Multi-Step CRN Discovery)",
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "repo_commit": _git_sha(root),
        "model_checkpoint": str(args.ckpt),
        "model_checkpoint_sha256": _sha256(args.ckpt),
        "target_reaction_id": se_rec.reaction_id,
        "formula": se_rec.formula,
        "n_atoms": int(se_rec.n_atoms),
        "charge": float(se_rec.charge),
        "uhf": int(se_rec.uhf),
        "strictly_product_free": True,
        "root_species_key": crn.root_species_key,
        "n_species_discovered": len(crn.species),
        "n_elementary_steps_discovered": len(crn.steps),
        "n_multistep_routes": len(crn.multistep_routes),
        "n_two_step_routes": len(two_step_routes),
        "status_counts": crn.status_counts,
        "total_oracle_calls": crn.total_oracle_calls,
        "wall_sec": crn.wall_sec,
        "species": {
            k: {
                "species_key": sp.species_key,
                "display_label": sp.display_label,
                "generation": sp.generation,
                "energy_eh": sp.energy_eh,
                "min_path_barrier_kcal": sp.min_path_barrier_kcal,
                "expanded": sp.expanded,
            }
            for k, sp in crn.species.items()
        },
        "steps": {k: st.to_json_dict() for k, st in crn.steps.items()},
        "multistep_routes": crn.multistep_routes[:20],
        "selected_step_ids_for_dft": chosen_step_ids,
    }
    disc_path = args.out_dir / "crn_discovered.json"
    disc_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [Flagship A Discover DONE] species={len(crn.species)} steps={len(crn.steps)} "
        f"2step_routes={len(two_step_routes)} calls={crn.total_oracle_calls} "
        f"selected_for_dft={chosen_step_ids} -> {disc_path} ===",
        flush=True,
    )


def _phase_certify_dft(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    disc_path = args.out_dir / "crn_discovered.json"
    disc = json.loads(disc_path.read_text(encoding="utf-8"))
    selected_ids: list[str] = disc["selected_step_ids_for_dft"][: args.max_dft_steps]

    dft_oracle = PySCFDftOracle(
        xc=args.xc,
        basis=args.basis,
        grid_level=args.grid_level,
        use_gpu=not args.cpu_only,
        max_cycle=120,
    )

    certs: list[dict[str, Any]] = []
    total_dft_calls = 0
    print(
        f"=== [Flagship A Full Hybrid DFT Certification] target={disc['target_reaction_id']} "
        f"steps={selected_ids} xc={args.xc}/{args.basis} ===",
        flush=True,
    )
    for sid in selected_ids:
        if total_dft_calls >= args.dft_call_cap:
            print(f"Reached DFT call cap {args.dft_call_cap}, stopping certification.", flush=True)
            break
        step = ElementaryStep.from_json_dict(disc["steps"][sid])
        print(
            f"  [Certifying {sid}] gen={step.generation} xtb_bar={step.barrier_fwd_kcal:.1f} kcal/mol "
            f"xtb_nu1={step.nu1_cm1:.1f} cm^-1 ...",
            flush=True,
        )
        cert = certify_step_full_dft(
            dft_oracle,
            step,
            max_prfo_steps=args.max_prfo_steps,
            irc_steps=args.irc_steps,
            verify_endpoint_hessians=True,
            eps_bohr=2.0e-3,
        )
        total_dft_calls += cert.total_dft_calls
        certs.append(asdict(cert))
        print(
            f"  [Certified {sid}] PASSED={cert.passed_full_certification} "
            f"idx1={cert.ts_is_index1} nu1={cert.ts_nu1_cm1:.1f} nu2={cert.ts_nu2_cm1:.1f} "
            f"grms={cert.ts_grad_rms_meh:.2f} mEh irc={cert.irc_label} "
            f"R_min={cert.r_is_minimum}({cert.r_min_nu1_cm1}) P_min={cert.p_is_minimum}({cert.p_min_nu1_cm1}) "
            f"dft_bar={cert.dft_barrier_fwd_kcal:.1f} kcal/mol calls={cert.total_dft_calls} wall={cert.wall_sec}s",
            flush=True,
        )

    cert_by_id = {c["step_id"]: c for c in certs}
    certified_2step = False
    for route in disc["multistep_routes"]:
        if route["n_steps"] == 2:
            if all(
                sid in cert_by_id and cert_by_id[sid]["passed_full_certification"]
                for sid in route["step_ids"]
            ):
                certified_2step = True
                break

    n_passed = sum(1 for c in certs if c["passed_full_certification"])
    root = Path(__file__).resolve().parents[1]
    evidence = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#218 (V2-4 Flagship A: OOD Open-Shell Multi-Step CRN + Full Hybrid DFT Certification)",
        "host": socket.gethostname(),
        "repo_commit": _git_sha(root),
        "discovery_summary": {
            "target_reaction_id": disc["target_reaction_id"],
            "formula": disc["formula"],
            "n_atoms": disc["n_atoms"],
            "charge": disc["charge"],
            "uhf": disc["uhf"],
            "model_checkpoint": disc["model_checkpoint"],
            "model_checkpoint_sha256": disc["model_checkpoint_sha256"],
            "strictly_product_free": True,
            "n_species_discovered": disc["n_species_discovered"],
            "n_elementary_steps_discovered": disc["n_elementary_steps_discovered"],
            "n_two_step_routes": disc["n_two_step_routes"],
            "status_counts": disc["status_counts"],
            "online_ef_calls": disc["total_oracle_calls"],
            "multistep_routes_top10": disc["multistep_routes"][:10],
        },
        "dft_protocol": {
            "engine": "GPU4PySCF (xtbflow-qc)",
            "xc": args.xc,
            "basis": args.basis,
            "grid_level": args.grid_level,
            "includes_optts_prfo": True,
            "includes_exact_ts_hessian": True,
            "includes_bidirectional_dft_irc": True,
            "includes_endpoint_minima_exact_hessians": True,
        },
        "dft_certifications": certs,
        "flagship_a_verdict": {
            "n_steps_attempted": len(certs),
            "n_steps_fully_certified": n_passed,
            "full_2step_cascade_certified": certified_2step,
            "gate_g4_flagship_a_pass": bool(n_passed >= 1),
        },
        "resource_accounting": {
            "online_ef_calls": int(disc["total_oracle_calls"]),
            "total_dft_calls": total_dft_calls,
            "dft_call_cap": args.dft_call_cap,
            "certify_wall_sec": round(time.monotonic() - t0, 2),
        },
        "claim_limits": [
            "Discovery used strictly reactant-only single-ended input on unseen BH9-blind open-shell doublet radical; zero product coordinates or target labels were supplied.",
            "Full hybrid DFT certification used independent GPU4PySCF wB97X/def2-SVP with P-RFO OptTS, exact central-difference mass-weighted Hessian (TS and both IRC minima), and bidirectional damped IRC.",
        ],
    }
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [Flagship A DFT DONE] certified={n_passed}/{len(certs)} 2step={certified_2step} "
        f"dft_calls={total_dft_calls}/{args.dft_call_cap} -> {args.out_evidence} ===",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="V2-4 Flagship A: OOD open-shell CRN + full hybrid DFT.")
    ap.add_argument("--phase", choices=("discover", "certify-dft"), required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3a/arm_gfn2_full.pt"))
    ap.add_argument("--bh9-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/bh9_blind_test.npz"))
    ap.add_argument("--target-id", type=str, default="BH9_01_1TS")
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_4a"))
    ap.add_argument(
        "--out-evidence",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / "v2_4_flagship_a_crn_dft_20261215.json",
    )
    ap.add_argument("--max-generations", type=int, default=2)
    ap.add_argument("--max-species-expand", type=int, default=4)
    ap.add_argument("--samples-per-species", type=int, default=48)
    ap.add_argument("--gad-top-k", type=int, default=8)
    ap.add_argument("--max-barrier-kcal", type=float, default=80.0)
    ap.add_argument("--max-oracle-calls", type=int, default=45_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-dft-steps", type=int, default=3)
    ap.add_argument("--max-prfo-steps", type=int, default=35)
    ap.add_argument("--irc-steps", type=int, default=26)
    ap.add_argument("--dft-call-cap", type=int, default=2_200)
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.phase == "discover":
        _phase_discover(args)
    else:
        _phase_certify_dft(args)


if __name__ == "__main__":
    main()
