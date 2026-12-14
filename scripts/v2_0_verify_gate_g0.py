#!/usr/bin/env python3
"""Verify Gate G0 on n2 from the standalone rxnrlvr codebase without re-spending DFT quota.

Checks:
1. All frozen NPZ bundles under ``--frozen-dir`` match the SHA-256 digests in ``manifests/ood_splits_v1.json``.
2. Single-ended RL pools have ZERO product/TS fields populated.
3. Zero-overlap audits (reaction_id, reactant_graph_key, formula) pass across RL pool vs blind splits.
4. ``TbliteGFN2Oracle`` passes live central-FD check on closed-shell, open-shell radical, and anion probes
   with ``OMP_NUM_THREADS=1``.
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

from rxnrlvr.data import audit_zero_overlap, load_records_npz
from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(repo_root: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(description="Verify Gate G0 frozen assets & tblite FD parity.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "manifests" / "ood_splits_v1.json",
    )
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("/data/lhshen/xtbflow-v2/frozen"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs"
        / "evidence"
        / "v2_0_rxnrlvr_gate_g0_verify.json",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits_meta: dict[str, Any] = manifest["splits"]

    sha_checks: dict[str, Any] = {}
    all_sha_ok = True
    loaded: dict[str, list[Any]] = {}
    for name, meta in splits_meta.items():
        p = args.frozen_dir / f"{name}.npz"
        exists = p.exists()
        got_sha = _sha256(p) if exists else None
        ok = bool(exists and got_sha == meta["sha256"])
        all_sha_ok = all_sha_ok and ok
        recs = load_records_npz(p) if exists else []
        loaded[name] = recs
        # Single-ended pools MUST have zero product/TS/b_p fields
        stripped_ok = True
        if name.endswith("_single_ended"):
            stripped_ok = all(
                r.p_coords_ang is None
                and r.ts_coords_ang is None
                and r.b_p is None
                and r.p_elec_cond is None
                for r in recs
            )
            all_sha_ok = all_sha_ok and stripped_ok
        sha_checks[name] = {
            "exists": exists,
            "sha256_match": ok,
            "n_records": len(recs),
            "stripped_ok": stripped_ok,
        }

    bh9_audit = audit_zero_overlap(loaded["bh9_rl_pool_single_ended"], loaded["bh9_blind_test"])
    cyc_audit = audit_zero_overlap(
        loaded["cyclo70_rl_pool_single_ended"], loaded["cyclo70_blind_test"]
    )

    oracle = TbliteGFN2Oracle()
    probes = [
        (
            "H2O_singlet",
            MoleculeInput(
                np.array([8, 1, 1], np.int32),
                np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]),
                0.0,
                0,
            ),
        ),
        (
            "OH_doublet",
            MoleculeInput(
                np.array([8, 1], np.int32),
                np.array([[0.0, 0.0, 0.0], [0.970, 0.0, 0.0]]),
                0.0,
                1,
            ),
        ),
        (
            "OH_anion",
            MoleculeInput(
                np.array([8, 1], np.int32),
                np.array([[0.0, 0.0, 0.0], [0.964, 0.0, 0.0]]),
                -1.0,
                0,
            ),
        ),
    ]
    probe_out: list[dict[str, Any]] = []
    max_fd = 0.0
    for lbl, mol in probes:
        fd = oracle.verify_finite_difference(mol, delta_bohr=1.0e-4)
        max_fd = max(max_fd, float(fd["max_abs_err_eh_bohr"]))
        probe_out.append({"label": lbl, **fd})

    gate_ok = bool(
        all_sha_ok
        and bh9_audit["zero_leakage_pass"]
        and cyc_audit["zero_leakage_pass"]
        and all(p["converged"] for p in probe_out)
        and max_fd < 1.0e-5
    )
    report = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#212 (V2-0 clean-room verification)",
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(Path(__file__).resolve().parents[1]),
        "manifest_sha256": _sha256(args.manifest),
        "frozen_sha_checks": sha_checks,
        "zero_overlap_audits": {
            "bh9_pool_vs_blind": bh9_audit,
            "cyclo70_pool_vs_blind": cyc_audit,
        },
        "tblite_live_probes": probe_out,
        "tblite_max_fd_err_eh_bohr": max_fd,
        "tblite_calls": oracle.total_calls,
        "dft_calls_additional": 0,
        "wall_sec": round(time.monotonic() - t0, 3),
        "gate_g0_pass": gate_ok,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gate_g0_pass": gate_ok, "max_fd": max_fd, "tblite_calls": oracle.total_calls}))
    if not gate_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
