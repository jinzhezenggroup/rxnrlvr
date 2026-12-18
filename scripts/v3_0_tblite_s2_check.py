#!/usr/bin/env python3
"""Issue #10 item 3: Live verification of real ``<S^2>`` in ``TbliteGFN2Oracle`` on ``n2``.

Runs under ``OMP_NUM_THREADS=1`` in the ``xtbflow`` environment and checks:
- Closed-shell singlet ``H2O`` -> ``<S^2> == 0.0`` (``spin_contamination == 0.0``)
- Equilibrium doublet ``OH•`` -> real ``<S^2>`` from ``S_z(S_z+1) + N_b - Tr(P_a S P_b S)``
- Stretched doublet ``OH•`` (1.8 Å) -> real ``<S^2>`` exceeds ideal ``0.75`` (non-zero spin contamination)
- Planar doublet ``CH3•`` -> finite real ``<S^2>`` with zero missing-integral warnings

Never substitutes ``mol.exact_s2`` on open-shell molecules.
"""
from __future__ import annotations

import argparse
import json
import math
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle


def _git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _clean_float(val: float) -> float | None:
    fv = float(val)
    return fv if math.isfinite(fv) else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify real tblite <S^2> on closed- and open-shell probes.")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v3_0_pilot/v3_0_tblite_s2_check.json"),
    )
    ap.add_argument("--electronic-temp-k", type=float, default=300.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    oracle = TbliteGFN2Oracle(
        spin_polarization=True,
        electronic_temperature_k=args.electronic_temp_k,
        strict_s2=True,
    )
    probes = [
        (
            "H2O_singlet_eq",
            MoleculeInput(
                np.array([8, 1, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]], dtype=np.float64),
                charge=0.0,
                uhf=0,
            ),
        ),
        (
            "OH_doublet_eq",
            MoleculeInput(
                np.array([8, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [0.970, 0.0, 0.0]], dtype=np.float64),
                charge=0.0,
                uhf=1,
            ),
        ),
        (
            "OH_doublet_stretched",
            MoleculeInput(
                np.array([8, 1], dtype=np.int32),
                np.array([[0.0, 0.0, 0.0], [1.800, 0.0, 0.0]], dtype=np.float64),
                charge=0.0,
                uhf=1,
            ),
        ),
        (
            "CH3_doublet_eq",
            MoleculeInput(
                np.array([6, 1, 1, 1], dtype=np.int32),
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.079, 0.0, 0.0],
                        [-0.5395, 0.9344, 0.0],
                        [-0.5395, -0.9344, 0.0],
                    ],
                    dtype=np.float64,
                ),
                charge=0.0,
                uhf=1,
            ),
        ),
    ]
    res = oracle.evaluate_batch([m for _, m in probes], want_forces=False)
    rows: list[dict[str, Any]] = []
    for i, (label, mol) in enumerate(probes):
        s2 = float(res.s2_expectation[i])
        ex = float(mol.exact_s2)
        rows.append(
            {
                "label": label,
                "charge": float(mol.charge),
                "uhf": int(mol.uhf),
                "converged": bool(res.converged[i]),
                "energy_eh": _clean_float(float(res.energies_eh[i])),
                "s2_expectation": _clean_float(s2),
                "exact_s2": ex,
                "spin_contamination": _clean_float(s2 - ex),
                "s2_warning": res.s2_warnings[i] if res.s2_warnings else None,
                "error": res.errors[i] if res.errors else None,
            }
        )

    h2o_ok = rows[0]["converged"] and rows[0]["s2_expectation"] == 0.0
    oh_eq_s2 = rows[1]["s2_expectation"]
    oh_st_s2 = rows[2]["s2_expectation"]
    open_ok = all(
        r["converged"] and r["s2_expectation"] is not None and r["s2_warning"] is None for r in rows[1:]
    )
    not_frozen_to_exact = any(
        abs(float(r["s2_expectation"]) - float(r["exact_s2"])) > 1.0e-6
        for r in rows[1:]
        if r["s2_expectation"] is not None
    )
    report = {
        "schema": "rxnrlvr-evidence/v3",
        "issue": "#10 item 3 (tblite real <S^2> check)",
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(Path(__file__).resolve().parents[1]),
        "electronic_temperature_k": float(args.electronic_temp_k),
        "ef_calls_consumed": int(oracle.total_calls),
        "probes": rows,
        "h2o_exact_zero": bool(h2o_ok),
        "open_shell_all_finite_no_warn": bool(open_ok),
        "open_shell_differs_from_ideal_exact_s2": bool(not_frozen_to_exact),
        "oh_stretched_gt_eq": (
            bool(oh_st_s2 > oh_eq_s2) if (oh_st_s2 is not None and oh_eq_s2 is not None) else False
        ),
        "pass": bool(h2o_ok and open_ok and not_frozen_to_exact),
        "wall_sec": round(time.monotonic() - t0, 3),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
