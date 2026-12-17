#!/usr/bin/env python3
"""V2-4 Flagship B (#8): Rigorous relaxed-endpoint NVE QCT, static IRC, and 5-seed P-RFO audit.

Takes the zero-product single-ended vinyl_bicyclo310 TS from v2_4_flagship_b_ambimodal_qct_20261215.json,
verifies 5-seed P-RFO reproducibility, runs bidirectional static IRC with endpoint Hessians,
integrates 240 conservative NVE velocity-Verlet trajectories (dt=0.5 fs, 298.15 K + ZPE),
and L-BFGS-relaxes EVERY trajectory's final geometry to distinguish genuine stable product
minima (with exact Hessian verification) from transient covalent-cutoff vibrations.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
import socket
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    canonical_graph_key,
    covalent_adjacency,
    kabsch_align,
    kabsch_rmsd,
)
from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle
from rxnrlvr.qct.dynamics import (
    FS_TO_AUTIME,
    atomic_masses_au,
    compute_exact_hessian_mw,
    exact_binomial_pvalue,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
    sample_zpe_thermal_phase_space,
)
from rxnrlvr.rlvr.metrics import wilson_ci

_WORKER_ORACLE: TbliteGFN2Oracle | None = None


def _init_worker() -> None:
    global _WORKER_ORACLE
    _WORKER_ORACLE = TbliteGFN2Oracle()


def _run_traj_and_relax(payload: tuple[Any, ...]) -> dict[str, Any]:
    assert _WORKER_ORACLE is not None
    (
        tid,
        z,
        q,
        uhf,
        pos0_b,
        vel0_au,
        r_key,
        dt_fs,
        max_steps,
        min_steps,
        hold_steps,
        relax_steps,
    ) = payload
    masses_au = atomic_masses_au(z)
    dt_au = dt_fs * FS_TO_AUTIME
    pos = pos0_b.astype(np.float64).copy()
    vel = vel0_au.astype(np.float64).copy()

    e_pot, f, ok, _ = _WORKER_ORACLE.evaluate_one(
        MoleculeInput(z, pos / BOHR_PER_ANGSTROM, q, uhf), want_forces=True
    )
    nve_calls = 1
    if (not ok) or f is None or (not np.isfinite(e_pot)):
        return {
            "traj_id": tid,
            "raw_outcome": "scf_fail",
            "relaxed_outcome": "scf_fail",
            "relaxed_key": "scf_fail",
            "steps_taken": 0,
            "time_fs": 0.0,
            "rms_nve_drift_kcal": float("nan"),
            "max_nve_drift_kcal": float("nan"),
            "nve_calls": nve_calls,
            "relax_calls": 0,
            "relax_converged": False,
            "final_energy_eh": float("nan"),
            "final_coords_ang": None,
        }

    e_init = float(e_pot) + 0.5 * float(np.sum(masses_au[:, None] * (vel * vel)))
    e_trace = [e_init]
    raw_outcome = "timeout"
    steps_done = 0
    scf_failed = False
    prev_key = ""
    streak = 0
    ts_key, _ = canonical_graph_key(
        z, covalent_adjacency(z, pos / BOHR_PER_ANGSTROM), charge=q, uhf=uhf
    )

    for st in range(1, max_steps + 1):
        v_half = vel + 0.5 * dt_au * (f / masses_au[:, None])
        pos = pos + dt_au * v_half
        e_pot, f, ok, _ = _WORKER_ORACLE.evaluate_one(
            MoleculeInput(z, pos / BOHR_PER_ANGSTROM, q, uhf), want_forces=True
        )
        nve_calls += 1
        if (not ok) or f is None or (not np.isfinite(e_pot)):
            raw_outcome = "scf_fail"
            scf_failed = True
            steps_done = st
            break
        vel = v_half + 0.5 * dt_au * (f / masses_au[:, None])
        e_trace.append(float(e_pot) + 0.5 * float(np.sum(masses_au[:, None] * (vel * vel))))
        steps_done = st

        if st >= min_steps and (st % 4 == 0 or st == max_steps):
            x_ang = pos / BOHR_PER_ANGSTROM
            k_now, disp_now = canonical_graph_key(
                z, covalent_adjacency(z, x_ang), charge=q, uhf=uhf
            )
            if k_now == prev_key:
                streak += 4
            else:
                prev_key = k_now
                streak = 4
            if streak >= hold_steps:
                if k_now == r_key:
                    raw_outcome = "reactant"
                    break
                if k_now != ts_key or st >= max_steps // 2:
                    raw_outcome = f"{k_now[:12]}|{disp_now}"
                    break

    d_kcal = (np.asarray(e_trace, dtype=np.float64) - e_init) * HARTREE_TO_KCAL_MOL
    rms_drift = float(np.sqrt(np.mean(d_kcal * d_kcal)))
    max_drift = float(np.max(np.abs(d_kcal)))

    if scf_failed:
        return {
            "traj_id": tid,
            "raw_outcome": "scf_fail",
            "relaxed_outcome": "scf_fail",
            "relaxed_key": "scf_fail",
            "steps_taken": steps_done,
            "time_fs": steps_done * dt_fs,
            "rms_nve_drift_kcal": rms_drift,
            "max_nve_drift_kcal": max_drift,
            "nve_calls": nve_calls,
            "relax_calls": 0,
            "relax_converged": False,
            "final_energy_eh": float("nan"),
            "final_coords_ang": None,
        }

    x_end = pos / BOHR_PER_ANGSTROM
    mol_rel, e_rel, g_rel, rel_calls = relax_minimum_lbfgs(
        _WORKER_ORACLE,
        MoleculeInput(z, x_end, q, uhf),
        max_steps=relax_steps,
        grad_rms_tol=1.5e-3,
    )
    k_rel, disp_rel = canonical_graph_key(
        z, covalent_adjacency(z, mol_rel.coords_ang), charge=q, uhf=uhf
    )
    if k_rel == r_key:
        rel_outcome = "reactant"
    else:
        rel_outcome = f"{k_rel[:12]}|{disp_rel}"

    return {
        "traj_id": tid,
        "raw_outcome": raw_outcome,
        "relaxed_outcome": rel_outcome,
        "relaxed_key": k_rel,
        "steps_taken": steps_done,
        "time_fs": steps_done * dt_fs,
        "rms_nve_drift_kcal": rms_drift,
        "max_nve_drift_kcal": max_drift,
        "nve_calls": nve_calls,
        "relax_calls": int(rel_calls),
        "relax_converged": bool(np.isfinite(g_rel) and g_rel <= 2.5e-3),
        "relax_grad_rms_meh": float(g_rel * 1000.0) if np.isfinite(g_rel) else float("nan"),
        "final_energy_eh": float(e_rel) if np.isfinite(e_rel) else float("nan"),
        "final_coords_ang": mol_rel.coords_ang.tolist(),
    }


def _branching_stats(counts: Counter[str]) -> dict[str, Any]:
    prod_items = sorted(
        [(k, v) for k, v in counts.items() if k not in ("reactant", "timeout", "scf_fail")],
        key=lambda kv: -kv[1],
    )
    la, na = prod_items[0] if len(prod_items) >= 1 else ("none_A", 0)
    lb, nb = prod_items[1] if len(prod_items) >= 2 else ("none_B", 0)
    n_top2 = na + nb
    return {
        "n_distinct_product_basins": len(prod_items),
        "all_product_basins": dict(prod_items),
        "label_a": la,
        "label_b": lb,
        "count_a": int(na),
        "count_b": int(nb),
        "total_top2_productive": int(n_top2),
        "total_all_productive": int(sum(v for _, v in prod_items)),
        "fraction_a_of_top2": float(na / n_top2) if n_top2 > 0 else None,
        "fraction_a_wilson95": list(wilson_ci(int(na), int(n_top2))) if n_top2 > 0 else [0.0, 0.0],
        "fraction_b_of_top2": float(nb / n_top2) if n_top2 > 0 else None,
        "fraction_b_wilson95": list(wilson_ci(int(nb), int(n_top2))) if n_top2 > 0 else [0.0, 0.0],
        "ratio_a_to_b": float(na / nb) if nb > 0 else None,
        "exact_binomial_p_vs_50_50": float(exact_binomial_pvalue(int(na), int(n_top2), p0=0.5)),
    }


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Flagship B TS & relaxed-endpoint NVE QCT.")
    ap.add_argument(
        "--input-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4b/flagship_b_unimolecular_qct.json"),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4b/flagship_b_relaxed_audit.json"),
    )
    ap.add_argument("--n-qct", type=int, default=240)
    ap.add_argument("--dt-fs", type=float, default=0.5)
    ap.add_argument("--min-steps", type=int, default=80)
    ap.add_argument("--max-steps", type=int, default=320)
    ap.add_argument("--hold-steps", type=int, default=36)
    ap.add_argument("--relax-steps", type=int, default=80)
    ap.add_argument("--n-repro", type=int, default=5)
    ap.add_argument("--jitter-ang", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    t0 = time.monotonic()
    src = json.loads(args.input_json.read_text(encoding="utf-8"))
    ts_info = src["flagship_b_primary_qct"]["prfo_ts"]
    sys_name = src["flagship_b_primary_qct"]["system"]
    z = np.asarray(ts_info["atomic_numbers"], dtype=np.int32)
    x_r = np.asarray(ts_info["r_coords_ang"], dtype=np.float64)
    x_ts0 = np.asarray(ts_info["ts_coords_ang"], dtype=np.float64)
    q, uhf = 0.0, 0
    r_key, r_disp = canonical_graph_key(z, covalent_adjacency(z, x_r), charge=q, uhf=uhf)

    oracle = TbliteGFN2Oracle()
    total_calls = 0

    mol_r_opt, e_r, g_r, c_r = relax_minimum_lbfgs(
        oracle, MoleculeInput(z, x_r, q, uhf), max_steps=80, grad_rms_tol=5.0e-4
    )
    total_calls += c_r

    # 1. Exact P-RFO polish to tight tolerance
    prfo = prfo_optimize_saddle(
        oracle,
        MoleculeInput(z, x_ts0, q, uhf),
        max_steps=40,
        grad_rms_tol=3.0e-4,
        grad_max_tol=1.0e-3,
        trust_bohr_init=0.05,
        recompute_hessian_every=10,
    )
    total_calls += prfo.oracle_calls
    print(
        f"[Audit P-RFO] conv={prfo.converged} idx1={prfo.is_index1_saddle} n_imag={prfo.n_imag} "
        f"nu1={prfo.nu1_cm1:.2f} nu2={prfo.nu2_cm1:.2f} grms={prfo.grad_rms_eh_bohr*1000:.3f}mEh "
        f"gmax={prfo.grad_max_eh_bohr*1000:.3f}mEh calls={prfo.oracle_calls}",
        flush=True,
    )
    if (not prfo.converged) or (not prfo.is_index1_saddle):
        raise SystemExit("P-RFO failed strict convergence on reference TS.")

    fd_chk = oracle.verify_finite_difference(
        MoleculeInput(z, prfo.coords_ang, q, uhf), delta_bohr=1.0e-4
    )
    total_calls += int(fd_chk["n_calls"])

    # 2. 5-seed independent perturbed P-RFO reproducibility
    rng_rep = np.random.default_rng(args.seed + 101)
    repro_records: list[dict[str, Any]] = []
    repro_calls = 0
    for si in range(args.n_repro):
        x_j = prfo.coords_ang + rng_rep.normal(0.0, args.jitter_ang, size=prfo.coords_ang.shape)
        pr = prfo_optimize_saddle(
            oracle,
            MoleculeInput(z, x_j, q, uhf),
            max_steps=60,
            grad_rms_tol=5.0e-4,
            grad_max_tol=1.5e-3,
            trust_bohr_init=0.05,
            recompute_hessian_every=10,
        )
        repro_calls += pr.oracle_calls
        rmsd = float(kabsch_rmsd(kabsch_align(pr.coords_ang, prfo.coords_ang), prfo.coords_ang))
        ok_s = bool(
            pr.converged
            and pr.is_index1_saddle
            and abs(pr.nu1_cm1 - prfo.nu1_cm1) < 15.0
            and rmsd < 0.05
        )
        rec = {
            "seed_idx": si,
            "converged": bool(pr.converged),
            "is_index1_saddle": bool(pr.is_index1_saddle),
            "n_imag": int(pr.n_imag),
            "nu1_cm1": float(pr.nu1_cm1),
            "nu2_cm1": float(pr.nu2_cm1),
            "grad_rms_meh": float(pr.grad_rms_eh_bohr * 1000.0),
            "grad_max_meh": float(pr.grad_max_eh_bohr * 1000.0),
            "rmsd_to_ref_ang": rmsd,
            "matched_ref": ok_s,
            "oracle_calls": int(pr.oracle_calls),
        }
        repro_records.append(rec)
        print(f"  [Repro {si}] {rec}", flush=True)
    total_calls += repro_calls

    # 3. Bidirectional static IRC + exact endpoint Hessians
    masses_au = atomic_masses_au(z)
    v1 = (prfo.evecs_mw[:, 0] / np.repeat(np.sqrt(masses_au), 3)).reshape(len(z), 3)
    v1 /= float(np.linalg.norm(v1))
    irc_endpoints: dict[str, Any] = {}
    irc_calls = 0
    for sign, label in ((+1.0, "plus"), (-1.0, "minus")):
        m_end, e_end, g_end, c_end = relax_minimum_lbfgs(
            oracle,
            MoleculeInput(z, prfo.coords_ang + sign * 0.10 * v1, q, uhf),
            max_steps=120,
            grad_rms_tol=5.0e-4,
        )
        _, _, _, freqs_end, ok_h, c_h = compute_exact_hessian_mw(oracle, m_end, eps_bohr=2.0e-3)
        irc_calls += c_end + c_h
        k_end, d_end = canonical_graph_key(z, covalent_adjacency(z, m_end.coords_ang), charge=q, uhf=uhf)
        irc_endpoints[label] = {
            "sign": sign,
            "key": k_end,
            "display": d_end,
            "is_reactant": bool(k_end == r_key),
            "energy_eh": float(e_end),
            "rel_to_r_kcal": float((e_end - e_r) * HARTREE_TO_KCAL_MOL),
            "grad_rms_meh": float(g_end * 1000.0),
            "hess_ok": bool(ok_h),
            "n_imag": int(np.sum(freqs_end < -20.0)) if ok_h else -1,
            "nu1_cm1": float(freqs_end[0]) if ok_h else float("nan"),
        }
        print(f"  [Static IRC {label}] {irc_endpoints[label]}", flush=True)
    total_calls += irc_calls

    if irc_endpoints["plus"]["is_reactant"] and not irc_endpoints["minus"]["is_reactant"]:
        rc_sign = -1.0
        irc_prod = irc_endpoints["minus"]
    elif irc_endpoints["minus"]["is_reactant"] and not irc_endpoints["plus"]["is_reactant"]:
        rc_sign = +1.0
        irc_prod = irc_endpoints["plus"]
    else:
        raise SystemExit(f"Static IRC is not one_R: {irc_endpoints}")

    # 4. 240 conservative NVE QCT trajectories + full L-BFGS endpoint relaxation
    coords_ts_b = prfo.coords_ang * BOHR_PER_ANGSTROM
    rng_q = np.random.default_rng(args.seed)
    payloads = []
    for tid in range(args.n_qct):
        p0, v0 = sample_zpe_thermal_phase_space(
            coords_ts_b,
            masses_au,
            prfo.evals_int,
            prfo.evecs_mw,
            prfo.freqs_cm1,
            rc_sign=rc_sign,
            temperature_k=298.15,
            rng=rng_q,
        )
        payloads.append(
            (
                tid,
                z,
                q,
                uhf,
                p0,
                v0,
                r_key,
                args.dt_fs,
                args.max_steps,
                args.min_steps,
                args.hold_steps,
                args.relax_steps,
            )
        )

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx, initializer=_init_worker
    ) as ex:
        trajs = list(ex.map(_run_traj_and_relax, payloads))

    nve_calls = sum(int(t["nve_calls"]) for t in trajs)
    relax_calls = sum(int(t["relax_calls"]) for t in trajs)
    total_calls += nve_calls + relax_calls

    raw_counts = Counter(t["raw_outcome"] for t in trajs)
    rel_counts = Counter(t["relaxed_outcome"] for t in trajs)
    rms_drifts = [t["rms_nve_drift_kcal"] for t in trajs if np.isfinite(t["rms_nve_drift_kcal"])]
    max_drifts = [t["max_nve_drift_kcal"] for t in trajs if np.isfinite(t["max_nve_drift_kcal"])]
    times_fs = [t["time_fs"] for t in trajs]

    # Confusion matrix (raw -> relaxed) for transparency
    raw_to_rel = Counter(f"{t['raw_outcome'].split('|')[0]} -> {t['relaxed_outcome'].split('|')[0]}" for t in trajs)

    # 5. Exact Hessian verification of one representative minimum per relaxed basin (count >= 2)
    basin_minima: dict[str, Any] = {}
    hess_calls = 0
    for label, cnt in rel_counts.most_common():
        if label in ("reactant", "scf_fail") or cnt < 2:
            continue
        reps = [t for t in trajs if t["relaxed_outcome"] == label and t["final_coords_ang"] is not None]
        rep = min(reps, key=lambda t: t["final_energy_eh"])
        m_rep, e_rep, g_rep, c_rep = relax_minimum_lbfgs(
            oracle,
            MoleculeInput(z, np.asarray(rep["final_coords_ang"], dtype=np.float64), q, uhf),
            max_steps=80,
            grad_rms_tol=5.0e-4,
        )
        _, _, _, f_rep, ok_h, c_h = compute_exact_hessian_mw(oracle, m_rep, eps_bohr=2.0e-3)
        hess_calls += c_rep + c_h
        k_chk, _ = canonical_graph_key(z, covalent_adjacency(z, m_rep.coords_ang), charge=q, uhf=uhf)
        basin_minima[label] = {
            "count": int(cnt),
            "key_after_tight_opt": k_chk,
            "same_topology_after_tight_opt": bool(k_chk == rep["relaxed_key"]),
            "energy_eh": float(e_rep),
            "rel_to_r_kcal": float((e_rep - e_r) * HARTREE_TO_KCAL_MOL),
            "grad_rms_meh": float(g_rep * 1000.0),
            "hess_ok": bool(ok_h),
            "n_imag": int(np.sum(f_rep < -20.0)) if ok_h else -1,
            "nu1_cm1": float(f_rep[0]) if ok_h else float("nan"),
            "is_true_minimum": bool(ok_h and np.sum(f_rep < -20.0) == 0),
            "coords_ang": m_rep.coords_ang.tolist(),
        }
        print(
            f"  [Basin min cnt={cnt}] {label[:12]} dE={basin_minima[label]['rel_to_r_kcal']:+.2f} kcal/mol "
            f"n_imag={basin_minima[label]['n_imag']} nu1={basin_minima[label]['nu1_cm1']:.1f} "
            f"true_min={basin_minima[label]['is_true_minimum']}",
            flush=True,
        )
    total_calls += hess_calls

    raw_br = _branching_stats(raw_counts)
    rel_br = _branching_stats(rel_counts)
    is_relaxed_ambimodal = bool(rel_br["count_a"] > 0 and rel_br["count_b"] > 0)
    irc_reversal = bool(
        is_relaxed_ambimodal and not rel_br["label_a"].startswith(irc_prod["key"][:12])
    )

    out = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#8 (V2-4 Flagship B relaxed-endpoint & 5-seed P-RFO audit)",
        "host": socket.gethostname(),
        "repo_commit": _git_sha(Path(__file__).resolve().parents[1]),
        "system": sys_name,
        "r_species_key": r_key,
        "r_display": r_disp,
        "r_energy_eh": float(e_r),
        "ts_prfo_tight": {
            "converged": bool(prfo.converged),
            "is_index1_saddle": bool(prfo.is_index1_saddle),
            "n_imag": int(prfo.n_imag),
            "nu1_cm1": float(prfo.nu1_cm1),
            "nu2_cm1": float(prfo.nu2_cm1),
            "grad_rms_meh": float(prfo.grad_rms_eh_bohr * 1000.0),
            "grad_max_meh": float(prfo.grad_max_eh_bohr * 1000.0),
            "barrier_fwd_kcal": float((prfo.energy_eh - e_r) * HARTREE_TO_KCAL_MOL),
            "fd_force_max_err_eh_bohr": float(fd_chk["max_abs_err_eh_bohr"]),
            "coords_ang": prfo.coords_ang.tolist(),
        },
        "multiseed_prfo_repro": {
            "n_passed": sum(1 for r in repro_records if r["matched_ref"]),
            "n_total": len(repro_records),
            "jitter_ang": args.jitter_ang,
            "records": repro_records,
        },
        "static_irc": {
            "endpoints": irc_endpoints,
            "rc_sign_to_product": rc_sign,
            "irc_product_key": irc_prod["key"],
            "irc_product_display": irc_prod["display"],
        },
        "qct_protocol": {
            "n_trajectories": args.n_qct,
            "dt_fs": args.dt_fs,
            "min_steps": args.min_steps,
            "max_steps": args.max_steps,
            "hold_steps": args.hold_steps,
            "relax_steps": args.relax_steps,
            "temperature_k": 298.15,
            "seed": args.seed,
        },
        "qct_summary": {
            "median_time_fs": float(np.median(times_fs)),
            "median_rms_nve_drift_kcal": float(np.median(rms_drifts)),
            "max_rms_nve_drift_kcal": float(np.max(rms_drifts)),
            "median_max_nve_drift_kcal": float(np.median(max_drifts)),
            "raw_outcomes": dict(raw_counts),
            "relaxed_outcomes": dict(rel_counts),
            "raw_to_relaxed_transitions": dict(raw_to_rel.most_common()),
            "raw_recrossing_rate": float(raw_counts.get("reactant", 0) / args.n_qct),
            "relaxed_recrossing_rate": float(rel_counts.get("reactant", 0) / args.n_qct),
            "raw_timeout_rate": float(raw_counts.get("timeout", 0) / args.n_qct),
            "scf_fail_rate": float(raw_counts.get("scf_fail", 0) / args.n_qct),
            "raw_branching_stats": raw_br,
            "relaxed_branching_stats": rel_br,
            "is_relaxed_ambimodal": is_relaxed_ambimodal,
            "non_statistical_irc_reversal": irc_reversal,
        },
        "verified_product_minima": basin_minima,
        "resource_accounting": {
            "r_opt_and_prfo_and_fd_calls": int(c_r + prfo.oracle_calls + int(fd_chk["n_calls"])),
            "repro_calls": int(repro_calls),
            "static_irc_and_hess_calls": int(irc_calls),
            "nve_qct_calls": int(nve_calls),
            "endpoint_relax_calls": int(relax_calls),
            "basin_minima_hess_calls": int(hess_calls),
            "total_audit_ef_calls": int(total_calls),
            "wall_sec": round(time.monotonic() - t0, 2),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== [AUDIT DONE] repro={out['multiseed_prfo_repro']['n_passed']}/{args.n_repro} "
        f"raw_top2=({raw_br['count_a']}:{raw_br['count_b']}) "
        f"relaxed_top2=({rel_br['count_a']}:{rel_br['count_b']}) "
        f"relaxed_ambimodal={is_relaxed_ambimodal} irc_rev={irc_reversal} "
        f"total_calls={total_calls} wall={out['resource_accounting']['wall_sec']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
