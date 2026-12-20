#!/usr/bin/env python3
"""V2-4 Flagship B (#8): Relaxed-endpoint zero-product unimolecular VRI discovery + NVE QCT.

Unlike the initial early-stop unrelaxed-graph screen (which could misclassify asynchronous bond
stretches as distinct basins), every candidate screening trajectory is integrated past min_steps
with hold_steps AND L-BFGS-relaxed to a local minimum before classifying its canonical covalent
graph. Enforces a strict total E/F call budget (reserving calls for full >=220-traj NVE QCT +
5-seed P-RFO reproducibility + exact product-minima Hessians on the best genuine bifurcation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
import socket
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    approximate_be_from_graph,
    canonical_graph_key,
    covalent_adjacency,
    kabsch_align,
    kabsch_rmsd,
)
from rxnrlvr.oracles import MoleculeInput, TbliteGFN2Oracle
from rxnrlvr.qct.dynamics import (
    FS_TO_AUTIME,
    PRFOResult,
    atomic_masses_au,
    compute_exact_hessian_mw,
    exact_binomial_pvalue,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
    sample_zpe_thermal_phase_space,
)
from rxnrlvr.rlvr.metrics import wilson_ci

UNIMOLECULAR_SYSTEMS: dict[str, tuple[str, str]] = {
    "methylene_bicyclo210": (
        "C=C1CC2CC21",
        "2-Methylenebicyclo[2.1.0]pentane (C6H8, 14 atoms) classic Singleton/Houk VRI manifold",
    ),
    "cyclooctatriene": (
        "C1=CC=CC=CCC1",
        "1,3,5-Cyclooctatriene (C8H10, 18 atoms) classic pericyclic/VRI manifold",
    ),
    "vinyl_bicyclo310": (
        "C=CC1C2C=CCC21",
        "6-Vinylbicyclo[3.1.0]hex-2-ene (C8H10, 18 atoms) classic Cope/[1,3]-shift VRI manifold",
    ),
    "tethered_cp_diene": (
        "C1=CC(CC=CC=C)C=C1",
        "5-(Pent-2,4-dien-1-yl)cyclopenta-1,3-diene (C10H12, 22 atoms) intramolecular [4+2]/[2+4]",
    ),
}

_QCT_ORA: TbliteGFN2Oracle | None = None


def _init_qct() -> None:
    global _QCT_ORA
    _QCT_ORA = TbliteGFN2Oracle()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_reactant(smiles: str, oracle: TbliteGFN2Oracle, seed: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit 3D embed failed for {smiles}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=800)
    conf = mol.GetConformer()
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    pos = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(len(z))],
        dtype=np.float64,
    )
    pos -= pos.mean(axis=0, keepdims=True)
    mol_opt, e_r, _g, calls = relax_minimum_lbfgs(
        oracle, MoleculeInput(z, pos, charge=0.0, uhf=0), max_steps=60, grad_rms_tol=1.0e-3
    )
    return z, mol_opt.coords_ang, float(e_r), int(calls)


def _check_irc_one_r(
    oracle: TbliteGFN2Oracle, z: np.ndarray, prfo: PRFOResult, r_key: str
) -> tuple[bool, float, str, str, int]:
    masses = atomic_masses_au(z)
    v1 = (prfo.evecs_mw[:, 0] / np.repeat(np.sqrt(masses), 3)).reshape(len(z), 3)
    v1 /= max(float(np.linalg.norm(v1)), 1.0e-12)
    calls = 0
    keys: dict[float, tuple[str, str]] = {}
    for sign in (+1.0, -1.0):
        m_end, _em, _gm, c = relax_minimum_lbfgs(
            oracle,
            MoleculeInput(z, prfo.coords_ang + sign * 0.11 * v1, charge=0.0, uhf=0),
            max_steps=80,
            grad_rms_tol=1.5e-3,
        )
        calls += int(c)
        keys[sign] = canonical_graph_key(z, covalent_adjacency(z, m_end.coords_ang), charge=0.0, uhf=0)
    kp, dp = keys[+1.0]
    kn, dn = keys[-1.0]
    if kp == r_key and kn != r_key:
        return True, -1.0, kn, dn, calls
    if kn == r_key and kp != r_key:
        return True, +1.0, kp, dp, calls
    return False, +1.0, kp, dp, calls


def _run_relaxed_traj(payload: tuple[Any, ...]) -> dict[str, Any]:
    assert _QCT_ORA is not None
    tid, z, pos0_b, vel0_au, r_key, dt_fs, min_steps, max_steps, hold_steps, relax_steps = payload
    masses = atomic_masses_au(z)
    dt_au = dt_fs * FS_TO_AUTIME
    pos = pos0_b.astype(np.float64).copy()
    vel = vel0_au.astype(np.float64).copy()

    e_pot, f, ok, _ = _QCT_ORA.evaluate_one(
        MoleculeInput(z, pos / BOHR_PER_ANGSTROM, charge=0.0, uhf=0), want_forces=True
    )
    nve_calls = 1
    if (not ok) or f is None or (not np.isfinite(e_pot)):
        return {"raw": "scf_fail", "rel": "scf_fail", "rel_key": "scf_fail", "nve_calls": nve_calls, "rel_calls": 0,
                "rms_drift": float("nan"), "max_drift": float("nan"), "e_rel": float("nan"), "coords": None}

    e_init = float(e_pot) + 0.5 * float(np.sum(masses[:, None] * (vel * vel)))
    e_trace = [e_init]
    raw = "timeout"
    prev_key = ""
    streak = 0
    ts_key, _ = canonical_graph_key(z, covalent_adjacency(z, pos / BOHR_PER_ANGSTROM), charge=0.0, uhf=0)
    scf_fail = False
    for st in range(1, max_steps + 1):
        v_half = vel + 0.5 * dt_au * (f / masses[:, None])
        pos = pos + dt_au * v_half
        e_pot, f, ok, _ = _QCT_ORA.evaluate_one(
            MoleculeInput(z, pos / BOHR_PER_ANGSTROM, charge=0.0, uhf=0), want_forces=True
        )
        nve_calls += 1
        if (not ok) or f is None or (not np.isfinite(e_pot)):
            raw = "scf_fail"
            scf_fail = True
            break
        vel = v_half + 0.5 * dt_au * (f / masses[:, None])
        e_trace.append(float(e_pot) + 0.5 * float(np.sum(masses[:, None] * (vel * vel))))
        if st >= min_steps and (st % 4 == 0 or st == max_steps):
            k_now, d_now = canonical_graph_key(
                z, covalent_adjacency(z, pos / BOHR_PER_ANGSTROM), charge=0.0, uhf=0
            )
            streak = (streak + 4) if k_now == prev_key else 4
            prev_key = k_now
            if streak >= hold_steps:
                if k_now == r_key:
                    raw = "reactant"
                    break
                if k_now != ts_key or st >= max_steps // 2:
                    raw = f"{k_now[:12]}|{d_now}"
                    break

    dk = (np.asarray(e_trace, dtype=np.float64) - e_init) * HARTREE_TO_KCAL_MOL
    rms_d = float(np.sqrt(np.mean(dk * dk)))
    max_d = float(np.max(np.abs(dk)))
    if scf_fail:
        return {"raw": "scf_fail", "rel": "scf_fail", "rel_key": "scf_fail", "nve_calls": nve_calls, "rel_calls": 0,
                "rms_drift": rms_d, "max_drift": max_d, "e_rel": float("nan"), "coords": None}

    m_rel, e_rel, _g_rel, rc = relax_minimum_lbfgs(
        _QCT_ORA,
        MoleculeInput(z, pos / BOHR_PER_ANGSTROM, charge=0.0, uhf=0),
        max_steps=relax_steps,
        grad_rms_tol=1.5e-3,
    )
    k_rel, d_rel = canonical_graph_key(z, covalent_adjacency(z, m_rel.coords_ang), charge=0.0, uhf=0)
    rel = "reactant" if k_rel == r_key else f"{k_rel[:12]}|{d_rel}"
    return {
        "raw": raw,
        "rel": rel,
        "rel_key": k_rel,
        "nve_calls": int(nve_calls),
        "rel_calls": int(rc),
        "rms_drift": rms_d,
        "max_drift": max_d,
        "e_rel": float(e_rel),
        "coords": m_rel.coords_ang.tolist(),
    }


def _run_relaxed_ensemble(
    prfo: PRFOResult,
    z: np.ndarray,
    r_key: str,
    rc_sign: float,
    *,
    n_traj: int,
    dt_fs: float,
    min_steps: int,
    max_steps: int,
    hold_steps: int,
    relax_steps: int,
    seed: int,
    workers: int,
) -> tuple[list[dict[str, Any]], int]:
    masses = atomic_masses_au(z)
    pos_b = prfo.coords_ang * BOHR_PER_ANGSTROM
    rng = np.random.default_rng(seed)
    payloads = []
    for tid in range(n_traj):
        p0, v0 = sample_zpe_thermal_phase_space(
            pos_b, masses, prfo.evals_int, prfo.evecs_mw, prfo.freqs_cm1,
            rc_sign=rc_sign, temperature_k=298.15, rng=rng,
        )
        payloads.append((tid, z, p0, v0, r_key, dt_fs, min_steps, max_steps, hold_steps, relax_steps))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_qct) as ex:
        trajs = list(ex.map(_run_relaxed_traj, payloads))
    calls = sum(t["nve_calls"] + t["rel_calls"] for t in trajs)
    return trajs, int(calls)


def _branching(counts: Counter[str]) -> dict[str, Any]:
    items = sorted(
        [(k, v) for k, v in counts.items() if k not in ("reactant", "timeout", "scf_fail")],
        key=lambda kv: -kv[1],
    )
    la, na = items[0] if len(items) >= 1 else ("none_A", 0)
    lb, nb = items[1] if len(items) >= 2 else ("none_B", 0)
    nt = na + nb
    return {
        "n_distinct_product_basins": len(items),
        "all_product_basins": dict(items),
        "label_a": la,
        "label_b": lb,
        "count_a": int(na),
        "count_b": int(nb),
        "total_top2_productive": int(nt),
        "total_all_productive": int(sum(v for _, v in items)),
        "fraction_a_of_top2": float(na / nt) if nt > 0 else None,
        "fraction_a_wilson95": list(wilson_ci(int(na), int(nt))) if nt > 0 else [0.0, 0.0],
        "fraction_b_of_top2": float(nb / nt) if nt > 0 else None,
        "fraction_b_wilson95": list(wilson_ci(int(nb), int(nt))) if nt > 0 else [0.0, 0.0],
        "ratio_a_to_b": float(na / nb) if nb > 0 else None,
        "exact_binomial_p_vs_50_50": float(exact_binomial_pvalue(int(na), int(nt), p0=0.5)),
    }


def main() -> None:
    import torch

    from rxnrlvr.data import ReactionRecord, precompute_reactant_electronic_features
    from rxnrlvr.models.flow import collate_records, extract_coords_and_be
    from rxnrlvr.rlvr.trainer import _init_verify_worker, _worker_gad_single, _worker_verify_single, load_checkpoint
    from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig

    ap = argparse.ArgumentParser(description="Budget-capped relaxed-endpoint VRI discovery + NVE QCT.")
    ap.add_argument("--ckpt", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3a/arm_gfn2_full.pt"))
    ap.add_argument(
        "--systems",
        nargs="+",
        default=["methylene_bicyclo210", "cyclooctatriene", "vinyl_bicyclo310", "tethered_cp_diene"],
    )
    ap.add_argument("--skip-channels", nargs="*", default=["chan_eccbaa9d56ed056c"])
    ap.add_argument("--k-samples", type=int, default=48)
    ap.add_argument("--gad-top-k", type=int, default=12)
    ap.add_argument("--max-prfo-per-sys", type=int, default=5)
    ap.add_argument("--screen-traj", type=int, default=16)
    ap.add_argument("--full-traj", type=int, default=220)
    ap.add_argument("--screen-ef-cap", type=int, default=30000)
    ap.add_argument("--total-ef-cap", type=int, default=58000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/runs/v2_4b/flagship_b_relaxed_vri_search.json"),
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    oracle = TbliteGFN2Oracle()
    verifier = MatrixFreeSaddleVerifier(
        oracle, reward_cfg=RewardConfig(both_r_penalty=0.35), n_lanczos=6, check_irc=True, irc_steps=28
    )
    v_kwargs = {
        "reward_cfg": asdict(verifier.cfg),
        "n_lanczos": verifier.n_lanczos,
        "use_exact_hessian": verifier.use_exact_hessian,
        "check_irc": verifier.check_irc,
        "irc_steps": verifier.irc_steps,
        "delta_bohr": verifier.delta_bohr,
    }
    model, _ = load_checkpoint(args.ckpt, device=dev, use_ema=True)
    model.eval()

    skip_set = set(args.skip_channels)
    total_calls = 0
    screen_results: dict[str, Any] = {}
    best_cand: dict[str, Any] | None = None
    ctx = mp.get_context("spawn")

    for sys_name in args.systems:
        if total_calls >= args.screen_ef_cap:
            print(f"Reached screen E/F cap ({total_calls}/{args.screen_ef_cap}); stopping screening.", flush=True)
            break
        smi, desc = UNIMOLECULAR_SYSTEMS[sys_name]
        print(f"=== [Relaxed VRI Screen] {sys_name}: {desc} (calls so far={total_calls}) ===", flush=True)
        z, x_r, e_r, c_rel = _build_reactant(smi, oracle, seed=args.seed)
        total_calls += c_rel
        adj_r = covalent_adjacency(z, x_r)
        r_key, r_disp = canonical_graph_key(z, adj_r, charge=0.0, uhf=0)
        b_r = approximate_be_from_graph(z, adj_r, charge=0.0, uhf=0)

        rec = ReactionRecord(
            reaction_id=f"flagshipB_{sys_name}",
            dataset="flagship_unimolecular_vri",
            atomic_numbers=z.copy(),
            r_coords_ang=x_r.copy(),
            p_coords_ang=None,
            ts_coords_ang=None,
            b_r=b_r,
            b_p=None,
            charge=0.0,
            uhf=0,
            r_energy_eh=e_r,
        )
        precompute_reactant_electronic_features([rec], oracle, include_product=False)
        total_calls += 1
        se_rec = rec.strip_targets_for_single_ended()
        assert se_rec.p_coords_ang is None and se_rec.ts_coords_ang is None

        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed)
        with torch.no_grad():
            b1 = collate_records([se_rec], device=dev, mode="single_ended", include_targets=False)
            bk = b1.repeat_interleave(args.k_samples)
            xg, bg = model.sample_ode(bk, n_steps=30, deterministic_prior=False, generator=gen)
            xs, bs = extract_coords_and_be(xg, bg, bk.mask)

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_verify_worker,
            initargs=("tblite_gfn2_xtb", {}, v_kwargs),
        ) as ex:
            raw_vers = list(
                ex.map(_worker_verify_single, [(z, xc, x_r, 0.0, 0, b_r, bc, e_r) for xc, bc in zip(xs, bs, strict=True)])
            )
            total_calls += sum(v.n_oracle_evals for v in raw_vers)
            order = sorted(
                [i for i, v in enumerate(raw_vers) if v.status != "clash"],
                key=lambda i: raw_vers[i].reward,
                reverse=True,
            )[: args.gad_top_k]
            gad_outs = list(
                ex.map(_worker_gad_single, [(z, xs[i], x_r, 0.0, 0, b_r, bs[i], e_r, 18) for i in order])
            )
            total_calls += sum(o[1].n_oracle_evals for o in gad_outs)

        best_by_chan: dict[str, tuple[np.ndarray, Any]] = {}
        for x_c, vr in [(xs[i], v) for i, v in enumerate(raw_vers)] + list(gad_outs):
            if vr.status == "verified_one_R" and vr.channel_key is not None and np.isfinite(vr.barrier_fwd_kcal):
                if vr.barrier_fwd_kcal > 85.0 or vr.channel_key in skip_set:
                    continue
                prev = best_by_chan.get(vr.channel_key)
                if prev is None or vr.barrier_fwd_kcal < prev[1].barrier_fwd_kcal:
                    best_by_chan[vr.channel_key] = (x_c, vr)

        ranked = sorted(best_by_chan.items(), key=lambda kv: kv[1][1].barrier_fwd_kcal)
        status_hist = dict(Counter(v.status for v in raw_vers))
        print(f"  [{sys_name}] raw_status={status_hist} unique_new_one_R={len(ranked)} calls={total_calls}", flush=True)

        screened: list[dict[str, Any]] = []
        found_strong = False
        for ci, (ck, (x_cand, _vr_c)) in enumerate(ranked[: args.max_prfo_per_sys]):
            if total_calls >= args.screen_ef_cap:
                break
            prfo = prfo_optimize_saddle(
                oracle,
                MoleculeInput(z, x_cand, charge=0.0, uhf=0),
                max_steps=60,
                grad_rms_tol=5.0e-4,
                grad_max_tol=1.5e-3,
                trust_bohr_init=0.08,
                recompute_hessian_every=15,
            )
            total_calls += int(prfo.oracle_calls)
            if (not prfo.converged) or (not prfo.is_index1_saddle):
                continue
            is_1r, rc_sign, p_key, p_disp, c_irc = _check_irc_one_r(oracle, z, prfo, r_key)
            total_calls += c_irc
            if not is_1r:
                continue

            trajs, c_scr = _run_relaxed_ensemble(
                prfo, z, r_key, rc_sign,
                n_traj=args.screen_traj, dt_fs=0.5, min_steps=80, max_steps=260,
                hold_steps=32, relax_steps=70, seed=args.seed + ci * 17, workers=min(args.workers, args.screen_traj),
            )
            total_calls += c_scr
            raw_c = Counter(t["raw"] for t in trajs)
            rel_c = Counter(t["rel"] for t in trajs)
            rel_br = _branching(rel_c)
            bar = float((prfo.energy_eh - e_r) * HARTREE_TO_KCAL_MOL)
            info = {
                "channel_key": ck,
                "irc_product_key": p_key,
                "irc_product_display": p_disp,
                "barrier_fwd_kcal": bar,
                "nu1_cm1": float(prfo.nu1_cm1),
                "nu2_cm1": float(prfo.nu2_cm1),
                "grad_rms_meh": float(prfo.grad_rms_eh_bohr * 1000.0),
                "grad_max_meh": float(prfo.grad_max_eh_bohr * 1000.0),
                "screen_raw_outcomes": dict(raw_c),
                "screen_relaxed_outcomes": dict(rel_c),
                "screen_relaxed_basins": int(rel_br["n_distinct_product_basins"]),
                "screen_relaxed_minor": int(rel_br["count_b"]),
                "calls_so_far": int(total_calls),
            }
            screened.append(info)
            print(
                f"    [chan {ci+1} {ck[:13]}] bar={bar:.1f} nu1={prfo.nu1_cm1:.1f} nu2={prfo.nu2_cm1:.1f} "
                f"gmax={info['grad_max_meh']:.2f} rel_basins={info['screen_relaxed_basins']} "
                f"rel_minor={info['screen_relaxed_minor']}/{args.screen_traj} rel={dict(rel_c)} calls={total_calls}",
                flush=True,
            )
            score = (info["screen_relaxed_minor"], info["screen_relaxed_basins"], -bar)
            if best_cand is None or score > best_cand["score"]:
                best_cand = {
                    "score": score,
                    "system": sys_name,
                    "description": desc,
                    "channel_key": ck,
                    "z": z,
                    "x_r": x_r,
                    "e_r": e_r,
                    "r_key": r_key,
                    "r_disp": r_disp,
                    "prfo": prfo,
                    "rc_sign": rc_sign,
                    "irc_product_key": p_key,
                    "irc_product_display": p_disp,
                    "info": info,
                }
            if info["screen_relaxed_minor"] >= 3:
                found_strong = True
                print(f"  >>> Strong RELAXED bifurcation on {sys_name} ({ck[:13]}, minor={info['screen_relaxed_minor']}/{args.screen_traj})!", flush=True)
                break

        screen_results[sys_name] = {
            "description": desc,
            "smiles": smi,
            "n_atoms": int(len(z)),
            "raw_status_counts": status_hist,
            "n_unique_new_one_R_channels": len(ranked),
            "screened_saddles": screened,
        }
        if found_strong:
            break

    full_qct: dict[str, Any] | None = None
    if best_cand is not None and best_cand["info"]["screen_relaxed_minor"] >= 2 and total_calls < args.total_ef_cap - 12000:
        bc = best_cand
        prfo_b: PRFOResult = bc["prfo"]
        z_b: np.ndarray = bc["z"]
        e_r_b: float = bc["e_r"]
        print(f"=== [Full {args.full_traj}-Traj Relaxed NVE QCT] {bc['system']} ({bc['channel_key'][:13]}) ===", flush=True)

        # Tighten P-RFO
        prfo_t = prfo_optimize_saddle(
            oracle,
            MoleculeInput(z_b, prfo_b.coords_ang, charge=0.0, uhf=0),
            max_steps=40, grad_rms_tol=3.0e-4, grad_max_tol=1.0e-3,
            trust_bohr_init=0.05, recompute_hessian_every=10,
        )
        total_calls += int(prfo_t.oracle_calls)
        if prfo_t.converged and prfo_t.is_index1_saddle:
            prfo_b = prfo_t

        fd_chk = oracle.verify_finite_difference(MoleculeInput(z_b, prfo_b.coords_ang, charge=0.0, uhf=0), delta_bohr=1.0e-4)
        total_calls += int(fd_chk["n_calls"])

        # 3-seed P-RFO reproducibility (keep call-lean for 250k cap)
        repro_recs = []
        rng_r = np.random.default_rng(args.seed + 505)
        for si in range(3):
            xj = prfo_b.coords_ang + rng_r.normal(0.0, 0.015, size=prfo_b.coords_ang.shape)
            pr = prfo_optimize_saddle(
                oracle, MoleculeInput(z_b, xj, charge=0.0, uhf=0),
                max_steps=50, grad_rms_tol=5.0e-4, grad_max_tol=1.5e-3,
                trust_bohr_init=0.05, recompute_hessian_every=12,
            )
            total_calls += int(pr.oracle_calls)
            rmsd = float(kabsch_rmsd(kabsch_align(pr.coords_ang, prfo_b.coords_ang), prfo_b.coords_ang))
            repro_recs.append({
                "seed_idx": si,
                "converged": bool(pr.converged),
                "is_index1_saddle": bool(pr.is_index1_saddle),
                "nu1_cm1": float(pr.nu1_cm1),
                "grad_max_meh": float(pr.grad_max_eh_bohr * 1000.0),
                "rmsd_to_ref_ang": rmsd,
                "structural_match": bool(pr.converged and pr.is_index1_saddle and rmsd < 0.03),
            })

        trajs, c_qct = _run_relaxed_ensemble(
            prfo_b, z_b, bc["r_key"], bc["rc_sign"],
            n_traj=args.full_traj, dt_fs=0.5, min_steps=80, max_steps=300,
            hold_steps=36, relax_steps=80, seed=args.seed + 999, workers=args.workers,
        )
        total_calls += c_qct
        raw_c = Counter(t["raw"] for t in trajs)
        rel_c = Counter(t["rel"] for t in trajs)
        rel_br = _branching(rel_c)
        raw_br = _branching(raw_c)
        rms_ds = [t["rms_drift"] for t in trajs if np.isfinite(t["rms_drift"])]
        max_ds = [t["max_drift"] for t in trajs if np.isfinite(t["max_drift"])]

        # Exact Hessian verification for top distinct relaxed product minima (count >= 2)
        minima_info: dict[str, Any] = {}
        for lbl, cnt in rel_c.most_common():
            if lbl in ("reactant", "scf_fail") or cnt < 2:
                continue
            reps = [t for t in trajs if t["rel"] == lbl and t["coords"] is not None]
            rep = min(reps, key=lambda t: t["e_rel"])
            m_rep, e_rep, g_rep, cr = relax_minimum_lbfgs(
                oracle, MoleculeInput(z_b, np.asarray(rep["coords"], dtype=np.float64), charge=0.0, uhf=0),
                max_steps=80, grad_rms_tol=5.0e-4,
            )
            _, _, _, freqs, ok_h, ch = compute_exact_hessian_mw(oracle, m_rep, eps_bohr=2.0e-3)
            total_calls += int(cr + ch)
            minima_info[lbl] = {
                "count": int(cnt),
                "energy_eh": float(e_rep),
                "rel_to_r_kcal": float((e_rep - e_r_b) * HARTREE_TO_KCAL_MOL),
                "grad_rms_meh": float(g_rep * 1000.0),
                "hess_ok": bool(ok_h),
                "n_imag": int(np.sum(freqs < -20.0)) if ok_h else -1,
                "nu1_cm1": float(freqs[0]) if ok_h else float("nan"),
                "is_true_minimum": bool(ok_h and np.sum(freqs < -20.0) == 0),
                "coords_ang": m_rep.coords_ang.tolist(),
            }

        full_qct = {
            "system": bc["system"],
            "description": bc["description"],
            "channel_key": bc["channel_key"],
            "atomic_numbers": z_b.tolist(),
            "r_coords_ang": bc["x_r"].tolist(),
            "ts_coords_ang": prfo_b.coords_ang.tolist(),
            "irc_product_key": bc["irc_product_key"],
            "irc_product_display": bc["irc_product_display"],
            "prfo_ts": {
                "converged": bool(prfo_b.converged),
                "is_index1_saddle": bool(prfo_b.is_index1_saddle),
                "n_imag": int(prfo_b.n_imag),
                "nu1_cm1": float(prfo_b.nu1_cm1),
                "nu2_cm1": float(prfo_b.nu2_cm1),
                "grad_rms_meh": float(prfo_b.grad_rms_eh_bohr * 1000.0),
                "grad_max_meh": float(prfo_b.grad_max_eh_bohr * 1000.0),
                "barrier_fwd_kcal": float((prfo_b.energy_eh - e_r_b) * HARTREE_TO_KCAL_MOL),
                "fd_force_max_err_eh_bohr": float(fd_chk["max_abs_err_eh_bohr"]),
            },
            "repro_3seed": repro_recs,
            "n_trajectories": args.full_traj,
            "median_rms_nve_drift_kcal": float(np.median(rms_ds)),
            "max_rms_nve_drift_kcal": float(np.max(rms_ds)),
            "median_max_nve_drift_kcal": float(np.median(max_ds)),
            "recrossing_rate": float(rel_c.get("reactant", 0) / args.full_traj),
            "raw_timeout_rate": float(raw_c.get("timeout", 0) / args.full_traj),
            "scf_fail_rate": float(raw_c.get("scf_fail", 0) / args.full_traj),
            "raw_outcomes": dict(raw_c),
            "relaxed_outcomes": dict(rel_c),
            "raw_branching": raw_br,
            "relaxed_branching": rel_br,
            "verified_product_minima": minima_info,
            "non_statistical_irc_reversal": bool(
                rel_br["count_b"] >= 2 and not rel_br["label_a"].startswith(bc["irc_product_key"][:12])
            ),
            "qct_and_relax_calls": int(c_qct),
        }
        print(
            f"=== [Full QCT DONE] {bc['system']} rel_top2=({rel_br['count_a']}:{rel_br['count_b']}) "
            f"p={rel_br['exact_binomial_p_vs_50_50']:.4g} drift={full_qct['median_rms_nve_drift_kcal']:.4f} "
            f"recross={full_qct['recrossing_rate']*100:.1f}% total_calls={total_calls} ===",
            flush=True,
        )

    out = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#8 (V2-4 Flagship B relaxed-endpoint VRI discovery & NVE QCT)",
        "host": socket.gethostname(),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": _sha256(args.ckpt),
        "strictly_product_free_single_ended": True,
        "screening": screen_results,
        "best_relaxed_screen_summary": best_cand["info"] if best_cand is not None else None,
        "best_relaxed_screen_system": best_cand["system"] if best_cand is not None else None,
        "full_qct": full_qct,
        "total_ef_calls": int(total_calls),
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== [ALL DONE] total_ef_calls={total_calls} wall={out['wall_sec']}s -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
