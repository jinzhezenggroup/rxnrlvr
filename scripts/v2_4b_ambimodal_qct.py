#!/usr/bin/env python3
"""V2-4 Flagship B (#218): Zero-product single-ended ambimodal / VRI discovery
+ multi-seed variational P-RFO exact index-1 saddle refinement
+ >= 240 conservative microcanonical (NVE) velocity-Verlet QCT trajectories
+ independent GPU4PySCF hybrid DFT saddle audit.

Tests strictly zero-product single-ended discovery on classic public ambimodal cycloadditions:
  1. Cyclopentadiene + Tropone (23 atoms, C12H12O): iconic Houk/Caramella [6+4] vs [4+2] VRI
  2. Cyclopentadiene + Cyclopentadiene (20 atoms, C10H12): classic Caramella bis-pericyclic [4+2]/[2+4] VRI

Gate G4 honesty rule: if zero-product single-ended discovery fails to locate a genuine
ambimodal saddle, record the failure state honestly without ever substituting double-ended input!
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
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    approximate_be_from_graph,
    covalent_adjacency,
)
from rxnrlvr.oracles import MoleculeInput, PySCFDftOracle, TbliteGFN2Oracle
from rxnrlvr.qct.dynamics import (
    PRFOResult,
    atomic_masses_au,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
    run_nve_qct_ensemble,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _embed_rdkit_3d(smiles: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit embedding failed for {smiles}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    pos = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(len(z))],
        dtype=np.float64,
    )
    pos -= pos.mean(axis=0, keepdims=True)
    return z, pos


def _align_ring_to_xy(z: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Rotate a planar conjugated ring so its ring plane lies in XY and center sits at origin."""
    c_idx = np.where(z == 6)[0]
    pts = pos[c_idx] - pos[c_idx].mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    rot = vt  # rows are principal axes: x, y in ring plane, z normal
    if np.linalg.det(rot) < 0:
        rot[2] *= -1.0
    aligned = (pos - pos[c_idx].mean(axis=0, keepdims=True)) @ rot.T
    return aligned


def _find_cp_diene_indices(z: np.ndarray, pos: np.ndarray, offset: int = 0) -> dict[str, int]:
    """Topologically identify cyclopentadiene ring carbons: CH2 and C1=C2-C3=C4."""
    adj = covalent_adjacency(z, pos)
    c_nodes = [i for i in range(len(z)) if z[i] == 6]
    ch2 = [i for i in c_nodes if sum(1 for j in range(len(z)) if adj[i, j] and z[j] == 1) == 2]
    assert len(ch2) == 1, f"Expected 1 CH2 in Cp, got {ch2}"
    c_ch2 = ch2[0]
    c_adj = {i: [j for j in c_nodes if adj[i, j]] for i in c_nodes}
    c1 = c_adj[c_ch2][0]
    c2 = [j for j in c_adj[c1] if j != c_ch2][0]
    c3 = [j for j in c_adj[c2] if j != c1][0]
    c4 = [j for j in c_adj[c3] if j != c2][0]
    return {
        "ch2": offset + c_ch2,
        "c1": offset + c1,
        "c2": offset + c2,
        "c3": offset + c3,
        "c4": offset + c4,
    }


def _find_tropone_ring_indices(z: np.ndarray, pos: np.ndarray, offset: int = 0) -> dict[str, int]:
    """Topologically identify tropone carbons C1(=O)-C2=C3-C4=C5-C6=C7."""
    adj = covalent_adjacency(z, pos)
    o_idx = [i for i in range(len(z)) if z[i] == 8][0]
    c_nodes = [i for i in range(len(z)) if z[i] == 6]
    c_adj = {i: [j for j in c_nodes if adj[i, j]] for i in c_nodes}
    c1 = [i for i in c_nodes if adj[i, o_idx]][0]
    order = [c1]
    prev = c1
    cur = c_adj[c1][0]
    while len(order) < 7:
        order.append(cur)
        nxts = [j for j in c_adj[cur] if j != prev]
        prev, cur = cur, nxts[0]
    return {f"c{k+1}": offset + order[k] for k in range(7)} | {"o": offset + o_idx}


def build_prereactive_complex(
    system_name: str, oracle: TbliteGFN2Oracle, seed: int = 42
) -> dict[str, Any]:
    """Construct a strictly reactant-only pi-stacked pre-reactive complex from public SMILES."""
    z1, p1 = _embed_rdkit_3d("C1=CC=CC1", seed=seed)
    p1 = _align_ring_to_xy(z1, p1)
    cp1 = _find_cp_diene_indices(z1, p1, offset=0)
    # Orient Cp1 so CH2 points toward +x
    v_ch2 = p1[cp1["ch2"], :2]
    ang1 = float(np.arctan2(v_ch2[1], v_ch2[0]))
    c1, s1 = np.cos(-ang1), np.sin(-ang1)
    r1 = np.array([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]])
    p1 = p1 @ r1.T

    n1 = len(z1)
    if system_name == "cp_tropone":
        z2, p2 = _embed_rdkit_3d("O=C1C=CC=CC=C1", seed=seed + 1)
        p2 = _align_ring_to_xy(z2, p2)
        tr = _find_tropone_ring_indices(z2, p2, offset=0)
        # Orient tropone carbonyl C1=O toward -x (classic endo [6+4]/[4+2] pre-reactive alignment)
        v_co = p2[tr["c1"], :2]
        ang2 = float(np.arctan2(v_co[1], v_co[0]))
        c2, s2 = np.cos(np.pi - ang2), np.sin(np.pi - ang2)
        r2 = np.array([[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]])
        p2 = p2 @ r2.T
        p2[:, 2] += 3.15
        tr_off = {k: v + n1 for k, v in tr.items()}
        z = np.concatenate([z1, z2])
        pos = np.vstack([p1, p2])
        pos -= pos.mean(axis=0, keepdims=True)
        mol_opt, e_r, g_r, calls = relax_minimum_lbfgs(
            oracle, MoleculeInput(z, pos, 0.0, 0), max_steps=45, grad_rms_tol=1.5e-3
        )
        # Ensure we know exact diene-tropone pairs facing each other
        # Identify which (cp_c1/c4) is closest to (tr_c2/c7)
        d_1_2 = float(np.linalg.norm(mol_opt.coords_ang[cp1["c1"]] - mol_opt.coords_ang[tr_off["c2"]]))
        d_1_7 = float(np.linalg.norm(mol_opt.coords_ang[cp1["c1"]] - mol_opt.coords_ang[tr_off["c7"]]))
        if d_1_2 <= d_1_7:
            a1, a2, a3, a4 = cp1["c1"], cp1["c2"], cp1["c3"], cp1["c4"]
            t2, t3, t4, t5, t6, t7 = tr_off["c2"], tr_off["c3"], tr_off["c4"], tr_off["c5"], tr_off["c6"], tr_off["c7"]
        else:
            a1, a2, a3, a4 = cp1["c1"], cp1["c2"], cp1["c3"], cp1["c4"]
            t2, t3, t4, t5, t6, t7 = tr_off["c7"], tr_off["c6"], tr_off["c5"], tr_off["c4"], tr_off["c3"], tr_off["c2"]
        meta = {
            "system": "cp_tropone",
            "formula": "C12H12O",
            "n_frag1": n1,
            "frag1_carbons": [a1, a2, a3, a4],
            "frag2_carbons": [t2, t3, t4, t5, t6, t7],
            "primary_pair": [a1, t2],
            "channel_a_name": "6+4",
            "channel_a_pair": [a4, t7],
            "channel_b_name": "4+2",
            "channel_b_pair": [a4, t3],
            "channel_b_alt_pair": [a2, t5],
        }
    elif system_name == "cp_dimer":
        z2, p2 = z1.copy(), p1.copy()
        # Rotate second Cp by 180 deg around z (classic Caramella C2 endo bis-pericyclic stacking)
        r180 = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        p2 = p2 @ r180.T
        p2[:, 2] += 3.15
        cp2 = {k: v + n1 for k, v in cp1.items()}
        z = np.concatenate([z1, z2])
        pos = np.vstack([p1, p2])
        pos -= pos.mean(axis=0, keepdims=True)
        mol_opt, e_r, g_r, calls = relax_minimum_lbfgs(
            oracle, MoleculeInput(z, pos, 0.0, 0), max_steps=45, grad_rms_tol=1.5e-3
        )
        # Identify facing diene termini
        d_1_1 = float(np.linalg.norm(mol_opt.coords_ang[cp1["c1"]] - mol_opt.coords_ang[cp2["c1"]]))
        d_1_4 = float(np.linalg.norm(mol_opt.coords_ang[cp1["c1"]] - mol_opt.coords_ang[cp2["c4"]]))
        if d_1_1 <= d_1_4:
            b1, b2, b3, b4 = cp2["c1"], cp2["c2"], cp2["c3"], cp2["c4"]
        else:
            b1, b2, b3, b4 = cp2["c4"], cp2["c3"], cp2["c2"], cp2["c1"]
        meta = {
            "system": "cp_dimer",
            "formula": "C10H12",
            "n_frag1": n1,
            "frag1_carbons": [cp1["c1"], cp1["c2"], cp1["c3"], cp1["c4"]],
            "frag2_carbons": [b1, b2, b3, b4],
            "primary_pair": [cp1["c1"], b1],
            "channel_a_name": "4+2_A",
            "channel_a_pair": [cp1["c4"], b2],
            "channel_b_name": "2+4_B",
            "channel_b_pair": [cp1["c2"], b4],
            "channel_b_alt_pair": [cp1["c4"], b4],
        }
    else:
        raise ValueError(f"Unknown system_name={system_name!r}")

    return {
        "z": z,
        "r_coords_ang": mol_opt.coords_ang,
        "r_energy_eh": float(e_r),
        "r_grad_rms": float(g_r),
        "relax_calls": calls,
        "meta": meta,
    }


def _count_intermolecular_bonds(z: np.ndarray, coords: np.ndarray, n_frag1: int, cutoff: float = 1.90) -> list[tuple[int, int, float]]:
    pairs: list[tuple[int, int, float]] = []
    for i in range(n_frag1):
        if z[i] != 6:
            continue
        for j in range(n_frag1, len(z)):
            if z[j] != 6:
                continue
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if d <= cutoff:
                pairs.append((i, j, d))
    pairs.sort(key=lambda t: t[2])
    return pairs


def _phase_discover_and_qct(args: argparse.Namespace) -> None:
    import torch

    from rxnrlvr.data import ReactionRecord, precompute_reactant_electronic_features
    from rxnrlvr.models.flow import collate_records, extract_coords_and_be
    from rxnrlvr.rlvr.trainer import (
        _init_verify_worker,
        _worker_gad_single,
        _worker_verify_single,
        load_checkpoint,
    )
    from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig


    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    oracle = TbliteGFN2Oracle()
    verifier = MatrixFreeSaddleVerifier(
        oracle, reward_cfg=RewardConfig(both_r_penalty=0.35), n_lanczos=6, check_irc=True, irc_steps=30
    )
    model, _ = load_checkpoint(args.ckpt, device=dev, use_ema=True)
    model.eval()

    v_kwargs = {
        "reward_cfg": asdict(verifier.cfg),
        "n_lanczos": verifier.n_lanczos,
        "use_exact_hessian": verifier.use_exact_hessian,
        "check_irc": verifier.check_irc,
        "irc_steps": verifier.irc_steps,
        "delta_bohr": verifier.delta_bohr,
    }
    ctx = mp.get_context("spawn")

    total_ef_calls = 0
    systems_report: dict[str, Any] = {}
    best_ts_for_dft: dict[str, Any] | None = None

    for sys_name in args.systems:
        print(f"=== [Flagship B] Building zero-product pre-reactive complex: {sys_name} ===", flush=True)
        cpx = build_prereactive_complex(sys_name, oracle, seed=args.seed)
        z = cpx["z"]
        x_r = cpx["r_coords_ang"]
        e_r = cpx["r_energy_eh"]
        meta = cpx["meta"]
        n_frag1 = int(meta["n_frag1"])
        total_ef_calls += int(cpx["relax_calls"])

        adj_r = covalent_adjacency(z, x_r)
        b_r = approximate_be_from_graph(z, adj_r, charge=0.0, uhf=0)
        rec = ReactionRecord(
            reaction_id=f"flagshipB_{sys_name}",
            dataset="flagship_ambimodal",
            atomic_numbers=z.copy(),
            r_coords_ang=x_r.copy(),
            p_coords_ang=None,  # STRICTLY ZERO PRODUCT INPUT!
            ts_coords_ang=None,
            b_r=b_r,
            b_p=None,
            charge=0.0,
            uhf=0,
            r_energy_eh=e_r,
        )
        precompute_reactant_electronic_features([rec], oracle, include_product=False)
        total_ef_calls += 1
        se_rec = rec.strip_targets_for_single_ended()
        assert se_rec.p_coords_ang is None and se_rec.ts_coords_ang is None

        # Zero-product single-ended ODE sampling (K candidates)
        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed)
        with torch.no_grad():
            b1 = collate_records([se_rec], device=dev, mode="single_ended", include_targets=False)
            bk = b1.repeat_interleave(args.k_samples)
            xg, bg = model.sample_ode(bk, n_steps=35, deterministic_prior=False, generator=gen)
            xs, bs = extract_coords_and_be(xg, bg, bk.mask)

        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_verify_worker,
            initargs=("tblite_gfn2_xtb", {}, v_kwargs),
        ) as ex:
            raw_payloads = [
                (z, xc, x_r, 0.0, 0, b_r, bc, e_r) for xc, bc in zip(xs, bs, strict=True)
            ]
            raw_vers = list(ex.map(_worker_verify_single, raw_payloads))
            total_ef_calls += sum(v.n_oracle_evals for v in raw_vers)

            # Decoupled BE-GAD refinement on top non-clash single-ended proposals
            # Prioritize candidates that bring intermolecular carbons closer (product-free physical screen!)
            def _inter_prox(x_c: np.ndarray) -> float:
                c1 = x_c[meta["frag1_carbons"]]
                c2 = x_c[meta["frag2_carbons"]]
                dmat = np.linalg.norm(c1[:, None, :] - c2[None, :, :], axis=-1)
                return float(np.min(dmat))

            cand_order = sorted(
                [i for i, v in enumerate(raw_vers) if v.status != "clash"],
                key=lambda i: (
                    1 if raw_vers[i].status == "verified_one_R" else 0,
                    1 if _inter_prox(xs[i]) < 2.6 else 0,
                    raw_vers[i].reward,
                ),
                reverse=True,
            )[: args.gad_top_k]

            gad_payloads = [
                (z, xs[i], x_r, 0.0, 0, b_r, bs[i], e_r, 20) for i in cand_order
            ]
            gad_outs = list(ex.map(_worker_gad_single, gad_payloads))
            total_ef_calls += sum(o[1].n_oracle_evals for o in gad_outs)

        # Collect all verified_one_R intermolecular cycloaddition TS candidates
        verified_inter: list[tuple[np.ndarray, Any, str]] = []
        for idx_r, vr in enumerate(raw_vers):
            if vr.status == "verified_one_R" and vr.x_p_irc_ang is not None:
                if len(_count_intermolecular_bonds(z, vr.x_p_irc_ang, n_frag1, cutoff=1.85)) >= 1:
                    verified_inter.append((xs[idx_r], vr, "raw_ode"))
        for x_g, vr_g in gad_outs:
            if vr_g.status == "verified_one_R" and vr_g.x_p_irc_ang is not None:
                if len(_count_intermolecular_bonds(z, vr_g.x_p_irc_ang, n_frag1, cutoff=1.85)) >= 1:
                    verified_inter.append((x_g, vr_g, "be_gad"))

        status_hist: dict[str, int] = {}
        for v in raw_vers:
            status_hist[v.status] = status_hist.get(v.status, 0) + 1

        print(
            f"  [{sys_name}] raw_status={status_hist} verified_intermolecular_cands={len(verified_inter)}",
            flush=True,
        )

        if not verified_inter:
            systems_report[sys_name] = {
                "zero_product_single_ended_discovered": False,
                "failure_reason": "No verified_one_R intermolecular cycloaddition TS discovered from zero-product single-ended sampling + BE-GAD.",
                "raw_status_counts": status_hist,
                "n_verified_intermolecular": 0,
            }
            continue

        # Sort by barrier + intermolecular cycloaddition proximity (lowest-barrier real cycloaddition TS)
        verified_inter.sort(key=lambda t: (t[1].barrier_fwd_kcal + 20.0 * t[1].grad_rms_eh_bohr))

        # Run exact P-RFO refinement across up to 3 independent seeds/candidates to verify n_imag == 1
        best_prfo: PRFOResult | None = None
        prfo_trials: list[dict[str, Any]] = []
        for trial_i, (x_cand, vr_cand, src_tag) in enumerate(verified_inter[:3]):
            prfo = prfo_optimize_saddle(
                oracle,
                MoleculeInput(z, x_cand, 0.0, 0),
                max_steps=45,
                grad_rms_tol=5.0e-4,
                grad_max_tol=1.5e-3,
                trust_bohr_init=0.10,
                recompute_hessian_every=18,
            )
            total_ef_calls += prfo.oracle_calls
            inter_cc = _count_intermolecular_bonds(z, prfo.coords_ang, n_frag1, cutoff=3.3)
            prfo_trials.append(
                {
                    "trial": trial_i,
                    "source": src_tag,
                    "converged": prfo.converged,
                    "is_index1": prfo.is_index1_saddle,
                    "n_imag": prfo.n_imag,
                    "nu1_cm1": prfo.nu1_cm1,
                    "nu2_cm1": prfo.nu2_cm1,
                    "grad_rms_meh": prfo.grad_rms_eh_bohr * 1000.0,
                    "barrier_fwd_kcal": float((prfo.energy_eh - e_r) * HARTREE_TO_KCAL_MOL),
                    "shortest_inter_cc_ang": [(int(i), int(j), round(d, 3)) for i, j, d in inter_cc[:4]],
                }
            )
            if prfo.converged and prfo.is_index1_saddle and len(inter_cc) >= 2:
                # Prefer true ambimodal cycloaddition TS (1 primary bond ~1.8-2.4 A + >=2 secondary < 3.2 A)
                if best_prfo is None or (prfo.energy_eh < best_prfo.energy_eh):
                    best_prfo = prfo

        if best_prfo is None:
            systems_report[sys_name] = {
                "zero_product_single_ended_discovered": False,
                "failure_reason": "Discovered candidates failed exact P-RFO n_imag=1 intermolecular saddle certification.",
                "raw_status_counts": status_hist,
                "prfo_trials": prfo_trials,
            }
            continue

        # Multi-seed P-RFO reproducibility check from perturbed copies of best_prfo
        repro_ok = 0
        rng_p = np.random.default_rng(args.seed + 100)
        for rep_i in range(2):
            x_jit = best_prfo.coords_ang + rng_p.normal(0.0, 0.025, size=best_prfo.coords_ang.shape)
            p_rep = prfo_optimize_saddle(
                oracle, MoleculeInput(z, x_jit, 0.0, 0), max_steps=30, grad_rms_tol=5.0e-4, grad_max_tol=1.5e-3
            )
            total_ef_calls += p_rep.oracle_calls
            if p_rep.converged and p_rep.is_index1_saddle and abs(p_rep.nu1_cm1 - best_prfo.nu1_cm1) < 25.0:
                repro_ok += 1

        # Verify FD force accuracy of tblite directly on the refined ambimodal TS
        ts_mol = MoleculeInput(z, best_prfo.coords_ang, 0.0, 0)
        fd_chk = oracle.verify_finite_difference(ts_mol, delta_bohr=1.0e-4)
        total_ef_calls += int(fd_chk["n_calls"])

        # Determine exact forming bond pairs dynamically at this TS geometry!
        inter_at_ts = _count_intermolecular_bonds(z, best_prfo.coords_ang, n_frag1, cutoff=3.5)
        # Primary forming bond = shortest intermolecular C-C at TS
        p_i, p_j, d_prim = inter_at_ts[0]
        # Determine forward RC sign so primary bond (p_i, p_j) SHORTENS along +rc_sign * v1
        masses_au = atomic_masses_au(z)
        inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
        v1_cart = (best_prfo.evecs_mw[:, 0] * inv_sqrt_m3).reshape(len(z), 3)
        vec_p = best_prfo.coords_ang[p_j] - best_prfo.coords_ang[p_i]
        dv_p = v1_cart[p_j] - v1_cart[p_i]
        rc_sign = -1.0 if float(np.dot(vec_p, dv_p)) > 0.0 else 1.0

        # Identify the two competing secondary C-C bonds (distinct atoms from primary bond)
        sec_cands = [
            (i, j, d)
            for (i, j, d) in inter_at_ts[1:]
            if i != p_i and j != p_j
        ]
        # If secondary pairs exist, build clean distance rules for competing cycloadduct channels + reactant recrossing
        if len(sec_cands) >= 2:
            sa_i, sa_j, da = sec_cands[0]
            sb_i, sb_j, db = sec_cands[1]
            # Label channels chemically
            lbl_a = f"channel_A_C{sa_i}-C{sa_j}"
            lbl_b = f"channel_B_C{sb_i}-C{sb_j}"
            if sys_name == "cp_tropone":
                # Identify whether secondary bond closes [6+4] (ring span 5) vs [4+2] (ring span 1 or 3)
                lbl_a = f"cycloadduct_A_({p_i}-{p_j},{sa_i}-{sa_j})"
                lbl_b = f"cycloadduct_B_({p_i}-{p_j},{sb_i}-{sb_j})"
            elif sys_name == "cp_dimer":
                lbl_a = f"bis_pericyclic_A_({p_i}-{p_j},{sa_i}-{sa_j})"
                lbl_b = f"bis_pericyclic_B_({p_i}-{p_j},{sb_i}-{sb_j})"
            rules = [
                {
                    "label": lbl_a,
                    "conditions": [
                        {"i": p_i, "j": p_j, "op": "<", "ang": 1.65},
                        {"i": sa_i, "j": sa_j, "op": "<", "ang": 1.68},
                    ],
                },
                {
                    "label": lbl_b,
                    "conditions": [
                        {"i": p_i, "j": p_j, "op": "<", "ang": 1.65},
                        {"i": sb_i, "j": sb_j, "op": "<", "ang": 1.68},
                    ],
                },
                {
                    "label": "reactant",
                    "conditions": [{"i": p_i, "j": p_j, "op": ">", "ang": 3.10}],
                },
            ]
            if len(sec_cands) >= 3:
                sc_i, sc_j, _dc = sec_cands[2]
                rules.insert(
                    2,
                    {
                        "label": f"channel_C_({p_i}-{p_j},{sc_i}-{sc_j})",
                        "conditions": [
                            {"i": p_i, "j": p_j, "op": "<", "ang": 1.65},
                            {"i": sc_i, "j": sc_j, "op": "<", "ang": 1.68},
                        ],
                    },
                )
        else:
            lbl_a, lbl_b = "adduct_A", "adduct_B"
            rules = [
                {"label": lbl_a, "conditions": [{"i": p_i, "j": p_j, "op": "<", "ang": 1.65}]},
                {"label": "reactant", "conditions": [{"i": p_i, "j": p_j, "op": ">", "ang": 3.10}]},
            ]

        print(
            f"  [{sys_name} P-RFO TS] nu1={best_prfo.nu1_cm1:.1f} nu2={best_prfo.nu2_cm1:.1f} "
            f"n_imag={best_prfo.n_imag} grms={best_prfo.grad_rms_eh_bohr*1000:.2f} mEh "
            f"FD_err={fd_chk['max_abs_err_eh_bohr']:.2e} primary=({p_i},{p_j},{d_prim:.2f}A) "
            f"sec={[(i, j, round(d, 2)) for i, j, d in sec_cands[:3]]} -> launching {args.n_qct} NVE QCT trajs...",
            flush=True,
        )

        ens = run_nve_qct_ensemble(
            best_prfo,
            z,
            charge=0.0,
            uhf=0,
            rc_sign=rc_sign,
            rules=rules,
            product_labels=(lbl_a, lbl_b),
            reactant_label="reactant",
            n_trajectories=args.n_qct,
            dt_fs=0.5,
            max_steps=args.qct_max_steps,
            temperature_k=298.15,
            seed=args.seed,
            oracle_worker_name="tblite_gfn2_xtb",
            n_workers=args.workers,
        )
        total_ef_calls += ens.total_oracle_calls

        br = ens.branching_stats
        is_ambimodal = bool(br["count_a"] > 0 and br["count_b"] > 0)
        print(
            f"  [{sys_name} QCT DONE] n={ens.n_trajectories} outcomes={ens.outcomes} "
            f"ambimodal={is_ambimodal} med_NVE_drift={ens.median_rms_nve_drift_kcal:.4f} kcal/mol "
            f"recross={ens.recrossing_rate*100:.1f}% timeout={ens.timeout_rate*100:.1f}% "
            f"p_50_50={br['exact_binomial_p_vs_50_50']:.4g}",
            flush=True,
        )

        sys_entry = {
            "zero_product_single_ended_discovered": True,
            "is_dynamically_ambimodal": is_ambimodal,
            "formula": meta["formula"],
            "n_atoms": int(len(z)),
            "raw_status_counts": status_hist,
            "n_verified_intermolecular": len(verified_inter),
            "prfo_trials": prfo_trials,
            "prfo_multiseed_repro_passed": repro_ok,
            "prfo_ts": {
                "converged": best_prfo.converged,
                "is_index1_saddle": best_prfo.is_index1_saddle,
                "n_imag": best_prfo.n_imag,
                "nu1_cm1": best_prfo.nu1_cm1,
                "nu2_cm1": best_prfo.nu2_cm1,
                "lowest5_cm1": [float(x) for x in best_prfo.freqs_cm1[:5]],
                "grad_rms_meh": best_prfo.grad_rms_eh_bohr * 1000.0,
                "grad_max_meh": best_prfo.grad_max_eh_bohr * 1000.0,
                "barrier_fwd_kcal": float((best_prfo.energy_eh - e_r) * HARTREE_TO_KCAL_MOL),
                "fd_force_max_err_eh_bohr": float(fd_chk["max_abs_err_eh_bohr"]),
                "intermolecular_cc_ang": [(int(i), int(j), round(d, 3)) for i, j, d in inter_at_ts[:5]],
                "atomic_numbers": z.tolist(),
                "r_coords_ang": x_r.tolist(),
                "ts_coords_ang": best_prfo.coords_ang.tolist(),
            },
            "qct_ensemble": asdict(ens),
        }
        systems_report[sys_name] = sys_entry
        if best_ts_for_dft is None or (is_ambimodal and not best_ts_for_dft.get("is_dynamically_ambimodal")):
            best_ts_for_dft = {
                "system": sys_name,
                "is_dynamically_ambimodal": is_ambimodal,
                "atomic_numbers": z.tolist(),
                "r_coords_ang": x_r.tolist(),
                "ts_coords_ang": best_prfo.coords_ang.tolist(),
            }

    root = Path(__file__).resolve().parents[1]
    out = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#218 (V2-4 Flagship B: Zero-Product Ambimodal/VRI Discovery + Conservative NVE QCT)",
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "repo_commit": _git_sha(root),
        "model_checkpoint": str(args.ckpt),
        "model_checkpoint_sha256": _sha256(args.ckpt),
        "strictly_product_free_single_ended": True,
        "qct_engine": "tblite GFN2-xTB (variational analytical forces, FD verified)",
        "systems": systems_report,
        "best_ts_for_dft_audit": best_ts_for_dft,
        "resource_accounting": {
            "completed_ef_calls": total_ef_calls,
            "prior_failed_attempt_ef_calls": int(args.prior_ef_calls),
            "total_ef_calls": total_ef_calls + int(args.prior_ef_calls),
            "wall_sec": round(time.monotonic() - t0, 2),
        },
        "claim_limits": [
            "Strictly zero-product single-ended discovery from RDKit-embedded, tblite-relaxed pre-reactive pi-stacked complexes; zero product coordinates or target labels were supplied to the generative model.",
            "SC-Rxn-xTB-CC is not installed on n2; conservative NVE QCT trajectories were integrated with variational tblite GFN2-xTB (FD gradient accuracy explicitly audited on the refined TS geometry), with independent GPU4PySCF hybrid DFT saddle confirmation appended in --phase dft-verify.",
        ],
    }
    qct_path = args.out_dir / "flagship_b_qct.json"
    qct_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== [Flagship B QCT DONE] ef_calls={total_ef_calls} -> {args.out_evidence} ===", flush=True)


def _phase_dft_verify(args: argparse.Namespace) -> None:
    from rxnrlvr.verifier.saddle import matrix_free_lowest_modes

    qct_path = args.out_dir / "flagship_b_qct.json"
    data = json.loads(qct_path.read_text(encoding="utf-8"))
    best = data.get("best_ts_for_dft_audit")
    if not best:
        print("No discovered Flagship B TS available for independent DFT verification.", flush=True)
        return

    dft_oracle = PySCFDftOracle(
        xc=args.xc, basis=args.basis, grid_level=args.grid_level, use_gpu=not args.cpu_only, max_cycle=120
    )
    z = np.asarray(best["atomic_numbers"], dtype=np.int32)
    x_r = np.asarray(best["r_coords_ang"], dtype=np.float64)
    x_ts = np.asarray(best["ts_coords_ang"], dtype=np.float64)

    t0 = time.monotonic()
    e_r, _, ok_r, _ = dft_oracle.evaluate_one(MoleculeInput(z, x_r, 0.0, 0), want_forces=False)
    e_ts, f_ts, ok_ts, _ = dft_oracle.evaluate_one(MoleculeInput(z, x_ts, 0.0, 0), want_forces=True)
    calls = 2
    dft_audit: dict[str, Any] = {
        "system": best["system"],
        "xc": args.xc,
        "basis": args.basis,
        "grid_level": args.grid_level,
        "r_converged": bool(ok_r),
        "ts_converged": bool(ok_ts),
    }
    if ok_r and ok_ts and f_ts is not None:
        dft_audit["dft_barrier_fwd_kcal"] = float((e_ts - e_r) * HARTREE_TO_KCAL_MOL)
        dft_audit["dft_grad_rms_meh"] = float(np.sqrt(np.mean(f_ts * f_ts)) * 1000.0)
        freqs, _, l_ok, l_calls = matrix_free_lowest_modes(
            dft_oracle, MoleculeInput(z, x_ts, 0.0, 0), n_lanczos=6, delta_bohr=1.5e-3
        )
        calls += l_calls
        dft_audit["lanczos_converged"] = bool(l_ok)
        if l_ok and len(freqs) >= 2:
            dft_audit["dft_nu1_cm1"] = float(freqs[0])
            dft_audit["dft_nu2_cm1"] = float(freqs[1])
            dft_audit["dft_is_index1"] = bool(freqs[0] < -50.0 and freqs[1] > -20.0)
    dft_audit["dft_calls"] = calls
    dft_audit["wall_sec"] = round(time.monotonic() - t0, 2)

    data["independent_dft_ts_audit"] = dft_audit
    qct_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"=== [Flagship B DFT Verify DONE] {dft_audit} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="V2-4 Flagship B: Zero-product ambimodal VRI + NVE QCT.")
    ap.add_argument("--phase", choices=("discover-qct", "dft-verify"), required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3a/arm_gfn2_full.pt"))
    ap.add_argument("--systems", nargs="+", default=["cp_tropone", "cp_dimer"])
    ap.add_argument("--k-samples", type=int, default=64)
    ap.add_argument("--gad-top-k", type=int, default=16)
    ap.add_argument("--n-qct", type=int, default=240)
    ap.add_argument("--qct-max-steps", type=int, default=240)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_4b"))
    ap.add_argument(
        "--out-evidence",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "evidence" / "v2_4_flagship_b_ambimodal_qct_20261215.json",
    )
    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--prior-ef-calls", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.phase == "discover-qct":
        _phase_discover_and_qct(args)
    else:
        _phase_dft_verify(args)


if __name__ == "__main__":
    main()
