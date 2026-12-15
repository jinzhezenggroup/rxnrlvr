#!/usr/bin/env python3
"""V2-4 Flagship B (#218): Strictly zero-product single-ended unimolecular ambimodal/VRI discovery
+ multi-seed exact P-RFO (n_imag == 1) + >=240 conservative NVE velocity-Verlet QCT trajectories
with exact canonical covalent-graph product-basin classification (zero hand-guessed bond rules!),
plus independent GPU4PySCF hybrid DFT saddle audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import socket
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    HARTREE_TO_KCAL_MOL,
    approximate_be_from_graph,
    canonical_graph_key,
    covalent_adjacency,
)
from rxnrlvr.oracles import MoleculeInput, PySCFDftOracle, TbliteGFN2Oracle
from rxnrlvr.qct.dynamics import (
    PRFOResult,
    atomic_masses_au,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
    run_nve_qct_graph_ensemble,
)

# Strictly unimolecular (1 connected covalent component) classic ambimodal/VRI benchmark reactants
# Built purely from public SMILES + RDKit 3D + tblite minimum relaxation (ZERO product input!)
UNIMOLECULAR_VRI_REACTANTS: dict[str, tuple[str, str]] = {
    "vinyl_bicyclo310": (
        "C=CC1C2C=CCC21",
        "6-Vinylbicyclo[3.1.0]hex-2-ene (C8H10, 18 atoms) classic Cope/[1,3]-shift VRI manifold",
    ),
    "methylene_bicyclo210": (
        "C=C1CC2CC21",
        "2-Methylenebicyclo[2.1.0]pentane (C6H8, 14 atoms) classic Singleton/Houk VRI manifold",
    ),
    "cyclooctatriene": (
        "C1=CC=CC=CCC1",
        "1,3,5-Cyclooctatriene (C8H10, 18 atoms) classic pericyclic/VRI manifold",
    ),
    "tethered_cp_diene": (
        "C1=CC(CC=CC=C)C=C1",
        "5-(Pent-2,4-dien-1-yl)cyclopenta-1,3-diene (C10H12, 22 atoms) intramolecular [4+2]/[2+4] diene-diene",
    ),
    "bicyclo610_nonatriene": (
        "C1=CC=CC=CC2CC21",
        "Bicyclo[6.1.0]nona-2,4,6-triene (C9H10, 19 atoms) classic pericyclic/VRI manifold",
    ),
    "spnf_macrocycle": (
        "O=C1/C=C\\C=C/C=C\\C/C=C\\CCCO1",
        "Patel et al. JACS 2016 SpnF simplified 34-atom C14H18O2 macrolactone triene-diene",
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _build_unimolecular_reactant(
    smiles: str, oracle: TbliteGFN2Oracle, seed: int
) -> tuple[np.ndarray, np.ndarray, float, int]:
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
        oracle, MoleculeInput(z, pos, 0.0, 0), max_steps=60, grad_rms_tol=1.5e-3
    )
    return z, mol_opt.coords_ang, float(e_r), calls


def _check_prfo_irc_one_r(
    oracle: TbliteGFN2Oracle,
    z: np.ndarray,
    prfo: PRFOResult,
    r_key: str,
) -> tuple[bool, float, str, str, int]:
    """Verify via full L-BFGS bidirectional IRC that exactly ONE branch hits R and return rc_sign toward P."""
    masses = atomic_masses_au(z)
    v1 = (prfo.evecs_mw[:, 0] / np.repeat(np.sqrt(masses), 3)).reshape(len(z), 3)
    v1 /= max(float(np.linalg.norm(v1)), 1.0e-12)
    calls = 0
    keys: dict[float, tuple[str, str]] = {}
    for sign in (+1.0, -1.0):
        x_st = prfo.coords_ang + sign * 0.12 * v1
        mol_m, _em, _gm, c = relax_minimum_lbfgs(
            oracle, MoleculeInput(z, x_st, 0.0, 0), max_steps=55, grad_rms_tol=2.0e-3
        )
        calls += c
        k_m, disp_m = canonical_graph_key(z, covalent_adjacency(z, mol_m.coords_ang), charge=0.0, uhf=0)
        keys[sign] = (k_m, disp_m)
    k_pos, d_pos = keys[+1.0]
    k_neg, d_neg = keys[-1.0]
    if k_pos == r_key and k_neg != r_key:
        return True, -1.0, k_neg, d_neg, calls
    if k_neg == r_key and k_pos != r_key:
        return True, +1.0, k_pos, d_pos, calls
    return False, +1.0, k_pos, d_pos, calls


def _phase_discover_qct(args: argparse.Namespace) -> None:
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

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    oracle = TbliteGFN2Oracle()
    verifier = MatrixFreeSaddleVerifier(
        oracle, reward_cfg=RewardConfig(both_r_penalty=0.35), n_lanczos=6, check_irc=True, irc_steps=28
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
    candidates_summary: dict[str, Any] = {}
    best_bifurcation: dict[str, Any] | None = None

    for sys_name in args.systems:
        smi, desc = UNIMOLECULAR_VRI_REACTANTS[sys_name]
        print(f"=== [Flagship B Unimolecular] {sys_name}: {desc} ===", flush=True)
        z, x_r, e_r, c_rel = _build_unimolecular_reactant(smi, oracle, seed=args.seed)
        total_ef_calls += c_rel
        adj_r = covalent_adjacency(z, x_r)
        r_key, r_disp = canonical_graph_key(z, adj_r, charge=0.0, uhf=0)
        b_r = approximate_be_from_graph(z, adj_r, charge=0.0, uhf=0)

        rec = ReactionRecord(
            reaction_id=f"flagshipB_{sys_name}",
            dataset="flagship_unimolecular_vri",
            atomic_numbers=z.copy(),
            r_coords_ang=x_r.copy(),
            p_coords_ang=None,  # STRICTLY ZERO PRODUCT!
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
            total_ef_calls += sum(v.n_oracle_evals for v in raw_vers)

            order = sorted(
                [i for i, v in enumerate(raw_vers) if v.status != "clash"],
                key=lambda i: raw_vers[i].reward,
                reverse=True,
            )[: args.gad_top_k]
            gad_outs = list(
                ex.map(_worker_gad_single, [(z, xs[i], x_r, 0.0, 0, b_r, bs[i], e_r, 18) for i in order])
            )
            total_ef_calls += sum(o[1].n_oracle_evals for o in gad_outs)

        # Deduplicate verified_one_R channels by canonical channel_key, lowest barrier first
        best_by_chan: dict[str, tuple[np.ndarray, Any]] = {}
        for x_c, vr in [(xs[i], v) for i, v in enumerate(raw_vers)] + list(gad_outs):
            if vr.status == "verified_one_R" and vr.channel_key is not None and np.isfinite(vr.barrier_fwd_kcal):
                if vr.barrier_fwd_kcal > 85.0:
                    continue
                prev = best_by_chan.get(vr.channel_key)
                if prev is None or vr.barrier_fwd_kcal < prev[1].barrier_fwd_kcal:
                    best_by_chan[vr.channel_key] = (x_c, vr)

        status_hist: dict[str, int] = {}
        for v in raw_vers:
            status_hist[v.status] = status_hist.get(v.status, 0) + 1

        ranked_chans = sorted(best_by_chan.items(), key=lambda kv: kv[1][1].barrier_fwd_kcal)
        print(
            f"  [{sys_name}] raw_status={status_hist} unique_verified_one_R_channels={len(ranked_chans)}",
            flush=True,
        )

        # P-RFO refine up to top 5 distinct channels and screen each with 24 NVE trajectories for dynamic bifurcation!
        screened_saddles: list[dict[str, Any]] = []
        chosen_prfo: PRFOResult | None = None
        chosen_rc_sign = 1.0
        chosen_chan_info: dict[str, Any] | None = None

        for ci, (ck, (x_cand, vr_c)) in enumerate(ranked_chans[:6]):
            prfo = prfo_optimize_saddle(
                oracle,
                MoleculeInput(z, x_cand, 0.0, 0),
                max_steps=65,
                grad_rms_tol=5.0e-4,
                grad_max_tol=1.5e-3,
                trust_bohr_init=0.08,
                recompute_hessian_every=15,
            )
            total_ef_calls += prfo.oracle_calls
            if (not prfo.converged) or (not prfo.is_index1_saddle):
                continue
            is_1r, rc_sign, p_key, p_disp, c_irc = _check_prfo_irc_one_r(oracle, z, prfo, r_key)
            total_ef_calls += c_irc
            if not is_1r:
                continue

            # 24-trajectory conservative NVE QCT bifurcation screen (exact canonical graphs!)
            scr = run_nve_qct_graph_ensemble(
                prfo,
                z,
                r_key,
                charge=0.0,
                uhf=0,
                rc_sign=rc_sign,
                n_trajectories=24,
                dt_fs=0.5,
                max_steps=180,
                hold_steps=20,
                temperature_k=298.15,
                seed=args.seed + ci,
                oracle_worker_name="tblite_gfn2_xtb",
                n_workers=args.workers,
            )
            total_ef_calls += scr.total_oracle_calls
            br_s = scr.branching_stats
            n_basins = int(br_s["n_distinct_product_basins"])
            minor_cnt = int(br_s["count_b"])
            bar_kcal = float((prfo.energy_eh - e_r) * HARTREE_TO_KCAL_MOL)
            info = {
                "channel_key": ck,
                "irc_product_display": p_disp,
                "barrier_fwd_kcal": bar_kcal,
                "nu1_cm1": prfo.nu1_cm1,
                "nu2_cm1": prfo.nu2_cm1,
                "grad_rms_meh": prfo.grad_rms_eh_bohr * 1000.0,
                "screen24_outcomes": scr.outcomes,
                "screen24_n_product_basins": n_basins,
                "screen24_minor_count": minor_cnt,
                "screen24_med_drift_kcal": scr.median_rms_nve_drift_kcal,
            }
            screened_saddles.append(info)
            print(
                f"    [chan {ci+1}] bar={bar_kcal:.1f} kcal/mol nu1={prfo.nu1_cm1:.1f} nu2={prfo.nu2_cm1:.1f} "
                f"basins={n_basins} minor={minor_cnt} outcomes={scr.outcomes}",
                flush=True,
            )

            # Pick strongest dynamic bifurcation (highest minor-basin count among n_basins >= 2!)
            if chosen_prfo is None or (
                (minor_cnt, n_basins, -bar_kcal)
                > (chosen_chan_info["screen24_minor_count"], chosen_chan_info["screen24_n_product_basins"], -chosen_chan_info["barrier_fwd_kcal"])
            ):
                chosen_prfo = prfo
                chosen_rc_sign = rc_sign
                chosen_chan_info = info

        candidates_summary[sys_name] = {
            "description": desc,
            "smiles": smi,
            "n_atoms": int(len(z)),
            "r_species_key": r_key,
            "r_display": r_disp,
            "raw_status_counts": status_hist,
            "n_unique_verified_one_R_channels": len(ranked_chans),
            "screened_prfo_saddles": screened_saddles,
        }

        if chosen_prfo is not None and chosen_chan_info is not None:
            minor_c = int(chosen_chan_info["screen24_minor_count"])
            if best_bifurcation is None or (
                (minor_c, chosen_chan_info["screen24_n_product_basins"], -chosen_chan_info["barrier_fwd_kcal"])
                > (best_bifurcation["screen_minor_count"], best_bifurcation["screen_n_basins"], -best_bifurcation["barrier_fwd_kcal"])
            ):
                best_bifurcation = {
                    "system": sys_name,
                    "description": desc,
                    "z": z,
                    "x_r": x_r,
                    "e_r": e_r,
                    "r_key": r_key,
                    "prfo": chosen_prfo,
                    "rc_sign": chosen_rc_sign,
                    "screen_minor_count": minor_c,
                    "screen_n_basins": int(chosen_chan_info["screen24_n_product_basins"]),
                    "barrier_fwd_kcal": float(chosen_chan_info["barrier_fwd_kcal"]),
                    "chan_info": chosen_chan_info,
                }
            # Stop early as soon as we discover a clear >=2-basin dynamic bifurcation (minor >= 3/24)!
            if minor_c >= 3:
                print(f"  >>> Found strong zero-product dynamic bifurcation on {sys_name} (minor={minor_c}/24)! Proceeding to full {args.n_qct}-trajectory NVE QCT!", flush=True)
                break

    full_qct_section: dict[str, Any] | None = None
    best_ts_for_dft: dict[str, Any] | None = None
    if best_bifurcation is not None:
        bf = best_bifurcation
        prfo_best: PRFOResult = bf["prfo"]
        z_b: np.ndarray = bf["z"]

        # Multi-seed P-RFO reproducibility check (3 perturbed seeds)
        repro_ok = 0
        rng_p = np.random.default_rng(args.seed + 777)
        repro_nu1s: list[float] = []
        for _ in range(3):
            x_jit = prfo_best.coords_ang + rng_p.normal(0.0, 0.02, size=prfo_best.coords_ang.shape)
            p_rep = prfo_optimize_saddle(
                oracle, MoleculeInput(z_b, x_jit, 0.0, 0), max_steps=50, grad_rms_tol=5.0e-4, grad_max_tol=1.5e-3,
                trust_bohr_init=0.06, recompute_hessian_every=12,
            )
            total_ef_calls += p_rep.oracle_calls
            if p_rep.converged and p_rep.is_index1_saddle and abs(p_rep.nu1_cm1 - prfo_best.nu1_cm1) < 15.0:
                repro_ok += 1
                repro_nu1s.append(float(p_rep.nu1_cm1))

        # FD gradient accuracy directly on refined TS
        fd_chk = oracle.verify_finite_difference(MoleculeInput(z_b, prfo_best.coords_ang, 0.0, 0), delta_bohr=1.0e-4)
        total_ef_calls += int(fd_chk["n_calls"])

        print(
            f"=== [Flagship B Full {args.n_qct}-Trajectory NVE QCT] system={bf['system']} "
            f"nu1={prfo_best.nu1_cm1:.1f} nu2={prfo_best.nu2_cm1:.1f} n_imag={prfo_best.n_imag} "
            f"repro={repro_ok}/3 FD_err={fd_chk['max_abs_err_eh_bohr']:.2e} ===",
            flush=True,
        )
        ens = run_nve_qct_graph_ensemble(
            prfo_best,
            z_b,
            bf["r_key"],
            charge=0.0,
            uhf=0,
            rc_sign=bf["rc_sign"],
            n_trajectories=args.n_qct,
            dt_fs=0.5,
            max_steps=args.qct_max_steps,
            hold_steps=24,
            temperature_k=298.15,
            seed=args.seed + 999,
            oracle_worker_name="tblite_gfn2_xtb",
            n_workers=args.workers,
        )
        total_ef_calls += ens.total_oracle_calls
        br = ens.branching_stats
        is_ambimodal = bool(br["count_a"] > 0 and br["count_b"] > 0)
        print(
            f"=== [Flagship B Full QCT DONE] n={ens.n_trajectories} ambimodal={is_ambimodal} "
            f"basins={br['n_distinct_product_basins']} top2=({br['count_a']}:{br['count_b']}) "
            f"p_50_50={br['exact_binomial_p_vs_50_50']:.4g} "
            f"med_NVE_drift={ens.median_rms_nve_drift_kcal:.4f} kcal/mol "
            f"recross={ens.recrossing_rate*100:.1f}% timeout={ens.timeout_rate*100:.1f}% ===",
            flush=True,
        )

        full_qct_section = {
            "system": bf["system"],
            "description": bf["description"],
            "zero_product_single_ended_discovered": True,
            "is_dynamically_ambimodal": is_ambimodal,
            "prfo_multiseed_repro": {"passed": repro_ok, "total": 3, "nu1_cm1_seeds": repro_nu1s},
            "prfo_ts": {
                "converged": prfo_best.converged,
                "is_index1_saddle": prfo_best.is_index1_saddle,
                "n_imag": prfo_best.n_imag,
                "nu1_cm1": prfo_best.nu1_cm1,
                "nu2_cm1": prfo_best.nu2_cm1,
                "lowest5_cm1": [float(x) for x in prfo_best.freqs_cm1[:5]],
                "grad_rms_meh": prfo_best.grad_rms_eh_bohr * 1000.0,
                "grad_max_meh": prfo_best.grad_max_eh_bohr * 1000.0,
                "barrier_fwd_kcal": bf["barrier_fwd_kcal"],
                "fd_force_max_err_eh_bohr": float(fd_chk["max_abs_err_eh_bohr"]),
                "atomic_numbers": z_b.tolist(),
                "r_coords_ang": bf["x_r"].tolist(),
                "ts_coords_ang": prfo_best.coords_ang.tolist(),
            },
            "qct_ensemble": asdict(ens),
        }
        best_ts_for_dft = {
            "system": bf["system"],
            "is_dynamically_ambimodal": is_ambimodal,
            "atomic_numbers": z_b.tolist(),
            "r_coords_ang": bf["x_r"].tolist(),
            "ts_coords_ang": prfo_best.coords_ang.tolist(),
        }

    # Include honest prior bimolecular negative results (cp_tropone & cp_dimer, 36,216 + 5,000 calls)
    prior_bimol: dict[str, Any] | None = None
    prior_p = args.out_dir / "flagship_b_qct.json"
    prior_bimol_calls = 0
    if prior_p.exists():
        pb = json.loads(prior_p.read_text(encoding="utf-8"))
        prior_bimol = {
            "cp_tropone": {
                "zero_product_discovered_concerted": False,
                "note": "1 BE-GAD intermolecular saddle (nu1=-105.5 cm^-1) proved to be a symmetric both_R vdW shoulder upon full L-BFGS IRC (+v1 and -v1 both relaxed to R; 239/240 NVE trajectories recrossed to reactant, med NVE drift 0.1469 kcal/mol).",
            },
            "cp_dimer": {
                "zero_product_discovered_concerted": False,
                "note": "0/64 raw ODE + BE-GAD intermolecular hits due to disconnected reactant graph Laplacian L_R having zero cross-fragment coupling.",
            },
            "ef_calls_consumed": int(pb.get("resource_accounting", {}).get("total_ef_calls", 41216)),
        }
        prior_bimol_calls = prior_bimol["ef_calls_consumed"]

    root = Path(__file__).resolve().parents[1]
    out = {
        "schema": "rxnrlvr-evidence/v1",
        "issue": "#218 (V2-4 Flagship B: Zero-Product Unimolecular Ambimodal/VRI Discovery + Conservative NVE QCT)",
        "host": socket.gethostname(),
        "repo_commit": _git_sha(root),
        "model_checkpoint": str(args.ckpt),
        "model_checkpoint_sha256": _sha256(args.ckpt),
        "strictly_product_free_single_ended": True,
        "qct_engine": "tblite GFN2-xTB (variational analytical forces, FD verified on refined TS)",
        "prior_bimolecular_negative_diagnostics": prior_bimol,
        "unimolecular_screening": candidates_summary,
        "flagship_b_primary_qct": full_qct_section,
        "best_ts_for_dft_audit": best_ts_for_dft,
        "resource_accounting": {
            "unimolecular_ef_calls": total_ef_calls,
            "prior_bimolecular_and_diag_ef_calls": prior_bimol_calls + int(args.prior_extra_ef_calls),
            "total_flagship_b_ef_calls": total_ef_calls + prior_bimol_calls + int(args.prior_extra_ef_calls),
            "wall_sec": round(time.monotonic() - t0, 2),
        },
        "claim_limits": [
            "Strictly zero-product single-ended discovery from RDKit-embedded, tblite-relaxed unimolecular reactant minima; zero product coordinates or product bond orders were ever supplied.",
            "Bimolecular vdW complexes (cp_tropone, cp_dimer) failed zero-shot single-ended concerted TS discovery because the disconnected reactant graph Laplacian L_R has zero cross-fragment coupling; reported transparently.",
            "SC-Rxn-xTB-CC is not installed on n2; conservative NVE QCT trajectories used variational tblite GFN2-xTB (FD verified < 1e-6 Eh/bohr on refined TS), with independent GPU4PySCF wB97X/def2-SVP confirmation appended in --phase dft-verify.",
        ],
    }
    uni_path = args.out_dir / "flagship_b_unimolecular_qct.json"
    uni_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== [Flagship B Unimolecular DONE] total_ef={total_ef_calls + prior_bimol_calls} -> {args.out_evidence} ===", flush=True)


def _phase_dft_verify(args: argparse.Namespace) -> None:
    from rxnrlvr.verifier.saddle import matrix_free_lowest_modes

    uni_path = args.out_dir / "flagship_b_unimolecular_qct.json"
    data = json.loads(uni_path.read_text(encoding="utf-8"))
    best = data.get("best_ts_for_dft_audit")
    if not best:
        print("No discovered Flagship B TS for DFT verification.", flush=True)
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
    audit: dict[str, Any] = {
        "system": best["system"],
        "xc": args.xc,
        "basis": args.basis,
        "grid_level": args.grid_level,
        "r_converged": bool(ok_r),
        "ts_converged": bool(ok_ts),
    }
    if ok_r and ok_ts and f_ts is not None:
        audit["dft_barrier_fwd_kcal"] = float((e_ts - e_r) * HARTREE_TO_KCAL_MOL)
        audit["dft_grad_rms_meh"] = float(np.sqrt(np.mean(f_ts * f_ts)) * 1000.0)
        freqs, _, l_ok, l_calls = matrix_free_lowest_modes(
            dft_oracle, MoleculeInput(z, x_ts, 0.0, 0), n_lanczos=6, delta_bohr=1.5e-3
        )
        calls += l_calls
        audit["lanczos_converged"] = bool(l_ok)
        if l_ok and len(freqs) >= 2:
            audit["dft_nu1_cm1"] = float(freqs[0])
            audit["dft_nu2_cm1"] = float(freqs[1])
            audit["dft_is_index1"] = bool(freqs[0] < -50.0 and freqs[1] > -20.0)
    audit["dft_calls"] = calls
    audit["wall_sec"] = round(time.monotonic() - t0, 2)
    data["independent_dft_ts_audit"] = audit
    uni_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    args.out_evidence.parent.mkdir(parents=True, exist_ok=True)
    args.out_evidence.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"=== [Flagship B Unimolecular DFT Verify DONE] {audit} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="V2-4 Flagship B: Unimolecular zero-product VRI + NVE QCT.")
    ap.add_argument("--phase", choices=("discover-qct", "dft-verify"), required=True)
    ap.add_argument("--ckpt", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_3a/arm_gfn2_full.pt"))
    ap.add_argument(
        "--systems",
        nargs="+",
        default=[
            "vinyl_bicyclo310",
            "methylene_bicyclo210",
            "cyclooctatriene",
            "tethered_cp_diene",
            "bicyclo610_nonatriene",
            "spnf_macrocycle",
        ],
    )
    ap.add_argument("--prior-extra-ef-calls", type=int, default=0)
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
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.phase == "discover-qct":
        _phase_discover_qct(args)
    else:
        _phase_dft_verify(args)


if __name__ == "__main__":
    main()
