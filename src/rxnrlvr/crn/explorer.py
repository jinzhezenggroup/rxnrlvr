"""Clean-room charge/spin-aware multi-step open chemical reaction network (CRN) explorer
with kinetic route priority and full independent hybrid-DFT path certification.

Strictly product-free: receives ONLY the initial OOD reactant (Z, coords, charge, uhf)
and autonomously expands competing multi-step reaction networks across generations.
"""
from __future__ import annotations

import heapq
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from rxnrlvr.crn.certify import (
    DFTFullCertification,
    ElementaryStep,
    certify_step_full_dft,
)
from rxnrlvr.data import ReactionRecord, precompute_reactant_electronic_features
from rxnrlvr.geometry import (
    HARTREE_TO_KCAL_MOL,
    approximate_be_from_graph,
    canonical_graph_key,
    covalent_adjacency,
)
from rxnrlvr.models.flow import ConservedSaddleFlow, collate_records, extract_coords_and_be
from rxnrlvr.oracles import MoleculeInput, QuantumOracle
from rxnrlvr.qct.dynamics import relax_minimum_lbfgs
from rxnrlvr.rlvr.trainer import (
    _init_verify_worker,
    _worker_gad_single,
    _worker_verify_single,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig, VerificationResult


@dataclass
class SpeciesNode:
    species_key: str
    display_label: str
    atomic_numbers: np.ndarray
    coords_ang: np.ndarray
    b_mat: np.ndarray
    charge: float
    uhf: int
    energy_eh: float
    generation: int
    min_path_barrier_kcal: float
    expanded: bool = False


@dataclass
class CRNConfig:
    max_generations: int = 2
    max_species_to_expand: int = 4
    samples_per_species: int = 32
    ode_steps: int = 30
    gad_top_k: int = 6
    gad_steps: int = 16
    max_barrier_kcal: float = 85.0
    max_oracle_calls: int = 45_000
    n_workers: int = 16
    oracle_worker_name: str = "tblite_gfn2_xtb"
    oracle_worker_kwargs: dict[str, Any] = field(default_factory=dict)
    seed: int = 2026


@dataclass
class CRNResult:
    root_species_key: str
    species: dict[str, SpeciesNode]
    steps: dict[str, ElementaryStep]
    multistep_routes: list[dict[str, Any]]
    status_counts: dict[str, int]
    total_oracle_calls: int
    wall_sec: float


class OpenCRNExplorer:
    """Product-free multi-generation open CRN explorer with kinetic route priority."""

    def __init__(
        self,
        model: ConservedSaddleFlow,
        oracle: QuantumOracle,
        *,
        cfg: CRNConfig | None = None,
        device: torch.device | str = "cuda:0",
    ) -> None:
        if model.config.mode != "single_ended":
            raise ValueError("OpenCRNExplorer requires a single_ended model (strictly product-free).")
        self.model = model
        self.oracle = oracle
        self.cfg = cfg or CRNConfig()
        self.device = torch.device(device)
        self.verifier = MatrixFreeSaddleVerifier(
            oracle,
            reward_cfg=RewardConfig(both_r_penalty=0.35),
            n_lanczos=6,
            check_irc=True,
            irc_steps=28,
        )

    def explore(
        self,
        atomic_numbers: np.ndarray,
        r0_coords_ang: np.ndarray,
        *,
        charge: float,
        uhf: int,
        root_name: str = "R0",
    ) -> CRNResult:
        t0 = time.monotonic()
        cfg = self.cfg
        z = np.asarray(atomic_numbers, dtype=np.int32)
        total_calls = 0

        # Relax initial OOD reactant on online PES to ensure clean minimum baseline
        mol_r0_opt, e_r0, _g_r0, c_rel = relax_minimum_lbfgs(
            self.oracle, MoleculeInput(z, r0_coords_ang, charge, uhf), max_steps=40, grad_rms_tol=1.5e-3
        )
        total_calls += c_rel
        adj0 = covalent_adjacency(z, mol_r0_opt.coords_ang)
        root_key, root_disp = canonical_graph_key(z, adj0, charge=charge, uhf=uhf)
        b0 = approximate_be_from_graph(z, adj0, charge=charge, uhf=uhf)

        species: dict[str, SpeciesNode] = {
            root_key: SpeciesNode(
                species_key=root_key,
                display_label=f"{root_name} ({root_disp})",
                atomic_numbers=z.copy(),
                coords_ang=mol_r0_opt.coords_ang.copy(),
                b_mat=b0,
                charge=float(charge),
                uhf=int(uhf),
                energy_eh=float(e_r0),
                generation=0,
                min_path_barrier_kcal=0.0,
            )
        }
        steps: dict[str, ElementaryStep] = {}
        status_counts: dict[str, int] = {
            "clash": 0,
            "scf_fail": 0,
            "non_index1": 0,
            "index1_both_R": 0,
            "index1_no_R": 0,
            "verified_one_R": 0,
        }

        # Kinetic priority queue: (generation, min_path_barrier_kcal, species_key)
        pq: list[tuple[int, float, str]] = [(0, 0.0, root_key)]
        expanded_count = 0
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)

        v_kwargs = {
            "reward_cfg": asdict(self.verifier.cfg),
            "n_lanczos": self.verifier.n_lanczos,
            "use_exact_hessian": self.verifier.use_exact_hessian,
            "check_irc": self.verifier.check_irc,
            "irc_steps": self.verifier.irc_steps,
            "delta_bohr": self.verifier.delta_bohr,
        }
        ctx = mp.get_context("spawn")
        executor = (
            ProcessPoolExecutor(
                max_workers=cfg.n_workers,
                mp_context=ctx,
                initializer=_init_verify_worker,
                initargs=(cfg.oracle_worker_name, dict(cfg.oracle_worker_kwargs), v_kwargs),
            )
            if cfg.n_workers > 1
            else None
        )

        try:
            self.model.eval()
            while pq and expanded_count < cfg.max_species_to_expand and total_calls < cfg.max_oracle_calls:
                cur_gen, cur_bar, sp_key = heapq.heappop(pq)
                node = species[sp_key]
                if node.expanded or cur_gen >= cfg.max_generations:
                    continue
                node.expanded = True
                expanded_count += 1

                # Build strictly product-free single-ended reactant record with live reactant elec features
                rec = ReactionRecord(
                    reaction_id=f"crn_g{cur_gen}_{sp_key[:10]}",
                    dataset="open_crn",
                    atomic_numbers=z.copy(),
                    r_coords_ang=node.coords_ang.copy(),
                    p_coords_ang=None,
                    ts_coords_ang=None,
                    b_r=node.b_mat.copy(),
                    b_p=None,
                    charge=node.charge,
                    uhf=node.uhf,
                    r_energy_eh=node.energy_eh,
                )
                precompute_reactant_electronic_features([rec], self.oracle, include_product=False)
                total_calls += 1
                se_rec = rec.strip_targets_for_single_ended()

                with torch.no_grad():
                    b1 = collate_records([se_rec], device=self.device, mode="single_ended", include_targets=False)
                    bk = b1.repeat_interleave(cfg.samples_per_species)
                    xg, bg = self.model.sample_ode(bk, n_steps=cfg.ode_steps, deterministic_prior=False, generator=gen)
                    xs, bs = extract_coords_and_be(xg, bg, bk.mask)

                payloads = [
                    (z, xc, node.coords_ang, node.charge, node.uhf, node.b_mat, bc, node.energy_eh)
                    for xc, bc in zip(xs, bs, strict=True)
                ]
                if executor is not None:
                    raw_vers = list(executor.map(_worker_verify_single, payloads))
                else:
                    raw_vers = [
                        self.verifier.verify_single_ended(
                            MoleculeInput(z, xc, node.charge, node.uhf),
                            MoleculeInput(z, node.coords_ang, node.charge, node.uhf),
                            b_r=node.b_mat,
                            b_pred=bc,
                            e_r_eh=node.energy_eh,
                        )
                        for xc, bc in zip(xs, bs, strict=True)
                    ]
                for vr in raw_vers:
                    total_calls += vr.n_oracle_evals
                    status_counts[vr.status] = status_counts.get(vr.status, 0) + 1

                candidates_verified: list[tuple[np.ndarray, VerificationResult]] = [
                    (xs[i], vr)
                    for i, vr in enumerate(raw_vers)
                    if vr.status == "verified_one_R" and vr.channel_key is not None and vr.x_p_irc_ang is not None
                ]

                # Run decoupled BE-GAD on top-scoring non-clash candidates to harvest clean low-barrier saddles
                if cfg.gad_top_k > 0 and total_calls < cfg.max_oracle_calls:
                    order = sorted(
                        [i for i, vr in enumerate(raw_vers) if vr.status != "clash"],
                        key=lambda i: -raw_vers[i].reward,
                    )[: cfg.gad_top_k]
                    gad_payloads = [
                        (z, xs[i], node.coords_ang, node.charge, node.uhf, node.b_mat, bs[i], node.energy_eh, cfg.gad_steps)
                        for i in order
                    ]
                    if executor is not None:
                        gad_outs = list(executor.map(_worker_gad_single, gad_payloads))
                    else:
                        gad_outs = []
                        for p in gad_payloads:
                            rm, vrg = self.verifier.search_and_verify_single_ended(
                                MoleculeInput(p[0], p[1], p[3], p[4]),
                                MoleculeInput(p[0], p[2], p[3], p[4]),
                                b_r=p[5],
                                b_pred=p[6],
                                gad_steps=p[8],
                                e_r_eh=p[7],
                            )
                            gad_outs.append((rm.coords_ang, vrg))
                    for x_ref, vr_g in gad_outs:
                        total_calls += vr_g.n_oracle_evals
                        if vr_g.status == "verified_one_R" and vr_g.channel_key is not None and vr_g.x_p_irc_ang is not None:
                            candidates_verified.append((x_ref, vr_g))

                # Group discovered channels by lowest barrier & register new intermediate species
                best_by_chan: dict[str, tuple[np.ndarray, VerificationResult]] = {}
                for x_ts, vr in candidates_verified:
                    if not np.isfinite(vr.barrier_fwd_kcal) or vr.barrier_fwd_kcal > cfg.max_barrier_kcal:
                        continue
                    assert vr.channel_key is not None
                    prev = best_by_chan.get(vr.channel_key)
                    if prev is None or (vr.barrier_fwd_kcal + 25.0 * vr.grad_rms_eh_bohr) < (
                        prev[1].barrier_fwd_kcal + 25.0 * prev[1].grad_rms_eh_bohr
                    ):
                        best_by_chan[vr.channel_key] = (x_ts, vr)

                for chan_key, (x_ts, vr) in sorted(best_by_chan.items(), key=lambda kv: kv[1][1].barrier_fwd_kcal):
                    assert vr.x_p_irc_ang is not None
                    mol_p_opt, e_p_opt, _g_p, c_p = relax_minimum_lbfgs(
                        self.oracle,
                        MoleculeInput(z, vr.x_p_irc_ang, node.charge, node.uhf),
                        max_steps=40,
                        grad_rms_tol=2.0e-3,
                    )
                    total_calls += c_p
                    adj_p = covalent_adjacency(z, mol_p_opt.coords_ang)
                    tgt_key, tgt_disp = canonical_graph_key(z, adj_p, charge=node.charge, uhf=node.uhf)
                    if tgt_key == sp_key:
                        continue  # conformational collapse after full relaxation
                    bar_fwd = float((vr.energy_eh - node.energy_eh) * HARTREE_TO_KCAL_MOL)
                    bar_rev = float((vr.energy_eh - e_p_opt) * HARTREE_TO_KCAL_MOL)
                    if not (np.isfinite(bar_fwd) and -5.0 <= bar_fwd <= cfg.max_barrier_kcal):
                        continue

                    step_id = f"{sp_key[:8]}_to_{tgt_key[:8]}"
                    prev_step = steps.get(step_id)
                    if prev_step is None or bar_fwd < prev_step.barrier_fwd_kcal:
                        steps[step_id] = ElementaryStep(
                            step_id=step_id,
                            source_key=sp_key,
                            target_key=tgt_key,
                            channel_key=chan_key,
                            generation=cur_gen + 1,
                            ts_coords_ang=x_ts.copy(),
                            r_coords_ang=node.coords_ang.copy(),
                            p_coords_ang=mol_p_opt.coords_ang.copy(),
                            ts_energy_eh=float(vr.energy_eh),
                            r_energy_eh=float(node.energy_eh),
                            p_energy_eh=float(e_p_opt),
                            barrier_fwd_kcal=bar_fwd,
                            barrier_rev_kcal=bar_rev,
                            nu1_cm1=float(vr.nu1_cm1),
                            nu2_cm1=float(vr.nu2_cm1),
                            grad_rms_eh_bohr=float(vr.grad_rms_eh_bohr),
                            charge=node.charge,
                            uhf=node.uhf,
                            atomic_numbers=z.copy(),
                        )

                    path_bar = max(cur_bar, bar_fwd)
                    if tgt_key not in species:
                        species[tgt_key] = SpeciesNode(
                            species_key=tgt_key,
                            display_label=f"I{len(species)} ({tgt_disp})",
                            atomic_numbers=z.copy(),
                            coords_ang=mol_p_opt.coords_ang.copy(),
                            b_mat=approximate_be_from_graph(z, adj_p, charge=node.charge, uhf=node.uhf),
                            charge=node.charge,
                            uhf=node.uhf,
                            energy_eh=float(e_p_opt),
                            generation=cur_gen + 1,
                            min_path_barrier_kcal=path_bar,
                        )
                        if cur_gen + 1 < cfg.max_generations:
                            heapq.heappush(pq, (cur_gen + 1, path_bar, tgt_key))
                    elif path_bar < species[tgt_key].min_path_barrier_kcal:
                        species[tgt_key].min_path_barrier_kcal = path_bar
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        routes = _extract_multistep_routes(root_key, species, steps)
        return CRNResult(
            root_species_key=root_key,
            species=species,
            steps=steps,
            multistep_routes=routes,
            status_counts=status_counts,
            total_oracle_calls=total_calls,
            wall_sec=round(time.monotonic() - t0, 2),
        )


def _extract_multistep_routes(
    root_key: str,
    species: dict[str, SpeciesNode],
    steps: dict[str, ElementaryStep],
) -> list[dict[str, Any]]:
    """Enumerate 1-step and 2-step competing kinetic pathways starting from root_key."""
    adj: dict[str, list[ElementaryStep]] = {}
    for st in steps.values():
        adj.setdefault(st.source_key, []).append(st)
    routes: list[dict[str, Any]] = []
    for s1 in sorted(adj.get(root_key, []), key=lambda s: s.barrier_fwd_kcal):
        routes.append(
            {
                "n_steps": 1,
                "step_ids": [s1.step_id],
                "species_keys": [root_key, s1.target_key],
                "max_barrier_kcal": float(s1.barrier_fwd_kcal),
                "step_barriers_kcal": [float(s1.barrier_fwd_kcal)],
                "net_reaction_energy_kcal": float(
                    (species[s1.target_key].energy_eh - species[root_key].energy_eh) * HARTREE_TO_KCAL_MOL
                ),
            }
        )
        for s2 in sorted(adj.get(s1.target_key, []), key=lambda s: s.barrier_fwd_kcal):
            if s2.target_key in (root_key, s1.target_key):
                continue
            # Effective barrier relative to root R0
            e_ts2_rel = float((s2.ts_energy_eh - species[root_key].energy_eh) * HARTREE_TO_KCAL_MOL)
            routes.append(
                {
                    "n_steps": 2,
                    "step_ids": [s1.step_id, s2.step_id],
                    "species_keys": [root_key, s1.target_key, s2.target_key],
                    "max_barrier_kcal": float(max(s1.barrier_fwd_kcal, e_ts2_rel)),
                    "step_barriers_kcal": [float(s1.barrier_fwd_kcal), float(s2.barrier_fwd_kcal)],
                    "ts2_rel_root_kcal": e_ts2_rel,
                    "net_reaction_energy_kcal": float(
                        (species[s2.target_key].energy_eh - species[root_key].energy_eh) * HARTREE_TO_KCAL_MOL
                    ),
                }
            )
    routes.sort(key=lambda r: (r["max_barrier_kcal"], r["n_steps"]))
    return routes
