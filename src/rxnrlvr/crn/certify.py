"""Torch-free independent hybrid-DFT path certification (OptTS + exact Hessian + bidirectional IRC + minima).

Designed to run cleanly inside the independent ``xtbflow-qc`` (PySCF / GPU4PySCF) environment
without requiring PyTorch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    canonical_graph_key,
    covalent_adjacency,
)
from rxnrlvr.oracles import MoleculeInput, QuantumOracle
from rxnrlvr.qct.dynamics import (
    atomic_masses_au,
    compute_exact_hessian_mw,
    prfo_optimize_saddle,
    relax_minimum_lbfgs,
)


@dataclass
class ElementaryStep:
    step_id: str
    source_key: str
    target_key: str
    channel_key: str
    generation: int
    ts_coords_ang: np.ndarray
    r_coords_ang: np.ndarray
    p_coords_ang: np.ndarray
    ts_energy_eh: float
    r_energy_eh: float
    p_energy_eh: float
    barrier_fwd_kcal: float
    barrier_rev_kcal: float
    nu1_cm1: float
    nu2_cm1: float
    grad_rms_eh_bohr: float
    charge: float
    uhf: int
    atomic_numbers: np.ndarray

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "source_key": self.source_key,
            "target_key": self.target_key,
            "channel_key": self.channel_key,
            "generation": self.generation,
            "ts_coords_ang": self.ts_coords_ang.tolist(),
            "r_coords_ang": self.r_coords_ang.tolist(),
            "p_coords_ang": self.p_coords_ang.tolist(),
            "ts_energy_eh": self.ts_energy_eh,
            "r_energy_eh": self.r_energy_eh,
            "p_energy_eh": self.p_energy_eh,
            "barrier_fwd_kcal": self.barrier_fwd_kcal,
            "barrier_rev_kcal": self.barrier_rev_kcal,
            "nu1_cm1": self.nu1_cm1,
            "nu2_cm1": self.nu2_cm1,
            "grad_rms_eh_bohr": self.grad_rms_eh_bohr,
            "charge": self.charge,
            "uhf": self.uhf,
            "atomic_numbers": self.atomic_numbers.tolist(),
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> ElementaryStep:
        return cls(
            step_id=str(d["step_id"]),
            source_key=str(d["source_key"]),
            target_key=str(d["target_key"]),
            channel_key=str(d["channel_key"]),
            generation=int(d["generation"]),
            ts_coords_ang=np.asarray(d["ts_coords_ang"], dtype=np.float64),
            r_coords_ang=np.asarray(d["r_coords_ang"], dtype=np.float64),
            p_coords_ang=np.asarray(d["p_coords_ang"], dtype=np.float64),
            ts_energy_eh=float(d["ts_energy_eh"]),
            r_energy_eh=float(d["r_energy_eh"]),
            p_energy_eh=float(d["p_energy_eh"]),
            barrier_fwd_kcal=float(d["barrier_fwd_kcal"]),
            barrier_rev_kcal=float(d["barrier_rev_kcal"]),
            nu1_cm1=float(d["nu1_cm1"]),
            nu2_cm1=float(d["nu2_cm1"]),
            grad_rms_eh_bohr=float(d["grad_rms_eh_bohr"]),
            charge=float(d["charge"]),
            uhf=int(d["uhf"]),
            atomic_numbers=np.asarray(d["atomic_numbers"], dtype=np.int32),
        )


@dataclass
class DFTFullCertification:
    """Full independent hybrid-DFT certification of an elementary step (OptTS + Hessian + IRC + Minima)."""

    step_id: str
    passed_full_certification: bool
    optts_converged: bool
    ts_is_index1: bool
    ts_nu1_cm1: float
    ts_nu2_cm1: float
    ts_n_imag: int
    ts_grad_rms_meh: float
    ts_grad_max_meh: float
    ts_energy_eh: float
    ts_spin_contamination: float
    irc_label: str
    irc_connects_discovered_r: bool
    irc_connects_discovered_p: bool
    endpoint_a_key: str
    endpoint_b_key: str
    r_dft_energy_eh: float
    p_dft_energy_eh: float
    r_min_nu1_cm1: float | None
    p_min_nu1_cm1: float | None
    r_is_minimum: bool
    p_is_minimum: bool
    dft_barrier_fwd_kcal: float
    dft_barrier_rev_kcal: float
    dft_reaction_energy_kcal: float
    ts_coords_dft_ang: list[list[float]]
    r_coords_dft_ang: list[list[float]]
    p_coords_dft_ang: list[list[float]]
    dft_calls_optts_hess: int
    dft_calls_irc_minima: int
    total_dft_calls: int
    wall_sec: float


def _damped_dft_irc_direction(
    oracle: QuantumOracle,
    mol_ts: MoleculeInput,
    mode_cart_unit: np.ndarray,
    direction: float,
    *,
    init_disp_bohr: float = 0.08,
    n_steps: int = 24,
    max_step_ang: float = 0.07,
) -> tuple[MoleculeInput, float, float, int]:
    """Steepest-descent + L-BFGS bidirectional hybrid-DFT IRC branch from TS ± delta * v1."""
    pos_start = mol_ts.coords_ang + direction * (init_disp_bohr / BOHR_PER_ANGSTROM) * mode_cart_unit
    calls = 0
    pos = pos_start.copy()
    for _ in range(min(8, n_steps)):
        _, f, ok, _ = oracle.evaluate_one(
            MoleculeInput(mol_ts.atomic_numbers, pos, mol_ts.charge, mol_ts.uhf), want_forces=True
        )
        calls += 1
        if (not ok) or f is None:
            break
        rms_f = float(np.sqrt(np.mean(f * f)))
        if rms_f < 2.0e-3:
            break
        max_f = float(np.max(np.linalg.norm(f, axis=1)))
        step = f * min(max_step_ang / max(max_f, 1.0e-12), 0.8)
        pos = pos + step
    cur = MoleculeInput(mol_ts.atomic_numbers, pos, mol_ts.charge, mol_ts.uhf)
    rem = max(n_steps - 8, 8)
    mol_min, e_min, g_min, c_rel = relax_minimum_lbfgs(
        oracle, cur, max_steps=rem, grad_rms_tol=1.5e-3, max_step_ang=max_step_ang
    )
    return mol_min, e_min, g_min, calls + c_rel


def certify_step_full_dft(
    dft_oracle: QuantumOracle,
    step: ElementaryStep,
    *,
    max_prfo_steps: int = 35,
    irc_steps: int = 26,
    verify_endpoint_hessians: bool = True,
    eps_bohr: float = 2.0e-3,
    trust_bohr_init: float = 0.10,
    recompute_hessian_every: int = 18,
) -> DFTFullCertification:
    """Execute full independent hybrid-DFT certification:
    (1) DFT P-RFO OptTS, (2) exact DFT Hessian (n_imag == 1),
    (3) bidirectional DFT IRC, (4) both endpoint minima exact Hessians.
    """
    t0 = time.monotonic()
    z = step.atomic_numbers
    q, uhf = step.charge, step.uhf

    key_r_exp, _ = canonical_graph_key(z, covalent_adjacency(z, step.r_coords_ang), charge=q, uhf=uhf)
    key_p_exp, _ = canonical_graph_key(z, covalent_adjacency(z, step.p_coords_ang), charge=q, uhf=uhf)

    prfo = prfo_optimize_saddle(
        dft_oracle,
        MoleculeInput(z, step.ts_coords_ang, charge=q, uhf=uhf),
        max_steps=max_prfo_steps,
        grad_rms_tol=1.0e-3,
        grad_max_tol=2.5e-3,
        trust_bohr_init=trust_bohr_init,
        recompute_hessian_every=recompute_hessian_every,
        eps_bohr=eps_bohr,
    )
    calls_optts = prfo.oracle_calls

    if (not prfo.converged) or (not prfo.is_index1_saddle) or prfo.evecs_mw.shape[1] == 0:
        irc_skip_label = (
            "not_run_non_converged"
            if (prfo.is_index1_saddle and not prfo.converged)
            else "not_run_non_index1"
        )
        return DFTFullCertification(
            step_id=step.step_id,
            passed_full_certification=False,
            optts_converged=prfo.converged,
            ts_is_index1=prfo.is_index1_saddle,
            ts_nu1_cm1=prfo.nu1_cm1,
            ts_nu2_cm1=prfo.nu2_cm1,
            ts_n_imag=prfo.n_imag,
            ts_grad_rms_meh=prfo.grad_rms_eh_bohr * 1000.0,
            ts_grad_max_meh=prfo.grad_max_eh_bohr * 1000.0,
            ts_energy_eh=prfo.energy_eh,
            ts_spin_contamination=prfo.spin_contamination,
            irc_label=irc_skip_label,
            irc_connects_discovered_r=False,
            irc_connects_discovered_p=False,
            endpoint_a_key="",
            endpoint_b_key="",
            r_dft_energy_eh=float("nan"),
            p_dft_energy_eh=float("nan"),
            r_min_nu1_cm1=None,
            p_min_nu1_cm1=None,
            r_is_minimum=False,
            p_is_minimum=False,
            dft_barrier_fwd_kcal=float("nan"),
            dft_barrier_rev_kcal=float("nan"),
            dft_reaction_energy_kcal=float("nan"),
            ts_coords_dft_ang=prfo.coords_ang.tolist(),
            r_coords_dft_ang=step.r_coords_ang.tolist(),
            p_coords_dft_ang=step.p_coords_ang.tolist(),
            dft_calls_optts_hess=calls_optts,
            dft_calls_irc_minima=0,
            total_dft_calls=calls_optts,
            wall_sec=round(time.monotonic() - t0, 2),
        )

    masses_au = atomic_masses_au(z)
    inv_sqrt_m3 = 1.0 / np.repeat(np.sqrt(masses_au), 3)
    v1_cart = (prfo.evecs_mw[:, 0] * inv_sqrt_m3).reshape(len(z), 3)
    v1_cart /= max(float(np.linalg.norm(v1_cart)), 1.0e-12)
    mol_ts_dft = MoleculeInput(z, prfo.coords_ang, charge=q, uhf=uhf)

    mol_a, e_a, _ga, c_a = _damped_dft_irc_direction(dft_oracle, mol_ts_dft, v1_cart, +1.0, n_steps=irc_steps)
    mol_b, e_b, _gb, c_b = _damped_dft_irc_direction(dft_oracle, mol_ts_dft, v1_cart, -1.0, n_steps=irc_steps)
    calls_irc = c_a + c_b

    key_a, _ = canonical_graph_key(z, covalent_adjacency(z, mol_a.coords_ang), charge=q, uhf=uhf)
    key_b, _ = canonical_graph_key(z, covalent_adjacency(z, mol_b.coords_ang), charge=q, uhf=uhf)

    a_is_r = key_a == key_r_exp
    b_is_r = key_b == key_r_exp
    if a_is_r and b_is_r:
        irc_label = "both_R"
        mol_r_fin, e_r_fin, mol_p_fin, e_p_fin = mol_a, e_a, mol_b, e_b
        connects_r, connects_p = True, False
    elif a_is_r and not b_is_r:
        irc_label = "one_R"
        mol_r_fin, e_r_fin, mol_p_fin, e_p_fin = mol_a, e_a, mol_b, e_b
        connects_r, connects_p = True, (key_b == key_p_exp)
    elif b_is_r and not a_is_r:
        irc_label = "one_R"
        mol_r_fin, e_r_fin, mol_p_fin, e_p_fin = mol_b, e_b, mol_a, e_a
        connects_r, connects_p = True, (key_a == key_p_exp)
    else:
        irc_label = "no_R"
        mol_r_fin, e_r_fin, mol_p_fin, e_p_fin = mol_a, e_a, mol_b, e_b
        connects_r, connects_p = False, False

    r_nu1: float | None = None
    p_nu1: float | None = None
    r_is_min = False
    p_is_min = False
    if verify_endpoint_hessians and irc_label == "one_R":
        _, _, _, freqs_r, ok_hr, c_hr = compute_exact_hessian_mw(dft_oracle, mol_r_fin, eps_bohr=eps_bohr)
        _, _, _, freqs_p, ok_hp, c_hp = compute_exact_hessian_mw(dft_oracle, mol_p_fin, eps_bohr=eps_bohr)
        calls_irc += c_hr + c_hp
        if ok_hr and len(freqs_r) > 0:
            r_nu1 = float(freqs_r[0])
            r_is_min = bool(r_nu1 > -35.0)
        if ok_hp and len(freqs_p) > 0:
            p_nu1 = float(freqs_p[0])
            p_is_min = bool(p_nu1 > -35.0)

    bar_fwd = float((prfo.energy_eh - e_r_fin) * HARTREE_TO_KCAL_MOL)
    bar_rev = float((prfo.energy_eh - e_p_fin) * HARTREE_TO_KCAL_MOL)
    d_rxn = float((e_p_fin - e_r_fin) * HARTREE_TO_KCAL_MOL)
    passed = bool(
        prfo.converged
        and prfo.is_index1_saddle
        and prfo.grad_rms_eh_bohr <= 1.0e-3
        and prfo.grad_max_eh_bohr <= 2.5e-3
        and irc_label == "one_R"
        and r_is_min
        and p_is_min
        and bar_fwd > 0.0
        and bar_rev > 0.0
    )
    return DFTFullCertification(
        step_id=step.step_id,
        passed_full_certification=passed,
        optts_converged=prfo.converged,
        ts_is_index1=prfo.is_index1_saddle,
        ts_nu1_cm1=prfo.nu1_cm1,
        ts_nu2_cm1=prfo.nu2_cm1,
        ts_n_imag=prfo.n_imag,
        ts_grad_rms_meh=prfo.grad_rms_eh_bohr * 1000.0,
        ts_grad_max_meh=prfo.grad_max_eh_bohr * 1000.0,
        ts_energy_eh=prfo.energy_eh,
        ts_spin_contamination=prfo.spin_contamination,
        irc_label=irc_label,
        irc_connects_discovered_r=connects_r,
        irc_connects_discovered_p=connects_p,
        endpoint_a_key=key_a,
        endpoint_b_key=key_b,
        r_dft_energy_eh=float(e_r_fin),
        p_dft_energy_eh=float(e_p_fin),
        r_min_nu1_cm1=r_nu1,
        p_min_nu1_cm1=p_nu1,
        r_is_minimum=r_is_min,
        p_is_minimum=p_is_min,
        dft_barrier_fwd_kcal=bar_fwd,
        dft_barrier_rev_kcal=bar_rev,
        dft_reaction_energy_kcal=d_rxn,
        ts_coords_dft_ang=prfo.coords_ang.tolist(),
        r_coords_dft_ang=mol_r_fin.coords_ang.tolist(),
        p_coords_dft_ang=mol_p_fin.coords_ang.tolist(),
        dft_calls_optts_hess=calls_optts,
        dft_calls_irc_minima=calls_irc,
        total_dft_calls=calls_optts + calls_irc,
        wall_sec=round(time.monotonic() - t0, 2),
    )
