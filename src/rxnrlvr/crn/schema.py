"""Torch-free CRN data schemas and canonical stoichiometry helpers.

Single source of truth for :class:`ElementaryStep` (unifying the former v2 base in
``certify.py`` and v4 subclass in ``explorer.py``), :class:`DFTFullCertification`,
:class:`SpeciesNode`, :class:`CRNConfig`, and :class:`CRNResult`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rxnrlvr.data import molecular_formula


def _canonical_charge_key(charge: float) -> int | float:
    qf = float(charge)
    qi = int(round(qf))
    return qi if abs(qf - qi) <= 1.0e-6 else round(qf, 6)


def make_stoichiometry_key(
    formula: str,
    charge: float,
    uhf: int,
) -> tuple[str, int | float, int]:
    """Canonical ``(formula, charge, uhf)`` stoichiometry key separating fragments from parents."""
    return (str(formula), _canonical_charge_key(charge), int(uhf))


@dataclass
class ElementaryStep:
    """Unified elementary CRN step (v2 base fields + defaulted v4 metadata).

    All v4 fields carry defaults at the end so all v2 positional/keyword constructors remain
    valid and :meth:`from_json_dict` losslessly round-trips both v2 and v4 JSON payloads.
    """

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
    # v4 dissociation / fragment-splitting metadata (defaulted for v2 compatibility)
    is_dissociation: bool = False
    fragment_keys: list[str] = field(default_factory=list)
    fragment_formulas: list[str] = field(default_factory=list)
    fragment_charges: list[float] = field(default_factory=list)
    fragment_uhfs: list[int] = field(default_factory=list)
    spin_assignment_status: str = "unimolecular"  # unimolecular | exact_parity | ambiguous
    fragment_energies_eh: list[float] = field(default_factory=list)
    # Co-fragment energy offset relative to root R0 (Eh):
    # - ``source_cofragment_energy_offset_eh``: spectator offset of ``source_key`` (for E(TS) - E(R0)).
    # - ``cofragment_energy_offset_eh``: for a dissociation step ``A -> B + C``, equals
    #   ``source_offset + sum(E(cofragments))`` for the resulting radical fragment; for a
    #   non-dissociation step, equals ``source_cofragment_energy_offset_eh``.
    cofragment_energy_offset_eh: float = 0.0
    source_cofragment_energy_offset_eh: float = 0.0
    # Reverse-edge linking metadata
    reverse_step_id: str | None = None
    barrier_consistency_kcal: float | None = None
    rxn_energy_consistency_kcal: float | None = None
    # Optional canonical mass-weighted imaginary mode [v-] (N, 3) for downstream DFT seeding
    v1_mw_unit: np.ndarray | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "source_key": self.source_key,
            "target_key": self.target_key,
            "channel_key": self.channel_key,
            "generation": self.generation,
            "ts_coords_ang": np.asarray(self.ts_coords_ang, dtype=np.float64).tolist(),
            "r_coords_ang": np.asarray(self.r_coords_ang, dtype=np.float64).tolist(),
            "p_coords_ang": np.asarray(self.p_coords_ang, dtype=np.float64).tolist(),
            "ts_energy_eh": float(self.ts_energy_eh),
            "r_energy_eh": float(self.r_energy_eh),
            "p_energy_eh": float(self.p_energy_eh),
            "barrier_fwd_kcal": float(self.barrier_fwd_kcal),
            "barrier_rev_kcal": float(self.barrier_rev_kcal),
            "nu1_cm1": float(self.nu1_cm1),
            "nu2_cm1": float(self.nu2_cm1),
            "grad_rms_eh_bohr": float(self.grad_rms_eh_bohr),
            "charge": float(self.charge),
            "uhf": int(self.uhf),
            "atomic_numbers": np.asarray(self.atomic_numbers, dtype=np.int32).tolist(),
            "is_dissociation": bool(self.is_dissociation),
            "fragment_keys": list(self.fragment_keys),
            "fragment_formulas": list(self.fragment_formulas),
            "fragment_charges": [float(q) for q in self.fragment_charges],
            "fragment_uhfs": [int(u) for u in self.fragment_uhfs],
            "spin_assignment_status": str(self.spin_assignment_status),
            "fragment_energies_eh": [float(e) for e in self.fragment_energies_eh],
            "cofragment_energy_offset_eh": float(self.cofragment_energy_offset_eh),
            "source_cofragment_energy_offset_eh": float(self.source_cofragment_energy_offset_eh),
            "reverse_step_id": self.reverse_step_id,
            "barrier_consistency_kcal": (
                float(self.barrier_consistency_kcal)
                if self.barrier_consistency_kcal is not None
                else None
            ),
            "rxn_energy_consistency_kcal": (
                float(self.rxn_energy_consistency_kcal)
                if self.rxn_energy_consistency_kcal is not None
                else None
            ),
            "v1_mw_unit": (
                np.asarray(self.v1_mw_unit, dtype=np.float64).tolist()
                if self.v1_mw_unit is not None
                else None
            ),
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any]) -> ElementaryStep:
        v1_raw = d.get("v1_mw_unit")
        v1_arr = np.asarray(v1_raw, dtype=np.float64) if v1_raw is not None else None
        bc_raw = d.get("barrier_consistency_kcal")
        rc_raw = d.get("rxn_energy_consistency_kcal")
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
            is_dissociation=bool(d.get("is_dissociation", False)),
            fragment_keys=[str(k) for k in d.get("fragment_keys", [])],
            fragment_formulas=[str(f) for f in d.get("fragment_formulas", [])],
            fragment_charges=[float(q) for q in d.get("fragment_charges", [])],
            fragment_uhfs=[int(u) for u in d.get("fragment_uhfs", [])],
            spin_assignment_status=str(d.get("spin_assignment_status", "unimolecular")),
            fragment_energies_eh=[float(e) for e in d.get("fragment_energies_eh", [])],
            cofragment_energy_offset_eh=float(d.get("cofragment_energy_offset_eh", 0.0)),
            source_cofragment_energy_offset_eh=float(d.get("source_cofragment_energy_offset_eh", 0.0)),
            reverse_step_id=str(d["reverse_step_id"]) if d.get("reverse_step_id") is not None else None,
            barrier_consistency_kcal=float(bc_raw) if bc_raw is not None else None,
            rxn_energy_consistency_kcal=float(rc_raw) if rc_raw is not None else None,
            v1_mw_unit=v1_arr,
        )


CRNElementaryStep = ElementaryStep


@dataclass
class DFTFullCertification:
    """Full independent hybrid-DFT certification of an elementary step.

    Note on naming: ``irc_label``, ``irc_connects_discovered_r``, and
    ``irc_connects_discovered_p`` are retained strictly for backward schema compatibility
    with archived ``v2`` callers and tests; they report the result of the short SD+L-BFGS
    ``bidirectional_endpoint_connectivity`` check (NOT a full mass-weighted IRC).
    """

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
    r_is_minimum: bool | None
    p_is_minimum: bool | None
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
    # v3 hardening fields (defaulted at end for backward compatibility)
    r_grad_rms_meh: float = float("nan")
    p_grad_rms_meh: float = float("nan")
    endpoint_a_grad_rms_meh: float = float("nan")
    endpoint_b_grad_rms_meh: float = float("nan")
    r_grad_converged: bool = False
    p_grad_converged: bool = False
    max_endpoint_grad_rms_meh: float = 1.5
    r_has_no_imag_strict: bool = False
    p_has_no_imag_strict: bool = False
    ts_nu2_positive: bool = False
    connectivity_method: str = "bidirectional_endpoint_connectivity"
    bidirectional_endpoint_connectivity_label: str = ""
    bidirectional_endpoint_connectivity_connects_r: bool = False
    bidirectional_endpoint_connectivity_connects_p: bool = False
    hessian_method_requested: str = "fd"
    hessian_method_ts: str = ""
    hessian_method_r: str = ""
    hessian_method_p: str = ""
    engine_track: str = "unknown"
    engine_name: str = ""
    engine_method: str = ""
    engine_provenance: dict[str, Any] = field(default_factory=dict)
    hessian_calls: int = 0
    hvp_calls: int = 0
    hessian_gpu_sec: float = 0.0
    hvp_gpu_sec: float = 0.0
    cache_hits: int = 0
    uncached_dft_calls: int = 0
    budget_exhausted: bool = False
    failure_reason: str | None = None
    # v4 solver & endpoint-gate provenance (defaulted at end for backward compatibility)
    endpoint_hessians_verified: bool = True
    optimizer: str = "prfo"
    init_grad_rms_meh: float = float("nan")
    min_grad_rms_meh: float = float("nan")
    rerouted_certified: bool = False
    endpoint_optimizer: str = "lbfgs"
    # PR #15 P0-3: explicit flag when curvature came only from truncated Lanczos (m < d_int)
    curvature_unconfirmed: bool = False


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
    # v4 defaulted fields (backward-compatible with v2 positional/keyword construction)
    n_atoms: int = 0
    formula: str = ""
    species_stoichiometry_key: tuple[str, int | float, int] | None = None
    is_fragment: bool = False
    parent_step_id: str | None = None
    cofragment_energy_offset_eh: float = 0.0
    n_components: int = 1
    best_conformer_idx: int = 0
    n_conformers_seen: int = 1
    conformer_energy_span_kcal: float = 0.0
    max_energy_eh: float | None = None
    b_mat_source: str = ""

    def __post_init__(self) -> None:
        z_arr = np.asarray(self.atomic_numbers, dtype=np.int32)
        if self.n_atoms <= 0:
            self.n_atoms = int(len(z_arr))
        if not self.formula and len(z_arr) > 0:
            self.formula = molecular_formula(z_arr)
        if self.species_stoichiometry_key is None:
            self.species_stoichiometry_key = make_stoichiometry_key(self.formula, self.charge, self.uhf)
        if self.max_energy_eh is None:
            self.max_energy_eh = float(self.energy_eh)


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
    # v3/v4 defaulted fields (backward-compatible)
    n_lanczos: int = 6
    use_exact_hessian: bool = False
    check_irc: bool = True
    irc_steps: int = 28
    delta_bohr: float = 2.0e-3
    irc_lbfgs_finish_steps: int = 0
    gad_finish_prfo_steps: int = 0
    prefer_negative_curvature: bool = True
    require_stationary_grad: bool = False
    stationary_grad_rms_tol: float = 2.5e-3
    stationary_grad_max_tol: float = 5.0e-3
    full_fd_hessian_max_atoms: int = 0
    hessian_mode: str = "lanczos"
    covalent_scale: float = 1.25
    zero_spin_cond: bool = False
    proposal_mode: str = "model"  # model | classical_se_gad
    expand_radical_fragments: bool = True
    min_fragment_atoms: int = 5
    ts_dedup_rmsd_ang: float = 0.15
    max_route_steps: int = 5
    max_routes: int = 50
    min_barrier_kcal: float = -5.0
    relax_max_steps: int = 40
    relax_grad_rms_tol: float = 2.0e-3
    root_relax_grad_rms_tol: float = 1.5e-3
    strict_hard_budget: bool = True
    verify_call_reserve: int | None = None
    gad_call_reserve: int | None = None


@dataclass
class CRNResult:
    root_species_key: str
    species: dict[str, SpeciesNode]
    steps: dict[str, ElementaryStep]
    multistep_routes: list[dict[str, Any]]
    status_counts: dict[str, int]
    total_oracle_calls: int
    wall_sec: float
    # v4 defaulted fields
    gad_status_counts: dict[str, int] = field(default_factory=dict)
    budget_exhausted: bool = False
    proposal_mode: str = "model"


__all__ = [
    "CRNConfig",
    "CRNElementaryStep",
    "CRNResult",
    "DFTFullCertification",
    "ElementaryStep",
    "SpeciesNode",
    "make_stoichiometry_key",
]
