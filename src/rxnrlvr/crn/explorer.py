"""Clean-room charge/spin-aware multi-step open chemical reaction network (CRN) explorer
with kinetic route priority, dissociation splitting, and independent hybrid-DFT certification.

Strictly product-free: receives ONLY the initial OOD reactant ``(Z, coords, charge, uhf)``
and autonomously expands competing multi-step reaction networks across generations.

Strictly **torch-free** at module top level so pure-QC environments (e.g. ``xtbflow-qc`` /
``rxnrlvr-gqc``) can import :class:`ElementaryStep`, :class:`SpeciesNode`, :class:`CRNConfig`,
:class:`CRNResult`, :func:`compute_eyring_branching`, :func:`export_intermediates_records`,
and run ``classical_se_gad`` mode without PyTorch installed.
"""
from __future__ import annotations

import heapq
import math
import multiprocessing as mp
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from rxnrlvr.crn.certify import (
    DFTFullCertification,
    ElementaryStep as _BaseElementaryStep,
    certify_step_full_dft,
)
from rxnrlvr.data import (
    ReactionRecord,
    count_connected_components,
    molecular_formula,
    precompute_reactant_electronic_features,
)
from rxnrlvr.geometry import (
    HARTREE_TO_KCAL_MOL,
    canonical_graph_key,
    center_coords,
    compute_kekule_be_matrix,
    covalent_adjacency,
    kabsch_rmsd,
    min_interatomic_distance,
)
from rxnrlvr.oracles import (
    MoleculeInput,
    OracleBudgetExceededError,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.qct.dynamics import relax_minimum_lbfgs
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
    budget_exhausted_result,
)

if TYPE_CHECKING:
    from rxnrlvr.models.flow import ConservedSaddleFlow

# Exact CODATA 2018 constants for harmonic Eyring electronic-barrier rate estimates.
_K_B_J_PER_K: float = 1.380649e-23
_H_PLANCK_J_S: float = 6.62607015e-34
_N_AVOGADRO: float = 6.02214076e23
_CAL_TO_J: float = 4.184
KB_OVER_H_S_PER_K: float = _K_B_J_PER_K / _H_PLANCK_J_S
R_KCAL_MOL_K: float = (_K_B_J_PER_K * _N_AVOGADRO) / (1000.0 * _CAL_TO_J)
_LN_10: float = math.log(10.0)
_EXP_UNDERFLOW_LN: float = -745.0

EYRING_RATE_MODEL: str = "eyring_electronic_barrier_no_zpe_no_entropy"


# ---------------------------------------------------------------------------
# Torch-free spawn-safe worker pool helpers (pinned single-thread OpenMP)
# ---------------------------------------------------------------------------
_CRN_WORKER_VERIFIER: MatrixFreeSaddleVerifier | None = None


def _crn_init_verify_worker(
    oracle_name: str,
    oracle_kwargs: dict[str, Any],
    verifier_kwargs: dict[str, Any],
) -> None:
    global _CRN_WORKER_VERIFIER
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    oracle = build_oracle(oracle_name, **oracle_kwargs)
    vk = dict(verifier_kwargs)
    rc_dict = vk.pop("reward_cfg", None)
    if isinstance(rc_dict, dict):
        reward_cfg = RewardConfig(**rc_dict)
    elif isinstance(rc_dict, RewardConfig):
        reward_cfg = rc_dict
    else:
        reward_cfg = RewardConfig()
    _CRN_WORKER_VERIFIER = MatrixFreeSaddleVerifier(oracle, reward_cfg=reward_cfg, **vk)


def _crn_worker_verify_single(payload: tuple[Any, ...]) -> VerificationResult:
    assert _CRN_WORKER_VERIFIER is not None
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh = payload[:8]
    seed_mode_mw = payload[8] if len(payload) > 8 else None
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    try:
        return _CRN_WORKER_VERIFIER.verify_single_ended(
            mol_ts,
            mol_r,
            b_r=b_r,
            b_pred=b_pred,
            e_r_eh=e_r_eh,
            seed_mode_mw=seed_mode_mw,
        )
    except OracleBudgetExceededError:
        return budget_exhausted_result(n_oracle_evals=0)


def _crn_worker_gad_single(payload: tuple[Any, ...]) -> tuple[np.ndarray, VerificationResult]:
    assert _CRN_WORKER_VERIFIER is not None
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh, gad_steps = payload[:9]
    seed_mode_mw = payload[9] if len(payload) > 9 else None
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    try:
        refined, ver = _CRN_WORKER_VERIFIER.search_and_verify_single_ended(
            mol_ts,
            mol_r,
            b_r=b_r,
            b_pred=b_pred,
            gad_steps=int(gad_steps),
            e_r_eh=e_r_eh,
            seed_mode_mw=seed_mode_mw,
        )
        return refined.coords_ang, ver
    except OracleBudgetExceededError:
        return np.asarray(x_ts, dtype=np.float64), budget_exhausted_result(n_oracle_evals=0)


# ---------------------------------------------------------------------------
# Dataclasses (strictly backward-compatible with v2 callers & certify.py)
# ---------------------------------------------------------------------------
@dataclass
class ElementaryStep(_BaseElementaryStep):
    """Elementary CRN step extending :class:`rxnrlvr.crn.certify.ElementaryStep` with v4 metadata.

    All v4 fields carry defaults at the end so all v2 positional/keyword constructors remain
    valid, ``isinstance(step, rxnrlvr.crn.certify.ElementaryStep)`` is ``True``, and
    ``to_json_dict()`` remains readable by both v2 and v4 ``from_json_dict()``.
    """

    # Dissociation / fragment-splitting metadata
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
        out = super().to_json_dict()
        out.update(
            {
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
        )
        return out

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


# ---------------------------------------------------------------------------
# Pure-NumPy chemistry, topology, geometry, and parity helpers
# ---------------------------------------------------------------------------
def _connected_components(adj: np.ndarray) -> list[list[int]]:
    """Return sorted atom-index lists for each connected component of a symmetric adjacency matrix."""
    a = np.asarray(adj)
    n = int(a.shape[0])
    if n == 0:
        return []
    mask = (a > 0) | (a.T > 0)
    visited = np.zeros(n, dtype=bool)
    comps: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.flatnonzero(mask[u] & ~visited)
            if nbrs.size:
                visited[nbrs] = True
                stack.extend(int(v) for v in nbrs)
        comp.sort()
        comps.append(comp)
    comps.sort(key=lambda c: (-len(c), c[0]))
    return comps


def assign_fragment_charges_and_spins(
    atomic_numbers: np.ndarray,
    components: Sequence[Sequence[int]],
    *,
    parent_charge: float,
    parent_uhf: int,
) -> tuple[str, list[float], list[int]]:
    """Assign ``(charge, uhf)`` to dissociation fragments via exact odd-electron parity.

    For a neutral doublet parent (``charge == 0`` and ``uhf == 1``), computes
    ``odd_i = sum(Z_frag_i) % 2`` (exact total-electron parity of each neutral fragment).
    When **exactly one** fragment has ``odd_i == 1``, assigns ``(0.0, 1)`` to that radical
    fragment and ``(0.0, 0)`` to every even-electron co-fragment, returning
    ``status="exact_parity"``.

    In all other cases (``charge != 0``, ``uhf != 1``, or ``sum(odd_i) != 1``), refuses to
    guess: returns ``("ambiguous", [], [])`` so callers keep the composite supermolecule
    unsplit for downstream expansion.
    """
    if len(components) < 2:
        return "unimolecular", [float(parent_charge)], [int(parent_uhf)]
    z_arr = np.asarray(atomic_numbers, dtype=np.int32)
    q_f = float(parent_charge)
    u_i = int(parent_uhf)
    if abs(q_f) <= 1.0e-6 and u_i == 1:
        odd_flags = [int(np.sum(z_arr[np.asarray(comp, dtype=np.int64)])) % 2 for comp in components]
        if sum(odd_flags) == 1:
            charges = [0.0 for _ in components]
            uhfs = [1 if odd == 1 else 0 for odd in odd_flags]
            return "exact_parity", charges, uhfs
    return "ambiguous", [], []


def _heavy_atom_ts_rmsd(
    atomic_numbers: np.ndarray,
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> float:
    """Proper-rotation Kabsch RMSD (Å) over heavy atoms (or all atoms if ``< 3`` heavy atoms)."""
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        return float("inf")
    n = int(a.shape[0])
    if n == 0:
        return float("inf")
    if (not bool(np.all(np.isfinite(a)))) or (not bool(np.all(np.isfinite(b)))):
        return float("inf")
    z = np.asarray(atomic_numbers, dtype=np.int32).ravel()
    if len(z) != n:
        return float("inf")
    heavy = z > 1
    if int(np.sum(heavy)) >= 3:
        return float(kabsch_rmsd(a[heavy], b[heavy]))
    return float(kabsch_rmsd(a, b))


def _bond_change_element_signature(
    atomic_numbers: np.ndarray,
    adj_r: np.ndarray,
    adj_p: np.ndarray,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Return sorted ``(broken_pairs, formed_pairs)`` keyed by sorted element numbers."""
    z = np.asarray(atomic_numbers, dtype=np.int32)
    ar = np.asarray(adj_r, dtype=bool)
    ap = np.asarray(adj_p, dtype=bool)
    broken: list[tuple[int, int]] = []
    formed: list[tuple[int, int]] = []
    n = int(len(z))
    for i in range(n):
        for j in range(i + 1, n):
            if ar[i, j] and not ap[i, j]:
                broken.append((int(min(z[i], z[j])), int(max(z[i], z[j]))))
            elif (not ar[i, j]) and ap[i, j]:
                formed.append((int(min(z[i], z[j])), int(max(z[i], z[j]))))
    broken.sort()
    formed.sort()
    return tuple(broken), tuple(formed)


def _same_step_stoichiometry(step_a: _BaseElementaryStep, step_b: _BaseElementaryStep) -> bool:
    if len(step_a.atomic_numbers) != len(step_b.atomic_numbers):
        return False
    if abs(float(step_a.charge) - float(step_b.charge)) > 1.0e-6:
        return False
    if int(step_a.uhf) != int(step_b.uhf):
        return False
    return bool(
        np.array_equal(
            np.asarray(step_a.atomic_numbers, dtype=np.int32),
            np.asarray(step_b.atomic_numbers, dtype=np.int32),
        )
    )


def _update_species_conformer(
    node: SpeciesNode,
    coords_ang: np.ndarray,
    energy_eh: float,
    *,
    b_mat: np.ndarray | None = None,
    b_mat_source: str = "",
) -> bool:
    """Record a new conformer observation and keep the lowest-energy geometry per topology."""
    e_new = float(energy_eh)
    if not math.isfinite(e_new):
        return False
    conf_idx = int(node.n_conformers_seen)
    node.n_conformers_seen = conf_idx + 1
    prev_max = float(node.energy_eh if node.max_energy_eh is None else node.max_energy_eh)
    if e_new > prev_max:
        node.max_energy_eh = e_new
    else:
        node.max_energy_eh = prev_max
    improved = False
    if e_new < float(node.energy_eh) - 1.0e-6:
        node.energy_eh = e_new
        node.coords_ang = np.asarray(coords_ang, dtype=np.float64).copy()
        node.best_conformer_idx = conf_idx
        if b_mat is not None:
            node.b_mat = np.asarray(b_mat, dtype=np.float32).copy()
            if b_mat_source:
                node.b_mat_source = str(b_mat_source)
        improved = True
    node.conformer_energy_span_kcal = float(
        max(0.0, (float(node.max_energy_eh) - float(node.energy_eh)) * HARTREE_TO_KCAL_MOL)
    )
    return improved


def classical_se_gad_seeds(
    atomic_numbers: np.ndarray,
    r_coords_ang: np.ndarray,
    n_trials: int,
    seed: int,
    *,
    covalent_scale: float = 1.25,
) -> list[np.ndarray]:
    """Product-free classical single-ended reactant perturbations (bond-stretch + random kick)."""
    rng = np.random.default_rng(int(seed))
    z = np.asarray(atomic_numbers, dtype=np.int32)
    r_coords = np.asarray(r_coords_ang, dtype=np.float64)
    n = int(len(z))
    adj = covalent_adjacency(z, r_coords, scale=covalent_scale)
    bonds = [(int(i), int(j)) for i in range(n) for j in range(i + 1, n) if bool(adj[i, j])]
    out: list[np.ndarray] = []
    for _ in range(int(n_trials)):
        disp = np.zeros_like(r_coords, dtype=np.float64)
        if bonds and rng.random() < 0.7:
            i, j = bonds[int(rng.integers(0, len(bonds)))]
            vec = r_coords[i] - r_coords[j]
            vn = float(np.linalg.norm(vec))
            if vn > 1.0e-6:
                u = vec / vn
                disp[i] += 0.35 * u
                disp[j] -= 0.35 * u
        disp += rng.normal(0.0, 0.14, size=r_coords.shape)
        if n > 0:
            disp -= disp.mean(axis=0, keepdims=True)
        cand = r_coords + disp
        if n >= 2 and min_interatomic_distance(cand) < 0.65:
            cand = r_coords + 0.5 * disp
        out.append(cand)
    return out


def _model_predicts_mode(model: Any) -> bool:
    """Safely detect whether ``model`` enables the unstable tangent ``[v-]`` head.

    Note: :class:`ConservedSaddleFlow` defines a ``predict_mode(...)`` method in addition to
    ``config.predict_mode: bool``, so inspecting ``getattr(model, "predict_mode", False)`` alone
    would treat the bound method as truthy even when ``config.predict_mode`` is ``False``.
    """
    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "predict_mode"):
        return bool(cfg_obj.predict_mode)
    attr = getattr(model, "predict_mode", False)
    return bool(attr) if not callable(attr) else False


def _relax_with_budget(
    oracle: QuantumOracle,
    mol: MoleculeInput,
    *,
    remaining_calls: int,
    max_steps: int,
    grad_rms_tol: float,
    strict_hard_budget: bool,
) -> tuple[MoleculeInput, float, float, int, bool]:
    """Run ``relax_minimum_lbfgs`` strictly within ``remaining_calls`` (1 + 4 * steps upper bound).

    Returns ``(mol_opt, energy_eh, grad_rms, calls_used, ran_full_or_sp)``.
    """
    rem = int(remaining_calls)
    if strict_hard_budget and rem < 1:
        return mol, float("nan"), float("inf"), 0, False
    if mol.n_atoms <= 1:
        try:
            e0, _f0, ok0, _s2 = oracle.evaluate_one(mol, want_forces=False)
        except OracleBudgetExceededError:
            return mol, float("nan"), float("inf"), 0, False
        if not ok0 or not math.isfinite(float(e0)):
            return mol, float("nan"), float("inf"), 1, True
        return mol, float(e0), 0.0, 1, True
    if strict_hard_budget:
        eff_steps = min(int(max_steps), max(0, (rem - 1) // 4))
    else:
        eff_steps = int(max_steps)
    try:
        mol_opt, e_opt, g_opt, calls = relax_minimum_lbfgs(
            oracle, mol, max_steps=eff_steps, grad_rms_tol=grad_rms_tol
        )
    except OracleBudgetExceededError:
        return mol, float("nan"), float("inf"), 0, False
    return mol_opt, float(e_opt), float(g_opt), int(calls), True


def _link_reverse_edge(
    new_step: ElementaryStep,
    steps: dict[str, ElementaryStep],
    *,
    ts_rmsd_tol: float,
    covalent_scale: float,
) -> None:
    """Link ``new_step`` (``B -> A``) to matching existing ``A -> B`` step of same stoichiometry."""
    # Clear any stale back-pointer if replacing an existing step_id
    old_rev_id = new_step.reverse_step_id
    if old_rev_id is not None and old_rev_id in steps:
        old_rev = steps[old_rev_id]
        if old_rev.reverse_step_id == new_step.step_id:
            old_rev.reverse_step_id = None
            old_rev.barrier_consistency_kcal = None
            old_rev.rxn_energy_consistency_kcal = None
    new_step.reverse_step_id = None
    new_step.barrier_consistency_kcal = None
    new_step.rxn_energy_consistency_kcal = None

    z_new = np.asarray(new_step.atomic_numbers, dtype=np.int32)
    adj_r_new = covalent_adjacency(z_new, new_step.r_coords_ang, scale=covalent_scale)
    adj_p_new = covalent_adjacency(z_new, new_step.p_coords_ang, scale=covalent_scale)
    sig_new = _bond_change_element_signature(z_new, adj_r_new, adj_p_new)

    best_cand: ElementaryStep | None = None
    best_rmsd = float("inf")
    for cand in steps.values():
        if cand.step_id == new_step.step_id:
            continue
        if cand.source_key != new_step.target_key or cand.target_key != new_step.source_key:
            continue
        if not _same_step_stoichiometry(new_step, cand):
            continue
        adj_r_c = covalent_adjacency(cand.atomic_numbers, cand.r_coords_ang, scale=covalent_scale)
        adj_p_c = covalent_adjacency(cand.atomic_numbers, cand.p_coords_ang, scale=covalent_scale)
        c_broken, c_formed = _bond_change_element_signature(cand.atomic_numbers, adj_r_c, adj_p_c)
        if sig_new != (c_formed, c_broken):
            continue
        rmsd = _heavy_atom_ts_rmsd(z_new, cand.ts_coords_ang, new_step.ts_coords_ang)
        if rmsd > float(ts_rmsd_tol):
            continue
        # If cand is already linked to a strictly closer step, skip it.
        if cand.reverse_step_id is not None and cand.reverse_step_id != new_step.step_id:
            prev_partner = steps.get(cand.reverse_step_id)
            if prev_partner is not None:
                prev_rmsd = _heavy_atom_ts_rmsd(z_new, cand.ts_coords_ang, prev_partner.ts_coords_ang)
                if prev_rmsd <= rmsd + 1.0e-9:
                    continue
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_cand = cand

    if best_cand is None:
        return

    if best_cand.reverse_step_id is not None and best_cand.reverse_step_id != new_step.step_id:
        displaced = steps.get(best_cand.reverse_step_id)
        if displaced is not None and displaced.reverse_step_id == best_cand.step_id:
            displaced.reverse_step_id = None
            displaced.barrier_consistency_kcal = None
            displaced.rxn_energy_consistency_kcal = None

    # Barrier consistency referenced to species B: |(E_ts_ab - E_b) - (E_ts_ba - E_b)|
    e_b = float(new_step.r_energy_eh)
    bar_cons = abs((float(best_cand.ts_energy_eh) - e_b) - (float(new_step.ts_energy_eh) - e_b)) * HARTREE_TO_KCAL_MOL
    de_ab = (float(best_cand.p_energy_eh) - float(best_cand.r_energy_eh)) * HARTREE_TO_KCAL_MOL
    de_ba = (float(new_step.p_energy_eh) - float(new_step.r_energy_eh)) * HARTREE_TO_KCAL_MOL
    rxn_cons = abs(de_ab + de_ba)

    new_step.reverse_step_id = best_cand.step_id
    best_cand.reverse_step_id = new_step.step_id
    new_step.barrier_consistency_kcal = float(bar_cons) if math.isfinite(bar_cons) else None
    best_cand.barrier_consistency_kcal = new_step.barrier_consistency_kcal
    new_step.rxn_energy_consistency_kcal = float(rxn_cons) if math.isfinite(rxn_cons) else None
    best_cand.rxn_energy_consistency_kcal = new_step.rxn_energy_consistency_kcal


# ---------------------------------------------------------------------------
# OpenCRNExplorer
# ---------------------------------------------------------------------------
class OpenCRNExplorer:
    """Product-free multi-generation open CRN explorer with kinetic route priority."""

    def __init__(
        self,
        model: ConservedSaddleFlow | Any | None,
        oracle: QuantumOracle,
        *,
        cfg: CRNConfig | None = None,
        device: Any = "cuda:0",
        verifier_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or CRNConfig()
        prop_mode = str(self.cfg.proposal_mode).lower().strip()
        if prop_mode not in ("model", "classical_se_gad"):
            raise ValueError(
                f"Unknown proposal_mode {self.cfg.proposal_mode!r}; expected 'model' or 'classical_se_gad'."
            )
        if model is None:
            if prop_mode != "classical_se_gad":
                raise ValueError(
                    "OpenCRNExplorer requires a single_ended model unless proposal_mode='classical_se_gad'."
                )
        else:
            if getattr(getattr(model, "config", None), "mode", None) != "single_ended":
                raise ValueError("OpenCRNExplorer requires a single_ended model (strictly product-free).")
        self.model = model
        self.oracle = oracle
        if model is not None and prop_mode == "model":
            try:
                import torch

                self.device: Any = torch.device(device)
            except ImportError:
                self.device = device
        else:
            self.device = device

        vk: dict[str, Any] = {
            "reward_cfg": RewardConfig(both_r_penalty=0.35),
            "n_lanczos": self.cfg.n_lanczos,
            "use_exact_hessian": self.cfg.use_exact_hessian,
            "check_irc": self.cfg.check_irc,
            "irc_steps": self.cfg.irc_steps,
            "delta_bohr": self.cfg.delta_bohr,
            "full_fd_hessian_max_atoms": self.cfg.full_fd_hessian_max_atoms,
            "hessian_mode": self.cfg.hessian_mode,
            "irc_lbfgs_finish_steps": self.cfg.irc_lbfgs_finish_steps,
            "gad_finish_prfo_steps": self.cfg.gad_finish_prfo_steps,
            "prefer_negative_curvature": self.cfg.prefer_negative_curvature,
            "require_stationary_grad": self.cfg.require_stationary_grad,
            "stationary_grad_rms_tol": self.cfg.stationary_grad_rms_tol,
            "stationary_grad_max_tol": self.cfg.stationary_grad_max_tol,
        }
        if verifier_kwargs:
            vk.update(verifier_kwargs)
        if isinstance(vk.get("reward_cfg"), dict):
            vk["reward_cfg"] = RewardConfig(**vk["reward_cfg"])
        self.verifier = MatrixFreeSaddleVerifier(oracle, **vk)

    def explore(
        self,
        atomic_numbers: np.ndarray,
        r0_coords_ang: np.ndarray,
        *,
        charge: float,
        uhf: int,
        root_name: str = "R0",
        smiles: str | None = None,
        inchi: str | None = None,
        zero_spin_cond: bool | None = None,
    ) -> CRNResult:
        t0 = time.monotonic()
        cfg = self.cfg
        prop_mode = str(cfg.proposal_mode).lower().strip()
        eff_zero_spin = cfg.zero_spin_cond if zero_spin_cond is None else bool(zero_spin_cond)
        max_calls = max(0, int(cfg.max_oracle_calls))
        strict_budget = bool(cfg.strict_hard_budget)
        cov_scale = float(cfg.covalent_scale)

        z0 = np.asarray(atomic_numbers, dtype=np.int32).ravel()
        r0_in = np.asarray(r0_coords_ang, dtype=np.float64).reshape(len(z0), 3)
        q0 = float(charge)
        u0 = int(uhf)
        total_calls = 0
        budget_hit = False

        status_counts: dict[str, int] = {
            "clash": 0,
            "scf_fail": 0,
            "non_index1": 0,
            "index1_both_R": 0,
            "index1_no_R": 0,
            "verified_one_R": 0,
            "budget_exhausted": 0,
        }
        gad_status_counts: dict[str, int] = {}

        # Relax initial OOD reactant on online PES (strictly respecting max_oracle_calls)
        mol_r0_opt, e_r0, _g_r0, c_rel, ran_r0 = _relax_with_budget(
            self.oracle,
            MoleculeInput(z0, r0_in, charge=q0, uhf=u0),
            remaining_calls=max(0, max_calls - total_calls),
            max_steps=cfg.relax_max_steps,
            grad_rms_tol=cfg.root_relax_grad_rms_tol,
            strict_hard_budget=strict_budget,
        )
        total_calls += c_rel
        if not ran_r0:
            budget_hit = True
            status_counts["budget_exhausted"] += 1

        adj0 = covalent_adjacency(z0, mol_r0_opt.coords_ang, scale=cov_scale)
        root_key, root_disp = canonical_graph_key(z0, adj0, charge=q0, uhf=u0)
        b0, b0_src = compute_kekule_be_matrix(
            z0,
            coords_ang=mol_r0_opt.coords_ang,
            adj=adj0,
            charge=q0,
            uhf=u0,
            smiles=smiles,
            inchi=inchi,
            covalent_scale=cov_scale,
        )
        e_r0_base = float(e_r0)
        n_comp0 = count_connected_components(adj0) if len(z0) > 0 else 0

        species: dict[str, SpeciesNode] = {
            root_key: SpeciesNode(
                species_key=root_key,
                display_label=f"{root_name} ({root_disp})",
                atomic_numbers=z0.copy(),
                coords_ang=mol_r0_opt.coords_ang.copy(),
                b_mat=b0.astype(np.float32),
                charge=q0,
                uhf=u0,
                energy_eh=e_r0_base,
                generation=0,
                min_path_barrier_kcal=0.0,
                n_atoms=int(len(z0)),
                is_fragment=False,
                parent_step_id=None,
                cofragment_energy_offset_eh=0.0,
                n_components=max(1, int(n_comp0)),
                b_mat_source=b0_src,
            )
        }
        steps: dict[str, ElementaryStep] = {}

        if (not math.isfinite(e_r0_base)) or (strict_budget and total_calls >= max_calls):
            if strict_budget and total_calls >= max_calls and max_calls > 0:
                budget_hit = True
            return CRNResult(
                root_species_key=root_key,
                species=species,
                steps=steps,
                multistep_routes=[],
                status_counts=status_counts,
                total_oracle_calls=total_calls,
                wall_sec=round(time.monotonic() - t0, 2),
                gad_status_counts=gad_status_counts,
                budget_exhausted=budget_hit,
                proposal_mode=prop_mode,
            )

        # Kinetic priority queue: (generation, root_rel_max_barrier_kcal, species_key)
        # ``best_seen`` tracks the lowest queued root-relative barrier for expandable entries
        # (next_gen < max_generations) to support lazy-deletion decrease-key without ever
        # dropping an expandable gen-k entry due to a non-expandable gen-max_generations entry.
        pq: list[tuple[int, float, str]] = [(0, 0.0, root_key)]
        best_seen: dict[str, float] = {root_key: 0.0}
        expanded_count = 0

        def _enqueue_species(sp_k: str, next_gen: int, path_bar: float) -> None:
            sp_node = species[sp_k]
            if path_bar < sp_node.min_path_barrier_kcal - 1.0e-9:
                sp_node.min_path_barrier_kcal = float(path_bar)
            if sp_node.expanded or next_gen >= cfg.max_generations:
                return
            if path_bar < best_seen.get(sp_k, float("inf")) - 1.0e-9:
                best_seen[sp_k] = float(path_bar)
                heapq.heappush(pq, (int(next_gen), float(path_bar), sp_k))

        def _next_step_id(src_k: str, tgt_k: str) -> str:
            prefix = f"{src_k[:8]}_to_{tgt_k[:8]}_ts"
            idx = 0
            while f"{prefix}{idx}" in steps:
                idx += 1
            return f"{prefix}{idx}"

        observed_max_verify = 0
        observed_max_gad = 0

        def _verify_reserve_for(n_atoms: int, *, need_r_sp: bool = False) -> int:
            if cfg.verify_call_reserve is not None:
                base = max(1, int(cfg.verify_call_reserve))
            else:
                sp_calls = 2 if need_r_sp else 1
                use_full = bool(
                    self.verifier.use_exact_hessian
                    or getattr(self.verifier, "hessian_mode", "lanczos") == "full_fd"
                    or (
                        int(getattr(self.verifier, "full_fd_hessian_max_atoms", 0)) > 0
                        and int(n_atoms) <= int(getattr(self.verifier, "full_fd_hessian_max_atoms", 0))
                    )
                )
                hess_calls = (6 * int(n_atoms)) if use_full else (2 * max(int(self.verifier.n_lanczos), 0))
                if self.verifier.check_irc:
                    irc_lb = max(int(getattr(self.verifier, "irc_lbfgs_finish_steps", 0)), 0)
                    irc_lb_max = (1 + 4 * irc_lb) if irc_lb > 0 else 0
                    irc_calls = 2 * (max(int(self.verifier.irc_steps), 0) + irc_lb_max)
                else:
                    irc_calls = 0
                base = max(1, sp_calls + hess_calls + irc_calls)
            return max(base, observed_max_verify)

        def _gad_reserve_for(n_atoms: int, gad_steps_item: int, *, need_r_sp: bool = False) -> int:
            if cfg.gad_call_reserve is not None:
                base = max(1, int(cfg.gad_call_reserve))
            else:
                v_base = _verify_reserve_for(n_atoms, need_r_sp=need_r_sp)
                gad_calls = 3 * max(int(gad_steps_item), 0)
                prfo_steps = max(int(getattr(self.verifier, "gad_finish_prfo_steps", 0)), 0)
                if prfo_steps > 0:
                    prfo_calls = 1 + 6 * int(n_atoms) * (2 + prfo_steps // 20) + 4 * prfo_steps
                else:
                    prfo_calls = 0
                base = max(1, gad_calls + prfo_calls + v_base)
            return max(base, observed_max_gad)

        v_kwargs = {
            "reward_cfg": asdict(self.verifier.cfg),
            "n_lanczos": self.verifier.n_lanczos,
            "use_exact_hessian": self.verifier.use_exact_hessian,
            "check_irc": self.verifier.check_irc,
            "irc_steps": self.verifier.irc_steps,
            "delta_bohr": self.verifier.delta_bohr,
            "full_fd_hessian_max_atoms": int(getattr(self.verifier, "full_fd_hessian_max_atoms", 0)),
            "hessian_mode": str(getattr(self.verifier, "hessian_mode", "lanczos")),
            "irc_lbfgs_finish_steps": int(getattr(self.verifier, "irc_lbfgs_finish_steps", 0)),
            "gad_finish_prfo_steps": int(getattr(self.verifier, "gad_finish_prfo_steps", 0)),
            "prefer_negative_curvature": bool(getattr(self.verifier, "prefer_negative_curvature", True)),
            "require_stationary_grad": bool(getattr(self.verifier, "require_stationary_grad", False)),
            "stationary_grad_rms_tol": float(getattr(self.verifier, "stationary_grad_rms_tol", 2.5e-3)),
            "stationary_grad_max_tol": float(getattr(self.verifier, "stationary_grad_max_tol", 5.0e-3)),
        }
        executor: ProcessPoolExecutor | None = None
        if cfg.n_workers > 1:
            ctx = mp.get_context("spawn")
            executor = ProcessPoolExecutor(
                max_workers=cfg.n_workers,
                mp_context=ctx,
                initializer=_crn_init_verify_worker,
                initargs=(cfg.oracle_worker_name, dict(cfg.oracle_worker_kwargs), v_kwargs),
            )

        def _dispatch_verify(payloads: list[tuple[Any, ...]]) -> list[VerificationResult]:
            nonlocal total_calls, observed_max_verify, budget_hit
            n_items = len(payloads)
            if n_items == 0:
                return []
            if executor is None:
                outs: list[VerificationResult] = []
                for p in payloads:
                    res_i = _verify_reserve_for(len(p[0]), need_r_sp=(p[7] is None))
                    if strict_budget and total_calls + res_i > max_calls:
                        budget_hit = True
                        outs.append(budget_exhausted_result(n_oracle_evals=0))
                        continue
                    seed_mw = p[8] if len(p) > 8 else None
                    try:
                        if seed_mw is not None:
                            vr = self.verifier.verify_single_ended(
                                MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                                MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                                b_r=p[5],
                                b_pred=p[6],
                                e_r_eh=p[7],
                                seed_mode_mw=seed_mw,
                            )
                        else:
                            vr = self.verifier.verify_single_ended(
                                MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                                MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                                b_r=p[5],
                                b_pred=p[6],
                                e_r_eh=p[7],
                            )
                    except OracleBudgetExceededError:
                        budget_hit = True
                        vr = budget_exhausted_result(n_oracle_evals=0)
                    total_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                    outs.append(vr)
                return outs

            if not strict_budget:
                outs = list(executor.map(_crn_worker_verify_single, payloads))
                for vr in outs:
                    total_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                return outs

            # Dynamic reservation-bounded parallel submission (never overshoots max_oracle_calls)
            results: list[VerificationResult | None] = [None] * n_items
            in_flight: dict[Future[VerificationResult], tuple[int, int]] = {}
            reserved = 0
            next_idx = 0
            while next_idx < n_items or in_flight:
                while next_idx < n_items and len(in_flight) < cfg.n_workers:
                    p = payloads[next_idx]
                    res_i = _verify_reserve_for(len(p[0]), need_r_sp=(p[7] is None))
                    if total_calls + reserved + res_i > max_calls:
                        break
                    fut = executor.submit(_crn_worker_verify_single, p)
                    in_flight[fut] = (next_idx, res_i)
                    reserved += res_i
                    next_idx += 1
                if not in_flight:
                    budget_hit = True
                    while next_idx < n_items:
                        results[next_idx] = budget_exhausted_result(n_oracle_evals=0)
                        next_idx += 1
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    idx, res_i = in_flight.pop(fut)
                    reserved -= res_i
                    vr = fut.result()
                    if vr.status == "budget_exhausted":
                        budget_hit = True
                    total_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                    results[idx] = vr
            return [r if r is not None else budget_exhausted_result(n_oracle_evals=0) for r in results]

        def _dispatch_gad(payloads: list[tuple[Any, ...]]) -> list[tuple[np.ndarray, VerificationResult]]:
            nonlocal total_calls, observed_max_gad, budget_hit
            n_items = len(payloads)
            if n_items == 0:
                return []
            if executor is None:
                outs: list[tuple[np.ndarray, VerificationResult]] = []
                for p in payloads:
                    res_i = _gad_reserve_for(len(p[0]), int(p[8]), need_r_sp=(p[7] is None))
                    if strict_budget and total_calls + res_i > max_calls:
                        budget_hit = True
                        outs.append((np.asarray(p[1], dtype=np.float64), budget_exhausted_result(n_oracle_evals=0)))
                        continue
                    seed_mw = p[9] if len(p) > 9 else None
                    try:
                        if seed_mw is not None:
                            rm, vrg = self.verifier.search_and_verify_single_ended(
                                MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                                MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                                b_r=p[5],
                                b_pred=p[6],
                                gad_steps=int(p[8]),
                                e_r_eh=p[7],
                                seed_mode_mw=seed_mw,
                            )
                        else:
                            rm, vrg = self.verifier.search_and_verify_single_ended(
                                MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                                MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                                b_r=p[5],
                                b_pred=p[6],
                                gad_steps=int(p[8]),
                                e_r_eh=p[7],
                            )
                        x_ref = rm.coords_ang
                    except OracleBudgetExceededError:
                        budget_hit = True
                        x_ref = np.asarray(p[1], dtype=np.float64)
                        vrg = budget_exhausted_result(n_oracle_evals=0)
                    total_calls += int(vrg.n_oracle_evals)
                    if vrg.n_oracle_evals > 0:
                        observed_max_gad = max(observed_max_gad, int(vrg.n_oracle_evals))
                    outs.append((x_ref, vrg))
                return outs

            if not strict_budget:
                outs = list(executor.map(_crn_worker_gad_single, payloads))
                for _xr, vrg in outs:
                    total_calls += int(vrg.n_oracle_evals)
                    if vrg.n_oracle_evals > 0:
                        observed_max_gad = max(observed_max_gad, int(vrg.n_oracle_evals))
                return outs

            results: list[tuple[np.ndarray, VerificationResult] | None] = [None] * n_items
            in_flight: dict[Future[tuple[np.ndarray, VerificationResult]], tuple[int, int]] = {}
            reserved = 0
            next_idx = 0
            while next_idx < n_items or in_flight:
                while next_idx < n_items and len(in_flight) < cfg.n_workers:
                    p = payloads[next_idx]
                    res_i = _gad_reserve_for(len(p[0]), int(p[8]), need_r_sp=(p[7] is None))
                    if total_calls + reserved + res_i > max_calls:
                        break
                    fut = executor.submit(_crn_worker_gad_single, p)
                    in_flight[fut] = (next_idx, res_i)
                    reserved += res_i
                    next_idx += 1
                if not in_flight:
                    budget_hit = True
                    while next_idx < n_items:
                        results[next_idx] = (
                            np.asarray(payloads[next_idx][1], dtype=np.float64),
                            budget_exhausted_result(n_oracle_evals=0),
                        )
                        next_idx += 1
                    break
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    idx, res_i = in_flight.pop(fut)
                    reserved -= res_i
                    x_ref, vrg = fut.result()
                    if vrg.status == "budget_exhausted":
                        budget_hit = True
                    total_calls += int(vrg.n_oracle_evals)
                    if vrg.n_oracle_evals > 0:
                        observed_max_gad = max(observed_max_gad, int(vrg.n_oracle_evals))
                    results[idx] = (x_ref, vrg)
            return [
                r
                if r is not None
                else (np.asarray(payloads[i][1], dtype=np.float64), budget_exhausted_result(n_oracle_evals=0))
                for i, r in enumerate(results)
            ]

        # Lazy torch setup only when running generative model proposals
        torch_mod: Any = None
        collate_fn: Any = None
        extract_xb_fn: Any = None
        extract_m_fn: Any = None
        mask_spin_fn: Any = None
        gen: Any = None
        if prop_mode == "model":
            import torch as _torch

            from rxnrlvr.models.flow import (
                collate_records as _collate_records,
                extract_coords_and_be as _extract_coords_and_be,
                extract_modes as _extract_modes,
            )
            from rxnrlvr.rlvr.trainer import mask_batch_zero_spin_cond as _mask_batch_zero_spin_cond

            torch_mod = _torch
            collate_fn = _collate_records
            extract_xb_fn = _extract_coords_and_be
            extract_m_fn = _extract_modes
            mask_spin_fn = _mask_batch_zero_spin_cond
            gen = torch_mod.Generator(device=self.device)
            gen.manual_seed(cfg.seed)

        try:
            if prop_mode == "model" and self.model is not None and hasattr(self.model, "eval"):
                self.model.eval()

            while pq and expanded_count < cfg.max_species_to_expand and (
                (not strict_budget) or total_calls < max_calls
            ):
                cur_gen, cur_bar, sp_key = heapq.heappop(pq)
                if cur_bar > best_seen.get(sp_key, float("inf")) + 1.0e-9:
                    continue
                node = species[sp_key]
                if node.expanded or cur_gen >= cfg.max_generations:
                    continue
                z_cur = np.asarray(node.atomic_numbers, dtype=np.int32).copy()
                if len(z_cur) < 2:
                    node.expanded = True
                    continue

                # Snapshot source state so conformer updates mid-loop cannot drift barriers
                src_coords = node.coords_ang.copy()
                src_energy_eh = float(node.energy_eh)
                src_b_mat = node.b_mat.copy()
                src_charge = float(node.charge)
                src_uhf = int(node.uhf)
                src_offset_eh = float(node.cofragment_energy_offset_eh) if cfg.expand_radical_fragments else 0.0

                if not math.isfinite(src_energy_eh):
                    node.expanded = True
                    continue

                if prop_mode == "model":
                    # Reserve 1 call for live reactant electronic feature computation
                    if strict_budget and total_calls + 1 > max_calls:
                        budget_hit = True
                        status_counts["budget_exhausted"] += 1
                        break
                    # Check that at least 1 candidate can be verified before spending the feature call
                    min_cand_res = _verify_reserve_for(len(z_cur), need_r_sp=False)
                    if strict_budget and total_calls + 1 + min_cand_res > max_calls:
                        budget_hit = True
                        status_counts["budget_exhausted"] += max(1, int(cfg.samples_per_species))
                        continue

                node.expanded = True
                expanded_count += 1

                xs: list[np.ndarray]
                bs: list[np.ndarray]
                us: list[np.ndarray | None]
                candidates_verified: list[tuple[np.ndarray, VerificationResult]] = []

                if prop_mode == "model":
                    assert self.model is not None
                    rec = ReactionRecord(
                        reaction_id=f"crn_g{cur_gen}_{sp_key[:10]}",
                        dataset="open_crn",
                        atomic_numbers=z_cur.copy(),
                        r_coords_ang=src_coords.copy(),
                        p_coords_ang=None,
                        ts_coords_ang=None,
                        b_r=src_b_mat.copy(),
                        b_p=None,
                        charge=src_charge,
                        uhf=src_uhf,
                        r_energy_eh=src_energy_eh,
                        metadata={"b_r_source": node.b_mat_source or "precomputed_exact"},
                    )
                    try:
                        precompute_reactant_electronic_features([rec], self.oracle, include_product=False)
                        total_calls += 1
                    except OracleBudgetExceededError:
                        budget_hit = True
                        status_counts["budget_exhausted"] += 1
                        break
                    se_rec = rec.strip_targets_for_single_ended(
                        allow_quarantined=False, require_unimolecular=False, covalent_scale=cov_scale
                    )

                    has_mode = _model_predicts_mode(self.model) and callable(
                        getattr(self.model, "sample_ode_with_mode", None)
                    )
                    is_factorized = bool(getattr(getattr(self.model, "config", None), "factorized_event", False))
                    with torch_mod.no_grad():
                        b1 = collate_fn([se_rec], device=self.device, mode="single_ended", include_targets=False)
                        bk = b1.repeat_interleave(cfg.samples_per_species)
                        model_bk = mask_spin_fn(bk) if eff_zero_spin else bk
                        if is_factorized and callable(getattr(self.model, "sample_event_policy", None)):
                            ev_roll = self.model.sample_event_policy(model_bk, generator=gen)
                            xg, bg, ug = self.model.sample_ode_with_mode(
                                model_bk,
                                n_steps=cfg.ode_steps,
                                deterministic_prior=False,
                                cond_delta_b=ev_roll.delta_b,
                                generator=gen,
                            )
                        elif has_mode:
                            xg, bg, ug = self.model.sample_ode_with_mode(
                                model_bk,
                                n_steps=cfg.ode_steps,
                                deterministic_prior=False,
                                generator=gen,
                            )
                        else:
                            xg, bg = self.model.sample_ode(
                                model_bk,
                                n_steps=cfg.ode_steps,
                                deterministic_prior=False,
                                generator=gen,
                            )
                            ug = None
                        xs, bs = extract_xb_fn(xg, bg, bk.mask)
                        us = extract_m_fn(ug, bk.mask)

                    payloads = [
                        (z_cur, xc, src_coords, src_charge, src_uhf, src_b_mat, bc, src_energy_eh, uc)
                        for xc, bc, uc in zip(xs, bs, us, strict=True)
                    ]
                    raw_vers = _dispatch_verify(payloads)
                    for i, vr in enumerate(raw_vers):
                        status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
                        if (
                            vr.status == "verified_one_R"
                            and vr.converged
                            and vr.is_index1_saddle
                            and vr.channel_key is not None
                            and vr.x_p_irc_ang is not None
                        ):
                            candidates_verified.append((xs[i], vr))

                    # Decoupled BE-GAD / mode-seeded GAD on top-scoring non-clash candidates
                    if cfg.gad_top_k > 0 and cfg.gad_steps > 0 and (
                        (not strict_budget) or total_calls < max_calls
                    ):
                        order = sorted(
                            [
                                i
                                for i, vr in enumerate(raw_vers)
                                if vr.status not in ("clash", "budget_exhausted")
                            ],
                            key=lambda i: -float(raw_vers[i].reward),
                        )[: cfg.gad_top_k]
                        gad_payloads = [
                            (
                                z_cur,
                                xs[i],
                                src_coords,
                                src_charge,
                                src_uhf,
                                src_b_mat,
                                bs[i],
                                src_energy_eh,
                                cfg.gad_steps,
                                us[i],
                            )
                            for i in order
                        ]
                        gad_outs = _dispatch_gad(gad_payloads)
                        for x_ref, vr_g in gad_outs:
                            gad_status_counts[vr_g.status] = gad_status_counts.get(vr_g.status, 0) + 1
                            if vr_g.status == "budget_exhausted":
                                status_counts["budget_exhausted"] = status_counts.get("budget_exhausted", 0) + 1
                            elif (
                                vr_g.status == "verified_one_R"
                                and vr_g.converged
                                and vr_g.is_index1_saddle
                                and vr_g.channel_key is not None
                                and vr_g.x_p_irc_ang is not None
                            ):
                                candidates_verified.append((x_ref, vr_g))
                else:
                    # Strictly product-free classical SE-GAD baseline (torch-free)
                    xs = classical_se_gad_seeds(
                        z_cur,
                        src_coords,
                        cfg.samples_per_species,
                        seed=cfg.seed + 1009 * expanded_count,
                        covalent_scale=cov_scale,
                    )
                    bs = [src_b_mat.copy() for _ in xs]
                    if cfg.gad_steps > 0:
                        gad_payloads = [
                            (z_cur, xc, src_coords, src_charge, src_uhf, src_b_mat, bc, src_energy_eh, cfg.gad_steps, None)
                            for xc, bc in zip(xs, bs, strict=True)
                        ]
                        gad_outs = _dispatch_gad(gad_payloads)
                        for x_ref, vr_g in gad_outs:
                            status_counts[vr_g.status] = status_counts.get(vr_g.status, 0) + 1
                            gad_status_counts[vr_g.status] = gad_status_counts.get(vr_g.status, 0) + 1
                            if (
                                vr_g.status == "verified_one_R"
                                and vr_g.converged
                                and vr_g.is_index1_saddle
                                and vr_g.channel_key is not None
                                and vr_g.x_p_irc_ang is not None
                            ):
                                candidates_verified.append((x_ref, vr_g))
                    else:
                        payloads = [
                            (z_cur, xc, src_coords, src_charge, src_uhf, src_b_mat, bc, src_energy_eh, None)
                            for xc, bc in zip(xs, bs, strict=True)
                        ]
                        raw_vers = _dispatch_verify(payloads)
                        for i, vr in enumerate(raw_vers):
                            status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
                            if (
                                vr.status == "verified_one_R"
                                and vr.converged
                                and vr.is_index1_saddle
                                and vr.channel_key is not None
                                and vr.x_p_irc_ang is not None
                            ):
                                candidates_verified.append((xs[i], vr))

                # Cluster verified candidates by (channel_key, heavy-atom TS Kabsch RMSD <= tol)
                # so distinct competing parallel TSs (even with the same channel_key) are preserved.
                def _cand_rank(item: tuple[np.ndarray, VerificationResult]) -> tuple[float, float]:
                    vr_i = item[1]
                    ev = float(vr_i.energy_eh) if math.isfinite(float(vr_i.energy_eh)) else float("inf")
                    gv = float(vr_i.grad_rms_eh_bohr) if math.isfinite(float(vr_i.grad_rms_eh_bohr)) else float("inf")
                    return (ev, gv)

                clusters: list[tuple[str, np.ndarray, VerificationResult]] = []
                for x_ts, vr in sorted(candidates_verified, key=_cand_rank):
                    if vr.channel_key is None or vr.x_p_irc_ang is None:
                        continue
                    if not (math.isfinite(float(vr.energy_eh)) and math.isfinite(float(vr.barrier_fwd_kcal))):
                        continue
                    if not (cfg.min_barrier_kcal <= float(vr.barrier_fwd_kcal) <= cfg.max_barrier_kcal):
                        continue
                    is_dup = False
                    for c_key, c_xts, _c_vr in clusters:
                        if c_key == vr.channel_key and _heavy_atom_ts_rmsd(z_cur, c_xts, x_ts) <= cfg.ts_dedup_rmsd_ang:
                            is_dup = True
                            break
                    if not is_dup:
                        clusters.append((vr.channel_key, x_ts, vr))

                for chan_key, x_ts, vr in clusters:
                    assert vr.x_p_irc_ang is not None
                    if strict_budget and total_calls >= max_calls:
                        budget_hit = True
                        status_counts["budget_exhausted"] += 1
                        break

                    mol_p_opt, e_p_opt, _g_p, c_p, ran_p = _relax_with_budget(
                        self.oracle,
                        MoleculeInput(z_cur, vr.x_p_irc_ang, charge=src_charge, uhf=src_uhf),
                        remaining_calls=max(0, max_calls - total_calls),
                        max_steps=cfg.relax_max_steps,
                        grad_rms_tol=cfg.relax_grad_rms_tol,
                        strict_hard_budget=strict_budget,
                    )
                    total_calls += c_p
                    if not ran_p:
                        budget_hit = True
                        status_counts["budget_exhausted"] += 1
                        break
                    if not math.isfinite(e_p_opt):
                        continue

                    adj_p = covalent_adjacency(z_cur, mol_p_opt.coords_ang, scale=cov_scale)
                    tgt_key, tgt_disp = canonical_graph_key(z_cur, adj_p, charge=src_charge, uhf=src_uhf)
                    if tgt_key == sp_key:
                        # Conformational collapse back to source topology: still record conformer
                        b_self, b_self_src = compute_kekule_be_matrix(
                            z_cur,
                            coords_ang=mol_p_opt.coords_ang,
                            adj=adj_p,
                            charge=src_charge,
                            uhf=src_uhf,
                            covalent_scale=cov_scale,
                        )
                        _update_species_conformer(
                            species[sp_key],
                            mol_p_opt.coords_ang,
                            e_p_opt,
                            b_mat=b_self,
                            b_mat_source=b_self_src,
                        )
                        continue

                    bar_fwd = float((float(vr.energy_eh) - src_energy_eh) * HARTREE_TO_KCAL_MOL)
                    bar_rev = float((float(vr.energy_eh) - e_p_opt) * HARTREE_TO_KCAL_MOL)
                    if not (math.isfinite(bar_fwd) and cfg.min_barrier_kcal <= bar_fwd <= cfg.max_barrier_kcal):
                        continue

                    # Detect dissociation / connected components in relaxed product geometry
                    comps = _connected_components(adj_p)
                    is_dissoc = len(comps) >= 2
                    spin_status = "unimolecular"
                    frag_charges: list[float] = []
                    frag_uhfs: list[int] = []
                    frag_formulas: list[str] = []
                    frag_keys: list[str] = []
                    frag_energies: list[float] = []
                    frag_mols: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, int, str, str, str, float]] = []
                    step_cofrag_offset_eh = src_offset_eh

                    if is_dissoc:
                        spin_status, frag_charges, frag_uhfs = assign_fragment_charges_and_spins(
                            z_cur, comps, parent_charge=src_charge, parent_uhf=src_uhf
                        )
                        for c_idx, atom_idxs in enumerate(comps):
                            idx_arr = np.asarray(atom_idxs, dtype=np.int64)
                            z_f = z_cur[idx_arr]
                            adj_f = adj_p[np.ix_(idx_arr, idx_arr)]
                            f_form = molecular_formula(z_f)
                            frag_formulas.append(f_form)
                            if spin_status == "exact_parity":
                                q_f = float(frag_charges[c_idx])
                                u_f = int(frag_uhfs[c_idx])
                                fk, fd = canonical_graph_key(z_f, adj_f, charge=q_f, uhf=u_f)
                                frag_keys.append(fk)
                            else:
                                # Ambiguous spin: never assign guessed (q, uhf) keys
                                fk_raw, _ = canonical_graph_key(z_f, adj_f, charge=0.0, uhf=0)
                                frag_keys.append(f"unassigned:{fk_raw}")

                    # Deduplicate against existing directed (source, target) steps by
                    # (channel_key, heavy-atom TS Kabsch RMSD <= ts_dedup_rmsd_ang)
                    dup_step: ElementaryStep | None = None
                    for st in steps.values():
                        if st.source_key == sp_key and st.target_key == tgt_key:
                            if (
                                st.channel_key == chan_key
                                and len(st.atomic_numbers) == len(z_cur)
                                and _heavy_atom_ts_rmsd(z_cur, st.ts_coords_ang, x_ts) <= cfg.ts_dedup_rmsd_ang
                            ):
                                dup_step = st
                                break

                    ts_e = float(vr.energy_eh)
                    g_rms = float(vr.grad_rms_eh_bohr)
                    keep_new_step = True
                    if dup_step is not None:
                        prev_e = float(dup_step.ts_energy_eh)
                        prev_g = float(dup_step.grad_rms_eh_bohr)
                        keep_new_step = (ts_e < prev_e - 1.0e-6) or (
                            abs(ts_e - prev_e) <= 1.0e-6 and g_rms < prev_g
                        )
                        step_id = dup_step.step_id
                    else:
                        step_id = _next_step_id(sp_key, tgt_key)

                    # Relax and register exact-parity dissociation fragments when enabled
                    all_frags_relaxed = False
                    if is_dissoc and spin_status == "exact_parity" and cfg.expand_radical_fragments:
                        all_frags_relaxed = True
                        for c_idx, atom_idxs in enumerate(comps):
                            idx_arr = np.asarray(atom_idxs, dtype=np.int64)
                            z_f = z_cur[idx_arr]
                            x_f_init = center_coords(mol_p_opt.coords_ang[idx_arr])
                            q_f = float(frag_charges[c_idx])
                            u_f = int(frag_uhfs[c_idx])
                            fk = frag_keys[c_idx]
                            f_form = frag_formulas[c_idx]

                            mol_f_opt, e_f_opt, _g_f, c_f, ran_f = _relax_with_budget(
                                self.oracle,
                                MoleculeInput(z_f, x_f_init, charge=q_f, uhf=u_f),
                                remaining_calls=max(0, max_calls - total_calls),
                                max_steps=cfg.relax_max_steps,
                                grad_rms_tol=cfg.relax_grad_rms_tol,
                                strict_hard_budget=strict_budget,
                            )
                            total_calls += c_f
                            if (not ran_f) or (not math.isfinite(e_f_opt)):
                                if not ran_f:
                                    budget_hit = True
                                    status_counts["budget_exhausted"] += 1
                                all_frags_relaxed = False
                                break
                            adj_f_opt = covalent_adjacency(z_f, mol_f_opt.coords_ang, scale=cov_scale)
                            fk_opt, fd_opt = canonical_graph_key(z_f, adj_f_opt, charge=q_f, uhf=u_f)
                            frag_keys[c_idx] = fk_opt
                            frag_energies.append(float(e_f_opt))
                            frag_mols.append(
                                (z_f, mol_f_opt.coords_ang.copy(), adj_f_opt, q_f, u_f, fk_opt, fd_opt, f_form, float(e_f_opt))
                            )
                        if all_frags_relaxed and len(frag_energies) == len(comps):
                            rad_idxs = [i for i, u_f in enumerate(frag_uhfs) if u_f > 0]
                            if len(rad_idxs) == 1:
                                r_i = rad_idxs[0]
                                step_cofrag_offset_eh = src_offset_eh + sum(
                                    frag_energies[j] for j in range(len(frag_energies)) if j != r_i
                                )

                    v1_mw_copy = (
                        np.asarray(vr.v1_mw_unit, dtype=np.float64).copy()
                        if vr.v1_mw_unit is not None
                        else None
                    )
                    if keep_new_step:
                        prev_rev_id = dup_step.reverse_step_id if dup_step is not None else None
                        new_step = ElementaryStep(
                            step_id=step_id,
                            source_key=sp_key,
                            target_key=tgt_key,
                            channel_key=chan_key,
                            generation=cur_gen + 1,
                            ts_coords_ang=x_ts.copy(),
                            r_coords_ang=src_coords.copy(),
                            p_coords_ang=mol_p_opt.coords_ang.copy(),
                            ts_energy_eh=ts_e,
                            r_energy_eh=src_energy_eh,
                            p_energy_eh=e_p_opt,
                            barrier_fwd_kcal=bar_fwd,
                            barrier_rev_kcal=bar_rev,
                            nu1_cm1=float(vr.nu1_cm1),
                            nu2_cm1=float(vr.nu2_cm1),
                            grad_rms_eh_bohr=g_rms,
                            charge=src_charge,
                            uhf=src_uhf,
                            atomic_numbers=z_cur.copy(),
                            is_dissociation=is_dissoc,
                            fragment_keys=list(frag_keys),
                            fragment_formulas=list(frag_formulas),
                            fragment_charges=list(frag_charges),
                            fragment_uhfs=list(frag_uhfs),
                            spin_assignment_status=spin_status,
                            fragment_energies_eh=list(frag_energies) if all_frags_relaxed else [],
                            cofragment_energy_offset_eh=float(step_cofrag_offset_eh),
                            source_cofragment_energy_offset_eh=float(src_offset_eh),
                            reverse_step_id=prev_rev_id,
                            v1_mw_unit=v1_mw_copy,
                        )
                        steps[step_id] = new_step
                        _link_reverse_edge(
                            new_step,
                            steps,
                            ts_rmsd_tol=cfg.ts_dedup_rmsd_ang,
                            covalent_scale=cov_scale,
                        )
                    elif dup_step is not None and all_frags_relaxed and not dup_step.fragment_energies_eh:
                        dup_step.fragment_keys = list(frag_keys)
                        dup_step.fragment_energies_eh = list(frag_energies)
                        dup_step.cofragment_energy_offset_eh = float(step_cofrag_offset_eh)

                    # Root-relative pathway barrier: max(cur_bar, (E_ts + cofrag_offset - E_R0) * 627.509)
                    ts_rel_r0_kcal = float((ts_e + src_offset_eh - e_r0_base) * HARTREE_TO_KCAL_MOL)
                    path_bar = float(max(cur_bar, ts_rel_r0_kcal))

                    b_p, b_p_src = compute_kekule_be_matrix(
                        z_cur,
                        coords_ang=mol_p_opt.coords_ang,
                        adj=adj_p,
                        charge=src_charge,
                        uhf=src_uhf,
                        covalent_scale=cov_scale,
                    )
                    if tgt_key not in species:
                        species[tgt_key] = SpeciesNode(
                            species_key=tgt_key,
                            display_label=f"I{len(species)} ({tgt_disp})",
                            atomic_numbers=z_cur.copy(),
                            coords_ang=mol_p_opt.coords_ang.copy(),
                            b_mat=b_p.astype(np.float32),
                            charge=src_charge,
                            uhf=src_uhf,
                            energy_eh=e_p_opt,
                            generation=cur_gen + 1,
                            min_path_barrier_kcal=path_bar,
                            n_atoms=int(len(z_cur)),
                            is_fragment=bool(node.is_fragment),
                            parent_step_id=step_id if node.is_fragment else None,
                            cofragment_energy_offset_eh=float(src_offset_eh),
                            n_components=len(comps),
                            b_mat_source=b_p_src,
                        )
                    else:
                        _update_species_conformer(
                            species[tgt_key],
                            mol_p_opt.coords_ang,
                            e_p_opt,
                            b_mat=b_p,
                            b_mat_source=b_p_src,
                        )
                        if species[tgt_key].is_fragment and path_bar < species[tgt_key].min_path_barrier_kcal - 1.0e-9:
                            species[tgt_key].cofragment_energy_offset_eh = float(src_offset_eh)

                    # Only enqueue the composite product when it is NOT split into exact-parity fragments
                    split_and_expand = is_dissoc and spin_status == "exact_parity" and cfg.expand_radical_fragments
                    if not split_and_expand:
                        _enqueue_species(tgt_key, cur_gen + 1, path_bar)
                    else:
                        if path_bar < species[tgt_key].min_path_barrier_kcal - 1.0e-9:
                            species[tgt_key].min_path_barrier_kcal = path_bar

                    # Register individual fragments and enqueue qualifying radical fragments
                    if split_and_expand and all_frags_relaxed and len(frag_mols) == len(comps):
                        for c_idx, (z_f, x_f, adj_f, q_f, u_f, fk, fd, f_form, e_f) in enumerate(frag_mols):
                            co_offset_i = float(
                                src_offset_eh
                                + sum(frag_energies[j] for j in range(len(frag_energies)) if j != c_idx)
                            )
                            b_f, b_f_src = compute_kekule_be_matrix(
                                z_f,
                                coords_ang=x_f,
                                adj=adj_f,
                                charge=q_f,
                                uhf=u_f,
                                covalent_scale=cov_scale,
                            )
                            if fk not in species:
                                species[fk] = SpeciesNode(
                                    species_key=fk,
                                    display_label=f"F{len(species)} ({fd})",
                                    atomic_numbers=z_f.copy(),
                                    coords_ang=x_f.copy(),
                                    b_mat=b_f.astype(np.float32),
                                    charge=q_f,
                                    uhf=u_f,
                                    energy_eh=e_f,
                                    generation=cur_gen + 1,
                                    min_path_barrier_kcal=path_bar,
                                    n_atoms=int(len(z_f)),
                                    formula=f_form,
                                    species_stoichiometry_key=make_stoichiometry_key(f_form, q_f, u_f),
                                    is_fragment=True,
                                    parent_step_id=step_id,
                                    cofragment_energy_offset_eh=co_offset_i,
                                    n_components=max(1, count_connected_components(adj_f)),
                                    b_mat_source=b_f_src,
                                )
                            else:
                                _update_species_conformer(
                                    species[fk], x_f, e_f, b_mat=b_f, b_mat_source=b_f_src
                                )
                                if path_bar < species[fk].min_path_barrier_kcal - 1.0e-9:
                                    species[fk].cofragment_energy_offset_eh = co_offset_i
                            if u_f > 0 and len(z_f) >= int(cfg.min_fragment_atoms):
                                _enqueue_species(fk, cur_gen + 1, path_bar)
                            elif path_bar < species[fk].min_path_barrier_kcal - 1.0e-9:
                                species[fk].min_path_barrier_kcal = path_bar
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        routes = _extract_multistep_routes(
            root_key,
            species,
            steps,
            max_route_steps=cfg.max_route_steps,
            max_routes=cfg.max_routes,
        )
        return CRNResult(
            root_species_key=root_key,
            species=species,
            steps=steps,
            multistep_routes=routes,
            status_counts=status_counts,
            total_oracle_calls=total_calls,
            wall_sec=round(time.monotonic() - t0, 2),
            gad_status_counts=gad_status_counts,
            budget_exhausted=budget_hit,
            proposal_mode=prop_mode,
        )


# ---------------------------------------------------------------------------
# General k-step cycle-free minimax-barrier route extraction
# ---------------------------------------------------------------------------
def _extract_multistep_routes(
    root_key: str,
    species: dict[str, SpeciesNode],
    steps: dict[str, _BaseElementaryStep],
    *,
    max_route_steps: int = 5,
    max_routes: int = 50,
) -> list[dict[str, Any]]:
    """Enumerate top cycle-free kinetic pathways of length ``1..max_route_steps`` from ``root_key``.

    Uses best-first minimax-barrier search ordered by ``(peak_barrier_rel_r0_kcal, n_steps, step_ids)``.
    Because ``peak_barrier_rel_r0_kcal`` is monotonically non-decreasing along any extension,
    emitting popped paths up to ``max_routes`` yields the exact globally lowest-peak-barrier
    cycle-free routes without exponential blowup on dense graphs. Also tracks exact spectator
    co-fragment energy offsets when traversing across ``exact_parity`` dissociation steps.
    """
    max_k = max(0, int(max_route_steps))
    limit = max(0, int(max_routes))
    if max_k == 0 or limit == 0 or root_key not in species:
        return []
    e_r0 = float(species[root_key].energy_eh)
    if not math.isfinite(e_r0):
        return []

    adj: dict[str, list[_BaseElementaryStep]] = {}
    for st in steps.values():
        adj.setdefault(st.source_key, []).append(st)
    for out_list in adj.values():
        out_list.sort(key=lambda s: (float(s.barrier_fwd_kcal), s.step_id))

    # Heap entry:
    # (peak_kcal, n_steps, step_ids, species_keys, step_bars, ts_rels,
    #  cur_key, cur_offset_eh, cofrag_keys, has_dissoc, last_step_id, visited)
    HeapEntry = tuple[
        float,
        int,
        tuple[str, ...],
        tuple[str, ...],
        tuple[float, ...],
        tuple[float, ...],
        str,
        float,
        tuple[str, ...],
        bool,
        str,
        frozenset[str],
    ]
    pq: list[HeapEntry] = []

    def _push_edge(
        cur_peak: float,
        step_ids: tuple[str, ...],
        sp_keys: tuple[str, ...],
        step_bars: tuple[float, ...],
        ts_rels: tuple[float, ...],
        offset_eh: float,
        cofrags: tuple[str, ...],
        has_dissoc: bool,
        visited: frozenset[str],
        st: _BaseElementaryStep,
    ) -> None:
        tgt = st.target_key
        if tgt in visited or st.step_id in step_ids:
            return
        if not math.isfinite(float(st.ts_energy_eh)):
            return
        ts_rel = float((float(st.ts_energy_eh) + offset_eh - e_r0) * HARTREE_TO_KCAL_MOL)
        if not math.isfinite(ts_rel):
            return
        new_peak = ts_rel if not step_ids else float(max(cur_peak, ts_rel))
        st_dissoc = bool(getattr(st, "is_dissociation", False))
        heapq.heappush(
            pq,
            (
                new_peak,
                len(step_ids) + 1,
                step_ids + (st.step_id,),
                sp_keys + (tgt,),
                step_bars + (float(st.barrier_fwd_kcal),),
                ts_rels + (ts_rel,),
                tgt,
                offset_eh,
                cofrags,
                has_dissoc or st_dissoc,
                st.step_id,
                visited | {tgt},
            ),
        )

    for s1 in adj.get(root_key, []):
        _push_edge(
            float("-inf"),
            (),
            (root_key,),
            (),
            (),
            0.0,
            (),
            False,
            frozenset({root_key}),
            s1,
        )

    routes: list[dict[str, Any]] = []
    max_expansions = max(20_000, limit * 500)
    expansions = 0

    while pq and len(routes) < limit and expansions < max_expansions:
        expansions += 1
        (
            peak_kcal,
            n_steps,
            step_ids,
            sp_keys,
            step_bars,
            ts_rels,
            cur_key,
            cur_offset_eh,
            cofrags,
            has_dissoc,
            last_step_id,
            visited,
        ) = heapq.heappop(pq)

        last_st = steps[last_step_id]
        tgt_node = species.get(cur_key)
        e_tgt = float(tgt_node.energy_eh) if tgt_node is not None else float(last_st.p_energy_eh)
        net_rxn_kcal = float((e_tgt + cur_offset_eh - e_r0) * HARTREE_TO_KCAL_MOL)

        route: dict[str, Any] = {
            "n_steps": int(n_steps),
            "step_ids": list(step_ids),
            "species_keys": list(sp_keys),
            "max_barrier_kcal": float(peak_kcal),
            "peak_barrier_rel_r0_kcal": float(peak_kcal),
            "step_barriers_kcal": list(step_bars),
            "ts_energies_rel_r0_kcal": list(ts_rels),
            "net_reaction_energy_kcal": net_rxn_kcal,
            "cofragment_keys": list(cofrags),
            "contains_dissociation": bool(has_dissoc),
        }
        if n_steps == 2:
            route["ts2_rel_root_kcal"] = float(ts_rels[1])
        routes.append(route)

        if n_steps >= max_k or len(routes) >= limit:
            continue

        # Standard continuation from cur_key (same stoichiometry)
        for nxt in adj.get(cur_key, []):
            _push_edge(
                peak_kcal,
                step_ids,
                sp_keys,
                step_bars,
                ts_rels,
                cur_offset_eh,
                cofrags,
                has_dissoc,
                visited,
                nxt,
            )

        # Dissociation fragment continuation: step directly into expanded exact-parity fragments
        # with exact accumulated co-fragment spectator energies (no duplicate terminal 1-step emission).
        if (
            bool(getattr(last_st, "is_dissociation", False))
            and str(getattr(last_st, "spin_assignment_status", "")) == "exact_parity"
        ):
            f_keys: list[str] = list(getattr(last_st, "fragment_keys", []))
            f_energies: list[float] = list(getattr(last_st, "fragment_energies_eh", []))
            for f_idx, fk in enumerate(f_keys):
                if fk in visited or fk not in adj:
                    continue
                if len(f_energies) == len(f_keys) and all(math.isfinite(float(ef)) for ef in f_energies):
                    f_offset = cur_offset_eh + sum(
                        float(f_energies[j]) for j in range(len(f_energies)) if j != f_idx
                    )
                else:
                    f_node = species.get(fk)
                    if f_node is None or (not math.isfinite(float(f_node.cofragment_energy_offset_eh))):
                        continue
                    f_offset = float(f_node.cofragment_energy_offset_eh)
                new_cofrags = cofrags + tuple(f_keys[j] for j in range(len(f_keys)) if j != f_idx)
                sp_keys_via_frag = sp_keys[:-1] + (fk,)
                for nxt in adj.get(fk, []):
                    _push_edge(
                        peak_kcal,
                        step_ids,
                        sp_keys_via_frag,
                        step_bars,
                        ts_rels,
                        f_offset,
                        new_cofrags,
                        True,
                        visited | {fk},
                        nxt,
                    )

    routes.sort(key=lambda r: (r["peak_barrier_rel_r0_kcal"], r["n_steps"], r["step_ids"]))
    return routes[:limit]


# ---------------------------------------------------------------------------
# Harmonic Eyring electronic-barrier rate estimate (explicitly NOT RRKM)
# ---------------------------------------------------------------------------
def _extract_step_records_for_eyring(
    crn_result: CRNResult | dict[str, Any],
) -> tuple[str | None, list[dict[str, Any]]]:
    if isinstance(crn_result, CRNResult):
        root_key = crn_result.root_species_key
        rows = [
            {
                "step_id": st.step_id,
                "source_key": st.source_key,
                "target_key": st.target_key,
                "channel_key": st.channel_key,
                "barrier_fwd_kcal": float(st.barrier_fwd_kcal),
            }
            for st in crn_result.steps.values()
        ]
        return root_key, rows

    if not isinstance(crn_result, dict):
        raise TypeError(f"Expected CRNResult or dict, got {type(crn_result).__name__}")
    root_raw = crn_result.get("root_species_key")
    root_key = str(root_raw) if root_raw is not None else None
    steps_raw = crn_result.get("steps", {})
    iter_steps: Iterable[Any]
    if isinstance(steps_raw, dict):
        iter_steps = steps_raw.values()
    elif isinstance(steps_raw, list):
        iter_steps = steps_raw
    else:
        raise ValueError("crn_result['steps'] must be a dict or list")

    rows = []
    for item in iter_steps:
        if isinstance(item, _BaseElementaryStep):
            rows.append(
                {
                    "step_id": item.step_id,
                    "source_key": item.source_key,
                    "target_key": item.target_key,
                    "channel_key": item.channel_key,
                    "barrier_fwd_kcal": float(item.barrier_fwd_kcal),
                }
            )
        elif isinstance(item, dict):
            ea_val = item.get("barrier_fwd_kcal", item.get("dft_barrier_fwd_kcal", item.get("gfn2_barrier_fwd_kcal")))
            rows.append(
                {
                    "step_id": str(item["step_id"]),
                    "source_key": str(item.get("source_key", item.get("r_key", ""))),
                    "target_key": str(item.get("target_key", item.get("p_key", ""))),
                    "channel_key": str(item.get("channel_key", "")),
                    "barrier_fwd_kcal": float(ea_val) if ea_val is not None else float("nan"),
                }
            )
        else:
            raise TypeError(f"Unsupported step entry type {type(item).__name__}")
    return root_key, rows


def compute_eyring_branching(
    crn_result: CRNResult | dict[str, Any],
    temperatures_k: Sequence[float] = (298.15, 600.0, 1000.0),
) -> dict[str, Any]:
    """Compute harmonic Eyring electronic-barrier rates and log-sum-exp branching fractions.

    Uses ``k(T) = (k_B * T / h) * exp(-max(E_a_fwd, 0.0) / (R * T))`` with exact log-sum-exp
    normalization so float64 underflow at low ``T`` / high ``E_a`` never yields ``0/0`` ``NaN``.
    Explicitly labeled ``rate_model = "eyring_electronic_barrier_no_zpe_no_entropy"`` (NOT RRKM).
    """
    temps = [float(t) for t in temperatures_k]
    for t in temps:
        if (not math.isfinite(t)) or t <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0 K, got {t!r}")

    root_key, rows = _extract_step_records_for_eyring(crn_result)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_source.setdefault(row["source_key"], []).append(row)

    by_temp: dict[str, dict[str, Any]] = {}
    root_summary: dict[str, dict[str, float]] = {}

    for t in temps:
        t_label = f"{t:.2f}"
        rt = R_KCAL_MOL_K * t
        ln_pref = math.log(KB_OVER_H_S_PER_K * t)
        src_block: dict[str, dict[str, Any]] = {}

        for sp_key in sorted(by_source.keys()):
            ch_rows = by_source[sp_key]
            computed: list[dict[str, Any]] = []
            valid_ln_ks: list[float] = []
            for row in ch_rows:
                ea_raw = float(row["barrier_fwd_kcal"])
                if not math.isfinite(ea_raw):
                    computed.append(
                        {
                            "step_id": row["step_id"],
                            "target_key": row["target_key"],
                            "channel_key": row["channel_key"],
                            "barrier_fwd_kcal": None,
                            "effective_barrier_kcal": None,
                            "rate_s1": None,
                            "log_rate_s1": None,
                            "log10_rate_s1": None,
                            "branching_fraction": 0.0,
                            "valid": False,
                        }
                    )
                    continue
                ea_eff = max(ea_raw, 0.0)
                ln_k = ln_pref - ea_eff / rt
                rate_val = math.exp(ln_k) if ln_k > _EXP_UNDERFLOW_LN else 0.0
                valid_ln_ks.append(ln_k)
                computed.append(
                    {
                        "step_id": row["step_id"],
                        "target_key": row["target_key"],
                        "channel_key": row["channel_key"],
                        "barrier_fwd_kcal": ea_raw,
                        "effective_barrier_kcal": ea_eff,
                        "rate_s1": rate_val,
                        "log_rate_s1": ln_k,
                        "log10_rate_s1": ln_k / _LN_10,
                        "branching_fraction": 0.0,
                        "valid": True,
                    }
                )

            if valid_ln_ks:
                max_ln = max(valid_ln_ks)
                lse = max_ln + math.log(sum(math.exp(lk - max_ln) for lk in valid_ln_ks))
                total_rate = math.exp(lse) if lse > _EXP_UNDERFLOW_LN else 0.0
                total_log10 = lse / _LN_10
                for entry in computed:
                    if entry["valid"] and entry["log_rate_s1"] is not None:
                        diff = float(entry["log_rate_s1"]) - lse
                        entry["branching_fraction"] = math.exp(diff) if diff > _EXP_UNDERFLOW_LN else 0.0
            else:
                total_rate = 0.0
                total_log10 = None

            computed.sort(
                key=lambda e: (
                    0 if e["valid"] else 1,
                    -float(e["branching_fraction"]),
                    float(e["barrier_fwd_kcal"]) if e["barrier_fwd_kcal"] is not None else float("inf"),
                    str(e["step_id"]),
                )
            )
            src_block[sp_key] = {
                "total_rate_s1": total_rate,
                "total_log10_rate_s1": total_log10,
                "n_channels": len(computed),
                "n_valid_channels": len(valid_ln_ks),
                "channels": computed,
            }

        root_channels = src_block[root_key]["channels"] if (root_key is not None and root_key in src_block) else []
        by_temp[t_label] = {
            "temperature_k": t,
            "by_source": src_block,
            "root_branching": root_channels,
        }
        root_summary[t_label] = {
            str(e["step_id"]): float(e["branching_fraction"]) for e in root_channels if e["valid"]
        }

    return {
        "rate_model": EYRING_RATE_MODEL,
        "is_rrkm": False,
        "note": (
            "Harmonic Eyring estimate from electronic barriers only: "
            "k(T) = (k_B * T / h) * exp(-max(E_a_fwd, 0) / (R * T)). "
            "Omits ZPE, thermal corrections, activation entropy, tunneling, and pressure/microcanonical "
            "effects (explicitly NOT RRKM)."
        ),
        "constants": {
            "kb_over_h_s_per_k": KB_OVER_H_S_PER_K,
            "r_kcal_mol_k": R_KCAL_MOL_K,
        },
        "temperatures_k": temps,
        "root_species_key": root_key,
        "by_temperature_k": by_temp,
        "root_summary": root_summary,
    }


# ---------------------------------------------------------------------------
# Exportable single-ended intermediate pool for closed-loop CRN-to-RLVR
# ---------------------------------------------------------------------------
def export_intermediates_records(
    crn_result: CRNResult,
    *,
    include_root: bool = False,
    only_radicals: bool = True,
    only_unimolecular: bool = True,
    min_atoms: int = 1,
    covalent_scale: float = 1.25,
    dataset: str = "open_crn_intermediates",
    id_prefix: str | None = None,
) -> list[ReactionRecord]:
    """Export discovered species as clean, stripped single-ended :class:`ReactionRecord` items.

    Ready for ``save_records_npz(..., single_ended_only=True)`` to feed closed-loop CRN-to-RLVR.
    All product, TS, and reference-barrier fields are strictly ``None`` and audited via
    :meth:`ReactionRecord.strip_targets_for_single_ended`.
    """
    prefix = (str(id_prefix) if id_prefix is not None else crn_result.root_species_key[:10]).strip() or "crn"
    ordered_nodes = sorted(crn_result.species.values(), key=lambda n: (int(n.generation), n.species_key))
    exported: list[ReactionRecord] = []

    for node in ordered_nodes:
        if (not include_root) and node.species_key == crn_result.root_species_key:
            continue
        if only_radicals and int(node.uhf) <= 0:
            continue
        z_arr = np.asarray(node.atomic_numbers, dtype=np.int32).ravel()
        if len(z_arr) < int(min_atoms):
            continue
        coords = np.asarray(node.coords_ang, dtype=np.float64).reshape(len(z_arr), 3)
        if not bool(np.all(np.isfinite(coords))):
            continue
        adj = covalent_adjacency(z_arr, coords, scale=covalent_scale)
        n_comp = count_connected_components(adj)
        if only_unimolecular and n_comp != 1:
            continue
        form = node.formula or molecular_formula(z_arr)
        b_arr = np.asarray(node.b_mat, dtype=np.float32).copy() if node.b_mat is not None else None
        meta: dict[str, Any] = {
            "root_species_key": str(crn_result.root_species_key),
            "generation": int(node.generation),
            "is_fragment": bool(node.is_fragment),
            "min_path_barrier_kcal": (
                float(node.min_path_barrier_kcal) if math.isfinite(float(node.min_path_barrier_kcal)) else 0.0
            ),
            "b_r_source": str(node.b_mat_source or "precomputed_exact"),
        }
        if node.parent_step_id is not None:
            meta["origin_step_id"] = str(node.parent_step_id)
        rec = ReactionRecord(
            reaction_id=f"crn_{prefix}_{node.species_key}",
            dataset=str(dataset),
            atomic_numbers=z_arr.copy(),
            r_coords_ang=center_coords(coords).copy(),
            charge=float(node.charge),
            uhf=int(node.uhf),
            b_r=b_arr,
            p_coords_ang=None,
            ts_coords_ang=None,
            b_p=None,
            mid_coords_ang=None,
            ref_barrier_fwd_kcal=None,
            ref_barrier_rev_kcal=None,
            mechanism_class="open_crn_intermediate",
            formula=form,
            reactant_graph_key=str(node.species_key),
            parent_group=form,
            r_elec_cond=None,
            p_elec_cond=None,
            r_energy_eh=float(node.energy_eh) if math.isfinite(float(node.energy_eh)) else None,
            p_energy_eh=None,
            n_components_r=int(n_comp),
            reaction_family="open_crn_intermediate",
            quarantined=False,
            quarantine_reason="",
            metadata=meta,
        )
        exported.append(
            rec.strip_targets_for_single_ended(
                allow_quarantined=False,
                require_unimolecular=bool(only_unimolecular),
                covalent_scale=covalent_scale,
            )
        )
    return exported


__all__ = [
    "CRNConfig",
    "CRNElementaryStep",
    "CRNResult",
    "DFTFullCertification",
    "EYRING_RATE_MODEL",
    "ElementaryStep",
    "KB_OVER_H_S_PER_K",
    "OpenCRNExplorer",
    "R_KCAL_MOL_K",
    "SpeciesNode",
    "_extract_multistep_routes",
    "assign_fragment_charges_and_spins",
    "certify_step_full_dft",
    "classical_se_gad_seeds",
    "compute_eyring_branching",
    "export_intermediates_records",
    "make_stoichiometry_key",
]
