"""Zero-leakage dataset loaders, canonical split audits, and NPZ serialization for rxnrlvr.

Supported public sources:
- Transition1x (``t1x_m0_v1.npz``): neutral closed-shell CHNO SFT split (0 formula / 0 SMILES overlap).
- BH9 (``aoterodelaroza/refdata``): open-shell radicals, charged ions, and heavy heteroatom
  unimolecular reactions with explicit ``(charge, multiplicity)`` parsed from XYZ headers.
- CYCLO70 (``aoterodelaroza/refdata``): 20-60 atom unimolecular and bimolecular pericyclic reactions.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import re
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    EV_TO_KCAL_MOL,
    SYMBOL_TO_Z,
    Z_TO_SYMBOL,
    approximate_be_from_graph,
    canonical_graph_key,
    center_coords,
    compute_kekule_be_matrix,
    covalent_adjacency,
    distance_matrix_mae,
    idpp_midpoint,
    is_valid_integer_be_matrix,
    kabsch_align,
    map_endpoints_wl,
    min_interatomic_distance,
)
from rxnrlvr.io_utils import sha256_bytes, sha256_file
from rxnrlvr.oracles import (
    CapabilityRoutedOracle,
    MoleculeInput,
    OracleBatchResult,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.thread_env import pin_single_thread_blas, spawn_worker_init


QUARANTINE_BIMOL_CYCLO70: str = "bimolecular_cyclo70_quarantined"
QUARANTINE_BIMOL_PRODUCT_ALIGNED: str = "bimolecular_product_aligned_orientation_leakage"
QUARANTINE_NON_UNIMOLECULAR_REACTANT: str = "non_unimolecular_reactant_graph"

# Keys that MUST NOT be present in strict single-ended NPZ bundles (Milestone v3 firewall).
FORBIDDEN_SINGLE_ENDED_NPZ_KEYS: frozenset[str] = frozenset(
    {
        "p_coords_ang",
        "ts_coords_ang",
        "b_p",
        "mid_coords_ang",
        "p_elec_cond",
        "p_energies_eh",
        "bar_fwd",
        "bar_rev",
        "has_p",
        "has_ts",
        "has_bp",
        "has_pe",
    }
)

# Exact 15 v2-evaluated / audited open-shell BH9 radicals (14 bh9_blind_radicals + Flagship A BH9_01_1TS).
# Provenance: docs/evidence/v2_2_gate_g2_mvp_20261214.json (10-item subset),
# v2_3a_gate_g3_20261214.json (14 bh9_blind_radicals), v2_3b_blackbox_dft_audit_20261215.json (14),
# and v2_4_flagship_a_crn_dft_20261217.json (BH9_01_1TS).
V2_DEV_HYPOTHESIS_RADICAL_IDS: tuple[str, ...] = (
    "BH9_01_1TS",
    "BH9_01_2TS",
    "BH9_01_4TS",
    "BH9_01_5TS",
    "BH9_01_6TS",
    "BH9_01_12TS",
    "BH9_01_15TS",
    "BH9_01_20TS",
    "BH9_01_22TS",
    "BH9_01_23TS",
    "BH9_01_24TS",
    "BH9_01_25TS",
    "BH9_01_27TS",
    "BH9_01_28TS",
    "BH9_01_35TS",
)

_TS_ONLY_METADATA_PREFIXES: tuple[str, ...] = (
    "ts_",
    "ref_",
    "barrier",
    "_adj_ts",
)

_TARGET_METADATA_PREFIXES: tuple[str, ...] = (
    "p_",
    "ts_",
    "mid_",
    "ref_",
    "product",
    "barrier",
    "_adj_p",
    "_adj_ts",
    "b_p",
    "pinchi",
    "psmi",
)


def _validate_explicit_electronic_state(
    charge: Any,
    uhf: Any,
    *,
    context: str = "ReactionRecord",
) -> tuple[float, int]:
    """Validate explicit finite charge and non-negative integer uhf; never silently default."""
    if charge is None or isinstance(charge, (bool, np.bool_)):
        raise ValueError(f"{context}: explicit finite charge is required, got {charge!r}")
    try:
        chg_f = float(charge)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: invalid charge {charge!r}") from exc
    if not np.isfinite(chg_f):
        raise ValueError(f"{context}: charge must be finite, got {charge!r}")

    if uhf is None or isinstance(uhf, (bool, np.bool_)):
        raise ValueError(f"{context}: explicit non-negative integer uhf is required, got {uhf!r}")
    if isinstance(uhf, (float, np.floating)):
        if not np.isfinite(uhf) or not float(uhf).is_integer():
            raise ValueError(f"{context}: uhf must be a non-negative integer, got {uhf!r}")
        uhf_i = int(uhf)
    elif isinstance(uhf, str):
        s = uhf.strip()
        if not re.fullmatch(r"[+-]?\d+", s):
            raise ValueError(f"{context}: uhf must be a non-negative integer, got {uhf!r}")
        uhf_i = int(s)
    else:
        try:
            uhf_i = int(uhf)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context}: invalid uhf {uhf!r}") from exc
    if uhf_i < 0:
        raise ValueError(f"{context}: uhf must be >= 0, got {uhf_i}")
    return chg_f, uhf_i


def _connected_components_from_adj(adj: np.ndarray) -> list[list[int]]:
    """Return sorted atom-index lists per connected component of a square adjacency matrix."""
    a = np.asarray(adj)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Adjacency matrix must be square 2D, got shape {a.shape}")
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


def count_connected_components(adj: np.ndarray) -> int:
    """Count connected components in a symmetric boolean/numeric adjacency matrix."""
    return len(_connected_components_from_adj(adj))


def connected_components_from_be(
    b: np.ndarray,
    *,
    bond_thresh: float = 0.5,
) -> list[list[int]]:
    """Return connected atom-index components from a Dugundji-Ugi BE matrix (ignoring diagonal)."""
    b_arr = np.asarray(b, dtype=np.float64)
    if b_arr.ndim != 2 or b_arr.shape[0] != b_arr.shape[1]:
        raise ValueError(f"BE matrix must be square 2D, got shape {b_arr.shape}")
    n = int(b_arr.shape[0])
    if n == 0:
        return []
    off = 0.5 * (b_arr + b_arr.T)
    np.fill_diagonal(off, 0.0)
    return _connected_components_from_adj(off >= float(bond_thresh))


def reactant_molecularity(
    atomic_numbers: np.ndarray,
    r_coords_ang: np.ndarray,
    *,
    covalent_scale: float = 1.25,
) -> int:
    """Compute reactant molecularity (connected components) strictly from reactant R."""
    z = np.asarray(atomic_numbers, dtype=np.int32)
    coords = np.asarray(r_coords_ang, dtype=np.float64)
    if z.ndim != 1 or coords.ndim != 2 or coords.shape[1] != 3 or len(z) != coords.shape[0]:
        raise ValueError(f"Mismatched reactant shapes: z={z.shape}, r_coords_ang={coords.shape}")
    if len(z) == 0:
        return 0
    adj_r = covalent_adjacency(z, coords, scale=covalent_scale)
    return count_connected_components(adj_r)


def canonical_reactant_topology_key(
    z: np.ndarray,
    adj: np.ndarray,
    *,
    n_iter: int = 4,
) -> str:
    """Deterministic, RDKit-independent, charge/spin-agnostic WL-k hash of reactant ``(Z, adj_R)``.

    Computed strictly from reactant atomic numbers and covalent connectivity so cross-environment
    (RDKit vs non-RDKit) and cross-electronic-state reactant-graph leaks cannot slip through.
    """
    z_arr = np.asarray(z, dtype=np.int32)
    n = int(len(z_arr))
    a = (np.asarray(adj) > 0).astype(np.int8)
    if a.shape != (n, n):
        raise ValueError(f"Adjacency shape {a.shape} does not match len(z)={n}")
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0)
    colors = [f"{int(z_arr[i])}:{int(a[i].sum())}" for i in range(n)]
    for _ in range(int(n_iter)):
        next_colors: list[str] = []
        for i in range(n):
            nbrs = sorted(colors[j] for j in range(n) if a[i, j] > 0)
            h = hashlib.sha256(f"{colors[i]}|{','.join(nbrs)}".encode("utf-8")).hexdigest()[:16]
            next_colors.append(h)
        colors = next_colors
    raw = f"WL{int(n_iter)}|n={n}|{','.join(sorted(colors))}"
    return "rtopo_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _slugify_label(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned


def normalize_reaction_family(
    reaction_family: str = "",
    *,
    mechanism_class: str = "",
    reaction_id: str = "",
    dataset: str = "",
    formula: str = "",
    taxonomy: str = "default",
) -> str:
    """Normalize a reaction family label into a canonical lowercase identifier.

    Returns ``""`` when no family label can be extracted; strict 4-way zero-overlap audits
    MUST reject missing families rather than silently skipping them.
    """
    tax = taxonomy.strip().lower()
    if tax not in ("default", "coarse", "bh9_sublabel"):
        raise ValueError(f"Unknown reaction family taxonomy {taxonomy!r}")

    explicit = reaction_family.strip()
    if explicit:
        if tax == "coarse":
            m_bh9 = re.match(r"^(bh9_\d{2})\b", explicit, flags=re.IGNORECASE)
            if m_bh9:
                return m_bh9.group(1).lower()
        return _slugify_label(explicit) if ":" not in explicit else ":".join(
            _slugify_label(part) for part in explicit.split(":") if _slugify_label(part)
        )

    mech = mechanism_class.strip()
    if mech:
        m_bh9 = re.match(r"^(BH9_\d{2})(?:\s*:\s*(.*))?$", mech, flags=re.IGNORECASE)
        if m_bh9:
            coarse = m_bh9.group(1).lower()
            sub = (m_bh9.group(2) or "").strip()
            if tax == "bh9_sublabel" and sub:
                sub_clean = re.sub(r"\b(forward|reverse|fwd|rev)\b", "", sub, flags=re.IGNORECASE)
                sub_slug = _slugify_label(sub_clean)
                if sub_slug:
                    return f"{coarse}:{sub_slug}"
            return coarse

        ds_l = dataset.strip().lower()
        if ds_l.startswith("transition1x") or reaction_id.startswith("T1x::"):
            form_norm = formula.strip().lower()
            if form_norm and mech.lower() == form_norm:
                return f"t1x_closed_shell_formula:{form_norm}"
            return _slugify_label(mech)

        return _slugify_label(mech) if ":" not in mech else ":".join(
            _slugify_label(part) for part in mech.split(":") if _slugify_label(part)
        )

    rid = reaction_id.strip()
    if rid:
        m_rid = re.match(r"^(BH9_\d{2})_", rid, flags=re.IGNORECASE)
        if m_rid:
            return m_rid.group(1).lower()
    return ""


@dataclass
class ReactionRecord:
    """Single elementary reaction or reactant-only discovery task with explicit electronic state.

    In single-ended inference and zero-label single-ended RLVR, ``strip_targets_for_single_ended()``
    MUST be called so ``p_coords_ang``, ``ts_coords_ang``, ``b_p``, ``p_elec_cond``, and reference
    barriers are strictly ``None``.
    """

    reaction_id: str
    dataset: str
    atomic_numbers: np.ndarray            # (N,) int32
    r_coords_ang: np.ndarray              # (N, 3) float64 CoM-centered
    charge: float
    uhf: int                              # multiplicity - 1
    b_r: np.ndarray | None = None         # (N, N) float32 reactant conserved BE matrix
    p_coords_ang: np.ndarray | None = None
    ts_coords_ang: np.ndarray | None = None
    b_p: np.ndarray | None = None
    mid_coords_ang: np.ndarray | None = None
    ref_barrier_fwd_kcal: float | None = None
    ref_barrier_rev_kcal: float | None = None
    mechanism_class: str = ""
    formula: str = ""
    reactant_graph_key: str = ""
    parent_group: str = ""
    r_elec_cond: np.ndarray | None = None  # (N, 4) float32 reactant-only [q_r, s_r, W_r, q_glob]
    p_elec_cond: np.ndarray | None = None  # (N, 4) float32 double-ended / train-symmetrization only
    r_energy_eh: float | None = None
    p_energy_eh: float | None = None
    n_components_r: int = 0                # connected components computed strictly from reactant R
    reaction_family: str = ""              # canonical normalized reaction family label
    quarantined: bool = False              # True if excluded from single-ended unimolecular track
    quarantine_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.charge, self.uhf = _validate_explicit_electronic_state(
            self.charge, self.uhf, context=f"ReactionRecord({self.reaction_id!r})"
        )

    @property
    def n_atoms(self) -> int:
        return int(len(self.atomic_numbers))

    @property
    def multiplicity(self) -> int:
        return int(self.uhf) + 1

    @property
    def reactant_mol(self) -> MoleculeInput:
        return MoleculeInput(self.atomic_numbers, self.r_coords_ang, self.charge, self.uhf)

    def ensure_reactant_metadata(
        self,
        *,
        covalent_scale: float = 1.25,
        force_recompute_be: bool = False,
    ) -> None:
        self.charge, self.uhf = _validate_explicit_electronic_state(
            self.charge, self.uhf, context=f"ReactionRecord({self.reaction_id!r})"
        )
        if not self.formula:
            self.formula = molecular_formula(self.atomic_numbers)
        if not self.parent_group:
            self.parent_group = self.formula
        adj_r = covalent_adjacency(self.atomic_numbers, self.r_coords_ang, scale=covalent_scale)
        self.n_components_r = count_connected_components(adj_r)
        if not self.reactant_graph_key:
            self.reactant_graph_key, _ = canonical_graph_key(
                self.atomic_numbers, adj_r, charge=self.charge, uhf=self.uhf
            )
        if not self.reaction_family:
            self.reaction_family = normalize_reaction_family(
                mechanism_class=self.mechanism_class,
                reaction_id=self.reaction_id,
                dataset=self.dataset,
                formula=self.formula,
            )
        existing_src = str(self.metadata.get("b_r_source", "")).strip()
        need_be = bool(force_recompute_be) or (self.b_r is None)
        if (not need_be) and self.b_r is not None and existing_src != "precomputed_t1x":
            if not is_valid_integer_be_matrix(self.atomic_numbers, self.b_r, charge=self.charge):
                need_be = True
        if need_be:
            smiles_raw = self.metadata.get("rsmi") or self.metadata.get("smiles")
            inchi_raw = self.metadata.get("rinchi") or self.metadata.get("inchi")
            smiles_r = str(smiles_raw).strip() if smiles_raw is not None else None
            inchi_r = str(inchi_raw).strip() if inchi_raw is not None else None
            b_kek, b_src = compute_kekule_be_matrix(
                self.atomic_numbers,
                coords_ang=self.r_coords_ang,
                adj=None,
                charge=self.charge,
                uhf=self.uhf,
                smiles=smiles_r or None,
                inchi=inchi_r or None,
                covalent_scale=covalent_scale,
            )
            self.b_r = b_kek.astype(np.float32)
            self.metadata["b_r_source"] = b_src
        elif not existing_src:
            self.metadata["b_r_source"] = "precomputed_exact"

    @property
    def midpoint_ang(self) -> np.ndarray:
        if self.mid_coords_ang is not None:
            return self.mid_coords_ang
        if self.p_coords_ang is None:
            return self.r_coords_ang.copy()
        self.mid_coords_ang = idpp_midpoint(self.r_coords_ang, self.p_coords_ang)
        return self.mid_coords_ang

    def strip_targets_for_single_ended(
        self,
        *,
        allow_quarantined: bool = False,
        require_unimolecular: bool = False,
        covalent_scale: float = 1.25,
    ) -> ReactionRecord:
        """Firewall copy removing all product, TS, barrier, and product-electronic fields.

        Raises ``ValueError`` if the record is quarantined (e.g. bimolecular CYCLO70 or
        product-aligned reactant synthesis) unless ``allow_quarantined=True``, or if
        ``require_unimolecular=True`` and reactant ``R`` does not have exactly 1 connected component.
        """
        self.ensure_reactant_metadata(covalent_scale=covalent_scale)
        if not allow_quarantined:
            bad_q, reason_q = _is_explicitly_quarantined_or_bimol_tagged(self)
            if bad_q:
                raise ValueError(
                    f"Refusing to expose quarantined record {self.reaction_id!r} to single-ended track: {reason_q}"
                )
        if require_unimolecular:
            n_comp = reactant_molecularity(
                self.atomic_numbers, self.r_coords_ang, covalent_scale=covalent_scale
            )
            if n_comp != 1:
                raise ValueError(
                    f"Refusing non-unimolecular record {self.reaction_id!r} (n_components_r={n_comp}) "
                    "in single-ended unimolecular track"
                )
        safe_meta = {
            k: v
            for k, v in self.metadata.items()
            if not str(k).lower().startswith(_TARGET_METADATA_PREFIXES)
        }
        return replace(
            self,
            p_coords_ang=None,
            ts_coords_ang=None,
            b_p=None,
            mid_coords_ang=None,
            ref_barrier_fwd_kcal=None,
            ref_barrier_rev_kcal=None,
            p_elec_cond=None,
            p_energy_eh=None,
            metadata=safe_meta,
        )

    def strip_ts_for_double_ended_rlvr(self) -> ReactionRecord:
        """Firewall copy for double-ended RLVR ablation removing TS and reference barriers."""
        self.ensure_reactant_metadata()
        safe_meta = {
            k: v
            for k, v in self.metadata.items()
            if not str(k).lower().startswith(_TS_ONLY_METADATA_PREFIXES)
        }
        return replace(
            self,
            ts_coords_ang=None,
            ref_barrier_fwd_kcal=None,
            ref_barrier_rev_kcal=None,
            metadata=safe_meta,
        )


def canonical_parent_formula(atomic_numbers: np.ndarray) -> str:
    """Charge- and spin-agnostic Hill-ordered parent molecular formula from reactant Z."""
    return molecular_formula(atomic_numbers)


def _is_explicitly_quarantined_or_bimol_tagged(rec: ReactionRecord) -> tuple[bool, str]:
    """Check explicit quarantine flags, product-aligned synthesis tags, or bimolecular metadata."""
    if rec.quarantined:
        return True, rec.quarantine_reason or "explicitly_quarantined"
    if bool(rec.metadata.get("quarantined", False)):
        return True, str(rec.metadata.get("quarantine_reason", "metadata_quarantined"))
    if bool(rec.metadata.get("product_aligned_reactant", False)):
        return True, QUARANTINE_BIMOL_PRODUCT_ALIGNED
    mech_l = rec.mechanism_class.lower()
    if "bimol" in mech_l:
        if rec.dataset.upper().startswith("CYCLO70") or rec.reaction_id.upper().startswith("CYCLO70"):
            return True, QUARANTINE_BIMOL_PRODUCT_ALIGNED
        return True, "bimolecular_mechanism_class"
    stoich_nr = rec.metadata.get("stoich_n_reactants")
    if stoich_nr is not None and int(stoich_nr) != 1:
        return True, f"bimolecular_stoichiometry_n_reactants={int(stoich_nr)}"
    return False, ""


def is_quarantined_record(
    rec: ReactionRecord,
    *,
    covalent_scale: float = 1.25,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if ``rec`` must be excluded from the single-ended unimolecular track.

    Molecularity is always recomputed strictly from reactant ``(atomic_numbers, r_coords_ang)``
    with zero access to product or TS coordinates.
    """
    bad, reason = _is_explicitly_quarantined_or_bimol_tagged(rec)
    if bad:
        return True, reason
    n_comp = reactant_molecularity(rec.atomic_numbers, rec.r_coords_ang, covalent_scale=covalent_scale)
    if n_comp != 1:
        return True, f"{QUARANTINE_NON_UNIMOLECULAR_REACTANT}={n_comp}"
    return False, ""


def molecular_formula(atomic_numbers: np.ndarray) -> str:
    """Hill-ordered molecular formula string."""
    counts = Counter(Z_TO_SYMBOL.get(int(z), f"Z{int(z)}") for z in atomic_numbers)
    parts: list[str] = []
    if "C" in counts:
        c_n = counts.pop("C")
        parts.append("C" if c_n == 1 else f"C{c_n}")
        if "H" in counts:
            h_n = counts.pop("H")
            parts.append("H" if h_n == 1 else f"H{h_n}")
    for sym in sorted(counts.keys()):
        n = counts[sym]
        parts.append(sym if n == 1 else f"{sym}{n}")
    return "".join(parts)


def read_refdata_xyz(path: Path) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Read an ``aoterodelaroza/refdata`` XYZ file with explicit charge and multiplicity on line 2.

    Supports both ``<charge> <mult>`` (BH9) and ``charge = <q> mult = <m>`` (CYCLO70/autodE).
    Raises ValueError if explicit charge/multiplicity cannot be parsed (never guesses defaults).
    """
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) < 3:
        raise ValueError(f"Malformed XYZ file {path}: fewer than 3 lines")
    n_at = int(raw_lines[0].strip())
    hdr_line = raw_lines[1].strip()
    hdr = hdr_line.split()
    m_kv = re.search(r"charge\s*=\s*([+-]?\d+)\D+mult\s*=\s*(\d+)", hdr_line, flags=re.IGNORECASE)
    if m_kv is not None:
        charge = float(int(m_kv.group(1)))
        mult = int(m_kv.group(2))
    elif len(hdr) >= 2 and re.fullmatch(r"[+-]?\d+", hdr[0]) and re.fullmatch(r"\d+", hdr[1]):
        charge = float(int(hdr[0]))
        mult = int(hdr[1])
    else:
        raise ValueError(f"Missing explicit charge/multiplicity header in {path}: {hdr_line!r}")
    if mult < 1:
        raise ValueError(f"Invalid multiplicity {mult} in {path}")
    uhf = mult - 1

    z_list: list[int] = []
    coords: list[list[float]] = []
    for ln in raw_lines[2 : 2 + n_at]:
        parts = ln.split()
        if len(parts) < 4:
            continue
        sym = parts[0].strip()
        if sym not in SYMBOL_TO_Z:
            raise ValueError(f"Unsupported element symbol {sym!r} in {path}")
        z_list.append(SYMBOL_TO_Z[sym])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(z_list) != n_at:
        raise ValueError(f"Expected {n_at} atoms in {path}, parsed {len(z_list)}")
    return np.asarray(z_list, dtype=np.int32), np.asarray(coords, dtype=np.float64), charge, uhf


_QCHEM_STATE_LINE_RE = re.compile(r"^([+-]?\d+)\s+(\d+)$")
_QCHEM_COORD_LINE_RE = re.compile(
    r"^\s*\d+\s+([A-Za-z]{1,2})\s+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s*$"
)


def _normalize_qchem_symbol(sym: str) -> int:
    clean = sym.strip().capitalize()
    if clean not in SYMBOL_TO_Z:
        raise ValueError(f"Unsupported element symbol {sym!r} in Q-Chem log")
    return int(SYMBOL_TO_Z[clean])


def _parse_qchem_coord_table(lines: list[str], start_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``<index> <sym> <x> <y> <z>`` rows starting at ``start_idx``."""
    z_list: list[int] = []
    coords: list[list[float]] = []
    i = start_idx
    n = len(lines)
    skipped = 0
    while i < n and skipped < 6:
        s = lines[i].strip()
        if _QCHEM_COORD_LINE_RE.match(lines[i]):
            break
        if not s or set(s) <= {"-", "=", "*"} or "ATOM" in s.upper():
            i += 1
            skipped += 1
            continue
        break
    while i < n:
        m = _QCHEM_COORD_LINE_RE.match(lines[i])
        if m is None:
            break
        z_list.append(_normalize_qchem_symbol(m.group(1)))
        coords.append(
            [
                float(m.group(2).replace("D", "e").replace("d", "e")),
                float(m.group(3).replace("D", "e").replace("d", "e")),
                float(m.group(4).replace("D", "e").replace("d", "e")),
            ]
        )
        i += 1
    if not z_list:
        raise ValueError("Empty coordinate block in Q-Chem log")
    return np.asarray(z_list, dtype=np.int32), np.asarray(coords, dtype=np.float64)


def parse_qchem_reactant_log(
    text: str,
    *,
    label: str = "<log>",
    allow_other_states: bool = False,
    sno_mae_tol_ang: float = 1.0e-3,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Parse explicit ``(charge, uhf)`` and converged geometry (Å) from a Q-Chem reactant log.

    Returns ``(atomic_numbers, coords_ang, charge, uhf)``.
    Raises ``ValueError`` (fail-closed) if:
    - no explicit ``$molecule`` ``<charge> <mult>`` line is found, or multiple explicit blocks
      disagree, or ``(charge, mult) != (0, 2)`` (unless ``allow_other_states=True``),
    - ``OPTIMIZATION CONVERGED`` is missing,
    - no converged ``Coordinates (Angstroms)`` (or verified ``Standard Nuclear Orientation``)
      geometry block can be parsed, or the two blocks disagree by more than ``sno_mae_tol_ang``.
    """
    lines = text.splitlines()
    n = len(lines)

    # 1. Explicit (charge, multiplicity) from all $molecule blocks
    explicit_states: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if lines[i].strip().lower() == "$molecule":
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j >= n:
                raise ValueError(f"{label}: truncated $molecule block at EOF")
            first = lines[j].strip()
            low = first.lower()
            if low == "read":
                if not explicit_states:
                    raise ValueError(f"{label}: '$molecule read' appeared before any explicit state")
            elif low == "$end":
                raise ValueError(f"{label}: empty $molecule block without charge/multiplicity")
            else:
                m = _QCHEM_STATE_LINE_RE.fullmatch(first)
                if m is None:
                    raise ValueError(
                        f"{label}: missing/malformed explicit charge/multiplicity in $molecule: {first!r}"
                    )
                chg_i = int(m.group(1))
                mult_i = int(m.group(2))
                if mult_i < 1:
                    raise ValueError(f"{label}: invalid multiplicity {mult_i}")
                explicit_states.append((chg_i, mult_i))
            i = j + 1
            continue
        i += 1

    if not explicit_states:
        raise ValueError(f"{label}: no explicit $molecule block found")
    unique_states = sorted(set(explicit_states))
    if len(unique_states) != 1:
        raise ValueError(f"{label}: inconsistent $molecule states in log: {unique_states}")
    chg_i, mult_i = unique_states[0]
    if not allow_other_states and (chg_i, mult_i) != (0, 2):
        raise ValueError(
            f"{label}: unexpected electronic state (charge={chg_i}, mult={mult_i}); "
            "expected (0, 2) (pass allow_other_states=True to override)"
        )
    uhf_i = mult_i - 1

    # 2. Require OPTIMIZATION CONVERGED (take last occurrence)
    conv_idxs = [idx for idx, ln in enumerate(lines) if "OPTIMIZATION CONVERGED" in ln]
    if not conv_idxs:
        raise ValueError(f"{label}: missing 'OPTIMIZATION CONVERGED'")
    last_conv = conv_idxs[-1]

    # 3. Parse Coordinates (Angstroms) immediately after last OPTIMIZATION CONVERGED
    coord_header_idx: int | None = None
    for idx in range(last_conv + 1, min(n, last_conv + 15)):
        s = lines[idx].strip()
        if "Coordinates (Angstroms)" in s and "Standard Nuclear Orientation" not in s:
            coord_header_idx = idx
            break

    z_conv: np.ndarray | None = None
    x_conv: np.ndarray | None = None
    if coord_header_idx is not None:
        z_conv, x_conv = _parse_qchem_coord_table(lines, coord_header_idx + 1)

    # 4. Find last Standard Nuclear Orientation (Angstroms) block AFTER last OPTIMIZATION CONVERGED
    sno_idxs = [idx for idx, ln in enumerate(lines) if "Standard Nuclear Orientation (Angstroms)" in ln]
    z_sno: np.ndarray | None = None
    x_sno: np.ndarray | None = None
    if sno_idxs and sno_idxs[-1] > last_conv:
        z_sno, x_sno = _parse_qchem_coord_table(lines, sno_idxs[-1] + 1)

    z_out: np.ndarray | None = None
    x_out: np.ndarray | None = None
    if z_conv is not None and x_conv is not None:
        if z_sno is not None and x_sno is not None:
            if not np.array_equal(z_conv, z_sno):
                raise ValueError(f"{label}: post-convergence SNO atom ordering/elements differ from Coordinates block")
            mae = distance_matrix_mae(x_conv, x_sno)
            if mae > sno_mae_tol_ang:
                raise ValueError(
                    f"{label}: post-convergence SNO geometry differs from Coordinates block (dist MAE={mae:.6f} Å)"
                )
        z_out, x_out = z_conv, x_conv
    elif z_sno is not None and x_sno is not None:
        z_out, x_out = z_sno, x_sno
    else:
        raise ValueError(f"{label}: no converged Coordinates (Angstroms) or post-convergence SNO block found")

    if (int(np.sum(z_out)) - int(chg_i)) % 2 != int(uhf_i) % 2:
        raise ValueError(
            f"{label}: electron-spin parity mismatch: sum(Z)={int(np.sum(z_out))}, "
            f"charge={chg_i}, uhf={uhf_i}"
        )
    return z_out, x_out, float(chg_i), uhf_i


def _expand_stoich_species(stoich: list[tuple[str, float]], *, sign: int) -> list[str] | None:
    """Expand integer stoichiometric entries of given sign (+1 or -1); return None if non-integer."""
    out: list[str] = []
    for species, coef in stoich:
        if (sign > 0 and coef > 0) or (sign < 0 and coef < 0):
            mag = abs(float(coef))
            k = int(round(mag))
            if k < 1 or abs(mag - k) > 1e-6:
                return None
            out.extend([species] * k)
    return out


def parse_din_reactions(din_path: Path) -> list[dict[str, Any]]:
    """Parse an ``aoterodelaroza/refdata`` ``.din`` file into reaction stoichiometry records."""
    raw_lines = [ln.strip() for ln in din_path.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in raw_lines if ln and not ln.startswith("#")]
    rxns: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        stoich: list[tuple[str, float]] = []
        while i < len(lines) and lines[i] != "0":
            coef = float(lines[i])
            i += 1
            if i >= len(lines):
                break
            species = lines[i]
            i += 1
            stoich.append((species, coef))
        if i >= len(lines):
            break
        i += 1  # consume "0"
        if i >= len(lines):
            break
        parts = lines[i].split(None, 1)
        i += 1
        ref_val = float(parts[0])
        label = parts[1].strip() if len(parts) > 1 else f"rxn_{len(rxns)}"
        rxns.append({"label": label, "ref_kcal_mol": ref_val, "stoichiometry": stoich})
    return rxns


def load_t1x_m0_records(
    npz_path: str | Path,
    *,
    split: str = "train",
    max_reactions: int | None = None,
    seed: int = 0,
) -> list[ReactionRecord]:
    """Load strictly split-isolated Transition1x records from ``t1x_m0_v1.npz``."""
    split_map = {"train": 0, "val": 1, "test": 2}
    if split not in split_map:
        raise ValueError(f"Unknown split {split!r}")
    sid = split_map[split]
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Transition1x cache not found at {path}")

    records: list[ReactionRecord] = []
    with np.load(path, allow_pickle=True) as d:
        n_atoms = np.asarray(d["n_atoms"], dtype=np.int64)
        atom_off = np.asarray(d["atom_off"], dtype=np.int64)
        pair_off = np.asarray(d["pair_off"], dtype=np.int64)
        z_all = np.asarray(d["z"], dtype=np.int32)
        x_r_all = np.asarray(d["x_r"], dtype=np.float64)
        x_ts_all = np.asarray(d["x_ts"], dtype=np.float64)
        x_p_all = np.asarray(d["x_p"], dtype=np.float64)
        b_r_all = np.asarray(d["b_r"], dtype=np.float32)
        b_p_all = np.asarray(d["b_p"], dtype=np.float32)
        energies = np.asarray(d["energies"], dtype=np.float64)
        splits = np.asarray(d["split"], dtype=np.int64)
        rxn_keys = d["rxn_key"]
        formulas = d["formula"]
        parent_ids = d["parent_id"] if "parent_id" in d.files else formulas

        indices = np.flatnonzero(splits == sid)
        if max_reactions is not None and len(indices) > max_reactions:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(indices, size=max_reactions, replace=False))

        for idx_np in indices:
            idx = int(idx_np)
            n = int(n_atoms[idx])
            a0, a1 = int(atom_off[idx]), int(atom_off[idx + 1])
            p0, p1 = int(pair_off[idx]), int(pair_off[idx + 1])
            z = z_all[a0:a1].copy()
            r_c = center_coords(x_r_all[a0:a1])
            p_al = center_coords(kabsch_align(x_p_all[a0:a1], r_c))
            ts_al = center_coords(kabsch_align(x_ts_all[a0:a1], r_c))
            b_r = b_r_all[p0:p1].reshape(n, n).copy()
            b_p = b_p_all[p0:p1].reshape(n, n).copy()
            e_r, e_ts, e_p = energies[idx]
            rec = ReactionRecord(
                reaction_id=f"T1x::{split}::{str(rxn_keys[idx])}",
                dataset=f"Transition1x_{split}",
                atomic_numbers=z,
                r_coords_ang=r_c,
                p_coords_ang=p_al,
                ts_coords_ang=ts_al,
                b_r=b_r,
                b_p=b_p,
                charge=0.0,
                uhf=0,
                ref_barrier_fwd_kcal=float((e_ts - e_r) * EV_TO_KCAL_MOL),
                ref_barrier_rev_kcal=float((e_ts - e_p) * EV_TO_KCAL_MOL),
                mechanism_class=str(formulas[idx]),
                formula=str(formulas[idx]),
                parent_group=str(parent_ids[idx]),
                metadata={"b_r_source": "precomputed_t1x"},
            )
            rec.ensure_reactant_metadata()
            records.append(rec)
    return records


def load_bh9_refdata_unimolecular(
    refdata_root: str | Path,
    *,
    max_atoms: int = 40,
    min_bond_overlap_f1: float = 0.75,
    open_shell_only: bool = False,
    covalent_scale: float = 1.25,
    include_quarantined: bool = False,
    quarantined_out: list[ReactionRecord] | None = None,
    family_taxonomy: str = "default",
) -> tuple[list[ReactionRecord], dict[str, int]]:
    """Parse unimolecular BH9 reactions from public ``aoterodelaroza/refdata``.

    Reactant molecularity is always verified strictly from reactant ``R`` coordinates
    (``n_components_r == 1``); non-unimolecular reactant complexes are quarantined rather
    than admitted to the main single-ended track.
    """
    root = Path(refdata_root)
    din_path = root / "10_din" / "bh9_bh.din"
    xyz_dir = root / "20_bh9"
    if not din_path.exists() or not xyz_dir.is_dir():
        raise FileNotFoundError(f"BH9 refdata not found under {root}")

    din_rows = parse_din_reactions(din_path)
    by_ts: dict[str, dict[str, tuple[str, float, str]]] = defaultdict(dict)
    stats: dict[str, int] = Counter()

    for row in din_rows:
        stoich = row["stoichiometry"]
        ts_list = _expand_stoich_species(stoich, sign=+1)
        end_list = _expand_stoich_species(stoich, sign=-1)
        if ts_list is None or end_list is None or len(ts_list) != 1 or len(end_list) != 1:
            stats["skipped_bimolecular"] += 1
            continue
        ts_name, end_name = ts_list[0], end_list[0]
        lbl = row["label"].lower()
        key = "fwd" if "forward" in lbl else ("rev" if "reverse" in lbl else None)
        if key is None:
            continue
        by_ts[ts_name][key] = (end_name, float(row["ref_kcal_mol"]), row["label"])

    records: list[ReactionRecord] = []
    for ts_name in sorted(by_ts.keys()):
        entry = by_ts[ts_name]
        if "fwd" not in entry or "rev" not in entry:
            stats["skipped_incomplete_pair"] += 1
            continue
        r_name, bar_fwd, lbl_fwd = entry["fwd"]
        p_name, bar_rev, _ = entry["rev"]
        r_p, p_p, ts_p = xyz_dir / f"{r_name}.xyz", xyz_dir / f"{p_name}.xyz", xyz_dir / f"{ts_name}.xyz"
        if not (r_p.exists() and p_p.exists() and ts_p.exists()):
            stats["skipped_missing_xyz"] += 1
            continue
        try:
            zr, pos_r, chg_r, uhf_r = read_refdata_xyz(r_p)
            zp, pos_p, chg_p, uhf_p = read_refdata_xyz(p_p)
            zts, pos_ts, chg_ts, uhf_ts = read_refdata_xyz(ts_p)
        except ValueError:
            stats["quarantined_missing_state_or_elem"] += 1
            continue
        if open_shell_only and uhf_r <= 0:
            stats["skipped_closed_shell"] += 1
            continue
        if len(zr) > max_atoms or sorted(zr.tolist()) != sorted(zp.tolist()):
            stats["skipped_size_or_formula"] += 1
            continue
        if (abs(chg_r - chg_ts) > 1e-6) or (abs(chg_p - chg_ts) > 1e-6) or (uhf_r != uhf_ts) or (uhf_p != uhf_ts):
            stats["skipped_state_mismatch"] += 1
            continue
        if min_interatomic_distance(pos_r) < 0.60 or min_interatomic_distance(pos_ts) < 0.60:
            stats["skipped_clash"] += 1
            continue

        parts = ts_name.split("_")
        mech_class = "_".join(parts[:2]) if len(parts) >= 2 else "BH9"
        mech_full = f"{mech_class}:{lbl_fwd}"
        r_c = center_coords(pos_r)
        adj_r = covalent_adjacency(zr, r_c, scale=covalent_scale)
        n_comp_r = count_connected_components(adj_r)
        if n_comp_r != 1:
            stats["quarantined_non_unimolecular_reactant"] += 1
            reason = f"{QUARANTINE_NON_UNIMOLECULAR_REACTANT}={n_comp_r}"
            if quarantined_out is not None or include_quarantined:
                q_rec = ReactionRecord(
                    reaction_id=ts_name,
                    dataset="BH9_refdata",
                    atomic_numbers=zr,
                    r_coords_ang=r_c,
                    charge=chg_r,
                    uhf=uhf_r,
                    mechanism_class=mech_full,
                    n_components_r=n_comp_r,
                    reaction_family=normalize_reaction_family(
                        mechanism_class=mech_full,
                        reaction_id=ts_name,
                        dataset="BH9_refdata",
                        taxonomy=family_taxonomy,
                    ),
                    quarantined=True,
                    quarantine_reason=reason,
                    metadata={"quarantined": True, "quarantine_reason": reason, "stoich_n_reactants": 1},
                )
                q_rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
                if quarantined_out is not None:
                    quarantined_out.append(q_rec)
                if include_quarantined:
                    records.append(q_rec)
            continue

        mapped_p = map_endpoints_wl(zr, pos_r, zp, pos_p)
        if mapped_p is None or mapped_p[1] < min_bond_overlap_f1:
            stats["skipped_mapping_low_f1"] += 1
            continue
        p_mapped = pos_p[mapped_p[0]]

        p_al = center_coords(kabsch_align(p_mapped, r_c))
        lin_mid = 0.5 * (r_c + p_al)
        mapped_ts = map_endpoints_wl(zr, lin_mid, zts, pos_ts)
        ts_al = (
            center_coords(kabsch_align(pos_ts[mapped_ts[0]], r_c))
            if (mapped_ts is not None and mapped_ts[1] >= 0.65)
            else None
        )

        b_r, b_r_src = compute_kekule_be_matrix(
            zr, coords_ang=r_c, adj=None, charge=chg_r, uhf=uhf_r, covalent_scale=covalent_scale
        )
        b_p, b_p_src = compute_kekule_be_matrix(
            zr, coords_ang=p_al, adj=None, charge=chg_r, uhf=uhf_r, covalent_scale=covalent_scale
        )
        rec = ReactionRecord(
            reaction_id=ts_name,
            dataset="BH9_refdata",
            atomic_numbers=zr,
            r_coords_ang=r_c,
            p_coords_ang=p_al,
            ts_coords_ang=ts_al,
            b_r=b_r.astype(np.float32),
            b_p=b_p.astype(np.float32),
            charge=chg_r,
            uhf=uhf_r,
            ref_barrier_fwd_kcal=bar_fwd,
            ref_barrier_rev_kcal=bar_rev,
            mechanism_class=mech_full,
            n_components_r=n_comp_r,
            reaction_family=normalize_reaction_family(
                mechanism_class=mech_full,
                reaction_id=ts_name,
                dataset="BH9_refdata",
                taxonomy=family_taxonomy,
            ),
            metadata={"stoich_n_reactants": 1, "b_r_source": b_r_src, "b_p_source": b_p_src},
        )
        rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
        records.append(rec)
        stats["kept"] += 1
    return records, dict(stats)


def load_bh9_refdata_reactants_single_ended(
    refdata_root: str | Path,
    *,
    max_atoms: int | None = None,
    open_shell_only: bool = True,
    covalent_scale: float = 1.25,
    quarantined_out: list[ReactionRecord] | None = None,
    family_taxonomy: str = "default",
) -> tuple[list[ReactionRecord], dict[str, int]]:
    """Load strictly reactant-only unimolecular BH9 entries (never reads P or TS XYZ files).

    Unlike :func:`load_bh9_refdata_unimolecular`, this does not perform product atom mapping or
    inspect product/TS geometries or reference barriers, avoiding mapping-F1 drops and enforcing
    the R-only single-ended firewall at ingestion time.
    """
    root = Path(refdata_root)
    din_path = root / "10_din" / "bh9_bh.din"
    xyz_dir = root / "20_bh9"
    if not din_path.exists() or not xyz_dir.is_dir():
        raise FileNotFoundError(f"BH9 refdata not found under {root}")

    din_rows = parse_din_reactions(din_path)
    fwd_by_ts: dict[str, tuple[str, str]] = {}
    stats: dict[str, int] = Counter()

    for row in din_rows:
        lbl = row["label"].lower()
        if "forward" not in lbl:
            continue
        stoich = row["stoichiometry"]
        ts_list = _expand_stoich_species(stoich, sign=+1)
        r_list = _expand_stoich_species(stoich, sign=-1)
        if ts_list is None or r_list is None or len(ts_list) != 1 or len(r_list) != 1:
            stats["quarantined_bimolecular_stoich"] += 1
            continue
        fwd_by_ts[ts_list[0]] = (r_list[0], row["label"])

    records: list[ReactionRecord] = []
    for ts_name in sorted(fwd_by_ts.keys()):
        r_name, lbl_fwd = fwd_by_ts[ts_name]
        r_p = xyz_dir / f"{r_name}.xyz"
        if not r_p.exists():
            stats["skipped_missing_xyz"] += 1
            continue
        try:
            zr, pos_r, chg_r, uhf_r = read_refdata_xyz(r_p)
        except ValueError:
            stats["quarantined_missing_state_or_elem"] += 1
            continue
        if open_shell_only and uhf_r <= 0:
            stats["skipped_closed_shell"] += 1
            continue
        if max_atoms is not None and len(zr) > max_atoms:
            stats["skipped_size"] += 1
            continue
        if min_interatomic_distance(pos_r) < 0.60:
            stats["skipped_clash"] += 1
            continue

        parts = ts_name.split("_")
        mech_class = "_".join(parts[:2]) if len(parts) >= 2 else "BH9"
        mech_full = f"{mech_class}:{lbl_fwd}"
        r_c = center_coords(pos_r)
        n_comp_r = reactant_molecularity(zr, r_c, covalent_scale=covalent_scale)
        fam = normalize_reaction_family(
            mechanism_class=mech_full,
            reaction_id=ts_name,
            dataset="BH9_refdata_single_ended",
            taxonomy=family_taxonomy,
        )
        if n_comp_r != 1:
            stats["quarantined_non_unimolecular_reactant"] += 1
            if quarantined_out is not None:
                reason = f"{QUARANTINE_NON_UNIMOLECULAR_REACTANT}={n_comp_r}"
                q_rec = ReactionRecord(
                    reaction_id=ts_name,
                    dataset="BH9_refdata_single_ended",
                    atomic_numbers=zr,
                    r_coords_ang=r_c,
                    charge=chg_r,
                    uhf=uhf_r,
                    mechanism_class=mech_full,
                    n_components_r=n_comp_r,
                    reaction_family=fam,
                    quarantined=True,
                    quarantine_reason=reason,
                    metadata={"quarantined": True, "quarantine_reason": reason, "stoich_n_reactants": 1},
                )
                q_rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
                quarantined_out.append(q_rec)
            continue

        rec = ReactionRecord(
            reaction_id=ts_name,
            dataset="BH9_refdata_single_ended",
            atomic_numbers=zr,
            r_coords_ang=r_c,
            charge=chg_r,
            uhf=uhf_r,
            mechanism_class=mech_full,
            n_components_r=n_comp_r,
            reaction_family=fam,
            metadata={"stoich_n_reactants": 1, "reactant_xyz": f"{r_name}.xyz"},
        )
        rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
        records.append(rec)
        stats["kept"] += 1
    return records, dict(stats)


def load_cyclo70_refdata(
    refdata_root: str | Path,
    *,
    max_atoms: int = 60,
    min_bond_overlap_f1: float = 0.78,
    include_bimolecular_quarantined: bool = False,
    quarantined_out: list[ReactionRecord] | None = None,
    covalent_scale: float = 1.25,
) -> tuple[list[ReactionRecord], dict[str, int]]:
    """Parse CYCLO70 reactions from ``aoterodelaroza/refdata`` with strict bimolecular quarantine.

    Milestone v3 quarantine (Issue #6 c2 / #10 item 5):
    - Bimolecular CYCLO70 entries (2 reactants) are **completely quarantined** out of the main
      single-ended track and are NEVER synthesized by Kabsch-aligning reactant fragments onto the
      product subgraph (which leaked product-implied relative orientation into ``r_coords_ang``).
    - By default, bimolecular entries are excluded from the returned ``records`` list and counted
      under ``stats["quarantined_bimolecular"]``. Passing ``quarantined_out`` captures them as
      explicitly flagged ``quarantined=True`` records with separated, non-product-aligned fragments
      (and ``p_coords_ang=ts_coords_ang=b_p=None``). Setting ``include_bimolecular_quarantined=True``
      additionally appends those quarantined records to ``records`` (they remain rejected by
      :meth:`ReactionRecord.strip_targets_for_single_ended` unless ``allow_quarantined=True``).
    - Explicit ``(charge, multiplicity)`` headers are always required; missing states are
      quarantined under ``stats["quarantined_missing_state_or_elem"]`` and never defaulted.
    """
    root = Path(refdata_root)
    din_path = root / "10_din" / "cyclo70_bh.din"
    xyz_dir = root / "20_cyclo70"
    if not din_path.exists() or not xyz_dir.is_dir():
        raise FileNotFoundError(f"CYCLO70 refdata not found under {root}")

    din_rows = parse_din_reactions(din_path)
    by_ts: dict[str, dict[str, tuple[list[str], float]]] = defaultdict(dict)
    stats: dict[str, int] = Counter()
    for row in din_rows:
        stoich = row["stoichiometry"]
        ts_list = _expand_stoich_species(stoich, sign=+1)
        end_list = _expand_stoich_species(stoich, sign=-1)
        if ts_list is None or end_list is None or len(ts_list) != 1 or not end_list:
            continue
        lbl = row["label"].lower()
        key = "fwd" if "forward" in lbl else ("rev" if "reverse" in lbl else None)
        if key is None:
            continue
        by_ts[ts_list[0]][key] = (end_list, float(row["ref_kcal_mol"]))

    records: list[ReactionRecord] = []
    for ts_name in sorted(by_ts.keys()):
        entry = by_ts[ts_name]
        if "fwd" not in entry or "rev" not in entry:
            stats["skipped_incomplete"] += 1
            continue
        r_names, bar_fwd = entry["fwd"]
        p_names, bar_rev = entry["rev"]
        if len(p_names) != 1 or len(r_names) not in (1, 2):
            stats["skipped_stoich"] += 1
            continue
        ts_p = xyz_dir / f"{ts_name}.xyz"
        p0_p = xyz_dir / f"{p_names[0]}.xyz"
        r_paths = [xyz_dir / f"{rn}.xyz" for rn in r_names]
        if not (ts_p.exists() and p0_p.exists() and all(rp.exists() for rp in r_paths)):
            stats["skipped_missing_xyz"] += 1
            continue

        try:
            zp, pp, chg_p, uhf_p = read_refdata_xyz(p0_p)
            zts, pts, chg_ts, uhf_ts = read_refdata_xyz(ts_p)
        except ValueError:
            stats["quarantined_missing_state_or_elem"] += 1
            continue
        if len(zp) > max_atoms or abs(chg_p - chg_ts) > 1e-6 or uhf_p != uhf_ts:
            stats["skipped_size_or_state"] += 1
            continue

        if len(r_paths) == 2:
            try:
                zr0, pr0, chg0, uhf0 = read_refdata_xyz(r_paths[0])
                zr1, pr1, chg1, uhf1 = read_refdata_xyz(r_paths[1])
            except ValueError:
                stats["quarantined_missing_state_or_elem"] += 1
                continue
            if abs((chg0 + chg1) - chg_ts) > 1e-6 or (uhf0 + uhf1) != uhf_ts:
                stats["skipped_state"] += 1
                continue
            zr = np.concatenate([zr0, zr1])
            if sorted(zr.tolist()) != sorted(zp.tolist()):
                stats["skipped_mapping"] += 1
                continue
            stats["quarantined_bimolecular"] += 1
            if quarantined_out is not None or include_bimolecular_quarantined:
                # Strictly NO product-subgraph Kabsch alignment: keep fragments rigidly separated.
                pr_sep = center_coords(
                    np.concatenate(
                        [center_coords(pr0), center_coords(pr1) + np.array([[0.0, 0.0, 20.0]])],
                        axis=0,
                    )
                )
                n_comp_r = reactant_molecularity(zr, pr_sep, covalent_scale=covalent_scale)
                q_rec = ReactionRecord(
                    reaction_id=f"CYCLO70::{ts_name}",
                    dataset="CYCLO70_refdata",
                    atomic_numbers=zr,
                    r_coords_ang=pr_sep,
                    charge=chg_ts,
                    uhf=uhf_ts,
                    mechanism_class="cycloaddition_bimol",
                    n_components_r=n_comp_r,
                    reaction_family="cycloaddition_bimol",
                    quarantined=True,
                    quarantine_reason=QUARANTINE_BIMOL_CYCLO70,
                    metadata={
                        "quarantined": True,
                        "quarantine_reason": QUARANTINE_BIMOL_CYCLO70,
                        "stoich_n_reactants": 2,
                        "product_aligned_reactant": False,
                        "reactant_names": list(r_names),
                        "product_names": list(p_names),
                    },
                )
                q_rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
                if quarantined_out is not None:
                    quarantined_out.append(q_rec)
                if include_bimolecular_quarantined:
                    records.append(q_rec)
            continue

        try:
            zr0, pr0, chg_r, uhf_r = read_refdata_xyz(r_paths[0])
        except ValueError:
            stats["quarantined_missing_state_or_elem"] += 1
            continue
        if abs(chg_r - chg_ts) > 1e-6 or uhf_r != uhf_ts:
            stats["skipped_state"] += 1
            continue
        n_comp_r = reactant_molecularity(zr0, pr0, covalent_scale=covalent_scale)
        if n_comp_r != 1:
            stats["quarantined_non_unimolecular_reactant"] += 1
            if quarantined_out is not None or include_bimolecular_quarantined:
                reason = f"{QUARANTINE_NON_UNIMOLECULAR_REACTANT}={n_comp_r}"
                q_rec = ReactionRecord(
                    reaction_id=f"CYCLO70::{ts_name}",
                    dataset="CYCLO70_refdata",
                    atomic_numbers=zr0,
                    r_coords_ang=center_coords(pr0),
                    charge=chg_r,
                    uhf=uhf_r,
                    mechanism_class="cycloaddition_unimol",
                    n_components_r=n_comp_r,
                    reaction_family="cycloaddition_unimol",
                    quarantined=True,
                    quarantine_reason=reason,
                    metadata={
                        "quarantined": True,
                        "quarantine_reason": reason,
                        "stoich_n_reactants": 1,
                        "product_aligned_reactant": False,
                    },
                )
                q_rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
                if quarantined_out is not None:
                    quarantined_out.append(q_rec)
                if include_bimolecular_quarantined:
                    records.append(q_rec)
            continue

        mapped = map_endpoints_wl(zp, pp, zr0, pr0, n_refine=6)
        if mapped is None or mapped[1] < min_bond_overlap_f1:
            stats["skipped_mapping"] += 1
            continue
        r_complex = pr0[mapped[0]]
        mech_cls = "cycloaddition_unimol"

        m_ts = map_endpoints_wl(zp, pp, zts, pts, n_refine=6)
        r_c = center_coords(r_complex)
        p_al = center_coords(kabsch_align(pp, r_c))
        ts_al = (
            center_coords(kabsch_align(pts[m_ts[0]], r_c))
            if (m_ts is not None and m_ts[1] >= 0.70)
            else None
        )
        adj_r = covalent_adjacency(zp, r_c, scale=covalent_scale)
        b_r, b_r_src = compute_kekule_be_matrix(
            zp, coords_ang=r_c, adj=None, charge=chg_ts, uhf=uhf_ts, covalent_scale=covalent_scale
        )
        b_p, b_p_src = compute_kekule_be_matrix(
            zp, coords_ang=p_al, adj=None, charge=chg_ts, uhf=uhf_ts, covalent_scale=covalent_scale
        )
        rec = ReactionRecord(
            reaction_id=f"CYCLO70::{ts_name}",
            dataset="CYCLO70_refdata",
            atomic_numbers=zp,
            r_coords_ang=r_c,
            p_coords_ang=p_al,
            ts_coords_ang=ts_al,
            b_r=b_r.astype(np.float32),
            b_p=b_p.astype(np.float32),
            charge=chg_ts,
            uhf=uhf_ts,
            ref_barrier_fwd_kcal=bar_fwd,
            ref_barrier_rev_kcal=bar_rev,
            mechanism_class=mech_cls,
            n_components_r=count_connected_components(adj_r),
            reaction_family=mech_cls,
            metadata={
                "stoich_n_reactants": 1,
                "product_aligned_reactant": False,
                "b_r_source": b_r_src,
                "b_p_source": b_p_src,
            },
        )
        rec.ensure_reactant_metadata(covalent_scale=covalent_scale)
        records.append(rec)
        stats["kept"] += 1
    return records, dict(stats)


def split_zero_overlap_by_reactant_and_formula(
    records: list[ReactionRecord],
    *,
    pool_fraction: float = 0.45,
    seed: int = 20261214,
) -> tuple[list[ReactionRecord], list[ReactionRecord]]:
    """Deterministic zero-leakage split grouping by formula (guarantees 0 ID/graph/formula overlap)."""
    for r in records:
        r.ensure_reactant_metadata()
    by_formula: dict[str, list[ReactionRecord]] = defaultdict(list)
    for r in records:
        by_formula[r.formula].append(r)

    buckets: dict[str, list[str]] = defaultdict(list)
    for form, grp in sorted(by_formula.items()):
        if any(r.uhf > 0 for r in grp):
            buckets["open_shell"].append(form)
        elif any(abs(r.charge) > 0.5 for r in grp):
            buckets["charged"].append(form)
        else:
            buckets["neutral_closed"].append(form)

    rng = np.random.default_rng(seed)
    pool: list[ReactionRecord] = []
    blind: list[ReactionRecord] = []
    for b_name in sorted(buckets.keys()):
        forms = list(buckets[b_name])
        rng.shuffle(forms)
        target_pool = max(1, int(round(len(forms) * pool_fraction))) if len(forms) >= 2 else 0
        for idx, form in enumerate(forms):
            if idx < target_pool:
                pool.extend(by_formula[form])
            else:
                blind.extend(by_formula[form])
    return pool, blind


def audit_zero_overlap(
    pool_records: list[ReactionRecord],
    blind_records: list[ReactionRecord],
) -> dict[str, Any]:
    """Audit strict zero overlap across reaction_id, reactant_graph_key, and formula."""
    for r in pool_records + blind_records:
        r.ensure_reactant_metadata()
    id_overlap = sorted({r.reaction_id for r in pool_records} & {r.reaction_id for r in blind_records})
    graph_overlap = sorted(
        {r.reactant_graph_key for r in pool_records} & {r.reactant_graph_key for r in blind_records}
    )
    formula_overlap = sorted({r.formula for r in pool_records} & {r.formula for r in blind_records})
    return {
        "n_pool": len(pool_records),
        "n_blind": len(blind_records),
        "reaction_id_overlap": len(id_overlap),
        "reactant_graph_overlap": len(graph_overlap),
        "formula_overlap": len(formula_overlap),
        "zero_leakage_pass": (len(id_overlap) == 0 and len(graph_overlap) == 0 and len(formula_overlap) == 0),
        "overlapping_formulas_sample": formula_overlap[:10],
    }


def _extract_reactant_audit_keys(
    rec: ReactionRecord,
    *,
    family_taxonomy: str = "default",
    covalent_scale: float = 1.25,
) -> dict[str, Any]:
    """Compute reactant-only audit keys (zero access to product, TS, or reference barriers)."""
    rid = rec.reaction_id.strip()
    adj_r = covalent_adjacency(rec.atomic_numbers, rec.r_coords_ang, scale=covalent_scale)
    n_comp_r = count_connected_components(adj_r)
    topo_key = canonical_reactant_topology_key(rec.atomic_numbers, adj_r)
    state_graph_key, _ = canonical_graph_key(
        rec.atomic_numbers, adj_r, charge=rec.charge, uhf=rec.uhf
    )
    stored_graph_key = rec.reactant_graph_key.strip()
    parent_formula = canonical_parent_formula(rec.atomic_numbers)
    stored_formula = rec.formula.strip()
    formula_mismatch = bool(stored_formula and stored_formula != parent_formula)
    family = normalize_reaction_family(
        rec.reaction_family,
        mechanism_class=rec.mechanism_class,
        reaction_id=rid,
        dataset=rec.dataset,
        formula=parent_formula,
        taxonomy=family_taxonomy,
    )
    explicit_q, explicit_reason = _is_explicitly_quarantined_or_bimol_tagged(rec)
    is_bimol = bool(explicit_q and ("bimol" in explicit_reason or "stoichiometry" in explicit_reason)) or (n_comp_r != 1)
    return {
        "reaction_id": rid,
        "n_atoms": int(len(rec.atomic_numbers)),
        "elements": sorted({int(z) for z in rec.atomic_numbers}),
        "charge": float(rec.charge),
        "uhf": int(rec.uhf),
        "n_components_r": n_comp_r,
        "topology_key": topo_key,
        "state_graph_key": state_graph_key,
        "stored_graph_key": stored_graph_key,
        "parent_formula": parent_formula,
        "formula_mismatch": formula_mismatch,
        "family": family,
        "is_quarantined": bool(explicit_q),
        "quarantine_reason": explicit_reason,
        "is_bimolecular": bool(is_bimol),
    }


def audit_four_way_zero_overlap(
    world_a: list[ReactionRecord],
    world_b: list[ReactionRecord],
    world_c: list[ReactionRecord],
    dev_radicals: list[ReactionRecord],
    *,
    family_taxonomy: str = "default",
    require_non_empty_splits: tuple[str, ...] = ("world_b", "world_c", "dev_hypothesis_radicals"),
    require_unimolecular_splits: tuple[str, ...] = ("world_b", "world_c", "dev_hypothesis_radicals"),
    require_open_shell_splits: tuple[str, ...] = ("world_b", "world_c", "dev_hypothesis_radicals"),
    covalent_scale: float = 1.25,
) -> dict[str, Any]:
    """Hard 4-way zero-overlap audit across World A, World B, World C, and dev_hypothesis_radicals.

    Checks all 6 unordered split pairs for strictly zero overlap on:
    1. Reaction ID (``reaction_id``)
    2. Canonical reactant graph (both RDKit-independent charge/spin-agnostic WL-4
       ``canonical_reactant_topology_key`` recomputed strictly from ``(Z, adj_R)``,
       state-aware ``canonical_graph_key``, and stored ``reactant_graph_key``)
    3. Parent molecular formula (charge- and spin-agnostic Hill formula recomputed from ``Z``)
    4. Reaction family (normalized via ``normalize_reaction_family``)
    Plus:
    5. Zero bimolecular (``n_components_r != 1`` or bimolecular-tagged) and zero quarantined
       records in required splits, and 100% open-shell (``uhf > 0``) in required splits.
    """
    named_splits: list[tuple[str, list[ReactionRecord]]] = [
        ("world_a", list(world_a)),
        ("world_b", list(world_b)),
        ("world_c", list(world_c)),
        ("dev_hypothesis_radicals", list(dev_radicals)),
    ]

    extracted: dict[str, list[dict[str, Any]]] = {}
    key_sets: dict[str, dict[str, set[str]]] = {}
    split_summaries: dict[str, dict[str, Any]] = {}
    invalid_state_total = 0

    for name, recs in named_splits:
        rows: list[dict[str, Any]] = []
        id_counts: Counter[str] = Counter()
        topo_set: set[str] = set()
        state_g_set: set[str] = set()
        stored_g_set: set[str] = set()
        form_set: set[str] = set()
        fam_counts: Counter[str] = Counter()
        elems: set[int] = set()
        n_open = 0
        n_closed = 0
        n_charged = 0
        n_bimol = 0
        n_quar = 0
        n_missing_fam = 0
        n_form_mismatch = 0
        n_invalid_state = 0
        n_empty_id = 0
        n_atoms_list: list[int] = []

        for rec in recs:
            try:
                _validate_explicit_electronic_state(rec.charge, rec.uhf, context=f"{name}:{rec.reaction_id!r}")
            except ValueError:
                n_invalid_state += 1
                invalid_state_total += 1
                continue
            info = _extract_reactant_audit_keys(
                rec, family_taxonomy=family_taxonomy, covalent_scale=covalent_scale
            )
            rows.append(info)
            rid = info["reaction_id"]
            if rid:
                id_counts[rid] += 1
            else:
                n_empty_id += 1
            topo_set.add(info["topology_key"])
            state_g_set.add(info["state_graph_key"])
            if info["stored_graph_key"]:
                stored_g_set.add(info["stored_graph_key"])
            form_set.add(info["parent_formula"])
            if info["family"]:
                fam_counts[info["family"]] += 1
            else:
                n_missing_fam += 1
            if info["formula_mismatch"]:
                n_form_mismatch += 1
            if info["uhf"] > 0:
                n_open += 1
            else:
                n_closed += 1
            if abs(info["charge"]) > 0.5:
                n_charged += 1
            if info["is_bimolecular"]:
                n_bimol += 1
            if info["is_quarantined"]:
                n_quar += 1
            elems.update(info["elements"])
            n_atoms_list.append(info["n_atoms"])

        dup_ids = sorted(rid for rid, cnt in id_counts.items() if cnt > 1)
        extracted[name] = rows
        key_sets[name] = {
            "ids": set(id_counts.keys()),
            "topology": topo_set,
            "state_graph": state_g_set,
            "stored_graph": stored_g_set,
            "formula": form_set,
            "family": set(fam_counts.keys()),
        }
        fam_top = dict(sorted(fam_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:50])
        split_summaries[name] = {
            "n_records": len(recs),
            "n_unique_ids": len(id_counts),
            "duplicate_reaction_ids": len(dup_ids),
            "duplicate_ids_sample": dup_ids[:10],
            "n_empty_ids": n_empty_id,
            "n_unique_topology_keys": len(topo_set),
            "n_unique_parent_formulas": len(form_set),
            "n_unique_families": len(fam_counts),
            "n_open_shell": n_open,
            "n_closed_shell": n_closed,
            "n_charged": n_charged,
            "n_bimolecular": n_bimol,
            "n_quarantined": n_quar,
            "n_missing_family": n_missing_fam,
            "n_formula_mismatch": n_form_mismatch,
            "n_invalid_state": n_invalid_state,
            "n_atoms_range": [min(n_atoms_list), max(n_atoms_list)] if n_atoms_list else None,
            "elements": sorted(elems),
            "families_counts_top": fam_top,
        }

    pairwise: dict[str, dict[str, Any]] = {}
    names = [n for n, _ in named_splits]
    failures: list[str] = []
    all_id_ok = True
    all_graph_ok = True
    all_form_ok = True
    all_fam_ok = True

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            ka, kb = key_sets[na], key_sets[nb]
            id_ov = sorted(ka["ids"] & kb["ids"])
            topo_ov = sorted(ka["topology"] & kb["topology"])
            state_g_ov = sorted(ka["state_graph"] & kb["state_graph"])
            stored_g_ov = sorted(ka["stored_graph"] & kb["stored_graph"])
            graph_ov_count = max(len(topo_ov), len(state_g_ov), len(stored_g_ov))
            form_ov = sorted(ka["formula"] & kb["formula"])
            fam_ov = sorted(ka["family"] & kb["family"])
            pair_ok = (len(id_ov) == 0 and graph_ov_count == 0 and len(form_ov) == 0 and len(fam_ov) == 0)
            pair_key = f"{na}__vs__{nb}"
            pairwise[pair_key] = {
                "n_left": split_summaries[na]["n_records"],
                "n_right": split_summaries[nb]["n_records"],
                "reaction_id_overlap": len(id_ov),
                "overlapping_ids_sample": id_ov[:10],
                "reactant_topology_overlap": len(topo_ov),
                "reactant_state_graph_overlap": len(state_g_ov),
                "stored_reactant_graph_overlap": len(stored_g_ov),
                "reactant_graph_overlap": graph_ov_count,
                "overlapping_graph_keys_sample": (topo_ov or state_g_ov or stored_g_ov)[:10],
                "parent_formula_overlap": len(form_ov),
                "overlapping_formulas_sample": form_ov[:10],
                "reaction_family_overlap": len(fam_ov),
                "overlapping_families_sample": fam_ov[:10],
                "zero_overlap_pass": pair_ok,
            }
            if id_ov:
                all_id_ok = False
                failures.append(f"{pair_key}: reaction_id_overlap={len(id_ov)} (e.g. {id_ov[:3]})")
            if graph_ov_count > 0:
                all_graph_ok = False
                failures.append(
                    f"{pair_key}: reactant_graph_overlap={graph_ov_count} "
                    f"(topo={len(topo_ov)}, state={len(state_g_ov)}, stored={len(stored_g_ov)})"
                )
            if form_ov:
                all_form_ok = False
                failures.append(f"{pair_key}: parent_formula_overlap={len(form_ov)} (e.g. {form_ov[:3]})")
            if fam_ov:
                all_fam_ok = False
                failures.append(f"{pair_key}: reaction_family_overlap={len(fam_ov)} (e.g. {fam_ov[:3]})")

    zero_bimol_ok = True
    zero_quar_ok = True
    for s_name in require_unimolecular_splits:
        ss = split_summaries[s_name]
        if ss["n_bimolecular"] > 0:
            zero_bimol_ok = False
            failures.append(f"{s_name}: n_bimolecular={ss['n_bimolecular']}")
        if ss["n_quarantined"] > 0:
            zero_quar_ok = False
            failures.append(f"{s_name}: n_quarantined={ss['n_quarantined']}")

    all_open_ok = True
    for s_name in require_open_shell_splits:
        ss = split_summaries[s_name]
        if ss["n_closed_shell"] > 0:
            all_open_ok = False
            failures.append(f"{s_name}: n_closed_shell={ss['n_closed_shell']} (expected uhf > 0)")

    zero_dup_ok = True
    zero_missing_fam_ok = True
    zero_form_mismatch_ok = True
    for s_name in names:
        ss = split_summaries[s_name]
        if ss["duplicate_reaction_ids"] > 0 or ss["n_empty_ids"] > 0:
            zero_dup_ok = False
            failures.append(
                f"{s_name}: duplicate_ids={ss['duplicate_reaction_ids']}, empty_ids={ss['n_empty_ids']}"
            )
    for s_name in require_unimolecular_splits:
        ss = split_summaries[s_name]
        if ss["n_missing_family"] > 0:
            zero_missing_fam_ok = False
            failures.append(f"{s_name}: n_missing_family={ss['n_missing_family']}")
        if ss["n_formula_mismatch"] > 0:
            zero_form_mismatch_ok = False
            failures.append(f"{s_name}: n_formula_mismatch={ss['n_formula_mismatch']}")

    all_non_empty_ok = True
    for s_name in require_non_empty_splits:
        if split_summaries[s_name]["n_records"] == 0:
            all_non_empty_ok = False
            failures.append(f"{s_name}: empty split (n_records=0)")

    zero_invalid_state_ok = invalid_state_total == 0
    if not zero_invalid_state_ok:
        failures.append(f"invalid_electronic_states={invalid_state_total}")

    checks = {
        "all_pairwise_zero_id_overlap": all_id_ok,
        "all_pairwise_zero_graph_overlap": all_graph_ok,
        "all_pairwise_zero_formula_overlap": all_form_ok,
        "all_pairwise_zero_family_overlap": all_fam_ok,
        "zero_bimolecular_in_required_splits": zero_bimol_ok,
        "zero_quarantined_in_required_splits": zero_quar_ok,
        "all_open_shell_in_required_splits": all_open_ok,
        "zero_duplicate_ids_within_splits": zero_dup_ok,
        "zero_missing_families_in_required_splits": zero_missing_fam_ok,
        "zero_formula_mismatches_in_required_splits": zero_form_mismatch_ok,
        "zero_invalid_electronic_states": zero_invalid_state_ok,
        "all_required_splits_non_empty": all_non_empty_ok,
    }
    return {
        "schema": "rxnrlvr-four-way-audit/v1",
        "family_taxonomy": family_taxonomy,
        "covalent_scale": covalent_scale,
        "splits": split_summaries,
        "pairwise": pairwise,
        "checks": checks,
        "failures": failures,
        "zero_leakage_pass": bool(all(checks.values())),
    }


def split_radical_worlds(
    candidates: list[ReactionRecord],
    *,
    world_a: list[ReactionRecord],
    dev_radicals: list[ReactionRecord],
    world_b_fraction: float = 0.50,
    seed: int = 20261218,
    family_taxonomy: str = "default",
    covalent_scale: float = 1.25,
    max_atoms: int | None = None,
    forbidden_world_c_ids: set[str] | frozenset[str] = frozenset(),
    drop_forbidden_world_c: bool = False,
    force_world_b_families: set[str] | frozenset[str] = frozenset(),
    force_world_c_families: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[ReactionRecord], list[ReactionRecord], dict[str, list[str]]]:
    """Deterministically partition unimolecular open-shell radicals into ``(world_b, world_c)``.

    First filters out per-record collisions with ``world_a`` or ``dev_radicals`` (and, when
    ``drop_forbidden_world_c=True``, IDs in ``forbidden_world_c_ids``) so a single formula-colliding
    or dropped record does not transitively wipe out clean same-family siblings. Then builds
    union-find equivalence clusters across ``(reaction_id, topology_key, state_graph_key,
    stored_graph_key, parent_formula, reaction_family)`` over the surviving candidates so no
    surviving pair sharing any key can ever be split across World B and World C (guaranteeing
    strict 4-way zero overlap). When ``drop_forbidden_world_c=False``, any surviving cluster
    containing an ID in ``forbidden_world_c_ids`` (e.g. ``v2`` ``bh9_rl_pool``) is constrained to
    World B (or excluded if forced into World C).
    """
    excluded: dict[str, list[str]] = defaultdict(list)
    dev_id_set = {r.reaction_id.strip() for r in dev_radicals}
    forbid_c_set = {str(x).strip() for x in forbidden_world_c_ids if str(x).strip()}

    def _collect_blocked(recs: list[ReactionRecord]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {
            "ids": set(),
            "topology": set(),
            "state_graph": set(),
            "stored_graph": set(),
            "formula": set(),
            "family": set(),
        }
        for rec in recs:
            info = _extract_reactant_audit_keys(
                rec, family_taxonomy=family_taxonomy, covalent_scale=covalent_scale
            )
            if info["reaction_id"]:
                out["ids"].add(info["reaction_id"])
            out["topology"].add(info["topology_key"])
            out["state_graph"].add(info["state_graph_key"])
            if info["stored_graph_key"]:
                out["stored_graph"].add(info["stored_graph_key"])
            out["formula"].add(info["parent_formula"])
            if info["family"]:
                out["family"].add(info["family"])
        return out

    blocked_a = _collect_blocked(world_a)
    blocked_dev = _collect_blocked(dev_radicals)

    def _collides(info: dict[str, Any], blocked: dict[str, set[str]]) -> list[str]:
        hits: list[str] = []
        if info["reaction_id"] in blocked["ids"]:
            hits.append("id")
        if info["topology_key"] in blocked["topology"]:
            hits.append("topology")
        if info["state_graph_key"] in blocked["state_graph"]:
            hits.append("state_graph")
        if info["stored_graph_key"] and info["stored_graph_key"] in blocked["stored_graph"]:
            hits.append("stored_graph")
        if info["parent_formula"] in blocked["formula"]:
            hits.append("formula")
        if info["family"] in blocked["family"]:
            hits.append("family")
        return hits

    seen_ids: set[str] = set()
    kept_items: list[tuple[ReactionRecord, dict[str, Any]]] = []
    for rec in sorted(candidates, key=lambda r: (r.reaction_id.strip(), r.dataset)):
        rid = rec.reaction_id.strip()
        if not rid:
            excluded["empty_reaction_id"].append("<empty>")
            continue
        if rid in dev_id_set:
            excluded["assigned_to_dev_hypothesis_radicals"].append(rid)
            continue
        if rid in seen_ids:
            excluded["duplicate_reaction_id"].append(rid)
            continue
        seen_ids.add(rid)
        try:
            _validate_explicit_electronic_state(rec.charge, rec.uhf, context=rid)
        except ValueError:
            excluded["invalid_electronic_state"].append(rid)
            continue
        if rec.uhf <= 0:
            excluded["closed_shell_uhf_eq_0"].append(rid)
            continue
        if max_atoms is not None and rec.n_atoms > max_atoms:
            excluded["exceeds_max_atoms"].append(rid)
            continue
        bad_q, reason_q = is_quarantined_record(rec, covalent_scale=covalent_scale)
        if bad_q:
            excluded[f"quarantined:{reason_q}"].append(rid)
            continue
        info = _extract_reactant_audit_keys(
            rec, family_taxonomy=family_taxonomy, covalent_scale=covalent_scale
        )
        if not info["family"]:
            excluded["missing_reaction_family"].append(rid)
            continue
        hit_a = sorted(_collides(info, blocked_a))
        if hit_a:
            excluded[f"overlap_world_a:{'+'.join(hit_a)}"].append(rid)
            continue
        hit_dev = sorted(_collides(info, blocked_dev))
        if hit_dev:
            excluded[f"overlap_dev:{'+'.join(hit_dev)}"].append(rid)
            continue
        if drop_forbidden_world_c and rid in forbid_c_set:
            excluded["forbidden_world_c_dropped"].append(rid)
            continue
        kept_items.append((rec, info))

    n_kept = len(kept_items)
    parent = list(range(n_kept))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    key_owner: dict[tuple[str, str], int] = {}
    for idx, (_rec, info) in enumerate(kept_items):
        tokens = [
            ("id", info["reaction_id"]),
            ("topo", info["topology_key"]),
            ("state_g", info["state_graph_key"]),
            ("formula", info["parent_formula"]),
            ("family", info["family"]),
        ]
        if info["stored_graph_key"]:
            tokens.append(("stored_g", info["stored_graph_key"]))
        for tok in tokens:
            prev = key_owner.get(tok)
            if prev is None:
                key_owner[tok] = idx
            else:
                _union(prev, idx)

    clusters_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_kept):
        clusters_map[_find(idx)].append(idx)

    force_b_norm = {
        normalize_reaction_family(f, taxonomy=family_taxonomy) for f in force_world_b_families if f.strip()
    }
    force_c_norm = {
        normalize_reaction_family(f, taxonomy=family_taxonomy) for f in force_world_c_families if f.strip()
    }
    if force_b_norm & force_c_norm:
        raise ValueError(
            f"Conflicting forced family assignment across World B and World C: {sorted(force_b_norm & force_c_norm)}"
        )

    b_only_clusters: list[tuple[str, list[ReactionRecord]]] = []
    c_only_clusters: list[tuple[str, list[ReactionRecord]]] = []
    free_clusters: list[tuple[str, list[ReactionRecord]]] = []

    for root_idx in sorted(clusters_map.keys()):
        idxs = clusters_map[root_idx]
        recs_c = [kept_items[i][0] for i in idxs]
        ids_c = [kept_items[i][1]["reaction_id"] for i in idxs]
        fams_c = {kept_items[i][1]["family"] for i in idxs}
        cluster_key = min(ids_c)
        has_forbid_c = any(rid in forbid_c_set for rid in ids_c)
        in_force_b = bool(fams_c & force_b_norm)
        in_force_c = bool(fams_c & force_c_norm)
        if in_force_b and in_force_c:
            raise ValueError(
                f"Equivalence cluster {cluster_key!r} bridges both forced World B and forced World C "
                f"families: {sorted(fams_c)}"
            )
        if has_forbid_c:
            if in_force_c:
                for rid in ids_c:
                    excluded["forbidden_world_c_conflicts_with_forced_world_c"].append(rid)
            else:
                b_only_clusters.append((cluster_key, recs_c))
        elif in_force_b:
            b_only_clusters.append((cluster_key, recs_c))
        elif in_force_c:
            c_only_clusters.append((cluster_key, recs_c))
        else:
            free_clusters.append((cluster_key, recs_c))

    world_b: list[ReactionRecord] = []
    world_c: list[ReactionRecord] = []
    for _ck, recs_c in sorted(b_only_clusters, key=lambda kv: kv[0]):
        world_b.extend(recs_c)
    for _ck, recs_c in sorted(c_only_clusters, key=lambda kv: kv[0]):
        world_c.extend(recs_c)

    # Deterministic shuffled greedy assignment by cluster size descending (largest-first balancing).
    rng = np.random.default_rng(seed)
    free_sorted = sorted(free_clusters, key=lambda kv: kv[0])
    perm = rng.permutation(len(free_sorted)).tolist() if free_sorted else []
    free_shuffled = [free_sorted[i] for i in perm]
    free_shuffled.sort(key=lambda kv: -len(kv[1]))

    frac = float(np.clip(world_b_fraction, 0.0, 1.0))
    total_eligible = len(world_b) + len(world_c) + sum(len(r) for _, r in free_shuffled)
    target_b = int(round(total_eligible * frac))

    for _ck, recs_c in free_shuffled:
        # Prefer filling World C if it is currently empty and World B already has records.
        if not world_c and world_b and frac < 1.0:
            world_c.extend(recs_c)
        elif not world_b and world_c and frac > 0.0:
            world_b.extend(recs_c)
        elif len(world_b) + len(recs_c) <= target_b or (len(world_b) < target_b and len(world_c) > 0):
            world_b.extend(recs_c)
        else:
            world_c.extend(recs_c)

    world_b.sort(key=lambda r: r.reaction_id.strip())
    world_c.sort(key=lambda r: r.reaction_id.strip())
    return world_b, world_c, {k: sorted(v) for k, v in sorted(excluded.items())}


def audit_single_ended_npz(
    npz_path: str | Path,
    *,
    forbid_target_keys: bool = True,
    require_unimolecular: bool = True,
    require_open_shell: bool = False,
    covalent_scale: float = 1.25,
) -> dict[str, Any]:
    """Audit a serialized NPZ archive against the Milestone v3 single-ended R-only firewall."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"NPZ archive not found at {path}")
    failures: list[str] = []
    with np.load(path, allow_pickle=True) as d:
        keys = set(d.files)
        present_forbidden = sorted(keys & FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)
        if forbid_target_keys and present_forbidden:
            failures.append(f"forbidden_target_keys_present={present_forbidden}")
        for req_key in ("atom_off", "pair_off", "atomic_numbers", "r_coords_ang", "charges", "uhfs", "reaction_ids"):
            if req_key not in keys:
                failures.append(f"missing_required_key={req_key}")
        has_any_populated_target = False
        for flag_key in ("has_p", "has_ts", "has_bp", "has_pe"):
            if flag_key in keys and bool(np.any(d[flag_key])):
                has_any_populated_target = True
                failures.append(f"{flag_key}_contains_true")
        for arr_key in ("bar_fwd", "bar_rev", "p_energies_eh"):
            if arr_key in keys and bool(np.any(~np.isnan(d[arr_key]))):
                has_any_populated_target = True
                failures.append(f"{arr_key}_contains_non_nan")

    recs: list[ReactionRecord] = []
    if not any(f.startswith("missing_required_key=") for f in failures):
        try:
            recs = load_records_npz(path)
        except Exception as exc:
            failures.append(f"load_failed={exc}")

    n_quar = 0
    n_bimol = 0
    n_closed = 0
    n_target_fields = 0
    for rec in recs:
        if any(
            x is not None
            for x in (
                rec.p_coords_ang,
                rec.ts_coords_ang,
                rec.b_p,
                rec.mid_coords_ang,
                rec.p_elec_cond,
                rec.p_energy_eh,
                rec.ref_barrier_fwd_kcal,
                rec.ref_barrier_rev_kcal,
            )
        ):
            n_target_fields += 1
        bad_q, _ = _is_explicitly_quarantined_or_bimol_tagged(rec)
        if bad_q:
            n_quar += 1
        if reactant_molecularity(rec.atomic_numbers, rec.r_coords_ang, covalent_scale=covalent_scale) != 1:
            n_bimol += 1
        if rec.uhf <= 0:
            n_closed += 1

    if n_target_fields > 0:
        failures.append(f"records_with_populated_target_fields={n_target_fields}")
    if n_quar > 0:
        failures.append(f"quarantined_records={n_quar}")
    if require_unimolecular and n_bimol > 0:
        failures.append(f"non_unimolecular_records={n_bimol}")
    if require_open_shell and n_closed > 0:
        failures.append(f"closed_shell_records={n_closed}")

    return {
        "path": str(path),
        "n_records": len(recs),
        "forbidden_keys_present": present_forbidden,
        "has_any_populated_target": has_any_populated_target,
        "n_target_fields": n_target_fields,
        "n_quarantined": n_quar,
        "n_non_unimolecular": n_bimol,
        "n_closed_shell": n_closed,
        "failures": failures,
        "firewall_pass": len(failures) == 0,
    }


_SPLIT_ROLE_ALIASES: dict[str, str] = {
    "rl_pool": "rl_pool",
    "train": "rl_pool",
    "world_b": "rl_pool",
    "blind_test": "blind_test",
    "blind": "blind_test",
    "test": "blind_test",
    "world_c": "blind_test",
    "dev": "dev",
    "dev_hypothesis": "dev",
    "dev_hypothesis_radicals": "dev",
    "external_ood": "external_ood",
    "ood": "external_ood",
}
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _canonical_split_role(role: str) -> str:
    low = str(role).strip().lower()
    return _SPLIT_ROLE_ALIASES.get(low, low)


def _infer_manifest_split_role(split_name: str, entry: dict[str, Any]) -> str:
    explicit = entry.get("role")
    if isinstance(explicit, str) and explicit.strip():
        return _canonical_split_role(explicit)
    low = split_name.strip().lower()
    if "dev" in low:
        return "dev"
    if "external_ood" in low or "_ood" in low:
        return "external_ood"
    if "blind" in low or "test" in low:
        return "blind_test"
    if "rl_pool" in low or "train" in low:
        return "rl_pool"
    return low


def validate_manifest_split_role(
    manifest_path: str | Path,
    *,
    expected_role: str | None = None,
    file_sha256_map: dict[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Fail-closed runtime validation of a frozen split manifest's gate status, split role, and SHA-256 digests.

    Parameters
    ----------
    manifest_path:
        Path to a frozen JSON manifest (e.g. ``manifests/v3_radical_splits_v1.json`` or
        ``manifests/v4_radical_splits_v1.json``).
    expected_role:
        Optional split role or exact split name required by the caller (e.g. ``"rl_pool"``,
        ``"blind_test"``, ``"dev"``, ``"external_ood"``, or an exact split key such as
        ``"v4_radical_rl_pool"``). When combined with ``file_sha256_map``, EVERY validated
        split entry MUST match ``expected_role`` (blocking cross-role leakage such as loading a
        blind test split into training).
    file_sha256_map:
        Optional mapping ``{split_key_or_filename: file_path_or_64hex_sha256}``. Each entry is
        resolved against ``manifest["splits"]`` and verified byte-for-byte against the manifest's
        recorded SHA-256 digest.
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    raw_bytes = path.read_bytes()
    manifest_sha256 = sha256_bytes(raw_bytes)
    try:
        manifest = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed JSON in manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest {path} must be a JSON object")

    if manifest.get("dry_run") is True:
        raise ValueError(f"Refusing dry_run=True manifest {path}")
    for gate_key in ("gate_v3_g0_data_pass", "v4_gate_pass"):
        if manifest.get(gate_key) is False:
            raise ValueError(f"Manifest {path} failed gate ({gate_key}=False)")
    gate_failures = manifest.get("gate_failures")
    if isinstance(gate_failures, list) and len(gate_failures) > 0:
        raise ValueError(f"Manifest {path} has non-empty gate_failures: {gate_failures}")

    def _check_nested_audit_flags(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            for pass_key in ("zero_leakage_pass", "zero_overlap_pass"):
                if obj.get(pass_key) is False:
                    dotted = f"{loc}.{pass_key}" if loc else pass_key
                    raise ValueError(f"Manifest {path} failed audit {dotted}=False")
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    child_loc = f"{loc}.{k}" if loc else str(k)
                    _check_nested_audit_flags(v, child_loc)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                if isinstance(item, (dict, list)):
                    _check_nested_audit_flags(item, f"{loc}[{idx}]")

    _check_nested_audit_flags(manifest, "")

    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not splits:
        raise ValueError(f"Manifest {path} is missing a non-empty 'splits' mapping")

    split_roles: dict[str, str] = {}
    sha_to_split: dict[str, list[str]] = defaultdict(list)
    for sk, sv in splits.items():
        if not isinstance(sv, dict):
            continue
        split_roles[sk] = _infer_manifest_split_role(sk, sv)
        rec_sha = str(sv.get("sha256", "")).strip().lower()
        if _SHA256_HEX_RE.fullmatch(rec_sha):
            sha_to_split[rec_sha].append(sk)

    def _matches_expected(sk: str, role_req: str) -> bool:
        req_clean = str(role_req).strip()
        if sk == req_clean or sk.lower() == req_clean.lower():
            return True
        return _canonical_split_role(split_roles[sk]) == _canonical_split_role(req_clean)

    matched_splits: list[str]
    if expected_role is not None:
        exp_clean = str(expected_role).strip()
        if not exp_clean:
            raise ValueError("expected_role must be non-empty when provided")
        matched_splits = [sk for sk in split_roles if _matches_expected(sk, exp_clean)]
        if not matched_splits:
            raise ValueError(
                f"Manifest {path} contains no split matching expected_role={expected_role!r}; "
                f"available splits/roles: {split_roles}"
            )
    else:
        matched_splits = list(split_roles.keys())

    verified_files: dict[str, dict[str, Any]] = {}
    if file_sha256_map is not None:
        for req_key, target_val in file_sha256_map.items():
            req_str = str(req_key).strip()
            split_key: str | None = None
            if req_str in splits and isinstance(splits[req_str], dict):
                split_key = req_str
            else:
                req_name = Path(req_str).name
                req_stem = Path(req_str).stem
                for sk, sv in splits.items():
                    if not isinstance(sv, dict):
                        continue
                    sv_path = sv.get("path")
                    if sv_path and (str(sv_path) == req_str or Path(str(sv_path)).name == req_name):
                        split_key = sk
                        break
                    if req_stem == sk:
                        split_key = sk
                        break
            if split_key is None:
                raise ValueError(
                    f"Split {req_key!r} not found in manifest {path}; available splits: {sorted(split_roles)}"
                )

            entry = splits[split_key]
            expected_sha = str(entry.get("sha256", "")).strip().lower()
            if not _SHA256_HEX_RE.fullmatch(expected_sha):
                raise ValueError(
                    f"Manifest {path} split {split_key!r} is missing a valid 64-hex sha256"
                )

            if expected_role is not None and not _matches_expected(split_key, expected_role):
                raise ValueError(
                    f"Manifest split role mismatch for {split_key!r}: "
                    f"role={split_roles[split_key]!r}, expected_role={expected_role!r}"
                )

            if isinstance(target_val, str) and _SHA256_HEX_RE.fullmatch(target_val.strip()):
                actual_sha = target_val.strip().lower()
                source_desc = "digest"
            else:
                fp = Path(target_val)
                if not fp.is_file():
                    raise FileNotFoundError(f"Split file for {split_key!r} not found: {fp}")
                actual_sha = sha256_file(fp)
                source_desc = str(fp)

            if actual_sha != expected_sha:
                other_splits = [s for s in sha_to_split.get(actual_sha, []) if s != split_key]
                other_hint = (
                    f" (digest matches different split(s) {other_splits} — possible split-role confusion!)"
                    if other_splits
                    else ""
                )
                raise ValueError(
                    f"SHA-256 mismatch for manifest split {split_key!r} ({source_desc}): "
                    f"expected {expected_sha}, got {actual_sha}{other_hint}"
                )

            verified_files[split_key] = {
                "role": split_roles[split_key],
                "sha256": actual_sha,
                "source": source_desc,
            }

    return {
        "manifest_path": str(path),
        "manifest_sha256": manifest_sha256,
        "schema": manifest.get("schema"),
        "expected_role": expected_role,
        "split_roles": split_roles,
        "matched_splits": matched_splits,
        "verified_files": verified_files,
        "valid": True,
    }


_ELEC_WORKER_ORACLE: QuantumOracle | None = None


def _init_elec_worker(oracle_name: str, oracle_kwargs: dict[str, Any]) -> None:
    global _ELEC_WORKER_ORACLE
    pin_single_thread_blas("1", force=True)
    _ELEC_WORKER_ORACLE = build_oracle(oracle_name, **oracle_kwargs)


def _extract_elec_features_from_batch(
    res: OracleBatchResult,
    items: list[tuple[np.ndarray, np.ndarray, float, int]],
) -> list[tuple[bool, float | None, np.ndarray]]:
    """Convert an ``OracleBatchResult`` into 4D per-atom electronic features ``[tanh(q/2), tanh(s/2), tanh(W/4), q_glob]``.

    Extracts ``q_atomic``, ``s_atomic``, and ``wiberg_val`` independently per molecule so
    partial descriptors (e.g. charges-only primary oracle) never wipe out available channels.
    """
    out: list[tuple[bool, float | None, np.ndarray]] = []
    for j, (z, _x, q, u) in enumerate(items):
        ok = bool(res.converged[j])
        n_at = len(z)
        e_val = float(res.energies_eh[j]) if (ok and np.isfinite(res.energies_eh[j])) else None
        q_raw = res.q_atomic[j] if (ok and res.q_atomic is not None and j < len(res.q_atomic)) else None
        s_raw = res.s_atomic[j] if (ok and res.s_atomic is not None and j < len(res.s_atomic)) else None
        w_raw = res.wiberg_val[j] if (ok and res.wiberg_val is not None and j < len(res.wiberg_val)) else None

        if q_raw is not None and np.all(np.isfinite(q_raw)):
            q_t = np.tanh(np.asarray(q_raw, dtype=np.float64) / 2.0)
        else:
            q_t = np.full(n_at, np.tanh(float(q) / max(2.0 * n_at, 1.0)), dtype=np.float64)
        if s_raw is not None and np.all(np.isfinite(s_raw)):
            s_t = np.tanh(np.asarray(s_raw, dtype=np.float64) / 2.0)
        else:
            s_t = np.full(n_at, np.tanh(float(u) / max(2.0 * n_at, 1.0)), dtype=np.float64)
        if w_raw is not None and np.all(np.isfinite(w_raw)):
            w_t = np.tanh(np.asarray(w_raw, dtype=np.float64) / 4.0)
        else:
            w_t = np.zeros(n_at, dtype=np.float64)

        q_glob = np.full(n_at, np.tanh(float(q) / 2.0), dtype=np.float64)
        feat = np.column_stack([q_t, s_t, w_t, q_glob]).astype(np.float32)
        out.append((ok, e_val, feat))
    return out


def _eval_elec_subbatch(
    oracle: QuantumOracle,
    sub: list[tuple[np.ndarray, np.ndarray, float, int]],
) -> list[tuple[bool, float | None, np.ndarray]]:
    """Evaluate one sub-batch, isolating partial-descriptor primary vs full-descriptor fallback."""
    mols = [MoleculeInput(z, x, q, u) for z, x, q, u in sub]
    if (
        isinstance(oracle, CapabilityRoutedOracle)
        and (not oracle.capabilities.supports_electronic_features)
        and (
            oracle.primary.capabilities.supports_electronic_features
            or oracle.fallback.capabilities.supports_electronic_features
        )
    ):
        p_idxs = [i for i, m in enumerate(mols) if oracle._can_use_primary(m)]
        p_set = set(p_idxs)
        f_idxs = [i for i in range(len(mols)) if i not in p_set]
        if p_idxs and f_idxs:
            merged: list[tuple[bool, float | None, np.ndarray] | None] = [None] * len(sub)
            for idxs in (p_idxs, f_idxs):
                sub_items = [sub[i] for i in idxs]
                sub_mols = [mols[i] for i in idxs]
                sub_res = oracle.evaluate_batch(sub_mols, want_forces=False)
                sub_feats = _extract_elec_features_from_batch(sub_res, sub_items)
                for orig_i, row in zip(idxs, sub_feats, strict=True):
                    merged[orig_i] = row
            return merged  # type: ignore[return-value]
    res = oracle.evaluate_batch(mols, want_forces=False)
    return _extract_elec_features_from_batch(res, sub)


def _eval_elec_chunk(
    chunk: list[tuple[np.ndarray, np.ndarray, float, int]]
) -> list[tuple[bool, float | None, np.ndarray]]:
    assert _ELEC_WORKER_ORACLE is not None
    return _eval_elec_subbatch(_ELEC_WORKER_ORACLE, chunk)


def precompute_reactant_electronic_features(
    records: list[ReactionRecord],
    oracle: QuantumOracle | None = None,
    *,
    include_product: bool = False,
    batch_size: int = 32,
    n_workers: int = 1,
    oracle_worker_name: str | None = None,
    oracle_worker_kwargs: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Populate 4D per-atom electronic features ``[tanh(q/2), tanh(s/2), tanh(W/4), q_glob]`` and cached energies."""
    resolved_oracle = oracle

    def _run_mols(items: list[tuple[np.ndarray, np.ndarray, float, int]]) -> list[tuple[bool, float | None, np.ndarray]]:
        nonlocal resolved_oracle
        if n_workers > 1 and oracle_worker_name:
            chunks = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=spawn_worker_init,
                initargs=(
                    "rxnrlvr.data:_init_elec_worker",
                    (oracle_worker_name, dict(oracle_worker_kwargs or {})),
                    "1",
                ),
            ) as ex:
                nested = list(ex.map(_eval_elec_chunk, chunks))
            return [row for sub in nested for row in sub]
        if resolved_oracle is None and oracle_worker_name:
            resolved_oracle = build_oracle(oracle_worker_name, **dict(oracle_worker_kwargs or {}))
        if resolved_oracle is None:
            raise ValueError("Either oracle or oracle_worker_name must be provided")
        out: list[tuple[bool, float | None, np.ndarray]] = []
        for start in range(0, len(items), batch_size):
            sub = items[start : start + batch_size]
            out.extend(_eval_elec_subbatch(resolved_oracle, sub))
        return out

    r_items = [(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in records]
    r_outs = _run_mols(r_items) if r_items else []
    conv_r = 0
    for rec, (ok, e_val, feat) in zip(records, r_outs, strict=True):
        conv_r += int(ok)
        rec.r_elec_cond = feat
        if e_val is not None:
            rec.r_energy_eh = e_val

    conv_p = 0
    if include_product:
        p_idxs = [i for i, r in enumerate(records) if r.p_coords_ang is not None]
        p_items = [
            (records[i].atomic_numbers, records[i].p_coords_ang, records[i].charge, records[i].uhf)  # type: ignore[arg-type]
            for i in p_idxs
        ]
        p_outs = _run_mols(p_items) if p_items else []
        for rec_i, (ok, e_val, feat) in zip(p_idxs, p_outs, strict=True):
            conv_p += int(ok)
            records[rec_i].p_elec_cond = feat
            if e_val is not None:
                records[rec_i].p_energy_eh = e_val

    return {
        "n_records": len(records),
        "r_converged": conv_r,
        "r_failed": len(records) - conv_r,
        "p_converged": conv_p,
    }


def save_records_npz(
    records: list[ReactionRecord],
    npz_path: str | Path,
    *,
    single_ended_only: bool = False,
    require_unimolecular: bool = False,
    allow_quarantined: bool = False,
    covalent_scale: float = 1.25,
) -> str:
    """Serialize ReactionRecord list to compressed NPZ and return its SHA-256.

    When ``single_ended_only=True``, enforces the strict Milestone v3 R-only firewall:
    - Rejects any record that still carries ``p_coords_ang``, ``ts_coords_ang``, ``b_p``,
      ``mid_coords_ang``, ``p_elec_cond``, ``p_energy_eh``, ``ref_barrier_fwd_kcal``, or
      ``ref_barrier_rev_kcal`` (call ``strip_targets_for_single_ended()`` first).
    - Rejects quarantined/bimolecular-tagged records unless ``allow_quarantined=True`` and
      (if ``require_unimolecular=True``) any record with ``n_components_r != 1``.
    - Completely **omits** all keys in :data:`FORBIDDEN_SINGLE_ENDED_NPZ_KEYS` from the archive.
    """
    path = Path(npz_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for r in records:
        r.ensure_reactant_metadata(covalent_scale=covalent_scale)
        if single_ended_only:
            for attr in (
                "p_coords_ang",
                "ts_coords_ang",
                "b_p",
                "mid_coords_ang",
                "p_elec_cond",
                "p_energy_eh",
                "ref_barrier_fwd_kcal",
                "ref_barrier_rev_kcal",
            ):
                if getattr(r, attr) is not None:
                    raise ValueError(
                        f"Single-ended firewall violation on {r.reaction_id!r}: {attr} is not None; "
                        "call strip_targets_for_single_ended() before saving."
                    )
            if not allow_quarantined:
                bad_q, reason_q = _is_explicitly_quarantined_or_bimol_tagged(r)
                if bad_q:
                    raise ValueError(
                        f"Refusing to save quarantined record {r.reaction_id!r} into single-ended NPZ: {reason_q}"
                    )
        if require_unimolecular and r.n_components_r != 1:
            raise ValueError(
                f"Refusing to save non-unimolecular record {r.reaction_id!r} "
                f"(n_components_r={r.n_components_r})"
            )

    n = len(records)
    atom_off = np.zeros(n + 1, dtype=np.int64)
    pair_off = np.zeros(n + 1, dtype=np.int64)
    for i, r in enumerate(records):
        atom_off[i + 1] = atom_off[i] + r.n_atoms
        pair_off[i + 1] = pair_off[i] + r.n_atoms * r.n_atoms

    z_all = np.concatenate([r.atomic_numbers.astype(np.int32) for r in records]) if n else np.zeros(0, np.int32)
    r_all = np.concatenate([r.r_coords_ang.astype(np.float64) for r in records], axis=0) if n else np.zeros((0, 3), np.float64)
    has_re = np.array([r.r_elec_cond is not None for r in records], dtype=bool)
    br_all = (
        np.concatenate([r.b_r.reshape(-1).astype(np.float32) for r in records])  # type: ignore[union-attr]
        if n
        else np.zeros(0, np.float32)
    )
    re_all = (
        np.concatenate(
            [
                r.r_elec_cond.astype(np.float32) if r.r_elec_cond is not None else np.zeros((r.n_atoms, 4), np.float32)
                for r in records
            ],
            axis=0,
        )
        if n
        else np.zeros((0, 4), np.float32)
    )

    payload: dict[str, np.ndarray] = {
        "atom_off": atom_off,
        "pair_off": pair_off,
        "atomic_numbers": z_all,
        "r_coords_ang": r_all,
        "b_r": br_all,
        "r_elec_cond": re_all,
        "has_re": has_re,
        "reaction_ids": np.array([r.reaction_id for r in records], dtype=object),
        "datasets": np.array([r.dataset for r in records], dtype=object),
        "charges": np.array([r.charge for r in records], dtype=np.float32),
        "uhfs": np.array([r.uhf for r in records], dtype=np.int32),
        "mech": np.array([r.mechanism_class for r in records], dtype=object),
        "formulas": np.array([r.formula for r in records], dtype=object),
        "r_graph_keys": np.array([r.reactant_graph_key for r in records], dtype=object),
        "parent_groups": np.array([r.parent_group for r in records], dtype=object),
        "r_energies_eh": np.array([np.nan if r.r_energy_eh is None else r.r_energy_eh for r in records], dtype=np.float64),
        "n_components_r": np.array([r.n_components_r for r in records], dtype=np.int32),
        "reaction_families": np.array([r.reaction_family for r in records], dtype=object),
        "quarantined": np.array([bool(r.quarantined) for r in records], dtype=bool),
        "quarantine_reasons": np.array([r.quarantine_reason for r in records], dtype=object),
        "single_ended_firewall": np.array(bool(single_ended_only), dtype=bool),
    }
    b_r_sources = [str(r.metadata.get("b_r_source", "")) for r in records]
    if any(b_r_sources):
        payload["b_r_sources"] = np.array(b_r_sources, dtype=object)

    if not single_ended_only:
        has_p = np.array([r.p_coords_ang is not None for r in records], dtype=bool)
        has_ts = np.array([r.ts_coords_ang is not None for r in records], dtype=bool)
        has_bp = np.array([r.b_p is not None for r in records], dtype=bool)
        has_pe = np.array([r.p_elec_cond is not None for r in records], dtype=bool)
        payload["p_coords_ang"] = (
            np.concatenate(
                [
                    r.p_coords_ang.astype(np.float64) if r.p_coords_ang is not None else np.full((r.n_atoms, 3), np.nan, np.float64)
                    for r in records
                ],
                axis=0,
            )
            if n
            else np.zeros((0, 3), np.float64)
        )
        payload["ts_coords_ang"] = (
            np.concatenate(
                [
                    r.ts_coords_ang.astype(np.float64) if r.ts_coords_ang is not None else np.full((r.n_atoms, 3), np.nan, np.float64)
                    for r in records
                ],
                axis=0,
            )
            if n
            else np.zeros((0, 3), np.float64)
        )
        payload["b_p"] = (
            np.concatenate(
                [
                    r.b_p.reshape(-1).astype(np.float32) if r.b_p is not None else np.full(r.n_atoms * r.n_atoms, np.nan, np.float32)
                    for r in records
                ]
            )
            if n
            else np.zeros(0, np.float32)
        )
        payload["p_elec_cond"] = (
            np.concatenate(
                [
                    r.p_elec_cond.astype(np.float32) if r.p_elec_cond is not None else np.zeros((r.n_atoms, 4), np.float32)
                    for r in records
                ],
                axis=0,
            )
            if n
            else np.zeros((0, 4), np.float32)
        )
        payload["has_p"] = has_p
        payload["has_ts"] = has_ts
        payload["has_bp"] = has_bp
        payload["has_pe"] = has_pe
        payload["bar_fwd"] = np.array(
            [np.nan if r.ref_barrier_fwd_kcal is None else r.ref_barrier_fwd_kcal for r in records], dtype=np.float32
        )
        payload["bar_rev"] = np.array(
            [np.nan if r.ref_barrier_rev_kcal is None else r.ref_barrier_rev_kcal for r in records], dtype=np.float32
        )
        payload["p_energies_eh"] = np.array(
            [np.nan if r.p_energy_eh is None else r.p_energy_eh for r in records], dtype=np.float64
        )

    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return sha256_file(path)


def load_records_npz(
    npz_path: str | Path,
    *,
    max_reactions: int | None = None,
    seed: int = 0,
    require_single_ended: bool = False,
    include_targets: bool = True,
) -> list[ReactionRecord]:
    """Load serialized ReactionRecord items from compressed NPZ (Gate G0 and v3 compatible).

    Eagerly hoists each needed array from the lazy :class:`numpy.lib.npyio.NpzFile` **once**
    before iterating over records (avoiding repeated zip decompression), and closes the archive
    before building records.

    Requires explicit ``charges`` and ``uhfs`` arrays (never defaults electronic state).
    Legacy Gate G0 records tagged with ``cycloaddition_bimol`` are automatically flagged
    ``quarantined=True`` on load. When ``require_single_ended=True``, raises ``ValueError``
    if any key in :data:`FORBIDDEN_SINGLE_ENDED_NPZ_KEYS` is present or any record is quarantined.
    When ``include_targets=False`` (or ``require_single_ended=True``), target/forbidden keys are
    never read from the archive and all product/TS/barrier fields are returned as ``None``.
    """
    path = Path(npz_path)
    load_targets = bool(include_targets) and not bool(require_single_ended)

    with np.load(path, allow_pickle=True) as d:
        files = set(d.files)
        if "charges" not in files or "uhfs" not in files:
            raise ValueError(f"NPZ archive {path} is missing explicit 'charges' or 'uhfs' arrays")
        if require_single_ended:
            present_forbidden = sorted(files & FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)
            if present_forbidden:
                raise ValueError(
                    f"NPZ archive {path} violates strict single-ended firewall; forbidden keys present: {present_forbidden}"
                )

        atom_off = d["atom_off"]
        pair_off = d["pair_off"]
        n = len(atom_off) - 1
        indices = np.arange(n)
        if max_reactions is not None and n > max_reactions:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(n, size=max_reactions, replace=False))
        if len(indices) == 0:
            return []

        # Required reactant-side & metadata arrays (each read at most once)
        z_all = d["atomic_numbers"]
        r_coords_all = d["r_coords_ang"]
        b_r_all = d["b_r"]
        reaction_ids = d["reaction_ids"]
        datasets = d["datasets"]
        charges = d["charges"]
        uhfs = d["uhfs"]
        mechs = d["mech"]
        formulas = d["formulas"]
        r_graph_keys = d["r_graph_keys"]

        # Optional reactant-side & quarantine metadata arrays
        parent_groups = d["parent_groups"] if "parent_groups" in files else formulas
        r_energies_eh = d["r_energies_eh"] if "r_energies_eh" in files else None
        has_re_flags = d["has_re"] if ("has_re" in files and "r_elec_cond" in files) else None
        r_elec_all = d["r_elec_cond"] if (has_re_flags is not None and bool(np.any(has_re_flags[indices]))) else None
        n_components_r = d["n_components_r"] if "n_components_r" in files else None
        reaction_families = d["reaction_families"] if "reaction_families" in files else None
        quarantined_arr = d["quarantined"] if "quarantined" in files else None
        quarantine_reasons = d["quarantine_reasons"] if "quarantine_reasons" in files else None
        b_r_sources = d["b_r_sources"] if "b_r_sources" in files else None

        # Target-side arrays: NEVER read when include_targets=False or require_single_ended=True
        bar_fwd = None
        bar_rev = None
        p_energies_eh = None
        has_p_flags = None
        p_coords_all = None
        has_ts_flags = None
        ts_coords_all = None
        has_bp_flags = None
        b_p_all = None
        has_pe_flags = None
        p_elec_all = None
        if load_targets:
            bar_fwd = d["bar_fwd"] if "bar_fwd" in files else None
            bar_rev = d["bar_rev"] if "bar_rev" in files else None
            p_energies_eh = d["p_energies_eh"] if "p_energies_eh" in files else None
            has_p_flags = d["has_p"] if ("has_p" in files and "p_coords_ang" in files) else None
            p_coords_all = d["p_coords_ang"] if (has_p_flags is not None and bool(np.any(has_p_flags[indices]))) else None
            has_ts_flags = d["has_ts"] if ("has_ts" in files and "ts_coords_ang" in files) else None
            ts_coords_all = d["ts_coords_ang"] if (has_ts_flags is not None and bool(np.any(has_ts_flags[indices]))) else None
            has_bp_flags = d["has_bp"] if ("has_bp" in files and "b_p" in files) else None
            b_p_all = d["b_p"] if (has_bp_flags is not None and bool(np.any(has_bp_flags[indices]))) else None
            has_pe_flags = d["has_pe"] if ("has_pe" in files and "p_elec_cond" in files) else None
            p_elec_all = d["p_elec_cond"] if (has_pe_flags is not None and bool(np.any(has_pe_flags[indices]))) else None

    records: list[ReactionRecord] = []
    for idx_np in indices:
        i = int(idx_np)
        a0, a1 = int(atom_off[i]), int(atom_off[i + 1])
        p0, p1 = int(pair_off[i]), int(pair_off[i + 1])
        na = a1 - a0
        bf = float(bar_fwd[i]) if bar_fwd is not None else float("nan")
        br = float(bar_rev[i]) if bar_rev is not None else float("nan")
        re_eh = float(r_energies_eh[i]) if r_energies_eh is not None else float("nan")
        pe_eh = float(p_energies_eh[i]) if p_energies_eh is not None else float("nan")
        rid = str(reaction_ids[i])
        ds = str(datasets[i])
        mech = str(mechs[i])
        quar = bool(quarantined_arr[i]) if quarantined_arr is not None else ("bimol" in mech.lower())
        q_reason = str(quarantine_reasons[i]) if quarantine_reasons is not None else ""
        if quar and not q_reason:
            if ds.upper().startswith("CYCLO70") or rid.upper().startswith("CYCLO70"):
                q_reason = QUARANTINE_BIMOL_PRODUCT_ALIGNED
            else:
                q_reason = "legacy_bimolecular_mechanism_class"
        if require_single_ended and quar:
            raise ValueError(
                f"NPZ archive {path} contains quarantined record {rid!r} ({q_reason})"
            )
        chg_raw = charges[i]
        uhf_raw = uhfs[i]
        rec = ReactionRecord(
            reaction_id=rid,
            dataset=ds,
            atomic_numbers=z_all[a0:a1].astype(np.int32).copy(),
            r_coords_ang=r_coords_all[a0:a1].astype(np.float64).copy(),
            p_coords_ang=p_coords_all[a0:a1].astype(np.float64).copy() if (p_coords_all is not None and has_p_flags is not None and bool(has_p_flags[i])) else None,
            ts_coords_ang=ts_coords_all[a0:a1].astype(np.float64).copy() if (ts_coords_all is not None and has_ts_flags is not None and bool(has_ts_flags[i])) else None,
            b_r=b_r_all[p0:p1].reshape(na, na).astype(np.float32).copy(),
            b_p=b_p_all[p0:p1].reshape(na, na).astype(np.float32).copy() if (b_p_all is not None and has_bp_flags is not None and bool(has_bp_flags[i])) else None,
            r_elec_cond=r_elec_all[a0:a1].astype(np.float32).copy() if (r_elec_all is not None and has_re_flags is not None and bool(has_re_flags[i])) else None,
            p_elec_cond=p_elec_all[a0:a1].astype(np.float32).copy() if (p_elec_all is not None and has_pe_flags is not None and bool(has_pe_flags[i])) else None,
            charge=chg_raw.item() if hasattr(chg_raw, "item") else chg_raw,
            uhf=uhf_raw.item() if hasattr(uhf_raw, "item") else uhf_raw,
            ref_barrier_fwd_kcal=None if np.isnan(bf) else bf,
            ref_barrier_rev_kcal=None if np.isnan(br) else br,
            mechanism_class=mech,
            formula=str(formulas[i]),
            reactant_graph_key=str(r_graph_keys[i]),
            parent_group=str(parent_groups[i]),
            r_energy_eh=None if np.isnan(re_eh) else re_eh,
            p_energy_eh=None if np.isnan(pe_eh) else pe_eh,
            n_components_r=int(n_components_r[i]) if n_components_r is not None else 0,
            reaction_family=str(reaction_families[i]) if reaction_families is not None else "",
            quarantined=quar,
            quarantine_reason=q_reason,
            metadata=({"b_r_source": str(b_r_sources[i])} if (b_r_sources is not None and str(b_r_sources[i])) else {}),
        )
        records.append(rec)
    return records


def make_synthetic_dataset(n_reactions: int = 8, *, seed: int = 0) -> list[ReactionRecord]:
    """Deterministic 4-atom H-transfer dataset for fast CI unit and invariant tests."""
    rng = np.random.default_rng(seed)
    records: list[ReactionRecord] = []
    for idx in range(n_reactions):
        z = np.array([6, 1, 8, 1], dtype=np.int32)
        jitter = rng.normal(0.0, 0.03, size=(4, 3))
        r_raw = np.array(
            [[-1.30, 0.00, 0.00], [-0.22, 0.12, 0.00], [1.30, 0.00, 0.00], [1.90, 0.78, 0.10]],
            dtype=np.float64,
        ) + jitter
        ts_raw = np.array(
            [[-1.25, 0.00, 0.00], [0.00, 0.20, 0.00], [1.25, 0.00, 0.00], [1.88, 0.78, 0.10]],
            dtype=np.float64,
        ) + jitter
        p_raw = np.array(
            [[-1.30, 0.00, 0.00], [0.28, 0.12, 0.00], [1.30, 0.00, 0.00], [1.90, 0.78, 0.10]],
            dtype=np.float64,
        ) + jitter
        r_c = center_coords(r_raw)
        p_al = center_coords(kabsch_align(p_raw, r_c))
        ts_al = center_coords(kabsch_align(ts_raw, r_c))
        adj_r = covalent_adjacency(z, r_c)
        adj_p = covalent_adjacency(z, p_al)
        b_r = approximate_be_from_graph(z, adj_r, charge=0.0, uhf=0).astype(np.float32)
        b_p = approximate_be_from_graph(z, adj_p, charge=0.0, uhf=0).astype(np.float32)
        rec = ReactionRecord(
            reaction_id=f"synth_{idx:03d}",
            dataset="synthetic",
            atomic_numbers=z,
            r_coords_ang=r_c,
            p_coords_ang=p_al,
            ts_coords_ang=ts_al,
            b_r=b_r,
            b_p=b_p,
            charge=0.0,
            uhf=0,
            ref_barrier_fwd_kcal=31.4,
            ref_barrier_rev_kcal=31.4,
            mechanism_class="H_transfer",
            parent_group=f"parent_{idx % 4}",
            r_elec_cond=np.zeros((4, 4), dtype=np.float32),
            p_elec_cond=np.zeros((4, 4), dtype=np.float32),
        )
        rec.ensure_reactant_metadata()
        records.append(rec)
    return records
