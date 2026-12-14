"""Zero-leakage dataset loaders, canonical split audits, and NPZ serialization for rxnrlvr.

Supported public sources:
- Transition1x (``t1x_m0_v1.npz``): neutral closed-shell CHNO SFT split (0 formula / 0 SMILES overlap).
- BH9 (``aoterodelaroza/refdata``): open-shell radicals, charged ions, and heavy heteroatom
  unimolecular reactions with explicit ``(charge, multiplicity)`` parsed from XYZ headers.
- CYCLO70 (``aoterodelaroza/refdata``): 20-60 atom unimolecular and bimolecular pericyclic reactions.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import re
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
    covalent_adjacency,
    idpp_midpoint,
    kabsch_align,
    map_endpoints_wl,
    min_interatomic_distance,
)
from rxnrlvr.oracles import MoleculeInput, QuantumOracle, build_oracle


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
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_atoms(self) -> int:
        return int(len(self.atomic_numbers))

    @property
    def multiplicity(self) -> int:
        return int(self.uhf) + 1

    @property
    def reactant_mol(self) -> MoleculeInput:
        return MoleculeInput(self.atomic_numbers, self.r_coords_ang, self.charge, self.uhf)

    def ensure_reactant_metadata(self) -> None:
        if not self.formula:
            self.formula = molecular_formula(self.atomic_numbers)
        if not self.parent_group:
            self.parent_group = self.formula
        adj_r = covalent_adjacency(self.atomic_numbers, self.r_coords_ang)
        if not self.reactant_graph_key:
            self.reactant_graph_key, _ = canonical_graph_key(
                self.atomic_numbers, adj_r, charge=self.charge, uhf=self.uhf
            )
        if self.b_r is None:
            self.b_r = approximate_be_from_graph(
                self.atomic_numbers, adj_r, charge=self.charge, uhf=self.uhf
            ).astype(np.float32)

    @property
    def midpoint_ang(self) -> np.ndarray:
        if self.mid_coords_ang is not None:
            return self.mid_coords_ang
        if self.p_coords_ang is None:
            return self.r_coords_ang.copy()
        self.mid_coords_ang = idpp_midpoint(self.r_coords_ang, self.p_coords_ang)
        return self.mid_coords_ang

    def strip_targets_for_single_ended(self) -> ReactionRecord:
        """Firewall copy removing all product, TS, barrier, and product-electronic fields."""
        self.ensure_reactant_metadata()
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
        )

    def strip_ts_for_double_ended_rlvr(self) -> ReactionRecord:
        """Firewall copy for double-ended RLVR ablation removing TS and reference barriers."""
        self.ensure_reactant_metadata()
        return replace(
            self,
            ts_coords_ang=None,
            ref_barrier_fwd_kcal=None,
            ref_barrier_rev_kcal=None,
        )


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
            )
            rec.ensure_reactant_metadata()
            records.append(rec)
    return records


def load_bh9_refdata_unimolecular(
    refdata_root: str | Path,
    *,
    max_atoms: int = 40,
    min_bond_overlap_f1: float = 0.75,
) -> tuple[list[ReactionRecord], dict[str, int]]:
    """Parse unimolecular BH9 reactions from public ``aoterodelaroza/refdata``."""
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
        ts_list = [s for s, c in stoich if c > 0]
        end_list = [s for s, c in stoich if c < 0]
        if len(ts_list) != 1 or len(end_list) != 1:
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
        if len(zr) > max_atoms or sorted(zr.tolist()) != sorted(zp.tolist()):
            stats["skipped_size_or_formula"] += 1
            continue
        if (abs(chg_r - chg_ts) > 1e-6) or (abs(chg_p - chg_ts) > 1e-6) or (uhf_r != uhf_ts) or (uhf_p != uhf_ts):
            stats["skipped_state_mismatch"] += 1
            continue
        if min_interatomic_distance(pos_r) < 0.60 or min_interatomic_distance(pos_ts) < 0.60:
            stats["skipped_clash"] += 1
            continue

        mapped_p = map_endpoints_wl(zr, pos_r, zp, pos_p)
        if mapped_p is None or mapped_p[1] < min_bond_overlap_f1:
            stats["skipped_mapping_low_f1"] += 1
            continue
        p_mapped = pos_p[mapped_p[0]]

        r_c = center_coords(pos_r)
        p_al = center_coords(kabsch_align(p_mapped, r_c))
        lin_mid = 0.5 * (r_c + p_al)
        mapped_ts = map_endpoints_wl(zr, lin_mid, zts, pos_ts)
        ts_al = (
            center_coords(kabsch_align(pos_ts[mapped_ts[0]], r_c))
            if (mapped_ts is not None and mapped_ts[1] >= 0.65)
            else None
        )

        parts = ts_name.split("_")
        mech_class = "_".join(parts[:2]) if len(parts) >= 2 else "BH9"
        adj_r = covalent_adjacency(zr, r_c)
        adj_p = covalent_adjacency(zr, p_al)
        b_r = approximate_be_from_graph(zr, adj_r, charge=chg_r, uhf=uhf_r).astype(np.float32)
        b_p = approximate_be_from_graph(zr, adj_p, charge=chg_r, uhf=uhf_r).astype(np.float32)
        rec = ReactionRecord(
            reaction_id=ts_name,
            dataset="BH9_refdata",
            atomic_numbers=zr,
            r_coords_ang=r_c,
            p_coords_ang=p_al,
            ts_coords_ang=ts_al,
            b_r=b_r,
            b_p=b_p,
            charge=chg_r,
            uhf=uhf_r,
            ref_barrier_fwd_kcal=bar_fwd,
            ref_barrier_rev_kcal=bar_rev,
            mechanism_class=f"{mech_class}:{lbl_fwd}",
        )
        rec.ensure_reactant_metadata()
        records.append(rec)
        stats["kept"] += 1
    return records, dict(stats)


def load_cyclo70_refdata(
    refdata_root: str | Path,
    *,
    max_atoms: int = 60,
    min_bond_overlap_f1: float = 0.78,
) -> tuple[list[ReactionRecord], dict[str, int]]:
    """Parse CYCLO70 unimolecular and bimolecular cycloadditions from ``aoterodelaroza/refdata``."""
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
        ts_list = [s for s, c in stoich if c > 0]
        end_list = [s for s, c in stoich if c < 0]
        if len(ts_list) != 1 or not end_list:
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

        if len(r_paths) == 1:
            try:
                zr0, pr0, chg_r, uhf_r = read_refdata_xyz(r_paths[0])
            except ValueError:
                stats["quarantined_missing_state_or_elem"] += 1
                continue
            if abs(chg_r - chg_ts) > 1e-6 or uhf_r != uhf_ts:
                stats["skipped_state"] += 1
                continue
            mapped = map_endpoints_wl(zp, pp, zr0, pr0, n_refine=6)
            if mapped is None or mapped[1] < min_bond_overlap_f1:
                stats["skipped_mapping"] += 1
                continue
            r_complex = pr0[mapped[0]]
            mech_cls = "cycloaddition_unimol"
        else:
            try:
                zr0, pr0, chg0, uhf0 = read_refdata_xyz(r_paths[0])
                zr1, pr1, chg1, uhf1 = read_refdata_xyz(r_paths[1])
            except ValueError:
                stats["quarantined_missing_state_or_elem"] += 1
                continue
            if abs((chg0 + chg1) - chg_ts) > 1e-6 or (uhf0 + uhf1) != uhf_ts:
                stats["skipped_state"] += 1
                continue
            n0 = len(zr0)
            zr = np.concatenate([zr0, zr1])
            pr_sep = np.concatenate(
                [center_coords(pr0), center_coords(pr1) + np.array([[0.0, 0.0, 20.0]])], axis=0
            )
            mapped = map_endpoints_wl(zp, pp, zr, pr_sep, n_refine=6)
            if mapped is None or mapped[1] < min_bond_overlap_f1:
                stats["skipped_mapping"] += 1
                continue
            perm = mapped[0]
            inv0 = np.where(perm < n0)[0]
            inv1 = np.where(perm >= n0)[0]
            if len(inv0) != n0 or len(inv1) != len(zr1):
                stats["skipped_mapping"] += 1
                continue
            r_complex = np.zeros_like(pp)
            r_complex[inv0] = kabsch_align(pr0[perm[inv0]], pp[inv0])
            r_complex[inv1] = kabsch_align(pr1[perm[inv1] - n0], pp[inv1])
            axis = np.mean(r_complex[inv1], axis=0) - np.mean(r_complex[inv0], axis=0)
            an = float(np.linalg.norm(axis))
            axis = np.array([0.0, 0.0, 1.0]) if an < 1.0e-6 else axis / an
            r_complex[inv0] -= 0.80 * axis[None, :]
            r_complex[inv1] += 0.80 * axis[None, :]
            if min_interatomic_distance(r_complex) < 0.70:
                r_complex[inv0] -= 0.45 * axis[None, :]
                r_complex[inv1] += 0.45 * axis[None, :]
            mech_cls = "cycloaddition_bimol"

        m_ts = map_endpoints_wl(zp, pp, zts, pts, n_refine=6)
        r_c = center_coords(r_complex)
        p_al = center_coords(kabsch_align(pp, r_c))
        ts_al = (
            center_coords(kabsch_align(pts[m_ts[0]], r_c))
            if (m_ts is not None and m_ts[1] >= 0.70)
            else None
        )
        adj_r = covalent_adjacency(zp, r_c)
        adj_p = covalent_adjacency(zp, p_al)
        rec = ReactionRecord(
            reaction_id=f"CYCLO70::{ts_name}",
            dataset="CYCLO70_refdata",
            atomic_numbers=zp,
            r_coords_ang=r_c,
            p_coords_ang=p_al,
            ts_coords_ang=ts_al,
            b_r=approximate_be_from_graph(zp, adj_r, charge=chg_ts, uhf=uhf_ts).astype(np.float32),
            b_p=approximate_be_from_graph(zp, adj_p, charge=chg_ts, uhf=uhf_ts).astype(np.float32),
            charge=chg_ts,
            uhf=uhf_ts,
            ref_barrier_fwd_kcal=bar_fwd,
            ref_barrier_rev_kcal=bar_rev,
            mechanism_class=mech_cls,
        )
        rec.ensure_reactant_metadata()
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


_ELEC_WORKER_ORACLE: QuantumOracle | None = None


def _init_elec_worker(oracle_name: str, oracle_kwargs: dict[str, Any]) -> None:
    global _ELEC_WORKER_ORACLE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    _ELEC_WORKER_ORACLE = build_oracle(oracle_name, **oracle_kwargs)


def _eval_elec_chunk(
    chunk: list[tuple[np.ndarray, np.ndarray, float, int]]
) -> list[tuple[bool, float | None, np.ndarray]]:
    assert _ELEC_WORKER_ORACLE is not None
    mols = [MoleculeInput(z, x, q, u) for z, x, q, u in chunk]
    res = _ELEC_WORKER_ORACLE.evaluate_batch(mols, want_forces=False)
    out: list[tuple[bool, float | None, np.ndarray]] = []
    for j, (z, _x, q, u) in enumerate(chunk):
        ok = bool(res.converged[j])
        n_at = len(z)
        e_val = float(res.energies_eh[j]) if (ok and np.isfinite(res.energies_eh[j])) else None
        if ok and res.q_atomic is not None and res.s_atomic is not None and res.wiberg_val is not None:
            q_t = np.tanh(res.q_atomic[j] / 2.0)
            s_t = np.tanh(res.s_atomic[j] / 2.0)
            w_t = np.tanh(res.wiberg_val[j] / 4.0)
        else:
            q_t = np.full(n_at, np.tanh(float(q) / max(2.0 * n_at, 1.0)))
            s_t = np.full(n_at, np.tanh(float(u) / max(2.0 * n_at, 1.0)))
            w_t = np.zeros(n_at, dtype=np.float64)
        q_glob = np.full(n_at, np.tanh(float(q) / 2.0), dtype=np.float64)
        feat = np.column_stack([q_t, s_t, w_t, q_glob]).astype(np.float32)
        out.append((ok, e_val, feat))
    return out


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
    def _run_mols(items: list[tuple[np.ndarray, np.ndarray, float, int]]) -> list[tuple[bool, float | None, np.ndarray]]:
        if n_workers > 1 and oracle_worker_name:
            chunks = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_init_elec_worker,
                initargs=(oracle_worker_name, dict(oracle_worker_kwargs or {})),
            ) as ex:
                nested = list(ex.map(_eval_elec_chunk, chunks))
            return [row for sub in nested for row in sub]
        if oracle is None:
            raise ValueError("Either oracle or (n_workers > 1 and oracle_worker_name) must be provided")
        out: list[tuple[bool, float | None, np.ndarray]] = []
        for start in range(0, len(items), batch_size):
            sub = items[start : start + batch_size]
            res = oracle.evaluate_batch([MoleculeInput(z, x, q, u) for z, x, q, u in sub], want_forces=False)
            for j, (z, _x, q, u) in enumerate(sub):
                ok = bool(res.converged[j])
                n_at = len(z)
                e_val = float(res.energies_eh[j]) if (ok and np.isfinite(res.energies_eh[j])) else None
                if ok and res.q_atomic is not None and res.s_atomic is not None and res.wiberg_val is not None:
                    q_t = np.tanh(res.q_atomic[j] / 2.0)
                    s_t = np.tanh(res.s_atomic[j] / 2.0)
                    w_t = np.tanh(res.wiberg_val[j] / 4.0)
                else:
                    q_t = np.full(n_at, np.tanh(float(q) / max(2.0 * n_at, 1.0)))
                    s_t = np.full(n_at, np.tanh(float(u) / max(2.0 * n_at, 1.0)))
                    w_t = np.zeros(n_at, dtype=np.float64)
                q_glob = np.full(n_at, np.tanh(float(q) / 2.0), dtype=np.float64)
                out.append((ok, e_val, np.column_stack([q_t, s_t, w_t, q_glob]).astype(np.float32)))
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

    return {"n_records": len(records), "r_converged": conv_r, "p_converged": conv_p}


def save_records_npz(records: list[ReactionRecord], npz_path: str | Path) -> str:
    """Serialize ReactionRecord list to compressed NPZ and return its SHA-256."""
    path = Path(npz_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for r in records:
        r.ensure_reactant_metadata()
    n = len(records)
    atom_off = np.zeros(n + 1, dtype=np.int64)
    pair_off = np.zeros(n + 1, dtype=np.int64)
    for i, r in enumerate(records):
        atom_off[i + 1] = atom_off[i] + r.n_atoms
        pair_off[i + 1] = pair_off[i] + r.n_atoms * r.n_atoms

    z_all = np.concatenate([r.atomic_numbers.astype(np.int32) for r in records]) if n else np.zeros(0, np.int32)
    r_all = np.concatenate([r.r_coords_ang.astype(np.float32) for r in records], axis=0) if n else np.zeros((0, 3), np.float32)
    has_p = np.array([r.p_coords_ang is not None for r in records], dtype=bool)
    has_ts = np.array([r.ts_coords_ang is not None for r in records], dtype=bool)
    has_bp = np.array([r.b_p is not None for r in records], dtype=bool)
    has_re = np.array([r.r_elec_cond is not None for r in records], dtype=bool)
    has_pe = np.array([r.p_elec_cond is not None for r in records], dtype=bool)

    p_all = (
        np.concatenate(
            [
                r.p_coords_ang.astype(np.float32) if r.p_coords_ang is not None else np.full((r.n_atoms, 3), np.nan, np.float32)
                for r in records
            ],
            axis=0,
        )
        if n
        else np.zeros((0, 3), np.float32)
    )
    ts_all = (
        np.concatenate(
            [
                r.ts_coords_ang.astype(np.float32) if r.ts_coords_ang is not None else np.full((r.n_atoms, 3), np.nan, np.float32)
                for r in records
            ],
            axis=0,
        )
        if n
        else np.zeros((0, 3), np.float32)
    )
    br_all = (
        np.concatenate([r.b_r.reshape(-1).astype(np.float32) for r in records])  # type: ignore[union-attr]
        if n
        else np.zeros(0, np.float32)
    )
    bp_all = (
        np.concatenate(
            [
                r.b_p.reshape(-1).astype(np.float32) if r.b_p is not None else np.full(r.n_atoms * r.n_atoms, np.nan, np.float32)
                for r in records
            ]
        )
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
    pe_all = (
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
    np.savez_compressed(
        path,
        atom_off=atom_off,
        pair_off=pair_off,
        atomic_numbers=z_all,
        r_coords_ang=r_all,
        p_coords_ang=p_all,
        ts_coords_ang=ts_all,
        b_r=br_all,
        b_p=bp_all,
        r_elec_cond=re_all,
        p_elec_cond=pe_all,
        has_p=has_p,
        has_ts=has_ts,
        has_bp=has_bp,
        has_re=has_re,
        has_pe=has_pe,
        reaction_ids=np.array([r.reaction_id for r in records], dtype=object),
        datasets=np.array([r.dataset for r in records], dtype=object),
        charges=np.array([r.charge for r in records], dtype=np.float32),
        uhfs=np.array([r.uhf for r in records], dtype=np.int32),
        bar_fwd=np.array([np.nan if r.ref_barrier_fwd_kcal is None else r.ref_barrier_fwd_kcal for r in records], dtype=np.float32),
        bar_rev=np.array([np.nan if r.ref_barrier_rev_kcal is None else r.ref_barrier_rev_kcal for r in records], dtype=np.float32),
        mech=np.array([r.mechanism_class for r in records], dtype=object),
        formulas=np.array([r.formula for r in records], dtype=object),
        r_graph_keys=np.array([r.reactant_graph_key for r in records], dtype=object),
        parent_groups=np.array([r.parent_group for r in records], dtype=object),
        r_energies_eh=np.array([np.nan if r.r_energy_eh is None else r.r_energy_eh for r in records], dtype=np.float64),
        p_energies_eh=np.array([np.nan if r.p_energy_eh is None else r.p_energy_eh for r in records], dtype=np.float64),
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_records_npz(
    npz_path: str | Path,
    *,
    max_reactions: int | None = None,
    seed: int = 0,
) -> list[ReactionRecord]:
    """Load serialized ReactionRecord items from compressed NPZ (backwards-compatible with Gate G0 frozen NPZs)."""
    with np.load(Path(npz_path), allow_pickle=True) as d:
        atom_off = d["atom_off"]
        pair_off = d["pair_off"]
        n = len(atom_off) - 1
        indices = np.arange(n)
        if max_reactions is not None and n > max_reactions:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(n, size=max_reactions, replace=False))

        has_parent = "parent_groups" in d.files
        has_re_e = "r_energies_eh" in d.files
        has_pe_e = "p_energies_eh" in d.files

        records: list[ReactionRecord] = []
        for idx_np in indices:
            i = int(idx_np)
            a0, a1 = int(atom_off[i]), int(atom_off[i + 1])
            p0, p1 = int(pair_off[i]), int(pair_off[i + 1])
            na = a1 - a0
            bf, br = float(d["bar_fwd"][i]), float(d["bar_rev"][i])
            re_eh = float(d["r_energies_eh"][i]) if has_re_e else float("nan")
            pe_eh = float(d["p_energies_eh"][i]) if has_pe_e else float("nan")
            rec = ReactionRecord(
                reaction_id=str(d["reaction_ids"][i]),
                dataset=str(d["datasets"][i]),
                atomic_numbers=d["atomic_numbers"][a0:a1].astype(np.int32).copy(),
                r_coords_ang=d["r_coords_ang"][a0:a1].astype(np.float64).copy(),
                p_coords_ang=d["p_coords_ang"][a0:a1].astype(np.float64).copy() if bool(d["has_p"][i]) else None,
                ts_coords_ang=d["ts_coords_ang"][a0:a1].astype(np.float64).copy() if bool(d["has_ts"][i]) else None,
                b_r=d["b_r"][p0:p1].reshape(na, na).astype(np.float32).copy(),
                b_p=d["b_p"][p0:p1].reshape(na, na).astype(np.float32).copy() if bool(d["has_bp"][i]) else None,
                r_elec_cond=d["r_elec_cond"][a0:a1].astype(np.float32).copy() if bool(d["has_re"][i]) else None,
                p_elec_cond=d["p_elec_cond"][a0:a1].astype(np.float32).copy() if bool(d["has_pe"][i]) else None,
                charge=float(d["charges"][i]),
                uhf=int(d["uhfs"][i]),
                ref_barrier_fwd_kcal=None if np.isnan(bf) else bf,
                ref_barrier_rev_kcal=None if np.isnan(br) else br,
                mechanism_class=str(d["mech"][i]),
                formula=str(d["formulas"][i]),
                reactant_graph_key=str(d["r_graph_keys"][i]),
                parent_group=str(d["parent_groups"][i]) if has_parent else str(d["formulas"][i]),
                r_energy_eh=None if np.isnan(re_eh) else re_eh,
                p_energy_eh=None if np.isnan(pe_eh) else pe_eh,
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
