#!/usr/bin/env python3
"""Build Milestone v4 Kekulé-upgraded and expanded R-only radical splits (zero leakage).

Never modifies or overwrites ``frozen_v3/`` or ``manifests/v3_*``, never reads blind
arm-mapping keys (``v3_1_arm_mapping_key.json``), and never opens ``ts*.log`` files.

Two composable modes (pass either or both):
- ``--upgrade-v3-splits`` (Mode A): copies ``dev_hypothesis_radicals.npz``,
  ``v3_radical_rl_pool.npz``, ``v3_radical_blind_test.npz``, and
  ``v3_bh9_04_external_ood.npz`` into ``--out-dir`` (default ``/data/lhshen/rxnrlvr/frozen_v4``)
  with upgraded Kekulé + open-shell Dugundji-Ugi ``b_r`` matrices (matching ``rinchi``/``rsmi``
  from ``wb97xd3_rad.csv`` when available), preserving exact IDs, coordinates, ``r_elec_cond``,
  ``charge``, ``uhf``, and strict single-ended target stripping.
- ``--build-expanded-pool`` (Mode B): builds strictly R-only, formula-disjoint
  ``v4_radical_rl_pool.npz`` and ``v4_radical_blind_test.npz``:
  1. Keeps all 47 upgraded ``World B`` (``v3_radical_rl_pool``) radicals strictly in
     ``v4_radical_rl_pool.npz``.
  2. Streams unimolecular product logs ``p{idx:06d}.log`` from ``wb97xd3_rad.tar.gz``
     (798 rows / 789 unique ``pinchi``). Because unimolecular ``R -> P`` preserves molecular
     formula, all products of ``World C`` (23 formulas) and ``dev15`` (``C5H9O``) are strictly
     excluded without opening their logs; surviving products live on ``World B``'s 34 formulas
     and are pinned strictly to ``v4_radical_rl_pool.npz`` (reported honestly as
     ``n_unique_isomers`` vs ``n_unique_formulas``).
  3. Streams individual odd-electron radical fragments ``p{idx:06d}_{i}.log`` (``q=0, mult=2``,
     ``sum(Z) % 2 == 1``, ``6 <= n_atoms <= 22``, single connected component) from
     ``wb97xd3_rad.csv``'s 345 multi-fragment (beta-scission) rows, excluding fragments whose
     *parent* formula belongs to ``World C`` (from BOTH RL and blind) and strictly excluding
     any formula/WL-4/state-graph/ID overlapping ``forb_strict`` (``World A``, ``World B`` [34],
     ``World C`` [23], ``dev15``, ``v3_bh9_04``, ``v2_bh9_rl_pool``, ``v2_bh9_blind_test``,
     ``quarantined_cyclo70``). By default (``--route-multifrag-to-blind``), all clean surviving
     fragments form ``v4_radical_blind_test.npz`` (brand-new formulas, zero overlap with RL).
  4. Optionally ingests ``20_bh9`` open-shell unimolecular reactants (``--include-bh9-open-shell``)
     and ``--extra-radical-npz NAME=PATH``, plus an optional ``--allow-t1x-h-deletion`` fallback
     only if fewer than ``--t1x-h-del-min-blind-formulas`` (default 25) unique blind formulas
     are obtained. (Never touches the 837 dropped ``t1x_m0_v1`` ``radical`` rows, which are
     closed-shell ``rdDetermineBonds`` failures.)
  5. Deduplicates by canonical ``(formula, WL4_topology, charge, uhf)``, strips all target
     fields (R-only firewall), optionally populates reactant-only ``r_elec_cond`` via
     ``tblite_gfn2_xtb`` (``--compute-tblite-elec-cond``), and writes an auditable manifest JSON
     with SHA-256 digests, pairwise zero-overlap matrices, and BE encoding statistics.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import datetime as _dt
import hashlib
import importlib.util
import json
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rxnrlvr.data import (
    ReactionRecord,
    audit_four_way_zero_overlap,
    audit_single_ended_npz,
    canonical_parent_formula,
    canonical_reactant_topology_key,
    count_connected_components,
    is_quarantined_record,
    load_bh9_refdata_reactants_single_ended,
    load_records_npz,
    load_t1x_m0_records,
    precompute_reactant_electronic_features,
    reactant_molecularity,
    save_records_npz,
)
from rxnrlvr.geometry import (
    canonical_graph_key,
    center_coords,
    compute_kekule_be_matrix,
    covalent_adjacency,
    is_valid_integer_be_matrix,
    min_interatomic_distance,
    valence_electrons,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_FROZEN_V3_DIR = Path("/data/lhshen/rxnrlvr/frozen_v3")
DEFAULT_FROZEN_V4_DIR = Path("/data/lhshen/rxnrlvr/frozen_v4")
V3_UPGRADE_FILENAMES: tuple[str, ...] = (
    "dev_hypothesis_radicals.npz",
    "v3_radical_rl_pool.npz",
    "v3_radical_blind_test.npz",
    "v3_bh9_04_external_ood.npz",
)
_RDB7_ID_RE = re.compile(r"^rdb7_rad_(\d{6})$")
_PRODUCT_LOG_RE = re.compile(r"^p\d{6}(?:_\d+)?\.log$")
_BLIND_KEY_RE = re.compile(r"(mapping_key|blind.*key)", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out if out else "unknown"
    except Exception:
        return "unknown"


def _load_rdb7_converter_module() -> Any:
    script_path = Path(__file__).resolve().parent / "v3_0_convert_rdb7_rad.py"
    spec = importlib.util.spec_from_file_location("rxnrlvr_v3_0_convert_rdb7_rad", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load converter module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _inchi_formula(inchi: str) -> str:
    s = inchi.strip()
    parts = s.split("/")
    if not s.startswith("InChI=") or len(parts) < 2 or not parts[1].strip():
        raise ValueError(f"Malformed InChI string: {inchi!r}")
    return parts[1].strip()


def _assert_safe_output_paths(v3_dir: Path, out_dir: Path, out_manifest: Path) -> None:
    """Fail closed if output paths could touch frozen_v3/, manifests/v3_*, or a blind key."""
    out_d = out_dir.resolve()
    v3_d = v3_dir.resolve()
    if out_d == v3_d or out_d == CANONICAL_FROZEN_V3_DIR.resolve():
        raise ValueError(f"Refusing to write v4 outputs into frozen_v3 directory: {out_dir}")
    if _BLIND_KEY_RE.search(out_manifest.name):
        raise ValueError(f"Refusing to write to blind-key-like path: {out_manifest}")
    if out_manifest.name.startswith("v3_"):
        raise ValueError(f"Refusing to overwrite v3 manifest filename: {out_manifest}")
    if out_manifest.resolve().parent == (REPO_ROOT / "manifests").resolve() and out_manifest.name.startswith("v3_"):
        raise ValueError(f"Refusing to overwrite frozen v3 manifest: {out_manifest}")


def _fmt_unique_vals(vals: set[float]) -> list[int | float]:
    out: list[int | float] = []
    for v in sorted(vals):
        iv = int(round(v))
        if abs(v - iv) <= 1.0e-5:
            out.append(iv)
        else:
            out.append(round(float(v), 6))
    return out


def audit_be_encoding(records: Sequence[ReactionRecord]) -> dict[str, Any]:
    """Audit Kekulé BE matrix encoding invariants and provenance across a record collection."""
    n_rec = len(records)
    off_vals: set[float] = set()
    diag_vals: set[float] = set()
    n_multi = 0
    n_triple = 0
    n_exact_e = 0
    n_valid_int = 0
    n_neg_diag = 0
    n_frac = 0
    n_parity_ok = 0
    n_odd_eq_uhf = 0
    odd_hist: Counter[str] = Counter()
    src_hist: Counter[str] = Counter()

    for rec in records:
        src = str(rec.metadata.get("b_r_source", "unknown")).strip() or "unknown"
        src_hist[src] += 1
        if rec.b_r is None:
            continue
        z = np.asarray(rec.atomic_numbers, dtype=np.int32).ravel()
        n = int(len(z))
        b = np.asarray(rec.b_r, dtype=np.float64)
        if b.shape != (n, n):
            continue
        diag = np.diag(b)
        off_mask = ~np.eye(n, dtype=bool)
        off = b[off_mask] if n > 1 else np.zeros(0, dtype=np.float64)
        for v in diag.tolist():
            if np.isfinite(v):
                diag_vals.add(round(float(v), 6))
        for v in off.tolist():
            if np.isfinite(v):
                off_vals.add(round(float(v), 6))

        if n > 0 and bool(np.any(diag < -1.0e-5)):
            n_neg_diag += 1
        if bool(np.any(np.abs(b - np.rint(b)) > 1.0e-5)):
            n_frac += 1
        if off.size > 0 and float(np.max(off)) >= 1.999:
            n_multi += 1
        if off.size > 0 and float(np.max(off)) >= 2.999:
            n_triple += 1

        target_e = sum(float(valence_electrons(int(zi))) for zi in z.tolist()) - float(rec.charge)
        if bool(np.all(np.isfinite(b))) and abs(float(b.sum()) - target_e) <= 1.0e-4:
            n_exact_e += 1
        if is_valid_integer_be_matrix(z, b, charge=rec.charge):
            n_valid_int += 1
            diag_i = np.rint(diag).astype(np.int64)
            n_odd = int(np.sum(diag_i % 2))
            odd_hist[str(n_odd)] += 1
            if n_odd % 2 == int(rec.uhf) % 2:
                n_parity_ok += 1
            if n_odd == int(rec.uhf):
                n_odd_eq_uhf += 1

    denom = float(max(n_rec, 1))
    return {
        "n_records": n_rec,
        "offdiag_unique": _fmt_unique_vals(off_vals),
        "diag_unique": _fmt_unique_vals(diag_vals),
        "n_has_multi_bond": n_multi,
        "frac_has_multi_bond": round(n_multi / denom, 6) if n_rec else 0.0,
        "n_has_triple_bond": n_triple,
        "frac_has_triple_bond": round(n_triple / denom, 6) if n_rec else 0.0,
        "n_exact_electron_sum": n_exact_e,
        "frac_exact_electron_sum": round(n_exact_e / denom, 6) if n_rec else 0.0,
        "n_valid_integer_be": n_valid_int,
        "frac_valid_integer_be": round(n_valid_int / denom, 6) if n_rec else 0.0,
        "n_negative_diag": n_neg_diag,
        "n_fractional": n_frac,
        "n_odd_diag_parity_matches_uhf": n_parity_ok,
        "frac_odd_diag_parity_matches_uhf": round(n_parity_ok / denom, 6) if n_rec else 0.0,
        "n_odd_diag_matches_uhf": n_odd_eq_uhf,
        "frac_odd_diag_matches_uhf": round(n_odd_eq_uhf / denom, 6) if n_rec else 0.0,
        "odd_diag_count_histogram": dict(sorted(odd_hist.items(), key=lambda kv: int(kv[0]))),
        "source_tag_histogram": dict(sorted(src_hist.items())),
    }


def _collect_key_sets(records: Sequence[ReactionRecord], *, covalent_scale: float = 1.25) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {
        "ids": set(),
        "formula": set(),
        "topology": set(),
        "state_graph": set(),
        "stored_graph": set(),
    }
    for rec in records:
        rid = rec.reaction_id.strip()
        if rid:
            keys["ids"].add(rid)
        keys["formula"].add(canonical_parent_formula(rec.atomic_numbers))
        adj = covalent_adjacency(rec.atomic_numbers, rec.r_coords_ang, scale=covalent_scale)
        keys["topology"].add(canonical_reactant_topology_key(rec.atomic_numbers, adj, n_iter=4))
        sg, _ = canonical_graph_key(rec.atomic_numbers, adj, charge=rec.charge, uhf=rec.uhf)
        keys["state_graph"].add(sg)
        if rec.reactant_graph_key.strip():
            keys["stored_graph"].add(rec.reactant_graph_key.strip())
    return keys


def _merge_key_sets(sets_list: Sequence[dict[str, set[str]]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {
        "ids": set(),
        "formula": set(),
        "topology": set(),
        "state_graph": set(),
        "stored_graph": set(),
    }
    for ks in sets_list:
        for k in out:
            out[k].update(ks.get(k, ()))
    return out


def _record_keys(rec: ReactionRecord, *, covalent_scale: float = 1.25) -> dict[str, str]:
    adj = covalent_adjacency(rec.atomic_numbers, rec.r_coords_ang, scale=covalent_scale)
    sg, _ = canonical_graph_key(rec.atomic_numbers, adj, charge=rec.charge, uhf=rec.uhf)
    return {
        "id": rec.reaction_id.strip(),
        "formula": canonical_parent_formula(rec.atomic_numbers),
        "topology": canonical_reactant_topology_key(rec.atomic_numbers, adj, n_iter=4),
        "state_graph": sg,
        "stored_graph": rec.reactant_graph_key.strip(),
    }


def _collides_keys(rk: dict[str, str], blocked: dict[str, set[str]]) -> list[str]:
    hits: list[str] = []
    if rk["id"] and rk["id"] in blocked["ids"]:
        hits.append("id")
    if rk["formula"] in blocked["formula"]:
        hits.append("formula")
    if rk["topology"] in blocked["topology"]:
        hits.append("topology")
    if rk["state_graph"] in blocked["state_graph"]:
        hits.append("state_graph")
    if rk["stored_graph"] and rk["stored_graph"] in blocked["stored_graph"]:
        hits.append("stored_graph")
    return hits


def _dedup_key(rec: ReactionRecord, *, covalent_scale: float = 1.25) -> tuple[str, str, int, int]:
    adj = covalent_adjacency(rec.atomic_numbers, rec.r_coords_ang, scale=covalent_scale)
    return (
        canonical_parent_formula(rec.atomic_numbers),
        canonical_reactant_topology_key(rec.atomic_numbers, adj, n_iter=4),
        int(round(float(rec.charge))),
        int(rec.uhf),
    )


def audit_multi_split_zero_overlap(
    named_splits: Sequence[tuple[str, Sequence[ReactionRecord]]],
    *,
    covalent_scale: float = 1.25,
) -> dict[str, Any]:
    """Audit strictly zero ID, WL-4 topology, state-graph, stored-graph, and formula overlap."""
    key_map = {name: _collect_key_sets(recs, covalent_scale=covalent_scale) for name, recs in named_splits}
    count_map = {name: len(recs) for name, recs in named_splits}
    names = [name for name, _ in named_splits]
    pairs: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            ka, kb = key_map[na], key_map[nb]
            id_ov = sorted(ka["ids"] & kb["ids"])
            form_ov = sorted(ka["formula"] & kb["formula"])
            topo_ov = sorted(ka["topology"] & kb["topology"])
            sg_ov = sorted(ka["state_graph"] & kb["state_graph"])
            st_ov = sorted(ka["stored_graph"] & kb["stored_graph"])
            ok = not (id_ov or form_ov or topo_ov or sg_ov or st_ov)
            pk = f"{na}__vs__{nb}"
            pairs[pk] = {
                "n_left": count_map[na],
                "n_right": count_map[nb],
                "reaction_id_overlap": len(id_ov),
                "formula_overlap": len(form_ov),
                "wl4_topology_overlap": len(topo_ov),
                "state_graph_overlap": len(sg_ov),
                "stored_graph_overlap": len(st_ov),
                "overlapping_formulas_sample": form_ov[:10],
                "overlapping_ids_sample": id_ov[:10],
                "zero_overlap_pass": ok,
            }
            if not ok:
                failures.append(
                    f"{pk}: id={len(id_ov)}, formula={len(form_ov)} ({form_ov[:3]}), "
                    f"wl4={len(topo_ov)}, state_graph={len(sg_ov)}, stored_graph={len(st_ov)}"
                )

    return {
        "schema": "rxnrlvr-multi-split-zero-overlap/v1",
        "splits": {name: {"n_records": count_map[name], "n_unique_formulas": len(key_map[name]["formula"])} for name in names},
        "pairwise": pairs,
        "failures": failures,
        "zero_overlap_pass": len(failures) == 0,
    }


def _load_rdb7_reactant_lookup(csv_path: Path | None) -> dict[int, tuple[str, str]]:
    """Map CSV ``idx -> (rinchi, rsmi)`` (strictly reactant columns only)."""
    if csv_path is None or not csv_path.exists():
        return {}
    lookup: dict[int, tuple[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not {"idx", "rinchi", "rsmi"}.issubset(set(reader.fieldnames)):
            return {}
        for row in reader:
            idx_s = str(row.get("idx", "")).strip()
            if not re.fullmatch(r"\d+", idx_s):
                continue
            rinchi = str(row.get("rinchi", "")).strip()
            rsmi = str(row.get("rsmi", "")).strip()
            if rinchi or rsmi:
                lookup[int(idx_s)] = (rinchi, rsmi)
    return lookup


def upgrade_records_to_kekule_be(
    records: Sequence[ReactionRecord],
    *,
    rdb7_reactant_lookup: dict[int, tuple[str, str]] | None = None,
    covalent_scale: float = 1.25,
) -> list[ReactionRecord]:
    """Return R-only copies of ``records`` with upgraded Kekulé + open-shell ``b_r``."""
    lookup = rdb7_reactant_lookup or {}
    upgraded: list[ReactionRecord] = []
    for rec in records:
        z = np.asarray(rec.atomic_numbers, dtype=np.int32).copy()
        coords = np.asarray(rec.r_coords_ang, dtype=np.float64).copy()
        form = canonical_parent_formula(z)
        rinchi: str | None = None
        rsmi: str | None = None
        m = _RDB7_ID_RE.fullmatch(rec.reaction_id.strip())
        if m is not None:
            pair = lookup.get(int(m.group(1)))
            if pair is not None:
                cand_inchi, cand_smi = pair
                try:
                    if cand_inchi and _inchi_formula(cand_inchi) == form:
                        rinchi = cand_inchi
                except ValueError:
                    rinchi = None
                if cand_smi and "." not in cand_smi:
                    rsmi = cand_smi

        b_kek, b_src = compute_kekule_be_matrix(
            z,
            coords_ang=coords,
            adj=None,
            charge=rec.charge,
            uhf=rec.uhf,
            smiles=rsmi,
            inchi=rinchi,
            covalent_scale=covalent_scale,
        )
        new_meta = dict(rec.metadata)
        new_meta["b_r_source"] = b_src
        rec_up = replace(
            rec,
            atomic_numbers=z,
            r_coords_ang=coords,
            b_r=b_kek.astype(np.float32),
            r_elec_cond=(rec.r_elec_cond.copy() if rec.r_elec_cond is not None else None),
            formula=form,
            metadata=new_meta,
        )
        upgraded.append(
            rec_up.strip_targets_for_single_ended(
                require_unimolecular=True,
                covalent_scale=covalent_scale,
            )
        )
    return upgraded


def _summarize_split(
    recs: Sequence[ReactionRecord],
    *,
    path: Path | None,
    sha256: str | None,
    n_bytes: int | None,
    firewall_audit: dict[str, Any] | None,
    covalent_scale: float = 1.25,
) -> dict[str, Any]:
    n_atoms = [r.n_atoms for r in recs]
    elems = sorted({int(z) for r in recs for z in r.atomic_numbers.tolist()})
    formulas = sorted({canonical_parent_formula(r.atomic_numbers) for r in recs})
    wl4_set = {
        canonical_reactant_topology_key(
            r.atomic_numbers,
            covalent_adjacency(r.atomic_numbers, r.r_coords_ang, scale=covalent_scale),
            n_iter=4,
        )
        for r in recs
    }
    iso_set = {_dedup_key(r, covalent_scale=covalent_scale) for r in recs}
    ds_counts = Counter(r.dataset for r in recs)
    q_counts = Counter(str(int(round(float(r.charge)))) for r in recs)
    u_counts = Counter(str(int(r.uhf)) for r in recs)
    return {
        "path": str(path) if path is not None else None,
        "sha256": sha256,
        "bytes": n_bytes,
        "n_records": len(recs),
        "n_unique_isomers": len(iso_set),
        "n_unique_wl4_topologies": len(wl4_set),
        "n_unique_formulas": len(formulas),
        "summary_label": f"{len(iso_set)} isomers / {len(formulas)} formulas",
        "n_open_shell": sum(1 for r in recs if r.uhf > 0),
        "n_charged": sum(1 for r in recs if abs(float(r.charge)) > 0.5),
        "n_atoms_range": [min(n_atoms), max(n_atoms)] if n_atoms else None,
        "elements": elems,
        "charge_counts": dict(sorted(q_counts.items())),
        "uhf_counts": dict(sorted(u_counts.items())),
        "dataset_counts": dict(sorted(ds_counts.items())),
        "r_elec_cond_populated": sum(1 for r in recs if r.r_elec_cond is not None),
        "be_encoding_audit": audit_be_encoding(recs),
        "single_ended_firewall_audit": firewall_audit,
    }


def _inspect_fragment_smiles_rdkit(frag_smi: str) -> dict[str, Any] | None:
    """Parse one fragment SMILES with RDKit and return formula/charge/spin/canonical SMILES."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    mol = Chem.MolFromSmiles(frag_smi, params)
    if mol is None:
        return None
    mol.UpdatePropertyCache(strict=False)
    n_pending = sum(int(a.GetNumImplicitHs()) + int(a.GetNumExplicitHs()) for a in mol.GetAtoms())
    mol_h = Chem.AddHs(mol) if n_pending > 0 else mol
    if len(Chem.GetMolFrags(mol_h)) != 1:
        return None
    z_list = [int(a.GetAtomicNum()) for a in mol_h.GetAtoms()]
    z_arr = np.asarray(z_list, dtype=np.int32)
    chg = sum(int(a.GetFormalCharge()) for a in mol_h.GetAtoms())
    n_rad = sum(int(a.GetNumRadicalElectrons()) for a in mol_h.GetAtoms())
    sum_z = int(sum(z_list))
    mol_clean = Chem.Mol(mol_h)
    for atom in mol_clean.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        mol_no_h = Chem.RemoveHs(mol_clean)
        canon_smi = Chem.MolToSmiles(mol_no_h, canonical=True, isomericSmiles=True)
    except Exception:
        canon_smi = Chem.MolToSmiles(mol_clean, canonical=True, isomericSmiles=True)
    return {
        "formula": canonical_parent_formula(z_arr),
        "n_atoms": int(len(z_list)),
        "sum_z": sum_z,
        "charge": int(chg),
        "n_rad": int(n_rad),
        "canon_smi": canon_smi,
    }


def _harvest_rdb7_products(
    csv_path: Path,
    tar_path: Path,
    *,
    tar_prefix: str,
    blocked_rl_formulas: set[str],
    blocked_blind_formulas: set[str],
    excluded_parent_formulas: set[str],
    dev15_formulas: set[str],
    max_atoms: int,
    min_frag_atoms: int,
    covalent_scale: float,
    min_dist_ang: float,
) -> tuple[list[ReactionRecord], list[ReactionRecord], dict[str, Any]]:
    """Stream unimolecular ``p{idx}.log`` and multi-fragment ``p{idx}_{i}.log`` from RDB7-Rad.

    Never opens ``ts*.log`` or ``r*.log`` members and never writes ``pinchi``/``psmi`` into output records.
    """
    conv_mod = _load_rdb7_converter_module()
    if not csv_path.exists():
        raise FileNotFoundError(f"RDB7-Rad CSV not found: {csv_path}")
    if not tar_path.exists():
        raise FileNotFoundError(f"RDB7-Rad tar.gz not found: {tar_path}")

    try:
        import rdkit  # noqa: F401

        has_rdkit = True
    except Exception:
        has_rdkit = False

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not {"idx", "psmi", "pinchi"}.issubset(set(reader.fieldnames)):
            raise ValueError(f"RDB7-Rad CSV {csv_path} missing required columns idx/psmi/pinchi")
        raw_rows = list(reader)

    stats: Counter[str] = Counter()
    prefix = tar_prefix.strip().rstrip("/")
    unimol_by_pinchi: dict[str, list[dict[str, Any]]] = defaultdict(list)
    multifrag_by_canon: dict[str, list[dict[str, Any]]] = defaultdict(list)
    multifrag_fallback_requests: list[dict[str, Any]] = []

    for row in raw_rows:
        idx_s = str(row.get("idx", "")).strip()
        if not re.fullmatch(r"\d+", idx_s):
            continue
        idx_i = int(idx_s)
        psmi = str(row.get("psmi", "")).strip()
        pinchi = str(row.get("pinchi", "")).strip()
        rinchi = str(row.get("rinchi", "")).strip()
        parent_formula = ""
        if rinchi:
            try:
                parent_formula = _inchi_formula(rinchi)
            except ValueError:
                parent_formula = ""

        if not psmi:
            stats["csv_empty_psmi"] += 1
            continue

        if "." not in psmi:
            stats["csv_unimol_rows"] += 1
            if not pinchi:
                stats["unimol_missing_pinchi"] += 1
                continue
            try:
                p_form = _inchi_formula(pinchi)
            except ValueError:
                stats["unimol_bad_pinchi"] += 1
                continue
            if "." in p_form:
                stats["unimol_multicomp_pinchi"] += 1
                continue
            unimol_by_pinchi[pinchi].append(
                {
                    "idx": idx_i,
                    "psmi": psmi,
                    "pinchi": pinchi,
                    "formula": p_form,
                    "parent_formula": parent_formula,
                }
            )
        else:
            stats["csv_multifrag_rows"] += 1
            if parent_formula and parent_formula in excluded_parent_formulas:
                stats["multifrag_rows_skipped_excluded_parent"] += 1
                continue
            frags = [f.strip() for f in psmi.split(".")]
            for frag_i, frag_smi in enumerate(frags):
                if not frag_smi:
                    continue
                if has_rdkit:
                    parsed = _inspect_fragment_smiles_rdkit(frag_smi)
                    if parsed is None:
                        stats["multifrag_smiles_parse_fail"] += 1
                        continue
                    if parsed["charge"] != 0 or parsed["n_rad"] != 1 or ((parsed["sum_z"] - parsed["charge"]) % 2 != 1):
                        stats["multifrag_non_doublet_skipped"] += 1
                        continue
                    if parsed["n_atoms"] < min_frag_atoms or parsed["n_atoms"] > max_atoms:
                        stats["multifrag_size_skipped"] += 1
                        continue
                    if parsed["formula"] in blocked_blind_formulas:
                        stats["multifrag_blocked_formula_skipped"] += 1
                        continue
                    multifrag_by_canon[parsed["canon_smi"]].append(
                        {
                            "idx": idx_i,
                            "frag_i": frag_i,
                            "frag_smi": frag_smi,
                            "formula": parsed["formula"],
                            "canon_smi": parsed["canon_smi"],
                            "parent_formula": parent_formula,
                        }
                    )
                else:
                    multifrag_fallback_requests.append(
                        {
                            "idx": idx_i,
                            "frag_i": frag_i,
                            "frag_smi": frag_smi,
                            "formula": "",
                            "canon_smi": "",
                            "parent_formula": parent_formula,
                        }
                    )

    stats["unimol_unique_pinchi_total"] = len(unimol_by_pinchi)
    needed_unimol: dict[str, dict[str, Any]] = {}
    for pinchi in sorted(unimol_by_pinchi.keys()):
        grp = sorted(unimol_by_pinchi[pinchi], key=lambda x: x["idx"])
        rep = grp[0]
        if rep["formula"] in blocked_rl_formulas:
            stats["unimol_skipped_blocked_rl_formula"] += 1
            continue
        rel = f"rxn{rep['idx']:06d}/p{rep['idx']:06d}.log"
        mname = f"{prefix}/{rel}" if prefix else rel
        if not _PRODUCT_LOG_RE.fullmatch(Path(mname).name):
            raise ValueError(f"Firewall violation: refusing non-product member {mname!r}")
        needed_unimol[mname] = rep

    needed_multifrag: dict[str, dict[str, Any]] = {}
    if has_rdkit:
        stats["multifrag_unique_canon_after_prefilter"] = len(multifrag_by_canon)
        for canon_smi in sorted(multifrag_by_canon.keys()):
            grp = sorted(multifrag_by_canon[canon_smi], key=lambda x: (x["idx"], x["frag_i"]))
            # Request lowest-(idx, frag_i) plus 1 backup if present in case first log fails/swaps.
            for cand in grp[:2]:
                rel = f"rxn{cand['idx']:06d}/p{cand['idx']:06d}_{cand['frag_i']}.log"
                mname = f"{prefix}/{rel}" if prefix else rel
                if not _PRODUCT_LOG_RE.fullmatch(Path(mname).name):
                    raise ValueError(f"Firewall violation: refusing non-product member {mname!r}")
                needed_multifrag[mname] = cand
    else:
        for cand in sorted(multifrag_fallback_requests, key=lambda x: (x["idx"], x["frag_i"])):
            rel = f"rxn{cand['idx']:06d}/p{cand['idx']:06d}_{cand['frag_i']}.log"
            mname = f"{prefix}/{rel}" if prefix else rel
            if not _PRODUCT_LOG_RE.fullmatch(Path(mname).name):
                raise ValueError(f"Firewall violation: refusing non-product member {mname!r}")
            needed_multifrag[mname] = cand

    parsed_unimol: dict[str, tuple[np.ndarray, np.ndarray, float, int]] = {}
    parsed_multifrag: dict[str, tuple[np.ndarray, np.ndarray, float, int]] = {}
    opened_unimol: set[str] = set()
    opened_multifrag: set[str] = set()
    n_needed_total = len(needed_unimol) + len(needed_multifrag)
    n_scanned = 0
    n_unimol_opened = 0
    n_multifrag_opened = 0

    if n_needed_total > 0:
        with tarfile.open(tar_path, "r|gz") as tf:
            for member in tf:
                n_scanned += 1
                if not member.isfile():
                    continue
                mname = member.name.lstrip("./")
                is_uni = mname in needed_unimol
                is_mf = mname in needed_multifrag
                if not (is_uni or is_mf):
                    continue
                base = Path(mname).name
                if not _PRODUCT_LOG_RE.fullmatch(base):
                    raise ValueError(f"Firewall violation: refusing non-product tar member {mname!r}")
                fh_log = tf.extractfile(member)
                if fh_log is None:
                    stats["tar_extract_none"] += 1
                    continue
                text = fh_log.read().decode("utf-8", errors="strict")
                if is_uni:
                    n_unimol_opened += 1
                    opened_unimol.add(mname)
                    try:
                        parsed_unimol[mname] = conv_mod.parse_qchem_reactant_log(
                            text, label=mname, allow_other_states=False
                        )
                    except ValueError:
                        stats["unimol_log_parse_skipped"] += 1
                else:
                    n_multifrag_opened += 1
                    opened_multifrag.add(mname)
                    try:
                        parsed_multifrag[mname] = conv_mod.parse_qchem_reactant_log(
                            text, label=mname, allow_other_states=False
                        )
                    except ValueError:
                        stats["multifrag_log_state_or_parse_skipped"] += 1
                if (n_unimol_opened + n_multifrag_opened) >= n_needed_total:
                    break

    unimol_records: list[ReactionRecord] = []
    for mname, info in sorted(needed_unimol.items(), key=lambda kv: kv[1]["idx"]):
        parsed = parsed_unimol.get(mname)
        if parsed is None:
            if mname not in opened_unimol:
                stats["unimol_log_missing_in_tar"] += 1
            continue
        z, coords_raw, charge, uhf = parsed
        if len(z) > max_atoms or uhf <= 0:
            stats["unimol_size_or_spin_skipped"] += 1
            continue
        form = canonical_parent_formula(z)
        if form != info["formula"]:
            stats["unimol_formula_mismatch_skipped"] += 1
            continue
        coords_c = center_coords(coords_raw)
        if min_interatomic_distance(coords_c) < min_dist_ang:
            stats["unimol_clash_skipped"] += 1
            continue
        n_comp = reactant_molecularity(z, coords_c, covalent_scale=covalent_scale)
        if n_comp != 1:
            stats["unimol_non_unimol_skipped"] += 1
            continue
        target_e = sum(valence_electrons(int(zi)) for zi in z.tolist()) - int(round(charge))
        if target_e % 2 != uhf % 2:
            stats["unimol_parity_skipped"] += 1
            continue
        b_kek, b_src = compute_kekule_be_matrix(
            z,
            coords_ang=coords_c,
            adj=None,
            charge=charge,
            uhf=uhf,
            smiles=info["psmi"],
            inchi=info["pinchi"],
            covalent_scale=covalent_scale,
        )
        fam = f"rdb7_rad_prod:{form.lower()}"
        rec = ReactionRecord(
            reaction_id=f"rdb7_rad_p_{info['idx']:06d}",
            dataset="rdb7_rad_prod_r_only",
            atomic_numbers=z.astype(np.int32),
            r_coords_ang=coords_c.astype(np.float64),
            charge=float(charge),
            uhf=int(uhf),
            b_r=b_kek.astype(np.float32),
            mechanism_class=fam,
            formula=form,
            parent_group=form,
            reaction_family=fam,
            n_components_r=n_comp,
            metadata={"stoich_n_reactants": 1, "b_r_source": b_src},
        ).strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=covalent_scale)
        unimol_records.append(rec)

    multifrag_records: list[ReactionRecord] = []
    seen_canon: set[str] = set()
    n_from_dev15_parent = 0
    for mname, info in sorted(needed_multifrag.items(), key=lambda kv: (kv[1]["idx"], kv[1]["frag_i"])):
        canon = info["canon_smi"]
        if canon and canon in seen_canon:
            continue
        parsed = parsed_multifrag.get(mname)
        if parsed is None:
            if mname not in opened_multifrag:
                stats["multifrag_log_missing_in_tar"] += 1
            continue
        z, coords_raw, charge, uhf = parsed
        if int(round(charge)) != 0 or uhf != 1:
            stats["multifrag_non_doublet_skipped"] += 1
            continue
        if (int(np.sum(z)) - int(round(charge))) % 2 != 1:
            stats["multifrag_non_doublet_skipped"] += 1
            continue
        if len(z) < min_frag_atoms or len(z) > max_atoms:
            stats["multifrag_size_skipped"] += 1
            continue
        form = canonical_parent_formula(z)
        if info["formula"] and form != info["formula"]:
            stats["multifrag_formula_mismatch_skipped"] += 1
            continue
        if form in blocked_blind_formulas:
            stats["multifrag_blocked_formula_skipped"] += 1
            continue
        coords_c = center_coords(coords_raw)
        if min_interatomic_distance(coords_c) < min_dist_ang:
            stats["multifrag_clash_skipped"] += 1
            continue
        n_comp = reactant_molecularity(z, coords_c, covalent_scale=covalent_scale)
        if n_comp != 1:
            stats["multifrag_non_unimol_skipped"] += 1
            continue
        target_e = sum(valence_electrons(int(zi)) for zi in z.tolist()) - int(round(charge))
        if target_e % 2 != uhf % 2:
            stats["multifrag_parity_skipped"] += 1
            continue
        b_kek, b_src = compute_kekule_be_matrix(
            z,
            coords_ang=coords_c,
            adj=None,
            charge=charge,
            uhf=uhf,
            smiles=info["frag_smi"],
            inchi=None,
            covalent_scale=covalent_scale,
        )
        fam = f"rdb7_rad_frag:{form.lower()}"
        rec = ReactionRecord(
            reaction_id=f"rdb7_rad_p_{info['idx']:06d}_{info['frag_i']}",
            dataset="rdb7_rad_frag_r_only",
            atomic_numbers=z.astype(np.int32),
            r_coords_ang=coords_c.astype(np.float64),
            charge=float(charge),
            uhf=int(uhf),
            b_r=b_kek.astype(np.float32),
            mechanism_class=fam,
            formula=form,
            parent_group=form,
            reaction_family=fam,
            n_components_r=n_comp,
            metadata={"stoich_n_reactants": 1, "b_r_source": b_src},
        ).strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=covalent_scale)
        if canon:
            seen_canon.add(canon)
        if info["parent_formula"] and info["parent_formula"] in dev15_formulas:
            n_from_dev15_parent += 1
        multifrag_records.append(rec)

    summary = {
        "rdkit_available": has_rdkit,
        "n_csv_rows": len(raw_rows),
        "n_tar_members_scanned": n_scanned,
        "n_unimol_logs_opened": n_unimol_opened,
        "n_multifrag_logs_opened": n_multifrag_opened,
        "n_ts_logs_opened": 0,
        "n_r_logs_opened": 0,
        "n_unimol_harvested": len(unimol_records),
        "n_multifrag_harvested": len(multifrag_records),
        "n_multifrag_from_dev15_parent": n_from_dev15_parent,
        "counts": dict(sorted(stats.items())),
    }
    return unimol_records, multifrag_records, summary


def _generate_t1x_h_deletion_radicals(
    world_a: Sequence[ReactionRecord],
    *,
    blocked_formulas: set[str],
    min_atoms: int,
    max_atoms: int,
    target_new_formulas: int,
    covalent_scale: float,
    min_dist_ang: float,
    seed: int,
) -> tuple[list[ReactionRecord], dict[str, Any]]:
    """Optional fallback: rigid 1-H deletion doublet radicals from neutral closed-shell T1x train."""
    by_formula: dict[str, list[ReactionRecord]] = defaultdict(list)
    seen_parent_topo: set[str] = set()
    seen_child_dedup: set[tuple[str, str, int, int]] = set()
    out_idx = 0

    for rec in sorted(world_a, key=lambda r: r.reaction_id.strip()):
        if "train" not in rec.dataset.lower():
            continue
        if abs(float(rec.charge)) > 1.0e-6 or int(rec.uhf) != 0:
            continue
        n = rec.n_atoms
        if (n - 1) < min_atoms or (n - 1) > max_atoms:
            continue
        z = np.asarray(rec.atomic_numbers, dtype=np.int32)
        coords = np.asarray(rec.r_coords_ang, dtype=np.float64)
        adj = covalent_adjacency(z, coords, scale=covalent_scale)
        p_topo = canonical_reactant_topology_key(z, adj, n_iter=4)
        if p_topo in seen_parent_topo:
            continue
        seen_parent_topo.add(p_topo)

        for h_idx in range(n):
            if int(z[h_idx]) != 1 or int(np.sum(adj[h_idx])) != 1:
                continue
            keep = [i for i in range(n) if i != h_idx]
            z_sub = z[keep].copy()
            c_sub = center_coords(coords[keep].copy())
            if int(np.sum(z_sub)) % 2 != 1:
                continue
            form = canonical_parent_formula(z_sub)
            if form in blocked_formulas:
                continue
            if min_interatomic_distance(c_sub) < min_dist_ang:
                continue
            adj_sub = covalent_adjacency(z_sub, c_sub, scale=covalent_scale)
            if count_connected_components(adj_sub) != 1:
                continue
            dk = (form, canonical_reactant_topology_key(z_sub, adj_sub, n_iter=4), 0, 1)
            if dk in seen_child_dedup:
                continue
            seen_child_dedup.add(dk)
            b_kek, b_src = compute_kekule_be_matrix(
                z_sub,
                coords_ang=c_sub,
                adj=None,
                charge=0.0,
                uhf=1,
                covalent_scale=covalent_scale,
            )
            fam = f"t1x_hdel:{form.lower()}"
            child = ReactionRecord(
                reaction_id=f"t1x_hdel_{out_idx:06d}",
                dataset="t1x_h_deletion_r_only",
                atomic_numbers=z_sub,
                r_coords_ang=c_sub,
                charge=0.0,
                uhf=1,
                b_r=b_kek.astype(np.float32),
                mechanism_class=fam,
                formula=form,
                parent_group=form,
                reaction_family=fam,
                n_components_r=1,
                metadata={"stoich_n_reactants": 1, "b_r_source": b_src},
            ).strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=covalent_scale)
            by_formula[form].append(child)
            out_idx += 1

    forms = sorted(by_formula.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(forms)
    chosen_forms = sorted(forms[: max(0, int(target_new_formulas))])
    selected: list[ReactionRecord] = []
    for f in chosen_forms:
        selected.append(sorted(by_formula[f], key=lambda r: r.reaction_id)[0])
    return selected, {
        "n_candidate_formulas": len(by_formula),
        "n_candidate_isomers": sum(len(v) for v in by_formula.values()),
        "n_selected_formulas": len(chosen_forms),
        "n_selected_records": len(selected),
        "geometry_note": "unrelaxed rigid 1-H deletion from neutral closed-shell T1x train reactant",
    }


def partition_expanded_pool_by_formula(
    world_b: Sequence[ReactionRecord],
    *,
    unimol_candidates: Sequence[ReactionRecord],
    multifrag_candidates: Sequence[ReactionRecord],
    other_candidates: Sequence[ReactionRecord],
    blocked_rl: dict[str, set[str]],
    blocked_blind: dict[str, set[str]],
    route_multifrag_to_blind: bool = True,
    blind_formula_fraction: float = 0.20,
    blind_fraction_base: str = "total",
    seed: int = 20261219,
    covalent_scale: float = 1.25,
) -> tuple[list[ReactionRecord], list[ReactionRecord], dict[str, Any]]:
    """Deduplicate and split candidates into formula-disjoint ``(v4_rl, v4_blind)``."""
    v4_rl: list[ReactionRecord] = [r for r in sorted(world_b, key=lambda x: x.reaction_id.strip())]
    v4_blind: list[ReactionRecord] = []
    seen_dedup: set[tuple[str, str, int, int]] = {_dedup_key(r, covalent_scale=covalent_scale) for r in v4_rl}
    seen_ids: set[str] = {r.reaction_id.strip() for r in v4_rl}
    wb_keys = _collect_key_sets(v4_rl, covalent_scale=covalent_scale)
    stats: Counter[str] = Counter()
    stats["world_b_pinned_to_rl"] = len(v4_rl)

    pinned_rl_formulas: set[str] = set(wb_keys["formula"])
    free_by_formula: dict[str, list[ReactionRecord]] = defaultdict(list)

    def _try_admit(rec: ReactionRecord, bucket: str) -> None:
        rid = rec.reaction_id.strip()
        if not rid or rid in seen_ids:
            stats[f"{bucket}_dup_id"] += 1
            return
        if int(rec.uhf) <= 0:
            stats[f"{bucket}_closed_shell"] += 1
            return
        bad_q, _ = is_quarantined_record(rec, covalent_scale=covalent_scale)
        if bad_q:
            stats[f"{bucket}_quarantined"] += 1
            return
        rk = _record_keys(rec, covalent_scale=covalent_scale)
        if _collides_keys(rk, blocked_rl):
            stats[f"{bucket}_blocked_rl"] += 1
            return
        dk = _dedup_key(rec, covalent_scale=covalent_scale)
        if dk in seen_dedup:
            stats[f"{bucket}_dedup_wl4"] += 1
            return
        if bucket == "multifrag" and _collides_keys(rk, blocked_blind):
            stats[f"{bucket}_blocked_blind"] += 1
            return
        if rk["formula"] in pinned_rl_formulas or bool(_collides_keys(rk, wb_keys)):
            if bucket == "multifrag":
                stats["multifrag_blocked_pinned_rl_formula"] += 1
                return
            seen_dedup.add(dk)
            seen_ids.add(rid)
            v4_rl.append(rec)
            pinned_rl_formulas.add(rk["formula"])
            stats[f"{bucket}_pinned_to_rl"] += 1
            return
        if _collides_keys(rk, blocked_blind):
            # Overlaps v2_bh9_rl_pool or v2_bh9_blind_test (allowed in RL only if not in blocked_rl).
            seen_dedup.add(dk)
            seen_ids.add(rid)
            v4_rl.append(rec)
            pinned_rl_formulas.add(rk["formula"])
            stats[f"{bucket}_pinned_to_rl_v2_bh9"] += 1
            return

        seen_dedup.add(dk)
        seen_ids.add(rid)
        if bucket == "multifrag" and route_multifrag_to_blind:
            v4_blind.append(rec)
            stats["multifrag_routed_to_blind"] += 1
        else:
            free_by_formula[rk["formula"]].append(rec)
            stats[f"{bucket}_free_eligible"] += 1

    # Admit World-B-pinned unimolecular and other candidates before multi-frag to keep formulas clean.
    for rec in sorted(unimol_candidates, key=lambda x: x.reaction_id.strip()):
        _try_admit(rec, "unimol")
    for rec in sorted(other_candidates, key=lambda x: x.reaction_id.strip()):
        _try_admit(rec, "other")
    for rec in sorted(multifrag_candidates, key=lambda x: x.reaction_id.strip()):
        _try_admit(rec, "multifrag")

    blind_formulas_so_far = {canonical_parent_formula(r.atomic_numbers) for r in v4_blind}
    # If any free formula happened to collide with an already-routed blind formula, keep it in blind.
    for f in sorted(list(free_by_formula.keys())):
        if f in blind_formulas_so_far:
            v4_blind.extend(free_by_formula.pop(f))
            stats["free_merged_into_blind_same_formula"] += 1

    free_forms = sorted(free_by_formula.keys())
    if free_forms:
        rng = np.random.default_rng(seed)
        rng.shuffle(free_forms)
        frac = float(np.clip(blind_formula_fraction, 0.0, 1.0))
        if blind_fraction_base == "total":
            total_f = len(pinned_rl_formulas) + len(blind_formulas_so_far) + len(free_forms)
            target_blind_f = max(0, int(round(total_f * frac)) - len(blind_formulas_so_far))
        else:
            target_blind_f = int(round(len(free_forms) * frac))
        if len(blind_formulas_so_far) == 0 and len(free_forms) >= 2 and frac > 0.0:
            target_blind_f = max(1, target_blind_f)
        target_blind_f = min(len(free_forms), target_blind_f)
        for idx_f, form in enumerate(free_forms):
            if idx_f < target_blind_f:
                v4_blind.extend(free_by_formula[form])
                stats["free_formula_to_blind"] += 1
            else:
                v4_rl.extend(free_by_formula[form])
                stats["free_formula_to_rl"] += 1

    v4_rl.sort(key=lambda r: r.reaction_id.strip())
    v4_blind.sort(key=lambda r: r.reaction_id.strip())
    return v4_rl, v4_blind, dict(sorted(stats.items()))


def _load_world_a(
    t1x_dir: Path | None,
    t1x_m0_npz: Path | None,
    skip_world_a: bool,
) -> tuple[list[ReactionRecord], dict[str, Any]]:
    if skip_world_a:
        return [], {"status": "skipped_by_flag", "n_records": 0}
    records: list[ReactionRecord] = []
    files_meta: dict[str, Any] = {}
    if t1x_dir is not None and t1x_dir.is_dir():
        paths = [t1x_dir / f"t1x_elec_{sp}.npz" for sp in ("train", "val", "test")]
        if all(p.exists() for p in paths):
            for p in paths:
                recs = load_records_npz(p, include_targets=False)
                records.extend(recs)
                files_meta[p.name] = {"path": str(p), "sha256": _sha256_file(p), "n_records": len(recs)}
            return records, {"source_mode": "frozen_t1x_elec_dir", "files": files_meta, "n_records": len(records)}
    if t1x_m0_npz is not None and t1x_m0_npz.exists():
        for sp in ("train", "val", "test"):
            recs = load_t1x_m0_records(t1x_m0_npz, split=sp)
            records.extend(recs)
        files_meta[t1x_m0_npz.name] = {"path": str(t1x_m0_npz), "sha256": _sha256_file(t1x_m0_npz)}
        return records, {"source_mode": "t1x_m0_npz", "files": files_meta, "n_records": len(records)}
    raise FileNotFoundError(
        f"World A Transition1x not found (checked t1x_dir={t1x_dir}, t1x_m0_npz={t1x_m0_npz}); "
        "pass --skip-world-a for isolated synthetic tests."
    )


def _parse_extra_specs(specs: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in specs:
        if "=" in raw:
            name, p_str = raw.split("=", 1)
            out.append((name.strip(), Path(p_str.strip())))
        else:
            p = Path(raw.strip())
            out.append((p.stem, p))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build Milestone v4 Kekulé-upgraded and expanded R-only radical pools."
    )
    ap.add_argument("--upgrade-v3-splits", action="store_true", help="Mode A: upgrade frozen_v3 splits with Kekulé b_r.")
    ap.add_argument("--build-expanded-pool", action="store_true", help="Mode B: build expanded v4 RL pool + blind test.")
    ap.add_argument("--v3-dir", type=Path, default=CANONICAL_FROZEN_V3_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FROZEN_V4_DIR)
    ap.add_argument("--out-manifest", type=Path, default=REPO_ROOT / "manifests" / "v4_radical_splits_v1.json")
    ap.add_argument("--t1x-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/frozen"))
    ap.add_argument(
        "--t1x-m0-npz",
        type=Path,
        default=Path(os.environ.get("RXNRLVR_T1X_NPZ", str(Path.home() / "data/t1x/t1x_m0_v1.npz"))),
    )
    ap.add_argument("--skip-world-a", action="store_true", help="Skip World A T1x (synthetic tests only).")
    ap.add_argument("--rdb7-csv", type=Path, default=Path("/data/lhshen/rxnrlvr/external/rdb7_rad/wb97xd3_rad.csv"))
    ap.add_argument("--rdb7-tar", type=Path, default=Path("/data/lhshen/rxnrlvr/external/rdb7_rad/wb97xd3_rad.tar.gz"))
    ap.add_argument("--tar-prefix", type=str, default="wb97xd3_rad")
    ap.add_argument("--skip-rdb7-products", action="store_true")
    ap.add_argument("--include-bh9-open-shell", action="store_true")
    ap.add_argument("--refdata-root", type=Path, default=Path("/data/lhshen/xtbflow-v2/datasets/refdata"))
    ap.add_argument("--bh9-frozen-dir", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen"))
    ap.add_argument("--v2-manifest", type=Path, default=REPO_ROOT / "manifests" / "ood_splits_v1.json")
    ap.add_argument("--no-block-v2-bh9-blind", action="store_true", help="Do not block v2 bh9_blind_test formulas from v4 blind.")
    ap.add_argument("--exclude-bh9-family", action="append", default=[])
    ap.add_argument("--extra-radical-npz", action="append", default=[])
    ap.add_argument("--quarantined-cyclo70-npz", type=Path, default=None)
    ap.add_argument("--max-atoms", type=int, default=22)
    ap.add_argument("--min-frag-atoms", type=int, default=6)
    ap.add_argument("--covalent-scale", type=float, default=1.25)
    ap.add_argument("--min-dist-ang", type=float, default=0.60)
    ap.add_argument(
        "--exclude-parent-splits",
        nargs="*",
        default=["world_c"],
        choices=["world_c", "dev15", "v3_bh9_04", "world_a"],
        help="Exclude multi-fragment products whose parent reactant formula lies in these splits (default: world_c).",
    )
    ap.add_argument(
        "--no-route-multifrag-to-blind",
        action="store_true",
        help="Instead of routing all clean multi-frag radicals to v4 blind, split them via --blind-formula-fraction.",
    )
    ap.add_argument("--blind-formula-fraction", type=float, default=0.20)
    ap.add_argument("--blind-fraction-base", choices=["total", "free"], default="total")
    ap.add_argument("--min-blind-records", type=int, default=1)
    ap.add_argument("--min-blind-formulas", type=int, default=0)
    ap.add_argument(
        "--allow-t1x-h-deletion",
        action="store_true",
        help="Optional fallback: add rigid 1-H-deletion T1x radicals only if blind formulas < --t1x-h-del-min-blind-formulas.",
    )
    ap.add_argument("--t1x-h-del-min-blind-formulas", type=int, default=25)
    ap.add_argument("--t1x-h-del-target-formulas", type=int, default=30)
    ap.add_argument("--force-t1x-h-deletion", action="store_true")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--compute-tblite-elec-cond", action="store_true")
    ap.add_argument("--recompute-elec-cond", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--allow-missing-optional-splits", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def build_v4_radical_pool(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    if not args.upgrade_v3_splits and not args.build_expanded_pool:
        raise ValueError("Specify at least one of --upgrade-v3-splits or --build-expanded-pool")
    _assert_safe_output_paths(args.v3_dir, args.out_dir, args.out_manifest)

    cov_scale = float(args.covalent_scale)
    rdb7_lookup = _load_rdb7_reactant_lookup(args.rdb7_csv)

    gate_failures: list[str] = []
    v3_loaded: dict[str, list[ReactionRecord]] = {}
    v3_upgraded: dict[str, list[ReactionRecord]] = {}
    v3_before_audit: dict[str, Any] = {}
    v3_source_meta: dict[str, Any] = {}

    if args.upgrade_v3_splits or args.build_expanded_pool:
        for fname in V3_UPGRADE_FILENAMES:
            stem = Path(fname).stem
            p = args.v3_dir / fname
            if not p.exists():
                if args.allow_missing_optional_splits or (
                    (not args.upgrade_v3_splits) and stem not in ("v3_radical_rl_pool", "v3_radical_blind_test", "dev_hypothesis_radicals")
                ):
                    v3_loaded[stem] = []
                    continue
                raise FileNotFoundError(f"Required frozen_v3 split not found: {p}")
            recs = load_records_npz(p, require_single_ended=True)
            v3_loaded[stem] = recs
            v3_source_meta[stem] = {"path": str(p), "sha256": _sha256_file(p), "n_records": len(recs)}
            v3_before_audit[stem] = audit_be_encoding(recs)

    if args.upgrade_v3_splits:
        for stem, recs in v3_loaded.items():
            if not recs:
                continue
            v3_upgraded[stem] = upgrade_records_to_kekule_be(
                recs, rdb7_reactant_lookup=rdb7_lookup, covalent_scale=cov_scale
            )
    elif args.build_expanded_pool and v3_loaded.get("v3_radical_rl_pool"):
        # Always ensure World B carried into v4_radical_rl_pool has Kekulé b_r.
        v3_upgraded["v3_radical_rl_pool"] = upgrade_records_to_kekule_be(
            v3_loaded["v3_radical_rl_pool"], rdb7_reactant_lookup=rdb7_lookup, covalent_scale=cov_scale
        )

    quar_cyclo: list[ReactionRecord] = []
    quar_path = args.quarantined_cyclo70_npz or (args.v3_dir / "quarantined_cyclo70_bimolecular.npz")
    if quar_path is not None and quar_path.exists():
        quar_cyclo = load_records_npz(quar_path, include_targets=False)

    world_a: list[ReactionRecord] = []
    world_a_meta: dict[str, Any] = {"status": "not_loaded"}
    expanded_meta: dict[str, Any] = {}
    v4_rl: list[ReactionRecord] = []
    v4_blind: list[ReactionRecord] = []
    v2_bh9_rl: list[ReactionRecord] = []
    v2_bh9_blind: list[ReactionRecord] = []
    multi_overlap_audit: dict[str, Any] | None = None
    four_way_diag: dict[str, Any] | None = None
    v2_blind_overlap_audit: dict[str, Any] | None = None

    if args.build_expanded_pool:
        world_a, world_a_meta = _load_world_a(args.t1x_dir, args.t1x_m0_npz, bool(args.skip_world_a))
        dev15 = v3_upgraded.get("dev_hypothesis_radicals", v3_loaded.get("dev_hypothesis_radicals", []))
        world_b = v3_upgraded.get("v3_radical_rl_pool", [])
        world_c = v3_loaded.get("v3_radical_blind_test", [])
        bh9_04 = v3_loaded.get("v3_bh9_04_external_ood", [])

        if args.bh9_frozen_dir is not None and args.bh9_frozen_dir.is_dir():
            p_rl = args.bh9_frozen_dir / "bh9_rl_pool_single_ended.npz"
            if not p_rl.exists():
                p_rl = args.bh9_frozen_dir / "bh9_rl_pool_full_audit.npz"
            if p_rl.exists():
                v2_bh9_rl = load_records_npz(p_rl, include_targets=False)
            p_bl = args.bh9_frozen_dir / "bh9_blind_test.npz"
            if (not args.no_block_v2_bh9_blind) and p_bl.exists():
                v2_bh9_blind = load_records_npz(p_bl, include_targets=False)

        v2_rl_ids: set[str] = set()
        if args.v2_manifest is not None and args.v2_manifest.exists():
            try:
                m_v2 = json.loads(args.v2_manifest.read_text(encoding="utf-8"))
                v2_rl_ids = {str(x).strip() for x in m_v2.get("split_reaction_ids", {}).get("bh9_rl_pool", [])}
            except Exception:
                v2_rl_ids = set()

        ks_wa = _collect_key_sets(world_a, covalent_scale=cov_scale)
        ks_dev = _collect_key_sets(dev15, covalent_scale=cov_scale)
        ks_wb = _collect_key_sets(world_b, covalent_scale=cov_scale)
        ks_wc = _collect_key_sets(world_c, covalent_scale=cov_scale)
        ks_bh04 = _collect_key_sets(bh9_04, covalent_scale=cov_scale)
        ks_qc = _collect_key_sets(quar_cyclo, covalent_scale=cov_scale)
        ks_v2_rl = _collect_key_sets(v2_bh9_rl, covalent_scale=cov_scale)
        ks_v2_rl["ids"].update(v2_rl_ids)
        ks_v2_bl = _collect_key_sets(v2_bh9_blind, covalent_scale=cov_scale)

        blocked_rl = _merge_key_sets([ks_wa, ks_dev, ks_wc, ks_bh04, ks_qc])
        blocked_blind = _merge_key_sets([blocked_rl, ks_wb, ks_v2_rl, ks_v2_bl])

        parent_split_map = {
            "world_c": ks_wc["formula"],
            "dev15": ks_dev["formula"],
            "v3_bh9_04": ks_bh04["formula"],
            "world_a": ks_wa["formula"],
        }
        excluded_parent_formulas: set[str] = set()
        for sp_name in args.exclude_parent_splits:
            excluded_parent_formulas.update(parent_split_map.get(sp_name, set()))

        unimol_cands: list[ReactionRecord] = []
        multifrag_cands: list[ReactionRecord] = []
        rdb7_prod_stats: dict[str, Any] = {"skipped": bool(args.skip_rdb7_products)}
        if not args.skip_rdb7_products:
            unimol_cands, multifrag_cands, rdb7_prod_stats = _harvest_rdb7_products(
                args.rdb7_csv,
                args.rdb7_tar,
                tar_prefix=args.tar_prefix,
                blocked_rl_formulas=blocked_rl["formula"],
                blocked_blind_formulas=blocked_blind["formula"],
                excluded_parent_formulas=excluded_parent_formulas,
                dev15_formulas=ks_dev["formula"],
                max_atoms=int(args.max_atoms),
                min_frag_atoms=int(args.min_frag_atoms),
                covalent_scale=cov_scale,
                min_dist_ang=float(args.min_dist_ang),
            )

        other_cands: list[ReactionRecord] = []
        bh9_stats: dict[str, Any] = {"skipped": not bool(args.include_bh9_open_shell)}
        if args.include_bh9_open_shell:
            excl_fams = {f.strip().lower() for f in args.exclude_bh9_family if f.strip()}
            bh9_recs, raw_bh9_st = load_bh9_refdata_reactants_single_ended(
                args.refdata_root,
                max_atoms=int(args.max_atoms),
                open_shell_only=True,
                covalent_scale=cov_scale,
            )
            kept_bh9 = 0
            for r in bh9_recs:
                if r.reaction_family.strip().lower() in excl_fams:
                    continue
                target_e = sum(valence_electrons(int(zi)) for zi in r.atomic_numbers.tolist()) - int(round(float(r.charge)))
                if target_e % 2 != int(r.uhf) % 2:
                    continue
                other_cands.append(r.strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=cov_scale))
                kept_bh9 += 1
            bh9_stats = {"skipped": False, "raw": raw_bh9_st, "n_passed_family_and_parity": kept_bh9}

        extra_stats: dict[str, int] = {}
        for name, ep in _parse_extra_specs(args.extra_radical_npz):
            if _BLIND_KEY_RE.search(ep.name):
                raise ValueError(f"Refusing to open blind-key-like path: {ep}")
            erecs = load_records_npz(ep, include_targets=False)
            e_up: list[ReactionRecord] = []
            for r in erecs:
                if int(r.uhf) <= 0 or r.n_atoms > int(args.max_atoms):
                    continue
                bad_q, _ = is_quarantined_record(r, covalent_scale=cov_scale)
                if bad_q:
                    continue
                if min_interatomic_distance(r.r_coords_ang) < float(args.min_dist_ang):
                    continue
                target_e = sum(valence_electrons(int(zi)) for zi in r.atomic_numbers.tolist()) - int(round(float(r.charge)))
                if target_e % 2 != int(r.uhf) % 2:
                    continue
                e_up.append(r)
            e_kek = upgrade_records_to_kekule_be(e_up, covalent_scale=cov_scale)
            other_cands.extend(e_kek)
            extra_stats[name] = len(e_kek)

        v4_rl, v4_blind, part_stats = partition_expanded_pool_by_formula(
            world_b,
            unimol_candidates=unimol_cands,
            multifrag_candidates=multifrag_cands,
            other_candidates=other_cands,
            blocked_rl=blocked_rl,
            blocked_blind=blocked_blind,
            route_multifrag_to_blind=not bool(args.no_route_multifrag_to_blind),
            blind_formula_fraction=float(args.blind_formula_fraction),
            blind_fraction_base=str(args.blind_fraction_base),
            seed=int(args.seed),
            covalent_scale=cov_scale,
        )

        # Optional T1x 1-H deletion fallback only if blind formula count is below threshold.
        t1x_hdel_stats: dict[str, Any] = {"triggered": False}
        cur_blind_forms = {canonical_parent_formula(r.atomic_numbers) for r in v4_blind}
        if args.allow_t1x_h_deletion and (
            bool(args.force_t1x_h_deletion) or len(cur_blind_forms) < int(args.t1x_h_del_min_blind_formulas)
        ):
            need_f = max(0, int(args.t1x_h_del_target_formulas) - len(cur_blind_forms))
            all_blocked_f = (
                blocked_blind["formula"]
                | {canonical_parent_formula(r.atomic_numbers) for r in v4_rl}
                | cur_blind_forms
            )
            hdel_recs, hdel_info = _generate_t1x_h_deletion_radicals(
                world_a,
                blocked_formulas=all_blocked_f,
                min_atoms=int(args.min_frag_atoms),
                max_atoms=int(args.max_atoms),
                target_new_formulas=need_f,
                covalent_scale=cov_scale,
                min_dist_ang=float(args.min_dist_ang),
                seed=int(args.seed),
            )
            v4_blind.extend(hdel_recs)
            v4_blind.sort(key=lambda r: r.reaction_id.strip())
            t1x_hdel_stats = {"triggered": True, **hdel_info}

        expanded_meta = {
            "world_b_input_count": len(world_b),
            "blocked_rl_n_formulas": len(blocked_rl["formula"]),
            "blocked_blind_n_formulas": len(blocked_blind["formula"]),
            "excluded_parent_splits": list(args.exclude_parent_splits),
            "excluded_parent_n_formulas": len(excluded_parent_formulas),
            "rdb7_products": rdb7_prod_stats,
            "bh9_open_shell": bh9_stats,
            "extra_radical_counts": extra_stats,
            "partition_stats": part_stats,
            "t1x_h_deletion_fallback": t1x_hdel_stats,
        }

        wb_ids = {r.reaction_id.strip() for r in world_b}
        v4_rl_ids = {r.reaction_id.strip() for r in v4_rl}
        if not wb_ids.issubset(v4_rl_ids):
            gate_failures.append(f"missing_world_b_ids_in_v4_rl={sorted(wb_ids - v4_rl_ids)[:10]}")
        if len(v4_blind) < int(args.min_blind_records):
            gate_failures.append(f"v4_blind_count={len(v4_blind)} < min_blind_records={int(args.min_blind_records)}")
        n_blind_forms = len({canonical_parent_formula(r.atomic_numbers) for r in v4_blind})
        if n_blind_forms < int(args.min_blind_formulas):
            gate_failures.append(f"v4_blind_formulas={n_blind_forms} < min_blind_formulas={int(args.min_blind_formulas)}")

        multi_overlap_audit = audit_multi_split_zero_overlap(
            [
                ("world_a", world_a),
                ("dev_hypothesis_radicals", dev15),
                ("v3_radical_blind_test", world_c),
                ("v3_bh9_04_external_ood", bh9_04),
                ("quarantined_cyclo70", quar_cyclo),
                ("v4_radical_rl_pool", v4_rl),
                ("v4_radical_blind_test", v4_blind),
            ],
            covalent_scale=cov_scale,
        )
        if not multi_overlap_audit["zero_overlap_pass"]:
            gate_failures.extend(f"overlap:{f}" for f in multi_overlap_audit["failures"])

        if v2_bh9_rl or v2_bh9_blind:
            v2_blind_overlap_audit = audit_multi_split_zero_overlap(
                [
                    ("v4_radical_blind_test", v4_blind),
                    ("v2_bh9_rl_pool", v2_bh9_rl),
                    ("v2_bh9_blind_test", v2_bh9_blind),
                ],
                covalent_scale=cov_scale,
            )
            for pk, entry in v2_blind_overlap_audit["pairwise"].items():
                if pk.startswith("v4_radical_blind_test__vs__") and not entry["zero_overlap_pass"]:
                    gate_failures.append(f"v2_bh9_blind_overlap:{pk}:{entry['overlapping_formulas_sample']}")

        four_way_diag = audit_four_way_zero_overlap(
            world_a,
            v4_rl,
            v4_blind,
            dev15,
            require_non_empty_splits=tuple(
                s for s, lst in (("world_b", v4_rl), ("world_c", v4_blind), ("dev_hypothesis_radicals", dev15)) if lst
            ),
            require_unimolecular_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
            require_open_shell_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
            covalent_scale=cov_scale,
        )

    # Assemble all output bundles to emit.
    output_bundles: list[tuple[str, list[ReactionRecord]]] = []
    if args.upgrade_v3_splits:
        for fname in V3_UPGRADE_FILENAMES:
            stem = Path(fname).stem
            if stem in v3_upgraded:
                output_bundles.append((stem, v3_upgraded[stem]))
    if args.build_expanded_pool:
        output_bundles.append(("v4_radical_rl_pool", v4_rl))
        output_bundles.append(("v4_radical_blind_test", v4_blind))

    # Validate BE invariants across every emitted bundle before staging.
    for name, recs in output_bundles:
        be_st = audit_be_encoding(recs)
        if recs and be_st["frac_valid_integer_be"] < 1.0:
            gate_failures.append(f"{name}: n_valid_integer_be={be_st['n_valid_integer_be']}/{len(recs)}")
        if be_st["n_negative_diag"] > 0:
            gate_failures.append(f"{name}: n_negative_diag={be_st['n_negative_diag']}")
        if be_st["n_fractional"] > 0:
            gate_failures.append(f"{name}: n_fractional={be_st['n_fractional']}")
        if recs and be_st["frac_exact_electron_sum"] < 1.0:
            gate_failures.append(f"{name}: n_exact_electron_sum={be_st['n_exact_electron_sum']}/{len(recs)}")
        if recs and be_st["frac_odd_diag_parity_matches_uhf"] < 1.0:
            gate_failures.append(
                f"{name}: n_odd_diag_parity_matches_uhf={be_st['n_odd_diag_parity_matches_uhf']}/{len(recs)}"
            )

    # Optional live reactant-only tblite GFN2-xTB electronic feature precomputation.
    elec_stats: dict[str, Any] = {"skipped": not bool(args.compute_tblite_elec_cond)}
    if args.compute_tblite_elec_cond and not args.dry_run and not gate_failures:
        seen_obj: set[int] = set()
        unique_recs: list[ReactionRecord] = []
        for _name, recs in output_bundles:
            for r in recs:
                if id(r) not in seen_obj:
                    seen_obj.add(id(r))
                    unique_recs.append(r)
        need_elec = unique_recs if args.recompute_elec_cond else [r for r in unique_recs if r.r_elec_cond is None]
        if need_elec:
            st = precompute_reactant_electronic_features(
                need_elec,
                include_product=False,
                batch_size=16,
                n_workers=max(1, int(args.workers)),
                oracle_worker_name="tblite_gfn2_xtb",
            )
            elec_stats = {
                "skipped": False,
                "n_computed": len(need_elec),
                "n_reused": len(unique_recs) - len(need_elec),
                **st,
            }
        else:
            elec_stats = {
                "skipped": False,
                "n_computed": 0,
                "n_reused": len(unique_recs),
                "r_converged": 0,
                "r_failed": 0,
            }

    splits_meta: dict[str, Any] = {}
    reloaded_overlap_audit: dict[str, Any] | None = None

    if not args.dry_run and not gate_failures:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".stage_v4_", dir=str(args.out_dir)) as stage_str:
            stage_dir = Path(stage_str)
            staged: list[tuple[str, Path, Path, str, int, dict[str, Any]]] = []
            reloaded_map: dict[str, list[ReactionRecord]] = {}
            for name, recs in output_bundles:
                sp = stage_dir / f"{name}.npz"
                fp = args.out_dir / f"{name}.npz"
                sha = save_records_npz(
                    recs,
                    sp,
                    single_ended_only=True,
                    require_unimolecular=True,
                    allow_quarantined=False,
                    covalent_scale=cov_scale,
                )
                fw = audit_single_ended_npz(
                    sp,
                    forbid_target_keys=True,
                    require_unimolecular=True,
                    require_open_shell=True,
                    covalent_scale=cov_scale,
                )
                if not fw["firewall_pass"]:
                    gate_failures.append(f"{name}.npz firewall_fail: {fw['failures']}")
                sz = sp.stat().st_size
                staged.append((name, sp, fp, sha, sz, fw))
                reloaded_map[name] = load_records_npz(sp, require_single_ended=True)

            if args.build_expanded_pool and not gate_failures:
                dev_rel = reloaded_map.get("dev_hypothesis_radicals", v3_loaded.get("dev_hypothesis_radicals", []))
                wc_rel = reloaded_map.get("v3_radical_blind_test", v3_loaded.get("v3_radical_blind_test", []))
                bh04_rel = reloaded_map.get("v3_bh9_04_external_ood", v3_loaded.get("v3_bh9_04_external_ood", []))
                reloaded_overlap_audit = audit_multi_split_zero_overlap(
                    [
                        ("world_a", world_a),
                        ("dev_hypothesis_radicals", dev_rel),
                        ("v3_radical_blind_test", wc_rel),
                        ("v3_bh9_04_external_ood", bh04_rel),
                        ("quarantined_cyclo70", quar_cyclo),
                        ("v4_radical_rl_pool", reloaded_map["v4_radical_rl_pool"]),
                        ("v4_radical_blind_test", reloaded_map["v4_radical_blind_test"]),
                    ],
                    covalent_scale=cov_scale,
                )
                if not reloaded_overlap_audit["zero_overlap_pass"]:
                    gate_failures.extend(f"reloaded_overlap:{f}" for f in reloaded_overlap_audit["failures"])

            if not gate_failures:
                bundle_map = dict(output_bundles)
                for name, sp, fp, sha, sz, fw in staged:
                    os.replace(sp, fp)
                    fw["path"] = str(fp)
                    splits_meta[name] = _summarize_split(
                        bundle_map[name],
                        path=fp,
                        sha256=sha,
                        n_bytes=sz,
                        firewall_audit=fw,
                        covalent_scale=cov_scale,
                    )

    if not splits_meta:
        for name, recs in output_bundles:
            splits_meta[name] = _summarize_split(
                recs, path=None, sha256=None, n_bytes=None, firewall_audit=None, covalent_scale=cov_scale
            )

    n_blind_formulas_final = (
        len({canonical_parent_formula(r.atomic_numbers) for r in v4_blind}) if args.build_expanded_pool else None
    )
    manifest: dict[str, Any] = {
        "schema": "rxnrlvr-v4-radical-splits/v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "dry_run": bool(args.dry_run),
        "modes": {
            "upgrade_v3_splits": bool(args.upgrade_v3_splits),
            "build_expanded_pool": bool(args.build_expanded_pool),
        },
        "config": {
            "v3_dir": str(args.v3_dir),
            "out_dir": str(args.out_dir),
            "covalent_scale": cov_scale,
            "min_dist_ang": float(args.min_dist_ang),
            "max_atoms": int(args.max_atoms),
            "min_frag_atoms": int(args.min_frag_atoms),
            "seed": int(args.seed),
            "route_multifrag_to_blind": not bool(args.no_route_multifrag_to_blind),
            "blind_formula_fraction": float(args.blind_formula_fraction),
            "blind_fraction_base": str(args.blind_fraction_base),
            "min_blind_records": int(args.min_blind_records),
            "min_blind_formulas": int(args.min_blind_formulas),
            "allow_t1x_h_deletion": bool(args.allow_t1x_h_deletion),
            "exclude_parent_splits": list(args.exclude_parent_splits),
            "block_v2_bh9_blind": not bool(args.no_block_v2_bh9_blind),
        },
        "sources": {
            "v3_frozen": v3_source_meta,
            "world_a": world_a_meta,
            "quarantined_cyclo70": {
                "path": str(quar_path) if quar_path is not None else None,
                "n_records": len(quar_cyclo),
                "admitted_to_v4_radicals": 0,
            },
            "rdb7_csv_reactant_lookup_size": len(rdb7_lookup),
        },
        "v3_be_encoding_before_upgrade": v3_before_audit,
        "expanded_pool_build": expanded_meta,
        "splits": splits_meta,
        "split_reaction_ids": {name: [r.reaction_id for r in recs] for name, recs in output_bundles},
        "multi_split_zero_overlap_audit": multi_overlap_audit,
        "reloaded_multi_split_zero_overlap_audit": reloaded_overlap_audit,
        "v2_bh9_blind_overlap_audit": v2_blind_overlap_audit,
        "four_way_zero_overlap_diagnostic": four_way_diag,
        "electronic_feature_precompute": elec_stats,
        "meets_guardrail_25_blind_formulas": (
            bool(n_blind_formulas_final >= 25) if n_blind_formulas_final is not None else None
        ),
        "gate_failures": gate_failures,
        "v4_gate_pass": len(gate_failures) == 0,
        "wall_sec": round(time.monotonic() - t0, 3),
    }

    target_manifest = args.out_manifest
    if gate_failures:
        target_manifest = args.out_manifest.with_suffix(".failed.json")
    elif args.dry_run:
        target_manifest = args.out_manifest.with_suffix(".dry_run.json")
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["_written_manifest_path"] = str(target_manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    manifest = build_v4_radical_pool(args)
    compact = {
        "v4_gate_pass": manifest["v4_gate_pass"],
        "dry_run": manifest["dry_run"],
        "manifest_path": manifest["_written_manifest_path"],
        "splits": {
            k: {
                "n_records": v["n_records"],
                "summary_label": v["summary_label"],
                "frac_has_multi_bond": v["be_encoding_audit"]["frac_has_multi_bond"],
                "frac_odd_diag_matches_uhf": v["be_encoding_audit"]["frac_odd_diag_matches_uhf"],
                "source_tag_histogram": v["be_encoding_audit"]["source_tag_histogram"],
            }
            for k, v in manifest["splits"].items()
        },
        "meets_guardrail_25_blind_formulas": manifest["meets_guardrail_25_blind_formulas"],
        "gate_failures": manifest["gate_failures"],
        "wall_sec": manifest["wall_sec"],
    }
    print(json.dumps(compact, indent=2))
    return 0 if manifest["v4_gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
