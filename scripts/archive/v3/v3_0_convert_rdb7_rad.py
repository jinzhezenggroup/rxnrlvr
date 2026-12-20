#!/usr/bin/env python3
"""Deterministic, strictly reactant-only converter for RDB7-Rad (Zenodo 8199849, CC-BY-4.0).

Streams directly from ``wb97xd3_rad.tar.gz`` paired with ``wb97xd3_rad.csv`` (no full
extraction needed) and writes a single-ended, firewall-verified ``ReactionRecord`` NPZ
bundle (all 12 forbidden product/TS/b_p/barrier keys omitted) suitable for passing to
``scripts/archive/v3/v3_0_freeze_splits.py --extra-radical-npz rdb7_rad=<OUT_NPZ>``.

Scientific & firewall guarantees:
- **Zero target leakage**: ONLY opens reactant logs ``wb97xd3_rad/rxn{idx:06d}/r{idx:06d}.log``
  (asserted via basename regex ``^r\\d{6}\\.log$``). Never reads ``ts*.log`` or ``p*.log``, and
  never writes ``dE0``, ``dH0``, ``psmi``, or ``pinchi`` into the output NPZ.
- **Explicit electronic state & units**: parses explicit ``(charge, multiplicity)`` from every
  non-``read`` ``$molecule`` block (fail-closed if missing, malformed, inconsistent within a log,
  or not ``(0, 2)`` unless ``--allow-other-states`` is passed; ``uhf = mult - 1``). Verifies
  ``OPTIMIZATION CONVERGED`` is present, parses ``Coordinates (Angstroms)`` immediately following
  the last ``OPTIMIZATION CONVERGED`` (in Ångström), and cross-checks against the last
  ``Standard Nuclear Orientation (Angstroms)`` block (via pairwise-distance MAE).
- **Unimolecularity**: rejects ``.`` in ``rsmi`` and verifies ``reactant_molecularity == 1``
  strictly from reactant coordinates.
- **Unique parent deduplication**: deduplicates by ``rinchi``, selecting the deterministic
  lowest-``idx`` reactant log as representative (exact 82 unique parents on canonical RDB7-Rad).
- **Pre-registered family taxonomy**: ``per_formula_lowest_dE0_named_rmg_family`` — for each
  unique reactant Hill formula, picks the ``RMG_family`` (excluding ``Non_RMG_Family``) of the
  lowest-``dE0`` row across all reactions of that formula (tie-breaking by lowest ``idx``;
  fail-closed if any formula lacks a named family). Stored normalized as ``rdb7_rad:<family>``
  so it stays disjoint from ``bh9_01``/``bh9_03``/``bh9_04``/``t1x_closed_shell_formula:*``.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import datetime as _dt
import hashlib
import json
import re
import socket
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rxnrlvr.data import (
    ReactionRecord,
    audit_single_ended_npz,
    canonical_parent_formula,
    normalize_reaction_family,
    reactant_molecularity,
    save_records_npz,
)
from rxnrlvr.geometry import (
    SYMBOL_TO_Z,
    center_coords,
    compute_kekule_be_matrix,
    distance_matrix_mae,
    min_interatomic_distance,
    valence_electrons,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FAMILY_SCHEME = "per_formula_lowest_dE0_named_rmg_family"
EXCLUDED_RMG_FAMILIES: frozenset[str] = frozenset({"", "non_rmg_family", "none", "nan"})
RDB7_DEV15_OVERLAP_FORMULAS: frozenset[str] = frozenset({"C5H9O"})
BH9_01_OVERLAP_FORMULAS: frozenset[str] = frozenset({"C6H10N", "C6H11", "C7H11", "C7H13"})
_REACTANT_LOG_RE = re.compile(r"^r\d{6}\.log$")
_STATE_LINE_RE = re.compile(r"^([+-]?\d+)\s+(\d+)$")
_COORD_LINE_RE = re.compile(
    r"^\s*\d+\s+([A-Za-z]{1,2})\s+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s*$"
)


def _file_hashes(path: Path) -> dict[str, Any]:
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    n_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            n_bytes += len(chunk)
            h_sha.update(chunk)
            h_md5.update(chunk)
    return {"bytes": n_bytes, "sha256": h_sha.hexdigest(), "md5": h_md5.hexdigest()}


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


def _find_expected_hashes(prov: Any, filename: str) -> dict[str, str]:
    """Locate expected sha256/md5 digests for ``filename`` inside a provenance JSON object."""
    found: dict[str, str] = {}

    def _collect_from_entry(obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        for algo in ("sha256", "md5"):
            val = obj.get(algo)
            if isinstance(val, str) and val.strip():
                found.setdefault(algo, val.strip().lower().removeprefix(f"{algo}:"))

    if isinstance(prov, dict):
        if filename in prov:
            _collect_from_entry(prov[filename])
        files_node = prov.get("files")
        if isinstance(files_node, dict) and filename in files_node:
            _collect_from_entry(files_node[filename])
        elif isinstance(files_node, list):
            for item in files_node:
                if isinstance(item, dict) and (
                    item.get("filename") == filename
                    or item.get("name") == filename
                    or str(item.get("path", "")).endswith(f"/{filename}")
                ):
                    _collect_from_entry(item)
        # Also search one level of nested dicts (e.g. {"rdb7_rad": {"files": ...}} or {"tar": {"filename": ...}})
        for v in prov.values():
            if not isinstance(v, dict):
                continue
            if v.get("filename") == filename or v.get("name") == filename:
                _collect_from_entry(v)
            if filename in v:
                _collect_from_entry(v[filename])
            if isinstance(v.get("files"), dict) and filename in v["files"]:
                _collect_from_entry(v["files"][filename])
    return found


def _inchi_formula(rinchi: str) -> str:
    s = rinchi.strip()
    parts = s.split("/")
    if not s.startswith("InChI=") or len(parts) < 2 or not parts[1].strip():
        raise ValueError(f"Malformed rinchi (cannot extract formula): {rinchi!r}")
    return parts[1].strip()


def _normalize_symbol(sym: str) -> int:
    clean = sym.strip().capitalize()
    if clean not in SYMBOL_TO_Z:
        raise ValueError(f"Unsupported element symbol {sym!r} in Q-Chem log")
    return int(SYMBOL_TO_Z[clean])


def _parse_coord_table(lines: list[str], start_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``<index> <sym> <x> <y> <z>`` rows starting at ``start_idx``."""
    z_list: list[int] = []
    coords: list[list[float]] = []
    i = start_idx
    n = len(lines)
    # Skip header / dashed separator / leading blank lines (at most 5 lines)
    skipped = 0
    while i < n and skipped < 6:
        s = lines[i].strip()
        if _COORD_LINE_RE.match(lines[i]):
            break
        if not s or set(s) <= {"-", "=", "*"} or "ATOM" in s.upper():
            i += 1
            skipped += 1
            continue
        break
    while i < n:
        m = _COORD_LINE_RE.match(lines[i])
        if m is None:
            break
        z_list.append(_normalize_symbol(m.group(1)))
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
                m = _STATE_LINE_RE.fullmatch(first)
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
            "expected (0, 2) (pass --allow-other-states to override)"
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
        z_conv, x_conv = _parse_coord_table(lines, coord_header_idx + 1)

    # 4. Find last Standard Nuclear Orientation (Angstroms) block AFTER last OPTIMIZATION CONVERGED
    sno_idxs = [idx for idx, ln in enumerate(lines) if "Standard Nuclear Orientation (Angstroms)" in ln]
    z_sno: np.ndarray | None = None
    x_sno: np.ndarray | None = None
    if sno_idxs and sno_idxs[-1] > last_conv:
        z_sno, x_sno = _parse_coord_table(lines, sno_idxs[-1] + 1)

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


def _assert_reactant_log_member(member_name: str) -> str:
    base = Path(member_name).name
    if not _REACTANT_LOG_RE.fullmatch(base):
        raise ValueError(f"Firewall violation: refusing to open non-reactant tar member {member_name!r}")
    return member_name


def _normalize_rdb7_family(rmg_family: str) -> str:
    raw = rmg_family.strip()
    if raw.lower() in EXCLUDED_RMG_FAMILIES:
        return ""
    norm = normalize_reaction_family(f"rdb7_rad:{raw}", taxonomy="default")
    if not norm or norm == "rdb7_rad":
        return ""
    return norm


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stream RDB7-Rad reactant logs from wb97xd3_rad.tar.gz into a strict R-only NPZ."
    )
    ap.add_argument("--csv", type=Path, required=True, help="Path to wb97xd3_rad.csv.")
    ap.add_argument("--tar", type=Path, required=True, help="Path to wb97xd3_rad.tar.gz.")
    ap.add_argument("--out-npz", type=Path, required=True, help="Output strict single-ended NPZ path.")
    ap.add_argument(
        "--out-summary",
        type=Path,
        default=None,
        help="Optional output JSON summary path (default: <out-npz stem>.summary.json, via with_suffix).",
    )
    ap.add_argument(
        "--out-extra-prov-json",
        type=Path,
        default=None,
        help=(
            "Optional output JSON wrapped as {'rdb7_rad': {...}} ready for "
            "scripts/archive/v3/v3_0_freeze_splits.py --extra-provenance-json."
        ),
    )
    ap.add_argument(
        "--provenance-json",
        type=Path,
        default=None,
        help="Optional provenance.json to verify CSV and tar SHA-256/MD5 checksums (fail-closed).",
    )
    ap.add_argument("--covalent-scale", type=float, default=1.25)
    ap.add_argument("--min-dist-ang", type=float, default=0.60)
    ap.add_argument(
        "--allow-other-states",
        action="store_true",
        help="Allow explicit (charge, mult) other than (0, 2) (still requires explicit valid header).",
    )
    ap.add_argument(
        "--allow-closed-shell",
        action="store_true",
        help="Allow uhf == 0 records when auditing output NPZ (default requires uhf > 0).",
    )
    ap.add_argument(
        "--tar-prefix",
        type=str,
        default="wb97xd3_rad",
        help="Top-level directory prefix inside tar.gz (default: wb97xd3_rad).",
    )
    return ap


def convert_rdb7_rad(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    csv_path: Path = args.csv
    tar_path: Path = args.tar
    out_npz: Path = args.out_npz
    out_summary: Path = args.out_summary if args.out_summary is not None else out_npz.with_suffix(".summary.json")

    if not csv_path.exists():
        raise FileNotFoundError(f"RDB7-Rad CSV not found: {csv_path}")
    if not tar_path.exists():
        raise FileNotFoundError(f"RDB7-Rad tar.gz not found: {tar_path}")

    csv_hashes = _file_hashes(csv_path)
    tar_hashes = _file_hashes(tar_path)

    prov_checks: dict[str, Any] = {"verified": False}
    if args.provenance_json is not None:
        if not args.provenance_json.exists():
            raise FileNotFoundError(f"Provenance JSON not found: {args.provenance_json}")
        prov_obj = json.loads(args.provenance_json.read_text(encoding="utf-8"))
        file_checks: dict[str, Any] = {}
        for path_obj, actual in ((csv_path, csv_hashes), (tar_path, tar_hashes)):
            exp = _find_expected_hashes(prov_obj, path_obj.name)
            if not exp:
                raise ValueError(
                    f"No expected sha256/md5 found for {path_obj.name!r} in {args.provenance_json}"
                )
            check_entry: dict[str, Any] = {}
            for algo, exp_val in exp.items():
                got_val = actual[algo]
                if got_val != exp_val:
                    raise ValueError(
                        f"Checksum mismatch for {path_obj.name} ({algo}): expected {exp_val}, got {got_val}"
                    )
                check_entry[f"{algo}_match"] = True
            file_checks[path_obj.name] = check_entry
        prov_checks = {
            "verified": True,
            "provenance_json": str(args.provenance_json),
            "files": file_checks,
        }

    # 1. Read CSV (never persisting dE0/dH0/psmi/pinchi into NPZ)
    required_cols = {"idx", "rsmi", "rinchi", "dE0", "RMG_family"}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV {csv_path} missing required columns {sorted(required_cols)}; got {reader.fieldnames}"
            )
        raw_rows = list(reader)

    if not raw_rows:
        raise ValueError(f"CSV {csv_path} contains 0 rows")

    by_rinchi: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_formula_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_idxs: set[int] = set()

    for row in raw_rows:
        idx_s = str(row["idx"]).strip()
        if not re.fullmatch(r"\d+", idx_s):
            raise ValueError(f"Non-integer idx in CSV: {idx_s!r}")
        idx_i = int(idx_s)
        if idx_i in seen_idxs:
            raise ValueError(f"Duplicate idx {idx_i} in CSV {csv_path}")
        seen_idxs.add(idx_i)

        rsmi = str(row["rsmi"]).strip()
        if not rsmi or "." in rsmi:
            raise ValueError(f"Row idx={idx_i}: bimolecular or empty rsmi rejected ({rsmi!r})")
        rinchi = str(row["rinchi"]).strip()
        formula = _inchi_formula(rinchi)
        if "." in formula:
            raise ValueError(f"Row idx={idx_i}: multi-component rinchi formula rejected ({formula!r})")

        de0_s = str(row["dE0"]).strip()
        try:
            de0 = float(de0_s)
        except ValueError as exc:
            raise ValueError(f"Row idx={idx_i}: invalid dE0 {de0_s!r}") from exc
        if not np.isfinite(de0):
            raise ValueError(f"Row idx={idx_i}: non-finite dE0 {de0_s!r}")

        rmg_raw = str(row["RMG_family"]).strip()
        parsed_row = {
            "idx": idx_i,
            "rsmi": rsmi,
            "rinchi": rinchi,
            "formula": formula,
            "dE0": de0,
            "rmg_raw": rmg_raw,
        }
        by_rinchi[rinchi].append(parsed_row)
        by_formula_rows[formula].append(parsed_row)

    # 2. Compute pre-registered per_formula_lowest_dE0_named_rmg_family (fail-closed if missing)
    formula_family_norm: dict[str, str] = {}
    formula_family_raw: dict[str, str] = {}
    missing_named_formulas: list[str] = []
    for formula in sorted(by_formula_rows.keys()):
        named_rows = [r for r in by_formula_rows[formula] if _normalize_rdb7_family(r["rmg_raw"])]
        if not named_rows:
            missing_named_formulas.append(formula)
            continue
        best = min(named_rows, key=lambda r: (r["dE0"], r["idx"]))
        formula_family_raw[formula] = best["rmg_raw"]
        formula_family_norm[formula] = _normalize_rdb7_family(best["rmg_raw"])
    if missing_named_formulas:
        raise ValueError(
            f"Formulas with no named non-Non_RMG_Family channel (fail-closed): {missing_named_formulas}"
        )

    # 3. Deduplicate by rinchi -> deterministic lowest-idx representative
    prefix = args.tar_prefix.strip().rstrip("/")
    reps: list[dict[str, Any]] = []
    needed_members: dict[str, dict[str, Any]] = {}
    for rinchi in sorted(by_rinchi.keys()):
        grp = by_rinchi[rinchi]
        formulas_in_grp = {r["formula"] for r in grp}
        if len(formulas_in_grp) != 1:
            raise ValueError(f"rinchi maps to multiple formulas: {rinchi!r} -> {sorted(formulas_in_grp)}")
        formula = next(iter(formulas_in_grp))
        rep = min(grp, key=lambda r: r["idx"])
        rep_idx = rep["idx"]
        rel_path = f"rxn{rep_idx:06d}/r{rep_idx:06d}.log"
        member_name = f"{prefix}/{rel_path}" if prefix else rel_path
        _assert_reactant_log_member(member_name)
        info = {
            "rsmi": rep["rsmi"],
            "rinchi": rinchi,
            "rep_idx": rep_idx,
            "formula": formula,
            "n_rows_for_parent": len(grp),
            "reaction_family": formula_family_norm[formula],
            "reaction_family_raw": formula_family_raw[formula],
            "member_name": member_name,
        }
        reps.append(info)
        needed_members[member_name] = info

    # 4. Single-pass streaming read of ONLY the requested reactant logs (never ts*.log or p*.log)
    parsed_logs: dict[int, tuple[np.ndarray, np.ndarray, float, int]] = {}
    n_tar_members_scanned = 0
    n_reactant_logs_opened = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for member in tf:
            n_tar_members_scanned += 1
            if not member.isfile():
                continue
            mname = member.name.lstrip("./")
            info = needed_members.get(mname)
            if info is None:
                continue
            _assert_reactant_log_member(mname)
            fh_log = tf.extractfile(member)
            if fh_log is None:
                raise ValueError(f"Failed to extract reactant log {mname!r} from {tar_path}")
            raw_bytes = fh_log.read()
            n_reactant_logs_opened += 1
            text = raw_bytes.decode("utf-8", errors="strict")
            z, coords_ang, charge, uhf = parse_qchem_reactant_log(
                text,
                label=mname,
                allow_other_states=bool(args.allow_other_states),
            )
            parsed_logs[info["rep_idx"]] = (z, coords_ang, charge, uhf)
            if len(parsed_logs) == len(needed_members):
                break

    missing_logs = sorted(
        info["member_name"] for info in reps if info["rep_idx"] not in parsed_logs
    )
    if missing_logs:
        raise FileNotFoundError(
            f"Missing {len(missing_logs)} reactant log(s) in {tar_path}: {missing_logs[:10]}"
        )

    # 5. Build strictly R-only unimolecular ReactionRecord objects
    records: list[ReactionRecord] = []
    state_counts: Counter[str] = Counter()
    be_source_counts: Counter[str] = Counter()
    n_be_multi_bond = 0
    n_be_exact_e = 0
    n_be_odd_matches_uhf = 0
    for info in sorted(reps, key=lambda x: x["rep_idx"]):
        rep_idx = info["rep_idx"]
        z, coords_raw, charge, uhf = parsed_logs[rep_idx]
        parsed_formula = canonical_parent_formula(z)
        if parsed_formula != info["formula"]:
            raise ValueError(
                f"rxn{rep_idx:06d}: parsed Q-Chem formula {parsed_formula!r} != CSV rinchi formula {info['formula']!r}"
            )
        coords_c = center_coords(coords_raw)
        min_d = min_interatomic_distance(coords_c)
        if min_d < float(args.min_dist_ang):
            raise ValueError(
                f"rxn{rep_idx:06d}: interatomic clash min_dist={min_d:.4f} Å < {args.min_dist_ang}"
            )
        n_comp = reactant_molecularity(z, coords_c, covalent_scale=float(args.covalent_scale))
        if n_comp != 1:
            raise ValueError(
                f"rxn{rep_idx:06d}: non-unimolecular reactant (n_components_r={n_comp} at scale={args.covalent_scale})"
            )
        if not args.allow_closed_shell and uhf <= 0:
            raise ValueError(f"rxn{rep_idx:06d}: closed-shell record (uhf={uhf}) rejected")

        b_r_kek, b_r_src = compute_kekule_be_matrix(
            z,
            coords_ang=coords_c,
            adj=None,
            charge=float(charge),
            uhf=int(uhf),
            smiles=info["rsmi"],
            inchi=info["rinchi"],
            covalent_scale=float(args.covalent_scale),
        )
        b_r_f32 = b_r_kek.astype(np.float32)
        b_r_i = np.rint(b_r_f32).astype(np.int64)
        off_i = b_r_i.copy()
        np.fill_diagonal(off_i, 0)
        if bool(np.any(off_i >= 2)):
            n_be_multi_bond += 1
        target_e = sum(valence_electrons(int(zi)) for zi in z.tolist()) - int(round(charge))
        if abs(float(b_r_f32.sum()) - float(target_e)) <= 1.0e-4:
            n_be_exact_e += 1
        if int(np.sum(np.diag(b_r_i) % 2)) == int(uhf):
            n_be_odd_matches_uhf += 1
        be_source_counts[b_r_src] += 1

        fam = info["reaction_family"]
        rec = ReactionRecord(
            reaction_id=f"rdb7_rad_{rep_idx:06d}",
            dataset="rdb7_rad",
            atomic_numbers=z.astype(np.int32),
            r_coords_ang=coords_c.astype(np.float64),
            charge=float(charge),
            uhf=int(uhf),
            b_r=b_r_f32,
            mechanism_class=fam,
            formula=parsed_formula,
            parent_group=parsed_formula,
            reaction_family=fam,
            n_components_r=n_comp,
            metadata={"stoich_n_reactants": 1, "b_r_source": b_r_src},
        )
        rec_se = rec.strip_targets_for_single_ended(
            require_unimolecular=True,
            covalent_scale=float(args.covalent_scale),
        )
        records.append(rec_se)
        state_counts[f"q={int(round(charge))},mult={uhf + 1}"] += 1

    # 6. Serialize strict single-ended NPZ and re-audit
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_sha = save_records_npz(
        records,
        out_npz,
        single_ended_only=True,
        require_unimolecular=True,
        allow_quarantined=False,
        covalent_scale=float(args.covalent_scale),
    )
    fw = audit_single_ended_npz(
        out_npz,
        forbid_target_keys=True,
        require_unimolecular=True,
        require_open_shell=not bool(args.allow_closed_shell),
        covalent_scale=float(args.covalent_scale),
    )
    if not fw["firewall_pass"]:
        out_npz.unlink(missing_ok=True)
        raise RuntimeError(f"Output NPZ failed single-ended firewall audit: {fw['failures']}")

    # 7. Compute cluster/overlap tables (all 82 and clean excluding dev15 C5H9O)
    def _cluster_table(subset: list[ReactionRecord]) -> dict[str, dict[str, Any]]:
        by_fam: dict[str, list[ReactionRecord]] = defaultdict(list)
        for r in subset:
            by_fam[r.reaction_family].append(r)
        out: dict[str, dict[str, Any]] = {}
        for fam, grp in sorted(by_fam.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            forms = sorted({r.formula for r in grp})
            out[fam] = {
                "n_parents": len(grp),
                "n_formulas": len(forms),
                "dev15_overlap_formulas": sorted(set(forms) & RDB7_DEV15_OVERLAP_FORMULAS),
                "bh9_01_overlap_formulas": sorted(set(forms) & BH9_01_OVERLAP_FORMULAS),
                "reaction_ids": sorted(r.reaction_id for r in grp),
            }
        return out

    clean_records = [r for r in records if r.formula not in RDB7_DEV15_OVERLAP_FORMULAS]
    n_atoms_all = [r.n_atoms for r in records]
    summary: dict[str, Any] = {
        "schema": "rxnrlvr-rdb7-rad-convert/v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "source": {
            "name": "RDB7-Rad",
            "doi": "10.5281/zenodo.8199849",
            "license": "CC-BY-4.0",
            "csv_path": str(csv_path),
            "csv_hashes": csv_hashes,
            "tar_path": str(tar_path),
            "tar_hashes": tar_hashes,
            "provenance_verification": prov_checks,
        },
        "config": {
            "family_scheme": FAMILY_SCHEME,
            "family_prefix": "rdb7_rad:",
            "covalent_scale": float(args.covalent_scale),
            "min_dist_ang": float(args.min_dist_ang),
            "allow_other_states": bool(args.allow_other_states),
            "allow_closed_shell": bool(args.allow_closed_shell),
            "tar_prefix": prefix,
        },
        "stats": {
            "n_csv_rows": len(raw_rows),
            "n_unique_parents_exported": len(records),
            "n_unique_formulas_exported": len({r.formula for r in records}),
            "n_clean_parents_excl_dev15_C5H9O": len(clean_records),
            "n_clean_formulas_excl_dev15_C5H9O": len({r.formula for r in clean_records}),
            "n_atoms_range": [min(n_atoms_all), max(n_atoms_all)] if n_atoms_all else None,
            "elements": sorted({int(z) for r in records for z in r.atomic_numbers}),
            "electronic_state_counts": dict(sorted(state_counts.items())),
            "b_r_source_counts": dict(sorted(be_source_counts.items())),
            "n_b_r_with_multi_bond": n_be_multi_bond,
            "n_b_r_exact_electron_sum": n_be_exact_e,
            "n_b_r_odd_diag_matches_uhf": n_be_odd_matches_uhf,
            "n_tar_members_scanned": n_tar_members_scanned,
            "n_reactant_logs_opened": n_reactant_logs_opened,
            "n_ts_or_p_logs_opened": 0,
            "wall_sec": round(time.monotonic() - t0, 3),
        },
        "clusters_all_exported": _cluster_table(records),
        "clusters_clean_excl_dev15": _cluster_table(clean_records),
        "bh9_01_overlap_formula_to_family": {
            f: formula_family_norm[f] for f in sorted(BH9_01_OVERLAP_FORMULAS) if f in formula_family_norm
        },
        "output": {
            "npz_path": str(out_npz),
            "sha256": out_sha,
            "bytes": out_npz.stat().st_size,
            "single_ended_firewall_audit": fw,
        },
    }

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["_written_summary_path"] = str(out_summary)
    if args.out_extra_prov_json is not None:
        wrapped = {
            "rdb7_rad": {
                "source": summary["source"],
                "family_scheme": FAMILY_SCHEME,
                "summary_schema": summary["schema"],
                "summary_path": str(out_summary),
                "npz_sha256": out_sha,
            }
        }
        args.out_extra_prov_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_extra_prov_json.write_text(json.dumps(wrapped, indent=2) + "\n", encoding="utf-8")
        summary["_written_extra_prov_path"] = str(args.out_extra_prov_json)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = convert_rdb7_rad(args)
    compact = {
        "npz_path": summary["output"]["npz_path"],
        "sha256": summary["output"]["sha256"],
        "bytes": summary["output"]["bytes"],
        "n_parents_exported": summary["stats"]["n_unique_parents_exported"],
        "n_formulas_exported": summary["stats"]["n_unique_formulas_exported"],
        "n_clean_parents": summary["stats"]["n_clean_parents_excl_dev15_C5H9O"],
        "n_clean_formulas": summary["stats"]["n_clean_formulas_excl_dev15_C5H9O"],
        "n_reactant_logs_opened": summary["stats"]["n_reactant_logs_opened"],
        "n_ts_or_p_logs_opened": 0,
        "firewall_pass": summary["output"]["single_ended_firewall_audit"]["firewall_pass"],
        "summary_path": summary["_written_summary_path"],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
