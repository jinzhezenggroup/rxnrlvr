#!/usr/bin/env python3
"""V4.2: Product-free charge/spin-aware open CRN discovery runner.

Runs :class:`rxnrlvr.crn.explorer.OpenCRNExplorer` on one or more strictly reactant-only
inputs (``--npz`` with optional ``--reactant-ids``, or ``--xyz`` with explicit ``--charge``
and ``--uhf``) in either ``--mode model`` (v2/v3/v4 single-ended flow checkpoint, with
optional ``--zero-spin-cond`` model-only ablation) or ``--mode classical_se_gad`` (torch-free
classical single-ended bond-stretch + GAD baseline).

Outputs per reactant under ``--out-dir`` (default ``/data/lhshen/rxnrlvr/v4/crn``):
- ``crn_<label>_<id>.json`` (+ ``.sha256``): full species, steps, routes, Eyring branching, stats.
- ``crn_dft_queue_<label>_<id>.json`` (+ ``.sha256``): top-K lowest-barrier unique steps for
  independent hybrid-DFT certification via ``scripts/v4_2_certify_crn_dft.py``.
- ``crn_intermediates_<label>_<id>.npz`` (when ``--export-intermediates`` is set): strictly
  stripped single-ended radical intermediate pool ready for closed-loop CRN-to-RLVR.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import math
import re
import socket
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.crn import (
    CRNConfig,
    CRNResult,
    OpenCRNExplorer,
    compute_eyring_branching,
    export_intermediates_records,
)
from rxnrlvr.data import (
    load_records_npz,
    molecular_formula,
    read_refdata_xyz,
    save_records_npz,
    validate_manifest_split_role,
)
from rxnrlvr.geometry import SYMBOL_TO_Z
from rxnrlvr.io_utils import (
    assert_not_mapping_key_path,
    atomic_write_json as _io_atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_file,
)
from rxnrlvr.oracles import build_oracle

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = default_data_dir() / "v4" / "crn"

ALLOWED_ONLINE_ORACLES: frozenset[str] = frozenset({"tblite_gfn2_xtb", "mock"})
FORBIDDEN_ORACLES: frozenset[str] = frozenset(
    {
        "pyscf",
        "gpu4pyscf",
        "pyscf_dft",
        "hybrid_dft",
        "track_a",
        "generativeqc",
        "gqc",
        "track_b",
        "gqc_rxn_3c",
        "aimnet2",
        "aimnet2_wb97m_d3",
        "aimnet2_wb97m",
        "aimnet2_rxn",
        "hybrid_aimnet2_tblite",
        "routed_aimnet2_tblite",
    }
)


def validate_online_oracle_name(name: str) -> str:
    """Strictly allow only online discovery oracles (``tblite_gfn2_xtb`` or ``mock``); reject DFT/auditors."""
    key = str(name).strip().lower()
    if key in FORBIDDEN_ORACLES or "dft" in key or "pyscf" in key or "generativeqc" in key or "gqc" in key:
        raise ValueError(
            f"V4.2 CRN discovery strictly forbids DFT / black-box auditor oracle {name!r} "
            "(0 DFT calls allowed during discovery; use scripts/v4_2_certify_crn_dft.py for DFT certification)."
        )
    if key not in ALLOWED_ONLINE_ORACLES:
        raise ValueError(f"Unsupported discovery oracle {name!r}. Allowed: {sorted(ALLOWED_ONLINE_ORACLES)}.")
    return key


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return sha256_file(path)


def _git_sha(root: Path) -> str:
    return safe_git_sha(root)


def _slug(text: str, default: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip()).strip("_")
    return cleaned or default


def _assert_not_blind_key(path: Path) -> None:
    assert_not_mapping_key_path(Path(path.name), context="v4_2_run_crn_discovery")
    try:
        rn = path.resolve().name
        if rn != path.name:
            assert_not_mapping_key_path(Path(rn), context="v4_2_run_crn_discovery")
    except OSError:
        pass


def _json_sanitize(obj: Any) -> Any:
    return sanitize_json_obj(obj)


def _atomic_write_json(path: Path, payload: Any) -> str:
    return _io_atomic_write_json(path, payload, write_sha256=True)


def _parse_float_list(spec: str) -> tuple[float, ...]:
    vals = [float(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated float list, got {spec!r}")
    for v in vals:
        if (not math.isfinite(v)) or v <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0 K, got {v!r}")
    return tuple(vals)


def _read_xyz_with_explicit_state(path: Path, charge: float, uhf: int) -> tuple[np.ndarray, np.ndarray]:
    """Read an XYZ file using explicit ``(charge, uhf)``, verifying refdata header if present."""
    _assert_not_blind_key(path)
    if not path.is_file():
        raise FileNotFoundError(f"XYZ file not found: {path}")
    try:
        z_ref, coords_ref, q_ref, u_ref = read_refdata_xyz(path)
        if abs(float(q_ref) - float(charge)) > 1.0e-6 or int(u_ref) != int(uhf):
            raise ValueError(
                f"Electronic-state mismatch for {path}: header has (charge={q_ref}, uhf={u_ref}), "
                f"CLI passed (charge={charge}, uhf={uhf})."
            )
        return z_ref, coords_ref
    except ValueError as exc:
        if "Electronic-state mismatch" in str(exc):
            raise

    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Malformed XYZ file {path}: fewer than 3 lines")
    n_at = int(lines[0].strip())
    z_list: list[int] = []
    coords: list[list[float]] = []
    for ln in lines[2 : 2 + n_at]:
        parts = ln.split()
        if len(parts) < 4:
            continue
        sym = parts[0].strip()
        if sym.isdigit():
            zi = int(sym)
        elif sym in SYMBOL_TO_Z:
            zi = SYMBOL_TO_Z[sym]
        else:
            raise ValueError(f"Unsupported element symbol {sym!r} in {path}")
        z_list.append(zi)
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(z_list) != n_at:
        raise ValueError(f"Expected {n_at} atoms in {path}, parsed {len(z_list)}")
    return np.asarray(z_list, dtype=np.int32), np.asarray(coords, dtype=np.float64)


def _load_target_reactants(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load strictly reactant-only targets with explicit ``(charge, uhf)``."""
    has_npz = args.npz is not None
    has_xyz = args.xyz is not None
    if has_npz == has_xyz:
        raise ValueError("Specify exactly one of --npz or --xyz.")

    if has_xyz:
        if args.charge is None or args.uhf is None:
            raise ValueError("--xyz requires explicit --charge and --uhf (never defaulted).")
        q = float(args.charge)
        u = int(args.uhf)
        if not math.isfinite(q):
            raise ValueError(f"--charge must be finite, got {args.charge!r}")
        if u < 0:
            raise ValueError(f"--uhf must be >= 0, got {args.uhf!r}")
        z, coords = _read_xyz_with_explicit_state(args.xyz, q, u)
        rid = str(args.reactant_id).strip() if args.reactant_id else args.xyz.stem
        return [
            {
                "reaction_id": rid,
                "atomic_numbers": z,
                "r_coords_ang": coords,
                "charge": q,
                "uhf": u,
                "smiles": args.smiles,
                "inchi": args.inchi,
                "source": str(args.xyz),
            }
        ]

    assert args.npz is not None
    _assert_not_blind_key(args.npz)
    if not args.npz.is_file():
        raise FileNotFoundError(f"NPZ file not found: {args.npz}")
    raw_recs = load_records_npz(args.npz, include_targets=False)
    by_id = {r.reaction_id: r for r in raw_recs}

    if args.reactant_ids:
        req_ids = [tok.strip() for tok in str(args.reactant_ids).split(",") if tok.strip()]
        if not req_ids:
            raise ValueError("--reactant-ids was empty.")
        missing = [rid for rid in req_ids if rid not in by_id]
        if missing:
            raise ValueError(f"Requested reactant ID(s) not found in {args.npz}: {missing}")
        chosen = [by_id[rid] for rid in req_ids]
    else:
        chosen = raw_recs

    targets: list[dict[str, Any]] = []
    for rec in chosen:
        se = rec.strip_targets_for_single_ended(allow_quarantined=False, require_unimolecular=False)
        assert se.p_coords_ang is None and se.ts_coords_ang is None and se.b_p is None
        smi = se.metadata.get("rsmi") or se.metadata.get("smiles")
        inc = se.metadata.get("rinchi") or se.metadata.get("inchi")
        targets.append(
            {
                "reaction_id": se.reaction_id,
                "atomic_numbers": np.asarray(se.atomic_numbers, dtype=np.int32),
                "r_coords_ang": np.asarray(se.r_coords_ang, dtype=np.float64),
                "charge": float(se.charge),
                "uhf": int(se.uhf),
                "smiles": str(smi).strip() if smi is not None and str(smi).strip() else None,
                "inchi": str(inc).strip() if inc is not None and str(inc).strip() else None,
                "source": str(args.npz),
            }
        )
    return targets


def _serialize_crn_result(
    crn: CRNResult,
    *,
    target: dict[str, Any],
    cfg: CRNConfig,
    args: argparse.Namespace,
    eyring: dict[str, Any],
    ckpt_sha: str | None,
    gpu_name: str,
) -> dict[str, Any]:
    root_node = crn.species[crn.root_species_key]
    rev_pairs: set[tuple[str, str]] = set()
    for st in crn.steps.values():
        if st.reverse_step_id is not None and st.reverse_step_id in crn.steps:
            pair = (st.step_id, st.reverse_step_id) if st.step_id < st.reverse_step_id else (st.reverse_step_id, st.step_id)
            rev_pairs.add(pair)

    species_out: dict[str, dict[str, Any]] = {}
    for k, sp in sorted(crn.species.items(), key=lambda kv: (kv[1].generation, kv[0])):
        species_out[k] = {
            "species_key": sp.species_key,
            "display_label": sp.display_label,
            "atomic_numbers": np.asarray(sp.atomic_numbers, dtype=np.int32).tolist(),
            "coords_ang": np.asarray(sp.coords_ang, dtype=np.float64).tolist(),
            "charge": float(sp.charge),
            "uhf": int(sp.uhf),
            "energy_eh": float(sp.energy_eh),
            "generation": int(sp.generation),
            "min_path_barrier_kcal": float(sp.min_path_barrier_kcal),
            "expanded": bool(sp.expanded),
            "n_atoms": int(sp.n_atoms),
            "formula": str(sp.formula),
            "species_stoichiometry_key": list(sp.species_stoichiometry_key) if sp.species_stoichiometry_key is not None else None,
            "is_fragment": bool(sp.is_fragment),
            "parent_step_id": sp.parent_step_id,
            "cofragment_energy_offset_eh": float(sp.cofragment_energy_offset_eh),
            "n_components": int(sp.n_components),
            "best_conformer_idx": int(sp.best_conformer_idx),
            "n_conformers_seen": int(sp.n_conformers_seen),
            "conformer_energy_span_kcal": float(sp.conformer_energy_span_kcal),
            "b_mat_source": str(sp.b_mat_source),
        }

    return {
        "schema": "rxnrlvr-crn/v4",
        "created_utc": _utc_now_iso(),
        "host": socket.gethostname(),
        "gpu": gpu_name,
        "repo_commit": _git_sha(REPO_ROOT),
        "label": str(args.label),
        "mode": str(args.mode),
        "model_checkpoint": str(args.ckpt) if args.ckpt is not None else None,
        "model_checkpoint_sha256": ckpt_sha,
        "zero_spin_cond": bool(args.zero_spin_cond),
        "strictly_product_free": True,
        "config": asdict(cfg),
        "reactant": {
            "reaction_id": target["reaction_id"],
            "source": target["source"],
            "formula": molecular_formula(target["atomic_numbers"]),
            "n_atoms": int(len(target["atomic_numbers"])),
            "charge": float(target["charge"]),
            "uhf": int(target["uhf"]),
            "root_b_mat_source": str(root_node.b_mat_source),
        },
        "root_species_key": crn.root_species_key,
        "stats": {
            "n_species_discovered": len(crn.species),
            "n_fragments_discovered": sum(1 for sp in crn.species.values() if sp.is_fragment),
            "n_species_expanded": sum(1 for sp in crn.species.values() if sp.expanded),
            "n_elementary_steps_discovered": len(crn.steps),
            "n_dissociation_steps": sum(1 for st in crn.steps.values() if st.is_dissociation),
            "n_dissociation_exact_parity": sum(
                1 for st in crn.steps.values() if st.is_dissociation and st.spin_assignment_status == "exact_parity"
            ),
            "n_dissociation_ambiguous": sum(
                1 for st in crn.steps.values() if st.is_dissociation and st.spin_assignment_status == "ambiguous"
            ),
            "n_reverse_linked_pairs": len(rev_pairs),
            "n_multistep_routes": len(crn.multistep_routes),
            "max_route_length": max((int(r["n_steps"]) for r in crn.multistep_routes), default=0),
            "max_conformer_span_kcal": max(
                (float(sp.conformer_energy_span_kcal) for sp in crn.species.values()), default=0.0
            ),
            "status_counts": dict(crn.status_counts),
            "gad_status_counts": dict(crn.gad_status_counts),
            "budget_exhausted": bool(crn.budget_exhausted),
            "total_oracle_calls": int(crn.total_oracle_calls),
            "max_oracle_calls": int(cfg.max_oracle_calls),
            "wall_sec": float(crn.wall_sec),
        },
        "species": species_out,
        "steps": {k: st.to_json_dict() for k, st in sorted(crn.steps.items())},
        "multistep_routes": list(crn.multistep_routes),
        "eyring_branching": eyring,
    }


def _build_dft_queue(
    crn: CRNResult,
    *,
    target: dict[str, Any],
    crn_json_path: Path,
    crn_json_sha: str,
    label: str,
    mode: str,
    top_k: int,
) -> dict[str, Any]:
    ordered_steps = sorted(
        (st for st in crn.steps.values() if math.isfinite(float(st.barrier_fwd_kcal))),
        key=lambda st: (
            float(st.barrier_fwd_kcal),
            float(st.grad_rms_eh_bohr) if math.isfinite(float(st.grad_rms_eh_bohr)) else float("inf"),
            st.step_id,
        ),
    )
    selected = ordered_steps[: max(0, int(top_k))]
    candidates: list[dict[str, Any]] = []
    for rank, st in enumerate(selected, start=1):
        candidates.append(
            {
                "priority_rank": rank,
                "step_id": st.step_id,
                "reactant_id": target["reaction_id"],
                "generation": int(st.generation),
                "z": np.asarray(st.atomic_numbers, dtype=np.int32).tolist(),
                "charge": float(st.charge),
                "uhf": int(st.uhf),
                "r_coords_ang": np.asarray(st.r_coords_ang, dtype=np.float64).tolist(),
                "ts_coords_ang": np.asarray(st.ts_coords_ang, dtype=np.float64).tolist(),
                "p_coords_ang": np.asarray(st.p_coords_ang, dtype=np.float64).tolist(),
                "r_key": st.source_key,
                "p_key": st.target_key,
                "channel_key": st.channel_key,
                "is_dissociation": bool(st.is_dissociation),
                "spin_assignment_status": str(st.spin_assignment_status),
                "fragment_keys": list(st.fragment_keys),
                "fragment_formulas": list(st.fragment_formulas),
                "fragment_charges": [float(q) for q in st.fragment_charges],
                "fragment_uhfs": [int(u) for u in st.fragment_uhfs],
                "cofragment_energy_offset_eh": float(st.cofragment_energy_offset_eh),
                "source_cofragment_energy_offset_eh": float(st.source_cofragment_energy_offset_eh),
                "reverse_step_id": st.reverse_step_id,
                "gfn2_barrier_fwd_kcal": float(st.barrier_fwd_kcal),
                "gfn2_barrier_rev_kcal": float(st.barrier_rev_kcal),
                "gfn2_nu1_cm1": float(st.nu1_cm1),
                "gfn2_nu2_cm1": float(st.nu2_cm1),
                "gfn2_grad_rms_eh_bohr": float(st.grad_rms_eh_bohr),
                "ts_energy_eh": float(st.ts_energy_eh),
                "r_energy_eh": float(st.r_energy_eh),
                "p_energy_eh": float(st.p_energy_eh),
                "v1_mw_unit": (
                    np.asarray(st.v1_mw_unit, dtype=np.float64).tolist()
                    if st.v1_mw_unit is not None
                    else None
                ),
            }
        )
    return {
        "schema": "rxnrlvr-crn-dft-queue/v4",
        "created_utc": _utc_now_iso(),
        "repo_commit": _git_sha(REPO_ROOT),
        "label": str(label),
        "mode": str(mode),
        "reactant_id": target["reaction_id"],
        "formula": molecular_formula(target["atomic_numbers"]),
        "root_species_key": crn.root_species_key,
        "source_crn_json": str(crn_json_path),
        "source_crn_json_sha256": crn_json_sha,
        "n_total_steps": len(crn.steps),
        "export_dft_top_k": int(top_k),
        "n_candidates": len(candidates),
        "candidates": candidates,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V4.2: Product-free open CRN discovery runner.")
    ap.add_argument("--npz", type=Path, default=None, help="Input NPZ dataset (targets strictly ignored).")
    ap.add_argument("--reactant-ids", type=str, default=None, help="Comma-separated reaction_ids from --npz.")
    ap.add_argument("--xyz", type=Path, default=None, help="Single reactant XYZ file.")
    ap.add_argument("--charge", type=float, default=None, help="Explicit net charge (required with --xyz).")
    ap.add_argument("--uhf", type=int, default=None, help="Explicit unpaired electrons multiplicity-1 (required with --xyz).")
    ap.add_argument("--reactant-id", type=str, default=None, help="Optional label ID when using --xyz.")
    ap.add_argument("--smiles", type=str, default=None, help="Optional reactant SMILES for Kekule BE seeding (--xyz).")
    ap.add_argument("--inchi", type=str, default=None, help="Optional reactant InChI for Kekule BE seeding (--xyz).")

    ap.add_argument("--mode", choices=("model", "classical_se_gad"), default="model")
    ap.add_argument("--ckpt", type=Path, default=None, help="Model checkpoint path (required for --mode model).")
    ap.add_argument("--label", type=str, default="crn", help="Run label used in output filenames.")
    ap.add_argument("--zero-spin-cond", action="store_true", help="Zero charge/uhf/s_r/q_glob on model input only.")
    ap.add_argument("--no-ema", action="store_true", help="Disable EMA weights when loading --ckpt.")

    ap.add_argument("--max-oracle-calls", type=int, default=25_000)
    ap.add_argument("--samples-per-species", type=int, default=24)
    ap.add_argument("--ode-steps", type=int, default=30)
    ap.add_argument("--gad-top-k", type=int, default=8)
    ap.add_argument("--gad-steps", type=int, default=24)
    ap.add_argument("--n-lanczos", type=int, default=12)
    ap.add_argument("--irc-steps", type=int, default=28)
    ap.add_argument("--irc-lbfgs-finish-steps", type=int, default=16)
    ap.add_argument("--gad-finish-prfo-steps", type=int, default=0)
    ap.add_argument("--prefer-negative-curvature", dest="prefer_negative_curvature", action="store_true")
    ap.add_argument("--no-prefer-negative-curvature", dest="prefer_negative_curvature", action="store_false")
    ap.set_defaults(prefer_negative_curvature=True)

    ap.add_argument("--max-generations", type=int, default=3)
    ap.add_argument("--max-species", type=int, default=12)
    ap.add_argument("--max-barrier-kcal", type=float, default=85.0)
    ap.add_argument("--min-barrier-kcal", type=float, default=-5.0)
    ap.add_argument("--expand-radical-fragments", dest="expand_radical_fragments", action="store_true")
    ap.add_argument("--no-expand-radical-fragments", dest="expand_radical_fragments", action="store_false")
    ap.set_defaults(expand_radical_fragments=True)
    ap.add_argument("--min-fragment-atoms", type=int, default=5)
    ap.add_argument("--ts-dedup-rmsd-ang", type=float, default=0.15)
    ap.add_argument("--max-route-steps", type=int, default=5)
    ap.add_argument("--max-routes", type=int, default=50)

    ap.add_argument("--n-workers", type=int, default=32)
    ap.add_argument("--oracle-name", type=str, default="tblite_gfn2_xtb")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--export-dft-top-k", type=int, default=12)
    ap.add_argument("--export-intermediates", action="store_true")
    ap.add_argument("--intermediates-include-root", action="store_true")
    ap.add_argument("--temperatures-k", type=str, default="298.15,600.0,1000.0")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional frozen split manifest JSON validated fail-closed via validate_manifest_split_role.",
    )
    ap.add_argument(
        "--manifest-expected-role",
        type=str,
        default=None,
        help="Optional expected manifest split role for --npz when --manifest is passed (e.g., blind_test, dev, rl_pool).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs/guards/manifest and print run plan without oracle calls.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.mode == "model" and args.ckpt is None:
        raise ValueError("--mode model requires --ckpt.")
    if args.ckpt is not None and not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    oracle_name = validate_online_oracle_name(args.oracle_name)
    temps = _parse_float_list(args.temperatures_k)

    manifest_validation: dict[str, Any] | None = None
    if args.manifest is not None:
        file_map = {args.npz.name: args.npz} if args.npz is not None else None
        manifest_validation = validate_manifest_split_role(
            args.manifest,
            expected_role=args.manifest_expected_role,
            file_sha256_map=file_map,
        )

    targets = _load_target_reactants(args)
    if args.dry_run:
        plan = {
            "schema": "rxnrlvr-v4-2-crn-dry-run/v1",
            "status": "dry_run_ok",
            "dry_run": True,
            "mode": str(args.mode),
            "label": str(args.label),
            "oracle_name": oracle_name,
            "dft_calls_used": 0,
            "ckpt": str(args.ckpt) if args.ckpt is not None else None,
            "ckpt_sha256": _sha256_file(args.ckpt) if args.ckpt is not None else None,
            "zero_spin_cond": bool(args.zero_spin_cond),
            "n_targets": len(targets),
            "reactant_ids": [str(t["reaction_id"]) for t in targets],
            "temperatures_k": list(temps),
            "max_oracle_calls": int(args.max_oracle_calls),
            "out_dir": str(args.out_dir),
            "manifest_validation": manifest_validation,
            "repo_commit": _git_sha(REPO_ROOT),
        }
        print(json.dumps(_json_sanitize(plan), indent=2, allow_nan=False))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    model: Any = None
    ckpt_sha: str | None = None
    device_str = "cpu"
    gpu_name = "cpu"
    if args.mode == "model":
        import torch

        from rxnrlvr.rlvr.trainer import load_checkpoint

        assert args.ckpt is not None
        if args.device == "auto":
            device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            device_str = str(args.device)
        dev = torch.device(device_str)
        if dev.type == "cuda" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(dev.index or 0)
        ckpt_sha = _sha256_file(args.ckpt)
        model, _meta = load_checkpoint(args.ckpt, device=dev, use_ema=not bool(args.no_ema))

    oracle = build_oracle(oracle_name)
    if bool(getattr(getattr(oracle, "capabilities", None), "is_non_circular_auditor", False)):
        raise ValueError(f"Refusing non-circular DFT auditor oracle {oracle_name!r} during CRN discovery.")
    safe_label = _slug(args.label, default="crn")
    t_all = time.monotonic()

    for idx, target in enumerate(targets):
        rid = str(target["reaction_id"])
        safe_id = _slug(rid, default=f"r{idx}")
        cfg = CRNConfig(
            max_generations=int(args.max_generations),
            max_species_to_expand=int(args.max_species),
            samples_per_species=int(args.samples_per_species),
            ode_steps=int(args.ode_steps),
            gad_top_k=int(args.gad_top_k),
            gad_steps=int(args.gad_steps),
            max_barrier_kcal=float(args.max_barrier_kcal),
            min_barrier_kcal=float(args.min_barrier_kcal),
            max_oracle_calls=int(args.max_oracle_calls),
            n_workers=int(args.n_workers),
            oracle_worker_name=str(args.oracle_name),
            seed=int(args.seed) + 9973 * idx,
            n_lanczos=int(args.n_lanczos),
            irc_steps=int(args.irc_steps),
            irc_lbfgs_finish_steps=int(args.irc_lbfgs_finish_steps),
            gad_finish_prfo_steps=int(args.gad_finish_prfo_steps),
            prefer_negative_curvature=bool(args.prefer_negative_curvature),
            zero_spin_cond=bool(args.zero_spin_cond),
            proposal_mode=str(args.mode),
            expand_radical_fragments=bool(args.expand_radical_fragments),
            min_fragment_atoms=int(args.min_fragment_atoms),
            ts_dedup_rmsd_ang=float(args.ts_dedup_rmsd_ang),
            max_route_steps=int(args.max_route_steps),
            max_routes=int(args.max_routes),
            strict_hard_budget=True,
        )
        form = molecular_formula(target["atomic_numbers"])
        print(
            f"=== [V4.2 CRN Discover {idx + 1}/{len(targets)}] label={args.label} mode={args.mode} "
            f"id={rid} formula={form} n={len(target['atomic_numbers'])} "
            f"q={target['charge']:+.0f} uhf={target['uhf']} gens={cfg.max_generations} "
            f"max_sp={cfg.max_species_to_expand} K={cfg.samples_per_species} "
            f"budget={cfg.max_oracle_calls} ===",
            flush=True,
        )
        explorer = OpenCRNExplorer(model, oracle, cfg=cfg, device=device_str)
        crn = explorer.explore(
            target["atomic_numbers"],
            target["r_coords_ang"],
            charge=float(target["charge"]),
            uhf=int(target["uhf"]),
            root_name=rid,
            smiles=target["smiles"],
            inchi=target["inchi"],
        )
        eyring = compute_eyring_branching(crn, temperatures_k=temps)

        crn_path = args.out_dir / f"crn_{safe_label}_{safe_id}.json"
        crn_payload = _serialize_crn_result(
            crn,
            target=target,
            cfg=cfg,
            args=args,
            eyring=eyring,
            ckpt_sha=ckpt_sha,
            gpu_name=gpu_name,
        )
        crn_sha = _atomic_write_json(crn_path, crn_payload)

        queue_path = args.out_dir / f"crn_dft_queue_{safe_label}_{safe_id}.json"
        queue_payload = _build_dft_queue(
            crn,
            target=target,
            crn_json_path=crn_path,
            crn_json_sha=crn_sha,
            label=args.label,
            mode=args.mode,
            top_k=int(args.export_dft_top_k),
        )
        _atomic_write_json(queue_path, queue_payload)

        inter_msg = ""
        if args.export_intermediates:
            recs = export_intermediates_records(
                crn,
                include_root=bool(args.intermediates_include_root),
                only_radicals=True,
                only_unimolecular=True,
                min_atoms=2,
                id_prefix=f"{safe_label}_{safe_id}",
            )
            if recs:
                inter_path = args.out_dir / f"crn_intermediates_{safe_label}_{safe_id}.npz"
                save_records_npz(recs, inter_path, single_ended_only=True, require_unimolecular=True)
                inter_msg = f" intermediates={len(recs)}->{inter_path.name}"
            else:
                inter_msg = " intermediates=0"

        print(
            f"=== [V4.2 CRN DONE] id={rid} species={len(crn.species)} "
            f"(frags={crn_payload['stats']['n_fragments_discovered']}) "
            f"steps={len(crn.steps)} (dissoc={crn_payload['stats']['n_dissociation_steps']}) "
            f"routes={len(crn.multistep_routes)} dft_queue={queue_payload['n_candidates']} "
            f"calls={crn.total_oracle_calls}/{cfg.max_oracle_calls} "
            f"budget_hit={crn.budget_exhausted} wall={crn.wall_sec}s -> {crn_path.name}{inter_msg} ===",
            flush=True,
        )

    print(
        f"=== [V4.2 CRN ALL DONE] n_reactants={len(targets)} total_wall={round(time.monotonic() - t_all, 2)}s "
        f"out_dir={args.out_dir} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
