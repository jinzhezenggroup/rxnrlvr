#!/usr/bin/env python3
"""Deterministic, auditable World A/B/C radical split freeze for Milestone v3 (Issue #10 item 5).

Produces under ``--out-dir`` (default ``/data/lhshen/rxnrlvr/frozen_v3/``, ``<= 2 GiB``):
- ``dev_hypothesis_radicals.npz``: the exact 15 v2-evaluated/audited BH9 radicals
  (14 ``bh9_blind_radicals`` + Flagship A ``BH9_01_1TS``), strictly R-only and excluded from
  World B and World C.
- ``v3_radical_rl_pool.npz`` (World B): unimolecular open-shell radicals (``uhf > 0``,
  ``n_components_r == 1``), strict R-only single-ended firewall (all product/TS/b_p/barrier
  keys omitted from the NPZ archive).
- ``v3_radical_blind_test.npz`` (World C): unimolecular open-shell radicals (``uhf > 0``,
  ``n_components_r == 1``), strict R-only single-ended firewall, and 0 overlap with World A
  (Transition1x), World B, ``dev_hypothesis_radicals``, and v2 ``bh9_rl_pool`` IDs.

And writes a JSON manifest (default ``manifests/v3_radical_splits_v1.json``) recording source
provenance (URL/path/SHA-256/license), SHA-256 checksums, bimolecular ``CYCLO70`` quarantine
accounting, per-file single-ended firewall verification, and the full 4-way zero-overlap audit
(0 reaction ID, 0 canonical reactant graph, 0 parent molecular formula, 0 reaction family,
0 bimolecular records in World B / World C / dev).

Fail-closed: never silently relaxes overlap rules, never admits bimolecular records, never
defaults missing charge/uhf, and exits non-zero without writing the canonical manifest if any
gate or minimum split-size check fails (writing a ``*.failed.json`` diagnostic instead).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import datetime as _dt
import hashlib
import json
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from rxnrlvr.data import (
    V2_DEV_HYPOTHESIS_RADICAL_IDS,
    ReactionRecord,
    audit_four_way_zero_overlap,
    audit_single_ended_npz,
    canonical_parent_formula,
    is_quarantined_record,
    load_bh9_refdata_reactants_single_ended,
    load_cyclo70_refdata,
    load_records_npz,
    load_t1x_m0_records,
    normalize_reaction_family,
    precompute_reactant_electronic_features,
    save_records_npz,
    split_radical_worlds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAX_OUTPUT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB cap per Issue #10
DEFAULT_EF_CALL_CAP = 7_443  # 7,446 Issue #10 cap minus 3 tblite scouting calls (board #15/#18)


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
    """Return HEAD commit SHA or 'unknown' (gpu-dispatch snapshots strip .git)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        sha = out.strip()
        return sha if sha else "unknown"
    except Exception:
        return "unknown"


def _load_id_list(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".json":
        obj = json.loads(raw)
        if not isinstance(obj, list):
            raise ValueError(f"Expected JSON list of reaction IDs in {path}")
        return [str(x).strip() for x in obj if str(x).strip()]
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def _parse_extra_npz_specs(specs: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in specs:
        if "=" in raw:
            name, path_str = raw.split("=", 1)
            out.append((name.strip(), Path(path_str.strip())))
        else:
            p = Path(raw.strip())
            out.append((p.stem, p))
    return out


def _load_world_a(
    t1x_dir: Path | None,
    t1x_m0_npz: Path | None,
    t1x_splits: Sequence[str],
    skip_world_a: bool,
) -> tuple[list[ReactionRecord], dict[str, Any]]:
    if skip_world_a:
        return [], {"status": "skipped_by_flag", "n_records": 0}

    records: list[ReactionRecord] = []
    meta: dict[str, Any] = {
        "license": "CC-BY-4.0 / public Transition1x",
        "splits_loaded": list(t1x_splits),
        "files": {},
    }
    used_dir = False
    if t1x_dir is not None and t1x_dir.is_dir():
        dir_files = {sp: t1x_dir / f"t1x_elec_{sp}.npz" for sp in t1x_splits}
        if all(p.exists() for p in dir_files.values()):
            used_dir = True
            for sp, p in dir_files.items():
                recs = load_records_npz(p)
                records.extend(recs)
                meta["files"][f"t1x_elec_{sp}.npz"] = {
                    "path": str(p),
                    "sha256": _sha256_file(p),
                    "bytes": p.stat().st_size,
                    "n_records": len(recs),
                }
            meta["source_mode"] = "frozen_t1x_elec_dir"

    if not used_dir:
        if t1x_m0_npz is None or not t1x_m0_npz.exists():
            raise FileNotFoundError(
                f"World A Transition1x not found: checked dir={t1x_dir} and m0_npz={t1x_m0_npz}. "
                "Provide --t1x-dir or --t1x-m0-npz (or pass --skip-world-a for synthetic tests)."
            )
        meta["source_mode"] = "t1x_m0_npz"
        meta["files"][t1x_m0_npz.name] = {
            "path": str(t1x_m0_npz),
            "sha256": _sha256_file(t1x_m0_npz),
            "bytes": t1x_m0_npz.stat().st_size,
        }
        for sp in t1x_splits:
            recs = load_t1x_m0_records(t1x_m0_npz, split=sp)
            records.extend(recs)
            meta[f"n_{sp}"] = len(recs)

    meta["n_records"] = len(records)
    return records, meta


def _summarize_split_entry(
    recs: list[ReactionRecord],
    *,
    path: Path | None,
    sha256: str | None,
    n_bytes: int | None,
    firewall_audit: dict[str, Any] | None,
    family_taxonomy: str,
) -> dict[str, Any]:
    n_atoms = [r.n_atoms for r in recs]
    elems = sorted({int(z) for r in recs for z in r.atomic_numbers})
    formulas = sorted({canonical_parent_formula(r.atomic_numbers) for r in recs})
    fam_counts = Counter(
        normalize_reaction_family(
            r.reaction_family,
            mechanism_class=r.mechanism_class,
            reaction_id=r.reaction_id,
            dataset=r.dataset,
            formula=canonical_parent_formula(r.atomic_numbers),
            taxonomy=family_taxonomy,
        )
        for r in recs
    )
    ds_counts = Counter(r.dataset for r in recs)
    return {
        "path": str(path) if path is not None else None,
        "sha256": sha256,
        "bytes": n_bytes,
        "n_records": len(recs),
        "n_open_shell": sum(1 for r in recs if r.uhf > 0),
        "n_charged": sum(1 for r in recs if abs(r.charge) > 0.5),
        "n_atoms_range": [min(n_atoms), max(n_atoms)] if n_atoms else None,
        "elements": elems,
        "n_unique_formulas": len(formulas),
        "n_unique_families": len(fam_counts),
        "family_counts": dict(sorted(fam_counts.items())),
        "dataset_counts": dict(sorted(ds_counts.items())),
        "r_elec_cond_populated": sum(1 for r in recs if r.r_elec_cond is not None),
        "single_ended_firewall_audit": firewall_audit,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Freeze Milestone v3 World A/B/C radical splits with strict 4-way zero-overlap audit."
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/frozen_v3"),
        help="Output directory for frozen NPZ bundles (default: /data/lhshen/rxnrlvr/frozen_v3).",
    )
    ap.add_argument(
        "--out-manifest",
        type=Path,
        default=REPO_ROOT / "manifests" / "v3_radical_splits_v1.json",
        help="Output JSON manifest path (default: manifests/v3_radical_splits_v1.json).",
    )
    ap.add_argument(
        "--t1x-dir",
        type=Path,
        default=Path("/data/lhshen/rxnrlvr/frozen"),
        help="Directory holding t1x_elec_{train,val,test}.npz (World A).",
    )
    ap.add_argument(
        "--t1x-m0-npz",
        type=Path,
        default=Path(os.environ.get("RXNRLVR_T1X_NPZ", str(Path.home() / "data/t1x/t1x_m0_v1.npz"))),
        help="Fallback t1x_m0_v1.npz path if --t1x-dir is absent.",
    )
    ap.add_argument(
        "--t1x-splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Transition1x splits included in World A audit (default: train val test).",
    )
    ap.add_argument(
        "--skip-world-a",
        action="store_true",
        help="Skip loading World A Transition1x (ONLY for isolated synthetic unit tests).",
    )
    ap.add_argument(
        "--bh9-source",
        choices=["both", "frozen", "raw", "none"],
        default="both",
        help="BH9 ingestion source (default: both, preferring frozen entries to reuse r_elec_cond).",
    )
    ap.add_argument(
        "--bh9-frozen-dir",
        type=Path,
        default=Path("/data/lhshen/xtbflow-v2/frozen"),
        help="Directory holding v2 frozen bh9_*.npz and cyclo70_*.npz.",
    )
    ap.add_argument(
        "--refdata-root",
        type=Path,
        default=Path("/data/lhshen/xtbflow-v2/datasets/refdata"),
        help="Path to aoterodelaroza/refdata checkout (for raw 20_bh9 and CYCLO70 quarantine audit).",
    )
    ap.add_argument(
        "--extra-radical-npz",
        action="append",
        default=[],
        help="Additional standardized ReactionRecord NPZ file (repeatable; form: PATH or NAME=PATH).",
    )
    ap.add_argument(
        "--extra-provenance-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON mapping each extra dataset NAME -> {url/doi/license/source/...} "
            "(fail-closed: every NAME passed via --extra-radical-npz must be a top-level dict key)."
        ),
    )
    ap.add_argument(
        "--v2-manifest",
        type=Path,
        default=REPO_ROOT / "manifests" / "ood_splits_v1.json",
        help="v2 manifest used to exclude bh9_rl_pool IDs from World C.",
    )
    ap.add_argument(
        "--drop-v2-rl-pool",
        action="store_true",
        help="Drop v2 bh9_rl_pool IDs entirely instead of restricting them to World B only.",
    )
    ap.add_argument(
        "--dev-ids-file",
        type=Path,
        default=None,
        help="Optional JSON list or newline text file of dev_hypothesis_radicals IDs (default: exact 15 v2 radicals).",
    )
    ap.add_argument(
        "--expected-dev-count",
        type=int,
        default=len(V2_DEV_HYPOTHESIS_RADICAL_IDS),
        help="Expected exact count of dev_hypothesis_radicals (default: 15).",
    )
    ap.add_argument(
        "--family-taxonomy",
        choices=["default", "coarse", "bh9_sublabel"],
        default="default",
        help="Reaction family normalization taxonomy (default: default = strict coarse BH9_0X, explicit preserved).",
    )
    ap.add_argument(
        "--force-world-b-family",
        action="append",
        default=[],
        help="Force a normalized reaction family into World B (repeatable).",
    )
    ap.add_argument(
        "--force-world-c-family",
        action="append",
        default=[],
        help="Force a normalized reaction family into World C (repeatable).",
    )
    ap.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help=(
            "Exclude a normalized reaction family before union-find clustering (repeatable; "
            "recorded under excluded_family:<fam>; conflicts with --force-world-{b,c}-family fail closed)."
        ),
    )
    ap.add_argument("--world-b-fraction", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--covalent-scale", type=float, default=1.25)
    ap.add_argument("--max-atoms", type=int, default=60)
    ap.add_argument("--min-world-b", type=int, default=1)
    ap.add_argument("--min-world-c", type=int, default=1)
    ap.add_argument("--max-output-bytes", type=int, default=DEFAULT_MAX_OUTPUT_BYTES)
    ap.add_argument(
        "--precompute-elec",
        action="store_true",
        help="Precompute reactant-only r_elec_cond via tblite GFN2-xTB for records missing it.",
    )
    ap.add_argument(
        "--recompute-elec",
        action="store_true",
        help="Force recomputing r_elec_cond even when already cached (requires --precompute-elec).",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ef-call-cap", type=int, default=DEFAULT_EF_CALL_CAP)
    ap.add_argument(
        "--save-quarantined-npz",
        action="store_true",
        help="Also save quarantined bimolecular CYCLO70 audit records to a clearly named separate NPZ.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run ingestion, splitting, and 4-way audit without writing NPZ files (writes *.dry_run.json on pass or *.failed.json on fail; never overwrites --out-manifest).",
    )
    return ap


def _ingest_sources(args: argparse.Namespace) -> tuple[
    list[ReactionRecord],
    list[ReactionRecord],
    dict[str, Any],
    dict[str, Any],
]:
    """Ingest candidate radical records and audit CYCLO70 quarantine."""
    sources_meta: dict[str, Any] = {}
    quarantine_summary: dict[str, Any] = {
        "raw_cyclo70": {},
        "frozen_cyclo70": {},
        "bh9_non_unimolecular": [],
    }
    cyclo_quarantined: list[ReactionRecord] = []

    by_id: dict[str, ReactionRecord] = {}
    duplicate_skipped: list[str] = []

    def _add_candidate(rec: ReactionRecord) -> None:
        rid = rec.reaction_id.strip()
        if not rid:
            return
        if rid in by_id:
            duplicate_skipped.append(rid)
            return
        by_id[rid] = rec

    # 1. BH9 (frozen preferred first so cached r_elec_cond is reused without extra E/F calls)
    if args.bh9_source in ("both", "frozen"):
        bh9_frozen_meta: dict[str, Any] = {"files": {}}
        if args.bh9_frozen_dir is not None and args.bh9_frozen_dir.is_dir():
            for fname in ("bh9_blind_test.npz", "bh9_rl_pool_single_ended.npz"):
                p = args.bh9_frozen_dir / fname
                if not p.exists() and fname == "bh9_rl_pool_single_ended.npz":
                    p = args.bh9_frozen_dir / "bh9_rl_pool_full_audit.npz"
                if p.exists():
                    recs = load_records_npz(p)
                    bh9_frozen_meta["files"][p.name] = {
                        "path": str(p),
                        "sha256": _sha256_file(p),
                        "bytes": p.stat().st_size,
                        "n_records_total": len(recs),
                        "n_open_shell": sum(1 for r in recs if r.uhf > 0),
                    }
                    for r in recs:
                        if r.uhf > 0:
                            bad_q, _ = is_quarantined_record(r, covalent_scale=args.covalent_scale)
                            r_clean = (
                                r
                                if bad_q
                                else r.strip_targets_for_single_ended(
                                    require_unimolecular=True,
                                    covalent_scale=args.covalent_scale,
                                )
                            )
                            r_clean.reaction_family = normalize_reaction_family(
                                "",
                                mechanism_class=r_clean.mechanism_class,
                                reaction_id=r_clean.reaction_id,
                                dataset=r_clean.dataset,
                                formula=canonical_parent_formula(r_clean.atomic_numbers),
                                taxonomy=args.family_taxonomy,
                            )
                            _add_candidate(r_clean)
        elif args.bh9_source == "frozen":
            raise FileNotFoundError(f"BH9 frozen dir not found: {args.bh9_frozen_dir}")
        sources_meta["bh9_frozen_v2"] = bh9_frozen_meta

    if args.bh9_source in ("both", "raw"):
        bh9_raw_q: list[ReactionRecord] = []
        if args.refdata_root is not None and (args.refdata_root / "20_bh9").is_dir():
            din_p = args.refdata_root / "10_din" / "bh9_bh.din"
            raw_recs, raw_stats = load_bh9_refdata_reactants_single_ended(
                args.refdata_root,
                max_atoms=None,
                open_shell_only=True,
                covalent_scale=args.covalent_scale,
                quarantined_out=bh9_raw_q,
                family_taxonomy=args.family_taxonomy,
            )
            sources_meta["aoterodelaroza_refdata_bh9_raw"] = {
                "url": "https://github.com/aoterodelaroza/refdata",
                "license": "GPL-3.0",
                "refdata_root": str(args.refdata_root),
                "bh9_din_sha256": _sha256_file(din_p) if din_p.exists() else None,
                "commit_sha": _safe_git_sha(args.refdata_root),
                "parse_stats": raw_stats,
                "n_quarantined_non_unimolecular": len(bh9_raw_q),
            }
            quarantine_summary["bh9_non_unimolecular"] = sorted(r.reaction_id for r in bh9_raw_q)
            for r in raw_recs:
                _add_candidate(r)
        elif args.bh9_source == "raw":
            raise FileNotFoundError(f"Raw BH9 refdata not found under {args.refdata_root}")

    # 2. CYCLO70 quarantine audit (NEVER admitted to radical candidate pool)
    if args.refdata_root is not None and (args.refdata_root / "10_din" / "cyclo70_bh.din").exists():
        cyc_unimol, cyc_stats = load_cyclo70_refdata(
            args.refdata_root,
            max_atoms=max(int(args.max_atoms), 100),
            include_bimolecular_quarantined=False,
            quarantined_out=cyclo_quarantined,
            covalent_scale=args.covalent_scale,
        )
        quarantine_summary["raw_cyclo70"] = {
            "parse_stats": cyc_stats,
            "n_unimolecular_kept_excluded_from_radicals": len(cyc_unimol),
            "n_bimolecular_or_non_unimol_quarantined": len(cyclo_quarantined),
            "quarantined_ids": sorted(r.reaction_id for r in cyclo_quarantined),
            "admitted_to_v3_radicals": 0,
        }
    if args.bh9_frozen_dir is not None and args.bh9_frozen_dir.is_dir():
        for fname in ("cyclo70_blind_test.npz", "cyclo70_rl_pool_single_ended.npz", "cyclo70_rl_pool_full_audit.npz"):
            p = args.bh9_frozen_dir / fname
            if p.exists():
                recs = load_records_npz(p)
                quarantine_summary["frozen_cyclo70"][fname] = {
                    "sha256": _sha256_file(p),
                    "n_total": len(recs),
                    "n_quarantined": sum(
                        1 for r in recs if is_quarantined_record(r, covalent_scale=args.covalent_scale)[0]
                    ),
                    "n_open_shell": sum(1 for r in recs if r.uhf > 0),
                    "admitted_to_v3_radicals": 0,
                }

    # 3. Extra standardized external radical NPZs
    extra_specs = _parse_extra_npz_specs(args.extra_radical_npz)
    extra_prov: dict[str, Any] = {}
    if args.extra_provenance_json is not None:
        loaded_prov = json.loads(args.extra_provenance_json.read_text(encoding="utf-8"))
        if not isinstance(loaded_prov, dict):
            raise ValueError(
                f"--extra-provenance-json {args.extra_provenance_json} must be a JSON object mapping NAME -> dict"
            )
        extra_prov = loaded_prov
        for name, _path in extra_specs:
            if name not in extra_prov or not isinstance(extra_prov[name], dict):
                raise ValueError(
                    f"--extra-provenance-json {args.extra_provenance_json} is missing required top-level "
                    f"object key {name!r} for --extra-radical-npz (present keys: {sorted(extra_prov.keys())}; "
                    f"expected schema: {{{name!r}: {{...}}}})"
                )

    for name, path in extra_specs:
        if not path.exists():
            raise FileNotFoundError(f"Extra radical NPZ {name!r} not found at {path}")
        recs = load_records_npz(path)
        n_open = 0
        n_quar = 0
        for r in recs:
            bad_q, _ = is_quarantined_record(r, covalent_scale=args.covalent_scale)
            if bad_q:
                n_quar += 1
            if r.uhf > 0:
                n_open += 1
            if r.reaction_family:
                r.reaction_family = normalize_reaction_family(
                    r.reaction_family,
                    taxonomy=args.family_taxonomy,
                )
            _add_candidate(r)
        prov = dict(extra_prov[name]) if name in extra_prov else {}
        sources_meta[f"extra::{name}"] = {
            **prov,
            "path": str(path),
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
            "n_records_total": len(recs),
            "n_open_shell": n_open,
            "n_quarantined_or_non_unimol": n_quar,
        }

    sources_meta["ingestion_summary"] = {
        "n_unique_candidates": len(by_id),
        "n_duplicate_ids_merged_preferring_first": len(duplicate_skipped),
    }
    return list(by_id.values()), cyclo_quarantined, sources_meta, quarantine_summary


def run_freeze(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()

    dev_ids = (
        _load_id_list(args.dev_ids_file)
        if args.dev_ids_file is not None
        else list(V2_DEV_HYPOTHESIS_RADICAL_IDS)
    )
    dev_id_set = set(dev_ids)
    if len(dev_id_set) != len(dev_ids):
        dups = sorted(rid for rid, cnt in Counter(dev_ids).items() if cnt > 1)
        raise ValueError(f"Duplicate IDs in dev_hypothesis_radicals list: {dups}")

    forbidden_world_c_ids: set[str] = set()
    v2_manifest_sha: str | None = None
    if args.v2_manifest is not None and args.v2_manifest.exists():
        v2_m = json.loads(args.v2_manifest.read_text(encoding="utf-8"))
        v2_manifest_sha = _sha256_file(args.v2_manifest)
        forbidden_world_c_ids.update(
            str(x).strip() for x in v2_m.get("split_reaction_ids", {}).get("bh9_rl_pool", [])
        )

    world_a, world_a_meta = _load_world_a(
        args.t1x_dir, args.t1x_m0_npz, args.t1x_splits, args.skip_world_a
    )
    candidates, cyclo_quarantined, sources_meta, quarantine_summary = _ingest_sources(args)
    sources_meta["transition1x_world_a"] = world_a_meta

    # Separate exact dev_hypothesis_radicals
    cand_by_id = {r.reaction_id.strip(): r for r in candidates}
    missing_dev_ids = sorted(rid for rid in dev_id_set if rid not in cand_by_id)
    dev_raw: list[ReactionRecord] = [cand_by_id[rid] for rid in sorted(dev_id_set) if rid in cand_by_id]
    remaining_candidates: list[ReactionRecord] = [
        r for r in candidates if r.reaction_id.strip() not in dev_id_set
    ]

    # Validate dev records are strictly unimolecular open-shell and strip targets
    dev_errors: list[str] = []
    dev_se: list[ReactionRecord] = []
    for r in dev_raw:
        bad_q, reason_q = is_quarantined_record(r, covalent_scale=args.covalent_scale)
        if bad_q:
            dev_errors.append(f"dev radical {r.reaction_id!r} quarantined: {reason_q}")
            continue
        if r.uhf <= 0:
            dev_errors.append(f"dev radical {r.reaction_id!r} is closed-shell (uhf={r.uhf})")
            continue
        dev_se.append(
            r.strip_targets_for_single_ended(
                require_unimolecular=True,
                covalent_scale=args.covalent_scale,
            )
        )

    excluded_fams = {
        normalize_reaction_family(f, taxonomy=args.family_taxonomy)
        for f in args.exclude_family
        if str(f).strip()
    }
    force_b_norm = {
        normalize_reaction_family(f, taxonomy=args.family_taxonomy)
        for f in args.force_world_b_family
        if str(f).strip()
    }
    force_c_norm = {
        normalize_reaction_family(f, taxonomy=args.family_taxonomy)
        for f in args.force_world_c_family
        if str(f).strip()
    }
    excl_conflict = sorted(excluded_fams & (force_b_norm | force_c_norm))
    if excl_conflict:
        raise ValueError(
            f"Conflicting --exclude-family and --force-world-{{b,c}}-family assignment: {excl_conflict}"
        )

    pre_excluded: dict[str, list[str]] = {}
    if excluded_fams:
        filtered_candidates: list[ReactionRecord] = []
        for r in remaining_candidates:
            fam = normalize_reaction_family(
                r.reaction_family,
                mechanism_class=r.mechanism_class,
                reaction_id=r.reaction_id,
                dataset=r.dataset,
                formula=canonical_parent_formula(r.atomic_numbers),
                taxonomy=args.family_taxonomy,
            )
            if fam and fam in excluded_fams:
                pre_excluded.setdefault(f"excluded_family:{fam}", []).append(r.reaction_id.strip())
            else:
                filtered_candidates.append(r)
    else:
        filtered_candidates = remaining_candidates

    world_b_raw, world_c_raw, excluded_by_reason = split_radical_worlds(
        filtered_candidates,
        world_a=world_a,
        dev_radicals=dev_se,
        world_b_fraction=args.world_b_fraction,
        seed=args.seed,
        family_taxonomy=args.family_taxonomy,
        covalent_scale=args.covalent_scale,
        max_atoms=args.max_atoms,
        forbidden_world_c_ids=forbidden_world_c_ids,
        drop_forbidden_world_c=args.drop_v2_rl_pool,
        force_world_b_families=set(args.force_world_b_family),
        force_world_c_families=set(args.force_world_c_family),
    )
    if pre_excluded:
        merged_excl = dict(excluded_by_reason)
        for k, vals in pre_excluded.items():
            merged_excl[k] = sorted(merged_excl.get(k, []) + vals)
        excluded_by_reason = dict(sorted(merged_excl.items()))

    world_b_se = [
        r.strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=args.covalent_scale)
        for r in world_b_raw
    ]
    world_c_se = [
        r.strip_targets_for_single_ended(require_unimolecular=True, covalent_scale=args.covalent_scale)
        for r in world_c_raw
    ]

    # Hard 4-way zero-overlap audit
    four_way = audit_four_way_zero_overlap(
        world_a,
        world_b_se,
        world_c_se,
        dev_se,
        family_taxonomy=args.family_taxonomy,
        require_non_empty_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
        require_unimolecular_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
        require_open_shell_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
        covalent_scale=args.covalent_scale,
    )

    gate_failures: list[str] = list(dev_errors)
    if missing_dev_ids:
        gate_failures.append(f"missing_dev_hypothesis_radical_ids={missing_dev_ids}")
    if len(dev_se) != int(args.expected_dev_count):
        gate_failures.append(f"dev_count={len(dev_se)} != expected_dev_count={int(args.expected_dev_count)}")
    if len(world_b_se) < int(args.min_world_b):
        gate_failures.append(f"world_b_count={len(world_b_se)} < min_world_b={int(args.min_world_b)}")
    if len(world_c_se) < int(args.min_world_c):
        gate_failures.append(f"world_c_count={len(world_c_se)} < min_world_c={int(args.min_world_c)}")
    world_c_forbid_hit = sorted({r.reaction_id.strip() for r in world_c_se} & forbidden_world_c_ids)
    if world_c_forbid_hit:
        gate_failures.append(f"world_c_contains_v2_rl_pool_ids={world_c_forbid_hit}")
    if not four_way["zero_leakage_pass"]:
        gate_failures.extend(four_way["failures"])

    # Optional reactant-only tblite electronic feature precomputation (only when split passes and not dry-run)
    ef_calls_consumed = 0
    elec_stats: dict[str, Any] = {"skipped": not args.precompute_elec}
    if args.precompute_elec and not args.dry_run and not gate_failures:
        all_targets = dev_se + world_b_se + world_c_se
        need_elec = all_targets if args.recompute_elec else [r for r in all_targets if r.r_elec_cond is None]
        if len(need_elec) > int(args.ef_call_cap):
            gate_failures.append(
                f"precompute_elec_needs={len(need_elec)} exceeds ef_call_cap={int(args.ef_call_cap)}"
            )
        elif need_elec:
            st = precompute_reactant_electronic_features(
                need_elec,
                include_product=False,
                batch_size=16,
                n_workers=max(1, int(args.workers)),
                oracle_worker_name="tblite_gfn2_xtb",
            )
            ef_calls_consumed = len(need_elec)
            elec_stats = {
                "skipped": False,
                "n_computed": len(need_elec),
                **st,
                "r_failed": int(st["n_records"]) - int(st["r_converged"]),
                "n_reused": len(all_targets) - len(need_elec),
            }
        else:
            elec_stats = {
                "skipped": False,
                "n_computed": 0,
                "n_records": 0,
                "r_converged": 0,
                "r_failed": 0,
                "p_converged": 0,
                "n_reused": len(all_targets),
            }

    splits_meta: dict[str, Any] = {}
    total_output_bytes = 0
    reloaded_audit: dict[str, Any] | None = None

    split_bundles = [
        ("dev_hypothesis_radicals", dev_se),
        ("v3_radical_rl_pool", world_b_se),
        ("v3_radical_blind_test", world_c_se),
    ]

    if not args.dry_run and not gate_failures:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".stage_v3_", dir=str(args.out_dir)) as stage_str:
            stage_dir = Path(stage_str)
            staged_files: list[tuple[str, Path, Path, str, int, dict[str, Any]]] = []
            reloaded_map: dict[str, list[ReactionRecord]] = {}
            for name, recs in split_bundles:
                stage_p = stage_dir / f"{name}.npz"
                final_p = args.out_dir / f"{name}.npz"
                sha = save_records_npz(
                    recs,
                    stage_p,
                    single_ended_only=True,
                    require_unimolecular=True,
                    allow_quarantined=False,
                    covalent_scale=args.covalent_scale,
                )
                fw = audit_single_ended_npz(
                    stage_p,
                    forbid_target_keys=True,
                    require_unimolecular=True,
                    require_open_shell=True,
                    covalent_scale=args.covalent_scale,
                )
                if not fw["firewall_pass"]:
                    gate_failures.append(f"{name}.npz firewall_fail: {fw['failures']}")
                sz = stage_p.stat().st_size
                total_output_bytes += sz
                staged_files.append((name, stage_p, final_p, sha, sz, fw))
                reloaded_map[name] = load_records_npz(stage_p, require_single_ended=True)

            # Re-run 4-way audit on reloaded float32 NPZ records to guarantee serialization invariance
            reloaded_audit = audit_four_way_zero_overlap(
                world_a,
                reloaded_map["v3_radical_rl_pool"],
                reloaded_map["v3_radical_blind_test"],
                reloaded_map["dev_hypothesis_radicals"],
                family_taxonomy=args.family_taxonomy,
                require_non_empty_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
                require_unimolecular_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
                require_open_shell_splits=("world_b", "world_c", "dev_hypothesis_radicals"),
                covalent_scale=args.covalent_scale,
            )
            if not reloaded_audit["zero_leakage_pass"]:
                gate_failures.extend(f"reloaded:{f}" for f in reloaded_audit["failures"])

            quar_staged: tuple[Path, Path, str, int] | None = None
            if args.save_quarantined_npz and cyclo_quarantined:
                q_stage = stage_dir / "quarantined_cyclo70_bimolecular.npz"
                q_final = args.out_dir / "quarantined_cyclo70_bimolecular.npz"
                q_sha = save_records_npz(
                    cyclo_quarantined,
                    q_stage,
                    single_ended_only=False,
                    require_unimolecular=False,
                    allow_quarantined=True,
                    covalent_scale=args.covalent_scale,
                )
                q_sz = q_stage.stat().st_size
                total_output_bytes += q_sz
                quar_staged = (q_stage, q_final, q_sha, q_sz)

            if total_output_bytes > int(args.max_output_bytes):
                gate_failures.append(
                    f"total_output_bytes={total_output_bytes} > max_output_bytes={int(args.max_output_bytes)}"
                )

            if not gate_failures:
                for name, stage_p, final_p, sha, sz, fw in staged_files:
                    os.replace(stage_p, final_p)
                    fw["path"] = str(final_p)
                    recs = dict(split_bundles)[name]
                    splits_meta[name] = _summarize_split_entry(
                        recs,
                        path=final_p,
                        sha256=sha,
                        n_bytes=sz,
                        firewall_audit=fw,
                        family_taxonomy=args.family_taxonomy,
                    )
                if quar_staged is not None:
                    q_stage, q_final, q_sha, q_sz = quar_staged
                    os.replace(q_stage, q_final)
                    quarantine_summary["saved_quarantined_npz"] = {
                        "path": str(q_final),
                        "sha256": q_sha,
                        "bytes": q_sz,
                        "n_records": len(cyclo_quarantined),
                    }
    if not splits_meta:
        for name, recs in split_bundles:
            splits_meta[name] = _summarize_split_entry(
                recs,
                path=None,
                sha256=None,
                n_bytes=None,
                firewall_audit=None,
                family_taxonomy=args.family_taxonomy,
            )

    passed = len(gate_failures) == 0
    manifest: dict[str, Any] = {
        "schema": "rxnrlvr-v3-radical-splits/v1",
        "issue": "#10 (Gate V3-G0 item 5)",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "dry_run": bool(args.dry_run),
        "config": {
            "seed": int(args.seed),
            "family_taxonomy": args.family_taxonomy,
            "covalent_scale": float(args.covalent_scale),
            "max_atoms": int(args.max_atoms),
            "world_b_fraction": float(args.world_b_fraction),
            "min_world_b": int(args.min_world_b),
            "min_world_c": int(args.min_world_c),
            "expected_dev_count": int(args.expected_dev_count),
            "drop_v2_rl_pool": bool(args.drop_v2_rl_pool),
            "force_world_b_families": list(args.force_world_b_family),
            "force_world_c_families": list(args.force_world_c_family),
            "exclude_families": sorted(excluded_fams),
            "skip_world_a": bool(args.skip_world_a),
            "bh9_source": args.bh9_source,
        },
        "sources": sources_meta,
        "dev_hypothesis_provenance": {
            "expected_ids": list(dev_ids),
            "evidence_files": [
                "docs/evidence/v2_2_gate_g2_mvp_20261214.json",
                "docs/evidence/v2_3a_gate_g3_20261214.json",
                "docs/evidence/v2_3b_blackbox_dft_audit_20261215.json",
                "docs/evidence/v2_4_flagship_a_crn_dft_20261217.json",
            ],
            "note": (
                "Exact 15 v2-evaluated/audited open-shell BH9 radicals from bh9_blind_test "
                "(14 bh9_blind_radicals + Flagship A BH9_01_1TS). Quarantined from World B & World C."
            ),
        },
        "v2_rl_pool_disambiguation": {
            "v2_manifest_path": str(args.v2_manifest) if args.v2_manifest is not None else None,
            "v2_manifest_sha256": v2_manifest_sha,
            "n_forbidden_world_c_ids": len(forbidden_world_c_ids),
            "policy": "dropped_entirely" if args.drop_v2_rl_pool else "world_b_only_never_world_c",
        },
        "cyclo70_quarantine": quarantine_summary,
        "splits": splits_meta,
        "split_reaction_ids": {
            name: sorted(r.reaction_id for r in recs) for name, recs in split_bundles
        },
        "excluded_counts": {k: len(v) for k, v in excluded_by_reason.items()},
        "excluded_by_reason": {k: v[:200] for k, v in excluded_by_reason.items()},
        "four_way_zero_overlap_audit": four_way,
        "reloaded_four_way_audit": reloaded_audit,
        "electronic_feature_precompute": elec_stats,
        "resource_accounting": {
            "ef_calls_consumed": ef_calls_consumed,
            "ef_call_cap": int(args.ef_call_cap),
            "within_ef_cap": ef_calls_consumed <= int(args.ef_call_cap),
            "total_output_bytes": total_output_bytes,
            "max_output_bytes": int(args.max_output_bytes),
            "within_disk_cap": total_output_bytes <= int(args.max_output_bytes),
            "wall_sec": round(time.monotonic() - t0, 3),
        },
        "gate_failures": gate_failures,
        "gate_v3_g0_data_pass": passed,
    }

    if not passed:
        target_manifest = args.out_manifest.with_suffix(".failed.json")
    elif args.dry_run:
        target_manifest = args.out_manifest.with_suffix(".dry_run.json")
    else:
        target_manifest = args.out_manifest
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["_written_manifest_path"] = str(target_manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    manifest = run_freeze(args)
    summary = {
        "gate_v3_g0_data_pass": manifest["gate_v3_g0_data_pass"],
        "dry_run": manifest["dry_run"],
        "dev": manifest["splits"]["dev_hypothesis_radicals"]["n_records"],
        "world_b": manifest["splits"]["v3_radical_rl_pool"]["n_records"],
        "world_c": manifest["splits"]["v3_radical_blind_test"]["n_records"],
        "excluded_counts": manifest["excluded_counts"],
        "total_output_bytes": manifest["resource_accounting"]["total_output_bytes"],
        "manifest": manifest["_written_manifest_path"],
        "gate_failures": manifest["gate_failures"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if manifest["gate_v3_g0_data_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
