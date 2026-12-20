#!/usr/bin/env python3
"""V5-1 (Issue #17): Post-hoc v4_blind A-vs-H 5-UUID audit prep & 000565_0 atom-mapping diagnostics.

Strictly torch-free diagnostic CLI (runnable inside ``xtbflow-qc`` and ``xtbflow``) with two
subcommands that NEVER mutate any archived ``/data/lhshen/rxnrlvr/v4/`` or ``docs/evidence/v4_*``
artifact:

1. ``build-queue``:
   - Reads the immutable V4 blind-audit artifacts (top-64 queue, opaque membership, frozen top-40
     verdicts, decoded summary, and per-token ``v4_1_anon_export`` candidate JSONs).
   - Identifies all unaudited discordant parent clusters between ``--baseline-arm``
     (default ``A_kekule_zs``) and ``--compare-arm`` (default ``H_NFT_D1``), verifying the 5
     exact V4 discordant UUIDs by default.
   - Resolves each cluster representative's full geometry/state from either the top-64 queue
     (2 UUIDs) or ``v4_1_anon_export`` (3 UUIDs outside top-64), recomputes the v4 ``joint=``
     ``canonical_channel_key`` from ``(Z, adj_r, b_p_discovered)`` for audit-time hash parity,
     and emits:
       * a strictly blinded ``blind-quantum-audit-queue/v1`` JSON (+ ``.sha256`` sidecar) ready
         for ``scripts/v3_2_blind_dft_audit.py --track gpu4pyscf --no-priority-order ...``, and
       * a separate ``v5_1_issue17_queue_manifest.json`` (+ ``.sha256`` sidecar) recording parent,
         source, credited arms, queue rank, and archived-vs-joint channel keys for post-hoc analysis.

2. ``analyze``:
   - Verifies the SHA-256 sidecar of the supplemental 5-UUID verdicts JSON (fail-closed by default).
   - Leaves ``v4_2_decoded_v4blind_gpu4pyscf.json`` strictly untouched and writes a standalone
     post-hoc diagnostic JSON (+ optional compact ``--evidence-out`` stripping raw coordinates):
       (a) Per-UUID Track A DFT verdicts & complete scientific failure-bucket ledger.
       (b) Frozen top-40 vs post-hoc supplemental (40 + 5) paired comparison of ``A_kekule_zs``
           vs ``H_NFT_D1`` (overall and ``<= 40 kcal/mol``, exact two-sided McNemar p-value,
           parent-paired bootstrap 95% CI, per-parent flip table, with shared-UUID crediting).
       (c) Recomputed v4 ``joint=`` ``canonical_channel_key`` alongside archived ``chan_*`` keys.
       (d) ``rdb7_rad_p_000565_0`` deep atom-mapping, Kabsch RMSD, conformer reference-energy,
           ``<S^2>``, and rerouted-G vs strict-H diagnostic audit (0 new DFT calls).
       (e) Quantitative coverage-bias vs method-complementarity verdict + prefix/coverage summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rxnrlvr.thread_env import pin_single_thread_blas

pin_single_thread_blas()

import argparse
import hashlib
import json
import math
import re
import socket
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    HARTREE_TO_KCAL_MOL,
    Z_TO_SYMBOL,
    canonical_channel_key,
    canonical_graph_key,
    covalent_adjacency,
    kabsch_rmsd,
)
from rxnrlvr.io_utils import (
    assert_no_blind_key_fields,
    assert_not_mapping_key_path,
    atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_file,
)
from rxnrlvr.rlvr.metrics import (
    exact_mcnemar_pvalue,
    paired_parent_bootstrap,
    paired_wilcoxon_pvalue,
    wilson_ci,
)

# ---------------------------------------------------------------------------
# Constants, schemas, and blinding guards (aligned with v3_2_blind_dft_audit)
# ---------------------------------------------------------------------------

BLIND_QUEUE_SCHEMA = "blind-quantum-audit-queue/v1"
MANIFEST_SCHEMA = "rxnrlvr-v5-1-issue17-queue-manifest/v1"
DIAG_SCHEMA = "rxnrlvr-v5-1-issue17-posthoc-diag/v1"
COMPACT_EVIDENCE_SCHEMA = "rxnrlvr-v5-1-issue17-posthoc-diag-compact/v1"

DEFAULT_BASELINE_ARM = "A_kekule_zs"
DEFAULT_COMPARE_ARM = "H_NFT_D1"
DEFAULT_FOCUS_PARENT = "rdb7_rad_p_000565_0"
DEFAULT_LOW_BARRIER_KCAL = 40.0

DEFAULT_TARGET_UUIDS: tuple[str, ...] = (
    "d606eeb4385d2b481c8781840463da52",  # rdb7_rad_p_000582_0 (A, in queue rank 49)
    "c5f120400179f29098ed69ac618d9fd0",  # rdb7_rad_p_000582_0 (A/B/G, outside top-64)
    "2ee36ce40f91068789252e6fac7619ef",  # rdb7_rad_p_000838_0 (A, outside top-64)
    "91b4e7299a4ec714f7dbb86486c9b6f2",  # rdb7_rad_p_000838_0 (A/B/G/H, outside top-64)
    "119ab284874b060c9eee82f2830733ee",  # rdb7_rad_p_000530_0 (D1/H, in queue rank 41)
)

DEFAULT_FOCUS_PARENT_TARGET_UUIDS: tuple[str, ...] = (
    "bae00f519a270f1a345bf059a6804fb4",  # H / H_spin strict PASS (22.78 kcal/mol)
    "2fbb0fd0dab179cc165d572cd035bdd9",  # all 6 ML arms strict PASS (26.62 kcal/mol)
    "8b24ac4807db9155efd5a969567fff48",  # A / B / D1 strict PASS (26.60 kcal/mol)
    "6232e8141eefdf283d993af6834c7e78",  # G_NFT rerouted_certified (22.78 kcal/mol)
)

# Mirrors scripts/v3_2_blind_dft_audit.py strict anti-leak validation rules
AUDIT_FORBIDDEN_TOP_KEYS: frozenset[str] = frozenset(
    {
        "uuid_to_members",
        "observed_arms",
        "arm_raw_counts",
        "arm_unique_cluster_counts",
        "anon_queue_sha256",
        "mapping_key_path",
        "mapping_key_sha256",
        "sealed",
    }
)
AUDIT_FORBIDDEN_CAND_KEYS: frozenset[str] = frozenset(
    {
        "arm",
        "arms",
        "members",
        "uuid_to_members",
        "checkpoint",
        "checkpoint_path",
        "checkpoint_sha256",
    }
)
AUDIT_FORBIDDEN_CAND_KEY_RE = re.compile(
    r"(?:^|_)(?:arm|arms|ckpt|checkpoint|checkpoints|method|model|policy|provenance|seed|members|mapping)(?:$|_)"
)
AUDIT_FORBIDDEN_CAND_SUBSTRINGS: tuple[str, ...] = (
    "source_",
    "discovered_by",
    "k_index",
    "k_idx",
    "sample_idx",
    "parent_rank",
    "uuid_to_members",
)

# Exact allowlist of physics-only candidate fields emitted into the blinded audit queue
BLIND_QUEUE_ALLOWED_CAND_FIELDS: tuple[str, ...] = (
    "candidate_uuid",
    "reactant_id",
    "atomic_numbers",
    "n_atoms",
    "charge",
    "uhf",
    "multiplicity",
    "r_coords_ang",
    "ts_coords_ang",
    "p_coords_ang",
    "b_r",
    "b_p_discovered",
    "delta_b_discovered",
    "canonical_channel_key",
    "channel_display",
    "v1_mw_unit",
    "v1_cart_unit",
    "mode_metric",
    "gfn2_barrier_fwd_kcal",
    "gfn2_barrier_rev_kcal",
    "gfn2_energy_eh",
    "gfn2_nu1_cm1",
    "gfn2_nu2_cm1",
    "gfn2_grad_rms_eh_bohr",
    "gfn2_grad_max_eh_bohr",
    "gfn2_spin_contamination",
    "stationary_ok",
    "queue_priority_rank",
)

SCIENTIFIC_LEDGER_BUCKETS: tuple[str, ...] = (
    "clash",
    "scf_fail",
    "non_index1",
    "index1_both_R",
    "index1_no_R",
    "verified_one_R",
    "budget_exhausted",
    "curvature_unconfirmed",
    "rerouted_certified",
)

# Bulky raw geometry/matrix keys stripped when writing compact docs/evidence JSON
COMPACT_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "ts_coords_ang",
        "r_coords_dft_ang",
        "p_coords_dft_ang",
        "r_coords_ang",
        "p_coords_ang",
        "ts_v1_mw_unit",
        "v1_mw_unit",
        "v1_cart_unit",
        "b_r",
        "b_p_discovered",
        "delta_b_discovered",
    }
)


# ---------------------------------------------------------------------------
# Basic I/O, hashing, and validation helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _derive_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def read_sha256_sidecar(sidecar: Path) -> str:
    if not sidecar.is_file():
        raise FileNotFoundError(f"SHA-256 sidecar file not found: {sidecar}")
    text = sidecar.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty SHA-256 sidecar file: {sidecar}")
    token = text.split()[0].strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError(f"Malformed SHA-256 digest {token!r} in sidecar {sidecar}")
    return token


def verify_verdicts_sha256_lock(
    verdicts_json: Path,
    *,
    expected_sha256_spec: str | None = None,
    allow_missing_sha256: bool = False,
) -> dict[str, Any]:
    """Fail-closed SHA-256 lock verification for supplemental verdicts JSON."""
    if not verdicts_json.is_file():
        raise FileNotFoundError(f"Supplemental verdicts JSON not found: {verdicts_json}")
    actual = sha256_file(verdicts_json)

    expected: str | None = None
    source = ""
    if expected_sha256_spec is not None and str(expected_sha256_spec).strip():
        raw = str(expected_sha256_spec).strip()
        if re.fullmatch(r"[0-9a-fA-F]{64}", raw):
            expected = raw.lower()
            source = "literal_hex"
        else:
            sidecar_p = Path(raw)
            expected = read_sha256_sidecar(sidecar_p)
            source = f"sidecar:{sidecar_p}"
    else:
        default_sidecar = Path(f"{verdicts_json}.sha256")
        if default_sidecar.is_file():
            expected = read_sha256_sidecar(default_sidecar)
            source = f"sidecar:{default_sidecar}"
        elif allow_missing_sha256:
            return {
                "verdicts_json": str(verdicts_json),
                "sha256_actual": actual,
                "sha256_expected": None,
                "sha256_source": "unverified_explicit_allow_missing",
                "sha256_verified": False,
            }
        else:
            raise FileNotFoundError(
                f"SHA-256 sidecar missing for {verdicts_json} (expected {default_sidecar}). "
                "Pass --new-verdicts-sha256 <hex-or-path> or --allow-missing-sha256 explicitly."
            )

    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {verdicts_json}: actual={actual} != expected={expected} ({source})"
        )
    return {
        "verdicts_json": str(verdicts_json),
        "sha256_actual": actual,
        "sha256_expected": expected,
        "sha256_source": source,
        "sha256_verified": True,
    }


def _is_forbidden_audit_cand_key(key: str) -> bool:
    low = str(key).lower()
    if low in AUDIT_FORBIDDEN_CAND_KEYS:
        return True
    if AUDIT_FORBIDDEN_CAND_KEY_RE.search(low) is not None:
        return True
    return any(sub in low for sub in AUDIT_FORBIDDEN_CAND_SUBSTRINGS)


def validate_blind_queue_payload(payload: dict[str, Any], *, out_path: Path | None = None) -> None:
    """Fail-closed validation guaranteeing 100% compatibility with ``v3_2_blind_dft_audit.py``."""
    if out_path is not None:
        assert_not_mapping_key_path(out_path, context="v5_1_issue17_posthoc_diag")
    if payload.get("schema") != BLIND_QUEUE_SCHEMA:
        raise ValueError(
            f"Queue schema must be {BLIND_QUEUE_SCHEMA!r}, got {payload.get('schema')!r}"
        )
    bad_top = sorted(AUDIT_FORBIDDEN_TOP_KEYS.intersection(payload.keys()))
    if bad_top:
        raise ValueError(f"Queue contains forbidden top-level keys: {bad_top}")
    assert_no_blind_key_fields(payload, context="v5_1_issue17_blind_queue")

    cands = payload.get("candidates")
    if not isinstance(cands, list):
        raise ValueError("Queue payload missing 'candidates' list")
    seen: set[str] = set()
    for idx, c in enumerate(cands):
        if not isinstance(c, dict):
            raise ValueError(f"Queue candidate[{idx}] must be a dict")
        bad_c = sorted(str(k) for k in c.keys() if _is_forbidden_audit_cand_key(str(k)))
        if bad_c:
            raise ValueError(f"Queue candidate[{idx}] contains forbidden keys: {bad_c}")
        u = c.get("candidate_uuid")
        if not isinstance(u, str) or not u.strip():
            raise ValueError(f"Queue candidate[{idx}] missing non-empty 'candidate_uuid'")
        if u in seen:
            raise ValueError(f"Duplicate candidate_uuid {u!r} in queue")
        seen.add(u)
        charge = c.get("charge")
        uhf = c.get("uhf")
        if not isinstance(charge, (int, float)) or isinstance(charge, bool) or not math.isfinite(float(charge)):
            raise ValueError(f"Candidate {u} missing explicit finite numeric 'charge'")
        if not isinstance(uhf, int) or isinstance(uhf, bool) or uhf < 0:
            raise ValueError(f"Candidate {u} missing explicit non-negative integer 'uhf'")
        for req in ("atomic_numbers", "r_coords_ang", "ts_coords_ang"):
            if c.get(req) is None:
                raise ValueError(f"Candidate {u} missing required field {req!r}")


# ---------------------------------------------------------------------------
# Chemistry, atom-mapping, joint-key, and failure-ledger helpers
# ---------------------------------------------------------------------------


def _bmat_to_binary_adj(b_mat: Any, n_atoms: int) -> np.ndarray | None:
    if b_mat is None:
        return None
    arr = np.asarray(b_mat, dtype=np.float64)
    if arr.shape != (n_atoms, n_atoms) or not bool(np.all(np.isfinite(arr))):
        return None
    adj = (0.5 * (arr + arr.T) > 0.5).astype(np.int8)
    np.fill_diagonal(adj, 0)
    return adj


def recompute_joint_channel_from_candidate(cand: dict[str, Any]) -> tuple[str | None, str | None, str]:
    """Recompute v4 ``joint=`` ``canonical_channel_key`` from candidate R coords & discovered P."""
    z = np.asarray(cand["atomic_numbers"], dtype=np.int32)
    n = int(len(z))
    q = float(cand["charge"])
    uhf = int(cand["uhf"])
    r_arr = np.asarray(cand["r_coords_ang"], dtype=np.float64).reshape(n, 3)
    adj_r = covalent_adjacency(z, r_arr)

    adj_p = _bmat_to_binary_adj(cand.get("b_p_discovered"), n)
    source = "b_p_discovered"
    if adj_p is None and cand.get("p_coords_ang") is not None:
        p_arr = np.asarray(cand["p_coords_ang"], dtype=np.float64)
        if p_arr.shape == (n, 3) and bool(np.all(np.isfinite(p_arr))):
            adj_p = covalent_adjacency(z, p_arr)
            source = "p_coords_ang"
    if adj_p is None:
        return None, None, "missing"
    ckey, cdisp = canonical_channel_key(z, adj_r, adj_p, charge=q, uhf=uhf)
    return ckey, cdisp, source


def recompute_joint_channel_from_verdict(verdict: dict[str, Any]) -> dict[str, Any]:
    """Recompute v4 ``joint=`` ``canonical_channel_key`` from raw DFT R/P coordinates if available."""
    z_raw = verdict.get("atomic_numbers")
    r_raw = verdict.get("r_coords_dft_ang")
    p_raw = verdict.get("p_coords_dft_ang")
    q_raw = verdict.get("charge")
    u_raw = verdict.get("uhf")
    conn = str(
        verdict.get("bidirectional_endpoint_connectivity_label", verdict.get("irc_label", ""))
    )

    out: dict[str, Any] = {
        "archived_dft_channel_key": verdict.get("dft_channel_key"),
        "archived_dft_channel_display": verdict.get("dft_channel_display"),
        "recomputed_joint_channel_key": None,
        "recomputed_joint_channel_display": None,
        "recomputed_r_graph_key": None,
        "recomputed_p_graph_key": None,
        "recomputed_from_raw_coords": False,
        "atom_mapped_edits": None,
    }
    if (
        z_raw is None
        or r_raw is None
        or p_raw is None
        or q_raw is None
        or u_raw is None
        or conn != "one_R"
    ):
        return out

    z = np.asarray(z_raw, dtype=np.int32)
    n = int(len(z))
    r_arr = np.asarray(r_raw, dtype=np.float64)
    p_arr = np.asarray(p_raw, dtype=np.float64)
    if r_arr.shape != (n, 3) or p_arr.shape != (n, 3):
        return out
    if (not bool(np.all(np.isfinite(r_arr)))) or (not bool(np.all(np.isfinite(p_arr)))):
        return out

    q = float(q_raw)
    uhf = int(u_raw)
    adj_r = covalent_adjacency(z, r_arr)
    adj_p = covalent_adjacency(z, p_arr)
    r_gkey, _ = canonical_graph_key(z, adj_r, charge=q, uhf=uhf)
    p_gkey, _ = canonical_graph_key(z, adj_p, charge=q, uhf=uhf)
    ckey, cdisp = canonical_channel_key(z, adj_r, adj_p, charge=q, uhf=uhf)

    ts_raw = verdict.get("ts_coords_ang")
    ts_arr = None
    if ts_raw is not None:
        cand_ts = np.asarray(ts_raw, dtype=np.float64)
        if cand_ts.shape == (n, 3) and bool(np.all(np.isfinite(cand_ts))):
            ts_arr = cand_ts

    out.update(
        {
            "recomputed_joint_channel_key": ckey,
            "recomputed_joint_channel_display": cdisp,
            "recomputed_r_graph_key": r_gkey,
            "recomputed_p_graph_key": p_gkey,
            "recomputed_from_raw_coords": True,
            "atom_mapped_edits": extract_atom_mapped_bond_edits(
                z, adj_r, adj_p, r_coords_ang=r_arr, ts_coords_ang=ts_arr, p_coords_ang=p_arr
            ),
        }
    )
    return out


def extract_atom_mapped_bond_edits(
    z: np.ndarray,
    adj_r: np.ndarray,
    adj_p: np.ndarray,
    *,
    r_coords_ang: np.ndarray | None = None,
    ts_coords_ang: np.ndarray | None = None,
    p_coords_ang: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return explicit atom-indexed bond breaks and formations with site degrees and distances."""
    z_arr = np.asarray(z, dtype=np.int32).ravel()
    ar = np.asarray(adj_r, dtype=bool).copy()
    ap = np.asarray(adj_p, dtype=bool).copy()
    ar = ar | ar.T
    ap = ap | ap.T
    np.fill_diagonal(ar, False)
    np.fill_diagonal(ap, False)
    n = int(len(z_arr))
    deg_r = [int(np.sum(ar[i])) for i in range(n)]
    deg_p = [int(np.sum(ap[i])) for i in range(n)]

    def _pair_dist(coords: np.ndarray | None, i: int, j: int) -> float | None:
        if coords is None:
            return None
        d = float(np.linalg.norm(coords[i] - coords[j]))
        return round(d, 4) if math.isfinite(d) else None

    broken: list[dict[str, Any]] = []
    formed: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if ar[i, j] == ap[i, j]:
                continue
            sym_i = Z_TO_SYMBOL.get(int(z_arr[i]), f"Z{int(z_arr[i])}")
            sym_j = Z_TO_SYMBOL.get(int(z_arr[j]), f"Z{int(z_arr[j])}")
            entry = {
                "atoms": [int(i), int(j)],
                "atomic_numbers": [int(z_arr[i]), int(z_arr[j])],
                "elements": [sym_i, sym_j],
                "involves_h": bool(int(z_arr[i]) == 1 or int(z_arr[j]) == 1),
                "reactant_degrees": [deg_r[i], deg_r[j]],
                "product_degrees": [deg_p[i], deg_p[j]],
                "dist_r_ang": _pair_dist(r_coords_ang, i, j),
                "dist_ts_ang": _pair_dist(ts_coords_ang, i, j),
                "dist_p_ang": _pair_dist(p_coords_ang, i, j),
            }
            if ar[i, j] and (not ap[i, j]):
                broken.append(entry)
            else:
                formed.append(entry)

    return {
        "n_broken": len(broken),
        "n_formed": len(formed),
        "broken_bonds": broken,
        "formed_bonds": formed,
        "reactant_degree_vector": deg_r,
        "product_degree_vector": deg_p,
        "atom_symbols": [Z_TO_SYMBOL.get(int(zi), f"Z{int(zi)}") for zi in z_arr.tolist()],
    }


def is_strict_pass_verdict(verdict: dict[str, Any] | None) -> bool:
    if not isinstance(verdict, dict):
        return False
    return bool(
        verdict.get("passed_full_certification") is True
        and not bool(verdict.get("budget_exhausted", False))
        and not bool(verdict.get("curvature_unconfirmed", False))
    )


def classify_verdict_scientific_bucket(verdict: dict[str, Any]) -> str:
    """Map a single DFT audit verdict into its primary scientific accounting bucket."""
    reason = str(verdict.get("failure_reason") or "").strip()
    conn = str(
        verdict.get("bidirectional_endpoint_connectivity_label", verdict.get("irc_label", ""))
    ).strip()

    if bool(verdict.get("budget_exhausted")) or reason in ("budget_exhausted", "gpu_hours_exhausted"):
        return "budget_exhausted"
    if bool(verdict.get("curvature_unconfirmed")) or reason == "curvature_unconfirmed":
        return "curvature_unconfirmed"
    if is_strict_pass_verdict(verdict):
        return "verified_one_R"
    if bool(verdict.get("rerouted_certified")):
        return "rerouted_certified"
    if reason == "clash":
        return "clash"
    if reason == "scf_fail":
        return "scf_fail"
    if reason in ("non_index1", "ts_nu1_above_tol", "ts_nu2_not_positive"):
        return "non_index1"
    if reason == "index1_both_R" or conn == "both_R":
        return "index1_both_R"
    if reason == "index1_no_R" or conn == "no_R":
        return "index1_no_R"
    if reason:
        return reason
    return "failed_unknown"


def build_failure_bucket_ledger(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Build complete failure-bucket ledger covering all canonical & granular audit buckets."""
    canonical: dict[str, int] = {k: 0 for k in SCIENTIFIC_LEDGER_BUCKETS}
    extended: Counter[str] = Counter()
    raw_reasons: Counter[str] = Counter()

    for v in verdicts:
        bucket = classify_verdict_scientific_bucket(v)
        if bucket in canonical:
            canonical[bucket] += 1
        else:
            extended[bucket] += 1

        if is_strict_pass_verdict(v):
            raw_reasons["passed"] += 1
        else:
            raw_reasons[str(v.get("failure_reason") or bucket)] += 1

    return {
        "n_verdicts": len(verdicts),
        "canonical_buckets": canonical,
        "other_failure_buckets": dict(sorted(extended.items())),
        "raw_failure_reason_counts": dict(sorted(raw_reasons.items())),
        "n_verified_one_R": canonical["verified_one_R"],
        "n_rerouted_certified": canonical["rerouted_certified"],
        "n_curvature_unconfirmed": canonical["curvature_unconfirmed"],
        "n_budget_exhausted": canonical["budget_exhausted"],
    }


def _strip_bulky_coords(obj: Any) -> Any:
    """Recursively strip bulky raw coordinate/matrix arrays for compact docs/evidence output."""
    if isinstance(obj, dict):
        return {
            str(k): _strip_bulky_coords(v)
            for k, v in obj.items()
            if str(k) not in COMPACT_STRIP_KEYS
        }
    if isinstance(obj, list):
        return [_strip_bulky_coords(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Shared membership / index loading helpers
# ---------------------------------------------------------------------------


def _build_membership_indices(
    membership_doc: dict[str, Any],
    decoded_doc: dict[str, Any],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, list[dict[str, Any]]],
    dict[tuple[str, str], list[str]],
]:
    """Build deterministic maps from opaque membership + decoded ``token_to_arm``."""
    token_to_arm_raw = decoded_doc.get("token_to_arm")
    if not isinstance(token_to_arm_raw, dict) or not token_to_arm_raw:
        raise ValueError(
            "v4_decoded_json missing non-empty 'token_to_arm' mapping. "
            "Use the full decode JSON (not the compact archive)."
        )
    token_to_arm = {str(tok): str(arm) for tok, arm in token_to_arm_raw.items()}
    arm_to_token = {arm: tok for tok, arm in token_to_arm.items()}

    token_to_members = membership_doc.get("token_to_members")
    if not isinstance(token_to_members, dict):
        raise ValueError("v4_membership_json missing 'token_to_members' dict")

    uuid_to_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_parent_uuids: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen_arm_parent_uuid: dict[tuple[str, str], set[str]] = defaultdict(set)

    for tok, mems in token_to_members.items():
        tok_s = str(tok)
        if tok_s not in token_to_arm:
            raise ValueError(f"Opaque token {tok_s!r} in membership JSON missing from decoded token_to_arm")
        arm = token_to_arm[tok_s]
        for m in mems:
            u = str(m["candidate_uuid"])
            rid = str(m["reactant_id"])
            rec = dict(m)
            rec["token"] = tok_s
            rec["arm"] = arm
            uuid_to_members[u].append(rec)
            key_ap = (arm, rid)
            if u not in seen_arm_parent_uuid[key_ap]:
                seen_arm_parent_uuid[key_ap].add(u)
                arm_parent_uuids[key_ap].append(u)

    return token_to_arm, arm_to_token, dict(uuid_to_members), dict(arm_parent_uuids)


def _select_representative_member(members: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the canonical cluster representative member deterministically."""
    reps = [m for m in members if bool(m.get("is_representative"))]
    pool = reps if reps else list(members)

    def _sort_key(m: dict[str, Any]) -> tuple[float, float, float, str, str]:
        rmsd = _finite_float_or_none(m.get("rmsd_to_rep_ang"))
        grms = _finite_float_or_none(m.get("gfn2_grad_rms_eh_bohr"))
        bar = _finite_float_or_none(m.get("gfn2_barrier_fwd_kcal"))
        return (
            rmsd if rmsd is not None else float("inf"),
            grms if grms is not None else float("inf"),
            bar if bar is not None else float("inf"),
            str(m.get("source_candidate_uuid") or ""),
            str(m.get("token") or ""),
        )

    pool.sort(key=_sort_key)
    return pool[0]


# ---------------------------------------------------------------------------
# Subcommand 1: build-queue
# ---------------------------------------------------------------------------


def discover_unaudited_discordant_targets(
    *,
    parent_ids: list[str],
    baseline_arm: str,
    compare_arm: str,
    arm_parent_uuids: dict[tuple[str, str], list[str]],
    verdicts_by_uuid: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify discordant parents between two arms and all unaudited UUIDs on the non-hitting arm."""
    discordant_parents: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    seen_target_uuids: set[str] = set()

    for rid in parent_ids:
        uuids_base = arm_parent_uuids.get((baseline_arm, rid), [])
        uuids_cmp = arm_parent_uuids.get((compare_arm, rid), [])
        hit_base = any(is_strict_pass_verdict(verdicts_by_uuid.get(u)) for u in uuids_base)
        hit_cmp = any(is_strict_pass_verdict(verdicts_by_uuid.get(u)) for u in uuids_cmp)
        if hit_base == hit_cmp:
            continue

        hit_arm = baseline_arm if hit_base else compare_arm
        other_arm = compare_arm if hit_base else baseline_arm
        other_uuids = uuids_cmp if hit_base else uuids_base
        other_audited = [u for u in other_uuids if u in verdicts_by_uuid]
        other_unaudited = [u for u in other_uuids if u not in verdicts_by_uuid]

        discordant_parents.append(
            {
                "reactant_id": rid,
                "hit_arm": hit_arm,
                "other_arm": other_arm,
                "other_audited_uuids": other_audited,
                "other_unaudited_uuids": other_unaudited,
                "other_audited": len(other_audited),
                "other_unaudited": len(other_unaudited),
            }
        )
        for u in other_unaudited:
            if u not in seen_target_uuids:
                seen_target_uuids.add(u)
                targets.append(
                    {
                        "candidate_uuid": u,
                        "reactant_id": rid,
                        "hit_arm_in_frozen_top40": hit_arm,
                        "target_arm": other_arm,
                    }
                )

    return discordant_parents, targets


def build_issue17_queue(
    *,
    v4_queue_json: Path,
    v4_membership_json: Path,
    v4_verdicts_json: Path,
    v4_decoded_json: Path,
    v4_anon_dir: Path,
    out_dir: Path,
    baseline_arm: str = DEFAULT_BASELINE_ARM,
    compare_arm: str = DEFAULT_COMPARE_ARM,
    target_uuids: list[str] | None = None,
    expected_uuids: tuple[str, ...] | list[str] | None = DEFAULT_TARGET_UUIDS,
    allow_already_audited: bool = False,
) -> dict[str, Any]:
    """Extract the unaudited discordant representatives into a blinded queue + separate manifest."""
    queue_doc = _load_json(v4_queue_json)
    membership_doc = _load_json(v4_membership_json)
    verdicts_doc = _load_json(v4_verdicts_json)
    decoded_doc = _load_json(v4_decoded_json)

    _token_to_arm, _arm_to_token, uuid_to_members, arm_parent_uuids = _build_membership_indices(
        membership_doc, decoded_doc
    )

    parent_universe = decoded_doc.get("parent_universe", {})
    parent_ids = [str(p) for p in parent_universe.get("reactant_ids", [])]
    if not parent_ids:
        parent_ids = sorted(
            {str(r["reactant_id"]) for r in decoded_doc.get("per_parent_breakdown", [])}
        )
    if not parent_ids:
        raise ValueError("Unable to resolve parent_ids from v4_decoded_json")

    verdicts_by_uuid = {
        str(v["candidate_uuid"]): v for v in verdicts_doc.get("verdicts", [])
    }
    queue_by_uuid: dict[str, tuple[int, dict[str, Any]]] = {
        str(c["candidate_uuid"]): (idx, c)
        for idx, c in enumerate(queue_doc.get("candidates", []))
    }

    discordant_parents, auto_targets = discover_unaudited_discordant_targets(
        parent_ids=parent_ids,
        baseline_arm=baseline_arm,
        compare_arm=compare_arm,
        arm_parent_uuids=arm_parent_uuids,
        verdicts_by_uuid=verdicts_by_uuid,
    )
    auto_by_uuid = {t["candidate_uuid"]: t for t in auto_targets}

    if target_uuids is not None:
        selected_targets: list[dict[str, Any]] = []
        for raw_u in target_uuids:
            u = str(raw_u).strip()
            if not u:
                continue
            if u not in uuid_to_members:
                raise ValueError(f"Requested target UUID {u!r} not found in {v4_membership_json}")
            if (u in verdicts_by_uuid) and (not allow_already_audited):
                raise ValueError(
                    f"Requested target UUID {u!r} is already audited in {v4_verdicts_json} "
                    "(pass --allow-already-audited to override)."
                )
            if u in auto_by_uuid:
                selected_targets.append(auto_by_uuid[u])
            else:
                mems = uuid_to_members[u]
                selected_targets.append(
                    {
                        "candidate_uuid": u,
                        "reactant_id": str(mems[0]["reactant_id"]),
                        "hit_arm_in_frozen_top40": None,
                        "target_arm": None,
                    }
                )
    else:
        selected_targets = list(auto_targets)
        if expected_uuids is not None:
            got_set = {t["candidate_uuid"] for t in selected_targets}
            exp_set = {str(u) for u in expected_uuids}
            if got_set != exp_set:
                raise ValueError(
                    f"Discovered unaudited discordant UUIDs {sorted(got_set)} do not match "
                    f"expected {sorted(exp_set)} (missing={sorted(exp_set - got_set)}, "
                    f"unexpected={sorted(got_set - exp_set)})."
                )

    # Lazy cache of per-token anon export files (opened only when resolving UUIDs outside top-64)
    token_files_meta = membership_doc.get("token_files", {})
    anon_export_cache: dict[str, dict[str, dict[str, Any]]] = {}
    anon_export_sha: dict[str, str] = {}

    def _lookup_anon_export_candidate(token: str, src_uuid: str) -> tuple[dict[str, Any], Path, str]:
        if token not in token_files_meta:
            raise KeyError(f"Token {token!r} missing from membership token_files")
        anon_fname = str(token_files_meta[token]["anon_file"])
        anon_path = v4_anon_dir / anon_fname
        if token not in anon_export_cache:
            if not anon_path.is_file():
                raise FileNotFoundError(
                    f"Anon export file required for outside-top64 candidate not found: {anon_path}"
                )
            anon_export_sha[token] = sha256_file(anon_path)
            doc = _load_json(anon_path)
            anon_export_cache[token] = {
                str(c["candidate_uuid"]): c for c in doc.get("candidates", [])
            }
        cand_map = anon_export_cache[token]
        if src_uuid not in cand_map:
            raise KeyError(
                f"source_candidate_uuid {src_uuid!r} not found in {anon_path}"
            )
        return cand_map[src_uuid], anon_path, anon_export_sha[token]

    # Deterministic physics-only ordering (reactant_id, gfn2_barrier, candidate_uuid)
    enriched: list[tuple[tuple[str, float, str], dict[str, Any], dict[str, Any]]] = []
    for tgt in selected_targets:
        dedup_uuid = tgt["candidate_uuid"]
        mems = uuid_to_members[dedup_uuid]
        rep_mem = _select_representative_member(mems)
        credited_arms = sorted({str(m["arm"]) for m in mems})

        if dedup_uuid in queue_by_uuid:
            q_rank, raw_cand = queue_by_uuid[dedup_uuid]
            source_kind = "v4_top64_queue"
            source_file = str(v4_queue_json)
            source_sha = sha256_file(v4_queue_json)
            in_v4_queue = True
        else:
            q_rank = None
            raw_cand, anon_p, anon_sha = _lookup_anon_export_candidate(
                str(rep_mem["token"]), str(rep_mem["source_candidate_uuid"])
            )
            source_kind = "v4_anon_export"
            source_file = str(anon_p)
            source_sha = anon_sha
            in_v4_queue = False

        # Recompute v4 joint= canonical_channel_key from (Z, adj_r, b_p_discovered) so
        # v3_2_blind_dft_audit compares joint= against joint= cleanly.
        archived_chan_key = str(raw_cand.get("canonical_channel_key") or rep_mem.get("canonical_channel_key") or "")
        archived_chan_disp = raw_cand.get("channel_display")
        joint_ckey, joint_cdisp, joint_src = recompute_joint_channel_from_candidate(raw_cand)

        z_list = [int(v) for v in raw_cand["atomic_numbers"]]
        charge_val = float(raw_cand["charge"])
        uhf_val = int(raw_cand["uhf"])

        # Construct strictly allowlisted, zero-leakage blinded queue candidate
        blind_cand: dict[str, Any] = {}
        for field in BLIND_QUEUE_ALLOWED_CAND_FIELDS:
            if field in raw_cand and raw_cand[field] is not None:
                blind_cand[field] = raw_cand[field]

        blind_cand["candidate_uuid"] = dedup_uuid
        blind_cand["reactant_id"] = str(raw_cand["reactant_id"])
        blind_cand["atomic_numbers"] = z_list
        blind_cand["n_atoms"] = len(z_list)
        blind_cand["charge"] = charge_val
        blind_cand["uhf"] = uhf_val
        blind_cand["multiplicity"] = uhf_val + 1
        blind_cand["stationary_ok"] = bool(
            raw_cand.get("stationary_ok", rep_mem.get("stationary_ok", False))
        )
        if joint_ckey is not None:
            blind_cand["canonical_channel_key"] = joint_ckey
            blind_cand["channel_display"] = joint_cdisp
        elif archived_chan_key:
            blind_cand["canonical_channel_key"] = archived_chan_key

        manifest_entry = {
            "candidate_uuid": dedup_uuid,
            "reactant_id": str(raw_cand["reactant_id"]),
            "hit_arm_in_frozen_top40": tgt.get("hit_arm_in_frozen_top40"),
            "target_arm": tgt.get("target_arm"),
            "credited_arms": credited_arms,
            "n_atoms": len(z_list),
            "charge": charge_val,
            "uhf": uhf_val,
            "in_v4_top64_queue": in_v4_queue,
            "v4_queue_priority_rank": q_rank,
            "source_resolution": source_kind,
            "source_file": source_file,
            "source_sha256": source_sha,
            "rep_arm": str(rep_mem["arm"]),
            "rep_token": str(rep_mem["token"]),
            "rep_source_candidate_uuid": str(rep_mem.get("source_candidate_uuid") or ""),
            "archived_v4_channel_key": archived_chan_key or None,
            "archived_v4_channel_display": archived_chan_disp,
            "recomputed_joint_channel_key": joint_ckey,
            "recomputed_joint_channel_display": joint_cdisp,
            "recomputed_joint_source": joint_src,
            "gfn2_barrier_fwd_kcal": _finite_float_or_none(raw_cand.get("gfn2_barrier_fwd_kcal")),
            "gfn2_grad_rms_eh_bohr": _finite_float_or_none(raw_cand.get("gfn2_grad_rms_eh_bohr")),
            "stationary_ok": bool(blind_cand["stationary_ok"]),
            "memberships": [
                {
                    "arm": str(m["arm"]),
                    "token": str(m["token"]),
                    "source_candidate_uuid": str(m.get("source_candidate_uuid") or ""),
                    "is_representative": bool(m.get("is_representative", False)),
                    "rmsd_to_rep_ang": _finite_float_or_none(m.get("rmsd_to_rep_ang")),
                    "gfn2_barrier_fwd_kcal": _finite_float_or_none(m.get("gfn2_barrier_fwd_kcal")),
                    "gfn2_grad_rms_eh_bohr": _finite_float_or_none(m.get("gfn2_grad_rms_eh_bohr")),
                }
                for m in sorted(mems, key=lambda x: (str(x["arm"]), str(x.get("source_candidate_uuid") or "")))
            ],
        }

        bar_sort = _finite_float_or_none(blind_cand.get("gfn2_barrier_fwd_kcal"))
        sort_key = (
            str(blind_cand["reactant_id"]),
            bar_sort if bar_sort is not None else float("inf"),
            dedup_uuid,
        )
        enriched.append((sort_key, blind_cand, manifest_entry))

    enriched.sort(key=lambda item: item[0])

    blind_candidates: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    for idx, (_sk, bc, me) in enumerate(enriched):
        bc["queue_priority_rank"] = idx
        me["supplemental_queue_rank"] = idx
        blind_candidates.append(bc)
        manifest_entries.append(me)

    blind_queue_payload: dict[str, Any] = {
        "schema": BLIND_QUEUE_SCHEMA,
        "engine_agnostic": True,
        "split": "v4_blind_v5_1_supplemental",
        "units": {
            "coords": "angstrom",
            "energy": "hartree",
            "gradient": "hartree_per_bohr",
            "barrier": "kcal_per_mol",
            "frequency": "cm^-1",
        },
        "channel_key_format": "v4_joint_aut_gr",
        "n_candidates": len(blind_candidates),
        "n_reactants": len({str(c["reactant_id"]) for c in blind_candidates}),
        "candidates": blind_candidates,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    queue_out_path = out_dir / "v5_1_issue17_blind_queue_anon.json"
    manifest_out_path = out_dir / "v5_1_issue17_queue_manifest.json"

    validate_blind_queue_payload(blind_queue_payload, out_path=queue_out_path)
    queue_sha = atomic_write_json(queue_out_path, blind_queue_payload, write_sha256=True)

    manifest_payload: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "issue": "#17 (V5-1)",
        "created_utc": utc_now_iso(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": safe_git_sha(REPO_ROOT),
        "baseline_arm": baseline_arm,
        "compare_arm": compare_arm,
        "blind_queue_json": str(queue_out_path),
        "blind_queue_sha256": queue_sha,
        "inputs": {
            "v4_queue_json": str(v4_queue_json),
            "v4_queue_sha256": sha256_file(v4_queue_json),
            "v4_membership_json": str(v4_membership_json),
            "v4_membership_sha256": sha256_file(v4_membership_json),
            "v4_verdicts_json": str(v4_verdicts_json),
            "v4_verdicts_sha256": sha256_file(v4_verdicts_json),
            "v4_decoded_json": str(v4_decoded_json),
            "v4_decoded_sha256": sha256_file(v4_decoded_json),
            "v4_anon_dir": str(v4_anon_dir),
        },
        "n_candidates": len(manifest_entries),
        "n_from_v4_top64_queue": sum(1 for e in manifest_entries if e["in_v4_top64_queue"]),
        "n_from_v4_anon_export_outside_top64": sum(1 for e in manifest_entries if not e["in_v4_top64_queue"]),
        "frozen_top40_discordant_parents": discordant_parents,
        "entries": manifest_entries,
    }
    manifest_sha = atomic_write_json(manifest_out_path, manifest_payload, write_sha256=True)

    return {
        "queue_path": str(queue_out_path),
        "queue_sha256": queue_sha,
        "manifest_path": str(manifest_out_path),
        "manifest_sha256": manifest_sha,
        "n_candidates": len(manifest_entries),
        "candidate_uuids": [e["candidate_uuid"] for e in manifest_entries],
        "n_from_v4_top64_queue": manifest_payload["n_from_v4_top64_queue"],
        "n_from_v4_anon_export_outside_top64": manifest_payload["n_from_v4_anon_export_outside_top64"],
    }


# ---------------------------------------------------------------------------
# Subcommand 2: analyze — Arm scoring, paired comparison, 000565_0 audit
# ---------------------------------------------------------------------------


def _evaluate_arm_parent_state(
    *,
    arm: str,
    parent_ids: list[str],
    arm_parent_uuids: dict[tuple[str, str], list[str]],
    verdicts_by_uuid: dict[str, dict[str, Any]],
    joint_channel_by_uuid: dict[str, dict[str, Any]],
    low_barrier_kcal: float,
) -> dict[str, Any]:
    """Compute per-parent and aggregate strict metrics for one arm under a verdicts map."""
    per_parent: dict[str, dict[str, Any]] = {}
    all_arm_uuids: set[str] = set()
    audited_uuids: set[str] = set()
    unaudited_uuids: set[str] = set()
    passed_uuids: set[str] = set()
    rerouted_uuids: set[str] = set()
    failed_uuids: set[str] = set()

    for rid in parent_ids:
        uuids = arm_parent_uuids.get((arm, rid), [])
        p_audited: list[str] = []
        p_unaudited: list[str] = []
        p_passed: list[str] = []
        p_rerouted: list[str] = []
        p_failed: list[str] = []
        channels_joint: dict[str, dict[str, Any]] = {}
        channels_archived: set[str] = set()

        for u in uuids:
            all_arm_uuids.add(u)
            v = verdicts_by_uuid.get(u)
            if v is None:
                p_unaudited.append(u)
                unaudited_uuids.add(u)
                continue
            p_audited.append(u)
            audited_uuids.add(u)
            if is_strict_pass_verdict(v):
                p_passed.append(u)
                passed_uuids.add(u)
                jinfo = joint_channel_by_uuid.get(u, {})
                ch_key = (
                    jinfo.get("recomputed_joint_channel_key")
                    or v.get("dft_channel_key")
                    or f"uuid:{u}"
                )
                ch_disp = (
                    jinfo.get("recomputed_joint_channel_display")
                    or v.get("dft_channel_display")
                )
                if v.get("dft_channel_key"):
                    channels_archived.add(str(v["dft_channel_key"]))
                ea = _finite_float_or_none(v.get("dft_barrier_fwd_kcal"))
                cur = channels_joint.get(ch_key)
                if cur is None:
                    channels_joint[ch_key] = {
                        "channel_key_joint": ch_key,
                        "channel_display": ch_disp,
                        "archived_channel_keys": sorted(
                            {str(v["dft_channel_key"])} if v.get("dft_channel_key") else set()
                        ),
                        "candidate_uuids": [u],
                        "min_dft_barrier_fwd_kcal": ea,
                    }
                else:
                    cur["candidate_uuids"].append(u)
                    if v.get("dft_channel_key") and str(v["dft_channel_key"]) not in cur["archived_channel_keys"]:
                        cur["archived_channel_keys"] = sorted(
                            set(cur["archived_channel_keys"]) | {str(v["dft_channel_key"])}
                        )
                    if ea is not None and (
                        cur["min_dft_barrier_fwd_kcal"] is None or ea < cur["min_dft_barrier_fwd_kcal"]
                    ):
                        cur["min_dft_barrier_fwd_kcal"] = ea
            else:
                p_failed.append(u)
                failed_uuids.add(u)
                if bool(v.get("rerouted_certified")):
                    p_rerouted.append(u)
                    rerouted_uuids.add(u)

        eas = [
            c["min_dft_barrier_fwd_kcal"]
            for c in channels_joint.values()
            if c["min_dft_barrier_fwd_kcal"] is not None
        ]
        min_ea = min(eas) if eas else None
        has_ge1 = len(channels_joint) >= 1
        has_ge2 = len(channels_joint) >= 2
        has_low = any(
            c["min_dft_barrier_fwd_kcal"] is not None
            and float(c["min_dft_barrier_fwd_kcal"]) <= float(low_barrier_kcal)
            for c in channels_joint.values()
        )
        per_parent[rid] = {
            "reactant_id": rid,
            "n_total_uuids": len(uuids),
            "n_audited": len(p_audited),
            "n_unaudited": len(p_unaudited),
            "n_passed": len(p_passed),
            "n_rerouted": len(p_rerouted),
            "n_failed": len(p_failed),
            "has_ge1": has_ge1,
            "has_ge2": has_ge2,
            "has_low_barrier": has_low,
            "n_unique_channels_joint": len(channels_joint),
            "n_unique_channels_archived": len(channels_archived),
            "min_dft_barrier_fwd_kcal": min_ea,
            "channels_joint": sorted(
                channels_joint.values(),
                key=lambda c: (
                    c["min_dft_barrier_fwd_kcal"] if c["min_dft_barrier_fwd_kcal"] is not None else float("inf"),
                    c["channel_key_joint"],
                ),
            ),
            "unaudited_uuids": p_unaudited,
        }

    n_parents = len(parent_ids)
    ge1_count = sum(1 for p in per_parent.values() if p["has_ge1"])
    ge2_count = sum(1 for p in per_parent.values() if p["has_ge2"])
    low_count = sum(1 for p in per_parent.values() if p["has_low_barrier"])
    uniq_ch_joint = sum(int(p["n_unique_channels_joint"]) for p in per_parent.values())
    uniq_ch_archived = sum(int(p["n_unique_channels_archived"]) for p in per_parent.values())
    audited_parents = sum(1 for p in per_parent.values() if int(p["n_audited"]) > 0)
    total_uuids = len(all_arm_uuids)
    cov_frac = (len(audited_uuids) / float(total_uuids)) if total_uuids > 0 else 0.0

    return {
        "arm": arm,
        "n_parents": n_parents,
        "ge1_count": ge1_count,
        "ge1_rate": (ge1_count / float(n_parents)) if n_parents > 0 else 0.0,
        "ge1_wilson95": wilson_ci(ge1_count, n_parents),
        "ge2_count": ge2_count,
        "ge2_rate": (ge2_count / float(n_parents)) if n_parents > 0 else 0.0,
        "low_barrier_kcal": float(low_barrier_kcal),
        "low_barrier_ge1_count": low_count,
        "low_barrier_ge1_rate": (low_count / float(n_parents)) if n_parents > 0 else 0.0,
        "low_barrier_ge1_wilson95": wilson_ci(low_count, n_parents),
        "uniq_channels_joint": uniq_ch_joint,
        "uniq_channels_archived": uniq_ch_archived,
        "audited_uuids": len(audited_uuids),
        "unaudited_uuids": len(unaudited_uuids),
        "passed_uuids": len(passed_uuids),
        "rerouted_uuids": len(rerouted_uuids),
        "failed_uuids": len(failed_uuids),
        "total_unique_uuids": total_uuids,
        "uuid_audit_coverage_frac": round(cov_frac, 6),
        "audited_parents": audited_parents,
        "per_parent": per_parent,
    }


def _paired_arm_contrast(
    *,
    base_state: dict[str, Any],
    cmp_state: dict[str, Any],
    parent_ids: list[str],
    n_boot: int,
    seed: int,
    label: str,
) -> dict[str, Any]:
    """Paired parent-level contrast (compare_arm minus baseline_arm) with McNemar & bootstrap CI."""
    pp_a = base_state["per_parent"]
    pp_b = cmp_state["per_parent"]

    ge1_a_map = {p: 1.0 if pp_a[p]["has_ge1"] else 0.0 for p in parent_ids}
    ge1_b_map = {p: 1.0 if pp_b[p]["has_ge1"] else 0.0 for p in parent_ids}
    low_a_map = {p: 1.0 if pp_a[p]["has_low_barrier"] else 0.0 for p in parent_ids}
    low_b_map = {p: 1.0 if pp_b[p]["has_low_barrier"] else 0.0 for p in parent_ids}
    ch_a_map = {p: float(pp_a[p]["n_unique_channels_joint"]) for p in parent_ids}
    ch_b_map = {p: float(pp_b[p]["n_unique_channels_joint"]) for p in parent_ids}

    ge1_boot = paired_parent_bootstrap(
        ge1_a_map, ge1_b_map, n_boot=n_boot, seed=_derive_seed(seed, f"{label}:ge1")
    )
    ge1_mcn = exact_mcnemar_pvalue(
        [pp_a[p]["has_ge1"] for p in parent_ids],
        [pp_b[p]["has_ge1"] for p in parent_ids],
    )
    low_boot = paired_parent_bootstrap(
        low_a_map, low_b_map, n_boot=n_boot, seed=_derive_seed(seed, f"{label}:low_barrier")
    )
    low_mcn = exact_mcnemar_pvalue(
        [pp_a[p]["has_low_barrier"] for p in parent_ids],
        [pp_b[p]["has_low_barrier"] for p in parent_ids],
    )
    ch_boot = paired_parent_bootstrap(
        ch_a_map, ch_b_map, n_boot=n_boot, seed=_derive_seed(seed, f"{label}:uniq_channels")
    )
    ch_wilc = paired_wilcoxon_pvalue(
        [ch_a_map[p] for p in parent_ids],
        [ch_b_map[p] for p in parent_ids],
    )

    joint_audited_any = sum(
        1 for p in parent_ids if pp_a[p]["n_audited"] > 0 and pp_b[p]["n_audited"] > 0
    )
    joint_audited_complete = sum(
        1 for p in parent_ids if pp_a[p]["n_unaudited"] == 0 and pp_b[p]["n_unaudited"] == 0
    )
    n_parents = len(parent_ids)

    return {
        "baseline_arm": base_state["arm"],
        "compare_arm": cmp_state["arm"],
        "n_parents": n_parents,
        "joint_audited_any_parents": joint_audited_any,
        "joint_complete_coverage_parents": joint_audited_complete,
        "joint_complete_coverage_frac": round(
            (joint_audited_complete / float(n_parents)) if n_parents > 0 else 0.0, 6
        ),
        "ge1": {
            "baseline_count": base_state["ge1_count"],
            "compare_count": cmp_state["ge1_count"],
            "delta_count": int(cmp_state["ge1_count"] - base_state["ge1_count"]),
            **ge1_boot,
            "mcnemar": ge1_mcn,
        },
        "low_barrier_ge1": {
            "threshold_kcal": float(base_state["low_barrier_kcal"]),
            "baseline_count": base_state["low_barrier_ge1_count"],
            "compare_count": cmp_state["low_barrier_ge1_count"],
            "delta_count": int(cmp_state["low_barrier_ge1_count"] - base_state["low_barrier_ge1_count"]),
            **low_boot,
            "mcnemar": low_mcn,
        },
        "uniq_channels_per_parent": {
            "baseline_total": base_state["uniq_channels_joint"],
            "compare_total": cmp_state["uniq_channels_joint"],
            "delta_total": int(cmp_state["uniq_channels_joint"] - base_state["uniq_channels_joint"]),
            **ch_boot,
            "wilcoxon": ch_wilc,
        },
    }


def analyze_focus_parent_000565(
    *,
    focus_parent: str,
    verdicts_doc: dict[str, Any],
    queue_doc: dict[str, Any],
    uuid_to_members: dict[str, list[dict[str, Any]]],
    focus_target_uuids: tuple[str, ...] = DEFAULT_FOCUS_PARENT_TARGET_UUIDS,
) -> dict[str, Any]:
    """Deep zero-new-DFT atom-mapping, RMSD, conformer-reference & joint-key audit on 000565_0."""
    q_by_uuid = {str(c["candidate_uuid"]): c for c in queue_doc.get("candidates", [])}
    parent_verdicts = [
        v for v in verdicts_doc.get("verdicts", []) if str(v.get("reactant_id")) == str(focus_parent)
    ]
    parent_verdicts.sort(key=lambda v: (int(v.get("priority_rank", 10**9)), str(v["candidate_uuid"])))

    target_set = set(focus_target_uuids)
    # Identify focal verdicts (strict pass or rerouted_certified, or explicitly in target_set)
    focal_verdicts = [
        v
        for v in parent_verdicts
        if str(v["candidate_uuid"]) in target_set
        or is_strict_pass_verdict(v)
        or bool(v.get("rerouted_certified"))
    ]

    focal_r_energies = [
        float(v["r_dft_energy_eh"])
        for v in focal_verdicts
        if _finite_float_or_none(v.get("r_dft_energy_eh")) is not None
    ]
    min_r_eh = min(focal_r_energies) if focal_r_energies else None
    max_r_eh = max(focal_r_energies) if focal_r_energies else None
    r_spread_kcal = (
        float((max_r_eh - min_r_eh) * HARTREE_TO_KCAL_MOL)
        if (min_r_eh is not None and max_r_eh is not None)
        else None
    )

    per_uuid_records: list[dict[str, Any]] = []
    geom_store: dict[str, dict[str, Any]] = {}
    archived_to_joint: dict[str, set[str]] = defaultdict(set)

    for v in parent_verdicts:
        u = str(v["candidate_uuid"])
        q_cand = q_by_uuid.get(u, {})
        mems = uuid_to_members.get(u, [])
        credited_arms = sorted({str(m["arm"]) for m in mems})
        jinfo = recompute_joint_channel_from_verdict(v)
        z = np.asarray(v["atomic_numbers"], dtype=np.int32)
        n = int(len(z))
        q_val = float(v["charge"])
        uhf_val = int(v["uhf"])

        r_dft = np.asarray(v["r_coords_dft_ang"], dtype=np.float64).reshape(n, 3) if v.get("r_coords_dft_ang") is not None else None
        ts_dft = np.asarray(v["ts_coords_ang"], dtype=np.float64).reshape(n, 3) if v.get("ts_coords_ang") is not None else None
        p_dft = np.asarray(v["p_coords_dft_ang"], dtype=np.float64).reshape(n, 3) if v.get("p_coords_dft_ang") is not None else None

        # Verify reactant adjacency matches queue initial reactant topology & atom indexing
        r_matches_queue_topo: bool | None = None
        r_exact_adj_matches_queue: bool | None = None
        if r_dft is not None and q_cand.get("r_coords_ang") is not None:
            r_init = np.asarray(q_cand["r_coords_ang"], dtype=np.float64).reshape(n, 3)
            adj_init = covalent_adjacency(z, r_init)
            adj_dft = covalent_adjacency(z, r_dft)
            k_init, _ = canonical_graph_key(z, adj_init, charge=q_val, uhf=uhf_val)
            k_dft, _ = canonical_graph_key(z, adj_dft, charge=q_val, uhf=uhf_val)
            r_matches_queue_topo = bool(k_init == k_dft)
            r_exact_adj_matches_queue = bool(np.array_equal(adj_init, adj_dft))

        e_r = _finite_float_or_none(v.get("r_dft_energy_eh"))
        e_ts = _finite_float_or_none(v.get("ts_energy_eh"))
        e_p = _finite_float_or_none(v.get("p_dft_energy_eh"))
        ea_local = _finite_float_or_none(v.get("dft_barrier_fwd_kcal"))
        ea_rev = _finite_float_or_none(v.get("dft_barrier_rev_kcal"))
        delta_r_kcal = (
            float((e_r - min_r_eh) * HARTREE_TO_KCAL_MOL)
            if (e_r is not None and min_r_eh is not None)
            else None
        )
        ea_common = (
            float((e_ts - min_r_eh) * HARTREE_TO_KCAL_MOL)
            if (e_ts is not None and min_r_eh is not None)
            else None
        )
        barrier_shift = (
            float(ea_common - ea_local)
            if (ea_common is not None and ea_local is not None)
            else None
        )

        is_focal = u in target_set or is_strict_pass_verdict(v) or bool(v.get("rerouted_certified"))
        if is_focal and v.get("dft_channel_key") and jinfo.get("recomputed_joint_channel_key"):
            archived_to_joint[str(v["dft_channel_key"])].add(str(jinfo["recomputed_joint_channel_key"]))

        geom_store[u] = {
            "z": z,
            "r": r_dft,
            "ts": ts_dft,
            "p": p_dft,
            "e_r": e_r,
            "e_ts": e_ts,
            "e_p": e_p,
            "is_focal": is_focal,
            "strict_pass": is_strict_pass_verdict(v),
            "rerouted": bool(v.get("rerouted_certified")),
            "credited_arms": credited_arms,
            "joint_key": jinfo.get("recomputed_joint_channel_key"),
            "edits": jinfo.get("atom_mapped_edits"),
        }

        per_uuid_records.append(
            {
                "candidate_uuid": u,
                "is_focal_strict_or_rerouted": is_focal,
                "v4_queue_priority_rank": v.get("priority_rank"),
                "credited_arms": credited_arms,
                "passed_full_certification": bool(v.get("passed_full_certification")),
                "rerouted_certified": bool(v.get("rerouted_certified")),
                "failure_reason": v.get("failure_reason"),
                "archived_discovered_channel_key": v.get("discovered_channel_key"),
                "archived_dft_channel_key": v.get("dft_channel_key"),
                "archived_dft_channel_display": v.get("dft_channel_display"),
                "gfn2_channel_display": q_cand.get("channel_display"),
                "recomputed_joint_channel_key": jinfo.get("recomputed_joint_channel_key"),
                "recomputed_joint_channel_display": jinfo.get("recomputed_joint_channel_display"),
                "recomputed_r_graph_key": jinfo.get("recomputed_r_graph_key"),
                "recomputed_p_graph_key": jinfo.get("recomputed_p_graph_key"),
                "r_dft_matches_queue_r_topology": r_matches_queue_topo,
                "r_dft_exact_atom_adj_matches_queue_r": r_exact_adj_matches_queue,
                "r_dft_energy_eh": e_r,
                "ts_energy_eh": e_ts,
                "p_dft_energy_eh": e_p,
                "delta_r_vs_lowest_kcal": round(delta_r_kcal, 6) if delta_r_kcal is not None else None,
                "dft_barrier_fwd_local_kcal": ea_local,
                "dft_barrier_fwd_common_ref_kcal": round(ea_common, 6) if ea_common is not None else None,
                "barrier_shift_common_minus_local_kcal": round(barrier_shift, 6) if barrier_shift is not None else None,
                "dft_barrier_rev_kcal": ea_rev,
                "ts_nu1_cm1": _finite_float_or_none(v.get("ts_nu1_cm1")),
                "ts_nu2_cm1": _finite_float_or_none(v.get("ts_nu2_cm1")),
                "r_min_nu1_cm1": _finite_float_or_none(v.get("r_min_nu1_cm1")),
                "p_min_nu1_cm1": _finite_float_or_none(v.get("p_min_nu1_cm1")),
                "ts_spin_contamination": _finite_float_or_none(v.get("ts_spin_contamination")),
                "atom_mapped_edits": jinfo.get("atom_mapped_edits"),
            }
        )

    # Pairwise Kabsch RMSD (all-atom and heavy-atom) across all focal verdicts
    focal_uuids = [r["candidate_uuid"] for r in per_uuid_records if r["is_focal_strict_or_rerouted"]]
    pairwise_rmsds: list[dict[str, Any]] = []

    def _safe_pair_rmsd(z_a: np.ndarray, a: np.ndarray | None, b: np.ndarray | None) -> dict[str, float | None]:
        if a is None or b is None or a.shape != b.shape:
            return {"all_atom_ang": None, "heavy_atom_ang": None}
        all_r = round(float(kabsch_rmsd(a, b)), 6)
        heavy_mask = z_a > 1
        heavy_r = (
            round(float(kabsch_rmsd(a[heavy_mask], b[heavy_mask])), 6)
            if int(np.sum(heavy_mask)) >= 3
            else all_r
        )
        return {"all_atom_ang": all_r, "heavy_atom_ang": heavy_r}

    for idx_i in range(len(focal_uuids)):
        for idx_j in range(idx_i + 1, len(focal_uuids)):
            ui = focal_uuids[idx_i]
            uj = focal_uuids[idx_j]
            gi = geom_store[ui]
            gj = geom_store[uj]
            de_r = (
                round(float((gj["e_r"] - gi["e_r"]) * HARTREE_TO_KCAL_MOL), 6)
                if (gi["e_r"] is not None and gj["e_r"] is not None)
                else None
            )
            de_ts = (
                round(float((gj["e_ts"] - gi["e_ts"]) * HARTREE_TO_KCAL_MOL), 6)
                if (gi["e_ts"] is not None and gj["e_ts"] is not None)
                else None
            )
            de_p = (
                round(float((gj["e_p"] - gi["e_p"]) * HARTREE_TO_KCAL_MOL), 6)
                if (gi["e_p"] is not None and gj["e_p"] is not None)
                else None
            )
            pairwise_rmsds.append(
                {
                    "uuid_a": ui,
                    "uuid_b": uj,
                    "same_recomputed_joint_channel": bool(
                        gi["joint_key"] is not None and gi["joint_key"] == gj["joint_key"]
                    ),
                    "r_rmsd": _safe_pair_rmsd(gi["z"], gi["r"], gj["r"]),
                    "ts_rmsd": _safe_pair_rmsd(gi["z"], gi["ts"], gj["ts"]),
                    "p_rmsd": _safe_pair_rmsd(gi["z"], gi["p"], gj["p"]),
                    "delta_e_r_b_minus_a_kcal": de_r,
                    "delta_e_ts_b_minus_a_kcal": de_ts,
                    "delta_e_p_b_minus_a_kcal": de_p,
                }
            )

    # Explicit rerouted-G vs strict-H comparison (any rerouted focal verdict vs strict focal verdict sharing joint key)
    rerouted_vs_strict: list[dict[str, Any]] = []
    for pr in pairwise_rmsds:
        ga = geom_store[pr["uuid_a"]]
        gb = geom_store[pr["uuid_b"]]
        if (ga["rerouted"] and gb["strict_pass"]) or (gb["rerouted"] and ga["strict_pass"]):
            r_uid, s_uid = (pr["uuid_a"], pr["uuid_b"]) if ga["rerouted"] else (pr["uuid_b"], pr["uuid_a"])
            gr, gs = geom_store[r_uid], geom_store[s_uid]
            rerouted_vs_strict.append(
                {
                    "rerouted_uuid": r_uid,
                    "rerouted_arms": gr["credited_arms"],
                    "strict_uuid": s_uid,
                    "strict_arms": gs["credited_arms"],
                    "same_recomputed_joint_channel": pr["same_recomputed_joint_channel"],
                    "exact_same_atom_indexed_edits": bool(
                        gr["edits"] is not None
                        and gs["edits"] is not None
                        and [b["atoms"] for b in gr["edits"]["broken_bonds"]]
                        == [b["atoms"] for b in gs["edits"]["broken_bonds"]]
                        and [f["atoms"] for f in gr["edits"]["formed_bonds"]]
                        == [f["atoms"] for f in gs["edits"]["formed_bonds"]]
                    ),
                    "r_rmsd": pr["r_rmsd"],
                    "ts_rmsd": pr["ts_rmsd"],
                    "p_rmsd": pr["p_rmsd"],
                    "delta_e_ts_kcal": (
                        round(float((gr["e_ts"] - gs["e_ts"]) * HARTREE_TO_KCAL_MOL), 6)
                        if (gr["e_ts"] is not None and gs["e_ts"] is not None)
                        else None
                    ),
                    "delta_e_r_kcal": (
                        round(float((gr["e_r"] - gs["e_r"]) * HARTREE_TO_KCAL_MOL), 6)
                        if (gr["e_r"] is not None and gs["e_r"] is not None)
                        else None
                    ),
                }
            )

    # Check non-equivalent site merging: did any single archived channel key split into >1 joint= keys?
    split_archived_keys = {
        ak: sorted(jks) for ak, jks in archived_to_joint.items() if len(jks) > 1
    }
    distinct_joint_strict = sorted(
        {
            r["recomputed_joint_channel_key"]
            for r in per_uuid_records
            if r["passed_full_certification"] and r["recomputed_joint_channel_key"] is not None
        }
    )

    return {
        "reactant_id": str(focus_parent),
        "new_dft_calls_used": 0,
        "n_verdicts_total": len(per_uuid_records),
        "n_focal_verdicts": len(focal_uuids),
        "n_distinct_strict_joint_channels": len(distinct_joint_strict),
        "distinct_strict_joint_channels": distinct_joint_strict,
        "non_equivalent_site_merging_detected": bool(split_archived_keys),
        "split_archived_channel_keys": split_archived_keys,
        "unified_reactant_reference": {
            "min_r_dft_energy_eh": min_r_eh,
            "max_r_dft_energy_eh": max_r_eh,
            "r_conformer_energy_spread_kcal": round(r_spread_kcal, 6) if r_spread_kcal is not None else None,
            "conformer_baseline_consistent_within_0p1_kcal": bool(
                r_spread_kcal is not None and r_spread_kcal <= 0.1
            ),
        },
        "verdicts": per_uuid_records,
        "pairwise_kabsch_rmsds": pairwise_rmsds,
        "rerouted_vs_strict_comparisons": rerouted_vs_strict,
    }


def _synthesize_coverage_vs_complementarity_verdict(
    *,
    baseline_arm: str,
    compare_arm: str,
    flip_table: list[dict[str, Any]],
    frozen_contrast: dict[str, Any],
    posthoc_contrast: dict[str, Any],
) -> dict[str, Any]:
    """Produce quantitative coverage-bias vs real-complementarity classification."""
    n_disc_frozen = len(flip_table)
    audited_disc = [row for row in flip_table if row["n_supplemental_uuids_audited"] > 0]
    zero_cand_disc = [row for row in flip_table if row["n_supplemental_uuids_audited"] == 0]
    flipped_to_concordant = [row for row in audited_disc if row["flipped_to_concordant"]]
    remained_discordant_after_audit = [row for row in audited_disc if not row["flipped_to_concordant"]]

    n_aud_disc = len(audited_disc)
    n_flipped = len(flipped_to_concordant)
    n_remained_after_audit = len(remained_discordant_after_audit)
    n_zero_cand = len(zero_cand_disc)
    n_disc_posthoc = sum(1 for row in flip_table if row["post_hoc_status"] in ("baseline_only", "compare_only"))

    if n_aud_disc == 0:
        classification = "no_unaudited_discordant_candidates"
        summary = (
            f"No discordant parents between {baseline_arm} and {compare_arm} had unaudited candidates; "
            f"all {n_disc_frozen} discordant parent(s) had zero GFN2 candidates on the non-hitting arm."
        )
    elif n_flipped == 0:
        classification = "real_complementarity_confirmed"
        summary = (
            f"0/{n_aud_disc} under-audited discordant parent(s) flipped after auditing all supplemental "
            f"UUIDs (0/{n_disc_frozen} total discordant parents resolved by coverage); paired "
            f"{compare_arm} - {baseline_arm} ge1 delta={posthoc_contrast['ge1']['delta_count']} "
            f"(McNemar p={posthoc_contrast['ge1']['mcnemar']['p_value']:.4f}). Discordance reflects "
            f"genuine method complementarity rather than queue-truncation bias."
        )
    elif n_flipped == n_aud_disc and n_zero_cand == 0:
        classification = "coverage_bias_dominant"
        summary = (
            f"All {n_flipped}/{n_aud_disc} under-audited discordant parent(s) flipped to concordant "
            f"after supplemental DFT certification (0 zero-candidate discordant parents remain). "
            f"The frozen top-40 discordance was driven by queue-coverage bias."
        )
    elif n_flipped >= n_remained_after_audit and n_flipped > 0:
        classification = "mixed_coverage_bias_and_complementarity"
        summary = (
            f"{n_flipped}/{n_aud_disc} under-audited discordant parent(s) flipped to concordant "
            f"(coverage bias), while {n_remained_after_audit} audited + {n_zero_cand} zero-candidate "
            f"parent(s) remained discordant ({n_disc_posthoc}/{n_disc_frozen} total discordant remaining; "
            f"paired {compare_arm} - {baseline_arm} ge1 delta={posthoc_contrast['ge1']['delta_count']}, "
            f"McNemar p={posthoc_contrast['ge1']['mcnemar']['p_value']:.4f})."
        )
    else:
        classification = "mixed_mostly_complementarity_with_partial_coverage_bias"
        summary = (
            f"{n_flipped}/{n_aud_disc} under-audited discordant parent(s) flipped to concordant, "
            f"while {n_remained_after_audit}/{n_aud_disc} remained discordant after full audit plus "
            f"{n_zero_cand} zero-candidate discordant parent(s) ({n_disc_posthoc}/{n_disc_frozen} "
            f"discordant remaining; McNemar p={posthoc_contrast['ge1']['mcnemar']['p_value']:.4f})."
        )

    still_undercovered_full_split = posthoc_contrast["joint_complete_coverage_frac"] < 1.0
    return {
        "classification": classification,
        "n_discordant_frozen_top40": n_disc_frozen,
        "n_discordant_with_unaudited_in_frozen": n_aud_disc,
        "n_discordant_zero_candidate_other_arm": n_zero_cand,
        "n_flipped_to_concordant": n_flipped,
        "n_remained_discordant_after_supplemental_audit": n_remained_after_audit,
        "n_discordant_post_hoc_total": n_disc_posthoc,
        "frozen_delta_ge1_count": frozen_contrast["ge1"]["delta_count"],
        "post_hoc_delta_ge1_count": posthoc_contrast["ge1"]["delta_count"],
        "frozen_mcnemar_p": frozen_contrast["ge1"]["mcnemar"]["p_value"],
        "post_hoc_mcnemar_p": posthoc_contrast["ge1"]["mcnemar"]["p_value"],
        "full_split_joint_complete_coverage_frac": posthoc_contrast["joint_complete_coverage_frac"],
        "full_split_still_undercovered_for_definitive_gate": still_undercovered_full_split,
        "full_split_gate_status": (
            "INCONCLUSIVE_UNDERCOVERED" if still_undercovered_full_split else "COMPLETE_COVERAGE"
        ),
        "summary": summary,
    }


def analyze_issue17_posthoc(
    *,
    new_verdicts_json: Path,
    new_verdicts_sha256: str | None = None,
    allow_missing_sha256: bool = False,
    queue_manifest_json: Path,
    v4_queue_json: Path,
    v4_membership_json: Path,
    v4_verdicts_json: Path,
    v4_decoded_json: Path,
    out_json: Path,
    evidence_out: Path | None = None,
    baseline_arm: str = DEFAULT_BASELINE_ARM,
    compare_arm: str = DEFAULT_COMPARE_ARM,
    focus_parent: str = DEFAULT_FOCUS_PARENT,
    low_barrier_kcal: float = DEFAULT_LOW_BARRIER_KCAL,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 2026,
) -> dict[str, Any]:
    """Run full Issue #17 post-hoc diagnostic analysis without mutating any V4 archive."""
    sha_lock = verify_verdicts_sha256_lock(
        new_verdicts_json,
        expected_sha256_spec=new_verdicts_sha256,
        allow_missing_sha256=allow_missing_sha256,
    )

    new_verdicts_doc = _load_json(new_verdicts_json)
    manifest_doc = _load_json(queue_manifest_json)
    v4_queue_doc = _load_json(v4_queue_json)
    v4_membership_doc = _load_json(v4_membership_json)
    v4_verdicts_doc = _load_json(v4_verdicts_json)
    v4_decoded_doc = _load_json(v4_decoded_json)

    _token_to_arm, _arm_to_token, uuid_to_members, arm_parent_uuids = _build_membership_indices(
        v4_membership_doc, v4_decoded_doc
    )

    parent_ids = [str(p) for p in v4_decoded_doc.get("parent_universe", {}).get("reactant_ids", [])]
    if not parent_ids:
        parent_ids = sorted(
            {str(r["reactant_id"]) for r in v4_decoded_doc.get("per_parent_breakdown", [])}
        )
    arm_order = [str(a) for a in v4_decoded_doc.get("arm_order", sorted(_arm_to_token.keys()))]
    for req_arm in (baseline_arm, compare_arm):
        if req_arm not in arm_order:
            arm_order.append(req_arm)

    frozen_verdicts_list = list(v4_verdicts_doc.get("verdicts", []))
    new_verdicts_list = list(new_verdicts_doc.get("verdicts", []))
    frozen_by_uuid = {str(v["candidate_uuid"]): v for v in frozen_verdicts_list}
    new_by_uuid = {str(v["candidate_uuid"]): v for v in new_verdicts_list}

    manifest_entries = list(manifest_doc.get("entries", []))
    manifest_by_uuid = {str(e["candidate_uuid"]): e for e in manifest_entries}
    missing_from_new = sorted(set(manifest_by_uuid) - set(new_by_uuid))
    if missing_from_new:
        raise ValueError(
            f"Supplemental verdicts JSON {new_verdicts_json} is missing {len(missing_from_new)} "
            f"expected manifest UUID(s): {missing_from_new}"
        )

    overlap = sorted(set(frozen_by_uuid) & set(new_by_uuid))
    if overlap:
        raise ValueError(
            f"Supplemental verdicts overlap with frozen top-40 verdicts on UUID(s): {overlap}. "
            "Supplemental ledger must contain only previously unaudited UUIDs."
        )

    combined_by_uuid: dict[str, dict[str, Any]] = {**frozen_by_uuid, **new_by_uuid}
    combined_verdicts_list = list(frozen_verdicts_list) + list(new_verdicts_list)

    # Recompute v4 joint= canonical_channel_key across ALL frozen + supplemental verdicts
    joint_channel_by_uuid: dict[str, dict[str, Any]] = {}
    archived_to_joint_by_parent: dict[tuple[str, str], set[str]] = defaultdict(set)
    for u, v in combined_by_uuid.items():
        jinfo = recompute_joint_channel_from_verdict(v)
        joint_channel_by_uuid[u] = jinfo
        if (
            is_strict_pass_verdict(v)
            and v.get("dft_channel_key")
            and jinfo.get("recomputed_joint_channel_key")
        ):
            archived_to_joint_by_parent[(str(v.get("reactant_id")), str(v["dft_channel_key"]))].add(
                str(jinfo["recomputed_joint_channel_key"])
            )

    joint_channel_splits = [
        {
            "reactant_id": rid,
            "archived_channel_key": ak,
            "recomputed_joint_channel_keys": sorted(jks),
        }
        for (rid, ak), jks in sorted(archived_to_joint_by_parent.items())
        if len(jks) > 1
    ]

    # (a) Per-UUID supplemental results + complete failure-bucket ledger
    supplemental_per_uuid: list[dict[str, Any]] = []
    for entry in manifest_entries:
        u = str(entry["candidate_uuid"])
        v = new_by_uuid[u]
        jinfo = joint_channel_by_uuid[u]
        mems = uuid_to_members.get(u, [])
        credited_arms = sorted({str(m["arm"]) for m in mems})
        supplemental_per_uuid.append(
            {
                "candidate_uuid": u,
                "reactant_id": str(v.get("reactant_id", entry["reactant_id"])),
                "hit_arm_in_frozen_top40": entry.get("hit_arm_in_frozen_top40"),
                "target_arm": entry.get("target_arm"),
                "credited_arms": credited_arms,
                "in_v4_top64_queue": bool(entry.get("in_v4_top64_queue")),
                "v4_queue_priority_rank": entry.get("v4_queue_priority_rank"),
                "source_resolution": entry.get("source_resolution"),
                "rep_arm": entry.get("rep_arm"),
                "rep_source_candidate_uuid": entry.get("rep_source_candidate_uuid"),
                "n_atoms": int(v.get("n_atoms", entry.get("n_atoms", 0))),
                "charge": float(v.get("charge", entry.get("charge", 0.0))),
                "uhf": int(v.get("uhf", entry.get("uhf", 0))),
                "multiplicity": int(v.get("multiplicity", int(v.get("uhf", 0)) + 1)),
                "gfn2_barrier_fwd_kcal": _finite_float_or_none(
                    v.get("gfn2_barrier_fwd_kcal", entry.get("gfn2_barrier_fwd_kcal"))
                ),
                "gfn2_grad_rms_eh_bohr": _finite_float_or_none(entry.get("gfn2_grad_rms_eh_bohr")),
                "archived_v4_gfn2_channel_key": entry.get("archived_v4_channel_key"),
                "recomputed_gfn2_joint_channel_key": entry.get("recomputed_joint_channel_key"),
                "scientific_bucket": classify_verdict_scientific_bucket(v),
                "passed_full_certification": bool(v.get("passed_full_certification")),
                "strict_pass": is_strict_pass_verdict(v),
                "rerouted_certified": bool(v.get("rerouted_certified")),
                "curvature_unconfirmed": bool(v.get("curvature_unconfirmed", False)),
                "budget_exhausted": bool(v.get("budget_exhausted", False)),
                "failure_reason": v.get("failure_reason"),
                "optts_converged": bool(v.get("optts_converged", False)),
                "ts_is_index1": bool(v.get("ts_is_index1", False)),
                "ts_nu1_cm1": _finite_float_or_none(v.get("ts_nu1_cm1")),
                "ts_nu2_cm1": _finite_float_or_none(v.get("ts_nu2_cm1")),
                "ts_n_imag": v.get("ts_n_imag"),
                "ts_grad_rms_meh": _finite_float_or_none(v.get("ts_grad_rms_meh")),
                "ts_grad_max_meh": _finite_float_or_none(v.get("ts_grad_max_meh")),
                "ts_energy_eh": _finite_float_or_none(v.get("ts_energy_eh")),
                "ts_spin_contamination": _finite_float_or_none(v.get("ts_spin_contamination")),
                "bidirectional_endpoint_connectivity_label": v.get(
                    "bidirectional_endpoint_connectivity_label", v.get("irc_label")
                ),
                "irc_connects_discovered_r": bool(v.get("irc_connects_discovered_r", False)),
                "irc_connects_discovered_p": bool(v.get("irc_connects_discovered_p", False)),
                "r_dft_energy_eh": _finite_float_or_none(v.get("r_dft_energy_eh")),
                "p_dft_energy_eh": _finite_float_or_none(v.get("p_dft_energy_eh")),
                "r_grad_rms_meh": _finite_float_or_none(v.get("r_grad_rms_meh")),
                "p_grad_rms_meh": _finite_float_or_none(v.get("p_grad_rms_meh")),
                "r_min_nu1_cm1": _finite_float_or_none(v.get("r_min_nu1_cm1")),
                "p_min_nu1_cm1": _finite_float_or_none(v.get("p_min_nu1_cm1")),
                "r_is_minimum": bool(v.get("r_is_minimum", False)),
                "p_is_minimum": bool(v.get("p_is_minimum", False)),
                "dft_barrier_fwd_kcal": _finite_float_or_none(v.get("dft_barrier_fwd_kcal")),
                "dft_barrier_rev_kcal": _finite_float_or_none(v.get("dft_barrier_rev_kcal")),
                "dft_reaction_energy_kcal": _finite_float_or_none(v.get("dft_reaction_energy_kcal")),
                "dft_channel_key_reported": v.get("dft_channel_key"),
                "dft_channel_display_reported": v.get("dft_channel_display"),
                "recomputed_dft_joint_channel_key": jinfo.get("recomputed_joint_channel_key"),
                "recomputed_dft_joint_channel_display": jinfo.get("recomputed_joint_channel_display"),
                "atom_mapped_edits": jinfo.get("atom_mapped_edits"),
                "dft_calls_uncached": v.get("dft_calls_uncached"),
                "hessian_calls": v.get("hessian_calls"),
                "cache_hits": v.get("cache_hits"),
                "wall_sec": _finite_float_or_none(v.get("wall_sec")),
                "gpu_sec": _finite_float_or_none(v.get("gpu_sec")),
                "engine_track": v.get("engine_track"),
                "engine_method": v.get("engine_method"),
                "optimizer": v.get("optimizer"),
                "endpoint_optimizer": v.get("endpoint_optimizer"),
                "ts_coords_ang": v.get("ts_coords_ang"),
                "r_coords_dft_ang": v.get("r_coords_dft_ang"),
                "p_coords_dft_ang": v.get("p_coords_dft_ang"),
            }
        )

    failure_ledger = {
        "supplemental_only": build_failure_bucket_ledger(new_verdicts_list),
        "frozen_top40_only": build_failure_bucket_ledger(frozen_verdicts_list),
        "combined_post_hoc": build_failure_bucket_ledger(combined_verdicts_list),
    }

    # (b) Frozen top-40 vs post-hoc supplemental (40 + 5) arm evaluations & paired contrast
    frozen_arm_states: dict[str, dict[str, Any]] = {}
    posthoc_arm_states: dict[str, dict[str, Any]] = {}
    for arm in arm_order:
        frozen_arm_states[arm] = _evaluate_arm_parent_state(
            arm=arm,
            parent_ids=parent_ids,
            arm_parent_uuids=arm_parent_uuids,
            verdicts_by_uuid=frozen_by_uuid,
            joint_channel_by_uuid=joint_channel_by_uuid,
            low_barrier_kcal=low_barrier_kcal,
        )
        posthoc_arm_states[arm] = _evaluate_arm_parent_state(
            arm=arm,
            parent_ids=parent_ids,
            arm_parent_uuids=arm_parent_uuids,
            verdicts_by_uuid=combined_by_uuid,
            joint_channel_by_uuid=joint_channel_by_uuid,
            low_barrier_kcal=low_barrier_kcal,
        )

    frozen_contrast = _paired_arm_contrast(
        base_state=frozen_arm_states[baseline_arm],
        cmp_state=frozen_arm_states[compare_arm],
        parent_ids=parent_ids,
        n_boot=bootstrap_resamples,
        seed=bootstrap_seed,
        label="frozen_top40",
    )
    posthoc_contrast = _paired_arm_contrast(
        base_state=posthoc_arm_states[baseline_arm],
        cmp_state=posthoc_arm_states[compare_arm],
        parent_ids=parent_ids,
        n_boot=bootstrap_resamples,
        seed=bootstrap_seed,
        label="post_hoc_supplemental",
    )

    # Per-parent flip table (all parents discordant in frozen top-40 OR touched by supplemental audit)
    supp_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in supplemental_per_uuid:
        supp_by_parent[rec["reactant_id"]].append(rec)

    def _pair_status(hit_a: bool, hit_b: bool) -> str:
        if hit_a and hit_b:
            return "both_hit"
        if hit_a:
            return "baseline_only"
        if hit_b:
            return "compare_only"
        return "neither_hit"

    flip_table: list[dict[str, Any]] = []
    for rid in parent_ids:
        fa = frozen_arm_states[baseline_arm]["per_parent"][rid]
        fb = frozen_arm_states[compare_arm]["per_parent"][rid]
        pa = posthoc_arm_states[baseline_arm]["per_parent"][rid]
        pb = posthoc_arm_states[compare_arm]["per_parent"][rid]
        f_stat = _pair_status(fa["has_ge1"], fb["has_ge1"])
        p_stat = _pair_status(pa["has_ge1"], pb["has_ge1"])
        s_rows = supp_by_parent.get(rid, [])
        if f_stat in ("baseline_only", "compare_only") or s_rows or (f_stat != p_stat):
            flip_table.append(
                {
                    "reactant_id": rid,
                    "frozen_status": f_stat,
                    "post_hoc_status": p_stat,
                    "flipped_to_concordant": bool(
                        f_stat in ("baseline_only", "compare_only") and p_stat == "both_hit"
                    ),
                    "n_supplemental_uuids_audited": len(s_rows),
                    "supplemental_outcomes": [
                        {
                            "candidate_uuid": r["candidate_uuid"],
                            "target_arm": r["target_arm"],
                            "credited_arms": r["credited_arms"],
                            "strict_pass": r["strict_pass"],
                            "rerouted_certified": r["rerouted_certified"],
                            "scientific_bucket": r["scientific_bucket"],
                            "failure_reason": r["failure_reason"],
                            "dft_barrier_fwd_kcal": r["dft_barrier_fwd_kcal"],
                            "recomputed_dft_joint_channel_key": r["recomputed_dft_joint_channel_key"],
                        }
                        for r in s_rows
                    ],
                    "baseline_frozen_audited": fa["n_audited"],
                    "baseline_frozen_unaudited": fa["n_unaudited"],
                    "baseline_post_hoc_audited": pa["n_audited"],
                    "baseline_post_hoc_unaudited": pa["n_unaudited"],
                    "baseline_post_hoc_min_barrier_kcal": pa["min_dft_barrier_fwd_kcal"],
                    "baseline_post_hoc_channels_joint": [
                        c["channel_key_joint"] for c in pa["channels_joint"]
                    ],
                    "compare_frozen_audited": fb["n_audited"],
                    "compare_frozen_unaudited": fb["n_unaudited"],
                    "compare_post_hoc_audited": pb["n_audited"],
                    "compare_post_hoc_unaudited": pb["n_unaudited"],
                    "compare_post_hoc_min_barrier_kcal": pb["min_dft_barrier_fwd_kcal"],
                    "compare_post_hoc_channels_joint": [
                        c["channel_key_joint"] for c in pb["channels_joint"]
                    ],
                }
            )

    # Compact per-arm summary table across all 7 arms (excluding bulky per_parent maps)
    def _compact_arm_summary(st: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in st.items() if k != "per_parent"}

    all_arms_comparison = {
        arm: {
            "frozen_top40": _compact_arm_summary(frozen_arm_states[arm]),
            "post_hoc_supplemental": _compact_arm_summary(posthoc_arm_states[arm]),
            "delta_ge1_count": int(
                posthoc_arm_states[arm]["ge1_count"] - frozen_arm_states[arm]["ge1_count"]
            ),
            "delta_low_barrier_ge1_count": int(
                posthoc_arm_states[arm]["low_barrier_ge1_count"]
                - frozen_arm_states[arm]["low_barrier_ge1_count"]
            ),
            "delta_passed_uuids": int(
                posthoc_arm_states[arm]["passed_uuids"] - frozen_arm_states[arm]["passed_uuids"]
            ),
        }
        for arm in arm_order
    }

    # Prefix K=1..4 & coverage audit extracted from frozen decoded JSON
    prefix_coverage_summary: dict[str, Any] = {}
    decoded_arms = v4_decoded_doc.get("arms", {})
    for arm in (baseline_arm, compare_arm):
        arm_block = decoded_arms.get(arm, {})
        mbk = arm_block.get("metrics_by_k", {})
        by_k: dict[str, Any] = {}
        for k_label, kv in sorted(mbk.items()):
            aud = int(kv.get("audited", 0))
            unaud = int(kv.get("unaudited", 0))
            tot = aud + unaud
            by_k[k_label] = {
                "audited": aud,
                "unaudited": unaud,
                "passed": int(kv.get("passed", 0)),
                "rerouted_certified": int(kv.get("rerouted_certified", 0)),
                "ge1_count": int(kv.get("ge1_count", 0)),
                "low_barrier_40_ge1_count": int(kv.get("low_barrier_40_ge1_count", 0)),
                "uuid_coverage_frac": round((aud / float(tot)) if tot > 0 else 0.0, 6),
                "failure_reason_counts": kv.get("failure_reason_counts", {}),
            }
        prefix_coverage_summary[arm] = {
            "frozen_prefix_k_curves": by_k,
            "post_hoc_k4_audited_uuids": posthoc_arm_states[arm]["audited_uuids"],
            "post_hoc_k4_unaudited_uuids": posthoc_arm_states[arm]["unaudited_uuids"],
            "post_hoc_k4_uuid_coverage_frac": posthoc_arm_states[arm]["uuid_audit_coverage_frac"],
        }

    # (d) rdb7_rad_p_000565_0 deep atom-mapping / RMSD / conformer-baseline audit
    focus_000565_audit = analyze_focus_parent_000565(
        focus_parent=focus_parent,
        verdicts_doc=v4_verdicts_doc,
        queue_doc=v4_queue_doc,
        uuid_to_members=uuid_to_members,
    )

    # (e) Quantitative coverage-bias vs complementarity verdict
    coverage_verdict = _synthesize_coverage_vs_complementarity_verdict(
        baseline_arm=baseline_arm,
        compare_arm=compare_arm,
        flip_table=flip_table,
        frozen_contrast=frozen_contrast,
        posthoc_contrast=posthoc_contrast,
    )

    # Channel key audit table (all strictly passed or rerouted verdicts across 40 + 5)
    channel_key_audit = [
        {
            "candidate_uuid": u,
            "reactant_id": str(combined_by_uuid[u].get("reactant_id", "")),
            "source_set": "supplemental" if u in new_by_uuid else "frozen_top40",
            "strict_pass": is_strict_pass_verdict(combined_by_uuid[u]),
            "rerouted_certified": bool(combined_by_uuid[u].get("rerouted_certified")),
            "archived_dft_channel_key": joint_channel_by_uuid[u]["archived_dft_channel_key"],
            "recomputed_joint_channel_key": joint_channel_by_uuid[u]["recomputed_joint_channel_key"],
            "recomputed_joint_channel_display": joint_channel_by_uuid[u]["recomputed_joint_channel_display"],
            "recomputed_from_raw_coords": joint_channel_by_uuid[u]["recomputed_from_raw_coords"],
        }
        for u in sorted(combined_by_uuid.keys())
        if is_strict_pass_verdict(combined_by_uuid[u])
        or bool(combined_by_uuid[u].get("rerouted_certified"))
        or u in new_by_uuid
    ]

    report: dict[str, Any] = {
        "schema": DIAG_SCHEMA,
        "issue": "#17 (V5-1)",
        "scope": (
            "Standalone post-hoc supplemental DFT diagnostic for A_kekule_zs vs H_NFT_D1 discordant "
            "parents and rdb7_rad_p_000565_0 atom-mapping audit. Frozen v4_blind blind-audit "
            "verdicts and decoded archives are strictly preserved immutable."
        ),
        "created_utc": utc_now_iso(),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": safe_git_sha(REPO_ROOT),
        "v4_archive_modified": False,
        "sha256_lock": sha_lock,
        "inputs": {
            "new_verdicts_json": str(new_verdicts_json),
            "new_verdicts_sha256": sha_lock["sha256_actual"],
            "queue_manifest_json": str(queue_manifest_json),
            "queue_manifest_sha256": sha256_file(queue_manifest_json),
            "v4_queue_json": str(v4_queue_json),
            "v4_queue_sha256": sha256_file(v4_queue_json),
            "v4_membership_json": str(v4_membership_json),
            "v4_membership_sha256": sha256_file(v4_membership_json),
            "v4_verdicts_json": str(v4_verdicts_json),
            "v4_verdicts_sha256": sha256_file(v4_verdicts_json),
            "v4_decoded_json": str(v4_decoded_json),
            "v4_decoded_sha256": sha256_file(v4_decoded_json),
        },
        "protocol": {
            "baseline_arm": baseline_arm,
            "compare_arm": compare_arm,
            "low_barrier_kcal": float(low_barrier_kcal),
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_seed": int(bootstrap_seed),
            "supplemental_track": new_verdicts_doc.get("track"),
            "supplemental_method": new_verdicts_doc.get("method"),
            "supplemental_basis": new_verdicts_doc.get("basis"),
            "supplemental_hessian_method": new_verdicts_doc.get("hessian_method"),
            "supplemental_thresholds": new_verdicts_doc.get("thresholds"),
            "supplemental_accounting": new_verdicts_doc.get("accounting"),
            "supplemental_provenance": new_verdicts_doc.get("provenance"),
        },
        "supplemental_verdicts": supplemental_per_uuid,
        "failure_bucket_ledger": failure_ledger,
        "paired_comparison_baseline_vs_compare": {
            "frozen_top40": frozen_contrast,
            "post_hoc_supplemental": posthoc_contrast,
            "per_parent_flip_table": flip_table,
        },
        "all_arms_frozen_vs_post_hoc": all_arms_comparison,
        "channel_key_v4_joint_audit": {
            "n_audited_entries": len(channel_key_audit),
            "n_archived_keys_split_under_joint": len(joint_channel_splits),
            "split_archived_keys": joint_channel_splits,
            "entries": channel_key_audit,
        },
        "focus_parent_000565_audit": focus_000565_audit,
        "prefix_and_coverage_audit": prefix_coverage_summary,
        "coverage_bias_vs_complementarity_verdict": coverage_verdict,
    }

    out_sha = atomic_write_json(out_json, report, write_sha256=True)
    result: dict[str, Any] = {
        "out_json": str(out_json),
        "out_sha256": out_sha,
        "evidence_out": None,
        "evidence_sha256": None,
        "verdict_classification": coverage_verdict["classification"],
        "n_supplemental_passed": failure_ledger["supplemental_only"]["n_verified_one_R"],
        "n_supplemental_total": failure_ledger["supplemental_only"]["n_verdicts"],
    }

    if evidence_out is not None:
        compact = _strip_bulky_coords(report)
        compact["schema"] = COMPACT_EVIDENCE_SCHEMA
        compact["source_full_diag_path"] = str(out_json)
        compact["source_full_diag_sha256"] = out_sha
        ev_sha = atomic_write_json(evidence_out, compact, write_sha256=False)
        result["evidence_out"] = str(evidence_out)
        result["evidence_sha256"] = ev_sha

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    data_dir = default_data_dir()
    v4_dir = data_dir / "v4"
    default_out_dir = data_dir / "v5" / "v5_1_issue17"

    ap = argparse.ArgumentParser(
        description="V5-1 (Issue #17): Post-hoc v4_blind 5-UUID audit queue builder & analyzer."
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    def _add_v4_inputs(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--v4-queue-json",
            type=Path,
            default=v4_dir / "v4_2_blind_queue" / "v4_1_v4blind_dft_queue_anon.json",
        )
        p.add_argument(
            "--v4-membership-json",
            type=Path,
            default=v4_dir / "v4_2_blind_queue" / "v4_1_v4blind_queue_membership_opaque.json",
        )
        p.add_argument(
            "--v4-verdicts-json",
            type=Path,
            default=v4_dir / "v4_2_blind_dft" / "v4_2_anon_verdicts_gpu4pyscf.json",
        )
        p.add_argument(
            "--v4-decoded-json",
            type=Path,
            default=v4_dir / "v4_2_blind_dft" / "v4_2_decoded_v4blind_gpu4pyscf.json",
        )
        p.add_argument("--baseline-arm", type=str, default=DEFAULT_BASELINE_ARM)
        p.add_argument("--compare-arm", type=str, default=DEFAULT_COMPARE_ARM)

    # build-queue
    p_bq = sub.add_parser(
        "build-queue",
        help="Build strictly blinded 5-UUID supplemental audit queue + separate provenance manifest.",
    )
    _add_v4_inputs(p_bq)
    p_bq.add_argument("--v4-anon-dir", type=Path, default=v4_dir / "v4_1_anon_export")
    p_bq.add_argument("--out-dir", type=Path, default=default_out_dir)
    p_bq.add_argument(
        "--target-uuids",
        type=str,
        default=None,
        help="Optional comma-separated dedup candidate_uuids (overrides dynamic discordant discovery).",
    )
    p_bq.add_argument(
        "--verify-expected-uuids",
        dest="verify_expected_uuids",
        action="store_true",
        default=True,
        help="Assert dynamically discovered UUIDs match the 5 canonical #17 UUIDs (default True).",
    )
    p_bq.add_argument(
        "--no-verify-expected-uuids",
        dest="verify_expected_uuids",
        action="store_false",
    )
    p_bq.add_argument("--allow-already-audited", action="store_true", default=False)

    # analyze
    p_an = sub.add_parser(
        "analyze",
        help="Analyze supplemental 5-UUID verdicts + 000565_0 atom-mapping into standalone diagnostic JSON.",
    )
    _add_v4_inputs(p_an)
    p_an.add_argument("--new-verdicts-json", type=Path, required=True)
    p_an.add_argument(
        "--new-verdicts-sha256",
        type=str,
        default=None,
        help="Optional 64-hex SHA-256 or .sha256 sidecar path (defaults to <new-verdicts-json>.sha256).",
    )
    p_an.add_argument(
        "--allow-missing-sha256",
        action="store_true",
        default=False,
        help="Explicitly allow missing SHA-256 sidecar (fail-closed by default).",
    )
    p_an.add_argument(
        "--queue-manifest-json",
        type=Path,
        default=default_out_dir / "v5_1_issue17_queue_manifest.json",
    )
    p_an.add_argument("--out-json", type=Path, default=default_out_dir / "v5_1_issue17_diag.json")
    p_an.add_argument(
        "--evidence-out",
        type=Path,
        default=None,
        help="Optional compact evidence JSON output path (strips raw coordinates for docs/evidence/).",
    )
    p_an.add_argument("--focus-parent", type=str, default=DEFAULT_FOCUS_PARENT)
    p_an.add_argument("--low-barrier-kcal", type=float, default=DEFAULT_LOW_BARRIER_KCAL)
    p_an.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p_an.add_argument("--bootstrap-seed", type=int, default=2026)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.subcommand == "build-queue":
        t_uuids = (
            [tok.strip() for tok in str(args.target_uuids).split(",") if tok.strip()]
            if args.target_uuids is not None
            else None
        )
        exp_uuids: tuple[str, ...] | None = None
        if (
            t_uuids is None
            and bool(args.verify_expected_uuids)
            and str(args.baseline_arm) == DEFAULT_BASELINE_ARM
            and str(args.compare_arm) == DEFAULT_COMPARE_ARM
        ):
            exp_uuids = DEFAULT_TARGET_UUIDS

        res = build_issue17_queue(
            v4_queue_json=args.v4_queue_json,
            v4_membership_json=args.v4_membership_json,
            v4_verdicts_json=args.v4_verdicts_json,
            v4_decoded_json=args.v4_decoded_json,
            v4_anon_dir=args.v4_anon_dir,
            out_dir=args.out_dir,
            baseline_arm=str(args.baseline_arm),
            compare_arm=str(args.compare_arm),
            target_uuids=t_uuids,
            expected_uuids=exp_uuids,
            allow_already_audited=bool(args.allow_already_audited),
        )
        print(json.dumps(sanitize_json_obj(res), indent=2, allow_nan=False))
        return 0

    if args.subcommand == "analyze":
        res = analyze_issue17_posthoc(
            new_verdicts_json=args.new_verdicts_json,
            new_verdicts_sha256=args.new_verdicts_sha256,
            allow_missing_sha256=bool(args.allow_missing_sha256),
            queue_manifest_json=args.queue_manifest_json,
            v4_queue_json=args.v4_queue_json,
            v4_membership_json=args.v4_membership_json,
            v4_verdicts_json=args.v4_verdicts_json,
            v4_decoded_json=args.v4_decoded_json,
            out_json=args.out_json,
            evidence_out=args.evidence_out,
            baseline_arm=str(args.baseline_arm),
            compare_arm=str(args.compare_arm),
            focus_parent=str(args.focus_parent),
            low_barrier_kcal=float(args.low_barrier_kcal),
            bootstrap_resamples=int(args.bootstrap_resamples),
            bootstrap_seed=int(args.bootstrap_seed),
        )
        print(json.dumps(sanitize_json_obj(res), indent=2, allow_nan=False))
        return 0

    raise ValueError(f"Unsupported subcommand: {args.subcommand!r}")


if __name__ == "__main__":
    raise SystemExit(main())
