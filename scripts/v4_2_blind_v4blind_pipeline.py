#!/usr/bin/env python3
"""V4-2: Blinded v4_blind DFT queue builder and fail-closed SHA-256-locked decoder.

Provides two isolated subcommands for Issue #12 / V4-2 blinded hybrid-DFT auditing of
the frozen 35-parent ``v4_blind`` open-shell radical split:

1. ``build-queue``:
   - Reads strictly anonymized, opaque-token ``v4_blind`` export JSONs produced by
     ``scripts/v4_1_train_and_eval.py`` (``anon_candidates_<split>_<token>.json``).
   - Enforces a fail-closed blinding guard refusing any ``mapping_key`` / ``arm_mapping``
     path or arm-identifying JSON keys (``arm``, ``arm_name``, ``label``, ``tag``, etc.)
     or arm/method string tokens.
   - Deduplicates candidates across opaque tokens by ``(reactant_id, canonical_channel_key)``
     and aligned heavy-atom Kabsch TS RMSD ``<= --dedup-rmsd-tol``, picking the lowest
     ``gfn2_grad_rms_eh_bohr`` / lowest ``gfn2_barrier_fwd_kcal`` representative (preferring
     ``stationary_ok=True``) and assigning a deterministic opaque SHA-256 ``candidate_uuid``.
   - Orders candidates with **zero ``K=1`` bias**: ALL ``gfn2_barrier_fwd_kcal <= --low-barrier-max-kcal``
     candidates FIRST (regardless of sample index ``K=1..4``), sorted by
     ``(not stationary_ok, gfn2_barrier_fwd_kcal, candidate_uuid)``, followed by remaining
     ``> --low-barrier-max-kcal`` candidates sorted identically.
   - Writes ``v4_1_v4blind_dft_queue_anon.json`` (+ ``.sha256`` sidecar), 100% compatible
     with ``scripts/v3_2_blind_dft_audit.py --queue-json ... --no-priority-order``, and
     ``v4_1_v4blind_queue_membership_opaque.json`` (+ ``.sha256`` sidecar) with zero arm names.

2. ``decode``:
   - Computes SHA-256 of ``--verdicts-json`` and asserts an exact match to
     ``--verdicts-sha256`` (hex digest or ``.sha256`` sidecar path) **strictly BEFORE**
     opening ANY ``anon_mapping_key_<split>.json`` under ``--runs-dir``.
   - Maps opaque tokens to arm tags, resolves exact per-candidate ``k_index`` from sealed
     mapping keys, and computes per-arm metrics at ``K=1..4`` (strictly separating
     ``passed_full_certification`` vs ``rerouted_certified`` and never merging failure states:
     ``audited``, ``passed``, ``failed``, ``unaudited``, ``budget_exhausted``,
     ``failure_reason_counts``, ``ge1``, ``ge2``, ``uniq_channels``, pre-locked
     ``low_barrier_40_ge1``, ``low_barrier_30_ge1``, ``med_dft_barrier_fwd``).
   - Computes parent-paired bootstrap 95% CIs (10,000 resamples, ``seed=2026``), exact
     two-sided McNemar ``p``, and paired Wilcoxon ``p`` for every arm vs ``--baseline-arm``
     and vs ``Classical_SE_GAD``, plus a per-parent breakdown across all 35 ``v4_blind``
     parents (zero cross-parent conflation).

Strictly torch-free and sets single-threaded OpenMP/BLAS env vars at the top of the file.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
import json
import math
import re
import socket
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from rxnrlvr.data import load_records_npz, validate_manifest_split_role
from rxnrlvr.geometry import kabsch_rmsd
from rxnrlvr.io_utils import (
    assert_no_blind_key_fields,
    assert_not_mapping_key_path as _io_assert_not_mapping_key_path,
    atomic_write_json as _io_atomic_write_json,
    safe_git_sha,
    sanitize_json_obj,
    sha256_bytes,
    sha256_file,
)
from rxnrlvr.rlvr.metrics import (
    exact_mcnemar_pvalue,
    paired_wilcoxon_pvalue,
    parent_grouped_bootstrap,
    wilson_ci,
)

BLIND_QUEUE_SCHEMA = "blind-quantum-audit-queue/v1"
OPAQUE_MEMBERSHIP_SCHEMA = "rxnrlvr-v4-1-queue-membership-opaque/v1"
DECODE_REPORT_SCHEMA = "rxnrlvr-v4-2-blind-decode/v1"

DEFAULT_STATIONARY_GRAD_RMS_TOL = 2.5e-3
DEFAULT_STATIONARY_GRAD_MAX_TOL = 5.0e-3
SEGAD_ARM_NAME = "Classical_SE_GAD"

CANONICAL_V4_ARM_ORDER: tuple[str, ...] = (
    "A_kekule_zs",
    "A_zero_spin",
    "A",
    SEGAD_ARM_NAME,
    "B_v4",
    "D1_v4",
    "G_NFT",
    "H_NFT_D1",
    "H_NFT_D1_spin",
)

# ---------------------------------------------------------------------------
# Strict blinding constants (aligned with v4_1_train_and_eval.py & v3_2_blind_dft_audit.py)
# ---------------------------------------------------------------------------

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("mapping_key", "arm_mapping")

FORBIDDEN_INPUT_KEYS_EXACT: frozenset[str] = frozenset(
    {
        "arm",
        "arms",
        "arm_name",
        "arm_tag",
        "label",
        "tag",
        "method",
        "model",
        "seed",
        "checkpoint",
        "ckpt",
        "source",
        "members",
        "uuid_to_member",
        "uuid_to_members",
        "observed_arms",
        "arm_raw_counts",
        "arm_unique_cluster_counts",
        "mapping_key_path",
        "mapping_key_sha256",
        "anon_queue_sha256",
        "sealed",
    }
)
FORBIDDEN_INPUT_KEY_SUBSTRINGS: tuple[str, ...] = (
    "arm_",
    "_arm",
    "mapping_key",
    "arm_mapping",
    "ckpt",
    "checkpoint",
    "policy",
    "grpo",
    "nft",
    "distill",
    "segad",
    "provenance",
    "discovered_by",
    "source_",
)

# Mirrors scripts/v3_2_blind_dft_audit.py candidate/top-level validation rules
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
        "arm_name",
        "arm_tag",
        "label",
        "tag",
        "members",
        "uuid_to_members",
        "checkpoint",
        "checkpoint_path",
        "checkpoint_sha256",
    }
)
AUDIT_FORBIDDEN_CAND_KEY_RE = re.compile(
    r"(?:^|_)(?:arm|arms|ckpt|checkpoint|checkpoints|method|model|policy|provenance|seed|members|mapping|label|tag)(?:$|_)"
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

FORBIDDEN_VALUE_TOKENS: tuple[str, ...] = (
    "classical_se_gad",
    "segad",
    "se_gad",
    "frozen_sft",
    "pure_flow_grpo",
    "pure_diffusionnft",
    "diffusionnft",
    "flow_grpo",
    "grpo",
    "distill",
    "factorized",
    "rxnrlvr",
    "a_kekule_zs",
    "kekule_zs",
    "zero_spin",
    "d1_v4",
    "b_v4",
    "g_nft",
    "h_nft_d1",
    "h_nft_d1_spin",
    "h_nft",
)
FORBIDDEN_TOKEN_WORD_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:arm|arms|label|tag|method|seed|sft|rlvr|ckpt|checkpoint)(?:$|[^a-z0-9])"
)
SINGLE_ARM_LETTERS: frozenset[str] = frozenset({"A", "B", "C", "D", "E", "F", "G", "H"})
_HEX_RE = re.compile(r"^[0-9a-f]{8,64}$")
_CHAN_KEY_RE = re.compile(r"^(?:chan_)?[0-9a-f]{8,64}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_WL_DISPLAY_RE = re.compile(r"^WL\d+:", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Basic I/O, hashing, and strict RFC-8259 JSON helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    return sha256_file(path)


def _git_sha(repo_root: Path) -> str:
    return safe_git_sha(repo_root)


def _derive_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy scalars / NaN / Inf to strict RFC-8259 JSON (bool before int)."""
    return sanitize_json_obj(obj)


def atomic_write_json(path: Path, payload: Any, *, write_sha256: bool = False) -> str:
    """Atomically write strict RFC-8259 JSON (``allow_nan=False``) and return SHA-256 hex."""
    return _io_atomic_write_json(path, payload, write_sha256=write_sha256)


def write_sha256_sidecar(target_path: Path, digest: str) -> Path:
    sidecar = Path(f"{target_path}.sha256")
    tmp = sidecar.with_name(f".{sidecar.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    try:
        with tmp.open("wb") as fh:
            fh.write(f"{digest}  {target_path.name}\n".encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, sidecar)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return sidecar


def read_sha256_sidecar(sidecar: Path) -> str:
    text = sidecar.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty SHA-256 sidecar file: {sidecar}")
    token = text.split()[0].strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError(f"Malformed SHA-256 digest {token!r} in sidecar {sidecar}")
    return token


def resolve_expected_sha256(spec: str) -> tuple[str, str]:
    """Parse ``--verdicts-sha256`` as either a 64-char hex digest or a path to a ``.sha256`` file."""
    raw = str(spec).strip()
    if not raw:
        raise ValueError("--verdicts-sha256 must be a non-empty 64-hex digest or .sha256 path")
    if re.fullmatch(r"[0-9a-fA-F]{64}", raw):
        return raw.lower(), "literal_hex"
    p = Path(raw)
    if p.is_file():
        return read_sha256_sidecar(p), f"sidecar:{p}"
    raise ValueError(
        f"Invalid --verdicts-sha256 {spec!r}: expected a 64-char hex SHA-256 digest "
        "or an existing .sha256 lockfile path."
    )


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _safe_float_for_sort(val: Any, default: float = float("inf")) -> float:
    fv = _finite_float_or_none(val)
    return fv if fv is not None else default


# ---------------------------------------------------------------------------
# Strict blinding validation helpers
# ---------------------------------------------------------------------------


def assert_path_not_mapping_key(path: Path) -> None:
    """Refuse any path whose name or resolved name contains ``mapping_key`` or ``arm_mapping``."""
    _io_assert_not_mapping_key_path(path, context="v4_2_blind_v4blind_pipeline")


def assert_opaque_token_clean(token: str, *, source_path: Path) -> None:
    """Verify the filename token is opaque and contains no arm/method identifiers."""
    tok = str(token).strip()
    if not tok:
        raise ValueError(f"Blinding violation: empty opaque token in {source_path}")
    low = tok.lower()
    if len(tok) == 1 and tok.upper() in SINGLE_ARM_LETTERS:
        raise ValueError(f"Blinding violation: single-letter arm token {tok!r} in {source_path}")
    for bad in FORBIDDEN_PATH_TOKENS:
        if bad in low:
            raise ValueError(f"Blinding violation: forbidden path token {bad!r} in token {tok!r} ({source_path})")
    for bad in FORBIDDEN_VALUE_TOKENS:
        if bad in low:
            raise ValueError(f"Blinding violation: forbidden arm/method token {bad!r} in token {tok!r} ({source_path})")
    m = FORBIDDEN_TOKEN_WORD_RE.search(low)
    if m is not None:
        raise ValueError(f"Blinding violation: forbidden identifier {m.group(0)!r} in token {tok!r} ({source_path})")


def assert_anon_json_clean(
    payload: Any,
    *,
    context: str,
    allow_membership_keys: bool = False,
) -> None:
    """Recursively verify a JSON payload contains ZERO arm/label/mapping keys or arm tokens."""
    if not allow_membership_keys:
        assert_no_blind_key_fields(payload, context=context)
    violations: list[str] = []

    def _walk(obj: Any, path: str, field_name: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                kl = ks.lower()
                if allow_membership_keys and kl in {"source_candidate_uuid", "token_files", "token_to_members"}:
                    _walk(v, f"{path}.{ks}", ks)
                    continue
                if kl in FORBIDDEN_INPUT_KEYS_EXACT:
                    violations.append(f"forbidden key {ks!r} at {path}")
                else:
                    for sub in FORBIDDEN_INPUT_KEY_SUBSTRINGS:
                        if sub in kl:
                            violations.append(f"forbidden key substring {sub!r} in {ks!r} at {path}")
                            break
                _walk(v, f"{path}.{ks}", ks)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{path}[{i}]", field_name)
        elif isinstance(obj, str):
            val = obj.strip()
            vl = val.lower()
            is_hash = field_name in ("candidate_uuid", "source_candidate_uuid", "canonical_channel_key", "channel_key", "anon_sha256", "queue_sha256") and (
                bool(_HEX_RE.match(val)) or bool(_CHAN_KEY_RE.match(val)) or bool(_UUID_RE.match(val))
            )
            is_wl = field_name == "channel_display" and bool(_WL_DISPLAY_RE.match(val))
            is_schema = field_name == "schema"
            if is_hash or is_wl or is_schema:
                return
            if len(val) == 1 and val.upper() in SINGLE_ARM_LETTERS:
                violations.append(f"standalone arm letter {val!r} at {path}")
            for tok in FORBIDDEN_VALUE_TOKENS:
                if tok in vl:
                    violations.append(f"forbidden arm/method token {tok!r} in {val!r} at {path}")
                    break

    _walk(payload, "$", "")
    if violations:
        sample = "\n".join(f"  - {v}" for v in violations[:15])
        raise ValueError(f"Blinding violation in {context} ({len(violations)} issue(s)):\n{sample}")


def assert_queue_compatible_with_audit(queue_payload: dict[str, Any]) -> None:
    """Fail-closed check that ``queue_payload`` matches ``v3_2_blind_dft_audit.py`` schema & guards."""
    if queue_payload.get("schema") != BLIND_QUEUE_SCHEMA:
        raise ValueError(f"Queue schema must be {BLIND_QUEUE_SCHEMA!r}, got {queue_payload.get('schema')!r}")
    bad_top = sorted(AUDIT_FORBIDDEN_TOP_KEYS.intersection(queue_payload.keys()))
    if bad_top:
        raise ValueError(f"Queue contains forbidden top-level keys for audit: {bad_top}")
    cands = queue_payload.get("candidates")
    if not isinstance(cands, list):
        raise ValueError("Queue 'candidates' must be a list")
    seen: set[str] = set()
    for idx, c in enumerate(cands):
        if not isinstance(c, dict):
            raise ValueError(f"Queue candidate[{idx}] is not a dict")
        bad_c = sorted(
            str(k)
            for k in c.keys()
            if (
                str(k).lower() in AUDIT_FORBIDDEN_CAND_KEYS
                or AUDIT_FORBIDDEN_CAND_KEY_RE.search(str(k).lower()) is not None
                or any(sub in str(k).lower() for sub in AUDIT_FORBIDDEN_CAND_SUBSTRINGS)
            )
        )
        if bad_c:
            raise ValueError(f"Queue candidate[{idx}] has forbidden audit keys: {bad_c}")
        u = c.get("candidate_uuid")
        if not isinstance(u, str) or not u.strip():
            raise ValueError(f"Queue candidate[{idx}] missing candidate_uuid")
        if u in seen:
            raise ValueError(f"Duplicate candidate_uuid {u!r} in queue")
        seen.add(u)
        charge = c.get("charge")
        uhf = c.get("uhf")
        if not isinstance(charge, (int, float)) or isinstance(charge, bool) or not math.isfinite(float(charge)):
            raise ValueError(f"Queue candidate {u} missing explicit finite numeric 'charge'")
        if not isinstance(uhf, int) or isinstance(uhf, bool) or uhf < 0:
            raise ValueError(f"Queue candidate {u} missing explicit non-negative integer 'uhf'")
        for req in ("atomic_numbers", "r_coords_ang", "ts_coords_ang"):
            if c.get(req) is None:
                raise ValueError(f"Queue candidate {u} missing required field {req!r}")


# ---------------------------------------------------------------------------
# Geometry, canonical digest, and deduplication helpers
# ---------------------------------------------------------------------------


def _centered_coord_digest(coords: np.ndarray) -> str:
    arr = np.asarray(coords, dtype=np.float64)
    if arr.size == 0:
        return hashlib.sha256(b"").hexdigest()
    c = arr - arr.mean(axis=0, keepdims=True)
    q = np.round(c, 6)
    q[q == 0.0] = 0.0
    return hashlib.sha256(q.tobytes()).hexdigest()


def _e3_invariant_coord_digest(coords: np.ndarray) -> str:
    arr = np.asarray(coords, dtype=np.float64)
    n = arr.shape[0]
    dists: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(arr[i] - arr[j])))
    dists.sort()
    q = np.round(np.asarray(dists, dtype=np.float64), 6)
    q[q == 0.0] = 0.0
    return hashlib.sha256(q.tobytes()).hexdigest()


def aligned_heavy_atom_ts_rmsd(
    atomic_numbers: np.ndarray,
    ts_a: np.ndarray,
    ts_b: np.ndarray,
    *,
    allow_improper_reflection: bool = False,
) -> float:
    """Compute aligned heavy-atom (``Z > 1``) Kabsch TS RMSD (falls back to all atoms if ``< 3`` heavy)."""
    z = np.asarray(atomic_numbers, dtype=np.int32)
    a = np.asarray(ts_a, dtype=np.float64)
    b = np.asarray(ts_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(z) != a.shape[0]:
        return float("inf")
    heavy = z > 1
    if int(np.sum(heavy)) >= 3:
        a_sel = a[heavy]
        b_sel = b[heavy]
    else:
        a_sel = a
        b_sel = b
    r_val = float(kabsch_rmsd(a_sel, b_sel))
    if allow_improper_reflection:
        r_ref = float(kabsch_rmsd(-a_sel, b_sel))
        if r_ref < r_val:
            r_val = r_ref
    return r_val


def deterministic_candidate_uuid(
    *,
    reactant_id: str,
    canonical_channel_key: str,
    atomic_numbers: list[int],
    charge: float,
    uhf: int,
    r_coords_ang: np.ndarray,
    ts_coords_ang: np.ndarray,
) -> str:
    """Compute deterministic opaque SHA-256 ``candidate_uuid`` from canonical coords + electronic state."""
    r_c = np.asarray(r_coords_ang, dtype=np.float64)
    r_c = r_c - r_c.mean(axis=0, keepdims=True)
    ts_c = np.asarray(ts_coords_ang, dtype=np.float64)
    ts_c = ts_c - ts_c.mean(axis=0, keepdims=True)
    r_q = np.round(r_c, 5)
    ts_q = np.round(ts_c, 5)
    r_q[r_q == 0.0] = 0.0
    ts_q[ts_q == 0.0] = 0.0
    payload = {
        "reactant_id": str(reactant_id),
        "canonical_channel_key": str(canonical_channel_key),
        "atomic_numbers": [int(v) for v in atomic_numbers],
        "charge": round(float(charge), 4),
        "uhf": int(uhf),
        "r_coords_centered_ang_1e5": r_q.tolist(),
        "ts_coords_centered_ang_1e5": ts_q.tolist(),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def infer_stationary_ok(
    cand: dict[str, Any],
    *,
    grad_rms_tol: float = DEFAULT_STATIONARY_GRAD_RMS_TOL,
    grad_max_tol: float = DEFAULT_STATIONARY_GRAD_MAX_TOL,
) -> bool:
    """Return explicit ``stationary_ok`` if present, else compute from GFN2 gradient thresholds."""
    raw = cand.get("stationary_ok")
    if isinstance(raw, bool):
        return raw
    grms = _finite_float_or_none(cand.get("gfn2_grad_rms_eh_bohr"))
    if grms is None:
        grms = _finite_float_or_none(cand.get("gfn2_grad_rms"))
    if grms is None or grms > float(grad_rms_tol):
        return False
    gmax = _finite_float_or_none(cand.get("gfn2_grad_max_eh_bohr"))
    if gmax is None:
        gmax = _finite_float_or_none(cand.get("gfn2_grad_max"))
    if gmax is not None and gmax > float(grad_max_tol):
        return False
    return True


def _normalize_input_candidate(
    raw: dict[str, Any],
    *,
    token: str,
    idx_in_file: int,
    stationary_grad_rms_tol: float,
    stationary_grad_max_tol: float,
) -> dict[str, Any]:
    """Normalize a candidate from ``v4_1_train_and_eval.py`` anon export format."""
    if not isinstance(raw, dict):
        raise ValueError(f"Token {token!r} candidate[{idx_in_file}] is not a JSON object")

    rid = raw.get("reactant_id")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError(f"Token {token!r} candidate[{idx_in_file}] missing non-empty 'reactant_id'")

    z_raw = raw.get("atomic_numbers")
    if z_raw is None:
        z_raw = raw.get("z")
    if not isinstance(z_raw, list) or len(z_raw) == 0:
        raise ValueError(f"Token {token!r} candidate[{idx_in_file}] missing 'atomic_numbers'/'z'")
    z_list = [int(v) for v in z_raw]
    n_atoms = len(z_list)

    charge_raw = raw.get("charge")
    uhf_raw = raw.get("uhf")
    if not isinstance(charge_raw, (int, float)) or isinstance(charge_raw, bool) or not math.isfinite(float(charge_raw)):
        raise ValueError(
            f"Token {token!r} candidate[{idx_in_file}] missing explicit finite numeric 'charge' (got {charge_raw!r})"
        )
    if not isinstance(uhf_raw, int) or isinstance(uhf_raw, bool) or uhf_raw < 0:
        raise ValueError(
            f"Token {token!r} candidate[{idx_in_file}] missing explicit non-negative int 'uhf' (got {uhf_raw!r})"
        )
    charge = float(charge_raw)
    uhf = int(uhf_raw)

    r_raw = raw.get("r_coords_ang")
    ts_raw = raw.get("ts_coords_ang")
    if r_raw is None or ts_raw is None:
        raise ValueError(f"Token {token!r} candidate[{idx_in_file}] missing 'r_coords_ang' or 'ts_coords_ang'")
    r_arr = np.asarray(r_raw, dtype=np.float64)
    ts_arr = np.asarray(ts_raw, dtype=np.float64)
    if r_arr.shape != (n_atoms, 3) or not np.all(np.isfinite(r_arr)):
        raise ValueError(f"Token {token!r} candidate[{idx_in_file}] invalid r_coords_ang shape {r_arr.shape}")
    if ts_arr.shape != (n_atoms, 3) or not np.all(np.isfinite(ts_arr)):
        raise ValueError(f"Token {token!r} candidate[{idx_in_file}] invalid ts_coords_ang shape {ts_arr.shape}")

    p_raw = raw.get("p_coords_ang")
    p_list: list[list[float]] | None = None
    if p_raw is not None:
        p_arr = np.asarray(p_raw, dtype=np.float64)
        if p_arr.shape != (n_atoms, 3) or not np.all(np.isfinite(p_arr)):
            raise ValueError(f"Token {token!r} candidate[{idx_in_file}] invalid p_coords_ang shape {p_arr.shape}")
        p_list = p_arr.tolist()

    chan_key = raw.get("canonical_channel_key")
    if not isinstance(chan_key, str) or not chan_key.strip():
        chan_key = raw.get("channel_key")
    if not isinstance(chan_key, str) or not chan_key.strip():
        raise ValueError(
            f"Token {token!r} candidate[{idx_in_file}] missing 'canonical_channel_key'/'channel_key'"
        )

    v1_mw = raw.get("v1_mw_unit")
    if v1_mw is None:
        v1_mw = raw.get("v1_unit")

    grms = _finite_float_or_none(raw.get("gfn2_grad_rms_eh_bohr"))
    if grms is None:
        grms = _finite_float_or_none(raw.get("gfn2_grad_rms"))
    gmax = _finite_float_or_none(raw.get("gfn2_grad_max_eh_bohr"))
    if gmax is None:
        gmax = _finite_float_or_none(raw.get("gfn2_grad_max"))

    bar_fwd = _finite_float_or_none(raw.get("gfn2_barrier_fwd_kcal"))
    bar_rev = _finite_float_or_none(raw.get("gfn2_barrier_rev_kcal"))

    k_idx_raw = raw.get("k_idx")
    if k_idx_raw is None:
        k_idx_raw = raw.get("sample_idx")
    k_idx: int | None = None
    if k_idx_raw is not None:
        if isinstance(k_idx_raw, bool) or not isinstance(k_idx_raw, int) or k_idx_raw < 0:
            raise ValueError(f"Token {token!r} candidate[{idx_in_file}] invalid k_idx/sample_idx {k_idx_raw!r}")
        k_idx = int(k_idx_raw)

    src_uuid_raw = raw.get("candidate_uuid")
    src_uuid = str(src_uuid_raw).strip() if isinstance(src_uuid_raw, str) and src_uuid_raw.strip() else None

    stat_ok = infer_stationary_ok(
        raw,
        grad_rms_tol=stationary_grad_rms_tol,
        grad_max_tol=stationary_grad_max_tol,
    )

    return {
        "token": token,
        "source_candidate_uuid": src_uuid,
        "k_idx": k_idx,
        "reactant_id": rid.strip(),
        "atomic_numbers": z_list,
        "n_atoms": n_atoms,
        "charge": charge,
        "uhf": uhf,
        "multiplicity": uhf + 1,
        "r_coords_ang": r_arr,
        "ts_coords_ang": ts_arr,
        "p_coords_ang": p_list,
        "b_r": raw.get("b_r"),
        "canonical_channel_key": chan_key.strip(),
        "channel_display": raw.get("channel_display"),
        "b_p_discovered": raw.get("b_p_discovered"),
        "delta_b_discovered": raw.get("delta_b_discovered"),
        "v1_mw_unit": v1_mw,
        "v1_cart_unit": raw.get("v1_cart_unit"),
        "mode_metric": str(raw.get("mode_metric") or "mass_weighted"),
        "gfn2_barrier_fwd_kcal": bar_fwd,
        "gfn2_barrier_rev_kcal": bar_rev,
        "gfn2_energy_eh": _finite_float_or_none(raw.get("gfn2_energy_eh")),
        "gfn2_nu1_cm1": _finite_float_or_none(raw.get("gfn2_nu1_cm1")),
        "gfn2_nu2_cm1": _finite_float_or_none(raw.get("gfn2_nu2_cm1")),
        "gfn2_grad_rms_eh_bohr": grms,
        "gfn2_grad_max_eh_bohr": gmax,
        "gfn2_spin_contamination": _finite_float_or_none(raw.get("gfn2_spin_contamination")),
        "stationary_ok": bool(stat_ok),
    }


# ---------------------------------------------------------------------------
# Subcommand 1: build-queue
# ---------------------------------------------------------------------------


def discover_anon_exports(anon_dir: Path, split_name: str) -> list[tuple[str, Path]]:
    """Discover opaque-token export JSONs for ``split_name`` under ``anon_dir`` with strict blinding."""
    assert_path_not_mapping_key(anon_dir)
    if not anon_dir.is_dir():
        raise FileNotFoundError(f"--anon-dir does not exist or is not a directory: {anon_dir}")

    # Fail-closed scan of ALL files in anon_dir so no mapping_key file can sit alongside exports.
    for entry in sorted(anon_dir.iterdir()):
        assert_path_not_mapping_key(entry)

    prefix = f"anon_candidates_{split_name}_"
    matched: list[tuple[str, Path]] = []
    seen_tokens: set[str] = set()
    for p in sorted(anon_dir.glob(f"{prefix}*.json")):
        if not p.is_file():
            continue
        assert_path_not_mapping_key(p)
        token = p.stem[len(prefix) :]
        assert_opaque_token_clean(token, source_path=p)
        if token in seen_tokens:
            raise ValueError(f"Duplicate opaque token {token!r} in {anon_dir}")
        seen_tokens.add(token)
        matched.append((token, p))

    if not matched:
        raise FileNotFoundError(
            f"No opaque-token export files matching '{prefix}*.json' found in {anon_dir}"
        )
    return matched


def build_blind_queue(
    *,
    anon_dir: Path,
    split_name: str,
    out_dir: Path,
    dedup_rmsd_tol: float = 0.05,
    low_barrier_max_kcal: float = 40.0,
    max_queue: int = 64,
    stationary_grad_rms_tol: float = DEFAULT_STATIONARY_GRAD_RMS_TOL,
    stationary_grad_max_tol: float = DEFAULT_STATIONARY_GRAD_MAX_TOL,
    allow_improper_reflection: bool = False,
    prefix_freeze: bool = True,
    dedup_scope: str = "auto",
) -> dict[str, Any]:
    """Build strictly blinded, zero-``K=1``-bias DFT audit queue and opaque token membership.

    Prefix-freeze invariant (PR #15 P0-2):
    - When ``prefix_freeze=True`` (default), candidates are processed strictly in ascending
      ``k_idx`` order so a later ``K=4`` proposal NEVER retroactively replaces an earlier
      ``K=1/2`` cluster representative.
    - ``dedup_scope="per_token"`` (automatically enabled under ``dedup_scope="auto"`` whenever
      candidates carry ``k_idx``) freezes each ``(token, reactant_id, cluster)`` representative
      independently per opaque token so another arm's lower-gradient geometry NEVER replaces
      an earlier representative.
    """
    if not (math.isfinite(float(dedup_rmsd_tol)) and float(dedup_rmsd_tol) > 0.0):
        raise ValueError(f"--dedup-rmsd-tol must be finite and > 0, got {dedup_rmsd_tol!r}")
    if not math.isfinite(float(low_barrier_max_kcal)):
        raise ValueError(f"--low-barrier-max-kcal must be finite, got {low_barrier_max_kcal!r}")
    scope_req = str(dedup_scope).lower().strip()
    if scope_req not in ("auto", "per_token", "cross_token"):
        raise ValueError(
            f"Unknown dedup_scope {dedup_scope!r}; expected 'auto', 'per_token', or 'cross_token'."
        )

    exports = discover_anon_exports(anon_dir, split_name)
    token_files_meta: dict[str, dict[str, Any]] = {}
    all_raw: list[dict[str, Any]] = []

    for token, fp in exports:
        raw_bytes = fp.read_bytes()
        sha = sha256_bytes(raw_bytes)
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Export file {fp} must be a JSON object")
        assert_anon_json_clean(data, context=str(fp))
        cands = data.get("candidates")
        if not isinstance(cands, list):
            raise ValueError(f"Export file {fp} missing 'candidates' list")
        token_files_meta[token] = {
            "anon_file": fp.name,
            "anon_sha256": sha,
            "n_raw_candidates": len(cands),
        }
        for idx, c in enumerate(cands):
            all_raw.append(
                _normalize_input_candidate(
                    c,
                    token=token,
                    idx_in_file=idx,
                    stationary_grad_rms_tol=stationary_grad_rms_tol,
                    stationary_grad_max_tol=stationary_grad_max_tol,
                )
            )

    if bool(prefix_freeze):
        missing_k_tokens = sorted({str(rec["token"]) for rec in all_raw if rec["k_idx"] is None})
        if missing_k_tokens:
            raise ValueError(
                f"prefix_freeze=True requires explicit 'k_idx' (or 'sample_idx') on every candidate "
                f"to enforce sequential prefix-K freezing, but missing in token(s) {missing_k_tokens[:5]}. "
                "Export candidates with updated scripts/v4_1_train_and_eval.py or pass --no-prefix-freeze "
                "only for legacy exports lacking k_idx."
            )
    if scope_req == "auto":
        eff_dedup_scope = "per_token" if bool(prefix_freeze) else "cross_token"
    else:
        eff_dedup_scope = scope_req

    # Sort deterministically using strictly token-free physics keys (with prefix K first when
    # prefix_freeze=True) so earlier-K representatives are frozen sequentially and never
    # retroactively replaced by later-K proposals, while remaining invariant to token names
    # and input file ordering.
    indexed: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for rec in all_raw:
        ts_arr = rec["ts_coords_ang"]
        k_sort = int(rec["k_idx"]) if (bool(prefix_freeze) and rec["k_idx"] is not None) else 10**9
        sort_key = (
            rec["reactant_id"],
            rec["canonical_channel_key"],
            k_sort,
            0 if rec["stationary_ok"] else 1,
            _safe_float_for_sort(rec["gfn2_grad_rms_eh_bohr"], float("inf")),
            _safe_float_for_sort(rec["gfn2_barrier_fwd_kcal"], float("inf")),
            _safe_float_for_sort(rec["gfn2_nu1_cm1"], 0.0),
            _e3_invariant_coord_digest(ts_arr),
            _centered_coord_digest(ts_arr),
        )
        indexed.append((sort_key, rec))
    indexed.sort(key=lambda pair: pair[0])

    # Greedy sequential deduplication:
    # - per_token: within (token, reactant_id, canonical_channel_key) -> strict per-arm/prefix freeze
    # - cross_token: within (reactant_id, canonical_channel_key) -> sequential by k_sort then grad
    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    clusters: list[dict[str, Any]] = []
    for _sk, rec in indexed:
        bkey: tuple[str, ...] = (
            (rec["token"], rec["reactant_id"], rec["canonical_channel_key"])
            if eff_dedup_scope == "per_token"
            else (rec["reactant_id"], rec["canonical_channel_key"])
        )
        b_list = buckets.setdefault(bkey, [])
        z_arr = np.asarray(rec["atomic_numbers"], dtype=np.int32)
        ts_arr = rec["ts_coords_ang"]

        matched: dict[str, Any] | None = None
        matched_rmsd = 0.0
        for cl in b_list:
            r_val = aligned_heavy_atom_ts_rmsd(
                z_arr,
                ts_arr,
                cl["rep"]["ts_coords_ang"],
                allow_improper_reflection=allow_improper_reflection,
            )
            if r_val <= float(dedup_rmsd_tol):
                matched = cl
                matched_rmsd = r_val
                break

        mem_rec = {
            "token": rec["token"],
            "source_candidate_uuid": rec["source_candidate_uuid"],
            "reactant_id": rec["reactant_id"],
            "canonical_channel_key": rec["canonical_channel_key"],
            "k_idx": rec["k_idx"],
            "gfn2_barrier_fwd_kcal": rec["gfn2_barrier_fwd_kcal"],
            "gfn2_grad_rms_eh_bohr": rec["gfn2_grad_rms_eh_bohr"],
            "stationary_ok": bool(rec["stationary_ok"]),
            "rmsd_to_rep_ang": float(matched_rmsd if matched is not None else 0.0),
            "is_representative": matched is None,
        }
        if matched is None:
            cl_new = {
                "rep": rec,
                "members": [mem_rec],
            }
            b_list.append(cl_new)
            clusters.append(cl_new)
        else:
            matched["members"].append(mem_rec)

    # Assign deterministic opaque SHA-256 candidate_uuid per cluster.
    used_uuids: set[str] = set()
    for cl in clusters:
        rep = cl["rep"]
        base_uuid = deterministic_candidate_uuid(
            reactant_id=rep["reactant_id"],
            canonical_channel_key=rep["canonical_channel_key"],
            atomic_numbers=rep["atomic_numbers"],
            charge=rep["charge"],
            uhf=rep["uhf"],
            r_coords_ang=rep["r_coords_ang"],
            ts_coords_ang=rep["ts_coords_ang"],
        )
        cuuid = base_uuid
        ctr = 1
        while cuuid in used_uuids:
            cuuid = hashlib.sha256(f"{base_uuid}:{ctr}".encode("utf-8")).hexdigest()[:32]
            ctr += 1
        used_uuids.add(cuuid)
        cl["candidate_uuid"] = cuuid

    # Zero-K=1-bias ordering:
    # Tier 0: ALL gfn2_barrier_fwd_kcal <= low_barrier_max_kcal FIRST (regardless of K=1..4!)
    # Tier 1: remaining (> low_barrier_max_kcal or missing)
    # Within each tier: (not stationary_ok, gfn2_barrier_fwd_kcal, candidate_uuid)
    def _queue_sort_key(cl: dict[str, Any]) -> tuple[int, int, float, str]:
        rep = cl["rep"]
        bar = _safe_float_for_sort(rep["gfn2_barrier_fwd_kcal"], float("inf"))
        is_low = math.isfinite(bar) and bar <= float(low_barrier_max_kcal)
        stat_key = 0 if rep["stationary_ok"] else 1
        return (0 if is_low else 1, stat_key, bar, str(cl["candidate_uuid"]))

    clusters.sort(key=_queue_sort_key)

    eff_max = int(max_queue) if (max_queue is not None and int(max_queue) > 0) else len(clusters)
    selected_clusters = clusters[:eff_max]
    rank_by_uuid: dict[str, int] = {
        str(cl["candidate_uuid"]): rank for rank, cl in enumerate(selected_clusters)
    }

    queue_candidates: list[dict[str, Any]] = []
    reactants_in_queue: set[str] = set()
    n_low_in_queue = 0
    for rank, cl in enumerate(selected_clusters):
        rep = cl["rep"]
        cuuid = str(cl["candidate_uuid"])
        reactants_in_queue.add(rep["reactant_id"])
        bar = _safe_float_for_sort(rep["gfn2_barrier_fwd_kcal"], float("inf"))
        if math.isfinite(bar) and bar <= float(low_barrier_max_kcal):
            n_low_in_queue += 1

        # Explicitly omit k_min_first_seen so v3_2_blind_dft_audit.py cannot re-introduce K=1 bias
        # even if invoked with default --priority-order; passing --no-priority-order preserves
        # exact (tier <= low_barrier, not stationary_ok, barrier, uuid) rank order.
        cand_obj: dict[str, Any] = {
            "candidate_uuid": cuuid,
            "reactant_id": rep["reactant_id"],
            "atomic_numbers": rep["atomic_numbers"],
            "n_atoms": int(rep["n_atoms"]),
            "charge": float(rep["charge"]),
            "uhf": int(rep["uhf"]),
            "multiplicity": int(rep["multiplicity"]),
            "r_coords_ang": rep["r_coords_ang"].tolist(),
            "ts_coords_ang": rep["ts_coords_ang"].tolist(),
            "p_coords_ang": rep["p_coords_ang"],
            "b_r": rep["b_r"],
            "canonical_channel_key": rep["canonical_channel_key"],
            "channel_display": rep["channel_display"],
            "b_p_discovered": rep["b_p_discovered"],
            "delta_b_discovered": rep["delta_b_discovered"],
            "v1_mw_unit": rep["v1_mw_unit"],
            "v1_cart_unit": rep["v1_cart_unit"],
            "mode_metric": rep["mode_metric"],
            "gfn2_barrier_fwd_kcal": rep["gfn2_barrier_fwd_kcal"],
            "gfn2_barrier_rev_kcal": rep["gfn2_barrier_rev_kcal"],
            "gfn2_energy_eh": rep["gfn2_energy_eh"],
            "gfn2_nu1_cm1": rep["gfn2_nu1_cm1"],
            "gfn2_nu2_cm1": rep["gfn2_nu2_cm1"],
            "gfn2_grad_rms_eh_bohr": rep["gfn2_grad_rms_eh_bohr"],
            "gfn2_grad_max_eh_bohr": rep["gfn2_grad_max_eh_bohr"],
            "gfn2_spin_contamination": rep["gfn2_spin_contamination"],
            "stationary_ok": bool(rep["stationary_ok"]),
            "queue_priority_rank": int(rank),
        }
        queue_candidates.append(cand_obj)

    split_slug = "v4blind" if split_name == "v4_blind" else re.sub(r"[^A-Za-z0-9_-]+", "_", split_name)
    queue_path = out_dir / f"v4_1_{split_slug}_dft_queue_anon.json"
    membership_path = out_dir / f"v4_1_{split_slug}_queue_membership_opaque.json"

    n_low_dedup_total = sum(
        1
        for cl in clusters
        if (
            math.isfinite(_safe_float_for_sort(cl["rep"]["gfn2_barrier_fwd_kcal"], float("inf")))
            and _safe_float_for_sort(cl["rep"]["gfn2_barrier_fwd_kcal"], float("inf")) <= float(low_barrier_max_kcal)
        )
    )

    queue_payload: dict[str, Any] = {
        "schema": BLIND_QUEUE_SCHEMA,
        "engine_agnostic": True,
        "split": split_name,
        "units": {
            "coords": "angstrom",
            "energy": "hartree",
            "barrier": "kcal/mol",
            "gradient": "hartree/bohr",
            "frequency": "cm^-1",
            "mode_vector": "mass_weighted_unit",
        },
        "dedup_rmsd_tol_ang": float(dedup_rmsd_tol),
        "dedup_atom_scope": "heavy_atoms_ge3_else_all",
        "dedup_alignment_group": "O(3)" if allow_improper_reflection else "SO(3)",
        "dedup_scope_requested": scope_req,
        "dedup_scope_effective": eff_dedup_scope,
        "prefix_freeze": bool(prefix_freeze),
        "low_barrier_priority_max_kcal": float(low_barrier_max_kcal),
        "queue_ordering": "tier_le_low_barrier_then_stationary_ok_then_gfn2_barrier_fwd_zero_k1_bias",
        "stationary_grad_rms_tol_eh_bohr": float(stationary_grad_rms_tol),
        "stationary_grad_max_tol_eh_bohr": float(stationary_grad_max_tol),
        "n_raw_candidates_total": len(all_raw),
        "n_dedup_candidates_total": len(clusters),
        "n_low_barrier_dedup_total": n_low_dedup_total,
        "max_queue": int(max_queue) if (max_queue is not None and int(max_queue) > 0) else None,
        "n_candidates": len(queue_candidates),
        "n_low_barrier_in_queue": n_low_in_queue,
        "n_reactants": len(reactants_in_queue),
        "candidates": queue_candidates,
    }

    # Fail-closed blinding & audit compatibility assertions BEFORE writing anything to disk.
    assert_anon_json_clean(queue_payload, context=str(queue_path))
    assert_queue_compatible_with_audit(queue_payload)

    queue_sha = atomic_write_json(queue_path, queue_payload, write_sha256=True)
    queue_sha_path = Path(f"{queue_path}.sha256")

    # Build opaque token -> member list (includes both in-queue and truncated candidates so
    # decode can accurately report unaudited counts; ZERO arm names anywhere!).
    token_to_members: dict[str, list[dict[str, Any]]] = {tok: [] for tok, _ in exports}
    for cl in clusters:
        cuuid = str(cl["candidate_uuid"])
        q_rank = rank_by_uuid.get(cuuid)
        in_queue = q_rank is not None
        for m in cl["members"]:
            token_to_members[str(m["token"])].append(
                {
                    "candidate_uuid": cuuid,
                    "source_candidate_uuid": m["source_candidate_uuid"],
                    "reactant_id": m["reactant_id"],
                    "canonical_channel_key": m["canonical_channel_key"],
                    "k_idx": m["k_idx"],
                    "gfn2_barrier_fwd_kcal": m["gfn2_barrier_fwd_kcal"],
                    "gfn2_grad_rms_eh_bohr": m["gfn2_grad_rms_eh_bohr"],
                    "stationary_ok": bool(m["stationary_ok"]),
                    "rmsd_to_rep_ang": float(m["rmsd_to_rep_ang"]),
                    "is_representative": bool(m["is_representative"]),
                    "in_dft_queue": bool(in_queue),
                    "queue_priority_rank": int(q_rank) if q_rank is not None else None,
                }
            )
    for tok in token_to_members:
        token_to_members[tok].sort(
            key=lambda e: (
                e["queue_priority_rank"] if e["queue_priority_rank"] is not None else 10**9,
                e["reactant_id"],
                e["candidate_uuid"],
                e["source_candidate_uuid"] or "",
            )
        )

    membership_payload: dict[str, Any] = {
        "schema": OPAQUE_MEMBERSHIP_SCHEMA,
        "split": split_name,
        "queue_file": queue_path.name,
        "queue_sha256": queue_sha,
        "dedup_rmsd_tol_ang": float(dedup_rmsd_tol),
        "dedup_scope_requested": scope_req,
        "dedup_scope_effective": eff_dedup_scope,
        "prefix_freeze": bool(prefix_freeze),
        "low_barrier_max_kcal": float(low_barrier_max_kcal),
        "max_queue": int(max_queue) if (max_queue is not None and int(max_queue) > 0) else None,
        "n_tokens": len(exports),
        "n_raw_candidates": len(all_raw),
        "n_dedup_candidates": len(clusters),
        "n_low_barrier_dedup": n_low_dedup_total,
        "n_queue_candidates": len(queue_candidates),
        "n_low_barrier_in_queue": n_low_in_queue,
        "token_files": token_files_meta,
        "token_to_members": token_to_members,
        "created_utc": utc_now_iso(),
    }
    assert_anon_json_clean(membership_payload, context=str(membership_path), allow_membership_keys=True)

    membership_sha = atomic_write_json(membership_path, membership_payload, write_sha256=True)
    membership_sha_path = Path(f"{membership_path}.sha256")

    return {
        "queue_path": str(queue_path),
        "queue_sha256": queue_sha,
        "queue_sha256_path": str(queue_sha_path),
        "membership_path": str(membership_path),
        "membership_sha256": membership_sha,
        "membership_sha256_path": str(membership_sha_path),
        "n_tokens": len(exports),
        "n_raw_candidates": len(all_raw),
        "n_dedup_candidates": len(clusters),
        "n_low_barrier_dedup": n_low_dedup_total,
        "n_queue_candidates": len(queue_candidates),
        "n_low_barrier_in_queue": n_low_in_queue,
        "n_reactants_in_queue": len(reactants_in_queue),
        "dedup_scope_effective": eff_dedup_scope,
        "prefix_freeze": bool(prefix_freeze),
    }


# ---------------------------------------------------------------------------
# Subcommand 2: decode (fail-closed SHA-256 lock -> unblind -> metrics & paired stats)
# ---------------------------------------------------------------------------


def _order_v4_arms(arms: set[str], baseline_arm: str) -> list[str]:
    ordered: list[str] = []
    if baseline_arm in arms:
        ordered.append(baseline_arm)
    for a in CANONICAL_V4_ARM_ORDER:
        if a in arms and a not in ordered:
            ordered.append(a)
    for a in sorted(arms):
        if a not in ordered:
            ordered.append(a)
    return ordered


def _paired_bootstrap_ci(
    ref_vals: list[float],
    other_vals: list[float],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Parent-paired bootstrap of ``delta = other - ref`` with 95% and 90% percentile CIs."""
    n = len(ref_vals)
    if n != len(other_vals):
        raise ValueError("Paired lists must have equal length")
    if n == 0:
        return {
            "n_parents": 0,
            "mean_ref": None,
            "mean_other": None,
            "delta": None,
            "ci95": [None, None],
            "ci90": [None, None],
        }
    vr = np.asarray(ref_vals, dtype=np.float64)
    vo = np.asarray(other_vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    diffs = (vo[idx] - vr[idx]).mean(axis=1)
    return {
        "n_parents": n,
        "mean_ref": float(vr.mean()),
        "mean_other": float(vo.mean()),
        "delta": float((vo - vr).mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "ci90": [float(np.percentile(diffs, 5.0)), float(np.percentile(diffs, 95.0))],
    }


def _safe_parent_boot(parent_vals: dict[str, float], *, n_boot: int, seed: int) -> dict[str, Any]:
    if not parent_vals:
        return {"mean": None, "ci95": [None, None], "n_parents": 0}
    return parent_grouped_bootstrap(parent_vals, n_boot=int(n_boot), seed=int(seed))


def _load_parent_universe(split_npz: Path) -> tuple[list[str], dict[str, dict[str, Any]]]:
    if not split_npz.is_file():
        raise FileNotFoundError(f"--split-npz not found: {split_npz}")
    records = load_records_npz(split_npz, require_single_ended=True)
    if not records:
        raise ValueError(f"--split-npz {split_npz} contains 0 records")
    parent_ids: list[str] = []
    meta: dict[str, dict[str, Any]] = {}
    for rec in records:
        rid = str(rec.reaction_id)
        if rid in meta:
            raise ValueError(f"Duplicate reaction_id {rid!r} in {split_npz}")
        parent_ids.append(rid)
        meta[rid] = {
            "reactant_id": rid,
            "formula": str(rec.formula),
            "n_atoms": int(rec.n_atoms),
            "charge": float(rec.charge),
            "uhf": int(rec.uhf),
            "multiplicity": int(rec.uhf) + 1,
        }
    return parent_ids, meta


def _discover_mapping_keys(
    runs_dir: Path,
    split_name: str,
    token_files: dict[str, dict[str, Any]],
    expected_tokens: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Open ``anon_mapping_key_<split>.json`` files ONLY after SHA-256 lock verification."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"--runs-dir does not exist or is not a directory: {runs_dir}")

    key_name = f"anon_mapping_key_{split_name}.json"
    key_paths = sorted(runs_dir.glob(f"*/{key_name}"))
    if not key_paths:
        key_paths = sorted(runs_dir.rglob(key_name))
    if not key_paths:
        raise FileNotFoundError(f"No {key_name!r} files found under {runs_dir}")

    # Index expected tokens by anon_file and anon_sha256 for exact matching.
    file_to_token: dict[str, str] = {}
    sha_to_token: dict[str, str] = {}
    for tok, info in token_files.items():
        if isinstance(info, dict):
            if info.get("anon_file"):
                file_to_token[str(info["anon_file"])] = tok
            if info.get("anon_sha256"):
                sha_to_token[str(info["anon_sha256"]).lower()] = tok

    prefix = f"anon_candidates_{split_name}_"
    token_to_arm_info: dict[str, dict[str, Any]] = {}
    seen_arm_tags: dict[str, Path] = {}
    unused_keys: list[str] = []

    for kp in key_paths:
        key_sha = file_sha256(kp)
        data = json.loads(kp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Mapping key {kp} is not a JSON object")
        key_split = data.get("split")
        if key_split is not None and str(key_split) != split_name:
            raise ValueError(f"Mapping key {kp} has split={key_split!r} != {split_name!r}")

        anon_file_raw = data.get("anon_file")
        anon_fname = Path(str(anon_file_raw)).name if anon_file_raw else ""
        anon_sha = str(data.get("anon_sha256") or "").strip().lower()

        token: str | None = None
        if anon_fname and anon_fname in file_to_token:
            token = file_to_token[anon_fname]
        elif anon_sha and anon_sha in sha_to_token:
            token = sha_to_token[anon_sha]
        elif anon_fname.startswith(prefix) and anon_fname.endswith(".json"):
            token = anon_fname[len(prefix) : -len(".json")]

        if token is None or token not in expected_tokens:
            unused_keys.append(str(kp))
            continue

        # Cross-verify anon_sha256 when recorded in both membership and mapping key.
        tf_info = token_files.get(token, {})
        exp_anon_sha = str(tf_info.get("anon_sha256") or "").strip().lower()
        if exp_anon_sha and anon_sha and anon_sha != exp_anon_sha:
            raise ValueError(
                f"Mapping key {kp} anon_sha256={anon_sha} does not match membership "
                f"anon_sha256={exp_anon_sha} for token {token!r}"
            )

        if token in token_to_arm_info:
            raise ValueError(
                f"Duplicate mapping key for opaque token {token!r}: "
                f"{token_to_arm_info[token]['mapping_key_path']} and {kp}"
            )

        arm_tag_raw = data.get("arm_tag")
        arm_tag = str(arm_tag_raw).strip() if isinstance(arm_tag_raw, str) and arm_tag_raw.strip() else kp.parent.name
        if arm_tag in seen_arm_tags:
            raise ValueError(
                f"Duplicate arm_tag {arm_tag!r} across mapping keys {seen_arm_tags[arm_tag]} and {kp}"
            )
        seen_arm_tags[arm_tag] = kp

        zero_spin_cond: bool | None = None
        train_oracle_calls_used: int | None = None
        eval_split_oracle_calls: int | None = None
        summary_path = kp.parent / "summary.json"
        if summary_path.is_file():
            try:
                sdata = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(sdata, dict):
                    if isinstance(sdata.get("zero_spin_cond"), bool):
                        zero_spin_cond = bool(sdata["zero_spin_cond"])
                    tc = sdata.get("train_oracle_calls_used")
                    if isinstance(tc, (int, float)) and not isinstance(tc, bool) and math.isfinite(float(tc)):
                        train_oracle_calls_used = int(tc)
                    ev_sp = sdata.get("eval_splits")
                    if isinstance(ev_sp, dict) and isinstance(ev_sp.get(split_name), dict):
                        ec = ev_sp[split_name].get("oracle_calls")
                        if isinstance(ec, (int, float)) and not isinstance(ec, bool) and math.isfinite(float(ec)):
                            eval_split_oracle_calls = int(ec)
            except Exception:
                pass

        u2m = data.get("uuid_to_member")
        if u2m is not None and not isinstance(u2m, dict):
            raise ValueError(f"Mapping key {kp} has non-dict 'uuid_to_member'")

        token_to_arm_info[token] = {
            "token": token,
            "arm_tag": arm_tag,
            "raw_arm": data.get("arm"),
            "seed": data.get("seed"),
            "zero_spin_cond": zero_spin_cond,
            "train_oracle_calls_used": train_oracle_calls_used,
            "eval_split_oracle_calls": eval_split_oracle_calls,
            "anon_file": anon_fname or tf_info.get("anon_file"),
            "anon_sha256": anon_sha or exp_anon_sha or None,
            "mapping_key_path": str(kp),
            "mapping_key_sha256": key_sha,
            "uuid_to_member": u2m or {},
        }

    missing_tokens = sorted(expected_tokens - set(token_to_arm_info.keys()))
    if missing_tokens:
        raise ValueError(
            f"Missing {key_name!r} under {runs_dir} for {len(missing_tokens)} opaque token(s): {missing_tokens}"
        )

    return token_to_arm_info, unused_keys


def _compare_arms_at_k(
    ref_arm: str,
    ref_block: dict[str, Any],
    other_arm: str,
    other_block: dict[str, Any],
    *,
    parent_ids: list[str],
    n_boot: int,
    seed: int,
    k_label: str,
) -> dict[str, Any]:
    r_map = {d["reactant_id"]: d for d in ref_block["per_parent"]}
    o_map = {d["reactant_id"]: d for d in other_block["per_parent"]}

    def _binary_contrast(field: str, label: str) -> dict[str, Any]:
        rb = [bool(r_map[p][field]) for p in parent_ids]
        ob = [bool(o_map[p][field]) for p in parent_ids]
        boot = _paired_bootstrap_ci(
            [float(x) for x in rb],
            [float(x) for x in ob],
            n_boot=n_boot,
            seed=_derive_seed(seed, f"{k_label}:{ref_arm}_vs_{other_arm}:{label}"),
        )
        mcn = exact_mcnemar_pvalue(rb, ob)
        return {
            **boot,
            "mcnemar": mcn,
            "ci95_excludes_zero": bool(
                boot["ci95"][0] is not None and boot["ci95"][1] is not None and (boot["ci95"][0] > 0.0 or boot["ci95"][1] < 0.0)
            ),
            "mcnemar_p_lt_005": bool(mcn["p_value"] < 0.05),
        }

    def _count_contrast(field: str, label: str) -> dict[str, Any]:
        rv = [float(r_map[p][field]) for p in parent_ids]
        ov = [float(o_map[p][field]) for p in parent_ids]
        boot = _paired_bootstrap_ci(
            rv,
            ov,
            n_boot=n_boot,
            seed=_derive_seed(seed, f"{k_label}:{ref_arm}_vs_{other_arm}:{label}"),
        )
        wil = paired_wilcoxon_pvalue(rv, ov)
        return {
            **boot,
            "wilcoxon": wil,
            "ci95_excludes_zero": bool(
                boot["ci95"][0] is not None and boot["ci95"][1] is not None and (boot["ci95"][0] > 0.0 or boot["ci95"][1] < 0.0)
            ),
            "wilcoxon_p_lt_005": bool(wil["p_value"] < 0.05),
        }

    shared_bar_parents = [
        p
        for p in parent_ids
        if r_map[p]["min_dft_barrier_fwd_kcal"] is not None and o_map[p]["min_dft_barrier_fwd_kcal"] is not None
    ]
    if shared_bar_parents:
        r_bars = [float(r_map[p]["min_dft_barrier_fwd_kcal"]) for p in shared_bar_parents]
        o_bars = [float(o_map[p]["min_dft_barrier_fwd_kcal"]) for p in shared_bar_parents]
        bar_boot = _paired_bootstrap_ci(
            r_bars,
            o_bars,
            n_boot=n_boot,
            seed=_derive_seed(seed, f"{k_label}:{ref_arm}_vs_{other_arm}:min_barrier"),
        )
        bar_wil = paired_wilcoxon_pvalue(r_bars, o_bars)
        min_bar_contrast: dict[str, Any] = {
            "n_shared_hit_parents": len(shared_bar_parents),
            "mean_ref": bar_boot["mean_ref"],
            "mean_other": bar_boot["mean_other"],
            "delta": bar_boot["delta"],
            "ci95": bar_boot["ci95"],
            "wilcoxon": bar_wil,
        }
    else:
        min_bar_contrast = {
            "n_shared_hit_parents": 0,
            "mean_ref": None,
            "mean_other": None,
            "delta": None,
            "ci95": [None, None],
            "wilcoxon": None,
        }

    return {
        "ref_arm": ref_arm,
        "other_arm": other_arm,
        "n_parents": len(parent_ids),
        "ge1": _binary_contrast("has_ge_1", "ge1"),
        "ge2": _binary_contrast("has_ge_2", "ge2"),
        "low_barrier_40_ge1": _binary_contrast("has_low_barrier_40", "lb40"),
        "low_barrier_30_ge1": _binary_contrast("has_low_barrier_30", "lb30"),
        "uniq_channels": _count_contrast("n_unique_channels", "uniq_ch"),
        "min_dft_barrier_fwd_kcal": min_bar_contrast,
        "including_rerouted": {
            "ge1": _binary_contrast("has_ge_1_incl_rerouted", "ge1_rr"),
            "low_barrier_40_ge1": _binary_contrast("has_low_barrier_40_incl_rerouted", "lb40_rr"),
            "uniq_channels": _count_contrast("n_unique_channels_incl_rerouted", "uniq_ch_rr"),
        },
    }


def compute_breakeven_n_star(
    *,
    baseline_arm: str,
    arm_tag: str,
    primary_k: int,
    n_parents: int,
    c_train_ef_calls: int | float | None,
    ref_test_ef_calls: int | float | None,
    arm_test_ef_calls: int | float | None,
    ref_ge1_count: int,
    arm_ge1_count: int,
) -> dict[str, Any]:
    """Compute break-even N* explicitly disambiguating hit-parent vs input-parent units (PR #15 P1-7).

    Never conflates ``n_star_hit_parents`` (units: hit parents with >=1 certified channel)
    with ``n_star_input_parents`` (units: total input parents queried).
    """
    ct = _finite_float_or_none(c_train_ef_calls)
    r_ef = _finite_float_or_none(ref_test_ef_calls)
    a_ef = _finite_float_or_none(arm_test_ef_calls)

    ref_ef_per_hit = (r_ef / float(ref_ge1_count)) if (r_ef is not None and ref_ge1_count > 0) else None
    arm_ef_per_hit = (a_ef / float(arm_ge1_count)) if (a_ef is not None and arm_ge1_count > 0) else None
    ref_ef_per_input = (r_ef / float(n_parents)) if (r_ef is not None and n_parents > 0) else None
    arm_ef_per_input = (a_ef / float(n_parents)) if (a_ef is not None and n_parents > 0) else None

    saved_per_hit: float | None = None
    n_star_hit_parents: float | None = None
    if (
        arm_tag != baseline_arm
        and ct is not None
        and ct > 0.0
        and ref_ef_per_hit is not None
        and arm_ef_per_hit is not None
    ):
        saved_per_hit = ref_ef_per_hit - arm_ef_per_hit
        if saved_per_hit > 0.0:
            n_star_hit_parents = ct / saved_per_hit

    saved_per_input: float | None = None
    n_star_input_parents: float | None = None
    if (
        arm_tag != baseline_arm
        and ct is not None
        and ct > 0.0
        and ref_ef_per_input is not None
        and arm_ef_per_input is not None
    ):
        saved_per_input = ref_ef_per_input - arm_ef_per_input
        if saved_per_input > 0.0 and arm_ge1_count >= ref_ge1_count and ref_ge1_count > 0:
            n_star_input_parents = ct / saved_per_input

    return {
        "baseline_arm": baseline_arm,
        "primary_k": int(primary_k),
        "c_train_ef_calls": ct,
        "ref_test_ef_calls": r_ef,
        "arm_test_ef_calls": a_ef,
        "ref_ge1_count": int(ref_ge1_count),
        "arm_ge1_count": int(arm_ge1_count),
        "n_parents": int(n_parents),
        "ref_ef_per_hit_parent": ref_ef_per_hit,
        "arm_ef_per_hit_parent": arm_ef_per_hit,
        "ref_ef_per_input_parent": ref_ef_per_input,
        "arm_ef_per_input_parent": arm_ef_per_input,
        "ef_saved_per_hit_parent": saved_per_hit,
        "ef_saved_per_input_parent": saved_per_input,
        "n_star_hit_parents": n_star_hit_parents,
        "n_star_input_parents": n_star_input_parents,
        "units_note": (
            "n_star_hit_parents has units of hit parents (ge1); "
            "n_star_input_parents has units of total input parents queried "
            "(reported only when arm hit count >= baseline hit count > 0)."
        ),
    }


def _has_missing_observation(det: dict[str, Any]) -> bool:
    return bool(
        int(det.get("n_unaudited", 0)) > 0
        or int(det.get("n_budget_exhausted", 0)) > 0
        or int(det.get("n_prefix_contaminated", 0)) > 0
    )


def compute_coverage_and_verdict(
    *,
    arm_list: list[str],
    baseline_arm: str,
    segad_arm: str,
    parent_ids: list[str],
    primary_parent_details: dict[str, dict[str, dict[str, Any]]],
    arms_primary_blocks: dict[str, dict[str, Any]],
    paired_primary: dict[str, Any],
    primary_k: int = 4,
    delta_eq: float = 0.10,
    min_joint_coverage_frac: float = 0.80,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute joint-parent coverage, missingness sensitivity, and fail-closed verdict (PR #15 P0-1).

    Refuses definitive ``PIVOT_INIT`` or ``GO_*`` verdicts whenever coverage is below
    ``min_joint_coverage_frac`` or flipping even 1 missing parent (or worst-case Manski
    missingness assignment) reverses the verdict, emitting ``INCONCLUSIVE_UNDERCOVERED``.
    """
    n_parents = len(parent_ids)
    k_label = f"K={int(primary_k)}"
    trained_arms = [a for a in arm_list if a not in (baseline_arm, segad_arm)]
    vs_base = paired_primary.get("vs_baseline", {}) if isinstance(paired_primary, dict) else {}

    def _is_go_contrast(delta: float | None, ci95: list[float | None], mcn_p: float | None) -> bool:
        return bool(
            delta is not None
            and delta > 0.0
            and ci95[0] is not None
            and ci95[0] > 0.0
            and mcn_p is not None
            and mcn_p < 0.05
        )

    def _select_go_label(winners: list[str]) -> str:
        if any("nft" in a.lower() for a in winners):
            return "GO_NFT_GAIN"
        if any(a.startswith("D") or "distill" in a.lower() for a in winners):
            return "GO_DISTILL_GAIN"
        return "GO_RL_GAIN"

    # 1. Raw (unguarded) verdict
    winning_arms: list[str] = []
    if baseline_arm in arms_primary_blocks and trained_arms:
        for arm in trained_arms:
            comp = vs_base.get(arm)
            if not comp:
                continue
            g1 = comp["ge1"]
            if _is_go_contrast(g1.get("delta"), g1.get("ci95", [None, None]), g1.get("mcnemar", {}).get("p_value")):
                winning_arms.append(arm)

    if baseline_arm not in arms_primary_blocks or not trained_arms:
        raw_verdict = "INCONCLUSIVE"
    elif winning_arms:
        raw_verdict = _select_go_label(winning_arms)
    else:
        all_ruled_out = True
        for arm in trained_arms:
            comp = vs_base.get(arm)
            if not comp:
                all_ruled_out = False
                break
            hi95 = comp["ge1"]["ci95"][1]
            if hi95 is None or float(hi95) > float(delta_eq):
                all_ruled_out = False
                break
        raw_verdict = "PIVOT_INIT" if all_ruled_out else "INCONCLUSIVE"

    # 2. Per-contrast joint-parent coverage & missingness sensitivity
    by_contrast: dict[str, dict[str, Any]] = {}
    all_missing_set: set[str] = set()
    any_undercovered = False
    any_one_flip = False
    any_manski_flip = False

    ref_details = primary_parent_details.get(baseline_arm, {})
    ref_pp_map = (
        {d["reactant_id"]: d for d in arms_primary_blocks[baseline_arm]["per_parent"]}
        if baseline_arm in arms_primary_blocks
        else {}
    )
    ref_hits_vec = np.asarray([1.0 if bool(ref_pp_map.get(p, {}).get("has_ge_1")) else 0.0 for p in parent_ids], dtype=np.float64)

    for arm in trained_arms:
        oth_details = primary_parent_details.get(arm, {})
        oth_pp_map = {d["reactant_id"]: d for d in arms_primary_blocks[arm]["per_parent"]}
        oth_hits_vec = np.asarray([1.0 if bool(oth_pp_map.get(p, {}).get("has_ge_1")) else 0.0 for p in parent_ids], dtype=np.float64)

        missing_ref: list[str] = []
        missing_oth: list[str] = []
        joint_clean = 0
        joint_any = 0
        for p in parent_ids:
            rd = ref_details.get(p, {})
            od = oth_details.get(p, {})
            r_miss = _has_missing_observation(rd)
            o_miss = _has_missing_observation(od)
            if r_miss:
                missing_ref.append(p)
            if o_miss:
                missing_oth.append(p)
            r_aud = int(rd.get("n_audited", 0)) > 0
            o_aud = int(od.get("n_audited", 0)) > 0
            if r_aud and o_aud:
                joint_any += 1
                if (not r_miss) and (not o_miss):
                    joint_clean += 1

        missing_union = sorted(set(missing_ref) | set(missing_oth))
        all_missing_set.update(missing_union)
        n_miss = len(missing_union)
        complete_cov = ((n_parents - n_miss) / float(n_parents)) if n_parents > 0 else 0.0
        undercov = bool(
            (n_parents == 0)
            or (complete_cov < float(min_joint_coverage_frac) - 1.0e-12)
            or (n_miss > 0 and joint_clean == 0)
        )
        if undercov:
            any_undercovered = True

        # Exact vectorized paired bootstrap index matrix (bit-identical to _compare_arms_at_k)
        one_flip_rev = False
        manski_rev = False
        n_flips_rev = 0
        n_flippable = 0

        if n_parents > 0 and (raw_verdict == "PIVOT_INIT" or raw_verdict.startswith("GO_")):
            boot_seed = _derive_seed(seed, f"{k_label}:{baseline_arm}_vs_{arm}:ge1")
            rng = np.random.default_rng(int(boot_seed))
            idx_mat = rng.integers(0, n_parents, size=(int(n_boot), n_parents))

            def _eval_vec(vr: np.ndarray, vo: np.ndarray) -> tuple[float, list[float], float]:
                diffs = (vo[idx_mat] - vr[idx_mat]).mean(axis=1)
                delta_v = float((vo - vr).mean())
                ci95_v = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
                mcn_p = float(exact_mcnemar_pvalue([bool(x > 0.5) for x in vr], [bool(x > 0.5) for x in vo])["p_value"])
                return delta_v, ci95_v, mcn_p

            if raw_verdict == "PIVOT_INIT":
                # Adversarially flip missing non-hit parents of the trained arm to hit (1.0)
                flippable_idxs = [
                    i for i, p in enumerate(parent_ids)
                    if p in missing_oth and oth_hits_vec[i] < 0.5
                ]
                n_flippable = len(flippable_idxs)
                for i_flip in flippable_idxs:
                    vo_f = oth_hits_vec.copy()
                    vo_f[i_flip] = 1.0
                    _, ci95_f, _ = _eval_vec(ref_hits_vec, vo_f)
                    if ci95_f[1] > float(delta_eq):
                        n_flips_rev += 1
                one_flip_rev = n_flips_rev > 0
                if flippable_idxs:
                    vo_all = oth_hits_vec.copy()
                    for i_flip in flippable_idxs:
                        vo_all[i_flip] = 1.0
                    _, ci95_all, _ = _eval_vec(ref_hits_vec, vo_all)
                    manski_rev = bool(ci95_all[1] > float(delta_eq))
            elif raw_verdict.startswith("GO_") and arm in winning_arms:
                # Adversarially flip missing non-hit parents of baseline_arm to hit (1.0)
                flippable_idxs = [
                    i for i, p in enumerate(parent_ids)
                    if p in missing_ref and ref_hits_vec[i] < 0.5
                ]
                n_flippable = len(flippable_idxs)
                for i_flip in flippable_idxs:
                    vr_f = ref_hits_vec.copy()
                    vr_f[i_flip] = 1.0
                    d_f, ci95_f, p_f = _eval_vec(vr_f, oth_hits_vec)
                    if not _is_go_contrast(d_f, ci95_f, p_f):
                        n_flips_rev += 1
                one_flip_rev = n_flips_rev > 0
                if flippable_idxs:
                    vr_all = ref_hits_vec.copy()
                    for i_flip in flippable_idxs:
                        vr_all[i_flip] = 1.0
                    d_all, ci95_all, p_all = _eval_vec(vr_all, oth_hits_vec)
                    manski_rev = not _is_go_contrast(d_all, ci95_all, p_all)

        flip_sens = bool(one_flip_rev or manski_rev)
        by_contrast[arm] = {
            "baseline_arm": baseline_arm,
            "other_arm": arm,
            "n_parents": n_parents,
            "joint_audited_parents": joint_clean,
            "joint_audited_any_parents": joint_any,
            "missing_parents": missing_union,
            "n_missing_parents": n_miss,
            "missing_parents_ref": missing_ref,
            "missing_parents_other": missing_oth,
            "complete_coverage_frac": round(complete_cov, 6),
            "undercovered": undercov,
            "n_flippable_missing_parents": n_flippable,
            "n_single_parent_flips_reversing_verdict": n_flips_rev,
            "one_parent_flip_reverses_verdict": one_flip_rev,
            "manski_worst_case_reverses_verdict": manski_rev,
            "worst_case_flip_sensitive": flip_sens,
        }

    # Aggregate verdict-level sensitivity:
    # - For PIVOT_INIT: ANY trained arm flipping reverses PIVOT_INIT.
    # - For GO_*: if ALL winning arms lose GO under a 1-parent (or Manski) flip, GO_* reverses.
    #   When only a subset of winning arms flips, recompute the GO label from surviving robust winners.
    robust_winners: list[str] = []
    if raw_verdict == "PIVOT_INIT":
        any_one_flip = any(c["one_parent_flip_reverses_verdict"] for c in by_contrast.values())
        any_manski_flip = any(c["manski_worst_case_reverses_verdict"] for c in by_contrast.values())
    elif raw_verdict.startswith("GO_") and winning_arms:
        robust_winners = [
            a
            for a in winning_arms
            if a in by_contrast and not by_contrast[a]["worst_case_flip_sensitive"]
        ]
        any_one_flip = all(by_contrast[a]["one_parent_flip_reverses_verdict"] for a in winning_arms if a in by_contrast)
        any_manski_flip = all(by_contrast[a]["manski_worst_case_reverses_verdict"] for a in winning_arms if a in by_contrast)

    worst_case_flip_sensitive = bool(
        (any_one_flip or any_manski_flip)
        if not (raw_verdict.startswith("GO_") and winning_arms)
        else (len(robust_winners) == 0)
    )
    missing_parents_sorted = sorted(all_missing_set)
    n_missing_overall = len(missing_parents_sorted)
    complete_cov_overall = ((n_parents - n_missing_overall) / float(n_parents)) if n_parents > 0 else 0.0

    if by_contrast:
        joint_audited_overall = min(c["joint_audited_parents"] for c in by_contrast.values())
    else:
        joint_audited_overall = 0

    definitive_raw = bool(raw_verdict == "PIVOT_INIT" or raw_verdict.startswith("GO_"))
    downgraded = False
    if definitive_raw and (any_undercovered or worst_case_flip_sensitive):
        final_verdict = "INCONCLUSIVE_UNDERCOVERED"
        formal_gate = "INCONCLUSIVE"
        downgraded = True
        reasons: list[str] = []
        if any_undercovered:
            reasons.append(
                f"complete_coverage={complete_cov_overall:.3f} < min_joint_coverage_frac={float(min_joint_coverage_frac):.3f} "
                f"(missing_parents={n_missing_overall}/{n_parents}, joint_audited_parents={joint_audited_overall})"
            )
        if any_one_flip:
            reasons.append("a single missing-parent flip reverses the raw verdict")
        elif any_manski_flip or (raw_verdict.startswith("GO_") and winning_arms and len(robust_winners) == 0):
            reasons.append("worst-case Manski missingness bound reverses the raw verdict")
        summary = (
            f"Refused definitive {raw_verdict} -> INCONCLUSIVE_UNDERCOVERED: "
            + "; ".join(reasons)
            + "."
        )
    elif raw_verdict == "INCONCLUSIVE" and any_undercovered:
        final_verdict = "INCONCLUSIVE_UNDERCOVERED"
        formal_gate = "INCONCLUSIVE"
        summary = (
            f"Inconclusive and undercovered (complete_coverage={complete_cov_overall:.3f}, "
            f"missing_parents={n_missing_overall}/{n_parents}, joint_audited_parents={joint_audited_overall})."
        )
    else:
        if raw_verdict.startswith("GO_") and robust_winners:
            final_verdict = _select_go_label(robust_winners)
            formal_gate = "GO"
            if final_verdict != raw_verdict:
                summary = (
                    f"Definitive {final_verdict} on flip-robust winning arm(s) {robust_winners} "
                    f"(recomputed from raw {raw_verdict} after excluding flip-sensitive winner(s) "
                    f"{[a for a in winning_arms if a not in robust_winners]})."
                )
            else:
                summary = f"Definitive {final_verdict} on winning arm(s) {robust_winners} (coverage complete, flip-robust)."
        elif raw_verdict == "PIVOT_INIT":
            final_verdict = "PIVOT_INIT"
            formal_gate = "PIVOT"
            summary = f"Definitive PIVOT_INIT (all trained arms' 95% CI upper bounds <= +{delta_eq:.3f}, coverage complete & flip-robust)."
        else:
            final_verdict = raw_verdict
            formal_gate = "INCONCLUSIVE"
            summary = "Confidence intervals do not separate baseline vs trained arms (INCONCLUSIVE)."

    return {
        "verdict": final_verdict,
        "raw_verdict": raw_verdict,
        "formal_gate": formal_gate,
        "verdict_downgraded_for_coverage": downgraded,
        "primary_k": int(primary_k),
        "baseline_arm": baseline_arm,
        "trained_arms": trained_arms,
        "winning_arms_raw": winning_arms,
        "winning_arms_robust": robust_winners,
        "delta_eq": float(delta_eq),
        "min_joint_coverage_frac": float(min_joint_coverage_frac),
        "n_parents": n_parents,
        "joint_audited_parents": int(joint_audited_overall),
        "missing_parents": missing_parents_sorted,
        "n_missing_parents": n_missing_overall,
        "complete_coverage_frac": round(complete_cov_overall, 6),
        "undercovered": any_undercovered,
        "one_parent_flip_reverses_verdict": any_one_flip,
        "manski_worst_case_reverses_verdict": any_manski_flip,
        "worst_case_flip_sensitive": worst_case_flip_sensitive,
        "by_contrast": by_contrast,
        "summary": summary,
    }


def decode_blind_verdicts(
    *,
    verdicts_json: Path,
    verdicts_sha256: str,
    membership_json: Path,
    runs_dir: Path,
    split_npz: Path,
    low_barrier_max_kcal: float = 40.0,
    baseline_arm: str = "A_kekule_zs",
    out_json: Path,
    split_override: str | None = None,
    segad_arm: str = SEGAD_ARM_NAME,
    n_boot: int = 10_000,
    seed: int = 2026,
    primary_k: int = 4,
    delta_eq: float = 0.10,
    min_joint_coverage_frac: float = 0.80,
    manifest_json: Path | None = None,
    manifest_expected_role: str | None = "blind_test",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification, unblinding, per-arm K=1..4 metrics, paired stats, and per-parent breakdown."""
    if not (math.isfinite(float(low_barrier_max_kcal)) and float(low_barrier_max_kcal) > 0.0):
        raise ValueError(f"--low-barrier-max-kcal must be finite and > 0, got {low_barrier_max_kcal!r}")
    if int(n_boot) < 1:
        raise ValueError(f"--n-boot must be >= 1, got {n_boot}")

    # =========================================================================
    # STEP 1 (FAIL-CLOSED LOCK): Verify SHA-256 of --verdicts-json STRICTLY
    # BEFORE touching --runs-dir or opening ANY anon_mapping_key_*.json!
    # =========================================================================
    if not verdicts_json.is_file():
        raise FileNotFoundError(f"SHA-256 lock REJECTED: missing --verdicts-json: {verdicts_json}")
    expected_sha, sha_source = resolve_expected_sha256(verdicts_sha256)
    actual_sha = file_sha256(verdicts_json)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 lock verification FAILED for {verdicts_json}: "
            f"expected={expected_sha} ({sha_source}) != actual={actual_sha}. "
            "Refusing to open any anon_mapping_key_*.json."
        )
    verdicts_sidecar = Path(f"{verdicts_json}.sha256")
    verdicts_sidecar_verified = False
    if verdicts_sidecar.is_file():
        sc_sha = read_sha256_sidecar(verdicts_sidecar)
        if sc_sha != actual_sha:
            raise ValueError(
                f"SHA-256 sidecar tamper/mismatch on {verdicts_sidecar}: "
                f"sidecar={sc_sha} != actual={actual_sha}. Refusing to open any mapping keys."
            )
        verdicts_sidecar_verified = True

    verdicts_data = json.loads(verdicts_json.read_text(encoding="utf-8"))
    if not isinstance(verdicts_data, dict):
        raise ValueError(f"Invalid --verdicts-json {verdicts_json}: root must be a JSON object")
    if bool(verdicts_data.get("dry_run")):
        raise ValueError(f"Refusing dry_run verdicts JSON: {verdicts_json}")
    if verdicts_data.get("cross_fallback_allowed") is True:
        raise ValueError(f"Refusing verdicts JSON with cross_fallback_allowed=true: {verdicts_json}")
    verdicts_list = verdicts_data.get("verdicts")
    if not isinstance(verdicts_list, list):
        raise ValueError(f"Invalid --verdicts-json {verdicts_json}: missing 'verdicts' list")

    verdict_by_uuid: dict[str, dict[str, Any]] = {}
    for i, v in enumerate(verdicts_list):
        if not isinstance(v, dict):
            raise ValueError(f"verdicts[{i}] in {verdicts_json} is not a JSON object")
        u = v.get("candidate_uuid")
        if not isinstance(u, str) or not u.strip():
            raise ValueError(f"verdicts[{i}] in {verdicts_json} missing candidate_uuid")
        if u in verdict_by_uuid:
            raise ValueError(f"Duplicate candidate_uuid {u!r} in {verdicts_json}")
        verdict_by_uuid[u] = v

    # Load opaque membership JSON and cross-verify its sidecar + queue_sha256 BEFORE opening mapping keys.
    if not membership_json.is_file():
        raise FileNotFoundError(f"--membership-json not found: {membership_json}")
    membership_sha = file_sha256(membership_json)
    membership_sidecar = Path(f"{membership_json}.sha256")
    membership_sidecar_verified = False
    if membership_sidecar.is_file():
        m_sc_sha = read_sha256_sidecar(membership_sidecar)
        if m_sc_sha != membership_sha:
            raise ValueError(
                f"Membership sidecar SHA-256 mismatch on {membership_sidecar}: "
                f"sidecar={m_sc_sha} != actual={membership_sha}"
            )
        membership_sidecar_verified = True

    membership_data = json.loads(membership_json.read_text(encoding="utf-8"))
    if not isinstance(membership_data, dict) or not isinstance(membership_data.get("token_to_members"), dict):
        raise ValueError(f"Invalid --membership-json {membership_json}: missing 'token_to_members' dict")

    v_qsha = verdicts_data.get("queue_sha256")
    m_qsha = membership_data.get("queue_sha256")
    if v_qsha and m_qsha and str(v_qsha).lower() != str(m_qsha).lower():
        raise ValueError(
            f"Queue SHA-256 mismatch between --verdicts-json ({v_qsha}) and --membership-json ({m_qsha}). "
            "Refusing to open any mapping keys."
        )

    membership_uuids: set[str] = {
        str(m["candidate_uuid"])
        for mems in membership_data["token_to_members"].values()
        for m in mems
        if isinstance(m, dict) and m.get("candidate_uuid")
    }
    unknown_verdict_uuids = sorted(set(verdict_by_uuid.keys()) - membership_uuids)
    if unknown_verdict_uuids:
        raise ValueError(
            f"Verdicts file {verdicts_json} contains {len(unknown_verdict_uuids)} candidate_uuid(s) "
            f"absent from --membership-json {membership_json} (first 5: {unknown_verdict_uuids[:5]}). "
            "Refusing to open any mapping keys."
        )

    split_name = str(split_override or membership_data.get("split") or "v4_blind").strip()
    manifest_validation: dict[str, Any] | None = None
    if manifest_json is not None:
        manifest_validation = validate_manifest_split_role(
            manifest_json,
            expected_role=manifest_expected_role,
            file_sha256_map={split_npz.name: split_npz},
        )
    parent_ids, parent_meta = _load_parent_universe(split_npz)
    parent_set = set(parent_ids)
    n_parents = len(parent_ids)

    # =========================================================================
    # STEP 2: SHA-256 lock satisfied! NOW open anon_mapping_key_<split>.json files.
    # =========================================================================
    token_to_members: dict[str, list[dict[str, Any]]] = membership_data["token_to_members"]
    token_files: dict[str, dict[str, Any]] = membership_data.get("token_files") or {}
    expected_tokens = set(token_to_members.keys())

    token_to_arm_info, unused_keys = _discover_mapping_keys(
        runs_dir, split_name, token_files, expected_tokens
    )

    # Resolve per-arm member occurrences with authoritative k_1based from mapping keys.
    arm_members: dict[str, list[dict[str, Any]]] = {}
    max_k_observed = max(4, int(primary_k))
    for tok, members in token_to_members.items():
        info = token_to_arm_info[tok]
        arm_tag = str(info["arm_tag"])
        u2m: dict[str, dict[str, Any]] = info["uuid_to_member"]
        resolved_list: list[dict[str, Any]] = []
        for m in members:
            cuuid = str(m["candidate_uuid"])
            rid = str(m["reactant_id"])
            if rid not in parent_set:
                raise ValueError(
                    f"Cross-split contamination: reactant_id {rid!r} (token={tok!r}, arm={arm_tag!r}) "
                    f"not found in --split-npz {split_npz}"
                )
            src_uuid = m.get("source_candidate_uuid")
            k_idx_0: int | None = None
            if src_uuid is not None and str(src_uuid) in u2m:
                u_rec = u2m[str(src_uuid)]
                if u_rec.get("reactant_id") is not None and str(u_rec["reactant_id"]) != rid:
                    raise ValueError(
                        f"Mapping key reactant_id mismatch for source_candidate_uuid {src_uuid!r}: "
                        f"key={u_rec.get('reactant_id')!r} != membership={rid!r}"
                    )
                if "k_index" in u_rec and u_rec["k_index"] is not None:
                    k_idx_0 = int(u_rec["k_index"])
                elif "k_1based" in u_rec and u_rec["k_1based"] is not None:
                    k_idx_0 = int(u_rec["k_1based"]) - 1
            if m.get("k_idx") is not None:
                m_k0 = int(m["k_idx"])
                if k_idx_0 is not None and m_k0 != k_idx_0:
                    raise ValueError(
                        f"k_idx mismatch for {src_uuid or cuuid!r} in arm {arm_tag!r}: "
                        f"mapping_key={k_idx_0} != membership={m_k0}"
                    )
                if k_idx_0 is None:
                    k_idx_0 = m_k0
            if k_idx_0 is None or k_idx_0 < 0:
                raise ValueError(
                    f"Unable to resolve non-negative k_index for candidate {cuuid!r} "
                    f"(source_candidate_uuid={src_uuid!r}) in arm {arm_tag!r}"
                )
            k_1based = k_idx_0 + 1
            if k_1based > max_k_observed:
                max_k_observed = k_1based
            resolved_list.append(
                {
                    "candidate_uuid": cuuid,
                    "source_candidate_uuid": src_uuid,
                    "reactant_id": rid,
                    "canonical_channel_key": m.get("canonical_channel_key"),
                    "k_idx": k_idx_0,
                    "k_1based": k_1based,
                    "gfn2_barrier_fwd_kcal": _finite_float_or_none(m.get("gfn2_barrier_fwd_kcal")),
                    "stationary_ok": bool(m.get("stationary_ok")),
                    "in_dft_queue": bool(m.get("in_dft_queue", True)),
                    "queue_priority_rank": m.get("queue_priority_rank"),
                    "is_representative": (
                        bool(m["is_representative"]) if isinstance(m.get("is_representative"), bool) else None
                    ),
                    "rmsd_to_rep_ang": _finite_float_or_none(m.get("rmsd_to_rep_ang")),
                }
            )
        arm_members[arm_tag] = resolved_list

    # Index authoritative representative provenance per candidate_uuid for post-hoc P0-2 guard
    cluster_rep_info: dict[str, dict[str, Any]] = {}
    for arm_tag, mems in arm_members.items():
        for m in mems:
            if m.get("is_representative") is True:
                cuuid = str(m["candidate_uuid"])
                prev_rep = cluster_rep_info.get(cuuid)
                if prev_rep is None or int(m["k_1based"]) < int(prev_rep["rep_k_1based"]):
                    cluster_rep_info[cuuid] = {
                        "rep_arm": arm_tag,
                        "rep_k_1based": int(m["k_1based"]),
                    }

    arm_list = _order_v4_arms(set(arm_members.keys()), baseline_arm)
    k_values = [1, 2, 3, 4]
    if max_k_observed > 4:
        k_values.append(max_k_observed)
    eff_primary_k = int(primary_k) if int(primary_k) in k_values else 4

    def _classify_verdict(v: dict[str, Any] | None) -> tuple[str, bool, bool, str | None]:
        """Return ``(bucket, passed_full, rerouted_cert, failure_reason)`` without merging states."""
        if v is None:
            return "unaudited", False, False, "unaudited"
        if bool(v.get("budget_exhausted")):
            return "budget_exhausted", False, False, str(v.get("failure_reason") or "budget_exhausted")
        if bool(v.get("curvature_unconfirmed")):
            return "failed", False, False, str(v.get("failure_reason") or "curvature_unconfirmed")
        passed_full = v.get("passed_full_certification") is True
        rerouted = (not passed_full) and (v.get("rerouted_certified") is True)
        if passed_full:
            return "passed", True, False, None
        return "failed", False, rerouted, str(v.get("failure_reason") or "failed")

    def _member_prefix_contamination(arm_tag: str, m: dict[str, Any], k_val: int) -> tuple[bool, bool]:
        """Return ``(retroactive_k_leak, cross_arm_replacement)`` for one member at prefix ``k_val``."""
        if m.get("is_representative") is not False:
            return False, False
        rmsd_val = m.get("rmsd_to_rep_ang")
        if rmsd_val is None or float(rmsd_val) <= 1.0e-5:
            return False, False
        rep_info = cluster_rep_info.get(str(m["candidate_uuid"]))
        if rep_info is None:
            return False, False
        retro_k = int(rep_info["rep_k_1based"]) > int(k_val)
        cross_arm = str(rep_info["rep_arm"]) != str(arm_tag)
        return retro_k, cross_arm

    prefix_contamination_events: list[dict[str, Any]] = []

    def _eval_arm_k(arm_tag: str, k_val: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        mems_k = [m for m in arm_members[arm_tag] if int(m["k_1based"]) <= k_val]

        # Per-parent channel tables (strictly isolated by reactant_id -> zero cross-parent conflation)
        strict_chans: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in parent_ids}
        rerouted_chans: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in parent_ids}
        parent_uuid_sets: dict[str, dict[str, set[str]]] = {
            p: {
                "audited": set(),
                "passed": set(),
                "failed": set(),
                "rerouted": set(),
                "budget": set(),
                "unaudited": set(),
                "prefix_contaminated": set(),
            }
            for p in parent_ids
        }

        raw_counts: dict[str, int] = {
            "total": 0,
            "audited": 0,
            "passed": 0,
            "passed_full_certification": 0,
            "rerouted_certified": 0,
            "failed": 0,
            "failed_non_rerouted": 0,
            "budget_exhausted": 0,
            "unaudited": 0,
            "prefix_contaminated": 0,
        }
        raw_fail_reasons: Counter[str] = Counter()
        uniq_uuids_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for m in mems_k:
            cuuid = m["candidate_uuid"]
            rid = m["reactant_id"]
            uniq_uuids_by_id[cuuid].append(m)
            retro_k, cross_arm = _member_prefix_contamination(arm_tag, m, k_val)
            if retro_k or cross_arm:
                raw_counts["total"] += 1
                raw_counts["unaudited"] += 1
                raw_counts["prefix_contaminated"] += 1
                raw_fail_reasons["prefix_contaminated_unaudited"] += 1
                parent_uuid_sets[rid]["unaudited"].add(cuuid)
                parent_uuid_sets[rid]["prefix_contaminated"].add(cuuid)
                rep_info = cluster_rep_info.get(cuuid, {})
                prefix_contamination_events.append(
                    {
                        "arm": arm_tag,
                        "k_eval": int(k_val),
                        "member_k": int(m["k_1based"]),
                        "reactant_id": rid,
                        "candidate_uuid": cuuid,
                        "rmsd_to_rep_ang": m.get("rmsd_to_rep_ang"),
                        "rep_arm": rep_info.get("rep_arm"),
                        "rep_k_1based": rep_info.get("rep_k_1based"),
                        "retroactive_k_leak": retro_k,
                        "cross_arm_replacement": cross_arm,
                    }
                )
                continue

            v = verdict_by_uuid.get(cuuid)
            bucket, passed_full, rerouted, freason = _classify_verdict(v)

            raw_counts["total"] += 1
            if bucket == "unaudited":
                raw_counts["unaudited"] += 1
                raw_fail_reasons[freason or "unaudited"] += 1
                parent_uuid_sets[rid]["unaudited"].add(cuuid)
            elif bucket == "budget_exhausted":
                raw_counts["budget_exhausted"] += 1
                raw_fail_reasons[freason or "budget_exhausted"] += 1
                parent_uuid_sets[rid]["budget"].add(cuuid)
            elif bucket == "passed":
                raw_counts["audited"] += 1
                raw_counts["passed"] += 1
                raw_counts["passed_full_certification"] += 1
                parent_uuid_sets[rid]["audited"].add(cuuid)
                parent_uuid_sets[rid]["passed"].add(cuuid)
            else:
                raw_counts["audited"] += 1
                raw_counts["failed"] += 1
                if rerouted:
                    raw_counts["rerouted_certified"] += 1
                    parent_uuid_sets[rid]["rerouted"].add(cuuid)
                else:
                    raw_counts["failed_non_rerouted"] += 1
                raw_fail_reasons[freason or "failed"] += 1
                parent_uuid_sets[rid]["audited"].add(cuuid)
                parent_uuid_sets[rid]["failed"].add(cuuid)

            if v is not None and (passed_full or rerouted):
                ck = str(v.get("dft_channel_key") or m.get("canonical_channel_key") or cuuid)
                bf = _finite_float_or_none(v.get("dft_barrier_fwd_kcal"))
                br = _finite_float_or_none(v.get("dft_barrier_rev_kcal"))
                erxn = _finite_float_or_none(v.get("dft_reaction_energy_kcal"))
                nu1 = _finite_float_or_none(v.get("ts_nu1_cm1"))
                disp = v.get("dft_channel_display")
                target_tbl = strict_chans[rid] if passed_full else rerouted_chans[rid]
                prev = target_tbl.get(ck)
                if prev is None:
                    target_tbl[ck] = {
                        "dft_channel_key": ck,
                        "dft_channel_display": disp,
                        "min_dft_barrier_fwd_kcal": bf,
                        "dft_barrier_rev_kcal": br,
                        "dft_reaction_energy_kcal": erxn,
                        "ts_nu1_cm1": nu1,
                        "first_k": int(m["k_1based"]),
                        "candidate_uuid": cuuid,
                        "candidate_uuids": [cuuid],
                        "certification_type": "passed_full_certification" if passed_full else "rerouted_certified",
                    }
                else:
                    if cuuid not in prev["candidate_uuids"]:
                        prev["candidate_uuids"].append(cuuid)
                    prev["first_k"] = min(int(prev["first_k"]), int(m["k_1based"]))
                    if bf is not None and (
                        prev["min_dft_barrier_fwd_kcal"] is None or bf < prev["min_dft_barrier_fwd_kcal"]
                    ):
                        prev["min_dft_barrier_fwd_kcal"] = bf
                        prev["dft_barrier_rev_kcal"] = br
                        prev["dft_reaction_energy_kcal"] = erxn
                        prev["ts_nu1_cm1"] = nu1
                        prev["candidate_uuid"] = cuuid
                        if disp is not None:
                            prev["dft_channel_display"] = disp

        # Unique-UUID counts
        uniq_counts: dict[str, int] = {
            "total": len(uniq_uuids_by_id),
            "audited": 0,
            "passed": 0,
            "passed_full_certification": 0,
            "rerouted_certified": 0,
            "failed": 0,
            "failed_non_rerouted": 0,
            "budget_exhausted": 0,
            "unaudited": 0,
            "prefix_contaminated": 0,
        }
        uniq_fail_reasons: Counter[str] = Counter()
        for cuuid in sorted(uniq_uuids_by_id):
            m_list = uniq_uuids_by_id[cuuid]
            all_contam = all(any(_member_prefix_contamination(arm_tag, mm, k_val)) for mm in m_list)
            if all_contam:
                uniq_counts["unaudited"] += 1
                uniq_counts["prefix_contaminated"] += 1
                uniq_fail_reasons["prefix_contaminated_unaudited"] += 1
                continue
            v = verdict_by_uuid.get(cuuid)
            bucket, passed_full, rerouted, freason = _classify_verdict(v)
            if bucket == "unaudited":
                uniq_counts["unaudited"] += 1
                uniq_fail_reasons[freason or "unaudited"] += 1
            elif bucket == "budget_exhausted":
                uniq_counts["budget_exhausted"] += 1
                uniq_fail_reasons[freason or "budget_exhausted"] += 1
            elif bucket == "passed":
                uniq_counts["audited"] += 1
                uniq_counts["passed"] += 1
                uniq_counts["passed_full_certification"] += 1
            else:
                uniq_counts["audited"] += 1
                uniq_counts["failed"] += 1
                if rerouted:
                    uniq_counts["rerouted_certified"] += 1
                else:
                    uniq_counts["failed_non_rerouted"] += 1
                uniq_fail_reasons[freason or "failed"] += 1

        # Per-parent summaries (strict & including_rerouted kept explicitly separate)
        per_parent_list: list[dict[str, Any]] = []
        per_parent_detail: dict[str, dict[str, Any]] = {}

        ge1_map: dict[str, float] = {}
        ge2_map: dict[str, float] = {}
        lb40_map: dict[str, float] = {}
        lb30_map: dict[str, float] = {}
        lb_custom_map: dict[str, float] = {}
        cnt_map: dict[str, float] = {}

        ge1_rr_map: dict[str, float] = {}
        ge2_rr_map: dict[str, float] = {}
        lb40_rr_map: dict[str, float] = {}
        lb30_rr_map: dict[str, float] = {}
        cnt_rr_map: dict[str, float] = {}

        min_bars_strict: list[float] = []
        all_chan_bars_strict: list[float] = []
        min_bars_rr: list[float] = []

        for rid in parent_ids:
            s_tbl = strict_chans[rid]
            r_tbl = rerouted_chans[rid]
            s_list = sorted(
                s_tbl.values(),
                key=lambda c: (_safe_float_for_sort(c["min_dft_barrier_fwd_kcal"], float("inf")), c["dft_channel_key"]),
            )
            r_list = sorted(
                r_tbl.values(),
                key=lambda c: (_safe_float_for_sort(c["min_dft_barrier_fwd_kcal"], float("inf")), c["dft_channel_key"]),
            )

            s_bars = [
                float(c["min_dft_barrier_fwd_kcal"])
                for c in s_list
                if c["min_dft_barrier_fwd_kcal"] is not None and math.isfinite(float(c["min_dft_barrier_fwd_kcal"]))
            ]
            all_chan_bars_strict.extend(s_bars)
            mb_s = float(min(s_bars)) if s_bars else None
            if mb_s is not None:
                min_bars_strict.append(mb_s)

            nc_s = len(s_list)
            h1_s = nc_s >= 1
            h2_s = nc_s >= 2
            h_lb40_s = any(0.0 < b <= 40.0 for b in s_bars)
            h_lb30_s = any(0.0 < b <= 30.0 for b in s_bars)
            h_lb_custom_s = any(0.0 < b <= float(low_barrier_max_kcal) for b in s_bars)

            # Combined (passed_full_certification OR rerouted_certified) by distinct dft_channel_key
            combined_keys: dict[str, float | None] = {}
            for c in s_list:
                combined_keys[c["dft_channel_key"]] = c["min_dft_barrier_fwd_kcal"]
            for c in r_list:
                ck = c["dft_channel_key"]
                bf = c["min_dft_barrier_fwd_kcal"]
                if ck not in combined_keys or (
                    bf is not None and (combined_keys[ck] is None or bf < float(combined_keys[ck]))  # type: ignore[arg-type]
                ):
                    combined_keys[ck] = bf
            comb_bars = [float(b) for b in combined_keys.values() if b is not None and math.isfinite(float(b))]
            mb_rr = float(min(comb_bars)) if comb_bars else None
            if mb_rr is not None:
                min_bars_rr.append(mb_rr)
            nc_rr = len(combined_keys)
            h1_rr = nc_rr >= 1
            h2_rr = nc_rr >= 2
            h_lb40_rr = any(0.0 < b <= 40.0 for b in comb_bars)
            h_lb30_rr = any(0.0 < b <= 30.0 for b in comb_bars)

            ge1_map[rid] = 1.0 if h1_s else 0.0
            ge2_map[rid] = 1.0 if h2_s else 0.0
            lb40_map[rid] = 1.0 if h_lb40_s else 0.0
            lb30_map[rid] = 1.0 if h_lb30_s else 0.0
            lb_custom_map[rid] = 1.0 if h_lb_custom_s else 0.0
            cnt_map[rid] = float(nc_s)

            ge1_rr_map[rid] = 1.0 if h1_rr else 0.0
            ge2_rr_map[rid] = 1.0 if h2_rr else 0.0
            lb40_rr_map[rid] = 1.0 if h_lb40_rr else 0.0
            lb30_rr_map[rid] = 1.0 if h_lb30_rr else 0.0
            cnt_rr_map[rid] = float(nc_rr)

            per_parent_list.append(
                {
                    "reactant_id": rid,
                    "n_unique_channels": nc_s,
                    "has_ge_1": h1_s,
                    "has_ge_2": h2_s,
                    "has_low_barrier_40": h_lb40_s,
                    "has_low_barrier_30": h_lb30_s,
                    "min_dft_barrier_fwd_kcal": mb_s,
                    "n_unique_channels_incl_rerouted": nc_rr,
                    "has_ge_1_incl_rerouted": h1_rr,
                    "has_ge_2_incl_rerouted": h2_rr,
                    "has_low_barrier_40_incl_rerouted": h_lb40_rr,
                    "has_low_barrier_30_incl_rerouted": h_lb30_rr,
                    "min_dft_barrier_fwd_incl_rerouted_kcal": mb_rr,
                }
            )
            per_parent_detail[rid] = {
                "n_unique_channels": nc_s,
                "n_low_barrier_40_channels": sum(1 for b in s_bars if 0.0 < b <= 40.0),
                "min_dft_barrier_fwd_kcal": mb_s,
                "channels": s_list,
                "rerouted_channels": r_list,
                "n_audited": len(parent_uuid_sets[rid]["audited"]),
                "n_passed": len(parent_uuid_sets[rid]["passed"]),
                "n_failed": len(parent_uuid_sets[rid]["failed"]),
                "n_rerouted_certified": len(parent_uuid_sets[rid]["rerouted"]),
                "n_budget_exhausted": len(parent_uuid_sets[rid]["budget"]),
                "n_unaudited": len(parent_uuid_sets[rid]["unaudited"]),
                "n_prefix_contaminated": len(parent_uuid_sets[rid]["prefix_contaminated"]),
            }

        n_ge1 = sum(1 for v in ge1_map.values() if v > 0.0)
        n_ge2 = sum(1 for v in ge2_map.values() if v > 0.0)
        n_lb40 = sum(1 for v in lb40_map.values() if v > 0.0)
        n_lb30 = sum(1 for v in lb30_map.values() if v > 0.0)
        n_lb_custom = sum(1 for v in lb_custom_map.values() if v > 0.0)
        tot_uniq_ch = int(sum(cnt_map.values()))

        n_ge1_rr = sum(1 for v in ge1_rr_map.values() if v > 0.0)
        n_ge2_rr = sum(1 for v in ge2_rr_map.values() if v > 0.0)
        n_lb40_rr = sum(1 for v in lb40_rr_map.values() if v > 0.0)
        n_lb30_rr = sum(1 for v in lb30_rr_map.values() if v > 0.0)
        tot_uniq_ch_rr = int(sum(cnt_rr_map.values()))

        tag = f"{arm_tag}:K={k_val}"
        block: dict[str, Any] = {
            "k": int(k_val),
            "n_parents": n_parents,
            # Top-level unique-UUID candidate audit accounting (never merging failure states)
            "audited": uniq_counts["audited"],
            "passed": uniq_counts["passed"],
            "passed_full_certification": uniq_counts["passed_full_certification"],
            "rerouted_certified": uniq_counts["rerouted_certified"],
            "failed": uniq_counts["failed"],
            "failed_non_rerouted": uniq_counts["failed_non_rerouted"],
            "budget_exhausted": uniq_counts["budget_exhausted"],
            "unaudited": uniq_counts["unaudited"],
            "failure_reason_counts": dict(sorted(uniq_fail_reasons.items())),
            "unique_uuid_counts": {
                **uniq_counts,
                "failure_reason_counts": dict(sorted(uniq_fail_reasons.items())),
            },
            "raw_counts": {
                **raw_counts,
                "failure_reason_counts": dict(sorted(raw_fail_reasons.items())),
            },
            # Strict passed_full_certification parent-level metrics
            "ge1_count": n_ge1,
            "ge1": (n_ge1 / n_parents) if n_parents > 0 else None,
            "ge1_wilson95": wilson_ci(n_ge1, n_parents),
            "ge1_bootstrap95": _safe_parent_boot(ge1_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge1")),
            "ge2_count": n_ge2,
            "ge2": (n_ge2 / n_parents) if n_parents > 0 else None,
            "ge2_wilson95": wilson_ci(n_ge2, n_parents),
            "ge2_bootstrap95": _safe_parent_boot(ge2_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge2")),
            "uniq_channels": tot_uniq_ch,
            "mean_uniq_channels_per_parent": (tot_uniq_ch / n_parents) if n_parents > 0 else None,
            "uniq_channels_bootstrap95": _safe_parent_boot(cnt_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":cnt")),
            "low_barrier_40_ge1_count": n_lb40,
            "low_barrier_40_ge1": (n_lb40 / n_parents) if n_parents > 0 else None,
            "low_barrier_40_ge1_wilson95": wilson_ci(n_lb40, n_parents),
            "low_barrier_40_ge1_bootstrap95": _safe_parent_boot(
                lb40_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":lb40")
            ),
            "low_barrier_30_ge1_count": n_lb30,
            "low_barrier_30_ge1": (n_lb30 / n_parents) if n_parents > 0 else None,
            "low_barrier_30_ge1_wilson95": wilson_ci(n_lb30, n_parents),
            "low_barrier_30_ge1_bootstrap95": _safe_parent_boot(
                lb30_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":lb30")
            ),
            "low_barrier_custom_kcal": float(low_barrier_max_kcal),
            "low_barrier_custom_ge1_count": n_lb_custom,
            "low_barrier_custom_ge1": (n_lb_custom / n_parents) if n_parents > 0 else None,
            "med_dft_barrier_fwd": float(np.median(min_bars_strict)) if min_bars_strict else None,
            "med_dft_barrier_fwd_all_channels": (
                float(np.median(all_chan_bars_strict)) if all_chan_bars_strict else None
            ),
            # Separate accounting including rerouted_certified (never conflated with strict above)
            "including_rerouted": {
                "ge1_count": n_ge1_rr,
                "ge1": (n_ge1_rr / n_parents) if n_parents > 0 else None,
                "ge1_wilson95": wilson_ci(n_ge1_rr, n_parents),
                "ge2_count": n_ge2_rr,
                "ge2": (n_ge2_rr / n_parents) if n_parents > 0 else None,
                "uniq_channels": tot_uniq_ch_rr,
                "mean_uniq_channels_per_parent": (tot_uniq_ch_rr / n_parents) if n_parents > 0 else None,
                "low_barrier_40_ge1_count": n_lb40_rr,
                "low_barrier_40_ge1": (n_lb40_rr / n_parents) if n_parents > 0 else None,
                "low_barrier_30_ge1_count": n_lb30_rr,
                "low_barrier_30_ge1": (n_lb30_rr / n_parents) if n_parents > 0 else None,
                "med_dft_barrier_fwd": float(np.median(min_bars_rr)) if min_bars_rr else None,
            },
            "per_parent": per_parent_list,
        }
        return block, per_parent_detail

    arms_out: dict[str, Any] = {}
    primary_parent_details: dict[str, dict[str, dict[str, Any]]] = {}
    arm_to_info = {str(info["arm_tag"]): info for info in token_to_arm_info.values()}

    for arm_tag in arm_list:
        by_k: dict[str, dict[str, Any]] = {}
        for kv in k_values:
            blk, p_det = _eval_arm_k(arm_tag, kv)
            by_k[f"K={kv}"] = blk
            if kv == eff_primary_k:
                primary_parent_details[arm_tag] = p_det
        info = arm_to_info[arm_tag]
        arms_out[arm_tag] = {
            "arm_tag": arm_tag,
            "raw_arm": info["raw_arm"],
            "opaque_token": info["token"],
            "seed": info["seed"],
            "zero_spin_cond": info["zero_spin_cond"],
            "anon_file": info["anon_file"],
            "anon_sha256": info["anon_sha256"],
            "mapping_key_path": info["mapping_key_path"],
            "mapping_key_sha256": info["mapping_key_sha256"],
            "n_total_memberships": len(arm_members[arm_tag]),
            "metrics_by_k": by_k,
        }

    # Attach explicit hit-parent vs input-parent break-even N* per arm (PR #15 P1-7)
    primary_kl = f"K={eff_primary_k}"
    base_info = arm_to_info.get(baseline_arm, {})
    base_ge1_primary = (
        int(arms_out[baseline_arm]["metrics_by_k"][primary_kl]["ge1_count"])
        if baseline_arm in arms_out
        else 0
    )
    for arm_tag in arm_list:
        info = arm_to_info[arm_tag]
        arms_out[arm_tag]["breakeven_n_star"] = compute_breakeven_n_star(
            baseline_arm=baseline_arm,
            arm_tag=arm_tag,
            primary_k=eff_primary_k,
            n_parents=n_parents,
            c_train_ef_calls=info.get("train_oracle_calls_used"),
            ref_test_ef_calls=base_info.get("eval_split_oracle_calls"),
            arm_test_ef_calls=info.get("eval_split_oracle_calls"),
            ref_ge1_count=base_ge1_primary,
            arm_ge1_count=int(arms_out[arm_tag]["metrics_by_k"][primary_kl]["ge1_count"]),
        )

    # Paired comparisons for every arm vs --baseline-arm AND vs Classical_SE_GAD at each K
    paired_by_k: dict[str, dict[str, Any]] = {}
    for kv in k_values:
        kl = f"K={kv}"
        vs_base: dict[str, Any] = {}
        vs_segad: dict[str, Any] = {}
        all_contrasts: dict[str, Any] = {}

        if baseline_arm in arms_out:
            for other in arm_list:
                if other == baseline_arm:
                    continue
                comp = _compare_arms_at_k(
                    baseline_arm,
                    arms_out[baseline_arm]["metrics_by_k"][kl],
                    other,
                    arms_out[other]["metrics_by_k"][kl],
                    parent_ids=parent_ids,
                    n_boot=n_boot,
                    seed=seed,
                    k_label=kl,
                )
                vs_base[other] = comp
                all_contrasts[f"{other}_vs_{baseline_arm}"] = comp

        if segad_arm in arms_out:
            for other in arm_list:
                if other == segad_arm:
                    continue
                cname = f"{other}_vs_{segad_arm}"
                if cname in all_contrasts:
                    comp = all_contrasts[cname]
                else:
                    comp = _compare_arms_at_k(
                        segad_arm,
                        arms_out[segad_arm]["metrics_by_k"][kl],
                        other,
                        arms_out[other]["metrics_by_k"][kl],
                        parent_ids=parent_ids,
                        n_boot=n_boot,
                        seed=seed,
                        k_label=kl,
                    )
                    all_contrasts[cname] = comp
                vs_segad[other] = comp

        paired_by_k[kl] = {
            "baseline_arm": baseline_arm,
            "segad_arm": segad_arm,
            "vs_baseline": vs_base,
            "vs_classical_se_gad": vs_segad,
            "all_contrasts": all_contrasts,
        }

    # Clean per-parent breakdown across ALL 35 v4_blind parents (zero cross-parent conflation)
    per_parent_breakdown: list[dict[str, Any]] = []
    for rid in parent_ids:
        pmeta = parent_meta[rid]
        union_strict: dict[str, dict[str, Any]] = {}
        arms_cert_strict: list[str] = []
        by_arm_primary: dict[str, Any] = {}

        for arm_tag in arm_list:
            det = primary_parent_details[arm_tag][rid]
            by_arm_primary[arm_tag] = det
            if det["n_unique_channels"] > 0:
                arms_cert_strict.append(arm_tag)
            for ch in det["channels"]:
                ck = ch["dft_channel_key"]
                entry = union_strict.get(ck)
                if entry is None:
                    union_strict[ck] = {
                        "dft_channel_key": ck,
                        "dft_channel_display": ch["dft_channel_display"],
                        "min_dft_barrier_fwd_kcal": ch["min_dft_barrier_fwd_kcal"],
                        "arms_found": [arm_tag],
                        "candidate_uuids": list(ch["candidate_uuids"]),
                    }
                else:
                    if arm_tag not in entry["arms_found"]:
                        entry["arms_found"].append(arm_tag)
                    for u in ch["candidate_uuids"]:
                        if u not in entry["candidate_uuids"]:
                            entry["candidate_uuids"].append(u)
                    bf = ch["min_dft_barrier_fwd_kcal"]
                    if bf is not None and (
                        entry["min_dft_barrier_fwd_kcal"] is None or bf < entry["min_dft_barrier_fwd_kcal"]
                    ):
                        entry["min_dft_barrier_fwd_kcal"] = bf
                        if ch["dft_channel_display"] is not None:
                            entry["dft_channel_display"] = ch["dft_channel_display"]

        union_list = sorted(
            union_strict.values(),
            key=lambda c: (_safe_float_for_sort(c["min_dft_barrier_fwd_kcal"], float("inf")), c["dft_channel_key"]),
        )
        per_parent_breakdown.append(
            {
                **pmeta,
                "primary_k": eff_primary_k,
                "n_arms_certified_strict": len(arms_cert_strict),
                "arms_certified_strict": arms_cert_strict,
                "n_distinct_dft_channels_union_strict": len(union_list),
                "distinct_channels_union_strict": union_list,
                "by_arm": by_arm_primary,
            }
        )

    # P0-1: Missingness-sensitivity & joint-parent coverage verdict guard
    arms_primary_blocks = {a: arms_out[a]["metrics_by_k"][primary_kl] for a in arm_list}
    coverage_and_verdict = compute_coverage_and_verdict(
        arm_list=arm_list,
        baseline_arm=baseline_arm,
        segad_arm=segad_arm,
        parent_ids=parent_ids,
        primary_parent_details=primary_parent_details,
        arms_primary_blocks=arms_primary_blocks,
        paired_primary=paired_by_k.get(primary_kl, {}),
        primary_k=eff_primary_k,
        delta_eq=float(delta_eq),
        min_joint_coverage_frac=float(min_joint_coverage_frac),
        n_boot=int(n_boot),
        seed=int(seed),
    )

    prefix_contamination_audit = {
        "n_events": len(prefix_contamination_events),
        "n_retroactive_k_leaks": sum(1 for e in prefix_contamination_events if e["retroactive_k_leak"]),
        "n_cross_arm_rep_replacements": sum(1 for e in prefix_contamination_events if e["cross_arm_replacement"]),
        "contaminated": len(prefix_contamination_events) > 0,
        "events": prefix_contamination_events[:100],
    }

    root = repo_root or _REPO_ROOT
    report: dict[str, Any] = {
        "schema": DECODE_REPORT_SCHEMA,
        "split": split_name,
        "track": verdicts_data.get("track"),
        "method": verdicts_data.get("method"),
        "basis": verdicts_data.get("basis"),
        "hessian_method": verdicts_data.get("hessian_method"),
        "cross_fallback_allowed": False,
        "sha256_lock": {
            "verified_before_opening_mapping_keys": True,
            "verdicts_json": str(verdicts_json),
            "verdicts_sha256_expected": expected_sha,
            "verdicts_sha256_actual": actual_sha,
            "verdicts_sha256_source": sha_source,
            "verdicts_sidecar_verified": verdicts_sidecar_verified,
            "membership_json": str(membership_json),
            "membership_sha256": membership_sha,
            "membership_sidecar_verified": membership_sidecar_verified,
            "queue_sha256": v_qsha or m_qsha,
        },
        "pre_locked_low_barrier_kcal": 40.0,
        "low_barrier_max_kcal": float(low_barrier_max_kcal),
        "baseline_arm": baseline_arm,
        "segad_arm": segad_arm,
        "bootstrap_resamples": int(n_boot),
        "bootstrap_seed": int(seed),
        "k_values": k_values,
        "primary_k": eff_primary_k,
        "parent_universe": {
            "split_npz": str(split_npz),
            "split_npz_sha256": file_sha256(split_npz),
            "n_parents": n_parents,
            "reactant_ids": parent_ids,
            "manifest_validation": manifest_validation,
        },
        "manifest_validation": manifest_validation,
        "arm_order": arm_list,
        "token_to_arm": {tok: info["arm_tag"] for tok, info in sorted(token_to_arm_info.items())},
        "unused_mapping_keys": unused_keys,
        "arms": arms_out,
        "paired_comparisons": paired_by_k,
        "coverage_and_verdict": coverage_and_verdict,
        "prefix_contamination_audit": prefix_contamination_audit,
        "per_parent_breakdown": per_parent_breakdown,
        "verdicts_summary": {
            "n_verdicts": len(verdict_by_uuid),
            "budget_exhausted": bool(verdicts_data.get("budget_exhausted")),
            "accounting": verdicts_data.get("accounting", {}),
            "finished_utc": verdicts_data.get("finished_utc"),
        },
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(root),
        "decoded_utc": utc_now_iso(),
    }

    atomic_write_json(out_json, report, write_sha256=True)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "V4-2: Blinded v4_blind DFT queue builder (zero K=1 bias) and "
            "fail-closed SHA-256-locked decoder (strictly torch-free)."
        )
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build-queue",
        help="Deduplicate opaque-token anon exports and build zero-K=1-bias DFT audit queue.",
    )
    p_build.add_argument("--anon-dir", type=Path, required=True, help="Directory containing anon_candidates_<split>_<token>.json files.")
    p_build.add_argument("--split", type=str, default="v4_blind")
    p_build.add_argument("--out-dir", type=Path, required=True)
    p_build.add_argument("--dedup-rmsd-tol", type=float, default=0.05)
    p_build.add_argument("--low-barrier-max-kcal", type=float, default=40.0)
    p_build.add_argument("--max-queue", type=int, default=64)
    p_build.add_argument("--stationary-grad-rms-tol", type=float, default=DEFAULT_STATIONARY_GRAD_RMS_TOL)
    p_build.add_argument("--stationary-grad-max-tol", type=float, default=DEFAULT_STATIONARY_GRAD_MAX_TOL)
    p_build.add_argument("--allow-improper-reflection", action="store_true")
    p_build.add_argument(
        "--dedup-scope",
        choices=("auto", "per_token", "cross_token"),
        default="auto",
        help="Cluster dedup scope: 'per_token' isolates arms, 'auto' uses per_token whenever k_idx is present.",
    )
    p_build.add_argument("--prefix-freeze", dest="prefix_freeze", action="store_true", default=True)
    p_build.add_argument("--no-prefix-freeze", dest="prefix_freeze", action="store_false")

    p_dec = sub.add_parser(
        "decode",
        help="Verify SHA-256 lock on anonymous DFT verdicts, unblind tokens, and compute paired statistics.",
    )
    p_dec.add_argument("--verdicts-json", type=Path, required=True)
    p_dec.add_argument(
        "--verdicts-sha256",
        type=str,
        required=True,
        help="Expected SHA-256 hex digest OR path to .sha256 lockfile for --verdicts-json.",
    )
    p_dec.add_argument("--membership-json", type=Path, required=True)
    p_dec.add_argument("--runs-dir", type=Path, required=True, help="Directory whose arm subdirs hold anon_mapping_key_<split>.json.")
    p_dec.add_argument("--split-npz", type=Path, required=True, help="Frozen single-ended split NPZ defining all 35 reactant_ids.")
    p_dec.add_argument("--low-barrier-max-kcal", type=float, default=40.0)
    p_dec.add_argument("--baseline-arm", type=str, default="A_kekule_zs")
    p_dec.add_argument("--out-json", type=Path, required=True)
    p_dec.add_argument("--split", type=str, default=None, help="Override split name (default: read from --membership-json).")
    p_dec.add_argument("--segad-arm", type=str, default=SEGAD_ARM_NAME)
    p_dec.add_argument("--n-boot", type=int, default=10_000)
    p_dec.add_argument("--seed", type=int, default=2026)
    p_dec.add_argument("--primary-k", type=int, default=4)
    p_dec.add_argument("--delta-eq", type=float, default=0.10)
    p_dec.add_argument("--min-joint-coverage-frac", type=float, default=0.80)
    p_dec.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional frozen split manifest JSON validated fail-closed against --split-npz via validate_manifest_split_role.",
    )
    p_dec.add_argument(
        "--manifest-expected-role",
        type=str,
        default="blind_test",
        help="Expected manifest split role for --split-npz when --manifest is passed (default: blind_test).",
    )

    return ap


def _print_decode_summary(report: dict[str, Any]) -> None:
    pk = int(report["primary_k"])
    kl = f"K={pk}"
    base = report["baseline_arm"]
    n_p = int(report["parent_universe"]["n_parents"])
    print(
        f"=== [V4-2 BLIND DECODE] split={report['split']} track={report.get('track')} "
        f"n_parents={n_p} primary={kl} baseline={base} ===",
        flush=True,
    )
    for arm in report["arm_order"]:
        b = report["arms"][arm]["metrics_by_k"][kl]
        med = f"{b['med_dft_barrier_fwd']:.2f}" if b["med_dft_barrier_fwd"] is not None else "n/a"
        print(
            f"  {arm:18s} aud={b['audited']:2d} pass={b['passed']:2d} rr={b['rerouted_certified']:2d} "
            f"fail={b['failed']:2d} bud={b['budget_exhausted']:2d} unaud={b['unaudited']:2d} | "
            f"ge1={b['ge1_count']:2d}/{n_p} ({b['ge1']:.3f}) ge2={b['ge2_count']:2d}/{n_p} "
            f"lb40={b['low_barrier_40_ge1_count']:2d}/{n_p} lb30={b['low_barrier_30_ge1_count']:2d}/{n_p} "
            f"uniq={b['uniq_channels']:2d} medEa={med}",
            flush=True,
        )
    p_blk = report["paired_comparisons"].get(kl, {})
    for ref_key, label in (("vs_baseline", base), ("vs_classical_se_gad", report["segad_arm"])):
        sub = p_blk.get(ref_key, {})
        if not sub:
            continue
        print(f"  -- Paired ({kl}) vs {label} --", flush=True)
        for other, comp in sub.items():
            g1 = comp["ge1"]
            l4 = comp["low_barrier_40_ge1"]
            uc = comp["uniq_channels"]
            print(
                f"    {other:18s} d_ge1={g1['delta']:+.3f} 95%CI=[{g1['ci95'][0]:+.3f},{g1['ci95'][1]:+.3f}] "
                f"p_mcn={g1['mcnemar']['p_value']:.4g} | "
                f"d_lb40={l4['delta']:+.3f} p_mcn={l4['mcnemar']['p_value']:.4g} | "
                f"d_ch={uc['delta']:+.3f} p_wil={uc['wilcoxon']['p_value']:.4g}",
                flush=True,
            )


def run_cli(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.command == "build-queue":
        res = build_blind_queue(
            anon_dir=args.anon_dir,
            split_name=args.split,
            out_dir=args.out_dir,
            dedup_rmsd_tol=float(args.dedup_rmsd_tol),
            low_barrier_max_kcal=float(args.low_barrier_max_kcal),
            max_queue=int(args.max_queue),
            stationary_grad_rms_tol=float(args.stationary_grad_rms_tol),
            stationary_grad_max_tol=float(args.stationary_grad_max_tol),
            allow_improper_reflection=bool(args.allow_improper_reflection),
            prefix_freeze=bool(args.prefix_freeze),
            dedup_scope=str(args.dedup_scope),
        )
        print(
            f"=== [V4-2 BUILD-QUEUE] split={args.split} tokens={res['n_tokens']} "
            f"raw={res['n_raw_candidates']} dedup={res['n_dedup_candidates']} "
            f"(<= {args.low_barrier_max_kcal:g} kcal: {res['n_low_barrier_dedup']}) "
            f"queue={res['n_queue_candidates']} (<= {args.low_barrier_max_kcal:g} kcal: {res['n_low_barrier_in_queue']}) "
            f"reactants={res['n_reactants_in_queue']} sha256={res['queue_sha256'][:12]} ===",
            flush=True,
        )
        print(f"  queue:      {res['queue_path']}", flush=True)
        print(f"  membership: {res['membership_path']}", flush=True)
        return 0

    if args.command == "decode":
        report = decode_blind_verdicts(
            verdicts_json=args.verdicts_json,
            verdicts_sha256=args.verdicts_sha256,
            membership_json=args.membership_json,
            runs_dir=args.runs_dir,
            split_npz=args.split_npz,
            low_barrier_max_kcal=float(args.low_barrier_max_kcal),
            baseline_arm=args.baseline_arm,
            out_json=args.out_json,
            split_override=args.split,
            segad_arm=args.segad_arm,
            n_boot=int(args.n_boot),
            seed=int(args.seed),
            primary_k=int(args.primary_k),
            delta_eq=float(args.delta_eq),
            min_joint_coverage_frac=float(args.min_joint_coverage_frac),
            manifest_json=args.manifest,
            manifest_expected_role=args.manifest_expected_role,
        )
        _print_decode_summary(report)
        print(f"  out_json:   {args.out_json}", flush=True)
        return 0

    raise ValueError(f"Unknown command: {args.command!r}")


def main() -> int:
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
