#!/usr/bin/env python3
"""Issue #12 (Gate V3-G2): Dual-locked blind decode, paired statistics, and 6-way verdict.

Reads BOTH frozen anonymous verdict files (Track A ``GPU4PySCF`` and Track B
``GenerativeQC``) and enforces a hard dual-lock SHA-256 + completeness + timestamp
guard **strictly BEFORE** opening ``v3_1_arm_mapping_key.json``.

Outputs (strict RFC-8259 JSON with real booleans):
  - ``v3_2_verdict_gpu4pyscf.json`` (Track A independent metrics + 6-way verdict)
  - ``v3_2_verdict_generativeqc.json`` (Track B independent metrics + 6-way verdict)
  - ``v3_2_cross_engine_concordance.json`` (common-UUID agreement, Cohen's kappa,
    shared-pass Kabsch TS RMSD, |d_nu1|, barrier MAE/MedAE, speedup, verdict agreement)

Strictly torch-free (safe in ``xtbflow-qc``, ``xtbflow``, or offline ``uv``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import re
import socket
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import kabsch_rmsd
from rxnrlvr.rlvr.metrics import (
    exact_mcnemar_pvalue,
    paired_wilcoxon_pvalue,
    parent_grouped_bootstrap,
    wilson_ci,
)

ANON_VERDICTS_SCHEMA = "rxnrlvr-v3-2-anon-verdicts/v1"
VERDICT_REPORT_SCHEMA = "rxnrlvr-v3-2-track-verdict/v1"
CONCORDANCE_SCHEMA = "rxnrlvr-v3-2-cross-engine-concordance/v1"

CANONICAL_ARM_ORDER: tuple[str, ...] = (
    "A",
    "B",
    "C",
    "D0",
    "D1",
    "E",
    "F0",
    "F",
    "Classical_SE_GAD",
)
TRAINED_ARMS: tuple[str, ...] = ("B", "C", "D0", "D1", "E", "F0", "F")
SEGAD_ARM_NAME = "Classical_SE_GAD"
SCALING_ARM_RE = re.compile(r"^(?P<base>[A-Za-z][A-Za-z0-9]*)[@_:](?P<stage>0k|15k|30k|45k)$")

SIX_WAY_VERDICTS: tuple[str, ...] = (
    "GO_DISTILL_DOMINANT",
    "GO_COORD_RL_GAIN",
    "GO_EVENT_RL_GAIN",
    "PIVOT_INIT",
    "PIVOT_VERIFIER",
    "INCONCLUSIVE",
)


# ---------------------------------------------------------------------------
# Strict JSON, hashing, timestamp, and seeding helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_iso(raw: Any, *, field_name: str = "finished_utc") -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing or non-string UTC timestamp in {field_name!r}")
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp {raw!r} in {field_name!r} must include timezone (UTC 'Z' or '+00:00')")
    return dt.astimezone(timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _derive_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def json_sanitize(obj: Any) -> Any:
    """Convert NumPy scalars / NaN / Inf into strict RFC-8259 JSON values (bool before int!)."""
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(json_sanitize(payload), indent=2, allow_nan=False) + "\n").encode("utf-8")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha256_bytes(raw)


def write_sha256_sidecar(target_path: Path, digest: str) -> Path:
    sidecar = Path(f"{target_path}.sha256")
    tmp = sidecar.with_name(f".{sidecar.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        fh.write(f"{digest}  {target_path.name}\n".encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, sidecar)
    return sidecar


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _read_sidecar_sha256(sidecar: Path) -> str:
    text = sidecar.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty SHA-256 lockfile: {sidecar}")
    token = text.split()[0].strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError(f"Malformed SHA-256 digest {token!r} in lockfile {sidecar}")
    return token


# ---------------------------------------------------------------------------
# Hard dual-lock guard (runs strictly BEFORE opening mapping_key!)
# ---------------------------------------------------------------------------


def _verify_single_verdict_file(
    path: Path,
    *,
    expected_track: str,
    expected_queue_sha: str,
    queue_uuids: set[str],
    decode_start_utc: datetime,
    require_lockfile: bool,
    allow_partial_queue: bool,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dual-lock REJECTED: missing Track {expected_track!r} anonymous verdicts file: {path}"
        )
    actual_sha = file_sha256(path)
    sidecar = Path(f"{path}.sha256")
    sidecar_checked = False
    if sidecar.is_file():
        locked_sha = _read_sidecar_sha256(sidecar)
        if locked_sha != actual_sha:
            raise ValueError(
                f"Dual-lock REJECTED: SHA-256 tamper/mismatch on {path}: "
                f"lockfile={locked_sha} actual={actual_sha}"
            )
        sidecar_checked = True
    elif require_lockfile:
        raise FileNotFoundError(
            f"Dual-lock REJECTED: missing required .sha256 lockfile {sidecar} for {path}"
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Dual-lock REJECTED: {path} is not a JSON object")
    if data.get("schema") != ANON_VERDICTS_SCHEMA:
        raise ValueError(
            f"Dual-lock REJECTED: unexpected schema {data.get('schema')!r} in {path} "
            f"(expected {ANON_VERDICTS_SCHEMA!r})"
        )
    if data.get("track") != expected_track:
        raise ValueError(
            f"Dual-lock REJECTED: track mismatch in {path}: expected {expected_track!r}, "
            f"got {data.get('track')!r}"
        )
    if bool(data.get("dry_run")):
        raise ValueError(f"Dual-lock REJECTED: {path} has dry_run=true")
    if data.get("cross_fallback_allowed") is not False:
        raise ValueError(
            f"Dual-lock REJECTED: {path} must declare cross_fallback_allowed=false, "
            f"got {data.get('cross_fallback_allowed')!r}"
        )
    if data.get("queue_sha256") != expected_queue_sha:
        raise ValueError(
            f"Dual-lock REJECTED: queue_sha256 mismatch in {path}: "
            f"expected {expected_queue_sha}, got {data.get('queue_sha256')!r}"
        )

    fin_dt = parse_utc_iso(data.get("finished_utc"), field_name=f"{path.name}:finished_utc")
    if not (fin_dt < decode_start_utc):
        raise ValueError(
            f"Dual-lock REJECTED: {path} finished_utc={data.get('finished_utc')!r} is NOT "
            f"strictly before decode_start_utc={decode_start_utc.isoformat()}"
        )

    verdicts = data.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError(f"Dual-lock REJECTED: {path} missing 'verdicts' list")

    seen: set[str] = set()
    for i, v in enumerate(verdicts):
        if not isinstance(v, dict):
            raise ValueError(f"Dual-lock REJECTED: {path} verdicts[{i}] is not an object")
        u = v.get("candidate_uuid")
        if not isinstance(u, str) or not u.strip():
            raise ValueError(f"Dual-lock REJECTED: {path} verdicts[{i}] missing candidate_uuid")
        if u in seen:
            raise ValueError(f"Dual-lock REJECTED: duplicate candidate_uuid {u!r} in {path}")
        seen.add(u)
        if u not in queue_uuids:
            raise ValueError(f"Dual-lock REJECTED: {path} verdict uuid {u!r} not in queue")
        if v.get("engine_track") != expected_track:
            raise ValueError(
                f"Dual-lock REJECTED: {path} verdict {u!r} has engine_track={v.get('engine_track')!r} "
                f"!= {expected_track!r}"
            )

    missing_uuids = sorted(queue_uuids - seen)
    if missing_uuids and not allow_partial_queue:
        raise ValueError(
            f"Dual-lock REJECTED: {path} incomplete — missing {len(missing_uuids)}/{len(queue_uuids)} "
            f"queue candidate_uuids (first 5: {missing_uuids[:5]}). "
            "Pass --allow-partial-queue only if auditing a deliberate shared prefix."
        )

    lock_meta = {
        "path": str(path),
        "sha256": actual_sha,
        "sidecar_lockfile_verified": sidecar_checked,
        "finished_utc": data.get("finished_utc"),
        "n_verdicts": len(verdicts),
        "n_missing_from_queue": len(missing_uuids),
        "budget_exhausted": bool(data.get("budget_exhausted")),
    }
    return data, actual_sha, lock_meta


def verify_dual_lock_and_load(
    *,
    queue_path: Path,
    verdicts_a_path: Path,
    verdicts_b_path: Path,
    mapping_key_path: Path,
    require_lockfiles: bool = False,
    allow_partial_queue: bool = False,
    decode_start_utc: datetime | None = None,
) -> dict[str, Any]:
    """Verify BOTH anonymous verdict files strictly BEFORE opening ``mapping_key_path``."""
    now_utc = decode_start_utc if decode_start_utc is not None else datetime.now(timezone.utc)
    if not queue_path.is_file():
        raise FileNotFoundError(f"Blind queue JSON not found: {queue_path}")
    queue_bytes = queue_path.read_bytes()
    queue_sha = sha256_bytes(queue_bytes)
    queue_data = json.loads(queue_bytes.decode("utf-8"))
    if not isinstance(queue_data, dict) or not isinstance(queue_data.get("candidates"), list):
        raise ValueError(f"Invalid blind queue JSON: {queue_path}")
    cand_by_uuid: dict[str, dict[str, Any]] = {}
    for i, c in enumerate(queue_data["candidates"]):
        if not isinstance(c, dict) or not isinstance(c.get("candidate_uuid"), str) or not c["candidate_uuid"].strip():
            raise ValueError(f"Invalid candidate[{i}] missing candidate_uuid in {queue_path}")
        u = str(c["candidate_uuid"])
        if u in cand_by_uuid:
            raise ValueError(f"Duplicate candidate_uuid {u!r} in blind queue {queue_path}")
        cand_by_uuid[u] = c
    queue_uuids = set(cand_by_uuid.keys())

    # Verify BOTH tracks before touching mapping_key_path!
    data_a, sha_a, lock_a = _verify_single_verdict_file(
        verdicts_a_path,
        expected_track="gpu4pyscf",
        expected_queue_sha=queue_sha,
        queue_uuids=queue_uuids,
        decode_start_utc=now_utc,
        require_lockfile=require_lockfiles,
        allow_partial_queue=allow_partial_queue,
    )
    data_b, sha_b, lock_b = _verify_single_verdict_file(
        verdicts_b_path,
        expected_track="generativeqc",
        expected_queue_sha=queue_sha,
        queue_uuids=queue_uuids,
        decode_start_utc=now_utc,
        require_lockfile=require_lockfiles,
        allow_partial_queue=allow_partial_queue,
    )

    # Dual lock satisfied — NOW safe to open the sealed arm mapping key.
    if not mapping_key_path.is_file():
        raise FileNotFoundError(f"Arm mapping key JSON not found: {mapping_key_path}")
    key_bytes = mapping_key_path.read_bytes()
    key_sha = sha256_bytes(key_bytes)
    key_sidecar = Path(f"{mapping_key_path}.sha256")
    key_sidecar_verified = False
    if key_sidecar.is_file():
        locked_key_sha = _read_sidecar_sha256(key_sidecar)
        if locked_key_sha != key_sha:
            raise ValueError(
                f"Dual-lock REJECTED: SHA-256 tamper/mismatch on mapping key {mapping_key_path}: "
                f"lockfile={locked_key_sha} actual={key_sha}"
            )
        key_sidecar_verified = True
    mapping_key = json.loads(key_bytes.decode("utf-8"))
    if not isinstance(mapping_key, dict):
        raise ValueError(f"Mapping key {mapping_key_path} must be a JSON object")
    if mapping_key.get("anon_queue_sha256") != queue_sha:
        raise ValueError(
            f"Dual-lock REJECTED: mapping_key['anon_queue_sha256']={mapping_key.get('anon_queue_sha256')!r} "
            f"!= queue_sha256={queue_sha!r}"
        )
    u2m = mapping_key.get("uuid_to_members")
    if not isinstance(u2m, dict):
        raise ValueError(f"Mapping key {mapping_key_path} missing 'uuid_to_members' dict")
    if set(u2m.keys()) != queue_uuids:
        raise ValueError(
            f"Mapping key uuid_to_members bijection failed: "
            f"key_only={len(set(u2m) - queue_uuids)} queue_only={len(queue_uuids - set(u2m))}"
        )

    return {
        "decode_start_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "queue_path": str(queue_path),
        "queue_sha256": queue_sha,
        "queue_data": queue_data,
        "cand_by_uuid": cand_by_uuid,
        "mapping_key_path": str(mapping_key_path),
        "mapping_key_sha256": key_sha,
        "mapping_key": mapping_key,
        "track_a_data": data_a,
        "track_a_sha256": sha_a,
        "track_b_data": data_b,
        "track_b_sha256": sha_b,
        "dual_lock": {
            "verified_before_opening_mapping_key": True,
            "decode_start_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "queue_sha256": queue_sha,
            "mapping_key_sha256": key_sha,
            "mapping_key_sidecar_verified": key_sidecar_verified,
            "gpu4pyscf": lock_a,
            "generativeqc": lock_b,
        },
    }


# ---------------------------------------------------------------------------
# Auxiliary loaders (World C summary & C_train training summaries)
# ---------------------------------------------------------------------------


def load_world_c_and_train_info(
    world_c_summary_path: Path | None,
    train_summary_specs: list[str] | None,
    train_runs_dir: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    wc_arms_obj: dict[str, Any] | None = None
    c_train: dict[str, int] = {"A": 0}

    if world_c_summary_path is not None:
        if not world_c_summary_path.is_file():
            raise FileNotFoundError(f"--world-c-summary not found: {world_c_summary_path}")
        raw = json.loads(world_c_summary_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if raw.get("schema") == "rxnrlvr-v3-1-six-arm-matrix-online/v1":
                wc_arms_obj = raw.get("world_c") if isinstance(raw.get("world_c"), dict) else None
                tr = raw.get("training_runs", {})
                if isinstance(tr, dict):
                    for k, rec in tr.items():
                        if isinstance(rec, dict) and rec.get("oracle_calls_used") is not None:
                            c_train[str(k)] = int(rec["oracle_calls_used"])
            else:
                wc_arms_obj = raw

    if train_runs_dir is not None:
        if not train_runs_dir.is_dir():
            raise FileNotFoundError(f"--train-runs-dir not found or not a directory: {train_runs_dir}")
        for fp in sorted(train_runs_dir.glob("**/arm_*_summary.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("arm") and d.get("oracle_calls_used") is not None:
                tag = d.get("tag")
                key = f"{d['arm']}_{tag}" if tag else str(d["arm"])
                c_train[key] = int(d["oracle_calls_used"])

    for spec in train_summary_specs or []:
        if ":" in spec and not Path(spec).is_file():
            arm_label, p_str = spec.split(":", 1)
            fp = Path(p_str)
            d = json.loads(fp.read_text(encoding="utf-8"))
            c_train[arm_label.strip()] = int(d["oracle_calls_used"])
        else:
            fp = Path(spec)
            d = json.loads(fp.read_text(encoding="utf-8"))
            base_arm = str(d.get("arm", fp.stem))
            tag = d.get("tag")
            arm_label = f"{base_arm}_{tag}" if tag else base_arm
            c_train[arm_label] = int(d["oracle_calls_used"])

    return wc_arms_obj, c_train


# ---------------------------------------------------------------------------
# Paired bootstrap (95% CI + 90% CI TOST equivalence) & McNemar / Wilcoxon
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Paired bootstrap of ``delta = b - a`` returning 95% and 90% percentile CIs."""
    n = len(a_vals)
    if n != len(b_vals):
        raise ValueError("Paired lists must have equal length")
    if n == 0:
        return {
            "n_parents": 0,
            "mean_a": None,
            "mean_b": None,
            "delta": None,
            "ci95": [None, None],
            "ci90": [None, None],
        }
    va = np.asarray(a_vals, dtype=np.float64)
    vb = np.asarray(b_vals, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    diffs = (vb[idx] - va[idx]).mean(axis=1)
    return {
        "n_parents": n,
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "delta": float((vb - va).mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "ci90": [float(np.percentile(diffs, 5.0)), float(np.percentile(diffs, 95.0))],
    }


def _compare_arm_blocks(
    base_arm: str,
    base_block: dict[str, Any],
    other_arm: str,
    other_block: dict[str, Any],
    *,
    delta_eq: float,
    n_boot: int,
    seed: int,
    track: str,
    k_label: str,
) -> dict[str, Any]:
    b_map = {d["reactant_id"]: d for d in base_block["per_parent"]}
    o_map = {d["reactant_id"]: d for d in other_block["per_parent"]}
    shared = sorted(set(b_map) & set(o_map))

    b_ge1 = [bool(b_map[r]["has_ge_1_channel"]) for r in shared]
    o_ge1 = [bool(o_map[r]["has_ge_1_channel"]) for r in shared]
    b_ge2 = [bool(b_map[r]["has_ge_2_channels"]) for r in shared]
    o_ge2 = [bool(o_map[r]["has_ge_2_channels"]) for r in shared]
    b_ge3 = [bool(b_map[r]["has_ge_3_channels"]) for r in shared]
    o_ge3 = [bool(o_map[r]["has_ge_3_channels"]) for r in shared]
    b_cnt = [float(b_map[r]["n_unique_channels"]) for r in shared]
    o_cnt = [float(o_map[r]["n_unique_channels"]) for r in shared]

    tag = f"{track}:{k_label}:{base_arm}_vs_{other_arm}"
    boot_ge1 = paired_bootstrap_ci(
        [float(x) for x in b_ge1], [float(x) for x in o_ge1], n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge1")
    )
    boot_ge2 = paired_bootstrap_ci(
        [float(x) for x in b_ge2], [float(x) for x in o_ge2], n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge2")
    )
    boot_ge3 = paired_bootstrap_ci(
        [float(x) for x in b_ge3], [float(x) for x in o_ge3], n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge3")
    )
    boot_cnt = paired_bootstrap_ci(
        b_cnt, o_cnt, n_boot=n_boot, seed=_derive_seed(seed, tag + ":cnt")
    )

    mcn_ge1 = exact_mcnemar_pvalue(b_ge1, o_ge1)
    mcn_ge2 = exact_mcnemar_pvalue(b_ge2, o_ge2)
    mcn_ge3 = exact_mcnemar_pvalue(b_ge3, o_ge3)
    wil_cnt = paired_wilcoxon_pvalue(b_cnt, o_cnt)

    bar_shared = [
        r for r in shared if b_map[r]["min_barrier_kcal"] is not None and o_map[r]["min_barrier_kcal"] is not None
    ]
    wil_bar = (
        paired_wilcoxon_pvalue(
            [float(b_map[r]["min_barrier_kcal"]) for r in bar_shared],
            [float(o_map[r]["min_barrier_kcal"]) for r in bar_shared],
        )
        if bar_shared
        else None
    )

    lo90, hi90 = boot_ge1["ci90"]
    lo95, hi95 = boot_ge1["ci95"]
    delta_ge1 = boot_ge1["delta"]
    tost_equiv = bool(
        len(shared) > 0
        and lo90 is not None
        and hi90 is not None
        and (lo90 > -float(delta_eq))
        and (hi90 < float(delta_eq))
    )
    ci95_pos = bool(lo95 is not None and lo95 > 0.0)
    mcn_sig = bool(mcn_ge1["p_value"] < 0.05)
    rel_better = bool(delta_ge1 is not None and delta_ge1 > 0.0 and ci95_pos and mcn_sig)
    rel_better_ch = bool(
        boot_cnt["delta"] is not None
        and boot_cnt["delta"] > 0.0
        and boot_cnt["ci95"][0] is not None
        and boot_cnt["ci95"][0] > 0.0
        and wil_cnt["p_value"] < 0.05
    )

    return {
        "baseline": base_arm,
        "other": other_arm,
        "n_shared_parents": len(shared),
        "bootstrap_ge_1": boot_ge1,
        "bootstrap_ge_2": boot_ge2,
        "bootstrap_ge_3": boot_ge3,
        "bootstrap_unique_channels": boot_cnt,
        "mcnemar_ge_1": mcn_ge1,
        "mcnemar_ge_2": mcn_ge2,
        "mcnemar_ge_3": mcn_ge3,
        "wilcoxon_unique_channels": wil_cnt,
        "wilcoxon_min_barrier_kcal": wil_bar,
        "ci95_excludes_zero_ge_1": ci95_pos,
        "mcnemar_p_lt_005_ge_1": mcn_sig,
        "reliably_better_ge_1": rel_better,
        "reliably_better_unique_channels": rel_better_ch,
        "tost_equivalence_ge_1": {
            "delta_eq": float(delta_eq),
            "bounds": [-float(delta_eq), float(delta_eq)],
            "ci90": [lo90, hi90],
            "equivalent": tost_equiv,
            "method": "paired_bootstrap_90pct_ci_strictly_inside_bounds",
        },
    }


def _safe_parent_boot(
    parent_vals: dict[str, float], *, n_boot: int, seed: int
) -> dict[str, Any]:
    if not parent_vals:
        return {"mean": None, "ci95": [None, None], "n_parents": 0}
    return parent_grouped_bootstrap(parent_vals, n_boot=int(n_boot), seed=int(seed))


# ---------------------------------------------------------------------------
# Six-way falsifiable verdict (Issue #12 L282-289)
# ---------------------------------------------------------------------------


def compute_six_way_verdict(
    *,
    arm_blocks_primary: dict[str, dict[str, Any]],
    paired_primary: dict[str, dict[str, Any]],
    world_c_summary: dict[str, Any] | None,
    delta_eq: float,
) -> dict[str, Any]:
    """Compute the pre-registered 6-way falsifiable verdict on one track (zero post-hoc editing)."""
    arms_present = set(arm_blocks_primary.keys())
    d_arm = "D1" if "D1" in arms_present else ("D0" if "D0" in arms_present else "D")

    def _pair(base: str, other: str) -> dict[str, Any] | None:
        return paired_primary.get(f"{other}_vs_{base}")

    def _better(other: str, base: str) -> bool:
        p = _pair(base, other)
        return bool(p is not None and p.get("reliably_better_ge_1") is True)

    def _tost_eq(a: str, b: str) -> bool:
        p = _pair(a, b) or _pair(b, a)
        return bool(p is not None and p.get("tost_equivalence_ge_1", {}).get("equivalent") is True)

    # Check online GFN2 significance vs A from world_c_summary (if provided)
    online_sig_arms: list[str] = []
    if isinstance(world_c_summary, dict):
        p_vs_a = world_c_summary.get("paired_vs_A", {})
        if isinstance(p_vs_a, dict):
            for arm_n in TRAINED_ARMS:
                entry = p_vs_a.get(arm_n)
                if not isinstance(entry, dict):
                    continue
                blk = entry.get("K=4")
                if blk is None:
                    k_numeric: list[tuple[int, str]] = []
                    for k_name in entry:
                        if isinstance(k_name, str) and k_name.startswith("K="):
                            try:
                                k_numeric.append((int(k_name[2:]), k_name))
                            except ValueError:
                                continue
                    if k_numeric:
                        k_numeric.sort(key=lambda t: t[0], reverse=True)
                        blk = entry[k_numeric[0][1]]
                if not isinstance(blk, dict):
                    continue
                mcn = blk.get("mcnemar_ge_1_channel") or blk.get("mcnemar_ge_1")
                if (
                    isinstance(mcn, dict)
                    and mcn.get("p_value") is not None
                    and float(mcn["p_value"]) < 0.05
                    and int(mcn.get("n_b_only", 0)) > int(mcn.get("n_a_only", 0))
                ):
                    online_sig_arms.append(arm_n)

    trained_present = [a for a in TRAINED_ARMS if a in arms_present]
    dft_better_than_a = [a for a in trained_present if _better(a, "A")]
    has_a = "A" in arms_present

    d1_vs_d0 = _pair("D0", "D1")
    d_vs_e = _pair(d_arm, "E")
    f_targets = [d_arm, "E", "F0", "A"]
    f_all_present = ("F" in arms_present) and all(t in arms_present for t in f_targets)

    diagnostics: dict[str, Any] = {
        "d_arm_used": d_arm,
        "arms_present": sorted(arms_present),
        "trained_arms_present": trained_present,
        "delta_eq": float(delta_eq),
        "dft_arms_reliably_better_than_A": dft_better_than_a,
        "online_gfn2_arms_sig_better_than_A": online_sig_arms,
        "D_approx_E_tost": _tost_eq(d_arm, "E") if (d_arm in arms_present and "E" in arms_present) else None,
        "D_vs_E_ci90": d_vs_e["tost_equivalence_ge_1"]["ci90"] if d_vs_e is not None else None,
        "D_better_than_A": _better(d_arm, "A") if (d_arm in arms_present and has_a) else None,
        "D_better_than_C": _better(d_arm, "C") if (d_arm in arms_present and "C" in arms_present) else None,
        "D_better_than_E": (
            bool(
                d_vs_e is not None
                and d_vs_e["bootstrap_ge_1"]["delta"] is not None
                and d_vs_e["bootstrap_ge_1"]["delta"] < 0.0
                and d_vs_e["bootstrap_ge_1"]["ci95"][1] is not None
                and d_vs_e["bootstrap_ge_1"]["ci95"][1] < 0.0
                and d_vs_e.get("mcnemar_p_lt_005_ge_1") is True
            )
            if (d_arm in arms_present and "E" in arms_present)
            else None
        ),
        "E_better_than_D": _better("E", d_arm) if ("E" in arms_present and d_arm in arms_present) else None,
        "E_better_than_A": _better("E", "A") if ("E" in arms_present and has_a) else None,
        "F_all_reference_arms_present": f_all_present,
        "F_better_than_targets": {t: _better("F", t) for t in f_targets if t in arms_present and "F" in arms_present},
        "D1_vs_D0_delta_ge_1": d1_vs_d0["bootstrap_ge_1"]["delta"] if d1_vs_d0 is not None else None,
        "D1_vs_D0_mcnemar_p": d1_vs_d0["mcnemar_ge_1"]["p_value"] if d1_vs_d0 is not None else None,
        "D1_vs_D0_reliably_better": d1_vs_d0["reliably_better_ge_1"] if d1_vs_d0 is not None else None,
    }

    if f_all_present and all(_better("F", t) for t in f_targets):
        return {
            "verdict": "GO_EVENT_RL_GAIN",
            "formal_gate": "GO",
            "unlocks_issue_13": True,
            "summary": "F reliably outperforms D, E, F0, and A on blinded hybrid-DFT >=1-channel hit rate.",
            "diagnostics": diagnostics,
        }

    if ("E" in arms_present and d_arm in arms_present and has_a) and _better("E", d_arm) and _better("E", "A"):
        return {
            "verdict": "GO_COORD_RL_GAIN",
            "formal_gate": "GO",
            "unlocks_issue_13": True,
            "summary": f"E reliably outperforms both {d_arm} and A on blinded hybrid-DFT >=1-channel hit rate.",
            "diagnostics": diagnostics,
        }

    if (
        (d_arm in arms_present and "E" in arms_present and has_a and "C" in arms_present)
        and _tost_eq(d_arm, "E")
        and _better(d_arm, "A")
        and _better(d_arm, "C")
    ):
        return {
            "verdict": "GO_DISTILL_DOMINANT",
            "formal_gate": "GO",
            "unlocks_issue_13": True,
            "summary": (
                f"{d_arm} ≈ E within pre-registered ±{delta_eq:.3f} TOST equivalence bounds, "
                f"and {d_arm} reliably outperforms both A and C."
            ),
            "diagnostics": diagnostics,
        }

    if has_a and trained_present and not dft_better_than_a:
        # Check PIVOT_VERIFIER: online GFN2 significantly improved, yet DFT shows no corresponding gain
        if online_sig_arms:
            no_dft_gain_on_online = True
            for a in online_sig_arms:
                p = _pair("A", a)
                if p is None:
                    no_dft_gain_on_online = False
                    break
                hi95 = p["bootstrap_ge_1"]["ci95"][1]
                if hi95 is None or hi95 > float(delta_eq):
                    no_dft_gain_on_online = False
                    break
            if no_dft_gain_on_online:
                return {
                    "verdict": "PIVOT_VERIFIER",
                    "formal_gate": "PIVOT",
                    "unlocks_issue_13": False,
                    "summary": (
                        f"Online GFN2 improved significantly over A ({online_sig_arms}), "
                        "but independent hybrid-DFT certification shows no reliable improvement."
                    ),
                    "diagnostics": diagnostics,
                }

        # Check PIVOT_INIT: none of B..F beats A AND upper 95% CI bounds rule out > +delta_eq gain
        all_ruled_out = True
        for a in trained_present:
            p = _pair("A", a)
            if p is None:
                all_ruled_out = False
                break
            hi95 = p["bootstrap_ge_1"]["ci95"][1]
            if hi95 is None or hi95 > float(delta_eq):
                all_ruled_out = False
                break
        if all_ruled_out:
            return {
                "verdict": "PIVOT_INIT",
                "formal_gate": "PIVOT",
                "unlocks_issue_13": False,
                "summary": (
                    f"No trained arm (B–F) exceeds A in blinded DFT, and all paired 95% CI upper bounds "
                    f"are <= +{delta_eq:.3f}; pivot to testing A vs Classical_SE_GAD."
                ),
                "diagnostics": diagnostics,
            }

    return {
        "verdict": "INCONCLUSIVE",
        "formal_gate": "INCONCLUSIVE",
        "unlocks_issue_13": False,
        "summary": (
            "Confidence intervals or sample size do not separate the pre-registered contrasts "
            "(neither a GO branch, TOST equivalence, nor a ruled-out PIVOT condition is satisfied)."
        ),
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Independent single-track decoding
# ---------------------------------------------------------------------------


def _order_arms(arms: set[str]) -> list[str]:
    ordered = [a for a in CANONICAL_ARM_ORDER if a in arms]
    extras = sorted(arms - set(ordered))
    return ordered + extras


def _collect_parent_universe(
    cand_by_uuid: dict[str, dict[str, Any]],
    world_c_summary: dict[str, Any] | None,
) -> tuple[list[str], str]:
    ids: set[str] = set()
    source = "queue_reactants_only"
    if isinstance(world_c_summary, dict):
        arms_map = world_c_summary.get("arms", {})
        if isinstance(arms_map, dict):
            for rep in arms_map.values():
                if not isinstance(rep, dict):
                    continue
                mk = rep.get("metrics_by_k", {})
                if isinstance(mk, dict):
                    for blk in mk.values():
                        if isinstance(blk, dict):
                            for pr in blk.get("per_reactant", []):
                                if isinstance(pr, dict) and pr.get("reactant_id"):
                                    ids.add(str(pr["reactant_id"]))
            if ids:
                source = "world_c_summary_union_queue"
    for c in cand_by_uuid.values():
        if c.get("reactant_id"):
            ids.add(str(c["reactant_id"]))
    return sorted(ids), source


def _get_test_ef_calls(
    arm: str,
    k_val: int,
    members_in_k: list[tuple[str, dict[str, Any]]],
    world_c_summary: dict[str, Any] | None,
) -> tuple[float, str]:
    if isinstance(world_c_summary, dict):
        arms_map = world_c_summary.get("arms", {})
        rep = arms_map.get(arm) if isinstance(arms_map, dict) else None
        if isinstance(rep, dict):
            mk = rep.get("metrics_by_k", {})
            blk = mk.get(f"K={k_val}") if isinstance(mk, dict) else None
            if isinstance(blk, dict) and blk.get("oracle_calls") is not None:
                return float(blk["oracle_calls"]), "world_c_summary_metrics_by_k"
            if rep.get("oracle_calls") is not None and rep.get("k_max") is not None:
                km = max(1, int(rep["k_max"]))
                if k_val >= km:
                    return float(rep["oracle_calls"]), "world_c_summary_arm_total"
                return float(rep["oracle_calls"]) * (float(k_val) / float(km)), "world_c_summary_linear_interp"
    return float(sum(int(m.get("search_cost_evals", 0)) for _, m in members_in_k)), "queue_member_search_cost_fallback"


def decode_single_track(
    *,
    track: str,
    anon_data: dict[str, Any],
    cand_by_uuid: dict[str, dict[str, Any]],
    mapping_key: dict[str, Any],
    world_c_summary: dict[str, Any] | None,
    c_train: dict[str, int],
    dual_lock: dict[str, Any],
    delta_eq: float,
    low_barrier_max_kcal: float | None,
    n_boot: int,
    seed: int,
    repo_root: Path,
) -> dict[str, Any]:
    verdict_by_uuid = {str(v["candidate_uuid"]): v for v in anon_data.get("verdicts", [])}
    u2m: dict[str, list[dict[str, Any]]] = mapping_key["uuid_to_members"]

    # Map candidate_uuid -> number of distinct arms sharing it (for prorated DFT cost)
    arms_per_uuid: dict[str, set[str]] = {
        u: {str(m["arm"]) for m in mems} for u, mems in u2m.items()
    }

    all_arms: set[str] = {str(a) for a in mapping_key.get("observed_arms", [])}
    for mems in u2m.values():
        for m in mems:
            all_arms.add(str(m["arm"]))
    if isinstance(world_c_summary, dict) and isinstance(world_c_summary.get("arms"), dict):
        all_arms.update(str(a) for a in world_c_summary["arms"].keys())
    arm_list = _order_arms(all_arms)

    parent_ids, parent_source = _collect_parent_universe(cand_by_uuid, world_c_summary)
    n_parents = len(parent_ids)

    # Index members by arm
    members_by_arm: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    max_k_global = 4
    max_k_by_arm: dict[str, int] = defaultdict(lambda: 4)
    for u, mems in u2m.items():
        for m in mems:
            a = str(m["arm"])
            k1 = int(m.get("k_1based", int(m.get("k_index", 0)) + 1))
            members_by_arm[a].append((u, m))
            if k1 > max_k_global and a != SEGAD_ARM_NAME:
                max_k_global = k1
            if k1 > max_k_by_arm[a]:
                max_k_by_arm[a] = k1

    if isinstance(world_c_summary, dict) and isinstance(world_c_summary.get("arms"), dict):
        for a, rep in world_c_summary["arms"].items():
            if isinstance(rep, dict) and rep.get("k_max") is not None:
                km = int(rep["k_max"])
                max_k_by_arm[str(a)] = max(max_k_by_arm[str(a)], km)
                if str(a) != SEGAD_ARM_NAME and km > max_k_global:
                    max_k_global = km

    k_list = [2, 4]
    if max_k_global >= 8:
        k_list.append(8)
    elif max_k_global > 4:
        k_list.append(max_k_global)

    def _is_passed(v: dict[str, Any] | None) -> bool:
        if v is None:
            return False
        if v.get("passed_full_certification") is not True:
            return False
        if bool(v.get("budget_exhausted")):
            return False
        if low_barrier_max_kcal is not None:
            bf = _finite_float_or_none(v.get("dft_barrier_fwd_kcal"))
            if bf is None or bf > float(low_barrier_max_kcal):
                return False
        return True

    def _eval_arm_k(arm: str, k_val: int) -> dict[str, Any]:
        mems_k = [
            (u, m)
            for u, m in members_by_arm.get(arm, [])
            if int(m.get("k_1based", int(m.get("k_index", 0)) + 1)) <= k_val
        ]
        chans_by_parent: dict[str, set[str]] = {r: set() for r in parent_ids}
        bars_by_parent: dict[str, list[float]] = {r: [] for r in parent_ids}
        first_k_by_parent: dict[str, int | None] = {r: None for r in parent_ids}

        raw_passed = 0
        raw_failed = 0
        raw_budget = 0
        raw_unaudited = 0
        fail_reasons: Counter[str] = Counter()
        uniq_uuids_k: set[str] = set()

        for u, m in mems_k:
            uniq_uuids_k.add(u)
            cand = cand_by_uuid[u]
            rid = str(cand.get("reactant_id", ""))
            v = verdict_by_uuid.get(u)
            if v is None:
                raw_unaudited += 1
                fail_reasons["unaudited"] += 1
                continue
            if bool(v.get("budget_exhausted")):
                raw_budget += 1
                fail_reasons[str(v.get("failure_reason") or "budget_exhausted")] += 1
                continue
            if not _is_passed(v):
                raw_failed += 1
                fail_reasons[str(v.get("failure_reason") or "failed")] += 1
                continue
            raw_passed += 1
            ck = str(v.get("dft_channel_key") or cand.get("canonical_channel_key") or u)
            if rid in chans_by_parent:
                chans_by_parent[rid].add(ck)
                bf = _finite_float_or_none(v.get("dft_barrier_fwd_kcal"))
                if bf is not None:
                    bars_by_parent[rid].append(bf)
                k1 = int(m.get("k_1based", int(m.get("k_index", 0)) + 1))
                prev_fk = first_k_by_parent[rid]
                if prev_fk is None or k1 < prev_fk:
                    first_k_by_parent[rid] = k1

        # Unique-UUID status & DFT cost attribution
        uniq_passed = 0
        uniq_failed = 0
        uniq_budget = 0
        uniq_unaudited = 0
        dft_calls_gross = 0
        dft_gpu_gross = 0.0
        dft_calls_prorated = 0.0
        dft_gpu_prorated = 0.0
        for u in uniq_uuids_k:
            v = verdict_by_uuid.get(u)
            if v is None:
                uniq_unaudited += 1
                continue
            n_share = max(1, len(arms_per_uuid.get(u, {arm})))
            cu = int(v.get("dft_calls_uncached", 0))
            gs = float(v.get("gpu_sec", 0.0))
            dft_calls_gross += cu
            dft_gpu_gross += gs
            dft_calls_prorated += cu / n_share
            dft_gpu_prorated += gs / n_share
            if bool(v.get("budget_exhausted")):
                uniq_budget += 1
            elif _is_passed(v):
                uniq_passed += 1
            else:
                uniq_failed += 1

        per_parent: list[dict[str, Any]] = []
        ge1_map: dict[str, float] = {}
        ge2_map: dict[str, float] = {}
        ge3_map: dict[str, float] = {}
        cnt_map: dict[str, float] = {}
        min_bars: list[float] = []
        for r in parent_ids:
            nc = len(chans_by_parent[r])
            h1, h2, h3 = nc >= 1, nc >= 2, nc >= 3
            mb = min(bars_by_parent[r]) if bars_by_parent[r] else None
            if mb is not None:
                min_bars.append(mb)
            ge1_map[r] = 1.0 if h1 else 0.0
            ge2_map[r] = 1.0 if h2 else 0.0
            ge3_map[r] = 1.0 if h3 else 0.0
            cnt_map[r] = float(nc)
            per_parent.append(
                {
                    "reactant_id": r,
                    "n_unique_channels": nc,
                    "has_ge_1_channel": h1,
                    "has_ge_2_channels": h2,
                    "has_ge_3_channels": h3,
                    "min_barrier_kcal": mb,
                    "first_success_k": first_k_by_parent[r],
                }
            )

        n_ge1 = sum(1 for r in parent_ids if ge1_map[r] > 0.0)
        n_ge2 = sum(1 for r in parent_ids if ge2_map[r] > 0.0)
        n_ge3 = sum(1 for r in parent_ids if ge3_map[r] > 0.0)
        total_uniq_ch = int(sum(cnt_map.values()))

        test_ef, ef_source = _get_test_ef_calls(arm, k_val, mems_k, world_c_summary)
        tag = f"{track}:{arm}:K={k_val}"
        return {
            "k": int(k_val),
            "n_parents": n_parents,
            "n_ge_1": n_ge1,
            "n_ge_2": n_ge2,
            "n_ge_3": n_ge3,
            "hit_rate_ge_1": (n_ge1 / n_parents) if n_parents > 0 else None,
            "hit_rate_ge_2": (n_ge2 / n_parents) if n_parents > 0 else None,
            "hit_rate_ge_3": (n_ge3 / n_parents) if n_parents > 0 else None,
            "bootstrap95_ge_1": _safe_parent_boot(ge1_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge1")),
            "bootstrap95_ge_2": _safe_parent_boot(ge2_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge2")),
            "bootstrap95_ge_3": _safe_parent_boot(ge3_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":ge3")),
            "wilson95_ge_1": wilson_ci(n_ge1, n_parents),
            "wilson95_ge_2": wilson_ci(n_ge2, n_parents),
            "wilson95_ge_3": wilson_ci(n_ge3, n_parents),
            "total_unique_channels": total_uniq_ch,
            "mean_unique_channels_per_parent": (total_uniq_ch / n_parents) if n_parents > 0 else None,
            "bootstrap95_unique_channels": _safe_parent_boot(cnt_map, n_boot=n_boot, seed=_derive_seed(seed, tag + ":cnt")),
            "median_min_barrier_kcal": float(np.median(min_bars)) if min_bars else None,
            "raw_counts": {
                "total": len(mems_k),
                "passed": raw_passed,
                "failed": raw_failed,
                "budget_exhausted": raw_budget,
                "unaudited": raw_unaudited,
                "failure_reason_counts": dict(sorted(fail_reasons.items())),
            },
            "unique_uuid_counts": {
                "total": len(uniq_uuids_k),
                "passed": uniq_passed,
                "failed": uniq_failed,
                "budget_exhausted": uniq_budget,
                "unaudited": uniq_unaudited,
            },
            "costs": {
                "test_ef_calls": round(test_ef, 3),
                "test_ef_cost_source": ef_source,
                "dft_calls_uncached_gross": dft_calls_gross,
                "dft_gpu_sec_gross": round(dft_gpu_gross, 4),
                "dft_calls_uncached_prorated": round(dft_calls_prorated, 4),
                "dft_gpu_sec_prorated": round(dft_gpu_prorated, 4),
            },
            "efficiency": {
                "eta_test_channels_per_1k_ef": (
                    round(1000.0 * total_uniq_ch / test_ef, 6) if test_ef > 0 else None
                ),
                "eta_test_channels_per_dft_call": (
                    round(total_uniq_ch / dft_calls_gross, 6) if dft_calls_gross > 0 else None
                ),
                "eta_test_channels_per_dft_gpu_min": (
                    round(total_uniq_ch / (dft_gpu_gross / 60.0), 6) if dft_gpu_gross > 0 else None
                ),
                "ef_calls_per_parent": (round(test_ef / n_parents, 4) if n_parents > 0 else None),
                "ef_calls_per_hit_parent": (round(test_ef / n_ge1, 4) if n_ge1 > 0 else None),
            },
            "per_parent": per_parent,
        }

    arms_out: dict[str, Any] = {}
    for arm in arm_list:
        by_k: dict[str, dict[str, Any]] = {}
        for kv in k_list:
            by_k[f"K={kv}"] = _eval_arm_k(arm, kv)
        if arm == SEGAD_ARM_NAME:
            eq_k = max_k_by_arm[arm]
            by_k["equal_budget"] = _eval_arm_k(arm, eq_k)
        # First-success cumulative cost curve
        km_curve = max_k_by_arm[arm]
        curve: list[dict[str, Any]] = []
        for kk in range(1, min(km_curve, 64) + 1):
            blk = by_k.get(f"K={kk}") or _eval_arm_k(arm, kk)
            curve.append(
                {
                    "k": kk,
                    "n_parents_hit": blk["n_ge_1"],
                    "hit_rate_ge_1": blk["hit_rate_ge_1"],
                    "total_unique_channels": blk["total_unique_channels"],
                    "cumulative_test_ef_calls": blk["costs"]["test_ef_calls"],
                    "cumulative_dft_calls_gross": blk["costs"]["dft_calls_uncached_gross"],
                    "cumulative_dft_gpu_sec_gross": blk["costs"]["dft_gpu_sec_gross"],
                }
            )
        arms_out[arm] = {
            "arm": arm,
            "c_train_ef_calls": c_train.get(arm),
            "metrics_by_k": by_k,
            "first_success_cumulative_cost_curve": curve,
        }

    # Matched-success-rate breakeven N* = C_train / (C_SFT,parent - C_method,parent)
    a_blk_primary = arms_out["A"]["metrics_by_k"]["K=4"] if "A" in arms_out else None
    a_eff_per_hit = a_blk_primary["efficiency"]["ef_calls_per_hit_parent"] if a_blk_primary else None
    a_hit_rate = a_blk_primary["hit_rate_ge_1"] if a_blk_primary else None
    a_ef_per_parent = a_blk_primary["efficiency"]["ef_calls_per_parent"] if a_blk_primary else None
    for arm in arm_list:
        ct = c_train.get(arm)
        m_blk = arms_out[arm]["metrics_by_k"]["K=4"]
        m_eff_per_hit = m_blk["efficiency"]["ef_calls_per_hit_parent"]
        n_star_rate_matched: float | None = None
        denom_rate_matched: float | None = None
        if arm != "A" and ct is not None and a_eff_per_hit is not None and m_eff_per_hit is not None:
            denom_rate_matched = float(a_eff_per_hit) - float(m_eff_per_hit)
            if denom_rate_matched > 0.0:
                n_star_rate_matched = float(ct) / denom_rate_matched

        n_star_k_matched: float | None = None
        matched_k: int | None = None
        if arm != "A" and ct is not None and a_hit_rate is not None and a_ef_per_parent is not None:
            for pt in arms_out[arm]["first_success_cumulative_cost_curve"]:
                if pt["hit_rate_ge_1"] is not None and pt["hit_rate_ge_1"] >= a_hit_rate and a_hit_rate > 0:
                    matched_k = int(pt["k"])
                    m_cp = float(pt["cumulative_test_ef_calls"]) / max(n_parents, 1)
                    denom_k = float(a_ef_per_parent) - m_cp
                    if denom_k > 0.0:
                        n_star_k_matched = float(ct) / denom_k
                    break

        arms_out[arm]["breakeven_n_star"] = {
            "baseline_arm": "A",
            "primary_k": 4,
            "c_train_ef_calls": ct,
            "c_sft_parent_matched_hit": a_eff_per_hit,
            "c_method_parent_matched_hit": m_eff_per_hit,
            "denominator_ef_saved_per_hit_parent": denom_rate_matched,
            "n_star_parents": n_star_rate_matched,
            "k_matched": matched_k,
            "n_star_k_matched_parents": n_star_k_matched,
        }

    # Paired comparisons
    d_arm = "D1" if "D1" in arms_out else ("D0" if "D0" in arms_out else "D")
    contrast_pairs: list[tuple[str, str]] = []
    for a in arm_list:
        if a != "A" and "A" in arms_out:
            contrast_pairs.append(("A", a))
    for base, other in (
        ("D0", "D1"),
        (d_arm, "E"),
        ("C", d_arm),
        (d_arm, "F"),
        ("E", "F"),
        ("F0", "F"),
        ("A", "F"),
        (SEGAD_ARM_NAME, "A"),
    ):
        if base in arms_out and other in arms_out and base != other and (base, other) not in contrast_pairs:
            contrast_pairs.append((base, other))

    paired_by_k: dict[str, dict[str, Any]] = {}
    for kv in k_list:
        kl = f"K={kv}"
        p_map: dict[str, Any] = {}
        for base, other in contrast_pairs:
            p_map[f"{other}_vs_{base}"] = _compare_arm_blocks(
                base,
                arms_out[base]["metrics_by_k"][kl],
                other,
                arms_out[other]["metrics_by_k"][kl],
                delta_eq=delta_eq,
                n_boot=n_boot,
                seed=seed,
                track=track,
                k_label=kl,
            )
        paired_by_k[kl] = p_map

    if SEGAD_ARM_NAME in arms_out and "A" in arms_out:
        paired_by_k["equal_budget_segad_vs_A_K4"] = {
            f"{SEGAD_ARM_NAME}_vs_A": _compare_arm_blocks(
                "A",
                arms_out["A"]["metrics_by_k"]["K=4"],
                SEGAD_ARM_NAME,
                arms_out[SEGAD_ARM_NAME]["metrics_by_k"]["equal_budget"],
                delta_eq=delta_eq,
                n_boot=n_boot,
                seed=seed,
                track=track,
                k_label="equal_budget",
            )
        }

    # World B scaling curve (0k -> 15k -> 30k -> 45k) if multi-checkpoint labels exist
    scaling_hits: dict[str, dict[str, Any]] = defaultdict(dict)
    stages_seen: set[str] = set()
    for a in arm_list:
        m = SCALING_ARM_RE.match(a)
        if m:
            base, stage = m.group("base"), m.group("stage")
            stages_seen.add(stage)
            blk = arms_out[a]["metrics_by_k"]["K=4"]
            scaling_hits[base][stage] = {
                "arm_label": a,
                "hit_rate_ge_1": blk["hit_rate_ge_1"],
                "total_unique_channels": blk["total_unique_channels"],
                "mean_unique_channels_per_parent": blk["mean_unique_channels_per_parent"],
            }
    if scaling_hits:
        scaling_curve: dict[str, Any] = {
            "available": True,
            "stages_detected": sorted(stages_seen, key=lambda s: int(s[:-1])),
            "by_arm": dict(sorted(scaling_hits.items())),
        }
    else:
        scaling_curve = {
            "available": False,
            "reason": "queue_contains_final_checkpoints_only",
            "stages_detected": [],
        }

    primary_blocks = {a: arms_out[a]["metrics_by_k"]["K=4"] for a in arm_list}
    verdict_obj = compute_six_way_verdict(
        arm_blocks_primary=primary_blocks,
        paired_primary=paired_by_k["K=4"],
        world_c_summary=world_c_summary,
        delta_eq=delta_eq,
    )

    return {
        "schema": VERDICT_REPORT_SCHEMA,
        "issue": "#12 (Gate V3-G2 independent single-track decoded verdict)",
        "track": track,
        "method": anon_data.get("method"),
        "basis": anon_data.get("basis"),
        "hessian_method": anon_data.get("hessian_method"),
        "lanczos_m": anon_data.get("lanczos_m"),
        "cross_fallback_allowed": False,
        "dual_lock": dual_lock,
        "pre_registered_delta_eq": float(delta_eq),
        "low_barrier_max_kcal": low_barrier_max_kcal,
        "bootstrap_resamples": int(n_boot),
        "bootstrap_seed": int(seed),
        "parent_universe": {
            "n_parents": n_parents,
            "source": parent_source,
            "reactant_ids": parent_ids,
        },
        "arm_order": arm_list,
        "k_values": k_list,
        "primary_k": 4,
        "six_way_verdict": verdict_obj,
        "arms": arms_out,
        "paired_comparisons": paired_by_k,
        "world_b_scaling_curve": scaling_curve,
        "track_accounting": anon_data.get("accounting", {}),
        "track_provenance": anon_data.get("provenance", {}),
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(repo_root),
        "decoded_utc": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Cross-engine concordance (Track A vs Track B)
# ---------------------------------------------------------------------------


def _summary_stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
    }


def _mae_stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"n": 0, "mae": None, "medae": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mae": float(arr.mean()),
        "medae": float(np.median(arr)),
        "max": float(arr.max()),
    }


def compute_cohens_kappa(tp: int, a_only: int, b_only: int, tn: int) -> tuple[float | None, bool, str | None]:
    n = tp + a_only + b_only + tn
    if n == 0:
        return None, True, "no_common_audited_candidates"
    p_o = (tp + tn) / n
    p_e = ((tp + a_only) * (tp + b_only) + (b_only + tn) * (a_only + tn)) / (n * n)
    if abs(1.0 - p_e) < 1.0e-12:
        val = 1.0 if abs(1.0 - p_o) < 1.0e-12 else 0.0
        return val, True, "degenerate_single_class_marginal"
    return float((p_o - p_e) / (1.0 - p_e)), False, None


def compute_cross_engine_concordance(
    *,
    data_a: dict[str, Any],
    data_b: dict[str, Any],
    verdict_a: dict[str, Any],
    verdict_b: dict[str, Any],
    dual_lock: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    va_map = {str(v["candidate_uuid"]): v for v in data_a.get("verdicts", [])}
    vb_map = {str(v["candidate_uuid"]): v for v in data_b.get("verdicts", [])}
    common_all = sorted(set(va_map) & set(vb_map))
    only_a = sorted(set(va_map) - set(vb_map))
    only_b = sorted(set(vb_map) - set(va_map))

    common_audited = [
        u for u in common_all if (not bool(va_map[u].get("budget_exhausted"))) and (not bool(vb_map[u].get("budget_exhausted")))
    ]
    n_bud_a = sum(1 for u in common_all if bool(va_map[u].get("budget_exhausted")))
    n_bud_b = sum(1 for u in common_all if bool(vb_map[u].get("budget_exhausted")))

    tp = a_only = b_only = tn = 0
    rmsds: list[float] = []
    d_nu1s: list[float] = []
    d_bfwd: list[float] = []
    d_brev: list[float] = []
    d_erxn: list[float] = []
    gpu_a_common: list[float] = []
    gpu_b_common: list[float] = []
    gpu_a_pass: list[float] = []
    gpu_b_pass: list[float] = []
    per_candidate: list[dict[str, Any]] = []

    for u in common_audited:
        va = va_map[u]
        vb = vb_map[u]
        pa = va.get("passed_full_certification") is True
        pb = vb.get("passed_full_certification") is True
        if pa and pb:
            tp += 1
        elif pa and not pb:
            a_only += 1
        elif (not pa) and pb:
            b_only += 1
        else:
            tn += 1

        ga = _finite_float_or_none(va.get("gpu_sec"))
        gb = _finite_float_or_none(vb.get("gpu_sec"))
        if ga is not None:
            gpu_a_common.append(ga)
        if gb is not None:
            gpu_b_common.append(gb)

        row: dict[str, Any] = {
            "candidate_uuid": u,
            "reactant_id": va.get("reactant_id") or vb.get("reactant_id"),
            "track_a_passed": pa,
            "track_b_passed": pb,
            "agree": bool(pa == pb),
            "track_a_failure_reason": va.get("failure_reason"),
            "track_b_failure_reason": vb.get("failure_reason"),
            "track_a_gpu_sec": ga,
            "track_b_gpu_sec": gb,
        }
        if pa and pb:
            if ga is not None:
                gpu_a_pass.append(ga)
            if gb is not None:
                gpu_b_pass.append(gb)
            xa_raw, xb_raw = va.get("ts_coords_ang"), vb.get("ts_coords_ang")
            if xa_raw is not None and xb_raw is not None:
                xa = np.asarray(xa_raw, dtype=np.float64)
                xb = np.asarray(xb_raw, dtype=np.float64)
                if xa.shape == xb.shape and xa.ndim == 2 and xa.shape[1] == 3:
                    r_val = float(kabsch_rmsd(xa, xb))
                    if math.isfinite(r_val):
                        rmsds.append(r_val)
                        row["ts_kabsch_rmsd_ang"] = r_val
            na, nb = _finite_float_or_none(va.get("ts_nu1_cm1")), _finite_float_or_none(vb.get("ts_nu1_cm1"))
            if na is not None and nb is not None:
                dv = abs(na - nb)
                d_nu1s.append(dv)
                row["abs_d_nu1_cm1"] = dv
            fa, fb = _finite_float_or_none(va.get("dft_barrier_fwd_kcal")), _finite_float_or_none(vb.get("dft_barrier_fwd_kcal"))
            if fa is not None and fb is not None:
                df = abs(fa - fb)
                d_bfwd.append(df)
                row["abs_d_barrier_fwd_kcal"] = df
            ra, rb = _finite_float_or_none(va.get("dft_barrier_rev_kcal")), _finite_float_or_none(vb.get("dft_barrier_rev_kcal"))
            if ra is not None and rb is not None:
                dr = abs(ra - rb)
                d_brev.append(dr)
                row["abs_d_barrier_rev_kcal"] = dr
            ea, eb = _finite_float_or_none(va.get("dft_reaction_energy_kcal")), _finite_float_or_none(vb.get("dft_reaction_energy_kcal"))
            if ea is not None and eb is not None:
                de = abs(ea - eb)
                d_erxn.append(de)
                row["abs_d_reaction_energy_kcal"] = de
        per_candidate.append(row)

    n_comm = len(common_audited)
    agree_rate = ((tp + tn) / n_comm) if n_comm > 0 else None
    kappa, kappa_deg, kappa_note = compute_cohens_kappa(tp, a_only, b_only, tn)

    acc_a = data_a.get("accounting", {})
    acc_b = data_b.get("accounting", {})
    cold_a = _finite_float_or_none(acc_a.get("cold_call_sec"))
    cold_b = _finite_float_or_none(acc_b.get("cold_call_sec"))
    warm_a = _finite_float_or_none(acc_a.get("warm_call_sec_mean"))
    warm_b = _finite_float_or_none(acc_b.get("warm_call_sec_mean"))
    mean_a_cand = float(np.mean(gpu_a_common)) if gpu_a_common else None
    mean_b_cand = float(np.mean(gpu_b_common)) if gpu_b_common else None
    mean_a_pass = float(np.mean(gpu_a_pass)) if gpu_a_pass else None
    mean_b_pass = float(np.mean(gpu_b_pass)) if gpu_b_pass else None

    v_a_label = str(verdict_a["six_way_verdict"]["verdict"])
    v_b_label = str(verdict_b["six_way_verdict"]["verdict"])
    v_agree = bool(v_a_label == v_b_label)
    div_note = (
        None
        if v_agree
        else (
            f"FIRST-CLASS FINDING — Cross-engine verdict divergence: Track A (gpu4pyscf)={v_a_label} "
            f"vs Track B (generativeqc)={v_b_label}. Do NOT hide either track; investigate "
            "functional, grid, Hessian, and convergence differences before unlocking #13."
        )
    )

    return {
        "schema": CONCORDANCE_SCHEMA,
        "issue": "#12 (Gate V3-G2 cross-engine concordance & throughput report)",
        "dual_lock": dual_lock,
        "track_a_method": data_a.get("method"),
        "track_b_method": data_b.get("method"),
        "counts": {
            "n_common_all": len(common_all),
            "n_common_audited": n_comm,
            "n_common_budget_exhausted_a": n_bud_a,
            "n_common_budget_exhausted_b": n_bud_b,
            "n_only_a": len(only_a),
            "n_only_b": len(only_b),
        },
        "confusion_matrix": {
            "both_pass": tp,
            "a_only_pass": a_only,
            "b_only_pass": b_only,
            "both_fail": tn,
        },
        "raw_agreement_rate": agree_rate,
        "cohens_kappa": kappa,
        "cohens_kappa_degenerate": kappa_deg,
        "cohens_kappa_note": kappa_note,
        "shared_pass_geometry_and_energetics": {
            "n_shared_pass": tp,
            "ts_kabsch_rmsd_ang": _summary_stats(rmsds),
            "abs_d_nu1_cm1": _summary_stats(d_nu1s),
            "abs_d_barrier_fwd_kcal": _mae_stats(d_bfwd),
            "abs_d_barrier_rev_kcal": _mae_stats(d_brev),
            "abs_d_reaction_energy_kcal": _mae_stats(d_erxn),
        },
        "speedup_gpu_sec": {
            "track_a_cold_call_sec": cold_a,
            "track_b_cold_call_sec": cold_b,
            "cold_call_speedup_b_over_a": (cold_a / cold_b) if (cold_a is not None and cold_b is not None and cold_b > 0) else None,
            "track_a_warm_call_sec_mean": warm_a,
            "track_b_warm_call_sec_mean": warm_b,
            "warm_call_speedup_b_over_a": (warm_a / warm_b) if (warm_a is not None and warm_b is not None and warm_b > 0) else None,
            "track_a_mean_gpu_sec_per_common_candidate": mean_a_cand,
            "track_b_mean_gpu_sec_per_common_candidate": mean_b_cand,
            "per_candidate_speedup_b_over_a": (
                mean_a_cand / mean_b_cand if (mean_a_cand is not None and mean_b_cand is not None and mean_b_cand > 0) else None
            ),
            "track_a_mean_gpu_sec_per_shared_pass": mean_a_pass,
            "track_b_mean_gpu_sec_per_shared_pass": mean_b_pass,
            "per_shared_pass_speedup_b_over_a": (
                mean_a_pass / mean_b_pass if (mean_a_pass is not None and mean_b_pass is not None and mean_b_pass > 0) else None
            ),
        },
        "verdict_comparison": {
            "track_a_verdict": v_a_label,
            "track_b_verdict": v_b_label,
            "track_a_formal_gate": verdict_a["six_way_verdict"]["formal_gate"],
            "track_b_formal_gate": verdict_b["six_way_verdict"]["formal_gate"],
            "verdicts_agree": v_agree,
            "verdict_divergence_flagged": not v_agree,
            "divergence_note": div_note,
        },
        "per_candidate": per_candidate,
        "host": socket.gethostname(),
        "python": sys.version.split()[0],
        "repo_commit": _git_sha(repo_root),
        "assembled_utc": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Issue #12 (Gate V3-G2): Dual-locked blind DFT decode, stats, and 6-way verdict."
    )
    ap.add_argument("--verdicts-gpu4pyscf", type=Path, required=True)
    ap.add_argument("--verdicts-generativeqc", type=Path, required=True)
    ap.add_argument("--mapping-key", type=Path, required=True)
    ap.add_argument("--queue-json", type=Path, required=True)
    ap.add_argument("--world-c-summary", type=Path, default=None)
    ap.add_argument("--train-summary", type=str, action="append", default=None, help="Repeatable ARM:PATH or PATH.")
    ap.add_argument("--train-runs-dir", type=Path, default=None)
    ap.add_argument(
        "--delta-eq",
        type=float,
        default=0.10,
        help="Pre-frozen practical equivalence margin ±Δ_eq for D ≈ E on parent >=1-channel hit rate (default 0.10 = ±10 pp).",
    )
    ap.add_argument("--low-barrier-max-kcal", type=float, default=None)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out-dir", type=Path, default=Path("docs/evidence"))
    ap.add_argument("--out-gpu4pyscf", type=Path, default=None)
    ap.add_argument("--out-generativeqc", type=Path, default=None)
    ap.add_argument("--out-concordance", type=Path, default=None)
    ap.add_argument("--require-lockfiles", action="store_true")
    ap.add_argument("--allow-partial-queue", action="store_true")
    return ap


def run_decode(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    delta_eq = float(args.delta_eq)
    if not (math.isfinite(delta_eq) and delta_eq > 0.0):
        raise ValueError(f"--delta-eq must be finite and > 0, got {args.delta_eq!r}")
    if int(args.n_boot) < 1:
        raise ValueError(f"--n-boot must be >= 1, got {args.n_boot}")

    bundle = verify_dual_lock_and_load(
        queue_path=args.queue_json,
        verdicts_a_path=args.verdicts_gpu4pyscf,
        verdicts_b_path=args.verdicts_generativeqc,
        mapping_key_path=args.mapping_key,
        require_lockfiles=bool(args.require_lockfiles),
        allow_partial_queue=bool(args.allow_partial_queue),
    )

    wc_summary, c_train = load_world_c_and_train_info(
        args.world_c_summary, args.train_summary, args.train_runs_dir
    )

    verdict_a = decode_single_track(
        track="gpu4pyscf",
        anon_data=bundle["track_a_data"],
        cand_by_uuid=bundle["cand_by_uuid"],
        mapping_key=bundle["mapping_key"],
        world_c_summary=wc_summary,
        c_train=c_train,
        dual_lock=bundle["dual_lock"],
        delta_eq=delta_eq,
        low_barrier_max_kcal=args.low_barrier_max_kcal,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        repo_root=repo_root,
    )
    verdict_b = decode_single_track(
        track="generativeqc",
        anon_data=bundle["track_b_data"],
        cand_by_uuid=bundle["cand_by_uuid"],
        mapping_key=bundle["mapping_key"],
        world_c_summary=wc_summary,
        c_train=c_train,
        dual_lock=bundle["dual_lock"],
        delta_eq=delta_eq,
        low_barrier_max_kcal=args.low_barrier_max_kcal,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
        repo_root=repo_root,
    )
    concordance = compute_cross_engine_concordance(
        data_a=bundle["track_a_data"],
        data_b=bundle["track_b_data"],
        verdict_a=verdict_a,
        verdict_b=verdict_b,
        dual_lock=bundle["dual_lock"],
        repo_root=repo_root,
    )

    out_a = args.out_gpu4pyscf or (args.out_dir / "v3_2_verdict_gpu4pyscf.json")
    out_b = args.out_generativeqc or (args.out_dir / "v3_2_verdict_generativeqc.json")
    out_c = args.out_concordance or (args.out_dir / "v3_2_cross_engine_concordance.json")

    sha_a = atomic_write_json(out_a, verdict_a)
    sha_b = atomic_write_json(out_b, verdict_b)
    sha_c = atomic_write_json(out_c, concordance)
    write_sha256_sidecar(out_a, sha_a)
    write_sha256_sidecar(out_b, sha_b)
    write_sha256_sidecar(out_c, sha_c)

    print(
        f"=== [V3-2 DECODE DONE] Track A={verdict_a['six_way_verdict']['verdict']} "
        f"| Track B={verdict_b['six_way_verdict']['verdict']} "
        f"| agree={concordance['verdict_comparison']['verdicts_agree']} "
        f"| kappa={concordance['cohens_kappa']} "
        f"-> {out_a}, {out_b}, {out_c} ===",
        flush=True,
    )
    return 0


def main() -> int:
    return run_decode()


if __name__ == "__main__":
    raise SystemExit(main())
