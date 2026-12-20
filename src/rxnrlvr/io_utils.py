"""Torch-free I/O, hashing, strict JSON serialization, and blinding-guard utilities for rxnrlvr."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DATA_DIR: Path = Path("/data/lhshen/rxnrlvr")

FORBIDDEN_MAPPING_KEY_PATH_TOKENS: tuple[str, ...] = ("mapping_key", "arm_mapping")
_BLIND_KEY_BASENAME_RE = re.compile(r"(?:mapping_key|arm_mapping|blind[_-]?key)", re.IGNORECASE)

FORBIDDEN_BLIND_KEY_EXACT: frozenset[str] = frozenset(
    {
        "arm",
        "arms",
        "arm_name",
        "arm_display",
        "arm_tag",
        "arm_label",
        "arm_labels",
        "arm_count",
        "arm_counts",
        "n_arms",
        "arm_raw_counts",
        "arm_unique_cluster_counts",
        "observed_arms",
        "source_arm",
        "source_arms",
        "discovered_by",
        "mapping_key",
        "mapping_key_path",
        "mapping_key_sha256",
        "anon_queue_sha256",
        "uuid_to_member",
        "uuid_to_members",
        "sealed",
    }
)
FORBIDDEN_BLIND_KEY_SUBSTRINGS: tuple[str, ...] = (
    "mapping_key",
    "arm_mapping",
    "uuid_to_members",
)


def safe_git_sha(repo_root: str | Path | None = None) -> str:
    """Return current repository commit SHA.

    Resolution order:
    1. ``RXNRLVR_GIT_SHA`` environment variable (for offline snapshots without ``.git``),
    2. ``git rev-parse HEAD`` in ``repo_root`` (or inferred package repository root),
    3. ``"unknown"``.
    """
    env_sha = os.environ.get("RXNRLVR_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    cwd = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out if out else "unknown"
    except Exception:
        return "unknown"


def default_data_dir() -> Path:
    """Return the root data directory (honors ``RXNRLVR_DATA_DIR``, else ``/data/lhshen/rxnrlvr``)."""
    raw = os.environ.get("RXNRLVR_DATA_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_DATA_DIR


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a byte buffer."""
    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Stream ``path`` and return its lowercase hexadecimal SHA-256 digest."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_json_obj(obj: Any) -> Any:
    """Recursively convert NumPy types, Paths, and non-finite floats into strict RFC-8259 JSON.

    Checks ``(np.bool_, bool)`` strictly before ``(np.integer, int)`` so booleans serialize as
    JSON ``true``/``false`` rather than ``1``/``0``.
    """
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [sanitize_json_obj(v) for v in sorted(obj, key=str)]
    if isinstance(obj, np.ndarray):
        return sanitize_json_obj(obj.tolist())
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


def _atomic_write_bytes(target: Path, raw: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    try:
        with tmp.open("wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    write_sha256: bool = False,
    indent: int = 2,
) -> str:
    """Atomically write strict RFC-8259 JSON (``allow_nan=False``) and return its SHA-256 hex.

    Uses a PID+unique temporary file in the target directory, ``fsync``, and ``os.replace``.
    When ``write_sha256=True``, also atomically writes ``<path>.sha256`` in standard
    ``<sha256>  <filename>`` format.
    """
    target = Path(path)
    raw = (json.dumps(sanitize_json_obj(payload), indent=indent, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(target, raw)
    digest = sha256_bytes(raw)
    if write_sha256:
        sidecar = Path(f"{target}.sha256")
        _atomic_write_bytes(sidecar, f"{digest}  {target.name}\n".encode("utf-8"))
    return digest


def assert_not_mapping_key_path(path: str | Path, *, context: str = "") -> None:
    """Fail-closed guard refusing any path referencing a blind mapping-key artifact."""
    p = Path(path)
    segments: list[str] = list(p.parts)
    full_strings = [str(p)]
    try:
        resolved = p.resolve()
        for part in resolved.parts:
            if part not in segments:
                segments.append(part)
        if str(resolved) not in full_strings:
            full_strings.append(str(resolved))
    except OSError:
        pass

    prefix = f"{context}: " if context else ""
    for seg in segments:
        m = _BLIND_KEY_BASENAME_RE.search(seg)
        if m is not None:
            raise ValueError(
                f"{prefix}Blinding violation: refusing forbidden mapping-key path {p!s} "
                f"(matched {m.group(0)!r} in path segment {seg!r})."
            )
    for full_s in full_strings:
        low = full_s.lower()
        for tok in FORBIDDEN_MAPPING_KEY_PATH_TOKENS:
            if tok in low:
                raise ValueError(
                    f"{prefix}Blinding violation: refusing forbidden mapping-key path {p!s} "
                    f"(matched {tok!r})."
                )


def assert_no_blind_key_fields(payload: Any, *, context: str = "") -> None:
    """Recursively fail-closed check ensuring ``payload`` carries no mapping-key or arm-identity fields."""
    violations: list[str] = []

    def _walk(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                kl = ks.lower()
                if kl in FORBIDDEN_BLIND_KEY_EXACT:
                    violations.append(f"forbidden key {ks!r} at {loc}")
                else:
                    for sub in FORBIDDEN_BLIND_KEY_SUBSTRINGS:
                        if sub in kl:
                            violations.append(f"forbidden key substring {sub!r} in {ks!r} at {loc}")
                            break
                _walk(v, f"{loc}.{ks}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{loc}[{idx}]")

    _walk(payload, "$")
    if violations:
        prefix = f"{context}: " if context else ""
        raise ValueError(
            f"{prefix}Blinding violation: payload contains forbidden mapping-key/arm fields: "
            + "; ".join(violations[:10])
        )


__all__ = [
    "DEFAULT_DATA_DIR",
    "FORBIDDEN_BLIND_KEY_EXACT",
    "FORBIDDEN_BLIND_KEY_SUBSTRINGS",
    "FORBIDDEN_MAPPING_KEY_PATH_TOKENS",
    "assert_no_blind_key_fields",
    "assert_not_mapping_key_path",
    "atomic_write_json",
    "default_data_dir",
    "safe_git_sha",
    "sanitize_json_obj",
    "sha256_bytes",
    "sha256_file",
]
