"""Pure-stdlib OpenMP/BLAS thread-pinning and spawn-safe worker bootstrap for rxnrlvr.

This module intentionally imports ONLY the Python standard library (zero ``numpy``,
``scipy``, ``torch``, or ``tblite`` imports) so scripts and spawned ``multiprocessing``
workers can pin thread environment variables *before* any numerical shared library
(OpenBLAS / MKL / libgomp) is loaded.
"""
from __future__ import annotations

import importlib
import os
from typing import Any

THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Keep references to active threadpoolctl limiters so GC never restores prior limits.
_ACTIVE_THREADPOOL_LIMITERS: list[Any] = []


def pin_single_thread_blas(threads: str | int = "1", *, force: bool = True) -> None:
    """Pin OpenMP/BLAS/NumExpr thread environment variables before numerical imports.

    Parameters
    ----------
    threads:
        Positive integer thread count (as ``str`` or ``int``), default ``"1"``.
    force:
        When ``True`` (default), overwrite any existing environment variable values.
        When ``False``, use ``os.environ.setdefault`` to honor explicit launcher settings.
    """
    val_str = str(threads).strip()
    try:
        n_threads = int(val_str)
    except ValueError as exc:
        raise ValueError(f"threads must be a positive integer, got {threads!r}") from exc
    if n_threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads!r}")
    norm = str(n_threads)
    for var in THREAD_ENV_VARS:
        if force:
            os.environ[var] = norm
        else:
            os.environ.setdefault(var, norm)


pin_thread_env = pin_single_thread_blas


def _apply_threadpool_limits(n_threads: int) -> None:
    """Best-effort runtime threadpool limit via ``threadpoolctl`` if installed."""
    try:
        threadpoolctl = importlib.import_module("threadpoolctl")
        limiter_fn = getattr(threadpoolctl, "threadpool_limits", None)
        if callable(limiter_fn):
            limiter = limiter_fn(limits=int(n_threads))
            if limiter is not None:
                _ACTIVE_THREADPOOL_LIMITERS.append(limiter)
    except Exception:
        pass


def spawn_worker_init(
    target_qualname: str,
    initargs: tuple[Any, ...] = (),
    threads: str | int = "1",
) -> None:
    """Spawn-safe ``ProcessPoolExecutor`` initializer that pins threads BEFORE numeric imports.

    Pins all :data:`THREAD_ENV_VARS` to ``threads``, lazily imports ``target_qualname``
    (``"module.path:attr"`` or ``"module.path.attr"``), applies ``threadpoolctl`` limits if
    available, and invokes ``fn(*initargs)``.
    """
    pin_single_thread_blas(threads, force=True)
    n_threads = int(str(threads).strip())

    qual = str(target_qualname).strip()
    if not qual:
        raise ValueError("target_qualname must be a non-empty 'module:attr' string")
    if ":" in qual:
        mod_name, attr_path = qual.split(":", 1)
    elif "." in qual:
        mod_name, attr_path = qual.rsplit(".", 1)
    else:
        raise ValueError(
            f"target_qualname must include module path ('module:attr'), got {target_qualname!r}"
        )

    mod = importlib.import_module(mod_name)
    # Apply runtime threadpool limits after importing the target module's numeric libraries.
    _apply_threadpool_limits(n_threads)

    obj: Any = mod
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Resolved target {target_qualname!r} is not callable: {obj!r}")
    obj(*initargs)


__all__ = [
    "THREAD_ENV_VARS",
    "pin_single_thread_blas",
    "pin_thread_env",
    "spawn_worker_init",
]
