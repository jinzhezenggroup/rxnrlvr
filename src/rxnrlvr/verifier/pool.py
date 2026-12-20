"""Torch-free spawn-safe ``ProcessPoolExecutor`` worker helpers for saddle verification & GAD."""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from rxnrlvr.oracles import MoleculeInput, OracleBudgetExceededError, build_oracle
from rxnrlvr.thread_env import pin_single_thread_blas, spawn_worker_init
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    VerificationResult,
    budget_exhausted_result,
)

_WORKER_VERIFIER: MatrixFreeSaddleVerifier | None = None


def get_worker_verifier() -> MatrixFreeSaddleVerifier | None:
    """Return the process-local :class:`MatrixFreeSaddleVerifier` initialized in this worker."""
    return _WORKER_VERIFIER


def _oracle_call_count(verifier: MatrixFreeSaddleVerifier) -> int:
    return int(getattr(verifier.oracle, "total_calls", 0))


def _close_worker_oracle(verifier: MatrixFreeSaddleVerifier | None) -> None:
    if verifier is None:
        return
    close_fn = getattr(verifier.oracle, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def init_verify_worker(
    oracle_name: str,
    oracle_kwargs: dict[str, Any],
    verifier_kwargs: dict[str, Any],
) -> None:
    """Initialize a process-local single-threaded oracle & :class:`MatrixFreeSaddleVerifier`.

    Pins OpenMP/BLAS thread environment variables to ``1`` before instantiating the oracle so
    multi-worker ``tblite`` pools never oversubscribe CPU threads. Closes any prior worker oracle
    before replacing it.
    """
    global _WORKER_VERIFIER
    _close_worker_oracle(_WORKER_VERIFIER)
    pin_single_thread_blas("1", force=True)
    oracle = build_oracle(oracle_name, **dict(oracle_kwargs))
    vk = dict(verifier_kwargs)
    _WORKER_VERIFIER = MatrixFreeSaddleVerifier(oracle, **vk)


def worker_verify_single(payload: tuple[Any, ...]) -> VerificationResult:
    """Verify one single-ended TS candidate inside a spawned worker process.

    Payload format:
    ``(z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh[, seed_mode_mw])``.
    """
    if _WORKER_VERIFIER is None:
        raise RuntimeError("Worker verifier is not initialized; pass init_verify_worker as pool initializer.")
    if len(payload) not in (8, 9):
        raise ValueError(f"worker_verify_single expects 8 or 9 payload elements, got {len(payload)}")
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh = payload[:8]
    seed_mode_mw = payload[8] if len(payload) == 9 else None
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    calls_before = _oracle_call_count(_WORKER_VERIFIER)
    try:
        return _WORKER_VERIFIER.verify_single_ended(
            mol_ts,
            mol_r,
            b_r=b_r,
            b_pred=b_pred,
            e_r_eh=e_r_eh,
            seed_mode_mw=seed_mode_mw,
        )
    except OracleBudgetExceededError:
        calls_used = max(0, _oracle_call_count(_WORKER_VERIFIER) - calls_before)
        return budget_exhausted_result(n_oracle_evals=calls_used)


def worker_gad_single(payload: tuple[Any, ...]) -> tuple[np.ndarray, VerificationResult]:
    """Run GAD (+ optional P-RFO finish) and single-ended verification inside a spawned worker.

    Payload format:
    ``(z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh, gad_steps[, seed_mode_mw])``.
    """
    if _WORKER_VERIFIER is None:
        raise RuntimeError("Worker verifier is not initialized; pass init_verify_worker as pool initializer.")
    if len(payload) not in (9, 10):
        raise ValueError(f"worker_gad_single expects 9 or 10 payload elements, got {len(payload)}")
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh, gad_steps = payload[:9]
    seed_mode_mw = payload[9] if len(payload) == 10 else None
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    calls_before = _oracle_call_count(_WORKER_VERIFIER)
    try:
        refined, ver = _WORKER_VERIFIER.search_and_verify_single_ended(
            mol_ts,
            mol_r,
            b_r=b_r,
            b_pred=b_pred,
            gad_steps=int(gad_steps),
            e_r_eh=e_r_eh,
            seed_mode_mw=seed_mode_mw,
        )
        return refined.coords_ang, ver
    except OracleBudgetExceededError:
        calls_used = max(0, _oracle_call_count(_WORKER_VERIFIER) - calls_before)
        return np.asarray(x_ts, dtype=np.float64), budget_exhausted_result(n_oracle_evals=calls_used)


def worker_verify_double(payload: tuple[Any, ...]) -> VerificationResult:
    """Verify one double-ended TS candidate inside a spawned worker process.

    Payload format:
    ``(z, x_ts, x_r, x_p, charge, uhf, e_r_eh, e_p_eh)``.
    """
    if _WORKER_VERIFIER is None:
        raise RuntimeError("Worker verifier is not initialized; pass init_verify_worker as pool initializer.")
    if len(payload) != 8:
        raise ValueError(f"worker_verify_double expects 8 payload elements, got {len(payload)}")
    z, x_ts, x_r, x_p, charge, uhf, e_r_eh, e_p_eh = payload
    calls_before = _oracle_call_count(_WORKER_VERIFIER)
    try:
        return _WORKER_VERIFIER.verify_double_ended(
            MoleculeInput(z, x_ts, charge=charge, uhf=uhf),
            MoleculeInput(z, x_r, charge=charge, uhf=uhf),
            MoleculeInput(z, x_p, charge=charge, uhf=uhf),
            e_r_eh=e_r_eh,
            e_p_eh=e_p_eh,
        )
    except OracleBudgetExceededError:
        calls_used = max(0, _oracle_call_count(_WORKER_VERIFIER) - calls_before)
        return budget_exhausted_result(n_oracle_evals=calls_used)


def make_verify_executor(
    n_workers: int,
    oracle_name: str,
    oracle_kwargs: dict[str, Any],
    verifier: MatrixFreeSaddleVerifier | dict[str, Any],
) -> ProcessPoolExecutor:
    """Construct a ``spawn`` :class:`ProcessPoolExecutor` initialized via stdlib ``spawn_worker_init``."""
    v_kwargs = verifier.to_worker_kwargs() if isinstance(verifier, MatrixFreeSaddleVerifier) else dict(verifier)
    ctx = mp.get_context("spawn")
    return ProcessPoolExecutor(
        max_workers=max(1, int(n_workers)),
        mp_context=ctx,
        initializer=spawn_worker_init,
        initargs=(
            "rxnrlvr.verifier.pool:init_verify_worker",
            (str(oracle_name), dict(oracle_kwargs), v_kwargs),
            "1",
        ),
    )


__all__ = [
    "get_worker_verifier",
    "init_verify_worker",
    "make_verify_executor",
    "worker_gad_single",
    "worker_verify_double",
    "worker_verify_single",
]
