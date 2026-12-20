"""Top-level torch-free evaluation, spawn-safe worker helpers, and verifier budget reserves."""
from __future__ import annotations

import inspect
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import MODE_CANONICAL_METRIC
from rxnrlvr.oracles import MoleculeInput, OracleBudgetExceededError, build_oracle
from rxnrlvr.rlvr.rewards import ALL_STATUS_KEYS, is_verified_one_r_result
from rxnrlvr.thread_env import spawn_worker_init
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
    budget_exhausted_result,
)

if TYPE_CHECKING:
    import torch

    from rxnrlvr.models.flow import ConservedSaddleFlow


_FORBIDDEN_SINGLE_ENDED_META_KEYS: frozenset[str] = frozenset(
    {
        "mode_vec",
        "v1_mw_unit",
        "v1_cart_unit",
        "delta_b",
        "b_p",
        "ts_coords_ang",
        "p_coords_ang",
        "p_elec_cond",
        "ref_barrier_fwd_kcal",
        "ref_barrier_rev_kcal",
    }
)


def _strip_record_for_single_ended(rec: ReactionRecord) -> ReactionRecord:
    """Hard single-ended firewall stripping target fields and any leaked target metadata keys."""
    clean = rec.strip_targets_for_single_ended()
    clean_meta = {k: v for k, v in clean.metadata.items() if k not in _FORBIDDEN_SINGLE_ENDED_META_KEYS}
    return replace(clean, metadata=clean_meta)


def _make_budget_exhausted_result(*, n_oracle_evals: int = 0) -> VerificationResult:
    return budget_exhausted_result(n_oracle_evals=n_oracle_evals)


def build_verifier_worker_kwargs(verifier: Any) -> dict[str, Any]:
    """Extract all 14+ spawn-safe ``MatrixFreeSaddleVerifier`` constructor kwargs.

    Delegates to ``verifier.to_worker_kwargs()`` when present; otherwise builds an explicit
    dictionary forwarding all verifier flags including ``full_fd_hessian_max_atoms``,
    ``hessian_mode``, ``prefer_negative_curvature``, ``require_stationary_grad``,
    ``stationary_grad_rms_tol``, ``stationary_grad_max_tol``, ``irc_lbfgs_finish_steps``,
    and ``gad_finish_prfo_steps``.
    """
    to_wk = getattr(verifier, "to_worker_kwargs", None)
    if callable(to_wk):
        return dict(to_wk())
    cfg_obj = getattr(verifier, "cfg", None)
    reward_cfg_dict = asdict(cfg_obj) if cfg_obj is not None else asdict(RewardConfig())
    return {
        "reward_cfg": reward_cfg_dict,
        "n_lanczos": int(getattr(verifier, "n_lanczos", 6)),
        "use_exact_hessian": bool(getattr(verifier, "use_exact_hessian", False)),
        "check_irc": bool(getattr(verifier, "check_irc", True)),
        "irc_steps": int(getattr(verifier, "irc_steps", 20)),
        "delta_bohr": float(getattr(verifier, "delta_bohr", 2.0e-3)),
        "full_fd_hessian_max_atoms": int(getattr(verifier, "full_fd_hessian_max_atoms", 0)),
        "hessian_mode": str(getattr(verifier, "hessian_mode", "lanczos")),
        "irc_lbfgs_finish_steps": int(getattr(verifier, "irc_lbfgs_finish_steps", 0)),
        "gad_finish_prfo_steps": int(getattr(verifier, "gad_finish_prfo_steps", 0)),
        "prefer_negative_curvature": bool(getattr(verifier, "prefer_negative_curvature", True)),
        "require_stationary_grad": bool(getattr(verifier, "require_stationary_grad", False)),
        "stationary_grad_rms_tol": float(getattr(verifier, "stationary_grad_rms_tol", 2.5e-3)),
        "stationary_grad_max_tol": float(getattr(verifier, "stationary_grad_max_tol", 5.0e-3)),
    }


def _fn_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def estimate_verify_call_reserve(
    verifier: Any, n_atoms: int, *, need_r_sp: bool = True
) -> int:
    """Conservative worst-case oracle E/F call count for one ``verify_single_ended`` call."""
    wc_fn = getattr(verifier, "worst_case_verify_calls", None)
    if callable(wc_fn):
        if _fn_accepts_kwarg(wc_fn, "need_r_sp"):
            return max(1, int(wc_fn(int(n_atoms), need_r_sp=bool(need_r_sp))))
        return max(1, int(wc_fn(int(n_atoms))))

    n_at = int(n_atoms)
    sp_calls = 2 if need_r_sp else 1
    hm = str(getattr(verifier, "hessian_mode", "lanczos")).lower().strip()
    fd_max = int(getattr(verifier, "full_fd_hessian_max_atoms", 0))
    use_full = bool(
        getattr(verifier, "use_exact_hessian", False)
        or hm == "full_fd"
        or (fd_max > 0 and n_at <= fd_max)
    )
    hess_calls = (6 * n_at) if use_full else (2 * max(int(getattr(verifier, "n_lanczos", 0)), 0))
    if bool(getattr(verifier, "check_irc", True)):
        irc_lb = max(int(getattr(verifier, "irc_lbfgs_finish_steps", 0)), 0)
        irc_lb_max = (1 + 4 * irc_lb) if irc_lb > 0 else 0
        irc_calls = 2 * (max(int(getattr(verifier, "irc_steps", 0)), 0) + irc_lb_max)
    else:
        irc_calls = 0
    return max(1, sp_calls + hess_calls + irc_calls)


def estimate_gad_call_reserve(
    verifier: Any, n_atoms: int, gad_steps: int, *, need_r_sp: bool = True
) -> int:
    """Conservative worst-case oracle E/F call count for one ``search_and_verify_single_ended`` call."""
    wc_fn = getattr(verifier, "worst_case_gad_calls", None)
    if callable(wc_fn):
        if _fn_accepts_kwarg(wc_fn, "need_r_sp"):
            return max(1, int(wc_fn(int(n_atoms), int(gad_steps), need_r_sp=bool(need_r_sp))))
        return max(1, int(wc_fn(int(n_atoms), int(gad_steps))))

    n_at = int(n_atoms)
    v_base = estimate_verify_call_reserve(verifier, n_at, need_r_sp=need_r_sp)
    gad_calls = 3 * max(int(gad_steps), 0)
    prfo_steps = max(int(getattr(verifier, "gad_finish_prfo_steps", 0)), 0)
    prfo_calls = (1 + 6 * n_at * (2 + prfo_steps // 20) + 4 * prfo_steps) if prfo_steps > 0 else 0
    return max(1, gad_calls + prfo_calls + v_base)


def _oracle_total_calls(verifier: Any) -> int:
    oracle = getattr(verifier, "oracle", None)
    if oracle is None:
        return 0
    return int(getattr(oracle, "total_calls", 0))


def _run_verify_single_with_seed(
    verifier: MatrixFreeSaddleVerifier,
    mol_ts: MoleculeInput,
    mol_r: MoleculeInput,
    *,
    b_r: np.ndarray | None,
    b_pred: np.ndarray | None,
    e_r_eh: float | None,
    seed_mode_mw: np.ndarray | None = None,
) -> VerificationResult:
    before = _oracle_total_calls(verifier)
    try:
        if seed_mode_mw is not None and _fn_accepts_kwarg(verifier.verify_single_ended, "seed_mode_mw"):
            return verifier.verify_single_ended(
                mol_ts, mol_r, b_r=b_r, b_pred=b_pred, e_r_eh=e_r_eh, seed_mode_mw=seed_mode_mw
            )
        return verifier.verify_single_ended(mol_ts, mol_r, b_r=b_r, b_pred=b_pred, e_r_eh=e_r_eh)
    except OracleBudgetExceededError:
        delta = max(0, _oracle_total_calls(verifier) - before)
        return budget_exhausted_result(n_oracle_evals=delta)


def _run_gad_single_with_seed(
    verifier: MatrixFreeSaddleVerifier,
    mol_ts: MoleculeInput,
    mol_r: MoleculeInput,
    *,
    b_r: np.ndarray | None,
    b_pred: np.ndarray | None,
    gad_steps: int,
    e_r_eh: float | None,
    seed_mode_mw: np.ndarray | None = None,
) -> tuple[MoleculeInput, VerificationResult]:
    before = _oracle_total_calls(verifier)
    try:
        if seed_mode_mw is not None and _fn_accepts_kwarg(verifier.search_and_verify_single_ended, "seed_mode_mw"):
            return verifier.search_and_verify_single_ended(
                mol_ts,
                mol_r,
                b_r=b_r,
                b_pred=b_pred,
                gad_steps=gad_steps,
                e_r_eh=e_r_eh,
                seed_mode_mw=seed_mode_mw,
            )
        return verifier.search_and_verify_single_ended(
            mol_ts, mol_r, b_r=b_r, b_pred=b_pred, gad_steps=gad_steps, e_r_eh=e_r_eh
        )
    except OracleBudgetExceededError:
        delta = max(0, _oracle_total_calls(verifier) - before)
        return mol_ts, budget_exhausted_result(n_oracle_evals=delta)


# ---------------------------------------------------------------------------
# Process-pool worker state (spawn-safe, pinned single-thread OpenMP for tblite)
# ---------------------------------------------------------------------------
_WORKER_VERIFIER: MatrixFreeSaddleVerifier | None = None


def _init_verify_worker(
    oracle_name: str,
    oracle_kwargs: dict[str, Any],
    verifier_kwargs: dict[str, Any],
) -> None:
    global _WORKER_VERIFIER
    if _WORKER_VERIFIER is not None:
        prev_close = getattr(getattr(_WORKER_VERIFIER, "oracle", None), "close", None)
        if callable(prev_close):
            try:
                prev_close()
            except Exception:
                pass
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    oracle = build_oracle(oracle_name, **oracle_kwargs)
    vk = dict(verifier_kwargs)
    rc_raw = vk.pop("reward_cfg", None)
    if isinstance(rc_raw, RewardConfig):
        reward_cfg = rc_raw
    elif isinstance(rc_raw, dict):
        reward_cfg = RewardConfig(**rc_raw)
    else:
        reward_cfg = RewardConfig()
    _WORKER_VERIFIER = MatrixFreeSaddleVerifier(oracle, reward_cfg=reward_cfg, **vk)


def _worker_verify_single(payload: tuple[Any, ...]) -> VerificationResult:
    assert _WORKER_VERIFIER is not None
    if len(payload) not in (8, 9):
        raise ValueError(f"_worker_verify_single expects 8- or 9-tuple payload, got len={len(payload)}")
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh = payload[:8]
    seed_mode_mw = payload[8] if len(payload) == 9 else None
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    return _run_verify_single_with_seed(
        _WORKER_VERIFIER,
        mol_ts,
        mol_r,
        b_r=b_r,
        b_pred=b_pred,
        e_r_eh=e_r_eh,
        seed_mode_mw=seed_mode_mw,
    )


def _worker_gad_single(payload: tuple[Any, ...]) -> tuple[np.ndarray, VerificationResult]:
    assert _WORKER_VERIFIER is not None
    if len(payload) not in (9, 10):
        raise ValueError(f"_worker_gad_single expects 9- or 10-tuple payload, got len={len(payload)}")
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh, gad_steps = payload[:9]
    seed_mode_mw = payload[9] if len(payload) == 10 else None
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    refined, ver = _run_gad_single_with_seed(
        _WORKER_VERIFIER,
        mol_ts,
        mol_r,
        b_r=b_r,
        b_pred=b_pred,
        gad_steps=gad_steps,
        e_r_eh=e_r_eh,
        seed_mode_mw=seed_mode_mw,
    )
    return refined.coords_ang, ver


def _worker_verify_double(payload: tuple[Any, ...]) -> VerificationResult:
    assert _WORKER_VERIFIER is not None
    if len(payload) != 8:
        raise ValueError(f"_worker_verify_double expects 8-tuple payload, got len={len(payload)}")
    z, x_ts, x_r, x_p, charge, uhf, e_r_eh, e_p_eh = payload
    before = _oracle_total_calls(_WORKER_VERIFIER)
    try:
        return _WORKER_VERIFIER.verify_double_ended(
            MoleculeInput(z, x_ts, charge=charge, uhf=uhf),
            MoleculeInput(z, x_r, charge=charge, uhf=uhf),
            MoleculeInput(z, x_p, charge=charge, uhf=uhf),
            e_r_eh=e_r_eh,
            e_p_eh=e_p_eh,
        )
    except OracleBudgetExceededError:
        delta = max(0, _oracle_total_calls(_WORKER_VERIFIER) - before)
        return budget_exhausted_result(n_oracle_evals=delta)


# ---------------------------------------------------------------------------
# Oracle-backed evaluation routines (lazy torch imports preserve torch-free QC)
# ---------------------------------------------------------------------------
def evaluate_single_ended_oracle(
    model: ConservedSaddleFlow,
    records: list[ReactionRecord],
    verifier: MatrixFreeSaddleVerifier,
    *,
    k_samples: int = 8,
    n_ode_steps: int = 30,
    seed: int = 42,
    device: torch.device | str | None = None,
    n_verify_workers: int = 1,
    oracle_worker_name: str | None = None,
    oracle_worker_kwargs: dict[str, Any] | None = None,
    recompute_r_energy: bool = True,
    zero_spin_cond: bool = False,
    use_predicted_mode_seed: bool = True,
) -> dict[str, Any]:
    """Product-free single-ended evaluation reporting hit rates, channel diversity, and failure ledger."""
    import torch

    from rxnrlvr.models.flow import (
        collate_records,
        convert_mode_space_torch,
        extract_coords_and_be,
        extract_modes,
    )

    with torch.no_grad():
        dev = torch.device(device) if device is not None else next(model.parameters()).device
        model.eval()
        stripped = [_strip_record_for_single_ended(r) for r in records]
        for rec in stripped:
            rec.ensure_reactant_metadata()

        to_eval = stripped if recompute_r_energy else [r for r in stripped if r.r_energy_eh is None]
        oracle_calls = 0
        if to_eval:
            res_e = verifier.oracle.evaluate_batch(
                [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in to_eval],
                want_forces=False,
            )
            oracle_calls += len(to_eval)
            for rec, ok, e_eh in zip(to_eval, res_e.converged, res_e.energies_eh, strict=True):
                rec.r_energy_eh = float(e_eh) if (bool(ok) and np.isfinite(e_eh)) else None

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        payloads: list[tuple[Any, ...]] = []
        rec_index_for_payload: list[int] = []

        for r_idx, rec in enumerate(stripped):
            b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
            bk = b1.repeat_interleave(k_samples)
            model_bk = bk.zero_spin_cond() if zero_spin_cond else bk
            if model.config.factorized_event:
                ev_roll = model.sample_event_policy(model_bk, generator=gen)
                x_gen, b_gen, u_gen = model.sample_ode_with_mode(
                    model_bk,
                    n_steps=n_ode_steps,
                    deterministic_prior=False,
                    cond_delta_b=ev_roll.delta_b,
                    generator=gen,
                )
            elif model.config.predict_mode:
                x_gen, b_gen, u_gen = model.sample_ode_with_mode(
                    model_bk,
                    n_steps=n_ode_steps,
                    deterministic_prior=False,
                    generator=gen,
                )
            else:
                x_gen, b_gen = model.sample_ode(
                    model_bk, n_steps=n_ode_steps, deterministic_prior=False, generator=gen
                )
                u_gen = None
            xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
            if use_predicted_mode_seed and model.config.predict_mode and u_gen is not None:
                if model.config.mode_space != MODE_CANONICAL_METRIC:
                    u_gen = convert_mode_space_torch(
                        u_gen,
                        bk.atomic_numbers,
                        bk.mask,
                        src_space=model.config.mode_space,
                        dst_space=MODE_CANONICAL_METRIC,
                        coords=x_gen,
                        tr_project=True,
                    )
                us: list[np.ndarray | None] = extract_modes(u_gen, bk.mask)
            else:
                us = [None] * len(xs)
            for x_c, b_c, u_c in zip(xs, bs, us, strict=True):
                payloads.append(
                    (
                        rec.atomic_numbers,
                        x_c,
                        rec.r_coords_ang,
                        rec.charge,
                        rec.uhf,
                        rec.b_r,
                        b_c,
                        rec.r_energy_eh,
                        u_c,
                    )
                )
                rec_index_for_payload.append(r_idx)

        if n_verify_workers > 1 and oracle_worker_name:
            v_kwargs = build_verifier_worker_kwargs(verifier)
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=n_verify_workers,
                mp_context=ctx,
                initializer=spawn_worker_init,
                initargs=(
                    "rxnrlvr.rlvr.eval:_init_verify_worker",
                    (oracle_worker_name, dict(oracle_worker_kwargs or {}), v_kwargs),
                    "1",
                ),
            ) as ex:
                results = list(ex.map(_worker_verify_single, payloads))
        else:
            results = [
                _run_verify_single_with_seed(
                    verifier,
                    MoleculeInput(p[0], p[1], p[3], p[4]),
                    MoleculeInput(p[0], p[2], p[3], p[4]),
                    b_r=p[5],
                    b_pred=p[6],
                    e_r_eh=p[7],
                    seed_mode_mw=p[8],
                )
                for p in payloads
            ]

        oracle_calls += sum(r.n_oracle_evals for r in results)
        status_counts: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
        per_rxn: list[dict[str, Any]] = []
        for r_idx, rec in enumerate(stripped):
            grp = [results[i] for i, ri in enumerate(rec_index_for_payload) if ri == r_idx]
            chans = {
                vr.channel_key
                for vr in grp
                if is_verified_one_r_result(vr) and vr.channel_key is not None
            }
            for vr in grp:
                status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
            best = max(
                grp,
                key=lambda v: float(v.reward) if math.isfinite(float(v.reward)) else float("-inf"),
            )
            per_rxn.append(
                {
                    "reaction_id": rec.reaction_id,
                    "n_atoms": rec.n_atoms,
                    "charge": rec.charge,
                    "multiplicity": rec.multiplicity,
                    "any_index1": any(v.converged and v.is_index1_saddle for v in grp),
                    "any_verified_one_R": len(chans) > 0,
                    "n_unique_one_R_channels": len(chans),
                    "n_verified_one_R_samples": sum(1 for v in grp if is_verified_one_r_result(v)),
                    "n_both_R_samples": sum(1 for v in grp if v.status == "index1_both_R"),
                    "best_reward": best.reward,
                    "best_grad_rms": best.grad_rms_eh_bohr if math.isfinite(best.grad_rms_eh_bohr) else None,
                    "best_nu1_cm1": best.nu1_cm1,
                }
            )

        n_rxn = max(len(stripped), 1)
        n_tot = max(len(results), 1)
        return {
            "n_reactants": len(stripped),
            "k_samples": k_samples,
            "n_total_candidates": len(results),
            "total_oracle_calls": oracle_calls,
            "sample_index1_rate": float(sum(1 for r in results if r.converged and r.is_index1_saddle) / n_tot),
            "sample_verified_one_R_rate": float(sum(1 for r in results if is_verified_one_r_result(r)) / n_tot),
            "sample_both_R_rate": float(status_counts["index1_both_R"] / n_tot),
            "reactant_any_index1_rate": float(sum(1 for d in per_rxn if d["any_index1"]) / n_rxn),
            "reactant_any_one_R_rate": float(sum(1 for d in per_rxn if d["any_verified_one_R"]) / n_rxn),
            "mean_unique_one_R_channels_per_reactant": (
                float(np.mean([d["n_unique_one_R_channels"] for d in per_rxn])) if per_rxn else 0.0
            ),
            "status_counts": status_counts,
            "per_reactant": per_rxn,
        }


def evaluate_fixed_x0_direction_control(
    model_d1: ConservedSaddleFlow,
    records: list[ReactionRecord],
    x0_coords_list: list[np.ndarray],
    verifier: MatrixFreeSaddleVerifier,
    *,
    b_pred_list: list[np.ndarray | None] | None = None,
    cond_delta_b_list: list[np.ndarray | None] | None = None,
    gad_steps: int = 16,
    stationary_grad_rms_tol: float = 2.5e-3,
    t_val: float = 1.0,
    device: torch.device | str | None = None,
    recompute_r_energy: bool = True,
) -> dict[str, Any]:
    """Paired fixed-``x0`` direction-seeding control: heuristic seed vs ``D1`` predicted ``v_hat_-`` (#11).

    Fixes the exact same initial coordinate ``x0`` for every sample and compares local GAD convergence,
    ``verified_one_R`` discovery, and oracle E/F call cost under:
      1. ``heuristic``: ``be_change_reaction_seed(x0, b_pred - b_r, fallback_disp=x0 - r)``
      2. ``d1_mode``: ``model_d1.predict_mode(...)`` mapped via canonical ``M^(-1/2)`` projection to GAD.
    Both branches execute the identical ``verifier.search_and_verify_single_ended`` pipeline
    (including ``gad_finish_prfo_steps``, ``prefer_negative_curvature``, and GAD mode handoff).
    """
    import torch

    from rxnrlvr.models.flow import collate_records

    if not model_d1.config.predict_mode:
        raise ValueError("evaluate_fixed_x0_direction_control requires model_d1.config.predict_mode=True.")
    if len(records) != len(x0_coords_list):
        raise ValueError(f"records length {len(records)} != x0_coords_list length {len(x0_coords_list)}")

    with torch.no_grad():
        dev = torch.device(device) if device is not None else next(model_d1.parameters()).device
        model_d1.eval()

        stripped: list[ReactionRecord] = []
        for raw_rec in records:
            rec = _strip_record_for_single_ended(raw_rec)
            rec.ensure_reactant_metadata()
            stripped.append(rec)

        total_calls = 0
        oracle_obj = getattr(verifier, "oracle", None)
        if oracle_obj is not None:
            eval_idxs = [
                i for i, r in enumerate(stripped) if recompute_r_energy or (r.r_energy_eh is None)
            ]
            if eval_idxs:
                e_res = oracle_obj.evaluate_batch(
                    [
                        MoleculeInput(
                            stripped[i].atomic_numbers,
                            stripped[i].r_coords_ang,
                            charge=stripped[i].charge,
                            uhf=stripped[i].uhf,
                        )
                        for i in eval_idxs
                    ],
                    want_forces=False,
                )
                total_calls += len(eval_idxs)
                for i_rec, ok, e_eh in zip(eval_idxs, e_res.converged, e_res.energies_eh, strict=True):
                    stripped[i_rec].r_energy_eh = (
                        float(e_eh) if (bool(ok) and np.isfinite(e_eh)) else None
                    )

        per_sample: list[dict[str, Any]] = []

        for idx, (rec, x0_raw) in enumerate(zip(stripped, x0_coords_list, strict=True)):
            assert rec.b_r is not None
            x0 = np.asarray(x0_raw, dtype=np.float64).reshape(rec.n_atoms, 3).copy()
            mol_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=rec.charge, uhf=rec.uhf)
            mol_x0 = MoleculeInput(rec.atomic_numbers, x0, charge=rec.charge, uhf=rec.uhf)
            e_r_eh = rec.r_energy_eh

            b_pred = b_pred_list[idx] if (b_pred_list is not None and b_pred_list[idx] is not None) else None
            cond_db = (
                cond_delta_b_list[idx]
                if (cond_delta_b_list is not None and cond_delta_b_list[idx] is not None)
                else None
            )

            # 1. Heuristic direction from identical x0 via the exact same search_and_verify pipeline
            ref_h_mol, ver_h = _run_gad_single_with_seed(
                verifier,
                mol_x0,
                mol_r,
                b_r=rec.b_r,
                b_pred=b_pred,
                gad_steps=gad_steps,
                e_r_eh=e_r_eh,
                seed_mode_mw=None,
            )
            _ = ref_h_mol
            total_calls += int(ver_h.n_oracle_evals)

            # 2. D1 predicted canonical [v-] from identical x0
            b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
            x0_t = torch.as_tensor(x0 - x0.mean(axis=0, keepdims=True), dtype=b1.r_pos.dtype, device=dev).unsqueeze(0)
            b_t = torch.as_tensor(b_pred if b_pred is not None else rec.b_r, dtype=b1.r_pos.dtype, device=dev).unsqueeze(0)
            cond_t = (
                torch.as_tensor(cond_db, dtype=b1.r_pos.dtype, device=dev).unsqueeze(0)
                if (cond_db is not None and model_d1.config.factorized_event)
                else None
            )
            u_mw_t = model_d1.predict_mode(
                b1, x_coords=x0_t, b_cur=b_t, t_val=t_val, cond_delta_b=cond_t, out_space=MODE_CANONICAL_METRIC
            )
            u_mw = u_mw_t[0].detach().cpu().numpy().astype(np.float64)
            ref_d_mol, ver_d = _run_gad_single_with_seed(
                verifier,
                mol_x0,
                mol_r,
                b_r=rec.b_r,
                b_pred=b_pred,
                gad_steps=gad_steps,
                e_r_eh=e_r_eh,
                seed_mode_mw=u_mw,
            )
            _ = ref_d_mol
            total_calls += int(ver_d.n_oracle_evals)

            def _pack(vr: VerificationResult) -> dict[str, Any]:
                stat_ok = bool(
                    vr.converged
                    and vr.is_index1_saddle
                    and math.isfinite(float(vr.grad_rms_eh_bohr))
                    and float(vr.grad_rms_eh_bohr) <= float(stationary_grad_rms_tol)
                )
                return {
                    "status": vr.status,
                    "converged": bool(vr.converged),
                    "is_index1_saddle": bool(vr.is_index1_saddle),
                    "verified_one_R": is_verified_one_r_result(vr),
                    "stationary_ok": stat_ok,
                    "grad_rms_eh_bohr": float(vr.grad_rms_eh_bohr) if math.isfinite(float(vr.grad_rms_eh_bohr)) else None,
                    "nu1_cm1": float(vr.nu1_cm1),
                    "channel_key": vr.channel_key,
                    "n_oracle_evals": int(vr.n_oracle_evals),
                }

            per_sample.append(
                {
                    "index": idx,
                    "reaction_id": rec.reaction_id,
                    "heuristic": _pack(ver_h),
                    "d1_mode": _pack(ver_d),
                }
            )

        n = max(len(per_sample), 1)
        return {
            "n_samples": len(per_sample),
            "gad_steps": int(gad_steps),
            "stationary_grad_rms_tol": float(stationary_grad_rms_tol),
            "total_oracle_calls": int(total_calls),
            "heuristic_stationary_rate": float(sum(1 for s in per_sample if s["heuristic"]["stationary_ok"]) / n),
            "d1_mode_stationary_rate": float(sum(1 for s in per_sample if s["d1_mode"]["stationary_ok"]) / n),
            "heuristic_one_r_rate": float(sum(1 for s in per_sample if s["heuristic"]["verified_one_R"]) / n),
            "d1_mode_one_r_rate": float(sum(1 for s in per_sample if s["d1_mode"]["verified_one_R"]) / n),
            "heuristic_mean_calls": float(sum(s["heuristic"]["n_oracle_evals"] for s in per_sample) / n),
            "d1_mode_mean_calls": float(sum(s["d1_mode"]["n_oracle_evals"] for s in per_sample) / n),
            "per_sample": per_sample,
        }


def evaluate_double_ended_oracle(
    model: ConservedSaddleFlow,
    records: list[ReactionRecord],
    verifier: MatrixFreeSaddleVerifier,
    *,
    k_samples: int = 4,
    n_ode_steps: int = 30,
    seed: int = 42,
    device: torch.device | str | None = None,
    n_verify_workers: int = 1,
    oracle_worker_name: str | None = None,
    oracle_worker_kwargs: dict[str, Any] | None = None,
    recompute_endpoint_energies: bool = True,
) -> dict[str, Any]:
    """Double-ended ablation evaluation (TS stripped before rollout) for scale-consistency checks."""
    import torch

    from rxnrlvr.models.flow import collate_records, extract_coords_and_be

    with torch.no_grad():
        dev = torch.device(device) if device is not None else next(model.parameters()).device
        model.eval()
        stripped = [r.strip_ts_for_double_ended_rlvr() for r in records]
        oracle_calls = 0

        oracle_obj = getattr(verifier, "oracle", None)
        if oracle_obj is not None:
            r_eval_idxs = [
                i
                for i, r in enumerate(stripped)
                if r.p_coords_ang is not None and (recompute_endpoint_energies or r.r_energy_eh is None)
            ]
            p_eval_idxs = [
                i
                for i, r in enumerate(stripped)
                if r.p_coords_ang is not None and (recompute_endpoint_energies or r.p_energy_eh is None)
            ]
            end_mols = [
                MoleculeInput(stripped[i].atomic_numbers, stripped[i].r_coords_ang, stripped[i].charge, stripped[i].uhf)
                for i in r_eval_idxs
            ] + [
                MoleculeInput(stripped[i].atomic_numbers, stripped[i].p_coords_ang, stripped[i].charge, stripped[i].uhf)  # type: ignore[arg-type]
                for i in p_eval_idxs
            ]
            if end_mols:
                res_end = oracle_obj.evaluate_batch(end_mols, want_forces=False)
                oracle_calls += len(end_mols)
                n_r = len(r_eval_idxs)
                for k_i, rec_i in enumerate(r_eval_idxs):
                    stripped[rec_i].r_energy_eh = (
                        float(res_end.energies_eh[k_i])
                        if (bool(res_end.converged[k_i]) and np.isfinite(res_end.energies_eh[k_i]))
                        else None
                    )
                for k_i, rec_i in enumerate(p_eval_idxs):
                    idx_e = n_r + k_i
                    stripped[rec_i].p_energy_eh = (
                        float(res_end.energies_eh[idx_e])
                        if (bool(res_end.converged[idx_e]) and np.isfinite(res_end.energies_eh[idx_e]))
                        else None
                    )

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        payloads: list[tuple[Any, ...]] = []
        rec_index_for_payload: list[int] = []

        for r_idx, rec in enumerate(stripped):
            if rec.p_coords_ang is None:
                continue
            b1 = collate_records([rec], device=dev, mode="double_ended", include_targets=False)
            bk = b1.repeat_interleave(k_samples)
            x_gen, b_gen = model.sample_ode(bk, n_steps=n_ode_steps, deterministic_prior=False, generator=gen)
            xs, _bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
            for x_c in xs:
                payloads.append(
                    (
                        rec.atomic_numbers,
                        x_c,
                        rec.r_coords_ang,
                        rec.p_coords_ang,
                        rec.charge,
                        rec.uhf,
                        rec.r_energy_eh,
                        rec.p_energy_eh,
                    )
                )
                rec_index_for_payload.append(r_idx)

        if n_verify_workers > 1 and oracle_worker_name:
            v_kwargs = build_verifier_worker_kwargs(verifier)
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=n_verify_workers,
                mp_context=ctx,
                initializer=spawn_worker_init,
                initargs=(
                    "rxnrlvr.rlvr.eval:_init_verify_worker",
                    (oracle_worker_name, dict(oracle_worker_kwargs or {}), v_kwargs),
                    "1",
                ),
            ) as ex:
                results = list(ex.map(_worker_verify_double, payloads))
        else:
            results = []
            for p in payloads:
                before = _oracle_total_calls(verifier)
                try:
                    results.append(
                        verifier.verify_double_ended(
                            MoleculeInput(p[0], p[1], p[4], p[5]),
                            MoleculeInput(p[0], p[2], p[4], p[5]),
                            MoleculeInput(p[0], p[3], p[4], p[5]),
                            e_r_eh=p[6],
                            e_p_eh=p[7],
                        )
                    )
                except OracleBudgetExceededError:
                    delta = max(0, _oracle_total_calls(verifier) - before)
                    results.append(budget_exhausted_result(n_oracle_evals=delta))

        oracle_calls += sum(r.n_oracle_evals for r in results)
        per_rxn_idx1: list[bool] = []
        per_rxn_irc: list[bool] = []
        status_counts: dict[str, int] = {}
        for vr in results:
            status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
        for r_idx in range(len(stripped)):
            grp = [results[i] for i, ri in enumerate(rec_index_for_payload) if ri == r_idx]
            if not grp:
                continue
            per_rxn_idx1.append(any(v.converged and v.is_index1_saddle for v in grp))
            per_rxn_irc.append(any(v.status == "verified_double" for v in grp))

        n_rxn = max(len(per_rxn_idx1), 1)
        n_tot = max(len(results), 1)
        return {
            "n_reactions": len(per_rxn_idx1),
            "k_samples": k_samples,
            "total_oracle_calls": oracle_calls,
            "sample_index1_rate": float(sum(1 for r in results if r.converged and r.is_index1_saddle) / n_tot),
            "sample_verified_double_rate": float(sum(1 for r in results if r.status == "verified_double") / n_tot),
            "best_of_k_index1_rate": float(sum(per_rxn_idx1) / n_rxn),
            "best_of_k_verified_double_rate": float(sum(per_rxn_irc) / n_rxn),
            "status_counts": status_counts,
        }


__all__ = [
    "_FORBIDDEN_SINGLE_ENDED_META_KEYS",
    "_init_verify_worker",
    "_make_budget_exhausted_result",
    "_run_gad_single_with_seed",
    "_run_verify_single_with_seed",
    "_strip_record_for_single_ended",
    "_worker_gad_single",
    "_worker_verify_double",
    "_worker_verify_single",
    "build_verifier_worker_kwargs",
    "estimate_gad_call_reserve",
    "estimate_verify_call_reserve",
    "evaluate_double_ended_oracle",
    "evaluate_fixed_x0_direction_control",
    "evaluate_single_ended_oracle",
]
