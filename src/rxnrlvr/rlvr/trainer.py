"""SFT and single-ended zero-label Flow-GRPO + async BE-GAD self-play trainer for rxnrlvr."""
from __future__ import annotations

import copy
import hashlib
import inspect
import io
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    atomic_masses_au,
    be_change_reaction_seed,
    canonical_graph_key,
    covalent_adjacency,
    internal_mw_basis,
    kabsch_align,
    min_interatomic_distance,
)
from rxnrlvr.models.flow import (
    V3_OPTIONAL_STATE_PREFIXES,
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    EventPolicyRollout,
    FlowBatch,
    SDERollout,
    center_masked,
    collate_records,
    extract_coords_and_be,
    extract_modes,
    load_pretrained_partial,
    project_conserved_be,
)
from rxnrlvr.oracles import MoleculeInput, build_oracle
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
    gentlest_ascent_search,
    shape_single_ended_group_rewards,
)

try:
    from rxnrlvr.geometry import (
        MODE_CANONICAL_METRIC,
        cart_mode_to_mw as _geom_cart_mode_to_mw,
        mw_mode_to_cart as _geom_mw_mode_to_cart,
        project_mode_mw as _geom_project_mode_mw,
    )
except ImportError:  # Pre-merge isolated workspace fallback until swarm-eng-geometry lands.
    MODE_CANONICAL_METRIC = "mass_weighted"
    _geom_cart_mode_to_mw = None  # type: ignore[assignment]
    _geom_mw_mode_to_cart = None  # type: ignore[assignment]
    _geom_project_mode_mw = None  # type: ignore[assignment]

try:
    from rxnrlvr.verifier.saddle import (
        budget_exhausted_result as _saddle_budget_exhausted_result,
        cap_terminal_reward as _saddle_cap_terminal_reward,
    )
except ImportError:  # Pre-merge isolated workspace fallback until swarm-eng-geometry lands.
    _saddle_budget_exhausted_result = None  # type: ignore[assignment]
    _saddle_cap_terminal_reward = None  # type: ignore[assignment]


ALL_STATUS_KEYS: tuple[str, ...] = (
    "clash",
    "scf_fail",
    "non_index1",
    "index1_both_R",
    "index1_no_R",
    "verified_one_R",
    "budget_exhausted",
)
ELITE_BUFFER_SCHEMA: str = "rxnrlvr-elite-buffer/v1"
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
ARM_DISPLAY_NAMES: dict[str, str] = {
    "A": "Frozen_SFT",
    "B": "Pure_Flow_GRPO",
    "C": "Raw_Elite_Distill",
    "D0": "Search_Distill_NoMode",
    "D1": "Search_Distill_WithMode",
    "E": "Coord_RLVR_Full",
    "F0": "Factorized_NoRL_Control",
    "F": "Event_RL_Plus_Distill",
    "B_v4": "Pure_Flow_GRPO_V4",
    "D1_v4": "Search_Distill_WithMode_V4",
    "G_NFT": "Pure_DiffusionNFT",
    "H_NFT_D1": "DiffusionNFT_Plus_Search_Distill",
}
_ARM_ALIAS_MAP: dict[str, str] = {
    "a": "A",
    "frozen_sft": "A",
    "b": "B",
    "pure_flow_grpo": "B",
    "c": "C",
    "raw_elite_distill": "C",
    "d": "D1",
    "d1": "D1",
    "physics_search_distill": "D1",
    "search_distill_withmode": "D1",
    "d0": "D0",
    "search_distill_nomode": "D0",
    "e": "E",
    "coord_rlvr_full": "E",
    "f0": "F0",
    "factorized_norl_control": "F0",
    "f": "F",
    "event_rl_plus_distill": "F",
    "b_v4": "B_v4",
    "pure_flow_grpo_v4": "B_v4",
    "d1_v4": "D1_v4",
    "search_distill_withmode_v4": "D1_v4",
    "g": "G_NFT",
    "g_nft": "G_NFT",
    "pure_diffusionnft": "G_NFT",
    "h": "H_NFT_D1",
    "h_nft_d1": "H_NFT_D1",
    "diffusionnft_plus_search_distill": "H_NFT_D1",
}


def mask_batch_zero_spin_cond(batch: FlowBatch) -> FlowBatch:
    """Return a copy of ``batch`` with model-input ``charge/uhf/s_r/q_glob`` zeroed.

    Used strictly for model-conditioning ablation against closed-shell T1x checkpoints;
    quantum oracles and exported candidates MUST continue receiving exact ``charge`` and ``uhf``.
    """
    r_elec = batch.r_elec.clone()
    if r_elec.shape[-1] >= 4:
        r_elec[..., 1] = 0.0
        r_elec[..., 3] = 0.0
    return replace(
        batch,
        charge=torch.zeros_like(batch.charge),
        uhf=torch.zeros_like(batch.uhf),
        r_elec=r_elec,
    )


def file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 digest for a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fn_supports_kwarg(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _project_mode_mw(
    mode_mw: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray,
    *,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    if _geom_project_mode_mw is not None:
        return _geom_project_mode_mw(
            mode_mw,
            coords_ang,
            masses_au,
            normalize=normalize,
            canonicalize_sign=canonicalize_sign,
            eps=eps,
        )
    arr = np.asarray(mode_mw, dtype=np.float64).reshape(len(masses_au), 3)
    q_int = internal_mw_basis(np.asarray(coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM, masses_au)
    if q_int.shape[1] == 0:
        return np.zeros_like(arr)
    proj = (q_int @ (q_int.T @ arr.ravel())).reshape(arr.shape)
    if normalize:
        nrm = float(np.linalg.norm(proj))
        if (not math.isfinite(nrm)) or nrm <= eps:
            return np.zeros_like(arr)
        proj = proj / nrm
    return proj


def _mw_mode_to_cart(
    mode_mw: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray,
    *,
    project_cart_tr: bool = True,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    if _geom_mw_mode_to_cart is not None:
        return _geom_mw_mode_to_cart(
            mode_mw,
            coords_ang,
            masses_au,
            project_cart_tr=project_cart_tr,
            normalize=normalize,
            canonicalize_sign=canonicalize_sign,
            eps=eps,
        )
    arr = np.asarray(mode_mw, dtype=np.float64).reshape(len(masses_au), 3)
    cart = arr / np.sqrt(np.maximum(masses_au, 1.0e-12))[:, None]
    if project_cart_tr:
        q_c = internal_mw_basis(
            np.asarray(coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM,
            np.ones(len(masses_au), dtype=np.float64),
        )
        if q_c.shape[1] > 0:
            cart = (q_c @ (q_c.T @ cart.ravel())).reshape(cart.shape)
    if normalize:
        nrm = float(np.linalg.norm(cart))
        if nrm > eps:
            cart = cart / nrm
    return cart


def _cart_mode_to_mw(
    mode_cart: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray,
    *,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    if _geom_cart_mode_to_mw is not None:
        return _geom_cart_mode_to_mw(
            mode_cart,
            coords_ang,
            masses_au,
            normalize=normalize,
            canonicalize_sign=canonicalize_sign,
            eps=eps,
        )
    arr = np.asarray(mode_cart, dtype=np.float64).reshape(len(masses_au), 3)
    mw = arr * np.sqrt(np.maximum(masses_au, 1.0e-12))[:, None]
    return _project_mode_mw(
        mw, coords_ang, masses_au, normalize=normalize, canonicalize_sign=canonicalize_sign, eps=eps
    )


def _cap_terminal_reward(
    reward: float,
    *,
    status: str,
    converged: bool = False,
    is_index1_saddle: bool = False,
    irc_label: str = "not_run",
    irc_connected: bool = False,
    s2_valid: bool = True,
) -> float:
    if _saddle_cap_terminal_reward is not None:
        return float(
            _saddle_cap_terminal_reward(
                reward,
                status=status,
                converged=converged,
                is_index1_saddle=is_index1_saddle,
                irc_label=irc_label,
                irc_connected=irc_connected,
                s2_valid=s2_valid,
                allow_verified_double=False,
                invalid_reward=-0.8,
            )
        )
    if (not math.isfinite(float(reward))) or (not s2_valid):
        return -0.8
    if (
        status == "verified_one_R"
        and converged
        and is_index1_saddle
        and irc_label == "one_R"
        and irc_connected
    ):
        return float(reward)
    return float(min(float(reward), 0.0))


def _make_budget_exhausted_result(*, n_oracle_evals: int = 0) -> VerificationResult:
    if _saddle_budget_exhausted_result is not None:
        return _saddle_budget_exhausted_result(n_oracle_evals=n_oracle_evals)
    return VerificationResult(
        status="budget_exhausted",
        converged=False,
        energy_eh=float("nan"),
        barrier_fwd_kcal=float("nan"),
        barrier_rev_kcal=float("nan"),
        grad_rms_eh_bohr=float("inf"),
        grad_max_eh_bohr=float("inf"),
        min_dist_ang=float("nan"),
        nu1_cm1=0.0,
        nu2_cm1=0.0,
        n_imag=0,
        is_index1_saddle=False,
        v1_cart_unit=None,
        irc_label="not_run",
        irc_connected=False,
        irc_score=0.0,
        channel_key=None,
        channel_display=None,
        x_p_irc_ang=None,
        b_p_irc=None,
        spin_contamination=0.0,
        reward=0.0,
        reward_components={"budget_exhausted": 0.0},
        n_oracle_evals=int(n_oracle_evals),
    )


def _kabsch_align_with_rotation(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Properly rotate & translate ``mobile`` onto ``target`` (det(R) = +1), returning ``(aligned, R)``."""
    p = np.asarray(mobile, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    p_mean = np.mean(p, axis=0, keepdims=True)
    q_mean = np.mean(q, axis=0, keepdims=True)
    p_c = p - p_mean
    q_c = q - q_mean
    cov = p_c.T @ q_c
    u, _s, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    sign_mat = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    rot = vt.T @ sign_mat @ u.T
    return (p_c @ rot.T) + q_mean, rot


def _extract_canonical_mode_mw(
    ver: VerificationResult, atomic_numbers: np.ndarray, ts_coords_ang: np.ndarray
) -> np.ndarray | None:
    """Return canonical mass-weighted unit ``[v-]`` from a :class:`VerificationResult`, or ``None``."""
    n_at = int(len(atomic_numbers))
    v_mw = getattr(ver, "v1_mw_unit", None)
    if v_mw is not None:
        arr = np.asarray(v_mw, dtype=np.float64).reshape(n_at, 3)
        if np.all(np.isfinite(arr)) and float(np.linalg.norm(arr)) > 1.0e-12:
            return arr / float(np.linalg.norm(arr))
    if ver.v1_cart_unit is not None:
        arr_c = np.asarray(ver.v1_cart_unit, dtype=np.float64).reshape(n_at, 3)
        if np.all(np.isfinite(arr_c)) and float(np.linalg.norm(arr_c)) > 1.0e-12:
            masses = atomic_masses_au(atomic_numbers)
            return _cart_mode_to_mw(arr_c, ts_coords_ang, masses, normalize=True, canonicalize_sign=False)
    return None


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
    if seed_mode_mw is not None and _fn_supports_kwarg(verifier.verify_single_ended, "seed_mode_mw"):
        return verifier.verify_single_ended(
            mol_ts, mol_r, b_r=b_r, b_pred=b_pred, e_r_eh=e_r_eh, seed_mode_mw=seed_mode_mw
        )
    return verifier.verify_single_ended(mol_ts, mol_r, b_r=b_r, b_pred=b_pred, e_r_eh=e_r_eh)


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
    if seed_mode_mw is not None and _fn_supports_kwarg(verifier.search_and_verify_single_ended, "seed_mode_mw"):
        return verifier.search_and_verify_single_ended(
            mol_ts,
            mol_r,
            b_r=b_r,
            b_pred=b_pred,
            gad_steps=gad_steps,
            e_r_eh=e_r_eh,
            seed_mode_mw=seed_mode_mw,
        )
    if seed_mode_mw is not None and gad_steps > 0:
        min_d = min_interatomic_distance(mol_ts.coords_ang)
        if np.all(np.isfinite(mol_ts.coords_ang)) and min_d >= verifier.cfg.min_dist_cutoff_ang:
            masses = atomic_masses_au(mol_ts.atomic_numbers)
            seed_cart = _mw_mode_to_cart(
                seed_mode_mw, mol_ts.coords_ang, masses, project_cart_tr=True, normalize=True
            )
            refined, _v1, n_gad = gentlest_ascent_search(
                verifier.oracle,
                mol_ts,
                seed_cart_dir=seed_cart,
                n_steps=gad_steps,
                delta_bohr=verifier.delta_bohr,
            )
        else:
            refined, n_gad = mol_ts, 0
        ver = _run_verify_single_with_seed(
            verifier, refined, mol_r, b_r=b_r, b_pred=b_pred, e_r_eh=e_r_eh, seed_mode_mw=seed_mode_mw
        )
        ver.n_oracle_evals += int(n_gad)
        return refined, ver
    return verifier.search_and_verify_single_ended(
        mol_ts, mol_r, b_r=b_r, b_pred=b_pred, gad_steps=gad_steps, e_r_eh=e_r_eh
    )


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
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    oracle = build_oracle(oracle_name, **oracle_kwargs)
    vk = dict(verifier_kwargs)
    rc_dict = vk.pop("reward_cfg", None)
    reward_cfg = RewardConfig(**rc_dict) if rc_dict else RewardConfig()
    _WORKER_VERIFIER = MatrixFreeSaddleVerifier(oracle, reward_cfg=reward_cfg, **vk)


def _worker_verify_single(payload: tuple[Any, ...]) -> VerificationResult:
    assert _WORKER_VERIFIER is not None
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh = payload[:8]
    seed_mode_mw = payload[8] if len(payload) > 8 else None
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
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh, gad_steps = payload[:9]
    seed_mode_mw = payload[9] if len(payload) > 9 else None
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
    z, x_ts, x_r, x_p, charge, uhf, e_r_eh, e_p_eh = payload
    return _WORKER_VERIFIER.verify_double_ended(
        MoleculeInput(z, x_ts, charge=charge, uhf=uhf),
        MoleculeInput(z, x_r, charge=charge, uhf=uhf),
        MoleculeInput(z, x_p, charge=charge, uhf=uhf),
        e_r_eh=e_r_eh,
        e_p_eh=e_p_eh,
    )


# ---------------------------------------------------------------------------
# Configuration, EMA, and Checkpointing
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Bounded compute and optimization configuration for SFT and Single-Ended RLVR."""

    # SFT
    sft_steps: int = 60_000
    sft_batch_size: int = 64
    sft_lr: float = 5.0e-4
    sft_beta1: float = 0.95
    sft_weight_decay: float = 1.0e-4
    sft_grad_clip: float = 1.0
    sft_ema_decay: float = 0.999
    sft_warmup_steps: int = 1_000
    symmetrize_endpoints: bool = True
    sft_eval_every: int = 2_000

    # Single-ended online Flow-GRPO + async BE-GAD self-play
    rl_iterations: int = 60
    rxns_per_iter: int = 4
    group_size: int = 12
    sde_steps: int = 12
    noise_scale: float = 0.30
    rl_lr: float = 2.0e-5
    rl_weight_decay: float = 1.0e-4
    ppo_epochs: int = 2
    clip_eps: float = 0.20
    kl_beta: float = 0.04
    grad_clip: float = 1.0
    enable_diversity: bool = True
    multi_channel_elites: bool = True
    enable_gad_self_play: bool = True
    gad_top_k_per_rxn: int = 2
    gad_steps: int = 16
    cold_start_be_kick_ang: float = 0.0
    elite_loss_weight: float = 0.50
    elite_batch_size: int = 8
    anchor_loss_weight: float = 0.15
    anchor_batch_size: int = 8
    scale_balanced_sampling: bool = True
    seed: int = 42

    # Hard compute & budget caps (stop-at-first-limit)
    max_oracle_calls: int = 150_000
    max_wall_sec: float = 14_400.0

    # Parallel CPU worker pool for CPU oracles (e.g. tblite_gfn2_xtb)
    n_verify_workers: int = 1
    oracle_worker_name: str | None = None
    oracle_worker_kwargs: dict[str, Any] = field(default_factory=dict)

    # v3 orthogonal arm & attribution toggles (defaults preserve v2 TrainConfig compatibility)
    arm_name: str | None = None
    enable_policy_grad: bool = True
    pg_space: str = "coord"                      # "none" | "coord" | "joint" | "event"
    sde_noise_scale_b: float = 0.0               # >0 enables joint (X, B) stochastic reverse-SDE
    enable_elite_admission: bool = True
    enable_elite_distillation: bool = True
    elite_source: str = "both"                   # "none" | "raw" | "search" | "both"
    elite_require_stationary_grad: bool = True
    elite_max_grad_rms_eh_bohr: float | None = 2.5e-3
    elite_max_grad_max_eh_bohr: float | None = 5.0e-3
    elite_min_barrier_kcal: float = -2.0
    elite_max_barrier_kcal: float = 150.0
    elite_max_spin_contamination: float | None = 0.25
    elite_channel_balanced: bool = True
    elite_barrier_temp_kcal: float | None = 15.0
    enable_mode_distillation: bool = False
    mode_loss_weight: float = 0.0
    factorized_event: bool = False
    event_distill_weight: float = 0.0
    event_kl_beta: float = 0.04
    event_reward_w_barrier: float = 0.50
    event_reward_barrier_temp_kcal: float = 25.0
    event_reward_w_cost: float = 0.35
    event_reward_cost_scale_evals: float = 80.0
    event_reward_w_novelty: float = 0.40
    event_reward_duplicate_decay_base: float = 0.50
    distill_steps_per_iter: int = 1
    gad_seed_with_predicted_mode: bool = False
    offline_only: bool = False
    # Exact E/F budget checkpoint milestones (e.g. (15_000, 30_000, 45_000) for v3 arms)
    checkpoint_call_milestones: tuple[int, ...] = ()
    strict_hard_budget: bool = True
    # Optional explicit per-candidate call reserve overrides (None -> conservative worst-case from verifier)
    verify_call_reserve: int | None = None
    gad_call_reserve: int | None = None

    # v4 DiffusionNFT, smooth reward, and bug-fix opt-ins (defaults preserve v3 compatibility)
    reward_mode: str = "v3"                      # "v3" | "v4_smooth"
    min_barrier_v4_kcal: float = 1.5
    nft_beta: float = 1.0                        # 1.0 matches Trèfle (avoids 2x overshoot at beta=0.5)
    nft_reg_weight: float = 0.05
    nft_ema_decay: float = 0.90
    nft_adv_eps: float = 1.0e-2
    nft_epochs: int = 2
    nft_n_ode_steps: int = 16
    nft_event_loss_weight: float = 0.5
    nft_time_weighting: bool = False
    nft_use_smoothing: bool = True
    nft_update_old_every: int = 1
    nft_time_sampling: str = "uniform"           # "uniform" | "logit_normal"
    nft_t_min: float = 0.05
    nft_t_max: float = 0.95
    clamp_mixed_non_one_r_nonpos: bool = False
    per_reactant_boltzmann: bool = False
    adaptive_scale_bucket: bool = False
    mode_time_weight_power: float = 0.0
    t1x_anchor_weight: float = 0.05
    gad_top_k_per_group: int = 0                 # >0 caps GAD refinement to top-k candidates per group
    zero_spin_cond: bool = False                 # model-only ablation zeroing charge/uhf/s_r/q_glob

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_arm_name(arm: str) -> str:
    """Normalize a v3 arm identifier/alias to canonical code in ``{A, B, C, D0, D1, E, F0, F}``."""
    key = arm.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _ARM_ALIAS_MAP:
        raise ValueError(
            f"Unknown v3 arm {arm!r}. Expected one of {sorted(ARM_DISPLAY_NAMES)} (or alias 'D')."
        )
    return _ARM_ALIAS_MAP[key]


def validate_arm_invariants(
    cfg: TrainConfig,
    model_cfg: ConservedSaddleConfig | None = None,
    *,
    offline_mode: bool | None = None,
) -> None:
    """Enforce strict runtime orthogonal toggle invariants so arms A–F / D0 / D1 / F0 cannot leak."""
    if cfg.pg_space not in {"none", "coord", "joint", "event", "nft"}:
        raise ValueError(f"Invalid pg_space={cfg.pg_space!r}")
    if cfg.reward_mode not in {"v3", "v4_smooth"}:
        raise ValueError(f"Invalid reward_mode={cfg.reward_mode!r}")
    if cfg.pg_space == "nft":
        if float(cfg.nft_beta) <= 0.0:
            raise ValueError(f"Invalid nft_beta={cfg.nft_beta!r}; must be > 0.0")
        if not (0.0 <= float(cfg.nft_ema_decay) <= 1.0):
            raise ValueError(f"Invalid nft_ema_decay={cfg.nft_ema_decay!r}; must be in [0.0, 1.0]")
        if int(cfg.nft_update_old_every) < 1:
            raise ValueError(f"Invalid nft_update_old_every={cfg.nft_update_old_every!r}; must be >= 1")
        if int(cfg.nft_n_ode_steps) < 1:
            raise ValueError(f"Invalid nft_n_ode_steps={cfg.nft_n_ode_steps!r}; must be >= 1")
        if int(cfg.nft_epochs) < 1:
            raise ValueError(f"Invalid nft_epochs={cfg.nft_epochs!r}; must be >= 1")
    if cfg.elite_source not in {"none", "raw", "search", "both"}:
        raise ValueError(f"Invalid elite_source={cfg.elite_source!r}")
    if (not cfg.enable_elite_distillation) and cfg.elite_loss_weight > 0.0:
        raise ValueError(
            f"Invariant violation: enable_elite_distillation=False but elite_loss_weight={cfg.elite_loss_weight} > 0."
        )
    if (not cfg.enable_mode_distillation) and cfg.mode_loss_weight > 0.0:
        raise ValueError(
            f"Invariant violation: enable_mode_distillation=False but mode_loss_weight={cfg.mode_loss_weight} > 0."
        )
    if cfg.max_oracle_calls < 0:
        raise ValueError(f"max_oracle_calls must be >= 0, got {cfg.max_oracle_calls}")
    if cfg.pg_space == "joint":
        has_b_noise = (cfg.sde_noise_scale_b > 0.0) or (
            model_cfg is not None and model_cfg.sde_noise_scale_b > 0.0
        )
        if not has_b_noise:
            raise ValueError(
                "Invariant violation: pg_space='joint' requires sde_noise_scale_b > 0.0 "
                "(otherwise BE updates remain deterministic)."
            )
    if cfg.arm_name is None:
        return

    arm = normalize_arm_name(cfg.arm_name)
    is_offline = cfg.offline_only if offline_mode is None else bool(offline_mode)

    def _req(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"Arm {arm} ({ARM_DISPLAY_NAMES[arm]}) invariant violation: {msg}")

    if arm == "A":
        _req(not cfg.enable_policy_grad, "must disable policy gradient")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        _req(not cfg.enable_gad_self_play, "must disable GAD self-play")
        _req(not cfg.enable_elite_admission, "must disable elite admission")
        _req(not cfg.enable_elite_distillation and cfg.elite_loss_weight == 0.0, "must disable elite distillation")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0")
        _req(cfg.max_oracle_calls == 0, "max_oracle_calls must be 0 (frozen baseline)")
        _req(not cfg.factorized_event, "factorized_event must be False")
    elif arm == "B":
        _req(cfg.enable_policy_grad, "must enable policy gradient")
        _req(cfg.pg_space in {"coord", "joint"}, f"pg_space must be 'coord' or 'joint', got {cfg.pg_space!r}")
        _req(not cfg.enable_gad_self_play, "must disable GAD self-play (use_gad/enable_gad_self_play)")
        _req(not cfg.enable_elite_admission, "must disable elite admission")
        _req(cfg.elite_source == "none", "elite_source must be 'none'")
        _req(not cfg.enable_elite_distillation, "must disable elite distillation")
        _req(cfg.elite_loss_weight == 0.0, f"elite_loss_weight must be 0.0, got {cfg.elite_loss_weight}")
        _req(not cfg.enable_mode_distillation and cfg.mode_loss_weight == 0.0, "must disable mode distillation")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "C":
        _req(not cfg.enable_policy_grad, "must disable policy gradient")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        _req(not cfg.enable_gad_self_play, "must disable GAD self-play")
        _req(cfg.enable_elite_admission, "must enable elite admission for raw one_R candidates")
        _req(cfg.elite_source == "raw", f"elite_source must be 'raw', got {cfg.elite_source!r}")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "must enable elite distillation")
        _req(not cfg.enable_mode_distillation and cfg.mode_loss_weight == 0.0, "must disable mode distillation")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "D0":
        _req(not cfg.enable_policy_grad, "must disable policy gradient")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        if is_offline:
            _req(not cfg.enable_gad_self_play, "offline D0 must disable GAD self-play")
            _req(not cfg.enable_elite_admission, "offline D0 must disable elite admission")
            _req(cfg.max_oracle_calls == 0, "offline D0 must have max_oracle_calls == 0")
        else:
            _req(cfg.enable_gad_self_play, "online D0 must enable GAD self-play")
            _req(cfg.enable_elite_admission and cfg.elite_source == "search", "online D0 must admit search elites only")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "must enable elite distillation")
        _req(not cfg.enable_mode_distillation and cfg.mode_loss_weight == 0.0, "D0 must disable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "D0 must enforce stationary-convergence admission")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "D1":
        _req(not cfg.enable_policy_grad, "must disable policy gradient")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        if is_offline:
            _req(not cfg.enable_gad_self_play, "offline D1 must disable GAD self-play")
            _req(not cfg.enable_elite_admission, "offline D1 must disable elite admission")
            _req(cfg.max_oracle_calls == 0, "offline D1 must have max_oracle_calls == 0")
        else:
            _req(cfg.enable_gad_self_play, "online D1 must enable GAD self-play")
            _req(cfg.enable_elite_admission and cfg.elite_source == "search", "online D1 must admit search elites only")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "must enable elite distillation")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "D1 must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "D1 must enforce stationary-convergence admission")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(model_cfg.predict_mode, "D1 requires model_cfg.predict_mode=True")
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "E":
        _req(cfg.enable_policy_grad, "must enable policy gradient")
        _req(cfg.pg_space in {"coord", "joint"}, f"pg_space must be 'coord' or 'joint', got {cfg.pg_space!r}")
        _req(cfg.enable_gad_self_play, "must enable GAD self-play")
        _req(cfg.enable_elite_admission and cfg.elite_source == "search", "E must admit search elites only")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "must enable elite distillation")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "E must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "E must enforce stationary-convergence admission")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(model_cfg.predict_mode, "E requires model_cfg.predict_mode=True")
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "F0":
        _req(not cfg.enable_policy_grad, "F0 must disable policy gradient (pure supervised control)")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        _req(cfg.factorized_event, "F0 requires factorized_event=True")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "F0 must enable geometry distillation")
        _req(cfg.event_distill_weight > 0.0, "F0 must enable supervised event distillation (event_distill_weight > 0)")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "F0 must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "F0 must enforce stationary-convergence admission")
        if is_offline:
            _req(not cfg.enable_gad_self_play, "offline F0 must disable GAD self-play")
            _req(cfg.max_oracle_calls == 0, "offline F0 must have max_oracle_calls == 0")
        if model_cfg is not None:
            _req(model_cfg.factorized_event, "F0 requires model_cfg.factorized_event=True")
            _req(model_cfg.predict_mode, "F0 requires model_cfg.predict_mode=True")
    elif arm == "F":
        _req(cfg.enable_policy_grad, "F must enable event-level policy gradient")
        _req(cfg.pg_space == "event", f"F must use pg_space='event' (no coord PG), got {cfg.pg_space!r}")
        _req(cfg.factorized_event, "F requires factorized_event=True")
        _req(cfg.enable_gad_self_play, "F must enable GAD self-play")
        _req(cfg.enable_elite_admission and cfg.elite_source == "search", "F must admit search elites only")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "F must enable geometry distillation")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "F must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "F must enforce stationary-convergence admission")
        if model_cfg is not None:
            _req(model_cfg.factorized_event, "F requires model_cfg.factorized_event=True")
            _req(model_cfg.predict_mode, "F requires model_cfg.predict_mode=True")
            _req(
                model_cfg.event_policy_detach_backbone,
                "F requires model_cfg.event_policy_detach_backbone=True to prevent event PG / dual-AdamW leakage into p_theta",
            )
    elif arm == "B_v4":
        _req(cfg.enable_policy_grad, "must enable policy gradient")
        _req(cfg.pg_space in {"coord", "joint"}, f"pg_space must be 'coord' or 'joint', got {cfg.pg_space!r}")
        _req(not cfg.enable_gad_self_play, "must disable GAD self-play")
        _req(not cfg.enable_elite_admission, "must disable elite admission")
        _req(cfg.elite_source == "none", "elite_source must be 'none'")
        _req(not cfg.enable_elite_distillation and cfg.elite_loss_weight == 0.0, "must disable elite distillation")
        _req(not cfg.enable_mode_distillation and cfg.mode_loss_weight == 0.0, "must disable mode distillation")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        _req(cfg.clamp_mixed_non_one_r_nonpos, "B_v4 requires clamp_mixed_non_one_r_nonpos=True")
        _req(cfg.reward_mode == "v4_smooth", "B_v4 requires reward_mode='v4_smooth'")
        _req(cfg.adaptive_scale_bucket, "B_v4 requires adaptive_scale_bucket=True")
        if model_cfg is not None:
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "D1_v4":
        _req(not cfg.enable_policy_grad, "must disable policy gradient")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        if is_offline:
            _req(not cfg.enable_gad_self_play, "offline D1_v4 must disable GAD self-play")
            _req(not cfg.enable_elite_admission, "offline D1_v4 must disable elite admission")
            _req(cfg.max_oracle_calls == 0, "offline D1_v4 must have max_oracle_calls == 0")
        else:
            _req(cfg.enable_gad_self_play, "online D1_v4 must enable GAD self-play")
            _req(cfg.enable_elite_admission and cfg.elite_source == "search", "online D1_v4 must admit search elites only")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "must enable elite distillation")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "D1_v4 must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "D1_v4 must enforce stationary-convergence admission")
        _req(cfg.per_reactant_boltzmann, "D1_v4 requires per_reactant_boltzmann=True")
        _req(cfg.adaptive_scale_bucket, "D1_v4 requires adaptive_scale_bucket=True")
        _req(cfg.reward_mode == "v4_smooth", "D1_v4 requires reward_mode='v4_smooth'")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(model_cfg.predict_mode, "D1_v4 requires model_cfg.predict_mode=True")
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "G_NFT":
        _req(cfg.enable_policy_grad, "G_NFT must enable policy gradient (DiffusionNFT)")
        _req(cfg.pg_space == "nft", f"G_NFT requires pg_space='nft', got {cfg.pg_space!r}")
        _req(not cfg.enable_gad_self_play, "G_NFT must disable GAD self-play")
        _req(not cfg.enable_elite_admission, "G_NFT must disable elite admission")
        _req(cfg.elite_source == "none", "elite_source must be 'none'")
        _req(not cfg.enable_elite_distillation and cfg.elite_loss_weight == 0.0, "G_NFT must disable elite distillation")
        _req(not cfg.enable_mode_distillation and cfg.mode_loss_weight == 0.0, "G_NFT must disable mode distillation")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        _req(cfg.clamp_mixed_non_one_r_nonpos, "G_NFT requires clamp_mixed_non_one_r_nonpos=True")
        _req(cfg.reward_mode == "v4_smooth", "G_NFT requires reward_mode='v4_smooth'")
        _req(cfg.adaptive_scale_bucket, "G_NFT requires adaptive_scale_bucket=True")
        if model_cfg is not None:
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")
    elif arm == "H_NFT_D1":
        _req(cfg.enable_policy_grad, "H_NFT_D1 must enable policy gradient (DiffusionNFT)")
        _req(cfg.pg_space == "nft", f"H_NFT_D1 requires pg_space='nft', got {cfg.pg_space!r}")
        _req(cfg.enable_gad_self_play, "H_NFT_D1 must enable GAD self-play")
        _req(cfg.enable_elite_admission and cfg.elite_source == "search", "H_NFT_D1 must admit search elites only")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "H_NFT_D1 must enable elite distillation")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "H_NFT_D1 must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "H_NFT_D1 must enforce stationary-convergence admission")
        _req(cfg.per_reactant_boltzmann, "H_NFT_D1 requires per_reactant_boltzmann=True")
        _req(cfg.clamp_mixed_non_one_r_nonpos, "H_NFT_D1 requires clamp_mixed_non_one_r_nonpos=True")
        _req(cfg.reward_mode == "v4_smooth", "H_NFT_D1 requires reward_mode='v4_smooth'")
        _req(cfg.adaptive_scale_bucket, "H_NFT_D1 requires adaptive_scale_bucket=True")
        _req(cfg.event_distill_weight == 0.0, "event_distill_weight must be 0.0")
        _req(not cfg.factorized_event, "factorized_event must be False")
        if model_cfg is not None:
            _req(model_cfg.predict_mode, "H_NFT_D1 requires model_cfg.predict_mode=True")
            _req(not model_cfg.factorized_event, "model_cfg.factorized_event must be False")


def make_arm_model_config(
    base_cfg: ConservedSaddleConfig, arm: str, **overrides: Any
) -> ConservedSaddleConfig:
    """Derive a validated :class:`ConservedSaddleConfig` for v3 arm ``A–F`` / ``D0`` / ``D1`` / ``F0``."""
    canon = normalize_arm_name(arm)
    preset: dict[str, Any] = {
        "mode": "single_ended",
        "predict_mode": False,
        "mode_loss_weight": 0.0,
        "mode_space": MODE_CANONICAL_METRIC,
        "factorized_event": False,
    }
    if canon in {"D1", "E", "D1_v4", "H_NFT_D1"}:
        preset.update({"predict_mode": True, "mode_loss_weight": 0.50})
    elif canon in {"F0", "F"}:
        preset.update(
            {
                "predict_mode": True,
                "mode_loss_weight": 0.50,
                "factorized_event": True,
                "event_policy_detach_backbone": True,
            }
        )
    preset.update(overrides)
    return base_cfg.with_overrides(**preset)


def make_arm_train_config(
    arm: str, *, offline: bool | None = None, **overrides: Any
) -> TrainConfig:
    """Build and validate an orthogonal :class:`TrainConfig` preset for ``A–F`` / ``D0`` / ``D1`` / ``F0``."""
    canon = normalize_arm_name(arm)
    is_offline = (canon in {"D0", "F0"}) if offline is None else bool(offline)
    milestones = (15_000, 30_000, 45_000)
    milestones_v4 = (50_000, 100_000, 200_000)

    if canon == "A":
        kw: dict[str, Any] = dict(
            arm_name="A",
            enable_policy_grad=False,
            pg_space="none",
            enable_gad_self_play=False,
            enable_elite_admission=False,
            enable_elite_distillation=False,
            elite_source="none",
            elite_loss_weight=0.0,
            enable_mode_distillation=False,
            mode_loss_weight=0.0,
            factorized_event=False,
            event_distill_weight=0.0,
            max_oracle_calls=0,
            checkpoint_call_milestones=(),
            offline_only=True,
        )
    elif canon == "B":
        kw = dict(
            arm_name="B",
            enable_policy_grad=True,
            pg_space="coord",
            enable_gad_self_play=False,
            enable_elite_admission=False,
            enable_elite_distillation=False,
            elite_source="none",
            elite_loss_weight=0.0,
            enable_mode_distillation=False,
            mode_loss_weight=0.0,
            factorized_event=False,
            event_distill_weight=0.0,
            enable_diversity=True,
            max_oracle_calls=45_000,
            checkpoint_call_milestones=milestones,
            offline_only=False,
        )
    elif canon == "C":
        kw = dict(
            arm_name="C",
            enable_policy_grad=False,
            pg_space="none",
            enable_gad_self_play=False,
            enable_elite_admission=True,
            enable_elite_distillation=True,
            elite_source="raw",
            elite_require_stationary_grad=False,
            elite_max_grad_rms_eh_bohr=None,
            elite_max_grad_max_eh_bohr=None,
            elite_loss_weight=1.0,
            enable_mode_distillation=False,
            mode_loss_weight=0.0,
            factorized_event=False,
            event_distill_weight=0.0,
            max_oracle_calls=45_000,
            checkpoint_call_milestones=milestones,
            offline_only=False,
        )
    elif canon == "D0":
        kw = dict(
            arm_name="D0",
            enable_policy_grad=False,
            pg_space="none",
            enable_gad_self_play=not is_offline,
            enable_elite_admission=not is_offline,
            enable_elite_distillation=True,
            elite_source="none" if is_offline else "search",
            elite_require_stationary_grad=True,
            elite_loss_weight=1.0,
            enable_mode_distillation=False,
            mode_loss_weight=0.0,
            factorized_event=False,
            event_distill_weight=0.0,
            max_oracle_calls=0 if is_offline else 45_000,
            checkpoint_call_milestones=() if is_offline else milestones,
            offline_only=is_offline,
        )
    elif canon == "D1":
        kw = dict(
            arm_name="D1",
            enable_policy_grad=False,
            pg_space="none",
            enable_gad_self_play=not is_offline,
            enable_elite_admission=not is_offline,
            enable_elite_distillation=True,
            elite_source="none" if is_offline else "search",
            elite_require_stationary_grad=True,
            elite_loss_weight=1.0,
            enable_mode_distillation=True,
            mode_loss_weight=0.50,
            factorized_event=False,
            event_distill_weight=0.0,
            max_oracle_calls=0 if is_offline else 45_000,
            checkpoint_call_milestones=() if is_offline else milestones,
            offline_only=is_offline,
        )
    elif canon == "E":
        kw = dict(
            arm_name="E",
            enable_policy_grad=True,
            pg_space="coord",
            enable_gad_self_play=True,
            enable_elite_admission=True,
            enable_elite_distillation=True,
            elite_source="search",
            elite_require_stationary_grad=True,
            elite_loss_weight=0.50,
            enable_mode_distillation=True,
            mode_loss_weight=0.50,
            factorized_event=False,
            event_distill_weight=0.0,
            enable_diversity=True,
            max_oracle_calls=45_000,
            checkpoint_call_milestones=milestones,
            offline_only=False,
        )
    elif canon == "F0":
        kw = dict(
            arm_name="F0",
            enable_policy_grad=False,
            pg_space="none",
            enable_gad_self_play=False,
            enable_elite_admission=False,
            enable_elite_distillation=True,
            elite_source="none",
            elite_require_stationary_grad=True,
            elite_loss_weight=1.0,
            enable_mode_distillation=True,
            mode_loss_weight=0.50,
            factorized_event=True,
            event_distill_weight=1.0,
            max_oracle_calls=0,
            checkpoint_call_milestones=(),
            offline_only=True,
        )
    elif canon == "F":
        kw = dict(
            arm_name="F",
            enable_policy_grad=True,
            pg_space="event",
            enable_gad_self_play=True,
            enable_elite_admission=True,
            enable_elite_distillation=True,
            elite_source="search",
            elite_require_stationary_grad=True,
            elite_loss_weight=1.0,
            enable_mode_distillation=True,
            mode_loss_weight=0.50,
            factorized_event=True,
            event_distill_weight=0.0,
            enable_diversity=True,
            max_oracle_calls=45_000,
            checkpoint_call_milestones=milestones,
            offline_only=False,
        )
    elif canon == "B_v4":
        kw = dict(
            arm_name="B_v4",
            enable_policy_grad=True,
            pg_space="coord",
            enable_gad_self_play=False,
            enable_elite_admission=False,
            enable_elite_distillation=False,
            elite_source="none",
            elite_loss_weight=0.0,
            enable_mode_distillation=False,
            mode_loss_weight=0.0,
            factorized_event=False,
            event_distill_weight=0.0,
            enable_diversity=True,
            reward_mode="v4_smooth",
            clamp_mixed_non_one_r_nonpos=True,
            adaptive_scale_bucket=True,
            anchor_loss_weight=0.05,
            t1x_anchor_weight=0.05,
            rl_lr=5.0e-5,
            rxns_per_iter=6,
            group_size=8,
            gad_steps=0,
            max_oracle_calls=200_000,
            checkpoint_call_milestones=milestones_v4,
            offline_only=False,
        )
    elif canon == "D1_v4":
        kw = dict(
            arm_name="D1_v4",
            enable_policy_grad=False,
            pg_space="none",
            enable_gad_self_play=not is_offline,
            enable_elite_admission=not is_offline,
            enable_elite_distillation=True,
            elite_source="none" if is_offline else "search",
            elite_require_stationary_grad=True,
            elite_min_barrier_kcal=1.5,
            elite_loss_weight=1.0,
            enable_mode_distillation=True,
            mode_loss_weight=0.50,
            mode_time_weight_power=2.0,
            factorized_event=False,
            event_distill_weight=0.0,
            per_reactant_boltzmann=True,
            adaptive_scale_bucket=True,
            clamp_mixed_non_one_r_nonpos=True,
            reward_mode="v4_smooth",
            anchor_loss_weight=0.05,
            t1x_anchor_weight=0.05,
            rl_lr=5.0e-5,
            rxns_per_iter=6,
            group_size=8,
            gad_steps=24,
            gad_top_k_per_rxn=2,
            max_oracle_calls=0 if is_offline else 200_000,
            checkpoint_call_milestones=() if is_offline else milestones_v4,
            offline_only=is_offline,
        )
    elif canon == "G_NFT":
        kw = dict(
            arm_name="G_NFT",
            enable_policy_grad=True,
            pg_space="nft",
            enable_gad_self_play=False,
            enable_elite_admission=False,
            enable_elite_distillation=False,
            elite_source="none",
            elite_loss_weight=0.0,
            enable_mode_distillation=False,
            mode_loss_weight=0.0,
            factorized_event=False,
            event_distill_weight=0.0,
            enable_diversity=True,
            clamp_mixed_non_one_r_nonpos=True,
            reward_mode="v4_smooth",
            adaptive_scale_bucket=True,
            anchor_loss_weight=0.05,
            t1x_anchor_weight=0.05,
            rl_lr=5.0e-5,
            rxns_per_iter=6,
            group_size=8,
            gad_steps=0,
            nft_beta=1.0,
            nft_reg_weight=0.05,
            nft_ema_decay=0.90,
            nft_adv_eps=1.0e-2,
            nft_epochs=2,
            nft_n_ode_steps=16,
            nft_event_loss_weight=0.5,
            max_oracle_calls=200_000,
            checkpoint_call_milestones=milestones_v4,
            offline_only=False,
        )
    else:  # "H_NFT_D1"
        kw = dict(
            arm_name="H_NFT_D1",
            enable_policy_grad=True,
            pg_space="nft",
            enable_gad_self_play=True,
            enable_elite_admission=True,
            enable_elite_distillation=True,
            elite_source="search",
            elite_require_stationary_grad=True,
            elite_min_barrier_kcal=1.5,
            elite_loss_weight=0.50,
            enable_mode_distillation=True,
            mode_loss_weight=0.50,
            mode_time_weight_power=2.0,
            factorized_event=False,
            event_distill_weight=0.0,
            enable_diversity=True,
            per_reactant_boltzmann=True,
            clamp_mixed_non_one_r_nonpos=True,
            reward_mode="v4_smooth",
            adaptive_scale_bucket=True,
            anchor_loss_weight=0.05,
            t1x_anchor_weight=0.05,
            rl_lr=5.0e-5,
            rxns_per_iter=6,
            group_size=8,
            gad_steps=24,
            gad_top_k_per_rxn=2,
            gad_top_k_per_group=2,
            nft_beta=1.0,
            nft_reg_weight=0.05,
            nft_ema_decay=0.90,
            nft_adv_eps=1.0e-2,
            nft_epochs=2,
            nft_n_ode_steps=16,
            nft_event_loss_weight=0.5,
            max_oracle_calls=200_000,
            checkpoint_call_milestones=milestones_v4,
            offline_only=False,
        )

    unknown = set(overrides) - set(TrainConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown TrainConfig override(s): {sorted(unknown)}")
    kw.update(overrides)
    cfg = TrainConfig(**kw)
    validate_arm_invariants(cfg)
    return cfg


class EMAState:
    """Exponential moving average shadow weights for SFT checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def apply_to(self, model: nn.Module) -> dict[str, Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup


def save_checkpoint(
    path: str | Path,
    model: ConservedSaddleFlow,
    *,
    ema_state: EMAState | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_config": model.config.to_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    if ema_state is not None:
        payload["ema_state"] = {k: v.detach().cpu() for k, v in ema_state.shadow.items()}
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
    config_overrides: dict[str, Any] | None = None,
    strict: bool | None = None,
    allow_missing_prefixes: tuple[str, ...] | None = None,
    allow_unexpected_prefixes: tuple[str, ...] = (),
) -> tuple[ConservedSaddleFlow, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ConservedSaddleConfig.from_dict(payload["model_config"])
    if config_overrides:
        cfg = cfg.with_overrides(**config_overrides)
    model = ConservedSaddleFlow(cfg).to(device)
    state_key = "ema_state" if (use_ema and "ema_state" in payload) else "model_state"
    meta = dict(payload.get("metadata", {}))
    use_strict = (not config_overrides) if strict is None else bool(strict)
    if use_strict:
        model.load_state_dict(payload[state_key], strict=True)
    else:
        prefixes = V3_OPTIONAL_STATE_PREFIXES if allow_missing_prefixes is None else allow_missing_prefixes
        report = load_pretrained_partial(
            model,
            payload[state_key],
            allow_missing_prefixes=prefixes,
            allow_unexpected_prefixes=allow_unexpected_prefixes,
        )
        meta["partial_load"] = {
            "n_loaded": len(report["loaded_keys"]),
            "missing_keys": report["missing_keys"],
            "unexpected_keys": report["unexpected_keys"],
        }
    return model, meta


def symmetrize_record_rp(rec: ReactionRecord) -> ReactionRecord:
    """Return the reverse reaction ``(P -> R, same TS)`` strictly for SFT training augmentation."""
    if rec.p_coords_ang is None or rec.ts_coords_ang is None:
        return rec
    rec.ensure_reactant_metadata()
    p_c = rec.p_coords_ang - rec.p_coords_ang.mean(axis=0, keepdims=True)
    ts_aligned, rot_ts = _kabsch_align_with_rotation(rec.ts_coords_ang, p_c)
    r_aligned = kabsch_align(rec.r_coords_ang, p_c)
    new_meta: dict[str, Any] = {}
    mv = rec.metadata.get("mode_vec")
    if mv is not None:
        mv_arr = np.asarray(mv, dtype=np.float64).reshape(rec.n_atoms, 3)
        if np.all(np.isfinite(mv_arr)) and float(np.linalg.norm(mv_arr)) > 1.0e-12:
            # Rotate [v-] by the exact same proper Kabsch rotation R (no translation).
            new_meta["mode_vec"] = (mv_arr @ rot_ts.T).copy()
            if "mode_space" in rec.metadata:
                new_meta["mode_space"] = rec.metadata["mode_space"]
    return ReactionRecord(
        reaction_id=f"{rec.reaction_id}__rev",
        dataset=rec.dataset,
        atomic_numbers=rec.atomic_numbers.copy(),
        r_coords_ang=p_c,
        p_coords_ang=r_aligned,
        ts_coords_ang=ts_aligned,
        b_r=rec.b_p.copy() if rec.b_p is not None else None,
        b_p=rec.b_r.copy() if rec.b_r is not None else None,
        charge=rec.charge,
        uhf=rec.uhf,
        ref_barrier_fwd_kcal=rec.ref_barrier_rev_kcal,
        ref_barrier_rev_kcal=rec.ref_barrier_fwd_kcal,
        mechanism_class=rec.mechanism_class,
        formula=rec.formula,
        parent_group=rec.parent_group,
        r_elec_cond=rec.p_elec_cond.copy() if rec.p_elec_cond is not None else None,
        p_elec_cond=rec.r_elec_cond.copy() if rec.r_elec_cond is not None else None,
        r_energy_eh=rec.p_energy_eh,
        p_energy_eh=rec.r_energy_eh,
        metadata=new_meta,
    )


def _scale_quadrant_bucket(
    rec: ReactionRecord,
    *,
    open_shell_split_atoms: float = 26.0,
    closed_shell_split_atoms: float = 28.0,
) -> str:
    if rec.uhf > 0:
        return "open_shell_large" if rec.n_atoms >= open_shell_split_atoms else "open_shell_small"
    if abs(rec.charge) > 0.5:
        return "charged"
    if rec.n_atoms >= closed_shell_split_atoms:
        return "closed_large"
    return "closed_small"


def _build_scale_buckets(pool: list[ReactionRecord], *, adaptive: bool = False) -> dict[str, list[int]]:
    """Group pool indices into scale/electronic-state buckets, optionally using adaptive median splits."""
    open_split = 26.0
    closed_split = 28.0
    if adaptive and pool:
        open_sizes = [int(r.n_atoms) for r in pool if r.uhf > 0]
        if open_sizes and all(n < 26 for n in open_sizes):
            med = float(np.median(open_sizes))
            lo, hi = min(open_sizes), max(open_sizes)
            open_split = (float(lo) + 0.5) if (med <= lo and hi > lo) else med
        closed_sizes = [int(r.n_atoms) for r in pool if r.uhf == 0 and abs(r.charge) <= 0.5]
        if closed_sizes and all(n < 28 for n in closed_sizes):
            med_c = float(np.median(closed_sizes))
            lo_c, hi_c = min(closed_sizes), max(closed_sizes)
            closed_split = (float(lo_c) + 0.5) if (med_c <= lo_c and hi_c > lo_c) else med_c
    buckets: dict[str, list[int]] = {}
    for i, rec in enumerate(pool):
        bname = _scale_quadrant_bucket(
            rec, open_shell_split_atoms=open_split, closed_shell_split_atoms=closed_split
        )
        buckets.setdefault(bname, []).append(i)
    return buckets


def analytic_per_dof_kl(
    mean_new: Tensor, mean_ref: Tensor, std: float, mask: Tensor
) -> Tensor:
    """Exact per-DOF zero-CoM Gaussian KL ``||mu_new - mu_ref||^2 / (2 * std^2 * dof)``."""
    diff = center_masked(mean_new - mean_ref, mask)
    sq = (diff * diff).sum(dim=(1, 2))
    dof = (3.0 * (mask.sum(dim=1).to(mean_new.dtype) - 1.0)).clamp_min(1.0)
    return 0.5 * sq / (std * std * dof)


def analytic_per_dof_be_kl(
    mean_new_b: Tensor, mean_ref_b: Tensor, std_b: float, mask: Tensor
) -> Tensor:
    """Exact per-DOF conserved-BE Gaussian KL on ``{V = V^T, sum V = 0}``."""
    diff = project_conserved_be(mean_new_b - mean_ref_b, mask)
    sq = (diff * diff).sum(dim=(1, 2))
    n_at = mask.sum(dim=1).to(mean_new_b.dtype)
    dof = (0.5 * n_at * (n_at + 1.0) - 1.0).clamp_min(1.0)
    return 0.5 * sq / (std_b * std_b * dof)


# ---------------------------------------------------------------------------
# All-fail zero-advantage GRPO & event-level reward helpers (#10 item 3)
# ---------------------------------------------------------------------------
def is_verified_one_r_result(ver: VerificationResult) -> bool:
    """Strict joint gate for a verified ``one_R`` index-1 saddle with valid electronic spin state."""
    return bool(
        ver.status == "verified_one_R"
        and ver.converged
        and ver.is_index1_saddle
        and ver.irc_label == "one_R"
        and ver.irc_connected
        and math.isfinite(float(ver.spin_contamination))
        and math.isfinite(float(ver.reward))
    )


def compute_masked_group_advantages(
    shaped_rewards: np.ndarray,
    is_verified_one_r: np.ndarray | list[bool],
    *,
    active_mask: np.ndarray | list[bool] | None = None,
    clip_value: float = 3.0,
    clamp_mixed_non_one_r_nonpos: bool = False,
    adv_eps: float = 1.0e-8,
    std_tol: float = 1.0e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute clipped group-relative GRPO advantages with strict all-fail zero-advantage (#10).

    On any group with ``0`` ``verified_one_R`` outcomes, ALL advantages are forced to exact ``0.0``
    so relative failure energies can never be normalized into positive advantage. When
    ``clamp_mixed_non_one_r_nonpos=True`` (v4 arms), non-``verified_one_R`` entries inside mixed
    groups are additionally clamped to ``<= 0.0`` so failures never receive positive advantage.
    """
    sh = np.asarray(shaped_rewards, dtype=np.float64).copy()
    valid = np.asarray(is_verified_one_r, dtype=bool)
    if sh.shape != valid.shape or sh.ndim != 1:
        raise ValueError(f"shaped_rewards {sh.shape} and is_verified_one_r {valid.shape} must be matching 1D arrays")
    if active_mask is None:
        active = np.ones(len(sh), dtype=bool)
    else:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != sh.shape:
            raise ValueError(f"active_mask {active.shape} must match shaped_rewards {sh.shape}")

    # Defense-in-depth: cap all non-verified_one_R rewards <= 0.0 and sanitize non-finite values.
    sh = np.where(np.isfinite(sh), sh, -0.8)
    valid_act = valid & active
    sh = np.where(valid_act, sh, np.minimum(sh, 0.0))

    n_one_r = int(np.sum(valid_act))
    n_active = int(np.sum(active))
    is_all_fail = n_one_r == 0
    adv = np.zeros(len(sh), dtype=np.float64)

    if (not is_all_fail) and n_active > 0:
        sh_act = sh[active]
        std_g = float(np.std(sh_act))  # population std (ddof=0)
        if std_g > float(std_tol):
            mean_g = float(np.mean(sh_act))
            adv[active] = np.clip((sh_act - mean_g) / (std_g + float(adv_eps)), -float(clip_value), float(clip_value))

    non_one_r_act = active & (~valid_act)
    n_non_one_r_act = int(np.sum(non_one_r_act))
    n_mixed_pos_pre_clamp = 0 if is_all_fail else int(np.sum(adv[non_one_r_act] > 0.0))
    if clamp_mixed_non_one_r_nonpos and (not is_all_fail) and n_non_one_r_act > 0:
        adv[non_one_r_act] = np.minimum(adv[non_one_r_act], 0.0)

    if is_all_fail:
        n_af_non_one_r = n_non_one_r_act
        n_af_pos = int(np.sum(adv[non_one_r_act] > 0.0))
        n_mixed_pos = 0
    else:
        n_af_non_one_r = 0
        n_af_pos = 0
        n_mixed_pos = int(np.sum(adv[non_one_r_act] > 0.0))

    af_pos_frac = float(n_af_pos / n_af_non_one_r) if n_af_non_one_r > 0 else 0.0
    if af_pos_frac != 0.0:
        raise AssertionError(
            f"Invariant violation (#10): all_fail_non_one_r_pos_adv_frac={af_pos_frac} != 0.0"
        )
    if clamp_mixed_non_one_r_nonpos and n_mixed_pos != 0:
        raise AssertionError(
            f"Invariant violation (v4): clamp_mixed_non_one_r_nonpos=True but n_mixed_non_one_r_pos_adv={n_mixed_pos}"
        )
    return adv, {
        "is_all_fail": bool(is_all_fail),
        "n_items": int(len(sh)),
        "n_active": n_active,
        "n_one_r": n_one_r,
        "n_all_fail_non_one_r": n_af_non_one_r,
        "n_all_fail_non_one_r_pos_adv": n_af_pos,
        "all_fail_non_one_r_pos_adv_frac": af_pos_frac,
        "n_mixed_non_one_r_pos_adv": n_mixed_pos,
        "n_mixed_non_one_r_pos_adv_pre_clamp": n_mixed_pos_pre_clamp,
    }


def is_valid_v4_one_r_result(
    ver: VerificationResult,
    *,
    min_barrier_kcal: float = 1.5,
    max_spin_contamination: float = 0.25,
) -> bool:
    """Strict v4 gate for ``verified_one_R`` requiring finite fwd/rev barriers >= floor and clean ``<S^2>``."""
    bar_fwd = float(ver.barrier_fwd_kcal)
    bar_rev = float(ver.barrier_rev_kcal)
    s2 = float(ver.spin_contamination)
    floor = float(min_barrier_kcal)
    return bool(
        is_verified_one_r_result(ver)
        and ver.channel_key is not None
        and math.isfinite(bar_fwd)
        and bar_fwd >= floor
        and math.isfinite(bar_rev)
        and bar_rev >= floor
        and math.isfinite(s2)
        and s2 <= float(max_spin_contamination)
    )


def compute_v4_smooth_group_rewards(
    results: list[VerificationResult],
    *,
    known_channel_keys: set[str] | None = None,
    enable_diversity: bool = True,
    novelty_bonus: float = 0.15,
    min_barrier_kcal: float = 1.5,
    stationary_grad_rms_tol: float = 2.5e-3,
    max_spin_contamination: float = 0.25,
) -> np.ndarray:
    """Zero-leakage v4 smooth single-ended reward strictly capped ``<= 0.0`` for all non-``verified_one_R``.

    Valid ``verified_one_R`` candidates must have ``converged``, ``is_index1_saddle``, ``one_R``
    connectivity, a canonical ``channel_key``, finite ``barrier_fwd_kcal >= min_barrier_kcal`` and
    ``barrier_rev_kcal >= min_barrier_kcal`` (blocking sub-1.5 kcal/mol bridging-H artifacts), and
    finite ``spin_contamination <= max_spin_contamination``. Their positive reward is modulated by
    ``(0.5 + 0.5 * exp(-g_rms / 0.005))``, scaled by ``1/sqrt(rank)`` duplicate decay within each
    channel, and granted ``+0.25`` when ``grad_rms <= stationary_grad_rms_tol``.
    """
    n = len(results)
    rewards = np.zeros(n, dtype=np.float64)
    valid_flags = [
        is_valid_v4_one_r_result(
            r, min_barrier_kcal=min_barrier_kcal, max_spin_contamination=max_spin_contamination
        )
        for r in results
    ]
    by_chan: dict[str, list[int]] = {}
    for i, r in enumerate(results):
        if r.status == "budget_exhausted":
            rewards[i] = 0.0
            continue
        if r.status in ("clash", "scf_fail"):
            rewards[i] = -1.0
            continue
        s2 = float(r.spin_contamination)
        s2_ok = math.isfinite(s2) and (s2 <= float(max_spin_contamination))
        if not s2_ok:
            rewards[i] = -0.75
            continue
        if valid_flags[i]:
            assert r.channel_key is not None
            by_chan.setdefault(r.channel_key, []).append(i)
            continue
        g_rms = float(r.grad_rms_eh_bohr)
        if r.status in ("index1_no_R", "index1_both_R"):
            g_term = math.exp(-max(g_rms, 0.0) / 0.02) if math.isfinite(g_rms) else 0.0
            rewards[i] = -0.35 + 0.15 * g_term  # strictly in [-0.35, -0.20] <= 0.0
        elif r.status == "non_index1":
            g_term = math.exp(-max(g_rms, 0.0) / 0.03) if math.isfinite(g_rms) else 0.0
            rewards[i] = -0.65 + 0.20 * g_term  # strictly in [-0.65, -0.45] <= 0.0
        elif r.status == "verified_one_R":
            # Low-barrier artifact (< min_barrier_kcal) or failed convergence/channel gate -> capped <= 0.0.
            rewards[i] = -0.35
        else:
            rewards[i] = -0.75

    known = known_channel_keys or set()
    for c_key, idxs in by_chan.items():
        def _sort_key(idx: int) -> float:
            vr = results[idx]
            bf = max(float(vr.barrier_fwd_kcal), 0.0)
            gr = float(vr.grad_rms_eh_bohr)
            gm = (0.5 + 0.5 * math.exp(-max(gr, 0.0) / 0.005)) if math.isfinite(gr) else 0.5
            st_b = 0.25 if (math.isfinite(gr) and gr <= float(stationary_grad_rms_tol)) else 0.0
            return -((1.0 + 0.5 * math.exp(-bf / 30.0)) * gm + st_b)

        for rank_0, idx in enumerate(sorted(idxs, key=_sort_key)):
            vr = results[idx]
            bf = max(float(vr.barrier_fwd_kcal), 0.0)
            gr = float(vr.grad_rms_eh_bohr)
            g_mod = (0.5 + 0.5 * math.exp(-max(gr, 0.0) / 0.005)) if math.isfinite(gr) else 0.5
            stat_ok = math.isfinite(gr) and (gr <= float(stationary_grad_rms_tol))
            nov = float(novelty_bonus) if (enable_diversity and rank_0 == 0 and c_key not in known) else 0.0
            mult = (1.0 / math.sqrt(float(rank_0 + 1))) if enable_diversity else 1.0
            rewards[idx] = ((1.0 + 0.5 * math.exp(-bf / 30.0) + nov) * mult) * g_mod + (0.25 if stat_ok else 0.0)

    for i, r in enumerate(results):
        if (not math.isfinite(float(rewards[i]))) or ((not valid_flags[i]) and rewards[i] > 0.0):
            raise AssertionError(
                f"Invariant violation (v4_smooth): reward={rewards[i]} for non-verified status={r.status!r}"
            )
    return rewards


def compute_grpo_group_advantages(
    results: list[VerificationResult],
    *,
    known_channel_keys: set[str] | None = None,
    reward_cfg: RewardConfig | None = None,
    enable_diversity: bool = True,
    clip_value: float = 3.0,
    clamp_mixed_non_one_r_nonpos: bool = False,
    adv_eps: float = 1.0e-8,
    std_tol: float = 1.0e-6,
    reward_mode: str = "v3",
    min_barrier_kcal: float = 1.5,
    stationary_grad_rms_tol: float = 2.5e-3,
    max_spin_contamination: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Shape single-ended group rewards and compute strict all-fail zero-advantage GRPO advantages."""
    active = np.array([r.status != "budget_exhausted" for r in results], dtype=bool)
    if reward_mode == "v4_smooth":
        nov = float(reward_cfg.novelty_bonus) if reward_cfg is not None else 0.15
        sh = compute_v4_smooth_group_rewards(
            results,
            known_channel_keys=known_channel_keys,
            enable_diversity=enable_diversity,
            novelty_bonus=nov,
            min_barrier_kcal=min_barrier_kcal,
            stationary_grad_rms_tol=stationary_grad_rms_tol,
            max_spin_contamination=max_spin_contamination,
        )
        is_valid = np.array(
            [
                is_valid_v4_one_r_result(
                    r, min_barrier_kcal=min_barrier_kcal, max_spin_contamination=max_spin_contamination
                )
                for r in results
            ],
            dtype=bool,
        )
    elif reward_mode == "v3":
        sh = shape_single_ended_group_rewards(
            results,
            known_channel_keys=known_channel_keys,
            reward_cfg=reward_cfg,
            enable_diversity=enable_diversity,
        ).astype(np.float64, copy=True)
        is_valid = np.array([is_verified_one_r_result(r) for r in results], dtype=bool)
        for i, r in enumerate(results):
            s2_ok = math.isfinite(float(r.spin_contamination))
            sh[i] = _cap_terminal_reward(
                float(sh[i]),
                status=r.status,
                converged=r.converged,
                is_index1_saddle=r.is_index1_saddle,
                irc_label=r.irc_label,
                irc_connected=r.irc_connected,
                s2_valid=s2_ok,
            )
    else:
        raise ValueError(f"Invalid reward_mode={reward_mode!r}; expected 'v3' or 'v4_smooth'")
    adv, stats = compute_masked_group_advantages(
        sh,
        is_valid,
        active_mask=active,
        clip_value=clip_value,
        clamp_mixed_non_one_r_nonpos=clamp_mixed_non_one_r_nonpos,
        adv_eps=adv_eps,
        std_tol=std_tol,
    )
    return adv, sh, stats


def is_valid_event_result(ver: VerificationResult) -> bool:
    """Strict gate for an event-level ``verified_one_R`` discovery (requires channel key & finite E_a)."""
    return bool(
        is_verified_one_r_result(ver)
        and ver.channel_key is not None
        and math.isfinite(float(ver.barrier_fwd_kcal))
    )


def compute_event_level_group_rewards(
    results: list[VerificationResult],
    search_costs: list[int] | np.ndarray,
    *,
    known_channel_keys: set[str] | None = None,
    enable_diversity: bool = True,
    w_barrier: float = 0.50,
    barrier_temp_kcal: float = 25.0,
    w_cost: float = 0.35,
    cost_scale_evals: float = 80.0,
    w_novelty: float = 0.40,
    duplicate_decay_base: float = 0.50,
) -> np.ndarray:
    """Event-level reward for ``pi_phi(ΔB | R)`` driven by novelty, low barrier, and search cost.

    Non-``verified_one_R`` outcomes (and invalid spin states) remain strictly capped ``<= 0.0``.
    """
    n = len(results)
    if len(search_costs) != n:
        raise ValueError(f"search_costs length {len(search_costs)} != results length {n}")
    rewards = np.zeros(n, dtype=np.float64)
    by_chan: dict[str, list[int]] = {}
    for i, (r, cost) in enumerate(zip(results, search_costs, strict=True)):
        if r.status == "budget_exhausted":
            rewards[i] = 0.0
            continue
        if is_valid_event_result(r):
            assert r.channel_key is not None
            ea = max(float(r.barrier_fwd_kcal), 0.0)
            r_bar = float(w_barrier) * math.exp(-ea / max(float(barrier_temp_kcal), 1.0e-3))
            r_cost = float(w_cost) / (1.0 + max(float(cost), 0.0) / max(float(cost_scale_evals), 1.0))
            rewards[i] = 1.0 + r_bar + r_cost
            by_chan.setdefault(r.channel_key, []).append(i)
        else:
            # Explicitly cap <= 0.0 (never positive even if status=='verified_one_R' with missing channel/NaN barrier).
            r_val = float(r.reward)
            rewards[i] = float(min(0.0, r_val)) if math.isfinite(r_val) else -0.8

    if enable_diversity:
        known = known_channel_keys or set()
        for c_key, idxs in by_chan.items():
            idxs_sorted = sorted(idxs, key=lambda idx: -rewards[idx])
            for rank_0, idx in enumerate(idxs_sorted):
                mult = 1.0 / math.sqrt(float(rank_0 + 1))
                rewards[idx] += (mult - 1.0) * float(duplicate_decay_base)
                if rank_0 == 0 and c_key not in known:
                    rewards[idx] += float(w_novelty)
    return rewards


# ---------------------------------------------------------------------------
# Physics-search structured elite buffer (#10 item 4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EliteAdmissionConfig:
    """Strict stationary-convergence admission gate for :class:`PhysicsSearchEliteBuffer`."""

    multi_channel: bool = True
    require_stationary_grad: bool = True
    max_grad_rms_eh_bohr: float | None = 2.5e-3
    max_grad_max_eh_bohr: float | None = 5.0e-3
    min_barrier_kcal: float = -2.0
    min_barrier_rev_kcal: float | None = None
    max_barrier_kcal: float = 150.0
    max_spin_contamination: float | None = 0.25
    require_mode_vec: bool = False


@dataclass
class EliteEntry:
    """Structured physics-search tuple ``(x‡, [v-], ΔB, E_a, G_P, C_search)`` plus provenance."""

    reactant_id: str
    channel_key: str
    channel_display: str
    dataset: str
    source: str                           # "gad" | "raw" | "prfo" | "offline"
    atomic_numbers: np.ndarray            # (N,) int32
    r_coords_ang: np.ndarray              # (N, 3) float64
    b_r: np.ndarray                       # (N, N) float32
    charge: float
    uhf: int
    formula: str
    reactant_graph_key: str
    parent_group: str
    r_elec_cond: np.ndarray | None
    r_energy_eh: float | None
    ts_coords_ang: np.ndarray             # x‡ (N, 3) float64, Kabsch-aligned to r_coords_ang
    mode_vec: np.ndarray | None           # [v-] (N, 3) float64, canonical mass-weighted unit, rotated to ts_coords_ang
    mode_space: str                       # MODE_CANONICAL_METRIC ("mass_weighted")
    delta_b: np.ndarray | None            # ΔB = b_p - b_r (N, N) float32
    b_p: np.ndarray | None                # b_p_irc (N, N) float32
    barrier_fwd_kcal: float               # E_a (kcal/mol)
    barrier_rev_kcal: float               # kcal/mol (nan if unavailable)
    product_graph_key: str                # G_P canonical graph key
    product_graph_display: str            # G_P canonical display string
    search_cost_evals: int                # C_search (oracle E/F calls spent discovering/verifying)
    energy_eh: float
    grad_rms_eh_bohr: float
    grad_max_eh_bohr: float
    nu1_cm1: float
    nu2_cm1: float
    n_imag: int
    spin_contamination: float
    reward: float
    quality: float
    converged: bool = True
    is_index1_saddle: bool = True
    irc_label: str = "one_R"
    discovered_at_oracle_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_reaction_record(self, *, include_mode: bool = True) -> ReactionRecord:
        """Convert to a product-coordinate-free :class:`ReactionRecord` for CFM / ``L_mode`` distillation."""
        meta = dict(self.metadata)
        meta.update(
            {
                "channel_key": self.channel_key,
                "grad_rms": float(self.grad_rms_eh_bohr),
                "product_graph_key": self.product_graph_key,
                "search_cost_evals": int(self.search_cost_evals),
                "source": self.source,
            }
        )
        if include_mode and self.mode_vec is not None:
            meta["mode_vec"] = self.mode_vec.copy()
            meta["mode_space"] = self.mode_space
        else:
            meta.pop("mode_vec", None)
        return ReactionRecord(
            reaction_id=f"{self.reactant_id}__{self.channel_key[:8]}",
            dataset=self.dataset,
            atomic_numbers=self.atomic_numbers.copy(),
            r_coords_ang=self.r_coords_ang.copy(),
            p_coords_ang=None,  # strictly product-coordinate-free
            ts_coords_ang=self.ts_coords_ang.copy(),
            b_r=self.b_r.copy(),
            b_p=self.b_p.copy() if self.b_p is not None else None,
            charge=float(self.charge),
            uhf=int(self.uhf),
            formula=self.formula,
            reactant_graph_key=self.reactant_graph_key,
            parent_group=self.parent_group,
            r_elec_cond=self.r_elec_cond.copy() if self.r_elec_cond is not None else None,
            p_elec_cond=None,
            r_energy_eh=self.r_energy_eh,
            metadata=meta,
        )


def _json_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


class PhysicsSearchEliteBuffer:
    """Persistent, strictly gated multi-channel elite buffer storing ``(x‡, [v-], ΔB, E_a, G_P, C_search)``.

    Note: replacing an existing ``(reactant_id, slot)`` entry with a higher-quality saddle updates
    ``discovered_at_oracle_calls`` to the replacement call count. For exact point-in-time
    ``15k/30k/45k`` buffer prefixes, use the milestone ``.npz`` snapshots written during training
    rather than filtering a later 45k buffer via ``max_oracle_calls_cutoff``.
    """

    def __init__(self, config: EliteAdmissionConfig | None = None) -> None:
        self.cfg = config or EliteAdmissionConfig()
        self.store: dict[tuple[str, str], EliteEntry] = {}
        self.rejected_counts: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.store)

    def _reject(self, reason: str) -> tuple[bool, str]:
        self.rejected_counts[reason] = self.rejected_counts.get(reason, 0) + 1
        return False, reason

    def admit(
        self,
        rec: ReactionRecord,
        ts_coords_ang: np.ndarray,
        ver: VerificationResult,
        *,
        source: str = "gad",
        search_cost_evals: int | None = None,
        discovered_at_oracle_calls: int = 0,
        mode_vec_mw: np.ndarray | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Validate stationary-convergence gate and insert/replace entry at ``(reactant_id, slot)``."""
        cfg = self.cfg
        if not bool(ver.converged):
            return self._reject("not_converged")
        if not (bool(ver.converged) and bool(ver.is_index1_saddle)):
            return self._reject("not_index1")
        if (
            ver.status != "verified_one_R"
            or ver.irc_label != "one_R"
            or (not bool(ver.irc_connected))
            or ver.channel_key is None
        ):
            return self._reject("not_one_r")

        ts_arr = np.asarray(ts_coords_ang, dtype=np.float64).reshape(rec.n_atoms, 3)
        if not np.all(np.isfinite(ts_arr)):
            return self._reject("non_finite_coords")
        if not (math.isfinite(float(ver.grad_rms_eh_bohr)) and math.isfinite(float(ver.grad_max_eh_bohr))):
            return self._reject("non_finite_grad")
        if cfg.require_stationary_grad:
            if cfg.max_grad_rms_eh_bohr is not None and float(ver.grad_rms_eh_bohr) > float(cfg.max_grad_rms_eh_bohr):
                return self._reject("high_grad_rms")
            if cfg.max_grad_max_eh_bohr is not None and float(ver.grad_max_eh_bohr) > float(cfg.max_grad_max_eh_bohr):
                return self._reject("high_grad_max")
        if not math.isfinite(float(ver.barrier_fwd_kcal)):
            return self._reject("non_finite_barrier")
        if float(ver.barrier_fwd_kcal) < float(cfg.min_barrier_kcal) or float(ver.barrier_fwd_kcal) > float(cfg.max_barrier_kcal):
            return self._reject("barrier_out_of_range")
        if cfg.min_barrier_rev_kcal is not None:
            if not math.isfinite(float(ver.barrier_rev_kcal)):
                return self._reject("non_finite_barrier_rev")
            if float(ver.barrier_rev_kcal) < float(cfg.min_barrier_rev_kcal):
                return self._reject("barrier_rev_below_min")
        if not math.isfinite(float(ver.spin_contamination)):
            return self._reject("invalid_spin_state")
        if cfg.max_spin_contamination is not None and float(ver.spin_contamination) > float(cfg.max_spin_contamination):
            return self._reject("high_spin_contamination")
        if not math.isfinite(float(ver.reward)):
            return self._reject("non_finite_reward")

        raw_mode = (
            np.asarray(mode_vec_mw, dtype=np.float64).reshape(rec.n_atoms, 3)
            if mode_vec_mw is not None
            else _extract_canonical_mode_mw(ver, rec.atomic_numbers, ts_arr)
        )
        if raw_mode is not None and (
            (not np.all(np.isfinite(raw_mode))) or float(np.linalg.norm(raw_mode)) <= 1.0e-12
        ):
            raw_mode = None
        if cfg.require_mode_vec and raw_mode is None:
            return self._reject("missing_mode_vec")

        rec.ensure_reactant_metadata()
        assert rec.b_r is not None

        # Kabsch-align x‡ onto r_coords_ang and rotate canonical [v-] by the exact same proper R (no translation).
        ts_aligned, rot = _kabsch_align_with_rotation(ts_arr, rec.r_coords_ang)
        mode_aligned: np.ndarray | None = None
        if raw_mode is not None:
            masses = atomic_masses_au(rec.atomic_numbers)
            proj_mode = _project_mode_mw(
                raw_mode @ rot.T, ts_aligned, masses, normalize=True, canonicalize_sign=False
            )
            if np.all(np.isfinite(proj_mode)) and float(np.linalg.norm(proj_mode)) > 1.0e-12:
                mode_aligned = proj_mode
        if cfg.require_mode_vec and mode_aligned is None:
            return self._reject("degenerate_mode_vec")

        slot = ver.channel_key if cfg.multi_channel else "__single__"
        key = (rec.reaction_id, slot)
        quality = -float(ver.grad_rms_eh_bohr) + 0.05 * float(ver.reward)
        if not math.isfinite(quality):
            return self._reject("non_finite_quality")
        prev = self.store.get(key)
        if prev is not None and prev.quality >= quality:
            return self._reject("not_better_than_existing")

        b_r_arr = np.asarray(rec.b_r, dtype=np.float32).copy()
        b_p_arr = np.asarray(ver.b_p_irc, dtype=np.float32).copy() if ver.b_p_irc is not None else None
        if (not np.all(np.isfinite(b_r_arr))) or (b_p_arr is not None and not np.all(np.isfinite(b_p_arr))):
            return self._reject("non_finite_be")
        delta_b_arr = (b_p_arr - b_r_arr).astype(np.float32) if b_p_arr is not None else None

        if ver.x_p_irc_ang is not None and np.all(np.isfinite(ver.x_p_irc_ang)):
            adj_p = covalent_adjacency(rec.atomic_numbers, ver.x_p_irc_ang)
            gp_key, gp_disp = canonical_graph_key(
                rec.atomic_numbers, adj_p, charge=rec.charge, uhf=rec.uhf
            )
        elif b_p_arr is not None:
            adj_p = (b_p_arr > 0.5).copy()
            np.fill_diagonal(adj_p, False)
            gp_key, gp_disp = canonical_graph_key(
                rec.atomic_numbers, adj_p, charge=rec.charge, uhf=rec.uhf
            )
        else:
            gp_key = ver.channel_key
            gp_disp = (ver.channel_display or "").split(" [")[0]

        entry = EliteEntry(
            reactant_id=rec.reaction_id,
            channel_key=ver.channel_key,
            channel_display=ver.channel_display or ver.channel_key,
            dataset=rec.dataset,
            source=str(source),
            atomic_numbers=np.asarray(rec.atomic_numbers, dtype=np.int32).copy(),
            r_coords_ang=np.asarray(rec.r_coords_ang, dtype=np.float64).copy(),
            b_r=b_r_arr,
            charge=float(rec.charge),
            uhf=int(rec.uhf),
            formula=rec.formula,
            reactant_graph_key=rec.reactant_graph_key,
            parent_group=rec.parent_group,
            r_elec_cond=np.asarray(rec.r_elec_cond, dtype=np.float32).copy() if rec.r_elec_cond is not None else None,
            r_energy_eh=float(rec.r_energy_eh) if (rec.r_energy_eh is not None and math.isfinite(float(rec.r_energy_eh))) else None,
            ts_coords_ang=ts_aligned,
            mode_vec=mode_aligned,
            mode_space=MODE_CANONICAL_METRIC,
            delta_b=delta_b_arr,
            b_p=b_p_arr,
            barrier_fwd_kcal=float(ver.barrier_fwd_kcal),
            barrier_rev_kcal=float(ver.barrier_rev_kcal),
            product_graph_key=gp_key,
            product_graph_display=gp_disp,
            search_cost_evals=int(ver.n_oracle_evals if search_cost_evals is None else search_cost_evals),
            energy_eh=float(ver.energy_eh),
            grad_rms_eh_bohr=float(ver.grad_rms_eh_bohr),
            grad_max_eh_bohr=float(ver.grad_max_eh_bohr),
            nu1_cm1=float(ver.nu1_cm1),
            nu2_cm1=float(ver.nu2_cm1),
            n_imag=int(ver.n_imag),
            spin_contamination=float(ver.spin_contamination),
            reward=float(ver.reward),
            quality=quality,
            converged=True,
            is_index1_saddle=True,
            irc_label="one_R",
            discovered_at_oracle_calls=int(discovered_at_oracle_calls),
            metadata=dict(extra_metadata or {}),
        )
        self.store[key] = entry
        return True, "admitted"

    def entries(
        self,
        *,
        require_mode: bool = False,
        max_oracle_calls_cutoff: int | None = None,
    ) -> list[EliteEntry]:
        out: list[EliteEntry] = []
        for entry in self.store.values():
            if require_mode and entry.mode_vec is None:
                continue
            if max_oracle_calls_cutoff is not None and entry.discovered_at_oracle_calls > int(max_oracle_calls_cutoff):
                continue
            out.append(entry)
        return out

    def sampling_weights(
        self,
        pool: list[EliteEntry],
        *,
        barrier_temp_kcal: float | None = 15.0,
        channel_balanced: bool = True,
        per_reactant_boltzmann: bool = False,
    ) -> np.ndarray:
        """Compute normalized channel-balanced + low-barrier Boltzmann sampling probabilities."""
        n = len(pool)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        w = np.ones(n, dtype=np.float64)
        if channel_balanced:
            counts: dict[str, int] = {}
            for e in pool:
                counts[e.channel_key] = counts.get(e.channel_key, 0) + 1
            for i, e in enumerate(pool):
                w[i] /= float(counts[e.channel_key])
        if barrier_temp_kcal is not None and math.isfinite(float(barrier_temp_kcal)) and float(barrier_temp_kcal) > 0.0:
            eas = np.array([e.barrier_fwd_kcal for e in pool], dtype=np.float64)
            finite = np.isfinite(eas)
            if np.any(finite):
                temp = max(float(barrier_temp_kcal), 1.0e-3)
                if per_reactant_boltzmann:
                    shift = np.zeros(n, dtype=np.float64)
                    by_rxn: dict[str, list[int]] = {}
                    for i, e in enumerate(pool):
                        by_rxn.setdefault(e.reactant_id, []).append(i)
                    for idxs in by_rxn.values():
                        r_eas = eas[idxs]
                        r_fin = np.isfinite(r_eas)
                        if np.any(r_fin):
                            r_min = float(np.min(r_eas[r_fin]))
                            r_max = float(np.max(r_eas[r_fin]))
                            for idx_i in idxs:
                                val = float(eas[idx_i]) if finite[idx_i] else r_max
                                shift[idx_i] = val - r_min
                else:
                    fill = float(np.max(eas[finite]))
                    eas = np.where(finite, eas, fill)
                    shift = eas - float(np.min(eas))
                w *= np.exp(-np.clip(shift / temp, 0.0, 60.0))
        total = float(np.sum(w))
        if total <= 0.0 or not math.isfinite(total):
            return np.full(n, 1.0 / float(n), dtype=np.float64)
        return w / total

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        barrier_temp_kcal: float | None = 15.0,
        channel_balanced: bool = True,
        per_reactant_boltzmann: bool = False,
        require_mode: bool = False,
        max_oracle_calls_cutoff: int | None = None,
        replace: bool = False,
    ) -> list[EliteEntry]:
        pool = self.entries(require_mode=require_mode, max_oracle_calls_cutoff=max_oracle_calls_cutoff)
        if not pool:
            return []
        probs = self.sampling_weights(
            pool,
            barrier_temp_kcal=barrier_temp_kcal,
            channel_balanced=channel_balanced,
            per_reactant_boltzmann=per_reactant_boltzmann,
        )
        k = int(batch_size) if replace else min(int(batch_size), len(pool))
        idxs = rng.choice(len(pool), size=k, replace=replace, p=probs)
        return [pool[int(i)] for i in idxs]

    def channel_entropy(self, *, max_oracle_calls_cutoff: int | None = None) -> float:
        """Shannon entropy (nats) over ``channel_key`` counts in the buffer."""
        pool = self.entries(max_oracle_calls_cutoff=max_oracle_calls_cutoff)
        if not pool:
            return 0.0
        counts: dict[str, int] = {}
        for e in pool:
            counts[e.channel_key] = counts.get(e.channel_key, 0) + 1
        tot = float(len(pool))
        return float(-sum((c / tot) * math.log(c / tot) for c in counts.values() if c > 0))

    def unique_reactants(self) -> int:
        return len({e.reactant_id for e in self.store.values()})

    def unique_channels(self) -> int:
        return len({e.channel_key for e in self.store.values()})

    def summary(self) -> dict[str, Any]:
        return {
            "size": len(self.store),
            "unique_reactants": self.unique_reactants(),
            "unique_channels": self.unique_channels(),
            "channel_entropy": self.channel_entropy(),
            "n_with_mode_vec": sum(1 for e in self.store.values() if e.mode_vec is not None),
            "rejected_counts": dict(self.rejected_counts),
        }

    def save(self, path: str | Path) -> Path:
        """Serialize buffer to a pickle-free compressed ``.npz`` archive with embedded JSON metadata."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        items = sorted(self.store.items(), key=lambda kv: kv[0])
        n = len(items)
        atom_off = np.zeros(n + 1, dtype=np.int64)
        pair_off = np.zeros(n + 1, dtype=np.int64)
        for i, (_k, e) in enumerate(items):
            na = int(len(e.atomic_numbers))
            atom_off[i + 1] = atom_off[i] + na
            pair_off[i + 1] = pair_off[i] + na * na

        tot_a = int(atom_off[-1])
        tot_p = int(pair_off[-1])
        z_all = np.zeros(tot_a, dtype=np.int32)
        r_all = np.zeros((tot_a, 3), dtype=np.float64)
        ts_all = np.zeros((tot_a, 3), dtype=np.float64)
        mode_all = np.zeros((tot_a, 3), dtype=np.float64)
        has_mode = np.zeros(n, dtype=bool)
        r_elec_all = np.zeros((tot_a, 4), dtype=np.float32)
        has_r_elec = np.zeros(n, dtype=bool)
        b_r_all = np.zeros(tot_p, dtype=np.float32)
        b_p_all = np.zeros(tot_p, dtype=np.float32)
        has_b_p = np.zeros(n, dtype=bool)
        db_all = np.zeros(tot_p, dtype=np.float32)
        has_db = np.zeros(n, dtype=bool)
        entries_meta: list[dict[str, Any]] = []

        for i, ((rid, slot), e) in enumerate(items):
            a0, a1 = int(atom_off[i]), int(atom_off[i + 1])
            p0, p1 = int(pair_off[i]), int(pair_off[i + 1])
            z_all[a0:a1] = e.atomic_numbers
            r_all[a0:a1] = e.r_coords_ang
            ts_all[a0:a1] = e.ts_coords_ang
            if e.mode_vec is not None:
                mode_all[a0:a1] = e.mode_vec
                has_mode[i] = True
            if e.r_elec_cond is not None:
                r_elec_all[a0:a1] = e.r_elec_cond
                has_r_elec[i] = True
            b_r_all[p0:p1] = e.b_r.reshape(-1)
            if e.b_p is not None:
                b_p_all[p0:p1] = e.b_p.reshape(-1)
                has_b_p[i] = True
            if e.delta_b is not None:
                db_all[p0:p1] = e.delta_b.reshape(-1)
                has_db[i] = True
            entries_meta.append(
                {
                    "slot": slot,
                    "reactant_id": rid,
                    "channel_key": e.channel_key,
                    "channel_display": e.channel_display,
                    "dataset": e.dataset,
                    "source": e.source,
                    "charge": float(e.charge),
                    "uhf": int(e.uhf),
                    "formula": e.formula,
                    "reactant_graph_key": e.reactant_graph_key,
                    "parent_group": e.parent_group,
                    "r_energy_eh": _json_float(e.r_energy_eh),
                    "mode_space": e.mode_space,
                    "barrier_fwd_kcal": _json_float(e.barrier_fwd_kcal),
                    "barrier_rev_kcal": _json_float(e.barrier_rev_kcal),
                    "product_graph_key": e.product_graph_key,
                    "product_graph_display": e.product_graph_display,
                    "search_cost_evals": int(e.search_cost_evals),
                    "energy_eh": _json_float(e.energy_eh),
                    "grad_rms_eh_bohr": _json_float(e.grad_rms_eh_bohr),
                    "grad_max_eh_bohr": _json_float(e.grad_max_eh_bohr),
                    "nu1_cm1": _json_float(e.nu1_cm1),
                    "nu2_cm1": _json_float(e.nu2_cm1),
                    "n_imag": int(e.n_imag),
                    "spin_contamination": _json_float(e.spin_contamination),
                    "reward": _json_float(e.reward),
                    "quality": _json_float(e.quality),
                    "converged": bool(e.converged),
                    "is_index1_saddle": bool(e.is_index1_saddle),
                    "irc_label": e.irc_label,
                    "discovered_at_oracle_calls": int(e.discovered_at_oracle_calls),
                    "metadata": e.metadata,
                }
            )

        payload_meta = {
            "schema": ELITE_BUFFER_SCHEMA,
            "config": asdict(self.cfg),
            "rejected_counts": dict(self.rejected_counts),
            "entries": entries_meta,
        }
        meta_bytes = np.frombuffer(json.dumps(payload_meta).encode("utf-8"), dtype=np.uint8)
        with out.open("wb") as fh:
            np.savez_compressed(
                fh,
                meta_json=meta_bytes,
                atom_off=atom_off,
                pair_off=pair_off,
                atomic_numbers=z_all,
                r_coords_ang=r_all,
                ts_coords_ang=ts_all,
                mode_vec=mode_all,
                has_mode=has_mode,
                r_elec_cond=r_elec_all,
                has_r_elec=has_r_elec,
                b_r=b_r_all,
                b_p=b_p_all,
                has_b_p=has_b_p,
                delta_b=db_all,
                has_delta_b=has_db,
            )
        return out

    @classmethod
    def load(cls, path: str | Path) -> PhysicsSearchEliteBuffer:
        """Load a serialized :class:`PhysicsSearchEliteBuffer` (strictly ``allow_pickle=False``)."""
        raw = Path(path).read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["meta_json"].tobytes()).decode("utf-8"))
            if meta.get("schema") != ELITE_BUFFER_SCHEMA:
                raise ValueError(f"Unsupported elite buffer schema: {meta.get('schema')!r}")
            cfg_dict = meta.get("config", {})
            cfg = EliteAdmissionConfig(
                **{k: v for k, v in cfg_dict.items() if k in EliteAdmissionConfig.__dataclass_fields__}
            )
            buf = cls(cfg)
            buf.rejected_counts = {str(k): int(v) for k, v in meta.get("rejected_counts", {}).items()}
            atom_off = npz["atom_off"]
            pair_off = npz["pair_off"]
            z_all = npz["atomic_numbers"]
            r_all = npz["r_coords_ang"]
            ts_all = npz["ts_coords_ang"]
            mode_all = npz["mode_vec"]
            has_mode = npz["has_mode"]
            r_elec_all = npz["r_elec_cond"]
            has_r_elec = npz["has_r_elec"]
            b_r_all = npz["b_r"]
            b_p_all = npz["b_p"]
            has_b_p = npz["has_b_p"]
            db_all = npz["delta_b"]
            has_db = npz["has_delta_b"]

            def _f(v: float | None) -> float:
                return float("nan") if v is None else float(v)

            for i, em in enumerate(meta["entries"]):
                a0, a1 = int(atom_off[i]), int(atom_off[i + 1])
                p0, p1 = int(pair_off[i]), int(pair_off[i + 1])
                na = a1 - a0
                entry = EliteEntry(
                    reactant_id=str(em["reactant_id"]),
                    channel_key=str(em["channel_key"]),
                    channel_display=str(em["channel_display"]),
                    dataset=str(em["dataset"]),
                    source=str(em["source"]),
                    atomic_numbers=z_all[a0:a1].copy(),
                    r_coords_ang=r_all[a0:a1].copy(),
                    b_r=b_r_all[p0:p1].reshape(na, na).copy(),
                    charge=float(em["charge"]),
                    uhf=int(em["uhf"]),
                    formula=str(em["formula"]),
                    reactant_graph_key=str(em["reactant_graph_key"]),
                    parent_group=str(em["parent_group"]),
                    r_elec_cond=r_elec_all[a0:a1].copy() if bool(has_r_elec[i]) else None,
                    r_energy_eh=None if em.get("r_energy_eh") is None else float(em["r_energy_eh"]),
                    ts_coords_ang=ts_all[a0:a1].copy(),
                    mode_vec=mode_all[a0:a1].copy() if bool(has_mode[i]) else None,
                    mode_space=str(em.get("mode_space", MODE_CANONICAL_METRIC)),
                    delta_b=db_all[p0:p1].reshape(na, na).copy() if bool(has_db[i]) else None,
                    b_p=b_p_all[p0:p1].reshape(na, na).copy() if bool(has_b_p[i]) else None,
                    barrier_fwd_kcal=_f(em.get("barrier_fwd_kcal")),
                    barrier_rev_kcal=_f(em.get("barrier_rev_kcal")),
                    product_graph_key=str(em["product_graph_key"]),
                    product_graph_display=str(em["product_graph_display"]),
                    search_cost_evals=int(em["search_cost_evals"]),
                    energy_eh=_f(em.get("energy_eh")),
                    grad_rms_eh_bohr=_f(em.get("grad_rms_eh_bohr")),
                    grad_max_eh_bohr=_f(em.get("grad_max_eh_bohr")),
                    nu1_cm1=_f(em.get("nu1_cm1")),
                    nu2_cm1=_f(em.get("nu2_cm1")),
                    n_imag=int(em["n_imag"]),
                    spin_contamination=_f(em.get("spin_contamination")),
                    reward=_f(em.get("reward")),
                    quality=_f(em.get("quality")),
                    converged=bool(em.get("converged", True)),
                    is_index1_saddle=bool(em.get("is_index1_saddle", True)),
                    irc_label=str(em.get("irc_label", "one_R")),
                    discovered_at_oracle_calls=int(em.get("discovered_at_oracle_calls", 0)),
                    metadata=dict(em.get("metadata", {})),
                )
                buf.store[(entry.reactant_id, str(em["slot"]))] = entry
        return buf


def _strip_record_for_single_ended(rec: ReactionRecord) -> ReactionRecord:
    """Hard single-ended firewall stripping target fields and any leaked target metadata keys."""
    clean = rec.strip_targets_for_single_ended()
    clean_meta = {k: v for k, v in clean.metadata.items() if k not in _FORBIDDEN_SINGLE_ENDED_META_KEYS}
    return replace(clean, metadata=clean_meta)


class SingleEndedRLVRTrainer:
    """End-to-end trainer for closed-shell SFT, single-ended Flow-GRPO + BE-GAD, and v3 A–F arms."""

    def __init__(
        self,
        model: ConservedSaddleFlow,
        config: TrainConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self.cfg = config or TrainConfig()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device)
        validate_arm_invariants(self.cfg, self.model.config)
        admission_cfg = EliteAdmissionConfig(
            multi_channel=bool(self.cfg.multi_channel_elites),
            require_stationary_grad=bool(self.cfg.elite_require_stationary_grad),
            max_grad_rms_eh_bohr=self.cfg.elite_max_grad_rms_eh_bohr,
            max_grad_max_eh_bohr=self.cfg.elite_max_grad_max_eh_bohr,
            min_barrier_kcal=float(self.cfg.elite_min_barrier_kcal),
            min_barrier_rev_kcal=(
                float(self.cfg.min_barrier_v4_kcal) if self.cfg.reward_mode == "v4_smooth" else None
            ),
            max_barrier_kcal=float(self.cfg.elite_max_barrier_kcal),
            max_spin_contamination=self.cfg.elite_max_spin_contamination,
        )
        self.elite_buffer = PhysicsSearchEliteBuffer(admission_cfg)
        self.elite_archive: dict[tuple[str, str], tuple[float, ReactionRecord]] = {}
        self.known_channels_by_rxn: dict[str, set[str]] = {}
        self.total_oracle_calls: int = 0

    def train_sft(
        self,
        train_records: list[ReactionRecord],
        val_records: list[ReactionRecord] | None = None,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Supervised clean-target OT-CFM pretraining with EMA, prepacked GPU batching, and R<->P symmetrization."""
        cfg = self.cfg
        if not train_records:
            raise ValueError("train_records must be non-empty")
        for rec in train_records:
            rec.ensure_reactant_metadata()
        if val_records:
            for rec in val_records:
                rec.ensure_reactant_metadata()

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        mode = self.model.config.mode
        all_train: list[ReactionRecord] = list(train_records)
        if cfg.symmetrize_endpoints:
            for rec in train_records:
                if rec.p_coords_ang is not None and rec.ts_coords_ang is not None:
                    rr = symmetrize_record_rp(rec)
                    rr.ensure_reactant_metadata()
                    all_train.append(rr)

        # Pre-collate entire SFT dataset onto target device once for zero-overhead GPU slicing
        packed_train = collate_records(
            all_train, device=self.device, mode=mode, include_targets=True
        )
        packed_val = (
            collate_records(val_records, device=self.device, mode=mode, include_targets=True)
            if val_records
            else None
        )
        n_train = packed_train.batch_size

        torch.manual_seed(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.sft_lr,
            betas=(cfg.sft_beta1, 0.999),
            weight_decay=cfg.sft_weight_decay,
        )
        ema = EMAState(self.model, decay=cfg.sft_ema_decay)
        ema_start = min(500, cfg.sft_steps // 10)
        t_start = time.monotonic()
        history: list[dict[str, float]] = []
        best_val = float("inf")
        best_ema_shadow: dict[str, Tensor] | None = None

        for step in range(1, cfg.sft_steps + 1):
            if (time.monotonic() - t_start) > cfg.max_wall_sec:
                break
            if step <= cfg.sft_warmup_steps and cfg.sft_warmup_steps > 0:
                lr_scale = float(step) / float(cfg.sft_warmup_steps)
            else:
                denom = max(cfg.sft_steps - cfg.sft_warmup_steps, 1)
                prog = min(1.0, float(step - cfg.sft_warmup_steps) / float(denom))
                lr_scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.sft_lr * lr_scale

            idxs = torch.randint(0, n_train, (cfg.sft_batch_size,), device=self.device, generator=gen)
            batch = packed_train.index_select(idxs)

            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = self.model.cfm_loss(batch, generator=gen)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.sft_grad_clip)
            optimizer.step()
            if step <= ema_start:
                ema = EMAState(self.model, decay=cfg.sft_ema_decay)
            else:
                ema.update(self.model)

            if step % max(cfg.sft_eval_every, 1) == 0 or step == cfg.sft_steps:
                entry: dict[str, float] = {
                    "step": float(step),
                    "train_total": float(losses["total"].item()),
                    "train_geom": float(losses["geometry"].item()),
                    "train_dist": float(losses["distance"].item()),
                    "train_event": float(losses["event"].item()),
                    "wall_sec": float(time.monotonic() - t_start),
                }
                if packed_val is not None:
                    backup = ema.apply_to(self.model)
                    val_loss = self._eval_packed_cfm_loss(packed_val, batch_size=cfg.sft_batch_size)
                    self.model.load_state_dict(backup, strict=True)
                    entry["val_total"] = val_loss
                    if val_loss < best_val:
                        best_val = val_loss
                        best_ema_shadow = {k: v.detach().clone() for k, v in ema.shadow.items()}
                history.append(entry)
                print(
                    f"[SFT step {step:6d}/{cfg.sft_steps}] "
                    f"train={entry['train_total']:.4f} "
                    f"(g={entry['train_geom']:.4f} d={entry['train_dist']:.4f} e={entry['train_event']:.4f}) "
                    + (f"val={entry['val_total']:.4f} " if "val_total" in entry else "")
                    + f"wall={entry['wall_sec']:.1f}s",
                    flush=True,
                )

        if best_ema_shadow is not None:
            ema.shadow = best_ema_shadow
        ema.apply_to(self.model)

        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                ema_state=ema,
                metadata={
                    "stage": "sft",
                    "steps_completed": int(history[-1]["step"]) if history else 0,
                    "best_val_loss": best_val if math.isfinite(best_val) else None,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
        return {
            "steps_completed": int(history[-1]["step"]) if history else 0,
            "best_val_loss": best_val if math.isfinite(best_val) else None,
            "wall_sec": float(time.monotonic() - t_start),
            "history": history,
        }

    @torch.no_grad()
    def _eval_packed_cfm_loss(self, packed: Any, *, batch_size: int = 64) -> float:
        self.model.eval()
        gen = torch.Generator(device=self.device)
        gen.manual_seed(12345)
        n = packed.batch_size
        totals: list[float] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idxs = torch.arange(start, end, device=self.device)
            batch = packed.index_select(idxs)
            losses = self.model.cfm_loss(batch, generator=gen)
            totals.append(float(losses["total"].item()) * (end - start))
        return float(sum(totals) / max(n, 1))

    def _register_elite(
        self,
        rec: ReactionRecord,
        ts_coords_ang: np.ndarray,
        ver: VerificationResult,
        *,
        source: str = "gad",
        search_cost_evals: int | None = None,
        discovered_at_oracle_calls: int | None = None,
        mode_vec_mw: np.ndarray | None = None,
    ) -> bool:
        """Insert a verified stationary ``one_R`` saddle into the multi-channel elite buffer."""
        at_calls = self.total_oracle_calls if discovered_at_oracle_calls is None else int(discovered_at_oracle_calls)
        admitted, _reason = self.elite_buffer.admit(
            rec,
            ts_coords_ang,
            ver,
            source=source,
            search_cost_evals=search_cost_evals,
            discovered_at_oracle_calls=at_calls,
            mode_vec_mw=mode_vec_mw,
        )
        if not admitted:
            return False
        assert ver.channel_key is not None
        slot = ver.channel_key if self.cfg.multi_channel_elites else "__single__"
        key = (rec.reaction_id, slot)
        self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(ver.channel_key)
        entry = self.elite_buffer.store[key]
        self.elite_archive[key] = (entry.quality, entry.to_reaction_record(include_mode=True))
        return True

    def _collate_elite_entries(
        self, entries: list[EliteEntry], *, include_mode: bool, include_cond_delta_b: bool
    ) -> Any:
        recs = [e.to_reaction_record(include_mode=include_mode) for e in entries]
        cond_dbs: list[np.ndarray | None] | None = None
        if include_cond_delta_b:
            cond_dbs = [
                (e.delta_b if e.delta_b is not None else ((e.b_p - e.b_r) if e.b_p is not None else None))
                for e in entries
            ]
        return collate_records(
            recs,
            device=self.device,
            mode="single_ended",
            include_targets=True,
            cond_delta_bs=cond_dbs,
        )

    def _save_milestone_checkpoints(
        self,
        *,
        milestones: tuple[int, ...],
        saved_milestones: set[int],
        milestone_records: list[dict[str, Any]],
        checkpoint_path: str | Path | None,
        checkpoint_dir: str | Path | None,
        elite_buffer_path: str | Path | None,
        iteration: int,
        cumulative_status_counts: dict[str, int],
        t_start: float,
        all_fail_pos_adv_frac: float,
        force_final_milestone: bool = False,
    ) -> None:
        if not milestones:
            return
        if checkpoint_dir is not None:
            out_dir = Path(checkpoint_dir)
            stem = Path(checkpoint_path).stem if checkpoint_path is not None else f"arm_{self.cfg.arm_name or 'rlvr'}"
        elif checkpoint_path is not None:
            cp = Path(checkpoint_path)
            out_dir = cp.parent
            stem = cp.stem
        else:
            return

        for m in sorted({int(x) for x in milestones if int(x) >= 0}):
            if m in saved_milestones:
                continue
            reached = self.total_oracle_calls >= m
            final_cap_match = force_final_milestone and (m == int(self.cfg.max_oracle_calls))
            if not (reached or final_cap_match):
                continue
            m_path = out_dir / f"{stem}_calls{m}.pt"
            buf_snap_path: str | None = None
            buf_snap_sha: str | None = None
            if elite_buffer_path is not None and len(self.elite_buffer) > 0:
                bp = Path(elite_buffer_path)
                snap = bp.parent / f"{bp.stem}_calls{m}{bp.suffix or '.npz'}"
                self.elite_buffer.save(snap)
                buf_snap_path = str(snap)
                buf_snap_sha = file_sha256(snap)
            save_checkpoint(
                m_path,
                self.model,
                metadata={
                    "stage": "single_ended_rlvr_milestone",
                    "arm_name": self.cfg.arm_name,
                    "milestone_calls": int(m),
                    "actual_oracle_calls": int(self.total_oracle_calls),
                    "iteration": int(iteration),
                    "elite_archive_size": len(self.elite_archive),
                    "elite_buffer_size": len(self.elite_buffer),
                    "elite_channel_entropy": self.elite_buffer.channel_entropy(),
                    "all_fail_non_one_r_pos_adv_frac": float(all_fail_pos_adv_frac),
                    "cumulative_status_counts": dict(cumulative_status_counts),
                    "wall_sec": float(time.monotonic() - t_start),
                    "elite_buffer_snapshot": buf_snap_path,
                    "elite_buffer_snapshot_sha256": buf_snap_sha,
                    "train_config": self.cfg.to_dict(),
                },
            )
            sha = file_sha256(m_path)
            milestone_records.append(
                {
                    "milestone_calls": int(m),
                    "actual_oracle_calls": int(self.total_oracle_calls),
                    "iteration": int(iteration),
                    "path": str(m_path),
                    "sha256": sha,
                    "elite_buffer_snapshot": buf_snap_path,
                    "elite_buffer_snapshot_sha256": buf_snap_sha,
                }
            )
            saved_milestones.add(m)

    def _sample_reactant_batch(
        self,
        pool: list[ReactionRecord],
        buckets: dict[str, list[int]],
        k: int,
        rng: np.random.Generator,
    ) -> list[ReactionRecord]:
        if (not self.cfg.scale_balanced_sampling) or len(buckets) <= 1:
            idxs = rng.choice(len(pool), size=min(k, len(pool)), replace=len(pool) < k)
            return [pool[int(i)] for i in idxs]
        bucket_names = list(buckets.keys())
        rng.shuffle(bucket_names)
        chosen: list[ReactionRecord] = []
        ptr = 0
        while len(chosen) < k:
            bname = bucket_names[ptr % len(bucket_names)]
            cand_idxs = buckets[bname]
            chosen.append(pool[int(cand_idxs[int(rng.integers(0, len(cand_idxs)))])])
            ptr += 1
        return chosen

    def train_single_ended_rlvr(
        self,
        rl_pool: list[ReactionRecord],
        verifier: MatrixFreeSaddleVerifier,
        *,
        anchor_records: list[ReactionRecord] | None = None,
        checkpoint_path: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        elite_buffer_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run single-ended zero-label Flow-GRPO / BE-GAD / Event-RL across orthogonal v3 arms A–F."""
        cfg = self.cfg
        if self.model.config.mode != "single_ended":
            raise ValueError("train_single_ended_rlvr requires a mode='single_ended' model")
        if cfg.arm_name is not None and normalize_arm_name(cfg.arm_name) == "A":
            validate_arm_invariants(cfg, self.model.config, offline_mode=True)
            empty_counts = {k: 0 for k in ALL_STATUS_KEYS}
            ckpt_sha: str | None = None
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path,
                    self.model,
                    metadata={
                        "stage": "single_ended_rlvr",
                        "arm_name": "A",
                        "stop_reason": "frozen_baseline_zero_calls",
                        "iterations_completed": 0,
                        "total_oracle_calls": 0,
                        "train_config": cfg.to_dict(),
                    },
                )
                ckpt_sha = file_sha256(checkpoint_path)
            return {
                "arm_name": "A",
                "stop_reason": "frozen_baseline_zero_calls",
                "iterations_completed": 0,
                "total_oracle_calls": 0,
                "wall_sec": 0.0,
                "elite_archive_size": 0,
                "elite_buffer_size": 0,
                "elite_unique_rxns": 0,
                "elite_channel_entropy": 0.0,
                "elite_rejected_counts": {},
                "all_fail_non_one_r_pos_adv_frac": 0.0,
                "max_all_fail_non_one_r_pos_adv_frac": 0.0,
                "n_mixed_non_one_r_pos_adv": 0,
                "n_stationary_one_r": 0,
                "elite_buffer_stationary_count": 0,
                "n_all_fail_groups": 0,
                "n_total_groups": 0,
                "total_gad_budget_exhausted": 0,
                "milestone_checkpoints": [],
                "checkpoint_sha256": ckpt_sha,
                "elite_buffer_sha256": None,
                "cumulative_status_counts": empty_counts,
                "history": [],
            }
        if cfg.offline_only:
            raise ValueError("offline_only=True arm must use train_offline_distill() (0 online oracle calls).")
        validate_arm_invariants(cfg, self.model.config, offline_mode=False)
        if not rl_pool:
            raise ValueError("rl_pool must be non-empty")

        # Hard zero-leakage firewall: physically strip all target/product fields & leaked metadata keys on entry!
        pool = [_strip_record_for_single_ended(r) for r in rl_pool]
        for rec in pool:
            rec.ensure_reactant_metadata()

        t_start = time.monotonic()
        cumulative_status_counts: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
        history: list[dict[str, Any]] = []
        saved_milestones: set[int] = set()
        milestone_records: list[dict[str, Any]] = []
        total_all_fail_non_one_r = 0
        total_all_fail_pos_adv = 0
        total_all_fail_groups = 0
        total_groups = 0
        total_gad_budget_exhausted = 0
        total_mixed_pos_adv = 0
        total_stationary_one_r = 0
        max_iter_af_pos_frac = 0.0
        stat_rms_tol = float(cfg.elite_max_grad_rms_eh_bohr) if cfg.elite_max_grad_rms_eh_bohr is not None else 2.5e-3
        stat_max_tol = float(cfg.elite_max_grad_max_eh_bohr) if cfg.elite_max_grad_max_eh_bohr is not None else 5.0e-3
        max_s2_tol = float(cfg.elite_max_spin_contamination) if cfg.elite_max_spin_contamination is not None else 0.25

        def _is_stationary_one_r(vr: VerificationResult) -> bool:
            return bool(
                is_verified_one_r_result(vr)
                and math.isfinite(float(vr.grad_rms_eh_bohr))
                and float(vr.grad_rms_eh_bohr) <= stat_rms_tol
                and math.isfinite(float(vr.grad_max_eh_bohr))
                and float(vr.grad_max_eh_bohr) <= stat_max_tol
            )

        # Always recompute reactant single-point energies with the active verifier.oracle
        # (never reuse a pre-cached energy from a different PES, e.g. tblite vs AIMNet2!)
        remaining_init = max(0, int(cfg.max_oracle_calls) - self.total_oracle_calls)
        if cfg.strict_hard_budget and remaining_init == 0:
            stop_reason = "budget_exhausted_oracle_calls"
        else:
            n_eval_r = len(pool) if not cfg.strict_hard_budget else min(len(pool), remaining_init)
            if n_eval_r > 0:
                e_mols = [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in pool[:n_eval_r]]
                e_res = verifier.oracle.evaluate_batch(e_mols, want_forces=False)
                self.total_oracle_calls += len(e_mols)
                for rec, ok, e_eh in zip(pool[:n_eval_r], e_res.converged, e_res.energies_eh, strict=True):
                    rec.r_energy_eh = float(e_eh) if (bool(ok) and np.isfinite(e_eh)) else None
            stop_reason = "completed"

        buckets = _build_scale_buckets(pool, adaptive=bool(cfg.adaptive_scale_bucket))

        is_factorized_event = bool(cfg.factorized_event and cfg.pg_space == "event")
        is_nft = bool(cfg.enable_policy_grad and cfg.pg_space == "nft")
        eff_ns_b = float(cfg.sde_noise_scale_b) if cfg.sde_noise_scale_b > 0.0 else float(self.model.config.sde_noise_scale_b)
        if cfg.pg_space == "coord":
            eff_ns_b = 0.0

        ref_model: ConservedSaddleFlow | None = None
        if cfg.enable_policy_grad:
            ref_model = copy.deepcopy(self.model).to(self.device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

        old_model: ConservedSaddleFlow | None = None
        if is_nft:
            old_model = copy.deepcopy(self.model).to(self.device)
            old_model.eval()
            for p in old_model.parameters():
                p.requires_grad_(False)

        optimizer: torch.optim.AdamW | None = None
        event_optimizer: torch.optim.AdamW | None = None
        geom_optimizer: torch.optim.AdamW | None = None
        if is_factorized_event:
            ev_params = self.model.event_policy_parameters()
            gm_params = self.model.geometry_parameters()
            event_optimizer = torch.optim.AdamW(ev_params, lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay) if ev_params else None
            geom_optimizer = torch.optim.AdamW(gm_params, lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay) if gm_params else None
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay
            )

        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)

        executor: ProcessPoolExecutor | None = None
        if cfg.n_verify_workers > 1 and cfg.oracle_worker_name:
            v_kwargs = {
                "reward_cfg": asdict(verifier.cfg),
                "n_lanczos": verifier.n_lanczos,
                "use_exact_hessian": verifier.use_exact_hessian,
                "check_irc": verifier.check_irc,
                "irc_steps": verifier.irc_steps,
                "delta_bohr": verifier.delta_bohr,
                "irc_lbfgs_finish_steps": int(getattr(verifier, "irc_lbfgs_finish_steps", 0)),
                "gad_finish_prfo_steps": int(getattr(verifier, "gad_finish_prfo_steps", 0)),
            }
            ctx = mp.get_context("spawn")
            executor = ProcessPoolExecutor(
                max_workers=cfg.n_verify_workers,
                mp_context=ctx,
                initializer=_init_verify_worker,
                initargs=(cfg.oracle_worker_name, dict(cfg.oracle_worker_kwargs), v_kwargs),
            )

        observed_max_verify = 0
        observed_max_gad = 0
        budget_hit = stop_reason == "budget_exhausted_oracle_calls"

        def _verify_reserve_for(n_atoms: int, *, need_r_sp: bool = True) -> int:
            if cfg.verify_call_reserve is not None:
                base = max(1, int(cfg.verify_call_reserve))
            else:
                sp_calls = 2 if need_r_sp else 1
                hess_calls = (6 * int(n_atoms)) if verifier.use_exact_hessian else (2 * max(int(verifier.n_lanczos), 0))
                irc_calls = (2 * max(int(verifier.irc_steps), 0)) if verifier.check_irc else 0
                base = max(1, sp_calls + hess_calls + irc_calls)
            return max(base, observed_max_verify)

        def _gad_reserve_for(n_atoms: int, gad_steps_item: int, *, need_r_sp: bool = True) -> int:
            if cfg.gad_call_reserve is not None:
                base = max(1, int(cfg.gad_call_reserve))
            else:
                sp_calls = 2 if need_r_sp else 1
                hess_calls = (6 * int(n_atoms)) if verifier.use_exact_hessian else (2 * max(int(verifier.n_lanczos), 0))
                irc_calls = (2 * max(int(verifier.irc_steps), 0)) if verifier.check_irc else 0
                v_base = cfg.verify_call_reserve if cfg.verify_call_reserve is not None else (sp_calls + hess_calls + irc_calls)
                base = max(1, 3 * max(int(gad_steps_item), 0) + int(v_base))
            return max(base, observed_max_gad)

        def _dispatch_verify(payloads: list[tuple[Any, ...]]) -> list[VerificationResult]:
            nonlocal observed_max_verify, budget_hit
            if not payloads:
                return []
            if executor is not None:
                if cfg.strict_hard_budget:
                    rem = max(0, int(cfg.max_oracle_calls) - self.total_oracle_calls)
                    n_allow = 0
                    reserved = 0
                    for p in payloads:
                        res_i = _verify_reserve_for(len(p[0]), need_r_sp=(p[7] is None))
                        if reserved + res_i > rem:
                            break
                        reserved += res_i
                        n_allow += 1
                    if n_allow == 0:
                        budget_hit = True
                        return [_make_budget_exhausted_result(n_oracle_evals=0) for _ in payloads]
                    outs = list(executor.map(_worker_verify_single, payloads[:n_allow]))
                    if n_allow < len(payloads):
                        budget_hit = True
                        outs.extend(_make_budget_exhausted_result(n_oracle_evals=0) for _ in range(len(payloads) - n_allow))
                else:
                    outs = list(executor.map(_worker_verify_single, payloads))
                for vr in outs:
                    self.total_oracle_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                return outs

            outs_seq: list[VerificationResult] = []
            for p in payloads:
                if cfg.strict_hard_budget:
                    res_i = _verify_reserve_for(len(p[0]), need_r_sp=(p[7] is None))
                    if self.total_oracle_calls + res_i > int(cfg.max_oracle_calls):
                        budget_hit = True
                        outs_seq.append(_make_budget_exhausted_result(n_oracle_evals=0))
                        continue
                seed_mw = p[8] if len(p) > 8 else None
                vr = _run_verify_single_with_seed(
                    verifier,
                    MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                    MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                    b_r=p[5],
                    b_pred=p[6],
                    e_r_eh=p[7],
                    seed_mode_mw=seed_mw,
                )
                self.total_oracle_calls += int(vr.n_oracle_evals)
                if vr.n_oracle_evals > 0:
                    observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                outs_seq.append(vr)
            return outs_seq

        def _dispatch_gad(payloads: list[tuple[Any, ...]]) -> list[tuple[np.ndarray, VerificationResult]]:
            nonlocal observed_max_gad, budget_hit
            if not payloads:
                return []
            if executor is not None:
                if cfg.strict_hard_budget:
                    rem = max(0, int(cfg.max_oracle_calls) - self.total_oracle_calls)
                    n_allow = 0
                    reserved = 0
                    for p in payloads:
                        res_i = _gad_reserve_for(len(p[0]), int(p[8]), need_r_sp=(p[7] is None))
                        if reserved + res_i > rem:
                            break
                        reserved += res_i
                        n_allow += 1
                    if n_allow == 0:
                        budget_hit = True
                        return [(p[1], _make_budget_exhausted_result(n_oracle_evals=0)) for p in payloads]
                    outs = list(executor.map(_worker_gad_single, payloads[:n_allow]))
                    if n_allow < len(payloads):
                        budget_hit = True
                        outs.extend(
                            (p[1], _make_budget_exhausted_result(n_oracle_evals=0)) for p in payloads[n_allow:]
                        )
                else:
                    outs = list(executor.map(_worker_gad_single, payloads))
                for _xr, vr in outs:
                    self.total_oracle_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_gad = max(observed_max_gad, int(vr.n_oracle_evals))
                return outs

            outs_seq: list[tuple[np.ndarray, VerificationResult]] = []
            for p in payloads:
                if cfg.strict_hard_budget:
                    res_i = _gad_reserve_for(len(p[0]), int(p[8]), need_r_sp=(p[7] is None))
                    if self.total_oracle_calls + res_i > int(cfg.max_oracle_calls):
                        budget_hit = True
                        outs_seq.append((p[1], _make_budget_exhausted_result(n_oracle_evals=0)))
                        continue
                seed_mw = p[9] if len(p) > 9 else None
                r_mol, vr = _run_gad_single_with_seed(
                    verifier,
                    MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                    MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                    b_r=p[5],
                    b_pred=p[6],
                    gad_steps=p[8],
                    e_r_eh=p[7],
                    seed_mode_mw=seed_mw,
                )
                self.total_oracle_calls += int(vr.n_oracle_evals)
                if vr.n_oracle_evals > 0:
                    observed_max_gad = max(observed_max_gad, int(vr.n_oracle_evals))
                outs_seq.append((r_mol.coords_ang, vr))
            return outs_seq

        def _run_distill_and_anchor_step(opt: torch.optim.AdamW | None, params: list[nn.Parameter]) -> tuple[float, float, float]:
            if opt is None or not params:
                return 0.0, 0.0, 0.0
            e_loss_val = 0.0
            m_loss_val = 0.0
            a_loss_val = 0.0
            eff_mode_w = cfg.mode_loss_weight if cfg.enable_mode_distillation else 0.0
            has_elite = cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0 and len(self.elite_buffer) > 0
            has_anchor = cfg.anchor_loss_weight > 0.0 and bool(anchor_records)
            if not (has_elite or has_anchor):
                return 0.0, 0.0, 0.0
            opt.zero_grad(set_to_none=True)
            did_backward = False
            if has_elite:
                sampled_entries = self.elite_buffer.sample(
                    cfg.elite_batch_size,
                    rng,
                    barrier_temp_kcal=cfg.elite_barrier_temp_kcal,
                    channel_balanced=cfg.elite_channel_balanced,
                    per_reactant_boltzmann=cfg.per_reactant_boltzmann,
                    replace=False,
                )
                if sampled_entries:
                    e_batch = self._collate_elite_entries(
                        sampled_entries,
                        include_mode=cfg.enable_mode_distillation,
                        include_cond_delta_b=cfg.factorized_event,
                    )
                    if cfg.zero_spin_cond:
                        e_batch = mask_batch_zero_spin_cond(e_batch)
                    e_out = self.model.cfm_loss(
                        e_batch,
                        generator=gen,
                        mode_loss_weight=eff_mode_w,
                        mode_time_weight_power=cfg.mode_time_weight_power,
                    )
                    e_loss = cfg.elite_loss_weight * e_out["total"]
                    e_loss.backward()
                    did_backward = True
                    e_loss_val = float(e_loss.item())
                    m_loss_val = float(e_out["mode"].item())
            if has_anchor and anchor_records is not None:
                a_idxs = rng.integers(
                    0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                )
                a_batch = collate_records(
                    [anchor_records[int(i)] for i in a_idxs],
                    device=self.device,
                    mode="single_ended",
                    include_targets=True,
                )
                a_out = self.model.cfm_loss(a_batch, generator=gen, mode_loss_weight=0.0)
                a_loss = cfg.anchor_loss_weight * a_out["total"]
                a_loss.backward()
                did_backward = True
                a_loss_val = float(a_loss.item())
            if did_backward:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
            return e_loss_val, m_loss_val, a_loss_val

        try:
            for it in range(1, cfg.rl_iterations + 1):
                elapsed = time.monotonic() - t_start
                if budget_hit or self.total_oracle_calls >= int(cfg.max_oracle_calls):
                    stop_reason = "budget_exhausted_oracle_calls"
                    break
                if elapsed >= cfg.max_wall_sec:
                    stop_reason = "budget_exhausted_wall_time"
                    break

                rxn_batch = self._sample_reactant_batch(pool, buckets, cfg.rxns_per_iter, rng)
                base_batch = collate_records(
                    rxn_batch, device=self.device, mode="single_ended", include_targets=False
                )
                rep_batch = base_batch.repeat_interleave(cfg.group_size)
                model_rep_batch = mask_batch_zero_spin_cond(rep_batch) if cfg.zero_spin_cond else rep_batch
                n_total_cand = len(rxn_batch) * cfg.group_size
                advantages = np.zeros(n_total_cand, dtype=np.float64)
                shaped_rewards = np.zeros(n_total_cand, dtype=np.float64)
                iter_status: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
                raw_unique_chans: list[int] = []
                iter_af_non_one_r = 0
                iter_af_pos_adv = 0
                iter_af_groups = 0
                iter_mixed_pos_adv = 0
                iter_stationary_one_r = 0
                gad_hits = 0
                gad_budget_exhausted_count = 0
                ppo_loss_val = 0.0
                kl_val = 0.0
                elite_loss_val = 0.0
                mode_loss_val = 0.0
                anchor_loss_val = 0.0
                event_entropy_val = 0.0
                mean_search_cost = 0.0
                nft_metrics: dict[str, float] = {}
                raw_results: list[VerificationResult] = []

                if is_factorized_event:
                    # --- Arm F: Factorized event-level ΔB GRPO + conditional (X‡, [v-]) distillation ---
                    assert ref_model is not None
                    self.model.eval()
                    ev_rollout: EventPolicyRollout = self.model.sample_event_policy(model_rep_batch, generator=gen)
                    event_entropy_val = float(ev_rollout.entropy.mean().item())
                    x_gen, b_gen, u_gen = self.model.sample_ode_with_mode(
                        model_rep_batch,
                        n_steps=cfg.sde_steps,
                        deterministic_prior=False,
                        cond_delta_b=ev_rollout.delta_b,
                        generator=gen,
                    )
                    cand_xs, cand_bs = extract_coords_and_be(x_gen, b_gen, rep_batch.mask)
                    cand_us = extract_modes(u_gen, rep_batch.mask)

                    f_payloads: list[tuple[Any, ...]] = []
                    for idx_c in range(n_total_cand):
                        rec = rxn_batch[idx_c // cfg.group_size]
                        seed_mw = cand_us[idx_c] if cfg.gad_seed_with_predicted_mode else None
                        f_payloads.append(
                            (
                                rec.atomic_numbers,
                                cand_xs[idx_c],
                                rec.r_coords_ang,
                                rec.charge,
                                rec.uhf,
                                rec.b_r,
                                cand_bs[idx_c],
                                rec.r_energy_eh,
                                cfg.gad_steps,
                                seed_mw,
                            )
                        )
                    f_outs = _dispatch_gad(f_payloads)
                    raw_results = [vr for _xr, vr in f_outs]
                    search_costs = [int(vr.n_oracle_evals) for vr in raw_results]
                    mean_search_cost = float(np.mean(search_costs)) if search_costs else 0.0

                    for r_i, rec in enumerate(rxn_batch):
                        s0 = r_i * cfg.group_size
                        s1 = s0 + cfg.group_size
                        grp_vr = raw_results[s0:s1]
                        grp_costs = search_costs[s0:s1]
                        known = set(self.known_channels_by_rxn.get(rec.reaction_id, set()))
                        sh = compute_event_level_group_rewards(
                            grp_vr,
                            grp_costs,
                            known_channel_keys=known,
                            enable_diversity=cfg.enable_diversity,
                            w_barrier=cfg.event_reward_w_barrier,
                            barrier_temp_kcal=cfg.event_reward_barrier_temp_kcal,
                            w_cost=cfg.event_reward_w_cost,
                            cost_scale_evals=cfg.event_reward_cost_scale_evals,
                            w_novelty=cfg.event_reward_w_novelty,
                            duplicate_decay_base=cfg.event_reward_duplicate_decay_base,
                        )
                        is_val = [is_valid_event_result(v) for v in grp_vr]
                        active_g = [v.status != "budget_exhausted" for v in grp_vr]
                        adv_g, st_g = compute_masked_group_advantages(
                            sh,
                            is_val,
                            active_mask=active_g,
                            clamp_mixed_non_one_r_nonpos=cfg.clamp_mixed_non_one_r_nonpos,
                        )
                        shaped_rewards[s0:s1] = sh
                        advantages[s0:s1] = adv_g
                        iter_af_non_one_r += int(st_g["n_all_fail_non_one_r"])
                        iter_af_pos_adv += int(st_g["n_all_fail_non_one_r_pos_adv"])
                        iter_af_groups += int(st_g["is_all_fail"])
                        iter_mixed_pos_adv += int(st_g["n_mixed_non_one_r_pos_adv"])
                        total_groups += 1

                        chans_this: set[str] = set()
                        for g_j, vr in enumerate(grp_vr):
                            iter_status[vr.status] = iter_status.get(vr.status, 0) + 1
                            cumulative_status_counts[vr.status] = cumulative_status_counts.get(vr.status, 0) + 1
                            if _is_stationary_one_r(vr):
                                iter_stationary_one_r += 1
                            if is_valid_event_result(vr):
                                assert vr.channel_key is not None
                                chans_this.add(vr.channel_key)
                                self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(vr.channel_key)
                                gad_hits += 1
                                if cfg.enable_elite_admission:
                                    x_ref = f_outs[s0 + g_j][0]
                                    self._register_elite(
                                        rec,
                                        x_ref,
                                        vr,
                                        source="gad",
                                        search_cost_evals=vr.n_oracle_evals,
                                        discovered_at_oracle_calls=self.total_oracle_calls,
                                    )
                        raw_unique_chans.append(len(chans_this))

                    # Update π_φ(ΔB | R) via event-level GRPO (ZERO gradient into geom_head/mode_head!)
                    any_active = any(vr.status != "budget_exhausted" for vr in raw_results)
                    if event_optimizer is not None and any_active:
                        adv_t = torch.as_tensor(advantages, dtype=rep_batch.r_pos.dtype, device=self.device)
                        active_t = torch.as_tensor(
                            [vr.status != "budget_exhausted" for vr in raw_results],
                            dtype=rep_batch.r_pos.dtype,
                            device=self.device,
                        )
                        active_denom = active_t.sum().clamp_min(1.0)
                        old_lp = ev_rollout.log_prob.detach()
                        with torch.no_grad():
                            ref_eval = ref_model.evaluate_event_policy(ev_rollout, model_rep_batch)
                        self.model.train()
                        ev_params = self.model.event_policy_parameters()
                        for _ep in range(cfg.ppo_epochs):
                            event_optimizer.zero_grad(set_to_none=True)
                            new_eval = self.model.evaluate_event_policy(ev_rollout, model_rep_batch)
                            log_ratio = (new_eval["log_prob"] - old_lp).clamp(-10.0, 10.0)
                            ratio = torch.exp(log_ratio)
                            unclipped = ratio * adv_t
                            clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                            pg_loss = -(torch.minimum(unclipped, clipped) * active_t).sum() / active_denom
                            kl_ev = (self.model.event_policy_kl(new_eval, ref_eval) * active_t).sum() / active_denom
                            ev_loss = pg_loss + cfg.event_kl_beta * kl_ev
                            ev_loss.backward()
                            torch.nn.utils.clip_grad_norm_(ev_params, cfg.grad_clip)
                            event_optimizer.step()
                            ppo_loss_val = float(pg_loss.item())
                            kl_val = float(kl_ev.item())

                    # Update p_θ(X‡, [v-] | R, ΔB) purely via elite distillation (ZERO coord PG!)
                    self.model.train()
                    gm_params = self.model.geometry_parameters()
                    for _ds in range(max(1, int(cfg.distill_steps_per_iter))):
                        elite_loss_val, mode_loss_val, anchor_loss_val = _run_distill_and_anchor_step(
                            geom_optimizer, gm_params
                        )
                else:
                    # --- Arms B, C, D0, D1, E, B_v4, D1_v4, G_NFT, H_NFT_D1 (and legacy v2) ---
                    # 1. Raw unrefined rollout (ODE from lagged old_model for NFT; SDE for Flow-GRPO/distill)
                    traj: SDERollout | None = None
                    x1_raw_t: Tensor | None = None
                    b1_raw_t: Tensor | None = None
                    if is_nft:
                        assert old_model is not None
                        old_model.eval()
                        x_gen_nft, b_gen_nft, u_gen_nft = old_model.sample_ode_with_mode(
                            model_rep_batch,
                            n_steps=int(cfg.nft_n_ode_steps),
                            deterministic_prior=False,
                            generator=gen,
                        )
                        x1_raw_t = x_gen_nft.detach()
                        b1_raw_t = b_gen_nft.detach()
                        cand_xs, cand_bs = extract_coords_and_be(x1_raw_t, b1_raw_t, rep_batch.mask)
                        cand_us = extract_modes(u_gen_nft, rep_batch.mask)
                    else:
                        self.model.eval()
                        traj = self.model.sample_sde(
                            model_rep_batch,
                            n_steps=cfg.sde_steps,
                            noise_scale=cfg.noise_scale,
                            noise_scale_b=eff_ns_b,
                            generator=gen,
                        )
                        cand_xs, cand_bs = extract_coords_and_be(
                            traj.final_coords, traj.final_be, rep_batch.mask
                        )
                        cand_us = extract_modes(traj.final_mode, rep_batch.mask)

                    # 2. Verify raw SDE rollouts (single-ended, product-free, budget-gated)
                    verify_payloads: list[tuple[Any, ...]] = []
                    for idx_c in range(n_total_cand):
                        rec = rxn_batch[idx_c // cfg.group_size]
                        seed_mw = cand_us[idx_c] if cfg.gad_seed_with_predicted_mode else None
                        verify_payloads.append(
                            (
                                rec.atomic_numbers,
                                cand_xs[idx_c],
                                rec.r_coords_ang,
                                rec.charge,
                                rec.uhf,
                                rec.b_r,
                                cand_bs[idx_c],
                                rec.r_energy_eh,
                                seed_mw,
                            )
                        )
                    raw_results = _dispatch_verify(verify_payloads)

                    # 3. Group-relative advantages STRICTLY from raw unrefined rollouts
                    for r_i, rec in enumerate(rxn_batch):
                        s0 = r_i * cfg.group_size
                        s1 = s0 + cfg.group_size
                        grp = raw_results[s0:s1]
                        known = set(self.known_channels_by_rxn.get(rec.reaction_id, set()))
                        adv_g, sh, st_g = compute_grpo_group_advantages(
                            grp,
                            known_channel_keys=known,
                            reward_cfg=verifier.cfg,
                            enable_diversity=cfg.enable_diversity,
                            clip_value=1.0 if is_nft else 3.0,
                            clamp_mixed_non_one_r_nonpos=cfg.clamp_mixed_non_one_r_nonpos,
                            adv_eps=float(cfg.nft_adv_eps) if is_nft else 1.0e-8,
                            std_tol=1.0e-8 if is_nft else 1.0e-6,
                            reward_mode=cfg.reward_mode,
                            min_barrier_kcal=float(cfg.min_barrier_v4_kcal),
                            stationary_grad_rms_tol=stat_rms_tol,
                            max_spin_contamination=max_s2_tol,
                        )
                        shaped_rewards[s0:s1] = sh
                        advantages[s0:s1] = adv_g
                        iter_af_non_one_r += int(st_g["n_all_fail_non_one_r"])
                        iter_af_pos_adv += int(st_g["n_all_fail_non_one_r_pos_adv"])
                        iter_af_groups += int(st_g["is_all_fail"])
                        iter_mixed_pos_adv += int(st_g["n_mixed_non_one_r_pos_adv"])
                        total_groups += 1

                        chans_this_rxn: set[str] = set()
                        for g_j, vr in enumerate(grp):
                            iter_status[vr.status] = iter_status.get(vr.status, 0) + 1
                            cumulative_status_counts[vr.status] = cumulative_status_counts.get(vr.status, 0) + 1
                            if _is_stationary_one_r(vr):
                                iter_stationary_one_r += 1
                            if is_verified_one_r_result(vr) and vr.channel_key is not None:
                                chans_this_rxn.add(vr.channel_key)
                                self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(vr.channel_key)
                                if cfg.enable_elite_admission and cfg.elite_source in ("raw", "both"):
                                    self._register_elite(
                                        rec,
                                        cand_xs[s0 + g_j],
                                        vr,
                                        source="raw",
                                        search_cost_evals=vr.n_oracle_evals,
                                        discovered_at_oracle_calls=self.total_oracle_calls,
                                    )
                        raw_unique_chans.append(len(chans_this_rxn))

                    # 4. Decoupled async BE-GAD branch -> multi-channel elite buffer ONLY (never modifies raw advantages!)
                    if cfg.enable_gad_self_play and (not budget_hit) and self.total_oracle_calls < int(cfg.max_oracle_calls):
                        gad_payloads: list[tuple[Any, ...]] = []
                        gad_recs: list[ReactionRecord] = []
                        gad_raw_evals: list[int] = []
                        eff_gad_top_k = (
                            int(cfg.gad_top_k_per_group)
                            if int(cfg.gad_top_k_per_group) > 0
                            else int(cfg.gad_top_k_per_rxn)
                        )
                        use_shaped_gad_rank = (cfg.reward_mode == "v4_smooth") or (int(cfg.gad_top_k_per_group) > 0)
                        for r_i, rec in enumerate(rxn_batch):
                            s0 = r_i * cfg.group_size
                            s1 = s0 + cfg.group_size
                            if use_shaped_gad_rank:
                                order = sorted(
                                    range(s0, s1),
                                    key=lambda idx_c: (
                                        -(
                                            float(shaped_rewards[idx_c])
                                            if math.isfinite(float(shaped_rewards[idx_c]))
                                            else float("-inf")
                                        ),
                                        (
                                            float(raw_results[idx_c].grad_rms_eh_bohr)
                                            if math.isfinite(float(raw_results[idx_c].grad_rms_eh_bohr))
                                            else float("inf")
                                        ),
                                    ),
                                )
                            else:
                                order = sorted(
                                    range(s0, s1),
                                    key=lambda idx_c: -(
                                        float(raw_results[idx_c].reward)
                                        if math.isfinite(float(raw_results[idx_c].reward))
                                        else float("-inf")
                                    ),
                                )
                            picked = 0
                            for idx_c in order:
                                if picked >= eff_gad_top_k:
                                    break
                                if raw_results[idx_c].status in ("clash", "budget_exhausted"):
                                    continue
                                x_seed = cand_xs[idx_c]
                                seed_mw = cand_us[idx_c] if cfg.gad_seed_with_predicted_mode else None
                                if (
                                    cfg.cold_start_be_kick_ang > 0.0
                                    and raw_unique_chans[r_i] == 0
                                    and picked == eff_gad_top_k - 1
                                    and rec.b_r is not None
                                ):
                                    seed_dir = be_change_reaction_seed(
                                        rec.r_coords_ang, cand_bs[idx_c] - rec.b_r
                                    )
                                    if seed_dir is not None:
                                        x_seed = rec.r_coords_ang + cfg.cold_start_be_kick_ang * seed_dir
                                        seed_mw = None
                                gad_payloads.append(
                                    (
                                        rec.atomic_numbers,
                                        x_seed,
                                        rec.r_coords_ang,
                                        rec.charge,
                                        rec.uhf,
                                        rec.b_r,
                                        cand_bs[idx_c],
                                        rec.r_energy_eh,
                                        cfg.gad_steps,
                                        seed_mw,
                                    )
                                )
                                gad_recs.append(rec)
                                gad_raw_evals.append(int(raw_results[idx_c].n_oracle_evals))
                                picked += 1

                        if gad_payloads:
                            gad_outs = _dispatch_gad(gad_payloads)
                            gad_costs: list[int] = []
                            for rec_g, raw_ev, (x_ref, vr_g) in zip(gad_recs, gad_raw_evals, gad_outs, strict=True):
                                if vr_g.status == "budget_exhausted":
                                    gad_budget_exhausted_count += 1
                                    total_gad_budget_exhausted += 1
                                    continue
                                tot_cost = raw_ev + int(vr_g.n_oracle_evals)
                                gad_costs.append(tot_cost)
                                if is_verified_one_r_result(vr_g) and vr_g.channel_key is not None:
                                    gad_hits += 1
                                    if _is_stationary_one_r(vr_g):
                                        iter_stationary_one_r += 1
                                    self.known_channels_by_rxn.setdefault(rec_g.reaction_id, set()).add(vr_g.channel_key)
                                    if cfg.enable_elite_admission and cfg.elite_source in ("search", "both"):
                                        self._register_elite(
                                            rec_g,
                                            x_ref,
                                            vr_g,
                                            source="gad",
                                            search_cost_evals=tot_cost,
                                            discovered_at_oracle_calls=self.total_oracle_calls,
                                        )
                            if gad_costs:
                                mean_search_cost = float(np.mean(gad_costs))

                    # 5. Optimization: DiffusionNFT or Flow-GRPO + elite distillation + anchor replay
                    assert optimizer is not None
                    all_params = list(self.model.parameters())
                    self.model.train()
                    any_active = any(vr.status != "budget_exhausted" for vr in raw_results)
                    if is_nft:
                        if (
                            ref_model is not None
                            and old_model is not None
                            and x1_raw_t is not None
                            and b1_raw_t is not None
                            and any_active
                        ):
                            adv_t = torch.as_tensor(advantages, dtype=rep_batch.r_pos.dtype, device=self.device)
                            active_bool_t = torch.as_tensor(
                                [vr.status != "budget_exhausted" for vr in raw_results],
                                dtype=torch.bool,
                                device=self.device,
                            )
                            eff_mode_w = cfg.mode_loss_weight if cfg.enable_mode_distillation else 0.0
                            old_model.eval()
                            ref_model.eval()
                            for _epoch in range(max(1, int(cfg.nft_epochs))):
                                optimizer.zero_grad(set_to_none=True)
                                nft_out = self.model.diffusion_nft_loss(
                                    model_rep_batch,
                                    x1_raw_t,
                                    b1_raw_t,
                                    adv_t,
                                    old_model,
                                    ref_model=ref_model,
                                    beta=float(cfg.nft_beta),
                                    reg_weight=float(cfg.nft_reg_weight),
                                    event_loss_weight=float(cfg.nft_event_loss_weight),
                                    mode_loss_weight=0.0,
                                    use_smoothing=bool(cfg.nft_use_smoothing),
                                    use_time_weight=bool(cfg.nft_time_weighting),
                                    time_sampling=str(cfg.nft_time_sampling),
                                    t_min=float(cfg.nft_t_min),
                                    t_max=float(cfg.nft_t_max),
                                    active_mask=active_bool_t,
                                    generator=gen,
                                )
                                nft_out["loss"].backward()
                                nft_metrics = {
                                    "nft_loss": float(nft_out["loss"].item()),
                                    "nft_x": float(nft_out["nft_x"].item()),
                                    "nft_b": float(nft_out["nft_b"].item()),
                                    "nft_reg": float(nft_out["reg"].item()),
                                    "nft_mean_q": float(nft_out["mean_q"].item()),
                                    "nft_frac_zero_adv": float(nft_out["frac_zero_adv"].item()),
                                    "nft_delta_old_rms": float(nft_out["delta_old_rms"].item()),
                                }
                                ppo_loss_val = nft_metrics["nft_loss"]
                                kl_val = nft_metrics["nft_reg"]

                                if cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0 and len(self.elite_buffer) > 0:
                                    sampled_entries = self.elite_buffer.sample(
                                        cfg.elite_batch_size,
                                        rng,
                                        barrier_temp_kcal=cfg.elite_barrier_temp_kcal,
                                        channel_balanced=cfg.elite_channel_balanced,
                                        per_reactant_boltzmann=cfg.per_reactant_boltzmann,
                                        replace=False,
                                    )
                                    if sampled_entries:
                                        e_batch = self._collate_elite_entries(
                                            sampled_entries,
                                            include_mode=cfg.enable_mode_distillation,
                                            include_cond_delta_b=False,
                                        )
                                        if cfg.zero_spin_cond:
                                            e_batch = mask_batch_zero_spin_cond(e_batch)
                                        e_out = self.model.cfm_loss(
                                            e_batch,
                                            generator=gen,
                                            mode_loss_weight=eff_mode_w,
                                            mode_time_weight_power=cfg.mode_time_weight_power,
                                        )
                                        e_loss = cfg.elite_loss_weight * e_out["total"]
                                        e_loss.backward()
                                        elite_loss_val = float(e_loss.item())
                                        mode_loss_val = float(e_out["mode"].item())

                                if cfg.t1x_anchor_weight > 0.0 and anchor_records:
                                    a_idxs = rng.integers(
                                        0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                                    )
                                    a_batch = collate_records(
                                        [anchor_records[int(i)] for i in a_idxs],
                                        device=self.device,
                                        mode="single_ended",
                                        include_targets=True,
                                    )
                                    a_loss = cfg.t1x_anchor_weight * self.model.cfm_loss(
                                        a_batch, generator=gen, mode_loss_weight=0.0
                                    )["total"]
                                    a_loss.backward()
                                    anchor_loss_val = float(a_loss.item())

                                torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
                                optimizer.step()

                            # Keep old_model strictly frozen across inner epochs; EMA-update once at iter end.
                            if it % max(1, int(cfg.nft_update_old_every)) == 0:
                                rho = float(cfg.nft_ema_decay)
                                with torch.no_grad():
                                    for p_old, p in zip(old_model.parameters(), self.model.parameters(), strict=True):
                                        if p.is_floating_point():
                                            p_old.mul_(rho).add_(p.detach(), alpha=1.0 - rho)
                                        else:
                                            p_old.copy_(p.detach())
                                    for b_old, b in zip(old_model.buffers(), self.model.buffers(), strict=True):
                                        if b.is_floating_point():
                                            b_old.mul_(rho).add_(b.detach(), alpha=1.0 - rho)
                                        else:
                                            b_old.copy_(b.detach())
                    elif cfg.enable_policy_grad:
                        n_stoch = int(traj.log_probs.shape[0]) if traj is not None else 0
                        if traj is not None and ref_model is not None and any_active and n_stoch > 0:
                            adv_t = torch.as_tensor(advantages, dtype=rep_batch.r_pos.dtype, device=self.device)
                            active_t = torch.as_tensor(
                                [vr.status != "budget_exhausted" for vr in raw_results],
                                dtype=rep_batch.r_pos.dtype,
                                device=self.device,
                            )
                            active_denom = active_t.sum().clamp_min(1.0)
                            ref_means_x: list[Tensor] = []
                            ref_stds_x: list[float] = []
                            ref_means_b: list[Tensor] = []
                            ref_stds_b: list[float] = []
                            with torch.no_grad():
                                for k in range(n_stoch):
                                    _rlp, rmx, rsx, rmb, rsb = ref_model.evaluate_sde_step_joint(
                                        traj, model_rep_batch, k, noise_scale=cfg.noise_scale, noise_scale_b=eff_ns_b
                                    )
                                    ref_means_x.append(rmx)
                                    ref_stds_x.append(rsx)
                                    ref_means_b.append(rmb)
                                    ref_stds_b.append(rsb)

                            eff_mode_w = cfg.mode_loss_weight if cfg.enable_mode_distillation else 0.0
                            for _epoch in range(cfg.ppo_epochs):
                                optimizer.zero_grad(set_to_none=True)
                                ep_ppo = 0.0
                                ep_kl = 0.0
                                for k in range(n_stoch):
                                    new_lp_k, new_mx, _sx, new_mb, _sb = self.model.evaluate_sde_step_joint(
                                        traj, model_rep_batch, k, noise_scale=cfg.noise_scale, noise_scale_b=eff_ns_b
                                    )
                                    old_lp_k = traj.log_probs[k].detach()
                                    log_ratio = (new_lp_k - old_lp_k).clamp(-10.0, 10.0)
                                    ratio = torch.exp(log_ratio)
                                    unclipped = ratio * adv_t
                                    clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                                    pg_loss = -(torch.minimum(unclipped, clipped) * active_t).sum() / active_denom
                                    kl_k = torch.zeros((), device=self.device, dtype=new_mx.dtype)
                                    if ref_stds_x[k] > 0.0:
                                        kl_k = kl_k + (
                                            analytic_per_dof_kl(
                                                new_mx, ref_means_x[k], ref_stds_x[k], rep_batch.mask
                                            )
                                            * active_t
                                        ).sum() / active_denom
                                    if ref_stds_b[k] > 0.0:
                                        kl_k = kl_k + (
                                            analytic_per_dof_be_kl(
                                                new_mb, ref_means_b[k], ref_stds_b[k], rep_batch.mask
                                            )
                                            * active_t
                                        ).sum() / active_denom
                                    step_loss = (pg_loss + cfg.kl_beta * kl_k) / float(n_stoch)
                                    step_loss.backward()
                                    ep_ppo += float(pg_loss.item()) / float(n_stoch)
                                    ep_kl += float(kl_k.item()) / float(n_stoch)

                                if cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0 and len(self.elite_buffer) > 0:
                                    sampled_entries = self.elite_buffer.sample(
                                        cfg.elite_batch_size,
                                        rng,
                                        barrier_temp_kcal=cfg.elite_barrier_temp_kcal,
                                        channel_balanced=cfg.elite_channel_balanced,
                                        per_reactant_boltzmann=cfg.per_reactant_boltzmann,
                                        replace=False,
                                    )
                                    if sampled_entries:
                                        e_batch = self._collate_elite_entries(
                                            sampled_entries,
                                            include_mode=cfg.enable_mode_distillation,
                                            include_cond_delta_b=False,
                                        )
                                        if cfg.zero_spin_cond:
                                            e_batch = mask_batch_zero_spin_cond(e_batch)
                                        e_out = self.model.cfm_loss(
                                            e_batch,
                                            generator=gen,
                                            mode_loss_weight=eff_mode_w,
                                            mode_time_weight_power=cfg.mode_time_weight_power,
                                        )
                                        e_loss = cfg.elite_loss_weight * e_out["total"]
                                        e_loss.backward()
                                        elite_loss_val = float(e_loss.item())
                                        mode_loss_val = float(e_out["mode"].item())

                                if cfg.anchor_loss_weight > 0.0 and anchor_records:
                                    a_idxs = rng.integers(
                                        0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                                    )
                                    a_batch = collate_records(
                                        [anchor_records[int(i)] for i in a_idxs],
                                        device=self.device,
                                        mode="single_ended",
                                        include_targets=True,
                                    )
                                    a_loss = cfg.anchor_loss_weight * self.model.cfm_loss(
                                        a_batch, generator=gen, mode_loss_weight=0.0
                                    )["total"]
                                    a_loss.backward()
                                    anchor_loss_val = float(a_loss.item())

                                torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
                                optimizer.step()
                                ppo_loss_val = ep_ppo
                                kl_val = ep_kl
                    else:
                        # Pure distillation arms (C, D0, D1, D1_v4): zero policy gradient!
                        for _ds in range(max(1, int(cfg.distill_steps_per_iter))):
                            elite_loss_val, mode_loss_val, anchor_loss_val = _run_distill_and_anchor_step(
                                optimizer, all_params
                            )

                iter_af_pos_frac = float(iter_af_pos_adv / iter_af_non_one_r) if iter_af_non_one_r > 0 else 0.0
                if iter_af_pos_frac != 0.0:
                    raise AssertionError(
                        f"Invariant violation (#10) at iter {it}: all_fail_non_one_r_pos_adv_frac={iter_af_pos_frac} != 0.0"
                    )
                if cfg.clamp_mixed_non_one_r_nonpos and iter_mixed_pos_adv != 0:
                    raise AssertionError(
                        f"Invariant violation (v4) at iter {it}: n_mixed_non_one_r_pos_adv={iter_mixed_pos_adv} != 0"
                    )
                total_all_fail_non_one_r += iter_af_non_one_r
                total_all_fail_pos_adv += iter_af_pos_adv
                total_all_fail_groups += iter_af_groups
                total_mixed_pos_adv += iter_mixed_pos_adv
                total_stationary_one_r += iter_stationary_one_r
                max_iter_af_pos_frac = max(max_iter_af_pos_frac, iter_af_pos_frac)

                n_cand = max(len(raw_results), 1)
                row_log: dict[str, Any] = {
                    "iter": it,
                    "arm_name": cfg.arm_name,
                    "mean_raw_reward": float(np.mean([r.reward for r in raw_results])) if raw_results else 0.0,
                    "mean_shaped_reward": float(np.mean(shaped_rewards)),
                    "raw_index1_rate": float(
                        sum(1 for r in raw_results if r.converged and r.is_index1_saddle) / n_cand
                    ),
                    "raw_one_R_rate": float(iter_status["verified_one_R"] / n_cand),
                    "raw_both_R_rate": float(iter_status["index1_both_R"] / n_cand),
                    "raw_no_R_rate": float(iter_status["index1_no_R"] / n_cand),
                    "raw_non_index1_rate": float(iter_status["non_index1"] / n_cand),
                    "raw_clash_rate": float(iter_status["clash"] / n_cand),
                    "raw_scf_fail_rate": float(iter_status["scf_fail"] / n_cand),
                    "raw_budget_exhausted_count": int(iter_status["budget_exhausted"]),
                    "gad_budget_exhausted_count": int(gad_budget_exhausted_count),
                    "status_counts": dict(iter_status),
                    "mean_unique_channels_per_rxn": float(np.mean(raw_unique_chans)) if raw_unique_chans else 0.0,
                    "all_fail_groups": iter_af_groups,
                    "all_fail_non_one_r_pos_adv_frac": iter_af_pos_frac,
                    "n_mixed_non_one_r_pos_adv": int(iter_mixed_pos_adv),
                    "n_stationary_one_r": int(iter_stationary_one_r),
                    "gad_verified_one_R": gad_hits,
                    "mean_search_cost_evals": mean_search_cost,
                    "elite_archive_size": len(self.elite_archive),
                    "elite_buffer_size": len(self.elite_buffer),
                    "elite_unique_rxns": self.elite_buffer.unique_reactants(),
                    "elite_channel_entropy": self.elite_buffer.channel_entropy(),
                    "event_policy_entropy": event_entropy_val,
                    "ppo_loss": ppo_loss_val,
                    "kl_per_dof": kl_val,
                    "elite_cfm_loss": elite_loss_val,
                    "mode_loss": mode_loss_val,
                    "anchor_cfm_loss": anchor_loss_val,
                    "total_oracle_calls": self.total_oracle_calls,
                    "wall_sec": float(time.monotonic() - t_start),
                }
                if nft_metrics:
                    row_log.update(nft_metrics)
                history.append(row_log)
                print(
                    f"[RLVR iter {it:3d}/{cfg.rl_iterations}"
                    + (f" arm={cfg.arm_name}" if cfg.arm_name else "")
                    + f"] rew={row_log['mean_raw_reward']:.3f} "
                    f"idx1={row_log['raw_index1_rate']*100:.1f}% "
                    f"one_R={row_log['raw_one_R_rate']*100:.1f}% "
                    f"both_R={row_log['raw_both_R_rate']*100:.1f}% "
                    f"chans={row_log['mean_unique_channels_per_rxn']:.2f} "
                    f"af_pos={iter_af_pos_frac:.1f} "
                    f"gad={gad_hits} elites={len(self.elite_buffer)} "
                    f"kl={kl_val:.4f} calls={self.total_oracle_calls} "
                    f"wall={row_log['wall_sec']:.1f}s",
                    flush=True,
                )

                self._save_milestone_checkpoints(
                    milestones=cfg.checkpoint_call_milestones,
                    saved_milestones=saved_milestones,
                    milestone_records=milestone_records,
                    checkpoint_path=checkpoint_path,
                    checkpoint_dir=checkpoint_dir,
                    elite_buffer_path=elite_buffer_path,
                    iteration=it,
                    cumulative_status_counts=cumulative_status_counts,
                    t_start=t_start,
                    all_fail_pos_adv_frac=iter_af_pos_frac,
                    force_final_milestone=False,
                )
                if budget_hit or self.total_oracle_calls >= int(cfg.max_oracle_calls):
                    stop_reason = "budget_exhausted_oracle_calls"
                    break
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        run_af_pos_frac = (
            float(total_all_fail_pos_adv / total_all_fail_non_one_r) if total_all_fail_non_one_r > 0 else 0.0
        )
        if run_af_pos_frac != 0.0:
            raise AssertionError(
                f"Invariant violation (#10): run all_fail_non_one_r_pos_adv_frac={run_af_pos_frac} != 0.0"
            )

        if stop_reason == "budget_exhausted_oracle_calls":
            self._save_milestone_checkpoints(
                milestones=cfg.checkpoint_call_milestones,
                saved_milestones=saved_milestones,
                milestone_records=milestone_records,
                checkpoint_path=checkpoint_path,
                checkpoint_dir=checkpoint_dir,
                elite_buffer_path=elite_buffer_path,
                iteration=len(history),
                cumulative_status_counts=cumulative_status_counts,
                t_start=t_start,
                all_fail_pos_adv_frac=run_af_pos_frac,
                force_final_milestone=True,
            )

        buf_sha: str | None = None
        if elite_buffer_path is not None:
            self.elite_buffer.save(elite_buffer_path)
            buf_sha = file_sha256(elite_buffer_path)

        ckpt_sha_out: str | None = None
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                metadata={
                    "stage": "single_ended_rlvr",
                    "arm_name": cfg.arm_name,
                    "stop_reason": stop_reason,
                    "iterations_completed": len(history),
                    "total_oracle_calls": self.total_oracle_calls,
                    "elite_archive_size": len(self.elite_archive),
                    "elite_buffer_size": len(self.elite_buffer),
                    "elite_channel_entropy": self.elite_buffer.channel_entropy(),
                    "all_fail_non_one_r_pos_adv_frac": run_af_pos_frac,
                    "n_mixed_non_one_r_pos_adv": int(total_mixed_pos_adv),
                    "n_stationary_one_r": int(total_stationary_one_r),
                    "milestone_checkpoints": milestone_records,
                    "cumulative_status_counts": cumulative_status_counts,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
            ckpt_sha_out = file_sha256(checkpoint_path)

        elite_buf_stat_cnt = sum(
            1
            for e in self.elite_buffer.store.values()
            if math.isfinite(float(e.grad_rms_eh_bohr))
            and float(e.grad_rms_eh_bohr) <= stat_rms_tol
            and math.isfinite(float(e.grad_max_eh_bohr))
            and float(e.grad_max_eh_bohr) <= stat_max_tol
        )
        return {
            "arm_name": cfg.arm_name,
            "stop_reason": stop_reason,
            "iterations_completed": len(history),
            "total_oracle_calls": self.total_oracle_calls,
            "wall_sec": float(time.monotonic() - t_start),
            "elite_archive_size": len(self.elite_archive),
            "elite_buffer_size": len(self.elite_buffer),
            "elite_buffer_stationary_count": int(elite_buf_stat_cnt),
            "elite_unique_rxns": self.elite_buffer.unique_reactants(),
            "elite_channel_entropy": self.elite_buffer.channel_entropy(),
            "elite_rejected_counts": dict(self.elite_buffer.rejected_counts),
            "all_fail_non_one_r_pos_adv_frac": run_af_pos_frac,
            "max_all_fail_non_one_r_pos_adv_frac": max_iter_af_pos_frac,
            "n_mixed_non_one_r_pos_adv": int(total_mixed_pos_adv),
            "n_stationary_one_r": int(total_stationary_one_r),
            "n_all_fail_groups": total_all_fail_groups,
            "n_total_groups": total_groups,
            "total_gad_budget_exhausted": total_gad_budget_exhausted,
            "milestone_checkpoints": milestone_records,
            "checkpoint_sha256": ckpt_sha_out,
            "elite_buffer_sha256": buf_sha,
            "cumulative_status_counts": cumulative_status_counts,
            "history": history,
        }

    def train_offline_distill(
        self,
        elite_buffer: PhysicsSearchEliteBuffer | str | Path,
        *,
        steps: int = 500,
        anchor_records: list[ReactionRecord] | None = None,
        checkpoint_path: str | Path | None = None,
        max_oracle_calls_cutoff: int | None = None,
        eval_every: int = 100,
    ) -> dict[str, Any]:
        """Strictly offline, zero-oracle-call distillation on a frozen :class:`PhysicsSearchEliteBuffer`.

        Supports paired ``D0`` (no ``[v-]``) vs ``D1`` (with ``[v-]``) and ``F0`` (pure supervised
        factorized ``p_phi(ΔB | R) p_theta(X‡, [v-] | R, ΔB)``, zero policy gradient) from the
        exact same frozen buffer. Accepts no oracle/verifier so ``oracle_calls_used == 0`` by design.
        """
        cfg = self.cfg
        if cfg.enable_policy_grad:
            raise ValueError("train_offline_distill requires enable_policy_grad=False.")
        validate_arm_invariants(cfg, self.model.config, offline_mode=True)

        buf = (
            elite_buffer
            if isinstance(elite_buffer, PhysicsSearchEliteBuffer)
            else PhysicsSearchEliteBuffer.load(elite_buffer)
        )
        pool = buf.entries(max_oracle_calls_cutoff=max_oracle_calls_cutoff)
        if not pool:
            raise ValueError("Frozen elite_buffer has no entries matching max_oracle_calls_cutoff.")

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay
        )
        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)
        t_start = time.monotonic()
        eff_mode_w = cfg.mode_loss_weight if cfg.enable_mode_distillation else 0.0
        all_params = list(self.model.parameters())
        history: list[dict[str, float]] = []

        for step in range(1, int(steps) + 1):
            if (time.monotonic() - t_start) > cfg.max_wall_sec:
                break
            entries = buf.sample(
                cfg.elite_batch_size,
                rng,
                barrier_temp_kcal=cfg.elite_barrier_temp_kcal,
                channel_balanced=cfg.elite_channel_balanced,
                per_reactant_boltzmann=cfg.per_reactant_boltzmann,
                max_oracle_calls_cutoff=max_oracle_calls_cutoff,
                replace=False,
            )
            e_batch = self._collate_elite_entries(
                entries,
                include_mode=cfg.enable_mode_distillation,
                include_cond_delta_b=self.model.config.factorized_event,
            )
            if cfg.zero_spin_cond:
                e_batch = mask_batch_zero_spin_cond(e_batch)
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            cfm_out = self.model.cfm_loss(
                e_batch,
                generator=gen,
                mode_loss_weight=eff_mode_w,
                mode_time_weight_power=cfg.mode_time_weight_power,
            )
            total = cfg.elite_loss_weight * cfm_out["total"]

            ev_nll_val = 0.0
            if self.model.config.factorized_event and cfg.event_distill_weight > 0.0:
                tgt_db = (e_batch.b_p - e_batch.b_r) if e_batch.b_p is not None else e_batch.cond_delta_b
                if tgt_db is not None:
                    ev_nll = self.model.event_nll_loss(e_batch, target_delta_b=tgt_db, generator=gen)
                    total = total + cfg.event_distill_weight * ev_nll
                    ev_nll_val = float(ev_nll.item())

            anchor_val = 0.0
            if cfg.anchor_loss_weight > 0.0 and anchor_records:
                a_idxs = rng.integers(
                    0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                )
                a_batch = collate_records(
                    [anchor_records[int(i)] for i in a_idxs],
                    device=self.device,
                    mode="single_ended",
                    include_targets=True,
                )
                a_loss = cfg.anchor_loss_weight * self.model.cfm_loss(
                    a_batch, generator=gen, mode_loss_weight=0.0
                )["total"]
                total = total + a_loss
                anchor_val = float(a_loss.item())

            total.backward()
            torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
            optimizer.step()

            if step % max(int(eval_every), 1) == 0 or step == int(steps):
                history.append(
                    {
                        "step": float(step),
                        "total_loss": float(total.item()),
                        "cfm_geom": float(cfm_out["geometry"].item()),
                        "cfm_dist": float(cfm_out["distance"].item()),
                        "cfm_event": float(cfm_out["event"].item()),
                        "mode_loss": float(cfm_out["mode"].item()),
                        "event_nll": ev_nll_val,
                        "anchor_loss": anchor_val,
                        "wall_sec": float(time.monotonic() - t_start),
                    }
                )

        ckpt_sha: str | None = None
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                metadata={
                    "stage": "offline_distill",
                    "arm_name": cfg.arm_name,
                    "steps_completed": int(history[-1]["step"]) if history else 0,
                    "oracle_calls_used": 0,
                    "buffer_size": len(pool),
                    "buffer_channel_entropy": buf.channel_entropy(max_oracle_calls_cutoff=max_oracle_calls_cutoff),
                    "max_oracle_calls_cutoff": max_oracle_calls_cutoff,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
            ckpt_sha = file_sha256(checkpoint_path)

        return {
            "arm_name": cfg.arm_name,
            "steps_completed": int(history[-1]["step"]) if history else 0,
            "oracle_calls_used": 0,
            "buffer_size": len(pool),
            "buffer_channel_entropy": buf.channel_entropy(max_oracle_calls_cutoff=max_oracle_calls_cutoff),
            "checkpoint_sha256": ckpt_sha,
            "wall_sec": float(time.monotonic() - t_start),
            "history": history,
        }


@torch.no_grad()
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
) -> dict[str, Any]:
    """Product-free single-ended evaluation reporting hit rates, channel diversity, and failure ledger."""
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
        model_bk = mask_batch_zero_spin_cond(bk) if zero_spin_cond else bk
        if model.config.factorized_event:
            ev_roll = model.sample_event_policy(model_bk, generator=gen)
            x_gen, b_gen, _u_gen = model.sample_ode_with_mode(
                model_bk,
                n_steps=n_ode_steps,
                deterministic_prior=False,
                cond_delta_b=ev_roll.delta_b,
                generator=gen,
            )
        else:
            x_gen, b_gen = model.sample_ode(model_bk, n_steps=n_ode_steps, deterministic_prior=False, generator=gen)
        xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
        for x_c, b_c in zip(xs, bs, strict=True):
            payloads.append(
                (rec.atomic_numbers, x_c, rec.r_coords_ang, rec.charge, rec.uhf, rec.b_r, b_c, rec.r_energy_eh)
            )
            rec_index_for_payload.append(r_idx)

    if n_verify_workers > 1 and oracle_worker_name:
        v_kwargs = {
            "reward_cfg": asdict(verifier.cfg),
            "n_lanczos": verifier.n_lanczos,
            "use_exact_hessian": verifier.use_exact_hessian,
            "check_irc": verifier.check_irc,
            "irc_steps": verifier.irc_steps,
            "delta_bohr": verifier.delta_bohr,
            "irc_lbfgs_finish_steps": int(getattr(verifier, "irc_lbfgs_finish_steps", 0)),
            "gad_finish_prfo_steps": int(getattr(verifier, "gad_finish_prfo_steps", 0)),
        }
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_verify_workers,
            mp_context=ctx,
            initializer=_init_verify_worker,
            initargs=(oracle_worker_name, dict(oracle_worker_kwargs or {}), v_kwargs),
        ) as ex:
            results = list(ex.map(_worker_verify_single, payloads))
    else:
        results = [
            verifier.verify_single_ended(
                MoleculeInput(p[0], p[1], p[3], p[4]),
                MoleculeInput(p[0], p[2], p[3], p[4]),
                b_r=p[5],
                b_pred=p[6],
                e_r_eh=p[7],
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
        "sample_verified_one_R_rate": float(status_counts["verified_one_R"] / n_tot),
        "sample_both_R_rate": float(status_counts["index1_both_R"] / n_tot),
        "reactant_any_index1_rate": float(sum(1 for d in per_rxn if d["any_index1"]) / n_rxn),
        "reactant_any_one_R_rate": float(sum(1 for d in per_rxn if d["any_verified_one_R"]) / n_rxn),
        "mean_unique_one_R_channels_per_reactant": float(
            np.mean([d["n_unique_one_R_channels"] for d in per_rxn])
        ),
        "status_counts": status_counts,
        "per_reactant": per_rxn,
    }


@torch.no_grad()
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
) -> dict[str, Any]:
    """Paired fixed-``x0`` direction-seeding control: heuristic seed vs ``D1`` predicted ``v_hat_-`` (#11).

    Fixes the exact same initial coordinate ``x0`` for every sample and compares local GAD convergence,
    ``verified_one_R`` discovery, and oracle E/F call cost under:
      1. ``heuristic``: ``be_change_reaction_seed(x0, b_pred - b_r, fallback_disp=x0 - r)``
      2. ``d1_mode``: ``model_d1.predict_mode(...)`` mapped via canonical ``M^(-1/2)`` projection to GAD.
    """
    if not model_d1.config.predict_mode:
        raise ValueError("evaluate_fixed_x0_direction_control requires model_d1.config.predict_mode=True.")
    if len(records) != len(x0_coords_list):
        raise ValueError(f"records length {len(records)} != x0_coords_list length {len(x0_coords_list)}")
    dev = torch.device(device) if device is not None else next(model_d1.parameters()).device
    model_d1.eval()

    per_sample: list[dict[str, Any]] = []
    total_calls = 0

    for idx, (raw_rec, x0_raw) in enumerate(zip(records, x0_coords_list, strict=True)):
        rec = _strip_record_for_single_ended(raw_rec)
        rec.ensure_reactant_metadata()
        assert rec.b_r is not None
        x0 = np.asarray(x0_raw, dtype=np.float64).reshape(rec.n_atoms, 3).copy()
        mol_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=rec.charge, uhf=rec.uhf)
        mol_x0 = MoleculeInput(rec.atomic_numbers, x0, charge=rec.charge, uhf=rec.uhf)

        e_r_eh = rec.r_energy_eh
        if e_r_eh is None:
            e_res = verifier.oracle.evaluate_batch([mol_r], want_forces=False)
            total_calls += 1
            if bool(e_res.converged[0]) and np.isfinite(e_res.energies_eh[0]):
                e_r_eh = float(e_res.energies_eh[0])

        b_pred = b_pred_list[idx] if (b_pred_list is not None and b_pred_list[idx] is not None) else None
        cond_db = (
            cond_delta_b_list[idx]
            if (cond_delta_b_list is not None and cond_delta_b_list[idx] is not None)
            else None
        )

        # 1. Heuristic direction from identical x0
        if gad_steps > 0 and np.all(np.isfinite(x0)) and min_interatomic_distance(x0) >= verifier.cfg.min_dist_cutoff_ang:
            if b_pred is not None:
                heur_dir = be_change_reaction_seed(x0, b_pred - rec.b_r, fallback_disp=x0 - rec.r_coords_ang)
            else:
                disp = x0 - rec.r_coords_ang
                nrm = float(np.linalg.norm(disp))
                heur_dir = (disp / nrm) if nrm > 1.0e-8 else None
            ref_h, _vh, n_gad_h = gentlest_ascent_search(
                verifier.oracle, mol_x0, seed_cart_dir=heur_dir, n_steps=gad_steps, delta_bohr=verifier.delta_bohr
            )
        else:
            ref_h, n_gad_h = mol_x0, 0
        ver_h = verifier.verify_single_ended(ref_h, mol_r, b_r=rec.b_r, b_pred=b_pred, e_r_eh=e_r_eh)
        ver_h.n_oracle_evals += int(n_gad_h)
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


@torch.no_grad()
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
) -> dict[str, Any]:
    """Double-ended ablation evaluation (TS stripped before rollout) for scale-consistency checks."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    stripped = [r.strip_ts_for_double_ended_rlvr() for r in records]
    oracle_calls = 0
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
                (rec.atomic_numbers, x_c, rec.r_coords_ang, rec.p_coords_ang, rec.charge, rec.uhf, rec.r_energy_eh, rec.p_energy_eh)
            )
            rec_index_for_payload.append(r_idx)

    if n_verify_workers > 1 and oracle_worker_name:
        v_kwargs = {
            "reward_cfg": asdict(verifier.cfg),
            "n_lanczos": verifier.n_lanczos,
            "use_exact_hessian": verifier.use_exact_hessian,
            "check_irc": verifier.check_irc,
            "irc_steps": verifier.irc_steps,
            "delta_bohr": verifier.delta_bohr,
            "irc_lbfgs_finish_steps": int(getattr(verifier, "irc_lbfgs_finish_steps", 0)),
            "gad_finish_prfo_steps": int(getattr(verifier, "gad_finish_prfo_steps", 0)),
        }
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_verify_workers,
            mp_context=ctx,
            initializer=_init_verify_worker,
            initargs=(oracle_worker_name, dict(oracle_worker_kwargs or {}), v_kwargs),
        ) as ex:
            results = list(ex.map(_worker_verify_double, payloads))
    else:
        results = [
            verifier.verify_double_ended(
                MoleculeInput(p[0], p[1], p[4], p[5]),
                MoleculeInput(p[0], p[2], p[4], p[5]),
                MoleculeInput(p[0], p[3], p[4], p[5]),
                e_r_eh=p[6],
                e_p_eh=p[7],
            )
            for p in payloads
        ]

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
