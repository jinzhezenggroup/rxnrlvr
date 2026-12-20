"""Torch-free single-ended RLVR status ledger, reward shaping, and all-fail zero-advantage GRPO."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from rxnrlvr.verifier.saddle import (
    RewardConfig,
    VerificationResult,
    cap_terminal_reward,
    shape_single_ended_group_rewards,
)

ALL_STATUS_KEYS: tuple[str, ...] = (
    "clash",
    "scf_fail",
    "non_index1",
    "non_stationary",
    "index1_both_R",
    "index1_no_R",
    "verified_one_R",
    "budget_exhausted",
)


def is_verified_one_r_result(ver: VerificationResult) -> bool:
    """Strict joint gate for a verified ``one_R`` index-1 saddle with valid electronic spin state."""
    return bool(
        ver.status == "verified_one_R"
        and ver.converged
        and ver.is_index1_saddle
        and ver.irc_label == "one_R"
        and ver.irc_connected
        and ver.channel_key is not None
        and math.isfinite(float(ver.barrier_fwd_kcal))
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

    Non-``verified_one_R`` tiers (strictly ``<= 0.0``):
      - ``non_stationary``: ``[-0.19, -0.05]`` (strictly above ``index1_no_R`` / ``index1_both_R``)
      - ``index1_no_R`` / ``index1_both_R``: ``[-0.35, -0.20]``
      - ``non_index1``: ``[-0.65, -0.45]``
      - invalid spin / other: ``-0.75``
      - ``clash`` / ``scf_fail``: ``-1.0``
      - ``budget_exhausted``: ``0.0``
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
        if r.status == "non_stationary":
            g_term = math.exp(-max(g_rms, 0.0) / 0.02) if math.isfinite(g_rms) else 0.0
            rewards[i] = -0.19 + 0.14 * g_term  # strictly in [-0.19, -0.05] <= 0.0, above [-0.35, -0.20]
        elif r.status in ("index1_no_R", "index1_both_R"):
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
            if r.status == "budget_exhausted":
                sh[i] = 0.0
                continue
            s2_ok = math.isfinite(float(r.spin_contamination))
            capped = float(
                cap_terminal_reward(
                    float(sh[i]),
                    status=r.status,
                    converged=r.converged,
                    is_index1_saddle=r.is_index1_saddle,
                    irc_label=r.irc_label,
                    irc_connected=r.irc_connected,
                    s2_valid=s2_ok,
                    allow_verified_double=False,
                    invalid_reward=-0.8,
                )
            )
            if not is_valid[i]:
                capped = float(min(0.0, capped)) if math.isfinite(capped) else -0.8
            sh[i] = capped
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


__all__ = [
    "ALL_STATUS_KEYS",
    "compute_event_level_group_rewards",
    "compute_grpo_group_advantages",
    "compute_masked_group_advantages",
    "compute_v4_smooth_group_rewards",
    "is_valid_event_result",
    "is_valid_v4_one_r_result",
    "is_verified_one_r_result",
]
