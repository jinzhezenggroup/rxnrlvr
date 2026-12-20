"""Torch-free RLVR training configuration, orthogonal arm presets, and scale bucketing."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import MODE_CANONICAL_METRIC

if TYPE_CHECKING:
    from rxnrlvr.models.flow import ConservedSaddleConfig


_DEFAULT_ANCHOR_LOSS_WEIGHT: float = 0.15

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


@dataclass
class TrainConfig:
    """Bounded compute and optimization configuration for SFT and Single-Ended RLVR.

    ``anchor_loss_weight`` and ``t1x_anchor_weight`` are unified aliases resolving to the
    exact same anchor replay weight across DiffusionNFT, Flow-GRPO, pure distillation, and
    ``train_offline_distill``. Passing only one synchronizes both; passing both with different
    values raises ``ValueError``.
    """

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
    anchor_loss_weight: float | None = None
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
    pg_space: str = "coord"                      # "none" | "coord" | "joint" | "event" | "nft"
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
    t1x_anchor_weight: float | None = None
    gad_top_k_per_group: int = 0                 # >0 caps GAD refinement to top-k candidates per group
    zero_spin_cond: bool = False                 # model-only ablation zeroing charge/uhf/s_r/q_glob

    def __post_init__(self) -> None:
        a = self.anchor_loss_weight
        t = self.t1x_anchor_weight
        if a is None and t is None:
            resolved = float(_DEFAULT_ANCHOR_LOSS_WEIGHT)
        elif a is None:
            resolved = float(t)  # type: ignore[arg-type]
        elif t is None:
            resolved = float(a)
        else:
            af = float(a)
            tf = float(t)
            if not (math.isfinite(af) and math.isfinite(tf)):
                raise ValueError(
                    f"anchor_loss_weight ({a!r}) and t1x_anchor_weight ({t!r}) must be finite."
                )
            if abs(af - tf) > 1.0e-12:
                raise ValueError(
                    f"Conflicting anchor weights: anchor_loss_weight={af} != t1x_anchor_weight={tf}. "
                    "Override only one alias or set both to identical values."
                )
            resolved = af
        if (not math.isfinite(resolved)) or resolved < 0.0:
            raise ValueError(f"anchor_loss_weight must be finite and >= 0.0, got {resolved!r}")
        self.anchor_loss_weight = resolved
        self.t1x_anchor_weight = resolved

    @property
    def resolved_anchor_loss_weight(self) -> float:
        """Return the single reconciled anchor replay weight, guarding against post-init drift."""
        if self.anchor_loss_weight is None or self.t1x_anchor_weight is None:
            raise ValueError("anchor_loss_weight and t1x_anchor_weight must not be None")
        af = float(self.anchor_loss_weight)
        tf = float(self.t1x_anchor_weight)
        if not (math.isfinite(af) and math.isfinite(tf)):
            raise ValueError(
                f"anchor_loss_weight ({af!r}) and t1x_anchor_weight ({tf!r}) must be finite."
            )
        if abs(af - tf) > 1.0e-12:
            raise ValueError(
                f"Conflicting anchor weights after mutation: anchor_loss_weight={af} != t1x_anchor_weight={tf}."
            )
        if af < 0.0:
            raise ValueError(f"anchor_loss_weight must be >= 0.0, got {af!r}")
        return af

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical alias for RLVR configuration.
RLVRConfig = TrainConfig


def normalize_arm_name(arm: str) -> str:
    """Normalize an arm identifier/alias to canonical code in ``ARM_DISPLAY_NAMES``."""
    key = arm.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _ARM_ALIAS_MAP:
        raise ValueError(
            f"Unknown arm {arm!r}. Expected one of {sorted(ARM_DISPLAY_NAMES)} (or alias 'D')."
        )
    return _ARM_ALIAS_MAP[key]


def validate_arm_invariants(
    cfg: TrainConfig,
    model_cfg: ConservedSaddleConfig | None = None,
    *,
    offline_mode: bool | None = None,
) -> None:
    """Enforce strict runtime orthogonal toggle invariants so arms A–H cannot leak."""
    _ = cfg.resolved_anchor_loss_weight
    if cfg.pg_space not in {"none", "coord", "joint", "event", "nft"}:
        raise ValueError(f"Invalid pg_space={cfg.pg_space!r}")
    if cfg.reward_mode not in {"v3", "v4_smooth"}:
        raise ValueError(f"Invalid reward_mode={cfg.reward_mode!r}")
    if (not math.isfinite(float(cfg.min_barrier_v4_kcal))) or float(cfg.min_barrier_v4_kcal) < 0.0:
        raise ValueError(f"Invalid min_barrier_v4_kcal={cfg.min_barrier_v4_kcal!r}; must be finite >= 0.0")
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
        if str(cfg.nft_time_sampling) not in {"uniform", "logit_normal"}:
            raise ValueError(
                f"Invalid nft_time_sampling={cfg.nft_time_sampling!r}; expected 'uniform' or 'logit_normal'"
            )
        t_lo = float(cfg.nft_t_min)
        t_hi = float(cfg.nft_t_max)
        if not (math.isfinite(t_lo) and math.isfinite(t_hi) and 0.0 < t_lo < t_hi < 1.0):
            raise ValueError(
                f"Invalid nft_t_min/nft_t_max=({cfg.nft_t_min!r}, {cfg.nft_t_max!r}); require 0 < nft_t_min < nft_t_max < 1"
            )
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
    if cfg.enable_policy_grad and cfg.pg_space in {"coord", "joint"}:
        if int(cfg.sde_steps) < 2:
            raise ValueError(
                f"Invariant violation: pg_space={cfg.pg_space!r} requires sde_steps >= 2, got {cfg.sde_steps}"
            )
        has_b_noise = (cfg.sde_noise_scale_b > 0.0) or (
            model_cfg is not None and model_cfg.sde_noise_scale_b > 0.0
        )
        if cfg.pg_space == "coord" and float(cfg.noise_scale) <= 0.0:
            raise ValueError(
                f"Invariant violation: pg_space='coord' requires noise_scale > 0.0, got {cfg.noise_scale}"
            )
        if cfg.pg_space == "joint":
            if not has_b_noise:
                raise ValueError(
                    "Invariant violation: pg_space='joint' requires sde_noise_scale_b > 0.0 "
                    "(otherwise BE updates remain deterministic)."
                )
            if float(cfg.noise_scale) <= 0.0 and not has_b_noise:
                raise ValueError("Invariant violation: pg_space='joint' requires positive SDE noise scale.")
    elif cfg.pg_space == "joint":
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
        _req(is_offline, "F0 is strictly offline-only (zero online oracle calls)")
        _req(not cfg.enable_policy_grad, "F0 must disable policy gradient (pure supervised control)")
        _req(cfg.pg_space == "none", "pg_space must be 'none'")
        _req(cfg.factorized_event, "F0 requires factorized_event=True")
        _req(not cfg.enable_gad_self_play, "offline F0 must disable GAD self-play")
        _req(not cfg.enable_elite_admission, "offline F0 must disable elite admission")
        _req(cfg.max_oracle_calls == 0, "offline F0 must have max_oracle_calls == 0")
        _req(cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0, "F0 must enable geometry distillation")
        _req(cfg.event_distill_weight > 0.0, "F0 must enable supervised event distillation (event_distill_weight > 0)")
        _req(cfg.enable_mode_distillation and cfg.mode_loss_weight > 0.0, "F0 must enable [v-] mode distillation")
        _req(cfg.elite_require_stationary_grad, "F0 must enforce stationary-convergence admission")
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
    """Derive a validated :class:`ConservedSaddleConfig` for arm ``A–H``."""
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
    """Build and validate an orthogonal :class:`TrainConfig` preset for arms ``A–H``."""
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
        if not is_offline:
            raise ValueError(
                "Arm F0 (Factorized_NoRL_Control) is strictly offline-only; cannot set offline=False."
            )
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
    has_a_ov = "anchor_loss_weight" in overrides and overrides["anchor_loss_weight"] is not None
    has_t_ov = "t1x_anchor_weight" in overrides and overrides["t1x_anchor_weight"] is not None
    if has_t_ov and not has_a_ov:
        kw.pop("anchor_loss_weight", None)
    elif has_a_ov and not has_t_ov:
        kw.pop("t1x_anchor_weight", None)

    has_rxn_k = "gad_top_k_per_rxn" in overrides
    has_grp_k = "gad_top_k_per_group" in overrides
    if has_rxn_k and not has_grp_k and int(kw.get("gad_top_k_per_group", 0)) > 0:
        kw["gad_top_k_per_group"] = int(overrides["gad_top_k_per_rxn"])
    elif has_grp_k and not has_rxn_k and int(overrides["gad_top_k_per_group"]) > 0:
        kw["gad_top_k_per_rxn"] = int(overrides["gad_top_k_per_group"])
    elif (
        has_rxn_k
        and has_grp_k
        and int(overrides["gad_top_k_per_group"]) > 0
        and int(overrides["gad_top_k_per_group"]) != int(overrides["gad_top_k_per_rxn"])
    ):
        raise ValueError(
            f"Conflicting GAD top-k overrides: gad_top_k_per_rxn={overrides['gad_top_k_per_rxn']} "
            f"!= gad_top_k_per_group={overrides['gad_top_k_per_group']}."
        )

    if (
        "min_barrier_v4_kcal" in overrides
        and "elite_min_barrier_kcal" not in overrides
        and kw.get("reward_mode") == "v4_smooth"
        and "elite_min_barrier_kcal" in kw
    ):
        kw["elite_min_barrier_kcal"] = max(
            float(kw["elite_min_barrier_kcal"]), float(overrides["min_barrier_v4_kcal"])
        )

    kw.update(overrides)
    cfg = TrainConfig(**kw)
    validate_arm_invariants(cfg)
    return cfg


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


__all__ = [
    "ARM_DISPLAY_NAMES",
    "RLVRConfig",
    "TrainConfig",
    "_ARM_ALIAS_MAP",
    "_DEFAULT_ANCHOR_LOSS_WEIGHT",
    "_build_scale_buckets",
    "_scale_quadrant_bucket",
    "make_arm_model_config",
    "make_arm_train_config",
    "normalize_arm_name",
    "validate_arm_invariants",
]
