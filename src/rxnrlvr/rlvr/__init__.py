"""SFT, single-ended Flow-GRPO / DiffusionNFT + BE-GAD trainer, and evaluation metrics."""
from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from rxnrlvr.rlvr.arms import (
    ARM_DISPLAY_NAMES,
    RLVRConfig,
    TrainConfig,
    make_arm_model_config,
    make_arm_train_config,
    normalize_arm_name,
    validate_arm_invariants,
)
from rxnrlvr.rlvr.buffer import (
    ELITE_BUFFER_SCHEMA,
    EliteAdmissionConfig,
    EliteEntry,
    PhysicsSearchEliteBuffer,
    symmetrize_record_rp,
)
from rxnrlvr.rlvr.eval import (
    build_verifier_worker_kwargs,
    estimate_gad_call_reserve,
    estimate_verify_call_reserve,
    evaluate_double_ended_oracle,
    evaluate_fixed_x0_direction_control,
    evaluate_single_ended_oracle,
)
from rxnrlvr.rlvr.metrics import (
    CATALOG_DELTAS,
    be_to_rdkit_mol,
    bond_change_set,
    decode_be_conserved,
    evaluate_catalog_query,
    exact_mcnemar_pvalue,
    is_valid_product_be,
    paired_parent_bootstrap,
    paired_wilcoxon_pvalue,
    parent_group_means,
    parent_grouped_bootstrap,
    reactant_automorphisms,
    wilson_ci,
)
from rxnrlvr.rlvr.rewards import (
    ALL_STATUS_KEYS,
    compute_event_level_group_rewards,
    compute_grpo_group_advantages,
    compute_masked_group_advantages,
    compute_v4_smooth_group_rewards,
    is_valid_event_result,
    is_valid_v4_one_r_result,
    is_verified_one_r_result,
)

_TRAINER_EXPORTS: frozenset[str] = frozenset(
    {
        "EMAState",
        "SingleEndedRLVRTrainer",
        "analytic_per_dof_be_kl",
        "analytic_per_dof_kl",
        "load_checkpoint",
        "mask_batch_zero_spin_cond",
        "save_checkpoint",
    }
)


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ImportError:
        return False


def __getattr__(name: str) -> Any:
    """Lazily resolve torch-dependent trainer exports without eagerly loading PyTorch.

    Returns ``None`` for trainer symbols only when PyTorch itself is unavailable (pure-QC
    environments); genuine internal import errors inside ``rxnrlvr.rlvr.trainer`` propagate.
    """
    if name in _TRAINER_EXPORTS:
        if not _torch_available():
            return None
        trainer_mod = importlib.import_module("rxnrlvr.rlvr.trainer")
        val = getattr(trainer_mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ALL_STATUS_KEYS",
    "ARM_DISPLAY_NAMES",
    "CATALOG_DELTAS",
    "ELITE_BUFFER_SCHEMA",
    "EMAState",
    "EliteAdmissionConfig",
    "EliteEntry",
    "PhysicsSearchEliteBuffer",
    "RLVRConfig",
    "SingleEndedRLVRTrainer",
    "TrainConfig",
    "analytic_per_dof_be_kl",
    "analytic_per_dof_kl",
    "be_to_rdkit_mol",
    "bond_change_set",
    "build_verifier_worker_kwargs",
    "compute_event_level_group_rewards",
    "compute_grpo_group_advantages",
    "compute_masked_group_advantages",
    "compute_v4_smooth_group_rewards",
    "decode_be_conserved",
    "estimate_gad_call_reserve",
    "estimate_verify_call_reserve",
    "evaluate_catalog_query",
    "evaluate_double_ended_oracle",
    "evaluate_fixed_x0_direction_control",
    "evaluate_single_ended_oracle",
    "exact_mcnemar_pvalue",
    "is_valid_event_result",
    "is_valid_product_be",
    "is_valid_v4_one_r_result",
    "is_verified_one_r_result",
    "load_checkpoint",
    "make_arm_model_config",
    "make_arm_train_config",
    "mask_batch_zero_spin_cond",
    "normalize_arm_name",
    "paired_parent_bootstrap",
    "paired_wilcoxon_pvalue",
    "parent_group_means",
    "parent_grouped_bootstrap",
    "reactant_automorphisms",
    "save_checkpoint",
    "symmetrize_record_rp",
    "validate_arm_invariants",
    "wilson_ci",
]
