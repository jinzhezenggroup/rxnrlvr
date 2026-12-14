"""SFT, single-ended Flow-GRPO + BE-GAD trainer, and evaluation metrics."""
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

try:
    from rxnrlvr.rlvr.trainer import (
        EMAState,
        SingleEndedRLVRTrainer,
        TrainConfig,
        analytic_per_dof_kl,
        evaluate_double_ended_oracle,
        evaluate_single_ended_oracle,
        load_checkpoint,
        save_checkpoint,
        symmetrize_record_rp,
    )
except ImportError:  # Pure-QC environments (e.g., PySCF/GPU4PySCF) do not require PyTorch.
    EMAState = None  # type: ignore[assignment,misc]
    SingleEndedRLVRTrainer = None  # type: ignore[assignment,misc]
    TrainConfig = None  # type: ignore[assignment,misc]
    analytic_per_dof_kl = None  # type: ignore[assignment]
    evaluate_double_ended_oracle = None  # type: ignore[assignment]
    evaluate_single_ended_oracle = None  # type: ignore[assignment]
    load_checkpoint = None  # type: ignore[assignment]
    save_checkpoint = None  # type: ignore[assignment]
    symmetrize_record_rp = None  # type: ignore[assignment]

__all__ = [
    "CATALOG_DELTAS",
    "EMAState",
    "SingleEndedRLVRTrainer",
    "TrainConfig",
    "analytic_per_dof_kl",
    "be_to_rdkit_mol",
    "bond_change_set",
    "decode_be_conserved",
    "evaluate_catalog_query",
    "evaluate_double_ended_oracle",
    "evaluate_single_ended_oracle",
    "exact_mcnemar_pvalue",
    "is_valid_product_be",
    "load_checkpoint",
    "paired_parent_bootstrap",
    "paired_wilcoxon_pvalue",
    "parent_group_means",
    "parent_grouped_bootstrap",
    "reactant_automorphisms",
    "save_checkpoint",
    "symmetrize_record_rp",
    "wilson_ci",
]
