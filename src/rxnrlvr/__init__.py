"""rxnrlvr: Single-Ended Zero-Label Quantum-Verifiable RLVR & Physics-Search Self-Play.

Uses PEP 562 lazy attribute loading so importing pure-stdlib submodules such as
``rxnrlvr.thread_env`` never triggers eager ``numpy`` / ``scipy`` / ``torch`` imports.
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # rxnrlvr.data
    "ReactionRecord": ("rxnrlvr.data", "ReactionRecord"),
    "audit_zero_overlap": ("rxnrlvr.data", "audit_zero_overlap"),
    "connected_components_from_be": ("rxnrlvr.data", "connected_components_from_be"),
    "load_bh9_refdata_unimolecular": ("rxnrlvr.data", "load_bh9_refdata_unimolecular"),
    "load_cyclo70_refdata": ("rxnrlvr.data", "load_cyclo70_refdata"),
    "load_records_npz": ("rxnrlvr.data", "load_records_npz"),
    "load_t1x_m0_records": ("rxnrlvr.data", "load_t1x_m0_records"),
    "make_synthetic_dataset": ("rxnrlvr.data", "make_synthetic_dataset"),
    "parse_qchem_reactant_log": ("rxnrlvr.data", "parse_qchem_reactant_log"),
    "precompute_reactant_electronic_features": (
        "rxnrlvr.data",
        "precompute_reactant_electronic_features",
    ),
    "save_records_npz": ("rxnrlvr.data", "save_records_npz"),
    "split_zero_overlap_by_reactant_and_formula": (
        "rxnrlvr.data",
        "split_zero_overlap_by_reactant_and_formula",
    ),
    "validate_manifest_split_role": ("rxnrlvr.data", "validate_manifest_split_role"),
    # rxnrlvr.generativeqc_oracle
    "GenerativeQCOracle": ("rxnrlvr.generativeqc_oracle", "GenerativeQCOracle"),
    # rxnrlvr.oracles
    "AIMNet2Oracle": ("rxnrlvr.oracles", "AIMNet2Oracle"),
    "CapabilityRoutedOracle": ("rxnrlvr.oracles", "CapabilityRoutedOracle"),
    "HarmonicSaddleMockOracle": ("rxnrlvr.oracles", "HarmonicSaddleMockOracle"),
    "MoleculeInput": ("rxnrlvr.oracles", "MoleculeInput"),
    "OracleBatchResult": ("rxnrlvr.oracles", "OracleBatchResult"),
    "OracleBudgetExceededError": ("rxnrlvr.oracles", "OracleBudgetExceededError"),
    "OracleCapabilities": ("rxnrlvr.oracles", "OracleCapabilities"),
    "PySCFDftOracle": ("rxnrlvr.oracles", "PySCFDftOracle"),
    "QuantumOracle": ("rxnrlvr.oracles", "QuantumOracle"),
    "TbliteGFN2Oracle": ("rxnrlvr.oracles", "TbliteGFN2Oracle"),
    "build_oracle": ("rxnrlvr.oracles", "build_oracle"),
}

__all__ = [
    "AIMNet2Oracle",
    "CapabilityRoutedOracle",
    "GenerativeQCOracle",
    "HarmonicSaddleMockOracle",
    "MoleculeInput",
    "OracleBatchResult",
    "OracleBudgetExceededError",
    "OracleCapabilities",
    "PySCFDftOracle",
    "QuantumOracle",
    "ReactionRecord",
    "TbliteGFN2Oracle",
    "audit_zero_overlap",
    "build_oracle",
    "connected_components_from_be",
    "load_bh9_refdata_unimolecular",
    "load_cyclo70_refdata",
    "load_records_npz",
    "load_t1x_m0_records",
    "make_synthetic_dataset",
    "parse_qchem_reactant_log",
    "precompute_reactant_electronic_features",
    "save_records_npz",
    "split_zero_overlap_by_reactant_and_formula",
    "validate_manifest_split_role",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
