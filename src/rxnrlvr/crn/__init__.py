"""Clean-room charge/spin-aware multi-step open chemical reaction network (CRN) package.

Strictly torch-free at top level across all modules (``schema``, ``geometric_opt``,
``certify``, ``routes``, ``explorer``) so pure-QC environments (``xtbflow-qc`` /
``rxnrlvr-gqc``) can import every CRN schema, certification, route, and kinetics helper.
"""
from __future__ import annotations

from rxnrlvr.crn.certify import (
    assert_single_engine_no_cross_fallback,
    bidirectional_endpoint_connectivity,
    bidirectional_endpoint_connectivity_direction,
    certify_step_full_dft,
    compute_hessian_mw_for_oracle,
    diagonalize_cartesian_hessian_mw,
    is_full_space_curvature,
    oracle_accounting_snapshot,
    oracle_provenance,
    prfo_optimize_saddle_pluggable,
    warm_started_lanczos_mw,
)
from rxnrlvr.crn.explorer import (
    OpenCRNExplorer,
    assign_fragment_charges_and_spins,
    classical_se_gad_seeds,
    export_intermediates_records,
)
from rxnrlvr.crn.geometric_opt import (
    geometric_tric_optimize_saddle,
    relax_minimum_geometric_tric,
)
from rxnrlvr.crn.routes import (
    EYRING_RATE_MODEL,
    KB_OVER_H_S_PER_K,
    R_KCAL_MOL_K,
    compute_eyring_branching,
    compute_root_reachable_strict_subgraph,
    extract_multistep_routes,
)
from rxnrlvr.crn.schema import (
    CRNConfig,
    CRNElementaryStep,
    CRNResult,
    DFTFullCertification,
    ElementaryStep,
    SpeciesNode,
    make_stoichiometry_key,
)

__all__ = [
    "CRNConfig",
    "CRNElementaryStep",
    "CRNResult",
    "DFTFullCertification",
    "EYRING_RATE_MODEL",
    "ElementaryStep",
    "KB_OVER_H_S_PER_K",
    "OpenCRNExplorer",
    "R_KCAL_MOL_K",
    "SpeciesNode",
    "assert_single_engine_no_cross_fallback",
    "assign_fragment_charges_and_spins",
    "bidirectional_endpoint_connectivity",
    "bidirectional_endpoint_connectivity_direction",
    "certify_step_full_dft",
    "classical_se_gad_seeds",
    "compute_eyring_branching",
    "compute_hessian_mw_for_oracle",
    "compute_root_reachable_strict_subgraph",
    "diagonalize_cartesian_hessian_mw",
    "export_intermediates_records",
    "extract_multistep_routes",
    "geometric_tric_optimize_saddle",
    "is_full_space_curvature",
    "make_stoichiometry_key",
    "oracle_accounting_snapshot",
    "oracle_provenance",
    "prfo_optimize_saddle_pluggable",
    "relax_minimum_geometric_tric",
    "warm_started_lanczos_mw",
]
