"""Torch-free CRN route extraction, strict root-reachability, and Eyring kinetics helpers.

Contains:
- :func:`extract_multistep_routes` (and backwards-compatible alias ``_extract_multistep_routes``):
  general k-step cycle-free minimax-barrier route search with co-fragment energy offsets.
- :func:`compute_root_reachable_strict_subgraph`: BFS traversal restricted strictly to
  certified edges from ``root_key``, flagging root-incident failures explicitly (PR #16).
- :func:`compute_eyring_branching`: log-sum-exp harmonic Eyring electronic-barrier rates
  with common reactant-state energy referencing (or direct ``E_TS`` Boltzmann weights)
  and explicit ``local_ref_divergence_kcal`` warnings when per-edge reactant energies
  diverge (PR #16).
"""
from __future__ import annotations

import heapq
import json
import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from rxnrlvr.crn.schema import (
    CRNResult,
    DFTFullCertification,
    ElementaryStep,
    SpeciesNode,
)
from rxnrlvr.geometry import HARTREE_TO_KCAL_MOL

# Exact CODATA 2018 constants for harmonic Eyring electronic-barrier rate estimates.
_K_B_J_PER_K: float = 1.380649e-23
_H_PLANCK_J_S: float = 6.62607015e-34
_N_AVOGADRO: float = 6.02214076e23
_CAL_TO_J: float = 4.184
KB_OVER_H_S_PER_K: float = _K_B_J_PER_K / _H_PLANCK_J_S
R_KCAL_MOL_K: float = (_K_B_J_PER_K * _N_AVOGADRO) / (1000.0 * _CAL_TO_J)
_LN_10: float = math.log(10.0)
_EXP_UNDERFLOW_LN: float = -745.0

EYRING_RATE_MODEL: str = "eyring_electronic_barrier_no_zpe_no_entropy"
VALID_EYRING_REFERENCE_MODES: tuple[str, ...] = ("common_reactant", "local_barrier")


def build_eyring_reference_state_policy(
    selected_mode: str,
    *,
    local_ref_divergence_warn_kcal: float = 0.5,
) -> dict[str, Any]:
    """Return structured metadata documenting the Eyring energy-reference policy (Issue #18)."""
    if not isinstance(selected_mode, str) or not selected_mode.strip():
        raise ValueError(
            f"reference_mode must be a non-empty string in {VALID_EYRING_REFERENCE_MODES!r}, "
            f"got {selected_mode!r}."
        )
    norm = selected_mode.lower().strip()
    if norm not in VALID_EYRING_REFERENCE_MODES:
        raise ValueError(
            f"Unknown reference_mode {selected_mode!r}; expected one of {VALID_EYRING_REFERENCE_MODES!r}."
        )
    return {
        "selected_mode": norm,
        "default_mode": "common_reactant",
        "fast_interconversion_regime": "curtin_hammett_common_reactant",
        "slow_interconversion_regime": "conformer_resolved_local_barrier",
        "requires_common_reference_for_physical_branching": True,
        "local_ref_divergence_warn_kcal": float(local_ref_divergence_warn_kcal),
        "curtin_hammett_applicability_note": (
            "Comparing competing channels via a common reactant energy reference (equivalent "
            "to comparing transition-state energies/free energies directly) assumes rapid "
            "reactant conformer equilibration (Curtin-Hammett regime, k_conf >> k_rxn). "
            "When conformer interconversion is slow (k_conf <= k_rxn), conformers must be "
            "retained as distinct kinetic states with explicit initial populations and "
            "interconversion barriers. Unaligned per-edge local electronic barriers must "
            "never be reported directly as physical product branching ratios."
        ),
    }


# ---------------------------------------------------------------------------
# General k-step cycle-free minimax-barrier route extraction
# ---------------------------------------------------------------------------
def _extract_multistep_routes(
    root_key: str,
    species: dict[str, SpeciesNode],
    steps: dict[str, ElementaryStep],
    *,
    max_route_steps: int = 5,
    max_routes: int = 50,
) -> list[dict[str, Any]]:
    """Enumerate top cycle-free kinetic pathways of length ``1..max_route_steps`` from ``root_key``.

    Uses best-first minimax-barrier search ordered by ``(peak_barrier_rel_r0_kcal, n_steps, step_ids)``.
    Because ``peak_barrier_rel_r0_kcal`` is monotonically non-decreasing along any extension,
    emitting popped paths up to ``max_routes`` yields the exact globally lowest-peak-barrier
    cycle-free routes without exponential blowup on dense graphs. Also tracks exact spectator
    co-fragment energy offsets when traversing across ``exact_parity`` dissociation steps.
    """
    max_k = max(0, int(max_route_steps))
    limit = max(0, int(max_routes))
    if max_k == 0 or limit == 0 or root_key not in species:
        return []
    e_r0 = float(species[root_key].energy_eh)
    if not math.isfinite(e_r0):
        return []

    adj: dict[str, list[ElementaryStep]] = {}
    for st in steps.values():
        adj.setdefault(st.source_key, []).append(st)
    for out_list in adj.values():
        out_list.sort(key=lambda s: (float(s.barrier_fwd_kcal), s.step_id))

    HeapEntry = tuple[
        float,
        int,
        tuple[str, ...],
        tuple[str, ...],
        tuple[float, ...],
        tuple[float, ...],
        str,
        float,
        tuple[str, ...],
        bool,
        str,
        frozenset[str],
    ]
    pq: list[HeapEntry] = []

    def _push_edge(
        cur_peak: float,
        step_ids: tuple[str, ...],
        sp_keys: tuple[str, ...],
        step_bars: tuple[float, ...],
        ts_rels: tuple[float, ...],
        offset_eh: float,
        cofrags: tuple[str, ...],
        has_dissoc: bool,
        visited: frozenset[str],
        st: ElementaryStep,
    ) -> None:
        tgt = st.target_key
        if tgt in visited or st.step_id in step_ids:
            return
        if not math.isfinite(float(st.ts_energy_eh)):
            return
        ts_rel = float((float(st.ts_energy_eh) + offset_eh - e_r0) * HARTREE_TO_KCAL_MOL)
        if not math.isfinite(ts_rel):
            return
        new_peak = ts_rel if not step_ids else float(max(cur_peak, ts_rel))
        st_dissoc = bool(getattr(st, "is_dissociation", False))
        heapq.heappush(
            pq,
            (
                new_peak,
                len(step_ids) + 1,
                step_ids + (st.step_id,),
                sp_keys + (tgt,),
                step_bars + (float(st.barrier_fwd_kcal),),
                ts_rels + (ts_rel,),
                tgt,
                offset_eh,
                cofrags,
                has_dissoc or st_dissoc,
                st.step_id,
                visited | {tgt},
            ),
        )

    for s1 in adj.get(root_key, []):
        _push_edge(
            float("-inf"),
            (),
            (root_key,),
            (),
            (),
            0.0,
            (),
            False,
            frozenset({root_key}),
            s1,
        )

    routes: list[dict[str, Any]] = []
    max_expansions = max(20_000, limit * 500)
    expansions = 0

    while pq and len(routes) < limit and expansions < max_expansions:
        expansions += 1
        (
            peak_kcal,
            n_steps,
            step_ids,
            sp_keys,
            step_bars,
            ts_rels,
            cur_key,
            cur_offset_eh,
            cofrags,
            has_dissoc,
            last_step_id,
            visited,
        ) = heapq.heappop(pq)

        last_st = steps[last_step_id]
        tgt_node = species.get(cur_key)
        e_tgt = float(tgt_node.energy_eh) if tgt_node is not None else float(last_st.p_energy_eh)
        net_rxn_kcal = float((e_tgt + cur_offset_eh - e_r0) * HARTREE_TO_KCAL_MOL)

        route: dict[str, Any] = {
            "n_steps": int(n_steps),
            "step_ids": list(step_ids),
            "species_keys": list(sp_keys),
            "max_barrier_kcal": float(peak_kcal),
            "peak_barrier_rel_r0_kcal": float(peak_kcal),
            "step_barriers_kcal": list(step_bars),
            "ts_energies_rel_r0_kcal": list(ts_rels),
            "net_reaction_energy_kcal": net_rxn_kcal,
            "cofragment_keys": list(cofrags),
            "contains_dissociation": bool(has_dissoc),
        }
        if n_steps == 2:
            route["ts2_rel_root_kcal"] = float(ts_rels[1])
        routes.append(route)

        if n_steps >= max_k or len(routes) >= limit:
            continue

        # Standard continuation from cur_key (same stoichiometry)
        for nxt in adj.get(cur_key, []):
            _push_edge(
                peak_kcal,
                step_ids,
                sp_keys,
                step_bars,
                ts_rels,
                cur_offset_eh,
                cofrags,
                has_dissoc,
                visited,
                nxt,
            )

        # Dissociation fragment continuation: step directly into expanded exact-parity fragments
        # with exact accumulated co-fragment spectator energies (no duplicate terminal 1-step emission).
        if (
            bool(getattr(last_st, "is_dissociation", False))
            and str(getattr(last_st, "spin_assignment_status", "")) == "exact_parity"
        ):
            f_keys: list[str] = list(getattr(last_st, "fragment_keys", []))
            f_energies: list[float] = list(getattr(last_st, "fragment_energies_eh", []))
            for f_idx, fk in enumerate(f_keys):
                if fk in visited or fk not in adj:
                    continue
                if len(f_energies) == len(f_keys) and all(math.isfinite(float(ef)) for ef in f_energies):
                    f_offset = cur_offset_eh + sum(
                        float(f_energies[j]) for j in range(len(f_energies)) if j != f_idx
                    )
                else:
                    f_node = species.get(fk)
                    if f_node is None or (not math.isfinite(float(f_node.cofragment_energy_offset_eh))):
                        continue
                    f_offset = float(f_node.cofragment_energy_offset_eh)
                new_cofrags = cofrags + tuple(f_keys[j] for j in range(len(f_keys)) if j != f_idx)
                sp_keys_via_frag = sp_keys[:-1] + (fk,)
                for nxt in adj.get(fk, []):
                    _push_edge(
                        peak_kcal,
                        step_ids,
                        sp_keys_via_frag,
                        step_bars,
                        ts_rels,
                        f_offset,
                        new_cofrags,
                        True,
                        visited | {fk},
                        nxt,
                    )

    routes.sort(key=lambda r: (r["peak_barrier_rel_r0_kcal"], r["n_steps"], r["step_ids"]))
    return routes[:limit]


extract_multistep_routes = _extract_multistep_routes


# ---------------------------------------------------------------------------
# Strict root-reachable certified subgraph (PR #16)
# ---------------------------------------------------------------------------
def _cert_field(cert: DFTFullCertification | Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    if cert is None:
        return default
    if isinstance(cert, Mapping):
        return cert.get(key, default)
    return getattr(cert, key, default)


def _normalize_cert_map(
    cert_rows_by_step_id: Mapping[str, DFTFullCertification | Mapping[str, Any]]
    | Sequence[DFTFullCertification | Mapping[str, Any]]
    | None,
) -> dict[str, DFTFullCertification | Mapping[str, Any]] | None:
    if cert_rows_by_step_id is None:
        return None
    if isinstance(cert_rows_by_step_id, Mapping):
        return {str(k): v for k, v in cert_rows_by_step_id.items()}
    out: dict[str, DFTFullCertification | Mapping[str, Any]] = {}
    for row in cert_rows_by_step_id:
        sid = _cert_field(row, "step_id")
        if sid is None:
            raise ValueError("Each certification row in cert_rows_by_step_id must include 'step_id'.")
        out[str(sid)] = row
    return out


def compute_root_reachable_strict_subgraph(
    steps: Mapping[str, ElementaryStep | Mapping[str, Any]] | Sequence[ElementaryStep | Mapping[str, Any]],
    root_key: str,
    cert_rows_by_step_id: Mapping[str, DFTFullCertification | Mapping[str, Any]]
    | Sequence[DFTFullCertification | Mapping[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """BFS-traverse ONLY strictly certified edges starting from ``root_key``.

    An edge is treated as strictly certified iff its certification record has
    ``passed_full_certification=True`` and ``curvature_unconfirmed=False``. Rerouted-only
    edges (``rerouted_certified=True, passed_full_certification=False``) and uncertified
    edges are excluded.

    Explicitly reports ``root_disconnected`` and ``root_incident_all_failed`` whenever
    root-incident edges fail certification (e.g., 0 strictly certified steps reachable
    from root even when disconnected downstream edges pass, as surfaced by PR #16).
    """
    root_k = str(root_key)
    cert_map = _normalize_cert_map(cert_rows_by_step_id)

    if isinstance(steps, Mapping):
        raw_items: Iterable[Any] = steps.values()
    else:
        raw_items = steps

    norm_steps: list[dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, ElementaryStep):
            sid = str(item.step_id)
            src = str(item.source_key)
            tgt = str(item.target_key)
            ch = str(item.channel_key)
            is_dissoc = bool(item.is_dissociation)
            spin_status = str(item.spin_assignment_status)
            frag_keys = [str(k) for k in item.fragment_keys if k]
            cert_obj = cert_map.get(sid) if cert_map is not None else None
        elif isinstance(item, Mapping):
            sid = str(item["step_id"])
            src = str(item.get("source_key", item.get("r_key", "")))
            tgt = str(item.get("target_key", item.get("p_key", "")))
            ch = str(item.get("channel_key", ""))
            is_dissoc = bool(item.get("is_dissociation", False))
            spin_status = str(item.get("spin_assignment_status", ""))
            raw_fks = item.get("fragment_keys") or []
            frag_keys = [str(k) for k in raw_fks if k]
            cert_obj = cert_map.get(sid) if cert_map is not None else item
        else:
            raise TypeError(f"Unsupported step entry type {type(item).__name__}")

        passed_strict = bool(_cert_field(cert_obj, "passed_full_certification", False))
        curv_unconf = bool(_cert_field(cert_obj, "curvature_unconfirmed", False))
        is_strict = bool(passed_strict and (not curv_unconf))
        fail_reason = _cert_field(cert_obj, "failure_reason", None)
        if (not is_strict) and fail_reason is None:
            fail_reason = "curvature_unconfirmed" if curv_unconf else "not_certified"
        nu2_raw = _cert_field(cert_obj, "ts_nu2_cm1", None)
        nu2_val = float(nu2_raw) if (nu2_raw is not None and math.isfinite(float(nu2_raw))) else None

        norm_steps.append(
            {
                "step_id": sid,
                "source_key": src,
                "target_key": tgt,
                "channel_key": ch,
                "is_dissociation": is_dissoc,
                "spin_assignment_status": spin_status,
                "fragment_keys": frag_keys,
                "passed_full_certification": passed_strict,
                "curvature_unconfirmed": curv_unconf,
                "strict_certified": is_strict,
                "failure_reason": fail_reason,
                "ts_nu2_cm1": nu2_val,
            }
        )

    strict_steps = [s for s in norm_steps if s["strict_certified"]]
    adj_strict: dict[str, list[dict[str, Any]]] = {}
    for s in strict_steps:
        adj_strict.setdefault(s["source_key"], []).append(s)

    node_depths: dict[str, int] = {root_k: 0}
    queue: deque[str] = deque([root_k])
    while queue:
        u = queue.popleft()
        d_u = node_depths[u]
        for edge in adj_strict.get(u, []):
            v = edge["target_key"]
            if v not in node_depths:
                node_depths[v] = d_u + 1
                queue.append(v)
            if edge["is_dissociation"] and edge["spin_assignment_status"] == "exact_parity":
                for fk in edge["fragment_keys"]:
                    if fk and (not fk.startswith("unassigned:")) and fk not in node_depths:
                        node_depths[fk] = d_u + 1
                        queue.append(fk)

    reachable_steps: list[dict[str, Any]] = []
    unreachable_strict_step_ids: list[str] = []
    for s in strict_steps:
        if s["source_key"] in node_depths:
            reachable_steps.append(
                {
                    "step_id": s["step_id"],
                    "source_key": s["source_key"],
                    "target_key": s["target_key"],
                    "channel_key": s["channel_key"],
                    "depth": int(node_depths[s["source_key"]] + 1),
                }
            )
        else:
            unreachable_strict_step_ids.append(s["step_id"])

    reachable_steps.sort(key=lambda r: (r["depth"], r["step_id"]))
    reachable_nodes = sorted(node_depths.keys(), key=lambda k: (node_depths[k], k))
    max_depth = int(max(node_depths.values())) if node_depths else 0

    root_outgoing = [s for s in norm_steps if s["source_key"] == root_k]
    root_outgoing_strict = [s for s in root_outgoing if s["strict_certified"]]
    root_incident = [s for s in norm_steps if root_k in (s["source_key"], s["target_key"])]
    root_incident_failed = [
        {
            "step_id": s["step_id"],
            "source_key": s["source_key"],
            "target_key": s["target_key"],
            "failure_reason": s["failure_reason"],
            "ts_nu2_cm1": s["ts_nu2_cm1"],
            "passed_full_certification": s["passed_full_certification"],
            "curvature_unconfirmed": s["curvature_unconfirmed"],
        }
        for s in root_incident
        if not s["strict_certified"]
    ]
    root_disconnected = len(reachable_steps) == 0
    root_incident_all_failed = bool(len(root_incident) > 0 and len(root_incident_failed) == len(root_incident))

    warning: str | None = None
    if root_incident_all_failed:
        warning = (
            f"All {len(root_incident)} root-incident edge(s) for {root_k} failed strict "
            f"certification; 0 of {len(strict_steps)} strictly certified step(s) are reachable from root."
        )
    elif root_disconnected and len(strict_steps) > 0:
        warning = (
            f"0 of {len(strict_steps)} strictly certified step(s) are reachable from root {root_k} "
            f"(no strictly certified outgoing root edges)."
        )

    return {
        "root_species_key": root_k,
        "n_total_steps": int(len(norm_steps)),
        "n_strict_steps_total": int(len(strict_steps)),
        "n_strict_steps_reachable_from_root": int(len(reachable_steps)),
        "n_strict_steps_unreachable_from_root": int(len(unreachable_strict_step_ids)),
        "reachable_step_ids": [r["step_id"] for r in reachable_steps],
        "unreachable_strict_step_ids": unreachable_strict_step_ids,
        "reachable_steps": reachable_steps,
        "reachable_nodes": reachable_nodes,
        "node_depths": dict(node_depths),
        "max_reachable_depth": max_depth,
        "root_disconnected": root_disconnected,
        "root_outgoing_total": int(len(root_outgoing)),
        "root_outgoing_strict_count": int(len(root_outgoing_strict)),
        "root_incident_total": int(len(root_incident)),
        "root_incident_failed_count": int(len(root_incident_failed)),
        "root_incident_all_failed": root_incident_all_failed,
        "root_incident_failed_steps": root_incident_failed,
        "warning": warning,
    }


# ---------------------------------------------------------------------------
# Harmonic Eyring electronic-barrier rate estimate (explicitly NOT RRKM)
# ---------------------------------------------------------------------------
def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _extract_step_records_for_eyring(
    crn_result: CRNResult | dict[str, Any],
) -> tuple[str | None, list[dict[str, Any]], dict[str, float]]:
    if isinstance(crn_result, CRNResult):
        root_key = crn_result.root_species_key
        species_energies = {
            str(k): float(node.energy_eh)
            for k, node in crn_result.species.items()
            if math.isfinite(float(node.energy_eh))
        }
        rows = [
            {
                "step_id": st.step_id,
                "source_key": st.source_key,
                "target_key": st.target_key,
                "channel_key": st.channel_key,
                "barrier_fwd_kcal": float(st.barrier_fwd_kcal),
                "ts_energy_eh": _opt_finite_float(st.ts_energy_eh),
                "r_energy_eh": _opt_finite_float(st.r_energy_eh),
                "protocol_signature": None,
            }
            for st in crn_result.steps.values()
        ]
        return root_key, rows, species_energies

    if not isinstance(crn_result, dict):
        raise TypeError(f"Expected CRNResult or dict, got {type(crn_result).__name__}")
    root_raw = crn_result.get("root_species_key")
    root_key = str(root_raw) if root_raw is not None else None
    species_energies: dict[str, float] = {}
    species_raw = crn_result.get("species")
    if isinstance(species_raw, Mapping):
        for sk, s_val in species_raw.items():
            e_s = (
                _opt_finite_float(s_val.energy_eh)
                if isinstance(s_val, SpeciesNode)
                else (_opt_finite_float(s_val.get("energy_eh")) if isinstance(s_val, Mapping) else None)
            )
            if e_s is not None:
                species_energies[str(sk)] = e_s

    steps_raw = crn_result.get("steps", {})
    iter_steps: Iterable[Any]
    if isinstance(steps_raw, dict):
        iter_steps = steps_raw.values()
    elif isinstance(steps_raw, list):
        iter_steps = steps_raw
    else:
        raise ValueError("crn_result['steps'] must be a dict or list")

    rows = []
    for item in iter_steps:
        if isinstance(item, ElementaryStep):
            rows.append(
                {
                    "step_id": item.step_id,
                    "source_key": item.source_key,
                    "target_key": item.target_key,
                    "channel_key": item.channel_key,
                    "barrier_fwd_kcal": float(item.barrier_fwd_kcal),
                    "ts_energy_eh": _opt_finite_float(item.ts_energy_eh),
                    "r_energy_eh": _opt_finite_float(item.r_energy_eh),
                    "protocol_signature": None,
                }
            )
        elif isinstance(item, dict):
            ea_val = None
            for _ea_key in ("barrier_fwd_kcal", "dft_barrier_fwd_kcal", "gfn2_barrier_fwd_kcal"):
                if item.get(_ea_key) is not None:
                    ea_val = item.get(_ea_key)
                    break
            r_e_raw = item.get("r_dft_energy_eh")
            if r_e_raw is None:
                r_e_raw = item.get("r_energy_eh")
            r_e = _opt_finite_float(r_e_raw)
            ts_e = _opt_finite_float(item.get("ts_energy_eh"))
            rows.append(
                {
                    "step_id": str(item["step_id"]),
                    "source_key": str(item.get("source_key", item.get("r_key", ""))),
                    "target_key": str(item.get("target_key", item.get("p_key", ""))),
                    "channel_key": str(item.get("channel_key", "")),
                    "barrier_fwd_kcal": float(ea_val) if ea_val is not None else float("nan"),
                    "ts_energy_eh": ts_e,
                    "r_energy_eh": r_e,
                    "protocol_signature": item.get("protocol_signature"),
                }
            )
        else:
            raise TypeError(f"Unsupported step entry type {type(item).__name__}")
    return root_key, rows, species_energies


def _logsumexp_fractions(ln_weights: list[float]) -> tuple[list[float], float]:
    """Return ``(normalized_fractions, log_sum_exp)`` stably without float64 underflow."""
    if not ln_weights:
        return [], float("-inf")
    max_ln = max(ln_weights)
    lse = max_ln + math.log(sum(math.exp(lw - max_ln) for lw in ln_weights))
    fracs = [math.exp(lw - lse) if (lw - lse) > _EXP_UNDERFLOW_LN else 0.0 for lw in ln_weights]
    return fracs, lse


def compute_eyring_branching(
    crn_result: CRNResult | dict[str, Any],
    temperatures_k: Sequence[float] = (298.15, 600.0, 1000.0),
    *,
    reference_mode: str = "common_reactant",
    common_reactant_energy_eh: float | Mapping[str, float] | None = None,
    local_ref_divergence_warn_kcal: float = 0.5,
) -> dict[str, Any]:
    """Compute harmonic Eyring electronic-barrier rates and log-sum-exp branching fractions.

    Uses ``k(T) = (k_B * T / h) * exp(-max(E_a, 0.0) / (R * T))`` with exact log-sum-exp
    normalization so float64 underflow at low ``T`` / high ``E_a`` never yields ``0/0`` ``NaN``.
    Explicitly labeled ``rate_model = "eyring_electronic_barrier_no_zpe_no_entropy"`` (NOT RRKM).

    Energy-reference contract (PR #16):
    - ``reference_mode="common_reactant"`` (default): when all competing channels out of a
      source species carry finite ``ts_energy_eh`` (under compatible protocol signatures),
      evaluates barriers against a **common reactant-state energy reference**
      (``common_reactant_energy_eh`` if supplied, else ``min(r_energy_eh)`` across edges of
      that source, else ``species[source_key].energy_eh``; if no reactant reference energy
      is available, uses direct ``E_TS`` Boltzmann weights). Falls back cleanly to per-edge
      ``barrier_fwd_kcal`` when ``ts_energy_eh`` is absent.
    - ``reference_mode="local_barrier"``: uses per-edge ``barrier_fwd_kcal`` as primary
      while still computing ``local_ref_divergence_kcal`` and common-reference sensitivity.
    - Whenever per-edge local reactant energies for a shared source species differ by more
      than ``local_ref_divergence_warn_kcal`` (default 0.5 kcal/mol), emits an explicit
      ``local_ref_divergence_kcal`` warning and reports the branching shift vs local barriers.
    """
    if not isinstance(reference_mode, str) or not reference_mode.strip():
        raise ValueError(
            f"Unknown reference_mode {reference_mode!r}; expected 'common_reactant' or 'local_barrier'."
        )
    ref_mode = reference_mode.lower().strip()
    if ref_mode not in VALID_EYRING_REFERENCE_MODES:
        raise ValueError(
            f"Unknown reference_mode {reference_mode!r}; expected 'common_reactant' or 'local_barrier'."
        )
    ref_policy = build_eyring_reference_state_policy(
        ref_mode,
        local_ref_divergence_warn_kcal=float(local_ref_divergence_warn_kcal),
    )
    temps = [float(t) for t in temperatures_k]
    for t in temps:
        if (not math.isfinite(t)) or t <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0 K, got {t!r}")

    root_key, rows, species_energies = _extract_step_records_for_eyring(crn_result)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_source.setdefault(row["source_key"], []).append(row)

    scalar_common_ref_eh: float | None = None
    if common_reactant_energy_eh is not None and not isinstance(common_reactant_energy_eh, Mapping):
        if isinstance(common_reactant_energy_eh, bool):
            raise ValueError("common_reactant_energy_eh must be a finite float or Mapping[str, float], not bool.")
        scalar_common_ref_eh = _opt_finite_float(common_reactant_energy_eh)
        if scalar_common_ref_eh is None:
            raise ValueError(f"common_reactant_energy_eh must be finite, got {common_reactant_energy_eh!r}")
        if len(by_source) > 1 and (root_key is None or root_key not in by_source):
            raise ValueError(
                "Scalar common_reactant_energy_eh is ambiguous across multiple source species "
                "without a matching root_key; pass a Mapping[str, float] keyed by source_key."
            )

    def _resolve_common_ref_energy(sp_key: str, ch_rows: list[dict[str, Any]]) -> float | None:
        if isinstance(common_reactant_energy_eh, Mapping):
            if sp_key in common_reactant_energy_eh:
                val = _opt_finite_float(common_reactant_energy_eh[sp_key])
                if val is not None:
                    return val
        elif scalar_common_ref_eh is not None:
            if len(by_source) <= 1 or (root_key is not None and sp_key == root_key):
                return scalar_common_ref_eh
        r_es = [r["r_energy_eh"] for r in ch_rows if r["r_energy_eh"] is not None]
        if r_es:
            return float(min(r_es))
        if sp_key in species_energies:
            return float(species_energies[sp_key])
        return None

    by_temp: dict[str, dict[str, Any]] = {}
    root_summary: dict[str, dict[str, float]] = {}
    all_warnings: list[str] = []
    seen_warnings: set[str] = set()

    for t in temps:
        t_label = f"{t:.2f}"
        rt = R_KCAL_MOL_K * t
        ln_pref = math.log(KB_OVER_H_S_PER_K * t)
        src_block: dict[str, dict[str, Any]] = {}

        for sp_key in sorted(by_source.keys()):
            ch_rows = by_source[sp_key]

            # Check local reactant energy divergence across edges sharing sp_key
            r_es = [float(r["r_energy_eh"]) for r in ch_rows if r["r_energy_eh"] is not None]
            local_ref_div_kcal = (
                float((max(r_es) - min(r_es)) * HARTREE_TO_KCAL_MOL) if len(r_es) >= 2 else 0.0
            )
            local_ref_div_warn = bool(local_ref_div_kcal > float(local_ref_divergence_warn_kcal))

            # Guard against comparing raw TS energies across different QC protocols
            raw_protos = [r.get("protocol_signature") for r in ch_rows]
            has_any_proto = any(p is not None for p in raw_protos)
            has_missing_proto = any(p is None for p in raw_protos)
            proto_sigs = {
                json.dumps(p, sort_keys=True)
                for p in raw_protos
                if p is not None
            }
            mixed_protocols = bool(len(proto_sigs) > 1 or (has_any_proto and has_missing_proto))

            # Determine whether all rows with usable energy data carry finite ts_energy_eh
            all_have_ts_e = bool(ch_rows) and all(r["ts_energy_eh"] is not None for r in ch_rows)
            ref_e_eh = None if mixed_protocols else _resolve_common_ref_energy(sp_key, ch_rows)

            use_common_ref = bool(
                ref_mode == "common_reactant" and all_have_ts_e and (not mixed_protocols)
            )
            if use_common_ref:
                energy_ref_used = "common_reactant" if ref_e_eh is not None else "direct_ts_boltzmann"
            else:
                energy_ref_used = "local_barrier"

            # Compute local-barrier reference branching fractions (for reporting & sensitivity)
            local_ln_ks: list[tuple[int, float]] = []
            for idx, row in enumerate(ch_rows):
                ea_loc = float(row["barrier_fwd_kcal"])
                if math.isfinite(ea_loc):
                    local_ln_ks.append((idx, ln_pref - max(ea_loc, 0.0) / rt))
            local_frac_by_idx: dict[int, float] = {}
            if local_ln_ks:
                loc_fracs, _ = _logsumexp_fractions([lk for _, lk in local_ln_ks])
                for (idx, _), bf in zip(local_ln_ks, loc_fracs, strict=True):
                    local_frac_by_idx[idx] = bf

            # Compute common-reference branching fractions whenever ts_energy_eh is present on all edges
            common_frac_by_idx: dict[int, float] = {}
            common_ea_by_idx: dict[int, float] = {}
            if all_have_ts_e and (not mixed_protocols):
                if ref_e_eh is not None:
                    common_ln_list: list[tuple[int, float]] = []
                    for idx, row in enumerate(ch_rows):
                        ea_c = float((float(row["ts_energy_eh"]) - ref_e_eh) * HARTREE_TO_KCAL_MOL)
                        common_ea_by_idx[idx] = ea_c
                        common_ln_list.append((idx, ln_pref - max(ea_c, 0.0) / rt))
                    c_fracs, _ = _logsumexp_fractions([lw for _, lw in common_ln_list])
                    for (idx, _), bf in zip(common_ln_list, c_fracs, strict=True):
                        common_frac_by_idx[idx] = bf
                else:
                    min_ts = min(float(r["ts_energy_eh"]) for r in ch_rows)
                    boltz_lns = [
                        (idx, -((float(r["ts_energy_eh"]) - min_ts) * HARTREE_TO_KCAL_MOL) / rt)
                        for idx, r in enumerate(ch_rows)
                    ]
                    c_fracs, _ = _logsumexp_fractions([lw for _, lw in boltz_lns])
                    for (idx, _), bf in zip(boltz_lns, c_fracs, strict=True):
                        common_frac_by_idx[idx] = bf

            # Build per-channel primary results
            computed: list[dict[str, Any]] = []
            valid_ln_ks: list[float] = []
            direct_boltz_valid = 0
            for idx, row in enumerate(ch_rows):
                ea_local = _opt_finite_float(row["barrier_fwd_kcal"])
                ea_common = common_ea_by_idx.get(idx)
                ts_e = row["ts_energy_eh"]
                r_e = row["r_energy_eh"]

                if energy_ref_used == "common_reactant":
                    ea_primary = ea_common
                elif energy_ref_used == "direct_ts_boltzmann":
                    ea_primary = ea_local
                else:
                    ea_primary = ea_local

                if energy_ref_used == "direct_ts_boltzmann":
                    direct_boltz_valid += 1
                    ln_k_val: float | None = None
                    rate_val: float | None = None
                    ea_eff: float | None = None
                    if ea_primary is not None:
                        ea_eff = max(ea_primary, 0.0)
                        ln_k_val = ln_pref - ea_eff / rt
                        rate_val = math.exp(ln_k_val) if ln_k_val > _EXP_UNDERFLOW_LN else 0.0
                    computed.append(
                        {
                            "step_id": row["step_id"],
                            "target_key": row["target_key"],
                            "channel_key": row["channel_key"],
                            "barrier_fwd_kcal": ea_primary,
                            "effective_barrier_kcal": ea_eff,
                            "local_barrier_fwd_kcal": ea_local,
                            "common_ref_barrier_fwd_kcal": None,
                            "ts_energy_eh": ts_e,
                            "r_energy_eh": r_e,
                            "rate_s1": rate_val,
                            "log_rate_s1": ln_k_val,
                            "log10_rate_s1": (ln_k_val / _LN_10) if ln_k_val is not None else None,
                            "branching_fraction": float(common_frac_by_idx.get(idx, 0.0)),
                            "common_ref_branching_fraction": float(common_frac_by_idx.get(idx, 0.0)),
                            "local_branching_fraction": local_frac_by_idx.get(idx),
                            "valid": True,
                        }
                    )
                    continue

                if ea_primary is None or (not math.isfinite(ea_primary)):
                    computed.append(
                        {
                            "step_id": row["step_id"],
                            "target_key": row["target_key"],
                            "channel_key": row["channel_key"],
                            "barrier_fwd_kcal": None,
                            "effective_barrier_kcal": None,
                            "local_barrier_fwd_kcal": ea_local,
                            "common_ref_barrier_fwd_kcal": ea_common,
                            "ts_energy_eh": ts_e,
                            "r_energy_eh": r_e,
                            "rate_s1": None,
                            "log_rate_s1": None,
                            "log10_rate_s1": None,
                            "branching_fraction": 0.0,
                            "common_ref_branching_fraction": common_frac_by_idx.get(idx),
                            "local_branching_fraction": local_frac_by_idx.get(idx),
                            "valid": False,
                        }
                    )
                    continue

                ea_eff = max(ea_primary, 0.0)
                ln_k = ln_pref - ea_eff / rt
                rate_val = math.exp(ln_k) if ln_k > _EXP_UNDERFLOW_LN else 0.0
                valid_ln_ks.append(ln_k)
                computed.append(
                    {
                        "step_id": row["step_id"],
                        "target_key": row["target_key"],
                        "channel_key": row["channel_key"],
                        "barrier_fwd_kcal": ea_primary,
                        "effective_barrier_kcal": ea_eff,
                        "local_barrier_fwd_kcal": ea_local,
                        "common_ref_barrier_fwd_kcal": ea_common,
                        "ts_energy_eh": ts_e,
                        "r_energy_eh": r_e,
                        "rate_s1": rate_val,
                        "log_rate_s1": ln_k,
                        "log10_rate_s1": ln_k / _LN_10,
                        "branching_fraction": 0.0,
                        "common_ref_branching_fraction": common_frac_by_idx.get(idx),
                        "local_branching_fraction": local_frac_by_idx.get(idx),
                        "valid": True,
                    }
                )

            if energy_ref_used == "direct_ts_boltzmann":
                total_rate = None
                total_log10 = None
                n_valid = direct_boltz_valid
            elif valid_ln_ks:
                max_ln = max(valid_ln_ks)
                lse = max_ln + math.log(sum(math.exp(lk - max_ln) for lk in valid_ln_ks))
                total_rate = math.exp(lse) if lse > _EXP_UNDERFLOW_LN else 0.0
                total_log10 = lse / _LN_10
                for entry in computed:
                    if entry["valid"] and entry["log_rate_s1"] is not None:
                        diff = float(entry["log_rate_s1"]) - lse
                        entry["branching_fraction"] = math.exp(diff) if diff > _EXP_UNDERFLOW_LN else 0.0
                n_valid = len(valid_ln_ks)
            else:
                total_rate = 0.0
                total_log10 = None
                n_valid = 0

            shifts = [
                abs(float(e["common_ref_branching_fraction"]) - float(e["local_branching_fraction"]))
                for e in computed
                if e["common_ref_branching_fraction"] is not None and e["local_branching_fraction"] is not None
            ]
            max_shift_vs_local = max(shifts) if shifts else 0.0

            src_warn: str | None = None
            if mixed_protocols:
                src_warn = (
                    f"Source {sp_key}: mixed protocol_signature across competing edges; "
                    f"refusing cross-protocol raw TS energy comparison (using local barriers)."
                )
            elif local_ref_div_warn:
                src_warn = (
                    f"Source {sp_key} at {t_label} K: local reactant energies diverge by "
                    f"{local_ref_div_kcal:.4f} kcal/mol (> {local_ref_divergence_warn_kcal:.4f} kcal/mol); "
                    f"max branching shift vs local-barrier model = {max_shift_vs_local:.4f}."
                )
            if src_warn is not None and src_warn not in seen_warnings:
                seen_warnings.add(src_warn)
                all_warnings.append(src_warn)

            computed.sort(
                key=lambda e: (
                    0 if e["valid"] else 1,
                    -float(e["branching_fraction"]),
                    float(e["barrier_fwd_kcal"]) if e["barrier_fwd_kcal"] is not None else float("inf"),
                    str(e["step_id"]),
                )
            )
            src_block[sp_key] = {
                "total_rate_s1": total_rate,
                "total_log10_rate_s1": total_log10,
                "n_channels": len(computed),
                "n_valid_channels": n_valid,
                "energy_reference_mode_used": energy_ref_used,
                "common_reactant_energy_eh": ref_e_eh,
                "local_ref_divergence_kcal": local_ref_div_kcal,
                "local_ref_divergence_warning": local_ref_div_warn,
                "max_branching_shift_vs_local": max_shift_vs_local,
                "warning": src_warn,
                "channels": computed,
            }

        root_channels = src_block[root_key]["channels"] if (root_key is not None and root_key in src_block) else []
        by_temp[t_label] = {
            "temperature_k": t,
            "by_source": src_block,
            "root_branching": root_channels,
        }
        root_summary[t_label] = {
            str(e["step_id"]): float(e["branching_fraction"]) for e in root_channels if e["valid"]
        }

    any_div_warn = any(
        src_info["local_ref_divergence_warning"]
        for t_info in by_temp.values()
        for src_info in t_info["by_source"].values()
    )

    return {
        "rate_model": EYRING_RATE_MODEL,
        "is_rrkm": False,
        "reference_mode": ref_mode,
        "reference_state_policy": ref_policy,
        "note": (
            "Harmonic Eyring estimate from electronic barriers only: "
            "k(T) = (k_B * T / h) * exp(-max(E_a, 0) / (R * T)). "
            "Compares competing channels out of a shared source species on a common "
            "reactant-state energy reference whenever TS energies are available. "
            "Omits ZPE, thermal corrections, activation entropy, tunneling, and "
            "pressure/microcanonical effects (explicitly NOT RRKM)."
        ),
        "constants": {
            "kb_over_h_s_per_k": KB_OVER_H_S_PER_K,
            "r_kcal_mol_k": R_KCAL_MOL_K,
        },
        "temperatures_k": temps,
        "root_species_key": root_key,
        "any_local_ref_divergence_warning": any_div_warn,
        "warnings": all_warnings,
        "by_temperature_k": by_temp,
        "root_summary": root_summary,
    }


__all__ = [
    "EYRING_RATE_MODEL",
    "KB_OVER_H_S_PER_K",
    "R_KCAL_MOL_K",
    "VALID_EYRING_REFERENCE_MODES",
    "_extract_multistep_routes",
    "build_eyring_reference_state_policy",
    "compute_eyring_branching",
    "compute_root_reachable_strict_subgraph",
    "extract_multistep_routes",
]
