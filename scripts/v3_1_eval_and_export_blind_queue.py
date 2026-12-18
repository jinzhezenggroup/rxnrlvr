#!/usr/bin/env python3
"""V3-1 (#11): Offline/GFN2 evaluation & blinded DFT queue export (strictly 0 DFT calls).

Sub-modes (``--mode``):
- ``dev_curve``: Evaluate ``A (0k)`` + ``15k/30k/45k`` checkpoints on ``dev_hypothesis_radicals.npz``
  (``require_single_ended=True``; refuses paths containing ``blind_test`` unless overridden).
- ``fixed_x0``: Paired fixed-``x0`` direction-seeding control (``evaluate_fixed_x0_direction_control``)
  comparing heuristic seed vs ``D1`` predicted ``v_hat_-`` on identical coordinates in dev.
- ``world_c``: Evaluate frozen final checkpoints (``A, B, C, D0, D1, E, F0, F``) plus optional
  equal-budget ``Classical_SE_GAD`` baseline on ``v3_radical_blind_test.npz`` (``--k-max 4`` default,
  reporting ``K=1, 2, 4`` and ``K=8`` when ``k_max >= 8``), strict total/per-arm call caps, and
  crash-safe atomic per-arm JSON saves (with ``--resume``).
- ``export_queue``: Cluster/deduplicate verified World C candidates by
  ``(reactant_id, canonical_channel_key, Kabsch-aligned refined TS RMSD < 0.05 Å)`` using an
  arm-label-free deterministic ordering, assign deterministic HMAC-SHA256 RFC-4122 v4 UUIDs,
  strip ALL arm/method labels & training metadata, enforce fail-closed blinding assertions, and
  write ``v3_1_blind_dft_queue_anon.json``, ``v3_1_arm_mapping_key.json``, and
  ``v3_1_export_summary.json`` (plus optional ``--out-evidence`` assembly).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import hashlib
import hmac
import json
import math
import multiprocessing as mp
import re
import socket
import subprocess
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rxnrlvr.data import load_records_npz
from rxnrlvr.geometry import covalent_adjacency, kabsch_rmsd, min_interatomic_distance
from rxnrlvr.models.flow import collate_records, extract_coords_and_be
from rxnrlvr.oracles import (
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    PERIODIC_TABLE_ELEMENTS,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.rlvr.metrics import exact_mcnemar_pvalue, paired_wilcoxon_pvalue, wilson_ci
from rxnrlvr.rlvr.trainer import (
    ALL_STATUS_KEYS,
    ARM_DISPLAY_NAMES,
    _extract_canonical_mode_mw,
    _init_verify_worker,
    _make_budget_exhausted_result,
    _worker_gad_single,
    _worker_verify_single,
    evaluate_fixed_x0_direction_control,
    file_sha256,
    is_valid_event_result,
    is_verified_one_r_result,
    load_checkpoint,
    normalize_arm_name,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig, VerificationResult

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_CKPT = Path("/data/lhshen/rxnrlvr/runs/v2_1b/se3d_seed0.pt")
DEFAULT_RUNS_DIR = Path("/data/lhshen/rxnrlvr/runs/v3_1")
DEFAULT_DEV_NPZ = Path("/data/lhshen/rxnrlvr/frozen_v3/dev_hypothesis_radicals.npz")
DEFAULT_BLIND_NPZ = Path("/data/lhshen/rxnrlvr/frozen_v3/v3_radical_blind_test.npz")
DEFAULT_G0_MANIFEST = REPO_ROOT / "manifests" / "v3_radical_splits_v1.json"
DEFAULT_G0_PILOT_G4P = REPO_ROOT / "docs" / "evidence" / "v3_0_cost_pilot_gpu4pyscf.json"
DEFAULT_G0_PILOT_GQC = REPO_ROOT / "docs" / "evidence" / "v3_0_cost_pilot_generativeqc.json"

ALL_ARMS_ORDER: tuple[str, ...] = ("A", "B", "C", "D0", "D1", "E", "F0", "F")
SEGAD_ARM_NAME = "Classical_SE_GAD"

ALLOWED_V3_1_ORACLES: frozenset[str] = frozenset({"tblite_gfn2_xtb", "mock"})
FORBIDDEN_DFT_ORACLES: frozenset[str] = frozenset(
    {
        "pyscf",
        "gpu4pyscf",
        "pyscf_dft",
        "hybrid_dft",
        "track_a",
        "generativeqc",
        "gqc",
        "track_b",
        "gqc_rxn_3c",
        "aimnet2",
        "aimnet2_wb97m_d3",
        "aimnet2_wb97m",
        "aimnet2_rxn",
        "hybrid_aimnet2_tblite",
        "routed_aimnet2_tblite",
    }
)

_UUID_V4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_HEX_KEY_RE = re.compile(r"^(?:chan|graph)_[0-9a-f]{12,64}$")
_WL3_DISPLAY_RE = re.compile(
    r"^WL3:[0-9a-f]{12}(?:,[0-9a-f]{12})*(?: \[B=\[(?:\(\d+, \d+\)(?:, \(\d+, \d+\))*)?\]\|F=\[(?:\(\d+, \d+\)(?:, \(\d+, \d+\))*)?\]\])?$"
)

FORBIDDEN_ANON_KEY_EXACT: frozenset[str] = frozenset(
    {
        "arm",
        "arms",
        "arm_name",
        "arm_display",
        "arm_label",
        "arm_labels",
        "arm_count",
        "arm_counts",
        "n_arms",
        "method",
        "methods",
        "model",
        "models",
        "model_name",
        "checkpoint",
        "ckpt",
        "ckpt_path",
        "policy",
        "source_arm",
        "source_arms",
        "discovered_by",
        "origin",
        "provenance",
        "members",
        "mapping",
        "mapping_key",
        "run_dir",
        "runs_dir",
        "parent_rank",
        "parent_ranks",
        "training",
        "seed",
        "shuffle_seed",
        "oracle_calls_used",
        "search_cost",
        "search_cost_evals",
        "cluster_size",
        "n_duplicates",
        "source_path",
        "source_paths",
    }
)

FORBIDDEN_ANON_KEY_SUBSTRINGS: tuple[str, ...] = (
    "arm",
    "ckpt",
    "checkpoint",
    "method",
    "model",
    "policy",
    "provenance",
    "source_",
    "segad",
    "se_gad",
    "grpo",
    "distill",
    "factorized",
    "mapping",
    "shuffle",
)

FORBIDDEN_ANON_VALUE_TOKENS: tuple[str, ...] = (
    "arm_a",
    "arm_b",
    "arm_c",
    "arm_d",
    "arm_d0",
    "arm_d1",
    "arm_e",
    "arm_f",
    "arm_f0",
    "frozen_sft",
    "pure_grpo",
    "onpolicy_grpo",
    "on_policy_grpo",
    "raw_distill",
    "search_distill",
    "physics_search",
    "classical_se_gad",
    "classical-se-gad",
    "classical se-gad",
    "segad",
    "se_gad",
    "se-gad",
    "factorized",
    "norl",
    "no_rl",
    "flow_grpo",
    "flow-grpo",
    "se3d_seed",
    "se-rlvr",
    "se_rlvr",
    "hybrid_grpo",
    "hybrid_control",
    "mode_head",
    "checkpoint",
    "ckpt_",
    "rxnrlvr",
    "v3_1/arm",
    "world_c_arm",
    "arm_mapping",
    "sft_baseline",
    "rlvr",
    "grpo",
    "distill",
)

_SHORT_ARM_BOUNDARY_RE = re.compile(
    r"(?:^|[^a-z0-9])(arm[\s_-]*(?:a|b|c|d0?|d1|e|f0?)|d0|d1|f0|sft|gad)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_SINGLE_ARM_LETTER_RE = re.compile(r"^[ABCDEF]$")


# ---------------------------------------------------------------------------
# Shared self-contained utilities (zero sys.path coupling, .git-free safe)
# ---------------------------------------------------------------------------


def validate_online_oracle_name(name: str) -> str:
    """Strictly allow only ``tblite_gfn2_xtb`` or ``mock``; explicitly reject any DFT/auditor oracle."""
    key = name.strip().lower()
    if key in FORBIDDEN_DFT_ORACLES or "dft" in key or "pyscf" in key or "generativeqc" in key or "gqc" in key:
        raise ValueError(
            f"Issue #11 forbids DFT / black-box auditor oracle {name!r} during V3-1 evaluation "
            "(strictly 0 DFT calls allowed). Use --oracle tblite_gfn2_xtb or --oracle mock."
        )
    if key not in ALLOWED_V3_1_ORACLES:
        raise ValueError(f"Unsupported V3-1 oracle {name!r}. Allowed: {sorted(ALLOWED_V3_1_ORACLES)}.")
    return key


class ReactantOnlyMultiMockOracle(QuantumOracle):
    """Lightweight E(3)-invariant analytical double-well mock oracle for offline pipeline tests."""

    name = "v3_1_mock"
    capabilities = OracleCapabilities(
        name="v3_1_mock",
        supported_elements=PERIODIC_TABLE_ELEMENTS,
        supports_open_shell=True,
        supports_charged=True,
        supports_electronic_features=False,
        variational_forces=True,
        fd_verified_max_err_eh_bohr=1.0e-7,
        is_non_circular_auditor=False,
        engine_track="mock",
    )

    def __init__(self, reference_reactants: list[tuple[np.ndarray, np.ndarray]] | None = None) -> None:
        self._wells: dict[tuple[int, tuple[int, ...]], HarmonicSaddleMockOracle] = {}
        self.total_calls: int = 0
        for z, r_coords in reference_reactants or []:
            self._register_reactant(z, r_coords)

    def _register_reactant(self, z: np.ndarray, r_coords: np.ndarray) -> HarmonicSaddleMockOracle:
        z_arr = np.asarray(z, dtype=np.int32)
        key = (int(len(z_arr)), tuple(int(v) for v in z_arr.tolist()))
        if key in self._wells:
            return self._wells[key]
        r_c = np.asarray(r_coords, dtype=np.float64).copy()
        r_c -= r_c.mean(axis=0, keepdims=True)
        adj = covalent_adjacency(z_arr, r_c)
        n = len(z_arr)
        p_c = r_c.copy()
        bond_pair: tuple[int, int] | None = None
        for i in range(n):
            for j in range(i + 1, n):
                if adj[i, j]:
                    bond_pair = (i, j)
                    break
            if bond_pair is not None:
                break
        if bond_pair is not None:
            i, j = bond_pair
            vec = r_c[j] - r_c[i]
            nrm = float(np.linalg.norm(vec))
            u = vec / nrm if nrm > 1.0e-6 else np.array([1.0, 0.0, 0.0])
            p_c[j] += 1.45 * u
        elif n >= 2:
            p_c[1, 0] += 1.45
        p_c -= p_c.mean(axis=0, keepdims=True)
        ts_c = 0.5 * (r_c + p_c)
        ts_c -= ts_c.mean(axis=0, keepdims=True)
        well = HarmonicSaddleMockOracle(r_c, ts_c, p_c)
        self._wells[key] = well
        return well

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
        want_electronic: bool = False,
    ) -> OracleBatchResult:
        _ = want_electronic
        n_m = len(molecules)
        self.total_calls += n_m
        energies = np.zeros(n_m, dtype=np.float64)
        converged = np.zeros(n_m, dtype=bool)
        s2_exp = np.zeros(n_m, dtype=np.float64)
        forces: list[np.ndarray] | None = [] if want_forces else None
        for idx, mol in enumerate(molecules):
            key = (mol.n_atoms, tuple(int(v) for v in mol.atomic_numbers.tolist()))
            well = self._wells.get(key) or self._register_reactant(mol.atomic_numbers, mol.coords_ang)
            sub = well.evaluate_batch([mol], want_forces=want_forces)
            energies[idx] = float(sub.energies_eh[0])
            converged[idx] = bool(sub.converged[0])
            s2_exp[idx] = float(mol.exact_s2)
            if forces is not None:
                if sub.forces_eh_bohr is not None:
                    forces.append(np.asarray(sub.forces_eh_bohr[0], dtype=np.float64))
                else:
                    forces.append(np.zeros((mol.n_atoms, 3), dtype=np.float64))
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces,
            converged=converged,
            s2_expectation=s2_exp,
            calls_consumed=n_m,
        )


def build_v3_1_oracle(
    name: str,
    reference_reactants: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> QuantumOracle:
    """Construct validated online V3-1 oracle (``tblite_gfn2_xtb`` or ``mock`` only)."""
    key = validate_online_oracle_name(name)
    if key == "mock":
        return ReactantOnlyMultiMockOracle(reference_reactants=reference_reactants)
    oracle = build_oracle(key)
    if bool(oracle.capabilities.is_non_circular_auditor):
        raise ValueError(f"Refusing non-circular auditor oracle {name!r} in V3-1 evaluation.")
    return oracle


def verify_gate_v3_g0_passed(
    *,
    manifest_path: Path,
    pilot_gpu4pyscf_path: Path,
    pilot_generativeqc_path: Path,
) -> dict[str, Any]:
    """Fail-closed Gate V3-G0 pre-check required before launching any real #11 evaluation job."""
    failures: list[str] = []
    info: dict[str, Any] = {
        "checked": True,
        "manifest_path": str(manifest_path),
        "pilot_gpu4pyscf_path": str(pilot_gpu4pyscf_path),
        "pilot_generativeqc_path": str(pilot_generativeqc_path),
    }
    for label, p in (
        ("manifest", manifest_path),
        ("pilot_gpu4pyscf", pilot_gpu4pyscf_path),
        ("pilot_generativeqc", pilot_generativeqc_path),
    ):
        if not p.is_file():
            failures.append(f"missing {label}: {p}")
            continue
        info[f"{label}_sha256"] = file_sha256(p)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"unreadable JSON for {label} ({p}): {exc}")
            continue
        if not isinstance(data, dict):
            failures.append(f"{label} ({p}) is not a JSON object")
            continue
        if label == "manifest":
            if data.get("gate_v3_g0_data_pass") is not True:
                failures.append(f"manifest gate_v3_g0_data_pass is not True ({data.get('gate_v3_g0_data_pass')!r})")
            if bool(data.get("dry_run")):
                failures.append(f"manifest ({p}) has dry_run={data.get('dry_run')!r} (must be a formal frozen split)")
            for audit_key in ("four_way_zero_overlap_audit", "reloaded_four_way_audit"):
                audit = data.get(audit_key)
                if audit is not None:
                    if not isinstance(audit, dict) or audit.get("zero_leakage_pass") is not True:
                        failures.append(f"manifest {audit_key}.zero_leakage_pass is not True")
        else:
            if bool(data.get("capability_aborted")):
                failures.append(f"{label} ({p}) has top-level capability_aborted={data.get('capability_aborted')!r}")
            stages = data.get("stages")
            if not isinstance(stages, dict) or not stages:
                failures.append(f"{label} ({p}) has empty/missing 'stages' section")
            else:
                for extra_name, extra_val in stages.items():
                    if isinstance(extra_val, dict) and bool(extra_val.get("capability_aborted")) and extra_name not in ("fd", "hessian", "cost_pilot"):
                        failures.append(f"{label} stage '{extra_name}' has capability_aborted={extra_val.get('capability_aborted')!r}")
                for st_name in ("fd", "hessian", "cost_pilot"):
                    st_val = stages.get(st_name)
                    if not isinstance(st_val, dict):
                        failures.append(f"{label} ({p}) missing required stage '{st_name}'")
                        continue
                    if bool(st_val.get("capability_aborted")):
                        failures.append(f"{label} stage '{st_name}' has capability_aborted={st_val.get('capability_aborted')!r}")
                    if bool(st_val.get("budget_exhausted")):
                        failures.append(f"{label} stage '{st_name}' has budget_exhausted={st_val.get('budget_exhausted')!r}")
                fd = stages.get("fd")
                if isinstance(fd, dict) and fd.get("pass") is not True:
                    failures.append(f"{label} stage 'fd' did not pass (pass={fd.get('pass')!r})")
                hess = stages.get("hessian")
                if isinstance(hess, dict):
                    an_ok = hess.get("analytic_2cm1_gate_pass") is True
                    l_checks = hess.get("lanczos_checks")
                    lan_ok = (
                        isinstance(l_checks, list)
                        and len(l_checks) > 0
                        and all(isinstance(c, dict) and c.get("passes_5cm1_gate") is True for c in l_checks)
                    )
                    if not (an_ok or lan_ok):
                        failures.append(
                            f"{label} stage 'hessian' failed (neither analytic_2cm1_gate_pass nor lanczos_checks passed)"
                        )
                cp = stages.get("cost_pilot")
                if isinstance(cp, dict):
                    n_att = int(cp.get("n_attempted", 0) or 0)
                    n_pas = int(cp.get("n_passed", 0) or 0)
                    if n_att <= 0 or n_pas <= 0:
                        failures.append(
                            f"{label} stage 'cost_pilot' did not certify any candidate (n_passed={n_pas}, n_attempted={n_att})"
                        )
    if failures:
        raise RuntimeError(
            "Gate V3-G0 pre-check FAILED (refusing to start #11 eval; pass --skip-g0-check ONLY for unit tests/mocks):\n"
            + "\n".join(f"  - {f}" for f in failures)
        )
    info["passed"] = True
    return info


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _safe_git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(dev_arg)


def _safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()) or "item"


def _derive_eval_seed(base_seed: int, label: str) -> int:
    """Position-independent deterministic 31-bit seed keyed by ``(base_seed, label)``."""
    digest = hashlib.sha256(f"v3_1_eval_seed:{int(base_seed)}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _shannon_entropy_nats(counts: dict[Any, int]) -> float:
    total = sum(int(v) for v in counts.values() if v > 0)
    if total <= 0:
        return 0.0
    ent = 0.0
    for v in counts.values():
        if v > 0:
            p = float(v) / float(total)
            ent -= p * math.log(p)
    return float(ent)


def _delta_b_signature(delta_b: np.ndarray | None) -> str:
    if delta_b is None:
        return "none"
    arr = np.asarray(delta_b, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or not np.all(np.isfinite(arr)):
        return "invalid"
    n = arr.shape[0]
    edits: list[str] = []
    for i in range(n):
        for j in range(i + 1, n):
            val = float(arr[i, j])
            if abs(val) >= 0.5:
                q = int(round(val * 2.0))  # half-order quantization
                if q != 0:
                    edits.append(f"{i}-{j}:{q:+d}")
    return "|".join(edits) if edits else "noop"


def _k_reporting_list(k_max: int) -> list[int]:
    ks = [k for k in (1, 2, 4, 8, 16, 32) if k <= k_max]
    if k_max not in ks:
        ks.append(k_max)
    return sorted(ks)


def _load_strict_single_ended(npz_path: Path, *, forbid_blind_name: bool = False) -> tuple[list[Any], str]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Dataset NPZ not found: {npz_path}")
    if forbid_blind_name:
        for cand_str in (str(npz_path).lower(), str(npz_path.resolve()).lower()):
            if "blind_test" in cand_str or "bh9_04_external_ood" in cand_str:
                raise ValueError(
                    f"Refusing to run dev-only evaluation on blind-test/OOD path {npz_path!s} (resolved: {npz_path.resolve()!s}). "
                    "Pass --allow-custom-dev-path only if intentionally testing a renamed synthetic file."
                )
    recs = load_records_npz(npz_path, require_single_ended=True)
    for rec in recs:
        if rec.p_coords_ang is not None or rec.ts_coords_ang is not None or rec.b_p is not None:
            raise ValueError(f"Single-ended firewall violation: record {rec.reaction_id!r} contains target fields.")
        rec.ensure_reactant_metadata()
    return recs, file_sha256(npz_path)


def _precompute_reactant_energies(
    records: list[Any],
    oracle: QuantumOracle,
    *,
    max_calls: int | None = None,
    clear_existing: bool = True,
    cached_energies: dict[str, float | None] | None = None,
    evaluated_ids: set[str] | None = None,
) -> int:
    """Compute reactant single-point energies strictly with the active oracle.

    When ``clear_existing=True`` (default), any pre-populated ``r_energy_eh`` loaded from the NPZ
    is cleared first so foreign-PES energies can never corrupt barrier computation.
    """
    if clear_existing:
        for r in records:
            r.r_energy_eh = None
    if cached_energies is not None:
        for r in records:
            rid = str(r.reaction_id)
            if rid in cached_energies:
                val = cached_energies[rid]
                r.r_energy_eh = float(val) if (val is not None and math.isfinite(float(val))) else None
    skip_ids = evaluated_ids or set()
    missing = [r for r in records if r.r_energy_eh is None and str(r.reaction_id) not in skip_ids]
    if not missing:
        return 0
    if max_calls is not None and len(missing) > max_calls:
        missing = missing[: max(0, int(max_calls))]
    if not missing:
        return 0
    mols = [MoleculeInput(r.atomic_numbers, r.r_coords_ang, charge=r.charge, uhf=r.uhf) for r in missing]
    res = oracle.evaluate_batch(mols, want_forces=False)
    for rec, ok, e_eh in zip(missing, res.converged, res.energies_eh, strict=True):
        if bool(ok) and math.isfinite(float(e_eh)):
            rec.r_energy_eh = float(e_eh)
    return int(len(missing))


def _classical_se_gad_seeds(
    z: np.ndarray,
    r_coords: np.ndarray,
    n_trials: int,
    seed: int,
) -> list[np.ndarray]:
    """Product-free classical single-ended reactant perturbations (bond-stretch + random internal kick)."""
    rng = np.random.default_rng(seed)
    n = len(z)
    adj = covalent_adjacency(z, r_coords)
    bonds = [(int(i), int(j)) for i in range(n) for j in range(i + 1, n) if adj[i, j]]
    out: list[np.ndarray] = []
    for _ in range(n_trials):
        disp = np.zeros_like(r_coords, dtype=np.float64)
        if bonds and rng.random() < 0.7:
            i, j = bonds[int(rng.integers(0, len(bonds)))]
            vec = r_coords[i] - r_coords[j]
            vn = float(np.linalg.norm(vec))
            if vn > 1.0e-6:
                u = vec / vn
                disp[i] += 0.35 * u
                disp[j] -= 0.35 * u
        disp += rng.normal(0.0, 0.14, size=r_coords.shape)
        disp -= disp.mean(axis=0, keepdims=True)
        cand = r_coords + disp
        if min_interatomic_distance(cand) < 0.65:
            cand = r_coords + 0.5 * disp
        out.append(cand)
    return out


# ---------------------------------------------------------------------------
# Unified sampling + low-cost test-time physics refinement + K-prefix summary
# ---------------------------------------------------------------------------


def _reserve_for_item(
    verifier: MatrixFreeSaddleVerifier,
    n_atoms: int,
    *,
    gad_steps: int,
    need_r_sp: bool,
    verify_call_reserve: int | None,
    gad_call_reserve: int | None,
    observed_max: int,
) -> int:
    sp_calls = 2 if need_r_sp else 1
    hess_calls = (6 * int(n_atoms)) if verifier.use_exact_hessian else (2 * max(int(verifier.n_lanczos), 0))
    irc_calls = (2 * max(int(verifier.irc_steps), 0)) if verifier.check_irc else 0
    v_base = max(1, int(verify_call_reserve)) if verify_call_reserve is not None else max(1, sp_calls + hess_calls + irc_calls)
    if gad_steps > 0:
        g_base = max(1, int(gad_call_reserve)) if gad_call_reserve is not None else max(1, 3 * int(gad_steps) + v_base)
        return max(g_base, observed_max)
    return max(v_base, observed_max)


def _dispatch_with_budget(
    payloads: list[tuple[Any, ...]],
    verifier: MatrixFreeSaddleVerifier,
    *,
    gad_steps: int,
    max_calls: int,
    strict_hard_budget: bool,
    verify_call_reserve: int | None,
    gad_call_reserve: int | None,
    executor: ProcessPoolExecutor | None,
    n_workers: int,
) -> tuple[list[np.ndarray], list[VerificationResult], int, bool]:
    """Run GAD+verify (or verify-only when gad_steps==0) in payload order under strict call budget."""
    n_tot = len(payloads)
    if n_tot == 0:
        return [], [], 0, False

    refined_list: list[np.ndarray | None] = [None] * n_tot
    results: list[VerificationResult | None] = [None] * n_tot
    calls_used = 0
    observed_max = 0
    budget_hit = False

    def _item_n_atoms(p: tuple[Any, ...]) -> int:
        return int(len(p[0]))

    def _item_need_r(p: tuple[Any, ...]) -> bool:
        return p[7] is None

    idx = 0
    if executor is not None and n_workers > 1:
        worker_fn = _worker_gad_single if gad_steps > 0 else _worker_verify_single
        wave_cap = max(n_workers * 2, n_workers)
        while idx < n_tot:
            rem = max(0, int(max_calls) - calls_used)
            if strict_hard_budget:
                reserved = 0
                n_allow = 0
                while idx + n_allow < n_tot and n_allow < wave_cap:
                    p = payloads[idx + n_allow]
                    rsv = _reserve_for_item(
                        verifier,
                        _item_n_atoms(p),
                        gad_steps=gad_steps,
                        need_r_sp=_item_need_r(p),
                        verify_call_reserve=verify_call_reserve,
                        gad_call_reserve=gad_call_reserve,
                        observed_max=observed_max,
                    )
                    if reserved + rsv > rem:
                        break
                    reserved += rsv
                    n_allow += 1
                if n_allow == 0:
                    budget_hit = True
                    break
            else:
                if rem <= 0:
                    budget_hit = True
                    break
                n_allow = min(wave_cap, n_tot - idx)

            batch_p = payloads[idx : idx + n_allow]
            outs = list(executor.map(worker_fn, batch_p))
            for off, (p, out) in enumerate(zip(batch_p, outs, strict=True)):
                if gad_steps > 0:
                    ref_x, ver = out
                else:
                    ref_x, ver = np.asarray(p[1], dtype=np.float64), out
                refined_list[idx + off] = np.asarray(ref_x, dtype=np.float64)
                results[idx + off] = ver
                ev = int(ver.n_oracle_evals)
                calls_used += ev
                if ev > observed_max:
                    observed_max = ev
            idx += n_allow
    else:
        while idx < n_tot:
            p = payloads[idx]
            rem = max(0, int(max_calls) - calls_used)
            if strict_hard_budget:
                rsv = _reserve_for_item(
                    verifier,
                    _item_n_atoms(p),
                    gad_steps=gad_steps,
                    need_r_sp=_item_need_r(p),
                    verify_call_reserve=verify_call_reserve,
                    gad_call_reserve=gad_call_reserve,
                    observed_max=observed_max,
                )
                if rsv > rem:
                    budget_hit = True
                    break
            elif rem <= 0:
                budget_hit = True
                break

            z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh = p[:8]
            mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
            mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
            if gad_steps > 0:
                g_steps = int(p[8])
                seed_mw = p[9] if len(p) > 9 else None
                ref_mol, ver = verifier.search_and_verify_single_ended(
                    mol_ts,
                    mol_r,
                    b_r=b_r,
                    b_pred=b_pred,
                    gad_steps=g_steps,
                    e_r_eh=e_r_eh,
                    seed_mode_mw=seed_mw,
                )
                ref_x = np.asarray(ref_mol.coords_ang, dtype=np.float64)
            else:
                seed_mw = p[8] if len(p) > 8 else None
                ver = verifier.verify_single_ended(
                    mol_ts,
                    mol_r,
                    b_r=b_r,
                    b_pred=b_pred,
                    e_r_eh=e_r_eh,
                    seed_mode_mw=seed_mw,
                )
                ref_x = np.asarray(x_ts, dtype=np.float64)
            refined_list[idx] = ref_x
            results[idx] = ver
            ev = int(ver.n_oracle_evals)
            calls_used += ev
            if ev > observed_max:
                observed_max = ev
            idx += 1

    for j in range(idx, n_tot):
        refined_list[j] = np.asarray(payloads[j][1], dtype=np.float64)
        results[j] = _make_budget_exhausted_result(n_oracle_evals=0)

    final_ref = [x for x in refined_list if x is not None]
    final_res = [r for r in results if r is not None]
    return final_ref, final_res, calls_used, budget_hit


def _summarize_k_metrics(
    records: list[Any],
    items: list[dict[str, Any]],
    k_values: list[int],
    *,
    is_factorized: bool,
) -> dict[str, Any]:
    """Compute prefix metrics for each K in ``k_values`` (strictly 7 distinct statuses)."""
    by_rec: list[list[dict[str, Any]]] = [[] for _ in range(len(records))]
    for it in items:
        by_rec[int(it["r_idx"])].append(it)
    for grp in by_rec:
        grp.sort(key=lambda d: int(d["k_index"]))

    n_rxn = len(records)
    denom_rxn = max(n_rxn, 1)
    out: dict[str, Any] = {}
    for k_eval in k_values:
        st_counts = {k: 0 for k in ALL_STATUS_KEYS}
        any_idx1 = 0
        ge1 = 0
        ge2 = 0
        ge3 = 0
        valid_event_samples = 0
        verified_one_r_samples = 0
        n_cands = 0
        calls_k = 0
        executed_costs: list[int] = []
        uniq_per_rxn: list[int] = []
        min_bars: list[float] = []
        chan_counter: Counter[tuple[str, str]] = Counter()
        per_rxn_chan_ents: list[float] = []
        per_rxn_db_ents: list[float] = []
        pol_ents: list[float] = []
        per_rxn: list[dict[str, Any]] = []

        for r_i, rec in enumerate(records):
            grp = by_rec[r_i][:k_eval]
            n_cands += len(grp)
            chans: set[str] = set()
            rxn_chan_counter: Counter[str] = Counter()
            rxn_db_counter: Counter[str] = Counter()
            valid_bars: list[float] = []
            has_idx1 = False
            for it in grp:
                ver: VerificationResult = it["ver"]
                st_counts[ver.status] = st_counts.get(ver.status, 0) + 1
                ev_c = int(ver.n_oracle_evals)
                calls_k += ev_c
                if ver.status != "budget_exhausted":
                    executed_costs.append(ev_c)
                if ver.converged and ver.is_index1_saddle:
                    has_idx1 = True
                if is_verified_one_r_result(ver):
                    verified_one_r_samples += 1
                if is_valid_event_result(ver):
                    valid_event_samples += 1
                    assert ver.channel_key is not None
                    chans.add(ver.channel_key)
                    chan_counter[(rec.reaction_id, ver.channel_key)] += 1
                    rxn_chan_counter[ver.channel_key] += 1
                    valid_bars.append(float(ver.barrier_fwd_kcal))
                db_sig_val = it.get("db_sig")
                if db_sig_val is not None:
                    rxn_db_counter[str(db_sig_val)] += 1
                pe = it.get("policy_entropy")
                if pe is not None and math.isfinite(float(pe)):
                    pol_ents.append(float(pe))
            if rxn_chan_counter:
                per_rxn_chan_ents.append(_shannon_entropy_nats(rxn_chan_counter))
            if rxn_db_counter:
                per_rxn_db_ents.append(_shannon_entropy_nats(rxn_db_counter))

            nc = len(chans)
            any_idx1 += int(has_idx1)
            ge1 += int(nc >= 1)
            ge2 += int(nc >= 2)
            ge3 += int(nc >= 3)
            uniq_per_rxn.append(nc)
            mb = float(min(valid_bars)) if valid_bars else None
            if mb is not None:
                min_bars.append(mb)
            per_rxn.append(
                {
                    "reactant_id": rec.reaction_id,
                    "any_index1": has_idx1,
                    "n_unique_channels": nc,
                    "has_ge_1_channel": nc >= 1,
                    "has_ge_2_channels": nc >= 2,
                    "has_ge_3_channels": nc >= 3,
                    "min_barrier_kcal": mb,
                }
            )

        total_uniq = int(sum(uniq_per_rxn))
        emp_db_ent = float(np.mean(per_rxn_db_ents)) if per_rxn_db_ents else None
        out[f"K={k_eval}"] = {
            "n_reactants": n_rxn,
            "n_candidates": n_cands,
            "n_executed": len(executed_costs),
            "oracle_calls": calls_k,
            "dft_calls": 0,
            "sample_verified_one_R_rate": float(verified_one_r_samples / max(n_cands, 1)),
            "sample_valid_event_rate": float(valid_event_samples / max(n_cands, 1)),
            "reactant_any_index1_rate": float(any_idx1 / denom_rxn),
            "reactant_ge_1_channel_rate": float(ge1 / denom_rxn),
            "reactant_ge_1_channel_wilson95": wilson_ci(ge1, n_rxn),
            "reactant_ge_2_channel_rate": float(ge2 / denom_rxn),
            "reactant_ge_2_channel_wilson95": wilson_ci(ge2, n_rxn),
            "reactant_ge_3_channel_rate": float(ge3 / denom_rxn),
            "reactant_ge_3_channel_wilson95": wilson_ci(ge3, n_rxn),
            "total_unique_channels": total_uniq,
            "mean_unique_channels_per_reactant": float(np.mean(uniq_per_rxn)) if uniq_per_rxn else 0.0,
            "unique_channels_per_1k_calls": float(1000.0 * total_uniq / max(calls_k, 1)),
            "channel_entropy_nats": _shannon_entropy_nats(chan_counter),
            "mean_per_reactant_channel_entropy_nats": float(np.mean(per_rxn_chan_ents)) if per_rxn_chan_ents else 0.0,
            # Comparable mean per-reactant empirical ΔB entropy across all ΔB-producing arms (None for SE-GAD).
            "event_entropy_nats": emp_db_ent,
            "empirical_delta_b_entropy_nats": emp_db_ent,
            "policy_event_entropy_nats": float(np.mean(pol_ents)) if (is_factorized and pol_ents) else None,
            "median_min_barrier_kcal": float(np.median(min_bars)) if min_bars else None,
            "mean_search_cost_evals": float(np.mean(executed_costs)) if executed_costs else 0.0,
            "status_counts": st_counts,
            "per_reactant": per_rxn,
        }
    return out


def _collect_verified_candidates(
    arm_label: str,
    records: list[Any],
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    # Sort by (r_idx, k_index) so parent_rank is deterministic per parent within this arm.
    ordered = sorted(items, key=lambda d: (int(d["r_idx"]), int(d["k_index"])))
    rank_per_parent: Counter[int] = Counter()
    for it in ordered:
        ver: VerificationResult = it["ver"]
        if not is_valid_event_result(ver):
            continue
        r_idx = int(it["r_idx"])
        rec = records[r_idx]
        ref_x = np.asarray(it["refined_coords_ang"], dtype=np.float64)
        v1_mw = _extract_canonical_mode_mw(ver, rec.atomic_numbers, ref_x)
        b_p_disc = None if ver.b_p_irc is None else np.asarray(ver.b_p_irc, dtype=np.float64)
        p_rank = int(rank_per_parent[r_idx])
        rank_per_parent[r_idx] += 1
        cands.append(
            {
                "arm": arm_label,
                "reactant_id": str(rec.reaction_id),
                "atomic_numbers": [int(z) for z in rec.atomic_numbers.tolist()],
                "charge": float(rec.charge),
                "uhf": int(rec.uhf),
                "r_coords_ang": np.asarray(rec.r_coords_ang, dtype=np.float64).tolist(),
                "ts_coords_ang": ref_x.tolist(),
                "b_r": np.asarray(rec.b_r, dtype=np.float64).tolist(),
                "canonical_channel_key": str(ver.channel_key),
                "channel_display": ver.channel_display,
                "b_p_discovered": b_p_disc.tolist() if b_p_disc is not None else None,
                "v1_mw_unit": v1_mw.tolist() if v1_mw is not None else None,
                "v1_cart_unit": np.asarray(ver.v1_cart_unit, dtype=np.float64).tolist() if ver.v1_cart_unit is not None else None,
                "gfn2_barrier_fwd_kcal": float(ver.barrier_fwd_kcal),
                "gfn2_barrier_rev_kcal": float(ver.barrier_rev_kcal),
                "gfn2_energy_eh": float(ver.energy_eh),
                "gfn2_nu1_cm1": float(ver.nu1_cm1),
                "gfn2_nu2_cm1": float(ver.nu2_cm1),
                "gfn2_grad_rms_eh_bohr": float(ver.grad_rms_eh_bohr),
                "gfn2_grad_max_eh_bohr": float(ver.grad_max_eh_bohr),
                "gfn2_spin_contamination": float(ver.spin_contamination),
                "k_index": int(it["k_index"]),
                "parent_rank": p_rank,
                "search_cost_evals": int(ver.n_oracle_evals),
            }
        )
    return cands


def _evaluate_checkpoint_on_records(
    arm_label: str,
    ckpt_path: Path,
    records: list[Any],
    verifier: MatrixFreeSaddleVerifier,
    *,
    device: torch.device,
    k_max: int,
    n_ode_steps: int,
    gad_steps: int,
    use_mode_seed: str,
    seed: int,
    max_calls: int,
    strict_hard_budget: bool,
    verify_call_reserve: int | None,
    gad_call_reserve: int | None,
    executor: ProcessPoolExecutor | None,
    n_workers: int,
    collect_candidates: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {arm_label}: {ckpt_path}")
    ckpt_sha = file_sha256(ckpt_path)
    model, ckpt_meta = load_checkpoint(ckpt_path, device=device, use_ema=True)
    model.eval()
    is_factorized = bool(model.config.factorized_event)
    has_mode_head = bool(model.config.predict_mode)
    if use_mode_seed == "always":
        do_mode_seed = has_mode_head
    elif use_mode_seed == "never":
        do_mode_seed = False
    else:
        do_mode_seed = has_mode_head and float(getattr(model.config, "mode_loss_weight", 0.0)) > 0.0

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    # Generate all (r_idx, k_index) proposals first, then interleave by k_index so lower K finishes first.
    grid: list[list[dict[str, Any]]] = [[] for _ in range(len(records))]
    with torch.no_grad():
        for r_idx, rec in enumerate(records):
            b1 = collate_records([rec], device=device, mode="single_ended", include_targets=False)
            bk = b1.repeat_interleave(k_max)
            pol_ent_np: np.ndarray | None = None
            cond_db_np: np.ndarray | None = None
            if is_factorized:
                ev = model.sample_event_policy(bk, generator=gen)
                x_gen, b_gen, u_gen = model.sample_ode_with_mode(
                    bk,
                    n_steps=n_ode_steps,
                    deterministic_prior=False,
                    cond_delta_b=ev.delta_b,
                    generator=gen,
                )
                pol_ent_np = ev.entropy.detach().cpu().numpy().astype(np.float64)
                cond_db_np = ev.delta_b.detach().cpu().numpy().astype(np.float64)
            else:
                x_gen, b_gen, u_gen = model.sample_ode_with_mode(
                    bk,
                    n_steps=n_ode_steps,
                    deterministic_prior=False,
                    generator=gen,
                )
            xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
            u_np = u_gen.detach().cpu().numpy().astype(np.float64) if u_gen is not None else None
            n_at = rec.n_atoms
            for k_i in range(k_max):
                x_c = xs[k_i]
                b_c = bs[k_i]
                seed_mw: np.ndarray | None = None
                if do_mode_seed and u_np is not None:
                    u_i = u_np[k_i, :n_at].copy()
                    un = float(np.linalg.norm(u_i))
                    if np.all(np.isfinite(u_i)) and un > 1.0e-12:
                        seed_mw = u_i / un
                db_arr = cond_db_np[k_i, :n_at, :n_at] if cond_db_np is not None else (b_c - rec.b_r)
                grid[r_idx].append(
                    {
                        "r_idx": r_idx,
                        "k_index": k_i,
                        "x_c": x_c,
                        "b_c": b_c,
                        "seed_mw": seed_mw,
                        "db_sig": _delta_b_signature(db_arr),
                        "policy_entropy": float(pol_ent_np[k_i]) if pol_ent_np is not None else None,
                    }
                )

    items: list[dict[str, Any]] = []
    payloads: list[tuple[Any, ...]] = []
    for k_i in range(k_max):
        for r_idx, rec in enumerate(records):
            it = grid[r_idx][k_i]
            items.append(it)
            if gad_steps > 0:
                payloads.append(
                    (
                        rec.atomic_numbers,
                        it["x_c"],
                        rec.r_coords_ang,
                        float(rec.charge),
                        int(rec.uhf),
                        rec.b_r,
                        it["b_c"],
                        rec.r_energy_eh,
                        int(gad_steps),
                        it["seed_mw"],
                    )
                )
            else:
                payloads.append(
                    (
                        rec.atomic_numbers,
                        it["x_c"],
                        rec.r_coords_ang,
                        float(rec.charge),
                        int(rec.uhf),
                        rec.b_r,
                        it["b_c"],
                        rec.r_energy_eh,
                        it["seed_mw"],
                    )
                )

    refined_list, res_list, calls_used, budget_hit = _dispatch_with_budget(
        payloads,
        verifier,
        gad_steps=gad_steps,
        max_calls=max_calls,
        strict_hard_budget=strict_hard_budget,
        verify_call_reserve=verify_call_reserve,
        gad_call_reserve=gad_call_reserve,
        executor=executor,
        n_workers=n_workers,
    )
    for it, ref_x, ver in zip(items, refined_list, res_list, strict=True):
        it["refined_coords_ang"] = ref_x
        it["ver"] = ver

    k_values = _k_reporting_list(k_max)
    metrics_by_k = _summarize_k_metrics(records, items, k_values, is_factorized=is_factorized)
    candidates = _collect_verified_candidates(arm_label, records, items) if collect_candidates else []
    wall_sec = round(time.monotonic() - t0, 3)

    return {
        "arm": arm_label,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_step": ckpt_meta.get("step"),
        "is_factorized": is_factorized,
        "predict_mode": has_mode_head,
        "used_mode_seed": do_mode_seed,
        "k_max": int(k_max),
        "n_ode_steps": int(n_ode_steps),
        "gad_steps": int(gad_steps),
        "oracle_calls": int(calls_used),
        "dft_calls": 0,
        "budget_hit": bool(budget_hit),
        "wall_sec": wall_sec,
        "metrics_by_k": metrics_by_k,
        "n_verified_candidates": len(candidates),
        "candidates": candidates,
    }


def _evaluate_classical_segad_on_records(
    records: list[Any],
    verifier: MatrixFreeSaddleVerifier,
    *,
    n_trials: int,
    gad_steps: int,
    seed: int,
    max_calls: int,
    strict_hard_budget: bool,
    verify_call_reserve: int | None,
    gad_call_reserve: int | None,
    executor: ProcessPoolExecutor | None,
    n_workers: int,
    collect_candidates: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    eff_gad_steps = max(1, int(gad_steps))
    grid: list[list[np.ndarray]] = [
        _classical_se_gad_seeds(rec.atomic_numbers, rec.r_coords_ang, n_trials, seed + 1009 * r_idx)
        for r_idx, rec in enumerate(records)
    ]
    items: list[dict[str, Any]] = []
    payloads: list[tuple[Any, ...]] = []
    for k_i in range(n_trials):
        for r_idx, rec in enumerate(records):
            cand = grid[r_idx][k_i]
            items.append(
                {
                    "r_idx": r_idx,
                    "k_index": k_i,
                    # Classical SE-GAD has no ΔB event head; leave None so empirical_delta_b_entropy is not inflated.
                    "db_sig": None,
                    "policy_entropy": None,
                }
            )
            payloads.append(
                (
                    rec.atomic_numbers,
                    cand,
                    rec.r_coords_ang,
                    float(rec.charge),
                    int(rec.uhf),
                    rec.b_r,
                    None,
                    rec.r_energy_eh,
                    eff_gad_steps,
                    None,
                )
            )
    refined_list, res_list, calls_used, budget_hit = _dispatch_with_budget(
        payloads,
        verifier,
        gad_steps=eff_gad_steps,
        max_calls=max_calls,
        strict_hard_budget=strict_hard_budget,
        verify_call_reserve=verify_call_reserve,
        gad_call_reserve=gad_call_reserve,
        executor=executor,
        n_workers=n_workers,
    )
    for it, ref_x, ver in zip(items, refined_list, res_list, strict=True):
        it["refined_coords_ang"] = ref_x
        it["ver"] = ver

    k_values = _k_reporting_list(n_trials)
    metrics_by_k = _summarize_k_metrics(records, items, k_values, is_factorized=False)
    candidates = _collect_verified_candidates(SEGAD_ARM_NAME, records, items) if collect_candidates else []
    return {
        "arm": SEGAD_ARM_NAME,
        "checkpoint_path": None,
        "checkpoint_sha256": None,
        "is_factorized": False,
        "predict_mode": False,
        "used_mode_seed": False,
        "k_max": int(n_trials),
        "n_ode_steps": 0,
        "gad_steps": eff_gad_steps,
        "oracle_calls": int(calls_used),
        "dft_calls": 0,
        "budget_hit": bool(budget_hit),
        "wall_sec": round(time.monotonic() - t0, 3),
        "metrics_by_k": metrics_by_k,
        "n_verified_candidates": len(candidates),
        "candidates": candidates,
    }


def _paired_stats_pair(base_block: dict[str, Any], oth_block: dict[str, Any]) -> dict[str, Any] | None:
    b_map = {d["reactant_id"]: d for d in base_block.get("per_reactant", [])}
    o_map = {d["reactant_id"]: d for d in oth_block.get("per_reactant", [])}
    shared_ids = sorted(set(b_map.keys()) & set(o_map.keys()))
    if not shared_ids:
        return None
    b_ge1 = [bool(b_map[i]["has_ge_1_channel"]) for i in shared_ids]
    o_ge1 = [bool(o_map[i]["has_ge_1_channel"]) for i in shared_ids]
    b_ge2 = [bool(b_map[i]["has_ge_2_channels"]) for i in shared_ids]
    o_ge2 = [bool(o_map[i]["has_ge_2_channels"]) for i in shared_ids]
    b_idx = [bool(b_map[i]["any_index1"]) for i in shared_ids]
    o_idx = [bool(o_map[i]["any_index1"]) for i in shared_ids]
    b_cnt = [float(b_map[i]["n_unique_channels"]) for i in shared_ids]
    o_cnt = [float(o_map[i]["n_unique_channels"]) for i in shared_ids]
    bar_ids = [
        i for i in shared_ids
        if b_map[i].get("min_barrier_kcal") is not None and o_map[i].get("min_barrier_kcal") is not None
    ]
    bar_test = (
        paired_wilcoxon_pvalue(
            [float(b_map[i]["min_barrier_kcal"]) for i in bar_ids],
            [float(o_map[i]["min_barrier_kcal"]) for i in bar_ids],
        )
        if bar_ids
        else None
    )
    return {
        "n_shared_reactants": len(shared_ids),
        "mcnemar_ge_1_channel": exact_mcnemar_pvalue(b_ge1, o_ge1),
        "mcnemar_ge_2_channels": exact_mcnemar_pvalue(b_ge2, o_ge2),
        "mcnemar_any_index1": exact_mcnemar_pvalue(b_idx, o_idx),
        "wilcoxon_unique_channels": paired_wilcoxon_pvalue(b_cnt, o_cnt),
        "wilcoxon_min_barrier_kcal": bar_test,
    }


def _paired_stats_vs_baseline(
    baseline_rep: dict[str, Any],
    other_rep: dict[str, Any],
    k_values: list[int],
    *,
    extra_other_k: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    base_mk = baseline_rep.get("metrics_by_k", {})
    oth_mk = other_rep.get("metrics_by_k", {})
    for k_eval in k_values:
        kk = f"K={k_eval}"
        if kk not in base_mk or kk not in oth_mk:
            continue
        pair = _paired_stats_pair(base_mk[kk], oth_mk[kk])
        if pair is not None:
            out[kk] = pair
    if extra_other_k is not None and k_values:
        base_k = f"K={max(k_values)}"
        oth_k = f"K={extra_other_k}"
        if base_k in base_mk and oth_k in oth_mk and oth_k != base_k:
            pair = _paired_stats_pair(base_mk[base_k], oth_mk[oth_k])
            if pair is not None:
                pair["baseline_k"] = base_k
                pair["other_k"] = oth_k
                out["equal_budget_vs_A_Kmax"] = pair
    return out


# ---------------------------------------------------------------------------
# Checkpoint discovery helpers
# ---------------------------------------------------------------------------


def _parse_ckpt_specs(specs: list[str] | None, runs_dir: Path | None, sft_ckpt: Path | None, arms: list[str] | None) -> list[tuple[str, str, Path]]:
    entries: list[tuple[str, str, Path]] = []
    seen: set[tuple[str, str]] = set()
    if specs:
        for raw in specs:
            parts = raw.split(":", 2)
            if len(parts) != 3:
                raise ValueError(f"Invalid --ckpt-spec {raw!r}; expected ARM:STAGE:PATH.")
            arm_c, stage, p_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
            arm_n = normalize_arm_name(arm_c) if arm_c.upper() in (*ALL_ARMS_ORDER, "D") else arm_c
            entries.append((arm_n, stage, Path(p_str)))
            seen.add((arm_n, stage))
    if runs_dir is not None and runs_dir.is_dir():
        target_arms = [normalize_arm_name(a) for a in arms] if arms else list(ALL_ARMS_ORDER)
        if sft_ckpt is not None and sft_ckpt.is_file() and ("A", "0k") not in seen and "A" in target_arms:
            entries.append(("A", "0k", sft_ckpt))
            seen.add(("A", "0k"))
        for arm in target_arms:
            if arm == "A":
                cand0 = runs_dir / "arm_A" / "ckpt_0k.pt"
                if cand0.is_file() and ("A", "0k") not in seen:
                    entries.append(("A", "0k", cand0))
                    seen.add(("A", "0k"))
                continue
            adir = runs_dir / f"arm_{arm}"
            if not adir.is_dir():
                continue
            for stage in ("15k", "30k", "45k"):
                for fname in (f"ckpt_{stage}.pt", f"ckpt_{stage}_final.pt"):
                    fp = adir / fname
                    if fp.is_file() and (arm, stage) not in seen:
                        entries.append((arm, stage, fp))
                        seen.add((arm, stage))
                        break
    return entries


def _parse_arm_ckpts(arm_ckpts: list[str] | None, runs_dir: Path | None, sft_ckpt: Path | None, arms: list[str] | None) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    seen: set[str] = set()
    if arm_ckpts:
        for raw in arm_ckpts:
            parts = raw.split(":", 1)
            if len(parts) != 2:
                raise ValueError(f"Invalid --arm-ckpt {raw!r}; expected ARM:PATH.")
            arm_c, p_str = parts[0].strip(), parts[1].strip()
            arm_n = normalize_arm_name(arm_c) if arm_c.upper() in (*ALL_ARMS_ORDER, "D") else arm_c
            out.append((arm_n, Path(p_str)))
            seen.add(arm_n)
    if runs_dir is not None and runs_dir.is_dir():
        target_arms = [normalize_arm_name(a) for a in arms] if arms else list(ALL_ARMS_ORDER)
        if sft_ckpt is not None and sft_ckpt.is_file() and "A" in target_arms and "A" not in seen:
            out.append(("A", sft_ckpt))
            seen.add("A")
        for arm in target_arms:
            if arm in seen:
                continue
            fp = runs_dir / f"arm_{arm}" / "ckpt_final.pt"
            if fp.is_file():
                out.append((arm, fp))
                seen.add(arm)
    return out


# ---------------------------------------------------------------------------
# Blinded DFT queue clustering, UUID assignment, and fail-closed assertion
# ---------------------------------------------------------------------------


def _centered_coord_digest(coords: np.ndarray) -> str:
    """Deterministic CoM-centered coordinate digest (breaks exact E(3) ties without input-order dependence)."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.size == 0:
        return hashlib.sha256(b"").hexdigest()
    c = arr - arr.mean(axis=0, keepdims=True)
    return hashlib.sha256(np.round(c, 6).tobytes()).hexdigest()


def _e3_invariant_coord_digest(coords: np.ndarray) -> str:
    """E(3)-invariant tie-breaker digest computed solely from sorted pairwise distances."""
    arr = np.asarray(coords, dtype=np.float64)
    n = arr.shape[0]
    dists: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(arr[i] - arr[j])))
    dists.sort()
    q = np.round(np.asarray(dists, dtype=np.float64), 6)
    return hashlib.sha256(q.tobytes()).hexdigest()


def _deterministic_uuid_v4(seed_bytes: bytes, index: int) -> str:
    """Generate a deterministic RFC-4122 v4 UUID using HMAC-SHA256(seed, index)."""
    digest = bytearray(hmac.new(seed_bytes, f"v3_1_cand:{index}".encode("utf-8"), hashlib.sha256).digest()[:16])
    digest[6] = (digest[6] & 0x0F) | 0x40  # version 4
    digest[8] = (digest[8] & 0x3F) | 0x80  # RFC-4122 variant
    return str(uuid.UUID(bytes=bytes(digest)))


def assert_queue_json_blinded(
    anon_payload: dict[str, Any],
    *,
    observed_arm_labels: set[str] | None = None,
) -> None:
    """Fail-closed verifier ensuring ZERO arm/method labels or training metadata leak into anon queue."""
    violations: list[str] = []

    extra_tokens: set[str] = {t.lower() for t in FORBIDDEN_ANON_VALUE_TOKENS}
    for disp in ARM_DISPLAY_NAMES.values():
        if len(disp) >= 2:
            extra_tokens.add(disp.lower())
    for lbl in observed_arm_labels or set():
        s = str(lbl).strip()
        if len(s) >= 2:
            extra_tokens.add(s.lower())

    short_obs = {str(lbl).strip().upper() for lbl in (observed_arm_labels or set()) if len(str(lbl).strip()) == 1}
    short_obs |= {"A", "B", "C", "D", "E", "F"}

    def _walk(obj: Any, path: str, field_name: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                kl = ks.lower()
                if kl in FORBIDDEN_ANON_KEY_EXACT:
                    violations.append(f"forbidden key {ks!r} at {path}")
                else:
                    for sub in FORBIDDEN_ANON_KEY_SUBSTRINGS:
                        if sub in kl:
                            violations.append(f"forbidden key substring {sub!r} in {ks!r} at {path}")
                            break
                _walk(v, f"{path}.{ks}", ks)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{path}[{i}]", field_name)
        elif isinstance(obj, str):
            val = obj.strip()
            vl = val.lower()
            if field_name == "candidate_uuid":
                if not _UUID_V4_RE.match(val):
                    violations.append(f"candidate_uuid {val!r} at {path} is not a strict lowercase RFC-4122 v4 UUID")
                return
            is_hex_key = field_name == "canonical_channel_key" and bool(_HEX_KEY_RE.match(val))
            is_wl3_display = field_name == "channel_display" and bool(_WL3_DISPLAY_RE.match(val))
            allow_short_hex = is_hex_key or is_wl3_display
            if not allow_short_hex:
                if _SINGLE_ARM_LETTER_RE.match(val) and val.upper() in short_obs:
                    violations.append(f"standalone arm letter {val!r} at {path}")
                m = _SHORT_ARM_BOUNDARY_RE.search(val)
                if m is not None:
                    violations.append(f"forbidden short arm/method token {m.group(1)!r} in {val!r} at {path}")
            for tok in extra_tokens:
                # Exempt 2-3 char pure-hex tokens (e.g. 'd0','d1','f0') inside strict lowercase SHA-256 hex hashes.
                if allow_short_hex and len(tok) <= 3 and all(ch in "0123456789abcdef" for ch in tok):
                    continue
                if tok in vl:
                    violations.append(f"forbidden token {tok!r} in {val!r} at {path}")
                    break

    _walk(anon_payload, "$", "")

    # Also validate raw serialized JSON string contains no case-insensitive full method tokens or forbidden keys.
    raw = json.dumps(_sanitize_json(anon_payload), allow_nan=False)
    raw_l = raw.lower()
    for tok in FORBIDDEN_ANON_VALUE_TOKENS:
        if tok in raw_l:
            violations.append(f"raw JSON contains forbidden token {tok!r}")

    if violations:
        sample = "\n".join(f"  - {v}" for v in violations[:20])
        raise AssertionError(f"Blind queue assertion FAILED ({len(violations)} violation(s)):\n{sample}")


def cluster_and_blind_candidates(
    raw_candidates: list[dict[str, Any]],
    *,
    rmsd_tol_ang: float = 0.05,
    shuffle_seed: int = 20261218,
    salt: str = "rxnrlvr-v3-1-blind-queue-v1",
    allow_improper_reflection: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Cluster verified candidates across arms using an arm-label-free ordering and blind them.

    By default (``allow_improper_reflection=False``), alignment uses proper-rotation Kabsch RMSD
    (``det(R) = +1``), so mirror-image enantiomers remain distinct clusters (set
    ``allow_improper_reflection=True`` for ``O(3)`` dedup).
    """
    if rmsd_tol_ang <= 0.0:
        raise ValueError(f"rmsd_tol_ang must be > 0, got {rmsd_tol_ang}")

    observed_arms: set[str] = {str(c["arm"]) for c in raw_candidates}

    def _safe_float(val: Any, default: float) -> float:
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except Exception:
            return default

    # Strict arm-label-free sort so representative selection & coordinates are invariant to arm names.
    indexed: list[tuple[tuple[Any, ...], np.ndarray, dict[str, Any]]] = []
    for cand in raw_candidates:
        ts_arr = np.asarray(cand["ts_coords_ang"], dtype=np.float64)
        sort_key = (
            str(cand["reactant_id"]),
            str(cand["canonical_channel_key"]),
            _safe_float(cand.get("gfn2_grad_rms_eh_bohr"), float("inf")),
            _safe_float(cand.get("gfn2_barrier_fwd_kcal"), float("inf")),
            _safe_float(cand.get("gfn2_nu1_cm1"), 0.0),
            _e3_invariant_coord_digest(ts_arr),
            _centered_coord_digest(ts_arr),
        )
        indexed.append((sort_key, ts_arr, cand))
    indexed.sort(key=lambda t: t[0])

    # Greedy clustering within each (reactant_id, canonical_channel_key) bucket by proper Kabsch RMSD.
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    clusters: list[dict[str, Any]] = []
    for _sk, ts_arr, cand in indexed:
        bkey = (str(cand["reactant_id"]), str(cand["canonical_channel_key"]))
        b_clusters = buckets.setdefault(bkey, [])
        matched: dict[str, Any] | None = None
        matched_rmsd = 0.0
        for cl in b_clusters:
            rep_ts: np.ndarray = cl["rep_ts"]
            if rep_ts.shape != ts_arr.shape:
                continue
            r_val = float(kabsch_rmsd(ts_arr, rep_ts))
            if allow_improper_reflection:
                r_ref = float(kabsch_rmsd(-ts_arr, rep_ts))
                if r_ref < r_val:
                    r_val = r_ref
            if r_val < rmsd_tol_ang:
                matched = cl
                matched_rmsd = r_val
                break
        k_1based = int(cand["k_index"]) + 1
        member_rec = {
            "arm": str(cand["arm"]),
            "k_index": int(cand["k_index"]),
            "k_1based": k_1based,
            "parent_rank": int(cand.get("parent_rank", 0)),
            "gfn2_barrier_fwd_kcal": _safe_float(cand.get("gfn2_barrier_fwd_kcal"), float("nan")),
            "gfn2_grad_rms_eh_bohr": _safe_float(cand.get("gfn2_grad_rms_eh_bohr"), float("nan")),
            "gfn2_nu1_cm1": _safe_float(cand.get("gfn2_nu1_cm1"), float("nan")),
            "rmsd_to_rep_ang": float(matched_rmsd if matched is not None else 0.0),
            "search_cost_evals": int(cand.get("search_cost_evals", 0)),
            "is_representative": matched is None,
        }
        if matched is None:
            cl_new = {
                "rep_cand": cand,
                "rep_ts": ts_arr,
                "k_min_first_seen": k_1based,
                "members": [member_rec],
                "digest": _sk,
            }
            b_clusters.append(cl_new)
            clusters.append(cl_new)
        else:
            matched["k_min_first_seen"] = min(int(matched["k_min_first_seen"]), k_1based)
            matched["members"].append(member_rec)

    # Deterministic shuffle using HMAC-SHA256 keyed by shuffle_seed + salt.
    seed_bytes = hashlib.sha256(f"{salt}:{int(shuffle_seed)}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
    perm = rng.permutation(len(clusters)).tolist() if clusters else []

    anon_candidates: list[dict[str, Any]] = []
    uuid_to_members: dict[str, list[dict[str, Any]]] = {}
    arm_unique_counts: Counter[str] = Counter()
    arm_raw_counts: Counter[str] = Counter()
    used_uuids: set[str] = set()
    reactants_seen: set[str] = set()

    for out_i, cl_i in enumerate(perm):
        cl = clusters[cl_i]
        rep = cl["rep_cand"]
        cand_uuid = _deterministic_uuid_v4(seed_bytes, out_i)
        assert cand_uuid not in used_uuids
        used_uuids.add(cand_uuid)

        z_list = [int(v) for v in rep["atomic_numbers"]]
        uhf_i = int(rep["uhf"])
        b_r_arr = np.asarray(rep["b_r"], dtype=np.float64)
        b_p_raw = rep.get("b_p_discovered")
        delta_b_disc = None
        if b_p_raw is not None:
            bp_arr = np.asarray(b_p_raw, dtype=np.float64)
            if bp_arr.shape == b_r_arr.shape and np.all(np.isfinite(bp_arr)):
                delta_b_disc = (bp_arr - b_r_arr).tolist()

        rid = str(rep["reactant_id"])
        reactants_seen.add(rid)
        anon_candidates.append(
            {
                "candidate_uuid": cand_uuid,
                "reactant_id": rid,
                "atomic_numbers": z_list,
                "n_atoms": len(z_list),
                "charge": float(rep["charge"]),
                "uhf": uhf_i,
                "multiplicity": uhf_i + 1,
                "r_coords_ang": rep["r_coords_ang"],
                "ts_coords_ang": rep["ts_coords_ang"],
                "b_r": rep["b_r"],
                "canonical_channel_key": str(rep["canonical_channel_key"]),
                "channel_display": rep.get("channel_display"),
                "b_p_discovered": b_p_raw,
                "delta_b_discovered": delta_b_disc,
                "v1_mw_unit": rep.get("v1_mw_unit"),
                "v1_cart_unit": rep.get("v1_cart_unit"),
                "mode_metric": "mass_weighted",
                "gfn2_barrier_fwd_kcal": rep.get("gfn2_barrier_fwd_kcal"),
                "gfn2_barrier_rev_kcal": rep.get("gfn2_barrier_rev_kcal"),
                "gfn2_energy_eh": rep.get("gfn2_energy_eh"),
                "gfn2_nu1_cm1": rep.get("gfn2_nu1_cm1"),
                "gfn2_nu2_cm1": rep.get("gfn2_nu2_cm1"),
                "gfn2_grad_rms_eh_bohr": rep.get("gfn2_grad_rms_eh_bohr"),
                "gfn2_grad_max_eh_bohr": rep.get("gfn2_grad_max_eh_bohr"),
                "gfn2_spin_contamination": rep.get("gfn2_spin_contamination"),
                "k_min_first_seen": int(cl["k_min_first_seen"]),
            }
        )
        # Sort sealed member list deterministically by (k_index, arm, parent_rank).
        mems = sorted(cl["members"], key=lambda m: (int(m["k_index"]), str(m["arm"]), int(m["parent_rank"])))
        uuid_to_members[cand_uuid] = mems
        seen_arms_in_cl: set[str] = set()
        for m in mems:
            arm_raw_counts[str(m["arm"])] += 1
            seen_arms_in_cl.add(str(m["arm"]))
        for a in seen_arms_in_cl:
            arm_unique_counts[a] += 1

    # Notice: NO forbidden words (arm, seed, method, grpo, sft, gad, etc.) anywhere in anon_queue!
    anon_queue: dict[str, Any] = {
        "schema": "blind-quantum-audit-queue/v1",
        "engine_agnostic": True,
        "units": {
            "coords": "angstrom",
            "energy": "hartree",
            "barrier": "kcal/mol",
            "gradient": "hartree/bohr",
            "frequency": "cm^-1",
            "mode_vector": "mass_weighted_unit",
        },
        "dedup_rmsd_tol_ang": float(rmsd_tol_ang),
        "dedup_alignment_group": "O(3)" if allow_improper_reflection else "SO(3)",
        "k_min_convention": "1_based",
        "n_candidates": len(anon_candidates),
        "n_reactants": len(reactants_seen),
        "candidates": anon_candidates,
    }

    assert_queue_json_blinded(anon_queue, observed_arm_labels=observed_arms)

    # Exact bijection invariants.
    assert set(c["candidate_uuid"] for c in anon_candidates) == set(uuid_to_members.keys())
    assert sum(len(v) for v in uuid_to_members.values()) == len(raw_candidates)

    n_raw = len(raw_candidates)
    n_uniq = len(anon_candidates)
    dedup_ratio = float(n_raw / n_uniq) if n_uniq > 0 else 1.0

    mapping_key: dict[str, Any] = {
        "schema": "rxnrlvr-v3-1-arm-mapping-key/v1",
        "issue": "#11",
        "sealed": True,
        "warning": "DO NOT expose to any black-box DFT auditor until after all audits are frozen.",
        "shuffle_seed": int(shuffle_seed),
        "dedup_rmsd_tol_ang": float(rmsd_tol_ang),
        "dedup_alignment_group": "O(3)" if allow_improper_reflection else "SO(3)",
        "n_raw_candidates": n_raw,
        "n_unique_candidates": n_uniq,
        "dedup_ratio": dedup_ratio,
        "observed_arms": sorted(observed_arms),
        "arm_raw_counts": {k: int(v) for k, v in sorted(arm_raw_counts.items())},
        "arm_unique_cluster_counts": {k: int(v) for k, v in sorted(arm_unique_counts.items())},
        "uuid_to_members": uuid_to_members,
    }
    stats = {
        "n_raw_candidates": n_raw,
        "n_unique_candidates": n_uniq,
        "n_reactants": len(reactants_seen),
        "dedup_ratio": dedup_ratio,
        "observed_arms": sorted(observed_arms),
        "arm_raw_counts": mapping_key["arm_raw_counts"],
        "arm_unique_cluster_counts": mapping_key["arm_unique_cluster_counts"],
    }
    return anon_queue, mapping_key, stats


# ---------------------------------------------------------------------------
# Sub-mode runners
# ---------------------------------------------------------------------------


def _run_dev_curve(args: argparse.Namespace, g0_info: dict[str, Any], dev: torch.device, t0: float) -> int:
    oracle_name = validate_online_oracle_name(args.oracle)
    records, dev_sha = _load_strict_single_ended(args.dev_npz, forbid_blind_name=not bool(args.allow_custom_dev_path))
    specs = _parse_ckpt_specs(args.ckpt_spec, args.runs_dir, args.sft_ckpt, args.arms)
    if not specs:
        raise ValueError("dev_curve requires at least one checkpoint via --ckpt-spec or --runs-dir.")

    out_dir = args.out_dir if args.out_dir is not None else (DEFAULT_RUNS_DIR / "eval_dev_curve")
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_reactants = [(r.atomic_numbers, r.r_coords_ang) for r in records]
    oracle = build_v3_1_oracle(oracle_name, reference_reactants=ref_reactants)
    verifier = MatrixFreeSaddleVerifier(
        oracle,
        reward_cfg=RewardConfig(both_r_penalty=0.35),
        n_lanczos=int(args.n_lanczos),
        check_irc=True,
        irc_steps=int(args.irc_steps),
    )

    max_total = int(args.max_oracle_calls) if args.max_oracle_calls is not None else 60_000
    sp_calls = _precompute_reactant_energies(records, oracle, max_calls=max_total)
    total_calls = sp_calls

    eff_workers = 1 if oracle_name == "mock" else max(1, int(args.workers))
    executor: ProcessPoolExecutor | None = None
    if eff_workers > 1:
        v_kwargs = {
            "reward_cfg": asdict(verifier.cfg),
            "n_lanczos": verifier.n_lanczos,
            "use_exact_hessian": verifier.use_exact_hessian,
            "check_irc": verifier.check_irc,
            "irc_steps": verifier.irc_steps,
            "delta_bohr": verifier.delta_bohr,
        }
        executor = ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_verify_worker,
            initargs=(oracle_name, {}, v_kwargs),
        )

    curve_entries: list[dict[str, Any]] = []
    try:
        for s_idx, (arm_n, stage, ckpt_p) in enumerate(specs):
            rem = max(0, max_total - total_calls)
            per_cap = min(rem, int(args.per_arm_max_oracle_calls)) if args.per_arm_max_oracle_calls is not None else rem
            rep = _evaluate_checkpoint_on_records(
                f"{arm_n}@{stage}",
                ckpt_p,
                records,
                verifier,
                device=dev,
                k_max=int(args.k_max),
                n_ode_steps=int(args.n_ode_steps),
                gad_steps=int(args.gad_steps),
                use_mode_seed=args.use_mode_seed,
                seed=_derive_eval_seed(int(args.seed), f"dev:{arm_n}@{stage}"),
                max_calls=per_cap,
                strict_hard_budget=not bool(args.no_strict_hard_budget),
                verify_call_reserve=args.verify_call_reserve,
                gad_call_reserve=args.gad_call_reserve,
                executor=executor,
                n_workers=eff_workers,
                collect_candidates=False,
            )
            rep["arm_code"] = arm_n
            rep["stage"] = stage
            rep.pop("candidates", None)
            total_calls += int(rep["oracle_calls"])
            _atomic_write_json(out_dir / f"dev_curve_{_safe_slug(arm_n)}_{_safe_slug(stage)}.json", rep)
            curve_entries.append(rep)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    summary = {
        "schema": "rxnrlvr-v3-1-dev-curve/v1",
        "issue": "#11",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "device": str(dev),
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "g0_check": g0_info,
        "oracle": oracle_name,
        "dev_npz_path": str(args.dev_npz),
        "dev_npz_sha256": dev_sha,
        "n_reactants": len(records),
        "k_max": int(args.k_max),
        "gad_steps": int(args.gad_steps),
        "shared_reactant_sp_calls": sp_calls,
        "total_oracle_calls": int(total_calls),
        "dft_calls_used": 0,
        "wall_sec": round(time.monotonic() - t0, 3),
        "entries": curve_entries,
    }
    out_path = out_dir / "v3_1_dev_curve.json"
    _atomic_write_json(out_path, summary)
    print(f"=== [V3-1 DEV_CURVE DONE] n={len(curve_entries)} calls={total_calls} dft=0 out={out_path} ===", flush=True)
    return 0


def _run_fixed_x0(args: argparse.Namespace, g0_info: dict[str, Any], dev: torch.device, t0: float) -> int:
    oracle_name = validate_online_oracle_name(args.oracle)
    if args.d1_ckpt is None or not args.d1_ckpt.is_file():
        raise FileNotFoundError(f"fixed_x0 requires an existing --d1-ckpt, got {args.d1_ckpt!r}")
    records, dev_sha = _load_strict_single_ended(args.dev_npz, forbid_blind_name=not bool(args.allow_custom_dev_path))

    out_dir = args.out_dir if args.out_dir is not None else (DEFAULT_RUNS_DIR / "eval_fixed_x0")
    out_dir.mkdir(parents=True, exist_ok=True)

    x0_list: list[np.ndarray] = []
    b_pred_list: list[np.ndarray | None] = []
    x0_source_meta: dict[str, Any] = {"source": args.x0_source}

    if args.x0_source == "json":
        if args.x0_json is None or not args.x0_json.is_file():
            raise FileNotFoundError(f"--x0-source json requires --x0-json, got {args.x0_json!r}")
        raw_x0 = json.loads(args.x0_json.read_text(encoding="utf-8"))
        by_id = {str(d["reactant_id"]): d for d in raw_x0["items"]}
        for rec in records:
            item = by_id[str(rec.reaction_id)]
            x0_list.append(np.asarray(item["x0_coords_ang"], dtype=np.float64))
            bp = item.get("b_pred")
            b_pred_list.append(None if bp is None else np.asarray(bp, dtype=np.float64))
        x0_source_meta["x0_json_sha256"] = file_sha256(args.x0_json)
    elif args.x0_source == "sft":
        sft_p = args.sft_ckpt
        if sft_p is None or not sft_p.is_file():
            raise FileNotFoundError(f"--x0-source sft requires an existing --sft-ckpt, got {sft_p!r}")
        sft_model, _ = load_checkpoint(sft_p, device=dev, use_ema=True)
        sft_model.eval()
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(args.seed))
        with torch.no_grad():
            for rec in records:
                b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
                if sft_model.config.factorized_event:
                    ev = sft_model.sample_event_policy(b1, generator=gen)
                    xg, bg, _ = sft_model.sample_ode_with_mode(
                        b1, n_steps=int(args.n_ode_steps), deterministic_prior=False, cond_delta_b=ev.delta_b, generator=gen
                    )
                else:
                    xg, bg, _ = sft_model.sample_ode_with_mode(
                        b1, n_steps=int(args.n_ode_steps), deterministic_prior=False, generator=gen
                    )
                xs, bs = extract_coords_and_be(xg, bg, b1.mask)
                x0_list.append(xs[0])
                b_pred_list.append(bs[0])
        x0_source_meta["sft_ckpt_path"] = str(sft_p)
        x0_source_meta["sft_ckpt_sha256"] = file_sha256(sft_p)
    else:
        for r_idx, rec in enumerate(records):
            seeds = _classical_se_gad_seeds(rec.atomic_numbers, rec.r_coords_ang, 1, int(args.seed) + 1009 * r_idx)
            x0_list.append(seeds[0])
            b_pred_list.append(None)

    frozen_x0_path = out_dir / "v3_1_fixed_x0_coords.json"
    _atomic_write_json(
        frozen_x0_path,
        {
            "schema": "rxnrlvr-v3-1-fixed-x0-coords/v1",
            "dev_npz_sha256": dev_sha,
            "seed": int(args.seed),
            "source": x0_source_meta,
            "items": [
                {
                    "reactant_id": str(rec.reaction_id),
                    "x0_coords_ang": x0.tolist(),
                    "b_pred": bp.tolist() if bp is not None else None,
                }
                for rec, x0, bp in zip(records, x0_list, b_pred_list, strict=True)
            ],
        },
    )
    frozen_x0_sha = file_sha256(frozen_x0_path)

    ref_reactants = [(r.atomic_numbers, r.r_coords_ang) for r in records]
    oracle = build_v3_1_oracle(oracle_name, reference_reactants=ref_reactants)
    verifier = MatrixFreeSaddleVerifier(
        oracle,
        reward_cfg=RewardConfig(both_r_penalty=0.35),
        n_lanczos=int(args.n_lanczos),
        check_irc=True,
        irc_steps=int(args.irc_steps),
    )
    sp_calls = _precompute_reactant_energies(records, oracle, max_calls=args.max_oracle_calls)

    d1_model, _ = load_checkpoint(args.d1_ckpt, device=dev, use_ema=True)
    d1_model.eval()
    ctrl = evaluate_fixed_x0_direction_control(
        d1_model,
        records,
        x0_list,
        verifier,
        b_pred_list=b_pred_list,
        gad_steps=int(args.gad_steps),
        stationary_grad_rms_tol=float(args.stationary_grad_rms_tol),
        device=dev,
    )
    ctrl_calls = int(ctrl.get("total_oracle_calls", 0))
    summary = {
        "schema": "rxnrlvr-v3-1-fixed-x0-control/v1",
        "issue": "#11",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "device": str(dev),
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "g0_check": g0_info,
        "oracle": oracle_name,
        "dev_npz_path": str(args.dev_npz),
        "dev_npz_sha256": dev_sha,
        "d1_ckpt_path": str(args.d1_ckpt),
        "d1_ckpt_sha256": file_sha256(args.d1_ckpt),
        "frozen_x0_path": str(frozen_x0_path),
        "frozen_x0_sha256": frozen_x0_sha,
        "x0_source": x0_source_meta,
        "n_reactants": len(records),
        "gad_steps": int(args.gad_steps),
        "shared_reactant_sp_calls": sp_calls,
        "control_oracle_calls": ctrl_calls,
        "total_oracle_calls": sp_calls + ctrl_calls,
        "dft_calls_used": 0,
        "wall_sec": round(time.monotonic() - t0, 3),
        "control_result": ctrl,
    }
    out_path = out_dir / "v3_1_fixed_x0_control.json"
    _atomic_write_json(out_path, summary)
    print(f"=== [V3-1 FIXED_X0 DONE] n={len(records)} calls={sp_calls + ctrl_calls} dft=0 out={out_path} ===", flush=True)
    return 0


def _run_world_c(args: argparse.Namespace, g0_info: dict[str, Any], dev: torch.device, t0: float) -> int:
    oracle_name = validate_online_oracle_name(args.oracle)
    records, blind_sha = _load_strict_single_ended(args.blind_npz, forbid_blind_name=False)
    arm_entries = _parse_arm_ckpts(args.arm_ckpt, args.runs_dir, args.sft_ckpt, args.arms)
    if not arm_entries and not args.include_segad:
        raise ValueError("world_c requires at least one --arm-ckpt / --runs-dir checkpoint or --include-segad.")

    out_dir = args.out_dir if args.out_dir is not None else (DEFAULT_RUNS_DIR / "world_c")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_total = int(args.max_oracle_calls) if args.max_oracle_calls is not None else 80_000
    k_max = int(args.k_max)

    arm_reports: dict[str, dict[str, Any]] = {}
    resumed_arms: set[str] = set()
    total_calls = 0

    sp_cache_path = out_dir / "shared_reactant_energies.json"
    cached_sp_energies: dict[str, float | None] = {}
    cached_sp_eval_ids: set[str] = set()
    cumulative_sp_calls = 0
    if args.resume and sp_cache_path.is_file():
        try:
            sp_data = json.loads(sp_cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(sp_data, dict)
                and sp_data.get("schema") == "rxnrlvr-v3-1-shared-reactant-sp/v1"
                and sp_data.get("blind_npz_sha256") == blind_sha
                and sp_data.get("oracle") == oracle_name
            ):
                raw_e = sp_data.get("energies_eh", {})
                if isinstance(raw_e, dict):
                    cached_sp_energies = {str(k): (None if v is None else float(v)) for k, v in raw_e.items()}
                    cached_sp_eval_ids = set(str(k) for k in sp_data.get("evaluated_ids", raw_e.keys()))
                cumulative_sp_calls = int(sp_data.get("cumulative_sp_calls", 0))
                total_calls += cumulative_sp_calls
        except Exception:
            cached_sp_energies = {}
            cached_sp_eval_ids = set()
            cumulative_sp_calls = 0

    seg_trials_eff = int(args.segad_trials) if args.segad_trials is not None else max(k_max, 1)
    seg_gad_eff = max(1, int(args.gad_steps))
    arm_ckpt_shas: dict[str, str] = {}
    for arm_n, ckpt_p in arm_entries:
        arm_ckpt_shas[arm_n] = file_sha256(ckpt_p) if ckpt_p.is_file() else ""

    def _try_resume(arm_name: str, *, expected_ckpt_sha: str | None, expected_seed: int) -> bool:
        nonlocal total_calls
        if not args.resume:
            return False
        fp = out_dir / f"world_c_arm_{_safe_slug(arm_name)}.json"
        if not fp.is_file():
            return False
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        is_seg = arm_name == SEGAD_ARM_NAME
        exp_k = seg_trials_eff if is_seg else k_max
        exp_ode = 0 if is_seg else int(args.n_ode_steps)
        exp_gad = seg_gad_eff if is_seg else int(args.gad_steps)
        ok = (
            data.get("schema") == "rxnrlvr-v3-1-world-c-arm/v1"
            and data.get("arm") == arm_name
            and data.get("blind_npz_sha256") == blind_sha
            and data.get("oracle") == oracle_name
            and int(data.get("k_max", -1)) == exp_k
            and int(data.get("n_ode_steps", -1)) == exp_ode
            and int(data.get("gad_steps", -1)) == exp_gad
            and int(data.get("n_lanczos", -1)) == int(args.n_lanczos)
            and int(data.get("irc_steps", -1)) == int(args.irc_steps)
            and data.get("seed") == expected_seed
            and data.get("checkpoint_sha256") == expected_ckpt_sha
            and (is_seg or data.get("use_mode_seed") == args.use_mode_seed)
        )
        if ok:
            arm_reports[arm_name] = data
            resumed_arms.add(arm_name)
            total_calls += int(data.get("oracle_calls", 0))
            return True
        return False

    arm_seeds: dict[str, int] = {
        arm_n: _derive_eval_seed(int(args.seed), f"world_c:{arm_n}") for arm_n, _ in arm_entries
    }
    seg_seed = _derive_eval_seed(int(args.seed), f"world_c:{SEGAD_ARM_NAME}")

    for arm_n, _ in arm_entries:
        _try_resume(arm_n, expected_ckpt_sha=arm_ckpt_shas[arm_n], expected_seed=arm_seeds[arm_n])
    if args.include_segad:
        _try_resume(SEGAD_ARM_NAME, expected_ckpt_sha=None, expected_seed=seg_seed)

    need_run = any(arm_n not in resumed_arms for arm_n, _ in arm_entries) or (
        args.include_segad and SEGAD_ARM_NAME not in resumed_arms
    )
    new_sp_calls = 0
    if need_run:
        ref_reactants = [(r.atomic_numbers, r.r_coords_ang) for r in records]
        oracle = build_v3_1_oracle(oracle_name, reference_reactants=ref_reactants)
        verifier = MatrixFreeSaddleVerifier(
            oracle,
            reward_cfg=RewardConfig(both_r_penalty=0.35),
            n_lanczos=int(args.n_lanczos),
            check_irc=True,
            irc_steps=int(args.irc_steps),
        )
        rem_sp = max(0, max_total - total_calls)
        before_missing = [str(r.reaction_id) for r in records if str(r.reaction_id) not in cached_sp_eval_ids][:rem_sp]
        new_sp_calls = _precompute_reactant_energies(
            records,
            oracle,
            max_calls=rem_sp,
            clear_existing=True,
            cached_energies=cached_sp_energies,
            evaluated_ids=cached_sp_eval_ids,
        )
        total_calls += new_sp_calls
        cumulative_sp_calls += new_sp_calls
        cached_sp_eval_ids.update(before_missing[:new_sp_calls])
        for r in records:
            rid = str(r.reaction_id)
            if rid in cached_sp_eval_ids:
                cached_sp_energies[rid] = None if r.r_energy_eh is None else float(r.r_energy_eh)
        _atomic_write_json(
            sp_cache_path,
            {
                "schema": "rxnrlvr-v3-1-shared-reactant-sp/v1",
                "blind_npz_sha256": blind_sha,
                "oracle": oracle_name,
                "cumulative_sp_calls": int(cumulative_sp_calls),
                "evaluated_ids": sorted(cached_sp_eval_ids),
                "energies_eh": cached_sp_energies,
            },
        )

        eff_workers = 1 if oracle_name == "mock" else max(1, int(args.workers))
        executor: ProcessPoolExecutor | None = None
        if eff_workers > 1:
            v_kwargs = {
                "reward_cfg": asdict(verifier.cfg),
                "n_lanczos": verifier.n_lanczos,
                "use_exact_hessian": verifier.use_exact_hessian,
                "check_irc": verifier.check_irc,
                "irc_steps": verifier.irc_steps,
                "delta_bohr": verifier.delta_bohr,
            }
            executor = ProcessPoolExecutor(
                max_workers=eff_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_verify_worker,
                initargs=(oracle_name, {}, v_kwargs),
            )
        try:
            for arm_n, ckpt_p in arm_entries:
                if arm_n in resumed_arms:
                    continue
                rem = max(0, max_total - total_calls)
                per_cap = min(rem, int(args.per_arm_max_oracle_calls)) if args.per_arm_max_oracle_calls is not None else rem
                rep = _evaluate_checkpoint_on_records(
                    arm_n,
                    ckpt_p,
                    records,
                    verifier,
                    device=dev,
                    k_max=k_max,
                    n_ode_steps=int(args.n_ode_steps),
                    gad_steps=int(args.gad_steps),
                    use_mode_seed=args.use_mode_seed,
                    seed=arm_seeds[arm_n],
                    max_calls=per_cap,
                    strict_hard_budget=not bool(args.no_strict_hard_budget),
                    verify_call_reserve=args.verify_call_reserve,
                    gad_call_reserve=args.gad_call_reserve,
                    executor=executor,
                    n_workers=eff_workers,
                    collect_candidates=True,
                )
                rep["schema"] = "rxnrlvr-v3-1-world-c-arm/v1"
                rep["oracle"] = oracle_name
                rep["n_lanczos"] = int(args.n_lanczos)
                rep["irc_steps"] = int(args.irc_steps)
                rep["seed"] = int(arm_seeds[arm_n])
                rep["use_mode_seed"] = args.use_mode_seed
                rep["blind_npz_path"] = str(args.blind_npz)
                rep["blind_npz_sha256"] = blind_sha
                rep["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                total_calls += int(rep["oracle_calls"])
                _atomic_write_json(out_dir / f"world_c_arm_{_safe_slug(arm_n)}.json", rep)
                arm_reports[arm_n] = rep
                print(
                    f"[WORLD_C] arm={arm_n} calls={rep['oracle_calls']} cum={total_calls}/{max_total} "
                    f"cands={rep['n_verified_candidates']} hit={rep['budget_hit']}",
                    flush=True,
                )

            if args.include_segad and SEGAD_ARM_NAME not in resumed_arms:
                seg_trials = seg_trials_eff
                neural_calls = [
                    int(rep["oracle_calls"]) for an, rep in arm_reports.items() if an != SEGAD_ARM_NAME
                ]
                rem = max(0, max_total - total_calls)
                if args.segad_max_oracle_calls is not None:
                    seg_cap = min(rem, int(args.segad_max_oracle_calls))
                elif neural_calls:
                    seg_cap = min(rem, max(0, int(round(float(np.mean(neural_calls))))))
                elif args.per_arm_max_oracle_calls is not None:
                    seg_cap = min(rem, int(args.per_arm_max_oracle_calls))
                else:
                    seg_cap = rem
                rep = _evaluate_classical_segad_on_records(
                    records,
                    verifier,
                    n_trials=seg_trials,
                    gad_steps=seg_gad_eff,
                    seed=seg_seed,
                    max_calls=seg_cap,
                    strict_hard_budget=not bool(args.no_strict_hard_budget),
                    verify_call_reserve=args.verify_call_reserve,
                    gad_call_reserve=args.gad_call_reserve,
                    executor=executor,
                    n_workers=eff_workers,
                    collect_candidates=True,
                )
                rep["schema"] = "rxnrlvr-v3-1-world-c-arm/v1"
                rep["oracle"] = oracle_name
                rep["n_lanczos"] = int(args.n_lanczos)
                rep["irc_steps"] = int(args.irc_steps)
                rep["seed"] = int(seg_seed)
                rep["use_mode_seed"] = "never"
                rep["blind_npz_path"] = str(args.blind_npz)
                rep["blind_npz_sha256"] = blind_sha
                rep["equal_budget_target_calls"] = seg_cap
                rep["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                total_calls += int(rep["oracle_calls"])
                _atomic_write_json(out_dir / f"world_c_arm_{_safe_slug(SEGAD_ARM_NAME)}.json", rep)
                arm_reports[SEGAD_ARM_NAME] = rep
                print(
                    f"[WORLD_C] arm={SEGAD_ARM_NAME} calls={rep['oracle_calls']} cap={seg_cap} "
                    f"cum={total_calls}/{max_total} cands={rep['n_verified_candidates']}",
                    flush=True,
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    k_values = _k_reporting_list(k_max)
    paired_vs_a: dict[str, Any] = {}
    if "A" in arm_reports:
        for arm_n, rep in sorted(arm_reports.items()):
            if arm_n == "A":
                continue
            extra_k = int(rep.get("k_max", 0)) if (arm_n == SEGAD_ARM_NAME and int(rep.get("k_max", 0)) > k_max) else None
            paired_vs_a[arm_n] = _paired_stats_vs_baseline(arm_reports["A"], rep, k_values, extra_other_k=extra_k)

    compact_arms = {
        arm_n: {k: v for k, v in rep.items() if k != "candidates"}
        for arm_n, rep in sorted(arm_reports.items())
    }
    summary = {
        "schema": "rxnrlvr-v3-1-world-c-summary/v1",
        "issue": "#11",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "device": str(dev),
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "g0_check": g0_info,
        "oracle": oracle_name,
        "blind_npz_path": str(args.blind_npz),
        "blind_npz_sha256": blind_sha,
        "n_reactants": len(records),
        "k_max": k_max,
        "gad_steps": int(args.gad_steps),
        "max_oracle_calls": max_total,
        "shared_reactant_sp_calls": int(cumulative_sp_calls),
        "new_reactant_sp_calls_this_run": int(new_sp_calls),
        "total_oracle_calls": int(total_calls),
        "dft_calls_used": 0,
        "resumed_arms": sorted(resumed_arms),
        "arm_order": sorted(arm_reports.keys()),
        "arms": compact_arms,
        "paired_vs_A": paired_vs_a,
        "wall_sec": round(time.monotonic() - t0, 3),
    }
    out_path = out_dir / "v3_1_world_c_summary.json"
    _atomic_write_json(out_path, summary)
    print(f"=== [V3-1 WORLD_C DONE] arms={len(arm_reports)} calls={total_calls} dft=0 out={out_path} ===", flush=True)
    return 0


def _assemble_online_evidence(
    *,
    train_runs_dir: Path | None,
    dev_curve_json: Path | None,
    fixed_x0_json: Path | None,
    world_c_dir: Path | None,
    export_summary: dict[str, Any],
) -> dict[str, Any]:
    train_summaries: dict[str, Any] = {}
    train_calls = 0
    train_dft = 0
    if train_runs_dir is not None and train_runs_dir.is_dir():
        for fp in sorted(train_runs_dir.glob("**/arm_*_summary.json")):
            data = json.loads(fp.read_text(encoding="utf-8"))
            key = f"{data.get('arm')}{'_' + data['tag'] if data.get('tag') else ''}"
            if key in train_summaries:
                raise ValueError(
                    f"Duplicate training summary key {key!r}: {train_summaries[key]['summary_path']} and {fp}"
                )
            d_dft = int(data.get("dft_calls_used", 0))
            if d_dft != 0:
                raise AssertionError(f"Non-zero dft_calls_used ({d_dft}) in {fp}")
            train_summaries[key] = {
                "summary_path": str(fp),
                "summary_sha256": file_sha256(fp),
                "arm": data.get("arm"),
                "mode": data.get("mode"),
                "oracle_calls_used": int(data.get("oracle_calls_used", 0)),
                "dft_calls_used": d_dft,
                "all_fail_non_one_r_pos_adv_frac": data.get("all_fail_non_one_r_pos_adv_frac"),
                "cumulative_status_counts": data.get("cumulative_status_counts"),
                "final_checkpoint_sha256": data.get("final_checkpoint_sha256"),
                "milestone_checkpoints": data.get("milestone_checkpoints"),
                "elite_buffer_sha256": data.get("elite_buffer_sha256"),
                "wall_sec": data.get("wall_sec"),
                "gpu_sec": data.get("gpu_sec"),
            }
            train_calls += int(data.get("oracle_calls_used", 0))
            train_dft += d_dft

    dev_obj = None
    dev_calls = 0
    dev_dft = 0
    if dev_curve_json is not None and dev_curve_json.is_file():
        d = json.loads(dev_curve_json.read_text(encoding="utf-8"))
        dev_calls = int(d.get("total_oracle_calls", 0))
        dev_dft = int(d.get("dft_calls_used", 0))
        if dev_dft != 0:
            raise AssertionError(f"Non-zero dft_calls_used ({dev_dft}) in {dev_curve_json}")
        dev_obj = {
            "path": str(dev_curve_json),
            "sha256": file_sha256(dev_curve_json),
            "total_oracle_calls": dev_calls,
            "dft_calls_used": dev_dft,
            "n_entries": len(d.get("entries", [])),
            "entries": d.get("entries", []),
        }

    fx_obj = None
    fx_calls = 0
    fx_dft = 0
    if fixed_x0_json is not None and fixed_x0_json.is_file():
        d = json.loads(fixed_x0_json.read_text(encoding="utf-8"))
        fx_calls = int(d.get("total_oracle_calls", 0))
        fx_dft = int(d.get("dft_calls_used", 0))
        if fx_dft != 0:
            raise AssertionError(f"Non-zero dft_calls_used ({fx_dft}) in {fixed_x0_json}")
        fx_obj = {
            "path": str(fixed_x0_json),
            "sha256": file_sha256(fixed_x0_json),
            "total_oracle_calls": fx_calls,
            "dft_calls_used": fx_dft,
            "frozen_x0_sha256": d.get("frozen_x0_sha256"),
            "control_result": d.get("control_result"),
        }

    wc_obj = None
    wc_calls = 0
    wc_dft = 0
    if world_c_dir is not None and (world_c_dir / "v3_1_world_c_summary.json").is_file():
        wfp = world_c_dir / "v3_1_world_c_summary.json"
        d = json.loads(wfp.read_text(encoding="utf-8"))
        wc_calls = int(d.get("total_oracle_calls", 0))
        wc_dft = int(d.get("dft_calls_used", 0))
        if wc_dft != 0:
            raise AssertionError(f"Non-zero dft_calls_used ({wc_dft}) in {wfp}")
        wc_obj = {
            "path": str(wfp),
            "sha256": file_sha256(wfp),
            "total_oracle_calls": wc_calls,
            "dft_calls_used": wc_dft,
            "arms": d.get("arms"),
            "paired_vs_A": d.get("paired_vs_A"),
        }

    export_dft = int(export_summary.get("dft_calls_used", 0))
    if export_dft != 0:
        raise AssertionError(f"Non-zero dft_calls_used ({export_dft}) in export_summary")
    total_dft = train_dft + dev_dft + fx_dft + wc_dft + export_dft

    return {
        "schema": "rxnrlvr-v3-1-six-arm-matrix-online/v1",
        "issue": "#11",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "total_oracle_calls_accounting": {
            "training_calls": train_calls,
            "dev_curve_calls": dev_calls,
            "fixed_x0_calls": fx_calls,
            "world_c_calls": wc_calls,
            "grand_total_oracle_calls": train_calls + dev_calls + fx_calls + wc_calls,
            "total_dft_calls": total_dft,
        },
        "training_runs": train_summaries,
        "dev_curve": dev_obj,
        "fixed_x0_control": fx_obj,
        "world_c": wc_obj,
        "blind_queue_export": export_summary,
    }


def _run_export_queue(args: argparse.Namespace, t0: float) -> int:
    input_files: list[Path] = []
    seen_resolved: set[Path] = set()
    raw_paths: list[Path] = []
    if args.arm_eval_json:
        raw_paths.extend(Path(p) for p in args.arm_eval_json)
    if args.world_c_dir is not None and args.world_c_dir.is_dir():
        raw_paths.extend(sorted(args.world_c_dir.glob("world_c_arm_*.json")))
    for fp in raw_paths:
        res = fp.resolve()
        if res not in seen_resolved:
            seen_resolved.add(res)
            input_files.append(fp)
    if not input_files:
        raise ValueError("export_queue requires --world-c-dir containing world_c_arm_*.json or --arm-eval-json.")

    raw_candidates: list[dict[str, Any]] = []
    source_files_meta: list[dict[str, Any]] = []
    seen_arms: dict[str, Path] = {}
    expected_blind_sha: str | None = None
    for fp in input_files:
        if not fp.is_file():
            raise FileNotFoundError(f"Arm evaluation JSON not found: {fp}")
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != "rxnrlvr-v3-1-world-c-arm/v1":
            raise ValueError(
                f"Invalid schema in {fp}: expected 'rxnrlvr-v3-1-world-c-arm/v1', got {data.get('schema') if isinstance(data, dict) else type(data).__name__!r}"
            )
        arm_name = data.get("arm")
        if not isinstance(arm_name, str) or not arm_name.strip():
            raise ValueError(f"Missing/empty 'arm' field in {fp}")
        if arm_name in seen_arms:
            raise ValueError(f"Duplicate arm {arm_name!r} across {seen_arms[arm_name]} and {fp}")
        seen_arms[arm_name] = fp
        b_sha = data.get("blind_npz_sha256")
        if not isinstance(b_sha, str) or not b_sha.strip():
            raise ValueError(f"Missing/empty 'blind_npz_sha256' in {fp}")
        if expected_blind_sha is None:
            expected_blind_sha = b_sha
        elif b_sha != expected_blind_sha:
            raise ValueError(
                f"Mismatched blind_npz_sha256 in {fp}: expected {expected_blind_sha!r}, got {b_sha!r}"
            )
        cands = list(data.get("candidates", []))
        for c in cands:
            c_arm = c.get("arm")
            if c_arm is None:
                c = dict(c)
                c["arm"] = arm_name
            elif str(c_arm) != arm_name:
                raise ValueError(f"Candidate arm {c_arm!r} does not match file arm {arm_name!r} in {fp}")
            raw_candidates.append(c)
        source_files_meta.append({"path": str(fp), "sha256": file_sha256(fp), "arm": arm_name, "n_candidates": len(cands)})

    anon_queue, mapping_key, stats = cluster_and_blind_candidates(
        raw_candidates,
        rmsd_tol_ang=float(args.rmsd_tol_ang),
        shuffle_seed=int(args.shuffle_seed),
        allow_improper_reflection=bool(args.allow_improper_reflection_dedup),
    )

    out_dir = args.out_dir if args.out_dir is not None else (args.world_c_dir or (DEFAULT_RUNS_DIR / "blind_queue"))
    out_dir.mkdir(parents=True, exist_ok=True)
    anon_path = out_dir / "v3_1_blind_dft_queue_anon.json"
    map_path = out_dir / "v3_1_arm_mapping_key.json"
    sum_path = out_dir / "v3_1_export_summary.json"

    _atomic_write_json(anon_path, anon_queue)
    anon_sha = file_sha256(anon_path)

    # Re-read written anonymous queue and verify blinding on disk bytes as final guard.
    assert_queue_json_blinded(
        json.loads(anon_path.read_text(encoding="utf-8")),
        observed_arm_labels=set(stats["observed_arms"]),
    )

    mapping_key["anon_queue_path"] = str(anon_path)
    mapping_key["anon_queue_sha256"] = anon_sha
    _atomic_write_json(map_path, mapping_key)
    map_sha = file_sha256(map_path)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    export_summary = {
        "schema": "rxnrlvr-v3-1-export-summary/v1",
        "issue": "#11",
        "timestamp_utc": ts_utc,
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "dedup_rmsd_tol_ang": float(args.rmsd_tol_ang),
        "n_raw_candidates": stats["n_raw_candidates"],
        "n_unique_candidates": stats["n_unique_candidates"],
        "n_reactants": stats["n_reactants"],
        "dedup_ratio": stats["dedup_ratio"],
        "observed_arms": stats["observed_arms"],
        "arm_raw_counts": stats["arm_raw_counts"],
        "arm_unique_cluster_counts": stats["arm_unique_cluster_counts"],
        "anon_queue_path": str(anon_path),
        "anon_queue_sha256": anon_sha,
        "mapping_key_path": str(map_path),
        "mapping_key_sha256": map_sha,
        "source_arm_eval_files": source_files_meta,
        "dft_calls_used": 0,
        "wall_sec": round(time.monotonic() - t0, 3),
    }
    _atomic_write_json(sum_path, export_summary)

    if args.out_evidence is not None:
        evidence = _assemble_online_evidence(
            train_runs_dir=args.train_runs_dir,
            dev_curve_json=args.dev_curve_json,
            fixed_x0_json=args.fixed_x0_json,
            world_c_dir=args.world_c_dir,
            export_summary=export_summary,
        )
        _atomic_write_json(args.out_evidence, evidence)

    print(
        f"=== [V3-1 EXPORT_QUEUE DONE] raw={stats['n_raw_candidates']} unique={stats['n_unique_candidates']} "
        f"ratio={stats['dedup_ratio']:.2f} anon_sha={anon_sha[:12]} map_sha={map_sha[:12]} ===",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="V3-1 (#11): Dev/fixed-x0/World-C evaluation and blinded DFT queue export (0 DFT calls)."
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=("dev_curve", "fixed_x0", "world_c", "export_queue"),
    )
    ap.add_argument("--oracle", type=str, default="tblite_gfn2_xtb", help="Allowed: tblite_gfn2_xtb | mock.")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--sft-ckpt", type=Path, default=DEFAULT_SFT_CKPT)
    ap.add_argument("--arms", type=str, nargs="*", default=None)
    ap.add_argument("--ckpt-spec", type=str, action="append", default=None, help="Repeatable ARM:STAGE:PATH (dev_curve).")
    ap.add_argument("--arm-ckpt", type=str, action="append", default=None, help="Repeatable ARM:PATH (world_c).")
    ap.add_argument("--dev-npz", type=Path, default=DEFAULT_DEV_NPZ)
    ap.add_argument("--blind-npz", type=Path, default=DEFAULT_BLIND_NPZ)
    ap.add_argument("--allow-custom-dev-path", action="store_true")
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--n-ode-steps", type=int, default=24)
    ap.add_argument("--gad-steps", type=int, default=12)
    ap.add_argument("--use-mode-seed", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--n-lanczos", type=int, default=6)
    ap.add_argument("--irc-steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-oracle-calls", type=int, default=None)
    ap.add_argument("--per-arm-max-oracle-calls", type=int, default=None)
    ap.add_argument("--verify-call-reserve", type=int, default=None)
    ap.add_argument("--gad-call-reserve", type=int, default=None)
    ap.add_argument("--no-strict-hard-budget", action="store_true")
    ap.add_argument("--include-segad", action="store_true")
    ap.add_argument("--segad-trials", type=int, default=None)
    ap.add_argument("--segad-max-oracle-calls", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    # fixed_x0 args
    ap.add_argument("--d1-ckpt", type=Path, default=None)
    ap.add_argument("--x0-source", choices=("sft", "perturb", "json"), default="sft")
    ap.add_argument("--x0-json", type=Path, default=None)
    ap.add_argument("--stationary-grad-rms-tol", type=float, default=2.5e-3)
    # export_queue & evidence assembly args
    ap.add_argument("--world-c-dir", type=Path, default=None)
    ap.add_argument("--arm-eval-json", type=Path, action="append", default=None)
    ap.add_argument("--rmsd-tol-ang", type=float, default=0.05)
    ap.add_argument(
        "--allow-improper-reflection-dedup",
        action="store_true",
        help="Use O(3) Kabsch RMSD (also merges mirror-image enantiomers); default is SO(3) proper rotations only.",
    )
    ap.add_argument("--shuffle-seed", type=int, default=20261218)
    ap.add_argument("--out-evidence", type=Path, default=None)
    ap.add_argument("--train-runs-dir", type=Path, default=None)
    ap.add_argument("--dev-curve-json", type=Path, default=None)
    ap.add_argument("--fixed-x0-json", type=Path, default=None)
    # G0 guard
    ap.add_argument("--g0-manifest", type=Path, default=DEFAULT_G0_MANIFEST)
    ap.add_argument("--g0-pilot-gpu4pyscf", type=Path, default=DEFAULT_G0_PILOT_G4P)
    ap.add_argument("--g0-pilot-generativeqc", type=Path, default=DEFAULT_G0_PILOT_GQC)
    ap.add_argument("--skip-g0-check", action="store_true")
    return ap


def run(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    t0 = time.monotonic()

    if args.mode == "export_queue":
        return _run_export_queue(args, t0)

    # Validate oracle BEFORE touching disk/G0 so forbidden DFT oracles fail immediately.
    validate_online_oracle_name(args.oracle)
    if args.skip_g0_check:
        g0_info: dict[str, Any] = {"checked": False, "skipped_by_flag": True}
    else:
        g0_info = verify_gate_v3_g0_passed(
            manifest_path=args.g0_manifest,
            pilot_gpu4pyscf_path=args.g0_pilot_gpu4pyscf,
            pilot_generativeqc_path=args.g0_pilot_generativeqc,
        )
    dev = _resolve_device(args.device)
    if args.mode == "dev_curve":
        return _run_dev_curve(args, g0_info, dev, t0)
    if args.mode == "fixed_x0":
        return _run_fixed_x0(args, g0_info, dev, t0)
    if args.mode == "world_c":
        return _run_world_c(args, g0_info, dev, t0)
    raise ValueError(f"Unknown mode: {args.mode!r}")


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
