#!/usr/bin/env python3
"""V4-1: Self-contained single-ended RLVR / DiffusionNFT training, online eval, and anon export CLI.

Strictly enforces:
- Single-threaded OpenMP/BLAS before any numeric/package import (n2 192-core tblite safety).
- Zero DFT / black-box auditor calls (only ``tblite_gfn2_xtb`` or ``mock`` accepted).
- Strict R-only single-ended dataset loading (``load_records_npz(..., require_single_ended=True)``).
- Runtime orthogonal toggle invariants (``validate_arm_invariants``) and ``all_fail_pos_adv == 0.0``.
- Optional ``--zero-spin-cond`` ablation that zeros ``charge/uhf/s_r/q_glob`` on *model* inputs only
  while keeping exact ``charge`` and ``uhf`` for the quantum oracle and exported candidates.
- Optional strictly blinded anonymous candidate export under ``--export-anon-dir`` (mapping key
  sealed separately inside ``--out-dir``).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import math
import multiprocessing as mp
import re
import shutil
import socket
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rxnrlvr.data import load_records_npz, validate_manifest_split_role
from rxnrlvr.geometry import covalent_adjacency, min_interatomic_distance
from rxnrlvr.io_utils import (
    assert_no_blind_key_fields,
    atomic_write_json as _io_atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_bytes,
    sha256_file,
)
from rxnrlvr.models.flow import (
    ConservedSaddleConfig,
    collate_records,
    extract_coords_and_be,
    extract_modes,
)
from rxnrlvr.oracles import (
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    PERIODIC_TABLE_ELEMENTS,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.rlvr.metrics import wilson_ci
from rxnrlvr.rlvr.trainer import (
    ALL_STATUS_KEYS,
    ARM_DISPLAY_NAMES,
    SingleEndedRLVRTrainer,
    _extract_canonical_mode_mw,
    _init_verify_worker,
    _make_budget_exhausted_result,
    _run_gad_single_with_seed,
    _run_verify_single_with_seed,
    _strip_record_for_single_ended,
    _worker_gad_single,
    _worker_verify_single,
    is_valid_event_result,
    is_verified_one_r_result,
    load_checkpoint,
    make_arm_model_config,
    make_arm_train_config,
    mask_batch_zero_spin_cond,
    normalize_arm_name,
    validate_arm_invariants,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig, VerificationResult

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INIT_CKPT = default_data_dir() / "runs" / "v2_1b" / "se3d_seed0.pt"
DEFAULT_RL_POOL = default_data_dir() / "frozen_v4" / "v4_radical_rl_pool.npz"
DEFAULT_OUT_BASE = default_data_dir() / "v4"
SEGAD_ARM_NAME = "Classical_SE_GAD"

file_sha256 = sha256_file

ALLOWED_ARMS: tuple[str, ...] = (
    "A",
    SEGAD_ARM_NAME,
    "B_v4",
    "D1_v4",
    "G_NFT",
    "H_NFT_D1",
    "B",
    "D1",
    "E",
)
V4_ARMS: frozenset[str] = frozenset({"B_v4", "D1_v4", "G_NFT", "H_NFT_D1"})

ALLOWED_ONLINE_ORACLES: frozenset[str] = frozenset({"tblite_gfn2_xtb", "mock"})
FORBIDDEN_ORACLES: frozenset[str] = frozenset(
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

_FORBIDDEN_ANON_KEY_EXACT: frozenset[str] = frozenset(
    {"arm", "arm_name", "method", "model", "seed", "checkpoint", "ckpt", "tag", "source", "k_index", "parent_rank"}
)
_FORBIDDEN_ANON_KEY_SUBSTRINGS: tuple[str, ...] = (
    "arm_",
    "_arm",
    "ckpt",
    "checkpoint",
    "method",
    "policy",
    "grpo",
    "nft",
    "distill",
    "segad",
    "epoch",
    "iter",
)
_FORBIDDEN_ANON_VALUE_TOKENS: tuple[str, ...] = (
    "classical_se_gad",
    "segad",
    "se_gad",
    "frozen_sft",
    "pure_flow_grpo",
    "pure_diffusionnft",
    "diffusionnft",
    "grpo",
    "distill",
    "factorized",
    "rxnrlvr",
    "d1_v4",
    "b_v4",
    "g_nft",
    "h_nft_d1",
    "h_nft",
)
_UUID_V4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_HEX_KEY_RE = re.compile(r"^[0-9a-f]{8,64}$")
_WL3_DISPLAY_RE = re.compile(r"^WL\d+:", re.IGNORECASE)


def validate_online_oracle_name(name: str) -> str:
    """Strictly allow only ``tblite_gfn2_xtb`` or ``mock``; reject all DFT/auditor oracles."""
    key = name.strip().lower()
    if key in FORBIDDEN_ORACLES or "dft" in key or "pyscf" in key or "generativeqc" in key or "gqc" in key:
        raise ValueError(
            f"V4-1 strictly forbids DFT / black-box auditor oracle {name!r} (0 DFT calls allowed). "
            "Use --oracle tblite_gfn2_xtb or --oracle mock."
        )
    if key not in ALLOWED_ONLINE_ORACLES:
        raise ValueError(f"Unsupported oracle {name!r}. Allowed: {sorted(ALLOWED_ONLINE_ORACLES)}.")
    return key


class ReactantOnlyMultiMockOracle(QuantumOracle):
    """Lightweight E(3)-invariant analytical double-well mock oracle built strictly from reactant R."""

    name = "v4_1_mock"
    capabilities = OracleCapabilities(
        name="v4_1_mock",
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


def build_online_oracle(
    name: str,
    reference_reactants: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> QuantumOracle:
    key = validate_online_oracle_name(name)
    if key == "mock":
        return ReactantOnlyMultiMockOracle(reference_reactants=reference_reactants)
    oracle = build_oracle(key)
    if bool(oracle.capabilities.is_non_circular_auditor):
        raise ValueError(f"Refusing non-circular auditor oracle {name!r} in V4-1.")
    return oracle


def _sanitize_json(obj: Any) -> Any:
    return sanitize_json_obj(obj)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    _io_atomic_write_json(path, payload, write_sha256=False)
    return path


def _safe_git_sha(root: Path) -> str:
    return safe_git_sha(root)


def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(dev_arg)


def _parse_milestones(raw: str | None) -> tuple[int, ...]:
    if not raw or not raw.strip():
        return ()
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        out.append(int(s))
    return tuple(sorted(set(out)))


def _parse_eval_splits(raw_items: list[str] | None) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for item in raw_items or []:
        for tok in item.split(","):
            s = tok.strip()
            if not s:
                continue
            if "=" not in s:
                raise ValueError(f"Invalid --eval-splits entry {s!r}; expected 'name=path.npz'.")
            name, path_str = s.split("=", 1)
            name = name.strip()
            path_str = path_str.strip()
            if not name or not path_str:
                raise ValueError(f"Invalid --eval-splits entry {s!r}; empty name or path.")
            if name in seen:
                raise ValueError(f"Duplicate eval split name {name!r}.")
            seen.add(name)
            parsed.append((name, Path(path_str)))
    return parsed


def _milestone_label(calls: int) -> str:
    if calls > 0 and calls % 1000 == 0:
        return f"{calls // 1000}k"
    return f"calls{calls}"


def _rename_milestone_files(milestone_records: list[dict[str, Any]], out_dir: Path) -> list[dict[str, Any]]:
    renamed: list[dict[str, Any]] = []
    for rec in milestone_records:
        m_calls = int(rec["milestone_calls"])
        label = _milestone_label(m_calls)
        src_pt = Path(rec["path"])
        dst_pt = out_dir / f"ckpt_{label}.pt"
        if src_pt.is_file() and src_pt.resolve() != dst_pt.resolve():
            src_pt.replace(dst_pt)
        pt_sha = file_sha256(dst_pt) if dst_pt.is_file() else rec.get("sha256")
        snap_out: str | None = rec.get("elite_buffer_snapshot")
        snap_sha: str | None = rec.get("elite_buffer_snapshot_sha256")
        if snap_out:
            src_buf = Path(snap_out)
            dst_buf = out_dir / f"elite_buffer_{label}.npz"
            if src_buf.is_file() and src_buf.resolve() != dst_buf.resolve():
                src_buf.replace(dst_buf)
            snap_out = str(dst_buf)
            snap_sha = file_sha256(dst_buf) if dst_buf.is_file() else snap_sha
        entry = dict(rec)
        entry.update(
            {
                "label": label,
                "path": str(dst_pt),
                "sha256": pt_sha,
                "elite_buffer_snapshot": snap_out,
                "elite_buffer_snapshot_sha256": snap_sha,
            }
        )
        renamed.append(entry)
    return renamed


def _load_model_for_training(init_ckpt: Path, canon_arm: str, device: torch.device) -> tuple[Any, dict[str, Any]]:
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Initial checkpoint not found: {init_ckpt}")
    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    base_cfg = ConservedSaddleConfig.from_dict(payload["model_config"])
    target_cfg = make_arm_model_config(base_cfg, canon_arm)
    base_d = base_cfg.to_dict()
    tgt_d = target_cfg.to_dict()
    overrides = {k: v for k, v in tgt_d.items() if base_d.get(k) != v}
    del payload
    return load_checkpoint(
        init_ckpt,
        device=device,
        use_ema=True,
        config_overrides=overrides if overrides else None,
    )


def _classical_se_gad_seeds(z: np.ndarray, r_coords: np.ndarray, n_trials: int, seed: int) -> list[np.ndarray]:
    """Product-free classical single-ended reactant perturbations (bond-stretch + random kick)."""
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


def _reserve_for_item(
    verifier: MatrixFreeSaddleVerifier,
    n_atoms: int,
    *,
    gad_steps: int,
    need_r_sp: bool,
    observed_max: int,
) -> int:
    if gad_steps > 0 and hasattr(verifier, "worst_case_gad_calls"):
        base = int(verifier.worst_case_gad_calls(int(n_atoms), int(gad_steps), need_r_sp=bool(need_r_sp)))
        return max(1, base, int(observed_max))
    if gad_steps <= 0 and hasattr(verifier, "worst_case_verify_calls"):
        base = int(verifier.worst_case_verify_calls(int(n_atoms), need_r_sp=bool(need_r_sp)))
        return max(1, base, int(observed_max))
    sp_calls = 2 if need_r_sp else 1
    hess_calls = (6 * int(n_atoms)) if verifier.use_exact_hessian else (2 * max(int(verifier.n_lanczos), 0))
    irc_lbfgs = max(int(getattr(verifier, "irc_lbfgs_finish_steps", 0)), 0)
    irc_calls = (2 * (max(int(verifier.irc_steps), 0) + irc_lbfgs)) if verifier.check_irc else 0
    v_base = max(1, sp_calls + hess_calls + irc_calls)
    if gad_steps > 0:
        gad_prfo = max(int(getattr(verifier, "gad_finish_prfo_steps", 0)), 0)
        return max(1, 3 * int(gad_steps) + gad_prfo + v_base, observed_max)
    return max(v_base, observed_max)


def _dispatch_eval_with_budget(
    payloads: list[tuple[Any, ...]],
    verifier: MatrixFreeSaddleVerifier,
    *,
    gad_steps: int,
    max_calls: int,
    strict_hard_budget: bool,
    executor: ProcessPoolExecutor | None,
    n_workers: int,
) -> tuple[list[np.ndarray], list[VerificationResult], int, bool]:
    n_tot = len(payloads)
    if n_tot == 0:
        return [], [], 0, False

    refined_list: list[np.ndarray] = [np.asarray(p[1], dtype=np.float64) for p in payloads]
    results: list[VerificationResult] = [_make_budget_exhausted_result(n_oracle_evals=0) for _ in payloads]
    calls_used = 0
    observed_max = 0
    budget_hit = False

    if executor is not None and n_workers > 1:
        worker_fn = _worker_gad_single if gad_steps > 0 else _worker_verify_single
        wave_cap = max(n_workers * 2, n_workers)
        idx = 0
        while idx < n_tot:
            rem = max(0, int(max_calls) - calls_used)
            n_wave = 0
            if strict_hard_budget:
                reserved = 0
                while idx + n_wave < n_tot and n_wave < wave_cap:
                    p = payloads[idx + n_wave]
                    res_i = _reserve_for_item(
                        verifier, len(p[0]), gad_steps=gad_steps, need_r_sp=(p[7] is None), observed_max=observed_max
                    )
                    if reserved + res_i > rem:
                        break
                    reserved += res_i
                    n_wave += 1
                if n_wave == 0:
                    budget_hit = True
                    break
            else:
                n_wave = min(wave_cap, n_tot - idx)
            chunk = payloads[idx : idx + n_wave]
            outs = list(executor.map(worker_fn, chunk))
            for off, out in enumerate(outs):
                if gad_steps > 0:
                    xr, vr = out  # type: ignore[misc]
                    refined_list[idx + off] = np.asarray(xr, dtype=np.float64)
                    results[idx + off] = vr
                else:
                    vr = out  # type: ignore[assignment]
                    results[idx + off] = vr
                ev = int(vr.n_oracle_evals)
                calls_used += ev
                if ev > 0:
                    observed_max = max(observed_max, ev)
            idx += n_wave
            if strict_hard_budget and idx < n_tot and calls_used >= int(max_calls):
                budget_hit = True
                break
        if idx < n_tot:
            budget_hit = True
        return refined_list, results, calls_used, budget_hit

    for i, p in enumerate(payloads):
        if strict_hard_budget:
            res_i = _reserve_for_item(
                verifier, len(p[0]), gad_steps=gad_steps, need_r_sp=(p[7] is None), observed_max=observed_max
            )
            if calls_used + res_i > int(max_calls):
                budget_hit = True
                continue
        mol_ts = MoleculeInput(p[0], p[1], charge=float(p[3]), uhf=int(p[4]))
        mol_r = MoleculeInput(p[0], p[2], charge=float(p[3]), uhf=int(p[4]))
        if gad_steps > 0:
            seed_mw = p[9] if len(p) > 9 else None
            r_mol, vr = _run_gad_single_with_seed(
                verifier,
                mol_ts,
                mol_r,
                b_r=p[5],
                b_pred=p[6],
                gad_steps=int(p[8]),
                e_r_eh=p[7],
                seed_mode_mw=seed_mw,
            )
            refined_list[i] = np.asarray(r_mol.coords_ang, dtype=np.float64)
        else:
            seed_mw = p[8] if len(p) > 8 else None
            vr = _run_verify_single_with_seed(
                verifier,
                mol_ts,
                mol_r,
                b_r=p[5],
                b_pred=p[6],
                e_r_eh=p[7],
                seed_mode_mw=seed_mw,
            )
        results[i] = vr
        ev = int(vr.n_oracle_evals)
        calls_used += ev
        if ev > 0:
            observed_max = max(observed_max, ev)
    return refined_list, results, calls_used, budget_hit


def _precompute_reactant_energies(
    records: list[Any], oracle: QuantumOracle, *, max_calls: int, strict_hard_budget: bool
) -> tuple[int, bool]:
    """Recompute reactant SP energies with active oracle (never reusing stale cross-PES energies)."""
    if not records:
        return 0, False
    n_eval = len(records) if not strict_hard_budget else min(len(records), max(0, int(max_calls)))
    if n_eval == 0:
        for rec in records:
            rec.r_energy_eh = None
        return 0, True
    mols = [
        MoleculeInput(r.atomic_numbers, r.r_coords_ang, charge=float(r.charge), uhf=int(r.uhf))
        for r in records[:n_eval]
    ]
    res = oracle.evaluate_batch(mols, want_forces=False)
    for rec, ok, e_eh in zip(records[:n_eval], res.converged, res.energies_eh, strict=True):
        rec.r_energy_eh = float(e_eh) if (bool(ok) and np.isfinite(e_eh)) else None
    for rec in records[n_eval:]:
        rec.r_energy_eh = None
    return int(n_eval), (n_eval < len(records))


def assert_anon_export_clean(anon_payload: dict[str, Any], *, observed_arm: str) -> None:
    """Fail-closed check ensuring zero arm/method/seed identifiers leak into anonymous candidate JSON."""
    try:
        assert_no_blind_key_fields(anon_payload, context="v4_1_anon_export")
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc
    violations: list[str] = []
    extra_tokens = set(_FORBIDDEN_ANON_VALUE_TOKENS)
    for disp in ARM_DISPLAY_NAMES.values():
        if len(disp) >= 2:
            extra_tokens.add(disp.lower())
    arm_low = observed_arm.strip().lower()
    if len(arm_low) >= 2:
        extra_tokens.add(arm_low)
    short_tokens = sorted(t for t in extra_tokens if len(t) <= 3)
    long_tokens = sorted(t for t in extra_tokens if len(t) >= 4)
    short_tok_re = (
        re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in short_tokens) + r")(?![a-z0-9])")
        if short_tokens
        else None
    )
    short_arms = {"A", "B", "C", "D", "E", "F", "G", "H"}
    if len(observed_arm.strip()) == 1:
        short_arms.add(observed_arm.strip().upper())

    def _walk(obj: Any, path: str, field_name: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                ks = str(k)
                kl = ks.lower()
                if kl in _FORBIDDEN_ANON_KEY_EXACT:
                    violations.append(f"forbidden key {ks!r} at {path}")
                else:
                    for sub in _FORBIDDEN_ANON_KEY_SUBSTRINGS:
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
                    violations.append(f"invalid candidate_uuid {val!r} at {path}")
                return
            is_hash = field_name == "canonical_channel_key" and bool(_HEX_KEY_RE.match(val))
            is_wl = field_name == "channel_display" and bool(_WL3_DISPLAY_RE.match(val))
            if not (is_hash or is_wl):
                if len(val) == 1 and val.upper() in short_arms:
                    violations.append(f"standalone arm letter {val!r} at {path}")
                if short_tok_re is not None:
                    m = short_tok_re.search(vl)
                    if m is not None:
                        violations.append(f"forbidden short token {m.group(0)!r} in {val!r} at {path}")
                for tok in long_tokens:
                    if tok in vl:
                        violations.append(f"forbidden token {tok!r} in {val!r} at {path}")

    _walk(anon_payload, "$", "")
    if violations:
        raise AssertionError("Anonymous candidate export blinding violation:\n  - " + "\n  - ".join(violations[:12]))


def _evaluate_split(
    split_name: str,
    records_raw: list[Any],
    *,
    arm_label: str,
    model: Any | None,
    verifier: MatrixFreeSaddleVerifier,
    eval_k: int,
    n_ode_steps: int,
    gad_steps_eval: int,
    max_calls: int,
    strict_hard_budget: bool,
    seed: int,
    device: torch.device,
    zero_spin_cond: bool,
    gad_seed_with_predicted_mode: bool,
    stationary_grad_rms_tol: float,
    stationary_grad_max_tol: float,
    executor: ProcessPoolExecutor | None,
    n_workers: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.monotonic()
    records = [_strip_record_for_single_ended(r) for r in records_raw]
    for rec in records:
        rec.ensure_reactant_metadata()

    sp_calls, sp_budget_hit = _precompute_reactant_energies(
        records, verifier.oracle, max_calls=max_calls, strict_hard_budget=strict_hard_budget
    )
    rem_calls = max(0, int(max_calls) - sp_calls)
    is_segad = model is None
    eff_gad_steps = max(1, int(gad_steps_eval)) if is_segad else max(0, int(gad_steps_eval))

    grid: list[list[dict[str, Any]]] = [[] for _ in range(len(records))]
    if is_segad:
        for r_idx, rec in enumerate(records):
            seeds = _classical_se_gad_seeds(rec.atomic_numbers, rec.r_coords_ang, eval_k, seed + 1009 * r_idx)
            for k_i, x_c in enumerate(seeds):
                grid[r_idx].append(
                    {"r_idx": r_idx, "k_index": k_i, "x_c": x_c, "b_c": None, "seed_mw": None}
                )
    else:
        assert model is not None
        model.eval()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        has_mode = bool(model.config.predict_mode)
        do_mode_seed = bool(gad_seed_with_predicted_mode and has_mode)
        with torch.no_grad():
            for r_idx, rec in enumerate(records):
                b1 = collate_records([rec], device=device, mode="single_ended", include_targets=False)
                bk = b1.repeat_interleave(eval_k)
                model_bk = mask_batch_zero_spin_cond(bk) if zero_spin_cond else bk
                if model.config.factorized_event:
                    ev_roll = model.sample_event_policy(model_bk, generator=gen)
                    x_gen, b_gen, u_gen = model.sample_ode_with_mode(
                        model_bk,
                        n_steps=n_ode_steps,
                        deterministic_prior=False,
                        cond_delta_b=ev_roll.delta_b,
                        generator=gen,
                    )
                elif has_mode:
                    x_gen, b_gen, u_gen = model.sample_ode_with_mode(
                        model_bk,
                        n_steps=n_ode_steps,
                        deterministic_prior=False,
                        generator=gen,
                    )
                else:
                    x_gen, b_gen = model.sample_ode(
                        model_bk,
                        n_steps=n_ode_steps,
                        deterministic_prior=False,
                        generator=gen,
                    )
                    u_gen = None
                xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
                us = extract_modes(u_gen, bk.mask)
                for k_i in range(eval_k):
                    seed_mw = None
                    if do_mode_seed and us[k_i] is not None:
                        u_i = np.asarray(us[k_i], dtype=np.float64)
                        un = float(np.linalg.norm(u_i))
                        if np.all(np.isfinite(u_i)) and un > 1.0e-12:
                            seed_mw = u_i / un
                    grid[r_idx].append(
                        {"r_idx": r_idx, "k_index": k_i, "x_c": xs[k_i], "b_c": bs[k_i], "seed_mw": seed_mw}
                    )

    # k-major ordering for balanced coverage if budget hits midway
    items: list[dict[str, Any]] = []
    payloads: list[tuple[Any, ...]] = []
    for k_i in range(eval_k):
        for r_idx, rec in enumerate(records):
            it = grid[r_idx][k_i]
            items.append(it)
            if eff_gad_steps > 0:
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
                        int(eff_gad_steps),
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

    refined_list, res_list, eval_calls, eval_budget_hit = _dispatch_eval_with_budget(
        payloads,
        verifier,
        gad_steps=eff_gad_steps,
        max_calls=rem_calls,
        strict_hard_budget=strict_hard_budget,
        executor=executor,
        n_workers=n_workers,
    )
    for it, ref_x, ver in zip(items, refined_list, res_list, strict=True):
        it["refined_coords_ang"] = ref_x
        it["ver"] = ver

    by_rec: list[list[dict[str, Any]]] = [[] for _ in range(len(records))]
    for it in items:
        by_rec[int(it["r_idx"])].append(it)
    for grp in by_rec:
        grp.sort(key=lambda d: int(d["k_index"]))

    status_counts: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
    ge1 = 0
    ge2 = 0
    ge3 = 0
    any_idx1 = 0
    stat_one_r_samples = 0
    stat_one_r_ge1 = 0
    low_bar_30_ge1 = 0
    low_bar_40_ge1 = 0
    n_executed = 0
    total_uniq_channels = 0
    min_barriers: list[float] = []
    per_reactant: list[dict[str, Any]] = []

    for r_idx, rec in enumerate(records):
        grp = by_rec[r_idx]
        chans: set[str] = set()
        valid_bars: list[float] = []
        has_idx1 = False
        has_stat_one_r = False
        for it in grp:
            ver: VerificationResult = it["ver"]
            status_counts[ver.status] = status_counts.get(ver.status, 0) + 1
            if ver.status != "budget_exhausted":
                n_executed += 1
            if ver.converged and ver.is_index1_saddle:
                has_idx1 = True
            if is_verified_one_r_result(ver):
                is_stat = (
                    math.isfinite(float(ver.grad_rms_eh_bohr))
                    and float(ver.grad_rms_eh_bohr) <= float(stationary_grad_rms_tol)
                    and math.isfinite(float(ver.grad_max_eh_bohr))
                    and float(ver.grad_max_eh_bohr) <= float(stationary_grad_max_tol)
                )
                if is_stat:
                    stat_one_r_samples += 1
                    has_stat_one_r = True
            if is_valid_event_result(ver):
                assert ver.channel_key is not None
                chans.add(ver.channel_key)
                valid_bars.append(float(ver.barrier_fwd_kcal))

        nc = len(chans)
        total_uniq_channels += nc
        any_idx1 += int(has_idx1)
        ge1 += int(nc >= 1)
        ge2 += int(nc >= 2)
        ge3 += int(nc >= 3)
        stat_one_r_ge1 += int(has_stat_one_r)
        mb = float(min(valid_bars)) if valid_bars else None
        if mb is not None:
            min_barriers.append(mb)
        has_lb30 = any((-2.0 <= b <= 30.0) for b in valid_bars)
        has_lb40 = any((-2.0 <= b <= 40.0) for b in valid_bars)
        low_bar_30_ge1 += int(has_lb30)
        low_bar_40_ge1 += int(has_lb40)
        per_reactant.append(
            {
                "reactant_id": str(rec.reaction_id),
                "n_atoms": int(rec.n_atoms),
                "charge": float(rec.charge),
                "uhf": int(rec.uhf),
                "any_index1": bool(has_idx1),
                "n_unique_channels": int(nc),
                "has_stationary_one_r": bool(has_stat_one_r),
                "min_barrier_kcal": mb,
                "has_low_barrier_30": bool(has_lb30),
                "has_low_barrier_40": bool(has_lb40),
            }
        )

    candidates: list[dict[str, Any]] = []
    rank_per_parent: Counter[int] = Counter()
    for it in sorted(items, key=lambda d: (int(d["r_idx"]), int(d["k_index"]))):
        ver = it["ver"]
        if not is_valid_event_result(ver):
            continue
        r_idx = int(it["r_idx"])
        rec = records[r_idx]
        ref_x = np.asarray(it["refined_coords_ang"], dtype=np.float64)
        v1_mw = _extract_canonical_mode_mw(ver, rec.atomic_numbers, ref_x)
        b_r_arr = np.asarray(rec.b_r, dtype=np.float64)
        b_p_disc = None if ver.b_p_irc is None else np.asarray(ver.b_p_irc, dtype=np.float64)
        delta_b_disc = (
            (b_p_disc - b_r_arr).tolist()
            if (b_p_disc is not None and b_p_disc.shape == b_r_arr.shape and np.all(np.isfinite(b_p_disc)))
            else None
        )
        p_rank = int(rank_per_parent[r_idx])
        rank_per_parent[r_idx] += 1
        candidates.append(
            {
                "arm": arm_label,
                "reactant_id": str(rec.reaction_id),
                "atomic_numbers": [int(z) for z in rec.atomic_numbers.tolist()],
                "n_atoms": int(rec.n_atoms),
                "charge": float(rec.charge),
                "uhf": int(rec.uhf),
                "multiplicity": int(rec.uhf) + 1,
                "r_coords_ang": np.asarray(rec.r_coords_ang, dtype=np.float64).tolist(),
                "ts_coords_ang": ref_x.tolist(),
                "b_r": b_r_arr.tolist(),
                "canonical_channel_key": str(ver.channel_key),
                "channel_display": ver.channel_display,
                "b_p_discovered": b_p_disc.tolist() if b_p_disc is not None else None,
                "delta_b_discovered": delta_b_disc,
                "v1_mw_unit": v1_mw.tolist() if v1_mw is not None else None,
                "v1_cart_unit": np.asarray(ver.v1_cart_unit, dtype=np.float64).tolist()
                if ver.v1_cart_unit is not None
                else None,
                "mode_metric": "mass_weighted",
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

    n_rxn = len(records)
    denom = max(n_rxn, 1)
    metrics = {
        "split": split_name,
        "n_reactants": n_rxn,
        "eval_k": int(eval_k),
        "gad_steps_eval": int(eff_gad_steps),
        "n_candidates": len(items),
        "n_executed": int(n_executed),
        "oracle_calls": int(sp_calls + eval_calls),
        "r_sp_oracle_calls": int(sp_calls),
        "eval_oracle_calls": int(eval_calls),
        "dft_calls": 0,
        "budget_hit": bool(sp_budget_hit or eval_budget_hit),
        "any_index1": float(any_idx1 / denom),
        "ge1": float(ge1 / denom),
        "ge1_count": int(ge1),
        "ge1_wilson95": wilson_ci(ge1, n_rxn) if n_rxn > 0 else [0.0, 0.0],
        "ge2": float(ge2 / denom),
        "ge2_count": int(ge2),
        "ge2_wilson95": wilson_ci(ge2, n_rxn) if n_rxn > 0 else [0.0, 0.0],
        "ge3": float(ge3 / denom),
        "ge3_count": int(ge3),
        "ge3_wilson95": wilson_ci(ge3, n_rxn) if n_rxn > 0 else [0.0, 0.0],
        "uniq_channels": int(total_uniq_channels),
        "mean_uniq_channels_per_reactant": float(total_uniq_channels / denom),
        "stationary_one_r": int(stat_one_r_samples),
        "stationary_one_r_ge1": float(stat_one_r_ge1 / denom),
        "med_min_barrier": float(np.median(min_barriers)) if min_barriers else None,
        "low_barrier_30_ge1": float(low_bar_30_ge1 / denom),
        "low_barrier_30_ge1_count": int(low_bar_30_ge1),
        "low_barrier_40_ge1": float(low_bar_40_ge1 / denom),
        "low_barrier_40_ge1_count": int(low_bar_40_ge1),
        "n_exported_candidates": len(candidates),
        "status_counts": status_counts,
        "wall_sec": round(time.monotonic() - t0, 3),
        "per_reactant": per_reactant,
    }
    return metrics, candidates


def _export_anonymous_candidates(
    split_name: str,
    arm_label: str,
    candidates: list[dict[str, Any]],
    *,
    export_anon_dir: Path,
    mapping_key_dir: Path,
    seed: int,
    arm_tag: str | None = None,
) -> dict[str, Any]:
    resolved_arm_tag = (
        str(arm_tag).strip() if (isinstance(arm_tag, str) and arm_tag.strip()) else str(arm_label)
    )
    anon_cands: list[dict[str, Any]] = []
    uuid_to_member: dict[str, dict[str, Any]] = {}
    reactants_seen: set[str] = set()
    order = list(range(len(candidates)))
    rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
    rng.shuffle(order)

    for idx in order:
        c = candidates[idx]
        cuuid = str(uuid.uuid4())
        rid = str(c["reactant_id"])
        reactants_seen.add(rid)
        anon_cands.append(
            {
                "candidate_uuid": cuuid,
                "reactant_id": rid,
                "atomic_numbers": c["atomic_numbers"],
                "n_atoms": c["n_atoms"],
                "charge": c["charge"],
                "uhf": c["uhf"],
                "multiplicity": c["multiplicity"],
                "r_coords_ang": c["r_coords_ang"],
                "ts_coords_ang": c["ts_coords_ang"],
                "b_r": c["b_r"],
                "canonical_channel_key": c["canonical_channel_key"],
                "channel_display": c["channel_display"],
                "b_p_discovered": c["b_p_discovered"],
                "delta_b_discovered": c["delta_b_discovered"],
                "v1_mw_unit": c["v1_mw_unit"],
                "v1_cart_unit": c["v1_cart_unit"],
                "mode_metric": "mass_weighted",
                "gfn2_barrier_fwd_kcal": c["gfn2_barrier_fwd_kcal"],
                "gfn2_barrier_rev_kcal": c["gfn2_barrier_rev_kcal"],
                "gfn2_energy_eh": c["gfn2_energy_eh"],
                "gfn2_nu1_cm1": c["gfn2_nu1_cm1"],
                "gfn2_nu2_cm1": c["gfn2_nu2_cm1"],
                "gfn2_grad_rms_eh_bohr": c["gfn2_grad_rms_eh_bohr"],
                "gfn2_grad_max_eh_bohr": c["gfn2_grad_max_eh_bohr"],
                "gfn2_spin_contamination": c["gfn2_spin_contamination"],
                # Blinded 0-based sample index for sequential prefix-K freeze in
                # v4_2_blind_v4blind_pipeline.py (stripped before writing DFT audit queue).
                "k_idx": int(c["k_index"]),
            }
        )
        uuid_to_member[cuuid] = {
            "arm": arm_label,
            "seed": int(seed),
            "reactant_id": rid,
            "canonical_channel_key": c["canonical_channel_key"],
            "k_index": c["k_index"],
            "parent_rank": c["parent_rank"],
        }

    anon_payload: dict[str, Any] = {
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
        "n_candidates": len(anon_cands),
        "n_reactants": len(reactants_seen),
        "candidates": anon_cands,
    }
    assert_anon_export_clean(anon_payload, observed_arm=arm_label)

    # Filename uses an opaque random token (no arm/method/seed identifiers).
    token = sha256_bytes(os.urandom(32))[:12]
    anon_path = export_anon_dir / f"anon_candidates_{split_name}_{token}.json"
    _atomic_write_json(anon_path, anon_payload)
    anon_sha = file_sha256(anon_path)

    key_payload = {
        "schema": "blind-quantum-audit-key/v1",
        "split": split_name,
        "anon_file": anon_path.name,
        "anon_sha256": anon_sha,
        "arm": arm_label,
        "arm_tag": resolved_arm_tag,
        "seed": int(seed),
        "uuid_to_member": uuid_to_member,
    }
    key_path = mapping_key_dir / f"anon_mapping_key_{split_name}.json"
    _atomic_write_json(key_path, key_payload)
    return {
        "anon_path": str(anon_path),
        "anon_sha256": anon_sha,
        "mapping_key_path": str(key_path),
        "arm_tag": resolved_arm_tag,
        "n_candidates": len(anon_cands),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="V4-1: Train and/or evaluate one rxnrlvr v4/v3 arm with 0 DFT calls and optional anon export."
    )
    ap.add_argument("--arm", required=True, choices=ALLOWED_ARMS)
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    ap.add_argument("--rl-pool", type=Path, default=DEFAULT_RL_POOL)
    ap.add_argument("--t1x-anchor", type=Path, default=None, help="Optional labeled World A T1x anchor NPZ.")
    ap.add_argument(
        "--eval-splits",
        nargs="*",
        default=[],
        help="Optional eval splits formatted as name=path.npz (space- or comma-separated).",
    )
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--export-anon-dir", type=Path, default=None)
    ap.add_argument("--oracle", type=str, default="tblite_gfn2_xtb", help="Allowed: tblite_gfn2_xtb | mock.")
    ap.add_argument("--max-train-oracle-calls", type=int, default=200_000)
    ap.add_argument("--max-wall-sec", type=float, default=28_800.0)
    ap.add_argument("--rl-iterations", type=int, default=2_000)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--reactants-per-iter", type=int, default=6)
    ap.add_argument("--rl-lr", type=float, default=5.0e-5)
    ap.add_argument("--gad-steps-train", type=int, default=24)
    ap.add_argument("--gad-steps-eval", type=int, default=24)
    ap.add_argument("--gad-top-k", type=int, default=2)
    ap.add_argument(
        "--gad-top-k-per-group",
        type=int,
        default=None,
        help="Override gad_top_k_per_group (default uses arm preset: 2 for H_NFT_D1, 0 otherwise).",
    )
    ap.add_argument("--n-lanczos", type=int, default=12)
    ap.add_argument("--irc-steps", type=int, default=24)
    ap.add_argument("--irc-lbfgs-finish-steps", type=int, default=16)
    ap.add_argument("--gad-finish-prfo-steps", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=48)
    ap.add_argument("--eval-k", type=int, default=8)
    ap.add_argument("--eval-n-ode-steps", type=int, default=24)
    ap.add_argument("--eval-max-calls-per-split", type=int, default=60_000)
    ap.add_argument("--save-milestones", type=str, default="50000,100000,200000")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--nft-beta", type=float, default=1.0)
    ap.add_argument("--nft-reg-weight", type=float, default=0.05)
    ap.add_argument("--nft-ema-decay", type=float, default=0.90)
    ap.add_argument("--nft-adv-eps", type=float, default=1.0e-2)
    ap.add_argument("--nft-epochs", type=int, default=2)
    ap.add_argument("--nft-n-ode-steps", type=int, default=16)
    ap.add_argument("--nft-event-loss-weight", type=float, default=0.5)
    ap.add_argument("--nft-time-weighting", action="store_true")
    ap.add_argument("--nft-no-smoothing", action="store_true")
    ap.add_argument("--nft-update-old-every", type=int, default=1)
    ap.add_argument(
        "--t1x-anchor-weight",
        type=float,
        default=None,
        help="Override anchor replay weight (default: arm preset, 0.05 for V4 arms / 0.15 for V3 arms).",
    )
    ap.add_argument("--mode-time-weight-power", type=float, default=None)
    ap.add_argument("--stationary-grad-rms-tol", type=float, default=2.5e-3)
    ap.add_argument("--stationary-grad-max-tol", type=float, default=5.0e-3)
    ap.add_argument("--gad-seed-with-predicted-mode", action="store_true")
    ap.add_argument(
        "--zero-spin-cond",
        action="store_true",
        help="Zero charge/uhf/s_r/q_glob on model inputs only (oracle & exports keep exact charge/uhf).",
    )
    ap.add_argument("--no-strict-hard-budget", action="store_true")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional frozen split manifest JSON validated fail-closed via validate_manifest_split_role.",
    )
    ap.add_argument(
        "--rl-pool-role",
        type=str,
        default="rl_pool",
        help="Expected manifest split role for --rl-pool when --manifest is supplied (default: rl_pool).",
    )
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def _infer_eval_manifest_role(split_name: str) -> str | None:
    low = split_name.strip().lower()
    if low in ("v4_blind", "world_c", "blind_test") or "blind" in low:
        return "blind_test"
    if low.startswith("dev"):
        return "dev"
    if "ood" in low or "bh9_04" in low:
        return "external_ood"
    return None


def run(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    t0 = time.monotonic()

    oracle_name = validate_online_oracle_name(args.oracle)
    is_segad = args.arm == SEGAD_ARM_NAME
    canon_arm = SEGAD_ARM_NAME if is_segad else normalize_arm_name(args.arm)
    arm_display = "Classical_SE_GAD" if is_segad else ARM_DISPLAY_NAMES[canon_arm]
    do_train = (not args.eval_only) and (not is_segad) and (canon_arm != "A")

    eval_splits = _parse_eval_splits(args.eval_splits)
    for sname, spath in eval_splits:
        if not spath.is_file():
            raise FileNotFoundError(f"Eval split {sname!r} NPZ not found: {spath}")

    out_dir: Path = args.out_dir if args.out_dir is not None else (DEFAULT_OUT_BASE / f"arm_{canon_arm}")
    milestones = _parse_milestones(args.save_milestones)
    strict_hard_budget = not bool(args.no_strict_hard_budget)
    eff_workers = 1 if oracle_name == "mock" else max(1, int(args.n_workers))
    dev = _resolve_device(args.device)

    manifest_validation: dict[str, Any] | None = None
    if args.manifest is not None:
        manifest_validation = {"manifest_path": str(args.manifest), "checks": {}}
        if do_train:
            if not args.rl_pool.is_file():
                raise FileNotFoundError(f"RL pool NPZ not found: {args.rl_pool}")
            manifest_validation["checks"]["rl_pool"] = validate_manifest_split_role(
                args.manifest,
                expected_role=str(args.rl_pool_role),
                file_sha256_map={args.rl_pool.name: args.rl_pool},
            )
        for sname, spath in eval_splits:
            exp_role = _infer_eval_manifest_role(sname)
            manifest_validation["checks"][f"eval:{sname}"] = validate_manifest_split_role(
                args.manifest,
                expected_role=exp_role,
                file_sha256_map={spath.name: spath},
            )
        if not manifest_validation["checks"]:
            manifest_validation["checks"]["manifest_only"] = validate_manifest_split_role(args.manifest)

    train_records: list[Any] = []
    rl_pool_sha: str | None = None
    if do_train:
        if not args.rl_pool.is_file():
            raise FileNotFoundError(f"RL pool NPZ not found: {args.rl_pool}")
        train_records = load_records_npz(args.rl_pool, require_single_ended=True)
        rl_pool_sha = file_sha256(args.rl_pool)
        if not train_records:
            raise ValueError(f"RL pool {args.rl_pool} is empty.")

    anchor_records: list[Any] | None = None
    anchor_sha: str | None = None
    if do_train and args.t1x_anchor is not None:
        if not args.t1x_anchor.is_file():
            raise FileNotFoundError(f"T1x anchor NPZ not found: {args.t1x_anchor}")
        anchor_records = load_records_npz(args.t1x_anchor, require_single_ended=False)
        anchor_sha = file_sha256(args.t1x_anchor)

    loaded_eval_splits: list[tuple[str, Path, str, list[Any]]] = []
    for sname, spath in eval_splits:
        recs = load_records_npz(spath, require_single_ended=True)
        loaded_eval_splits.append((sname, spath, file_sha256(spath), recs))

    tcfg: Any | None = None
    if not is_segad:
        if do_train:
            cfg_overrides: dict[str, Any] = {
                "seed": int(args.seed),
                "max_oracle_calls": int(args.max_train_oracle_calls),
                "max_wall_sec": float(args.max_wall_sec),
                "checkpoint_call_milestones": milestones,
                "strict_hard_budget": strict_hard_budget,
                "rl_iterations": int(args.rl_iterations),
                "rxns_per_iter": int(args.reactants_per_iter),
                "group_size": int(args.group_size),
                "rl_lr": float(args.rl_lr),
                "gad_steps": int(args.gad_steps_train),
                "gad_top_k_per_rxn": int(args.gad_top_k),
                "gad_seed_with_predicted_mode": bool(args.gad_seed_with_predicted_mode),
                "nft_beta": float(args.nft_beta),
                "nft_reg_weight": float(args.nft_reg_weight),
                "nft_ema_decay": float(args.nft_ema_decay),
                "nft_adv_eps": float(args.nft_adv_eps),
                "nft_epochs": int(args.nft_epochs),
                "nft_n_ode_steps": int(args.nft_n_ode_steps),
                "nft_event_loss_weight": float(args.nft_event_loss_weight),
                "nft_time_weighting": bool(args.nft_time_weighting),
                "nft_use_smoothing": not bool(args.nft_no_smoothing),
                "nft_update_old_every": int(args.nft_update_old_every),
                "elite_max_grad_rms_eh_bohr": float(args.stationary_grad_rms_tol),
                "elite_max_grad_max_eh_bohr": float(args.stationary_grad_max_tol),
                "zero_spin_cond": bool(args.zero_spin_cond),
                "n_verify_workers": eff_workers,
                "oracle_worker_name": oracle_name if (eff_workers > 1 and oracle_name != "mock") else None,
                "oracle_worker_kwargs": {},
            }
            if args.t1x_anchor_weight is not None:
                cfg_overrides["t1x_anchor_weight"] = float(args.t1x_anchor_weight)
                cfg_overrides["anchor_loss_weight"] = float(args.t1x_anchor_weight)
            if args.gad_top_k_per_group is not None:
                cfg_overrides["gad_top_k_per_group"] = int(args.gad_top_k_per_group)
            if args.mode_time_weight_power is not None:
                cfg_overrides["mode_time_weight_power"] = float(args.mode_time_weight_power)
            tcfg = make_arm_train_config(canon_arm, offline=False, **cfg_overrides)
        else:
            tcfg = make_arm_train_config(canon_arm, seed=int(args.seed), zero_spin_cond=bool(args.zero_spin_cond))

    model: Any | None = None
    init_ckpt_sha: str | None = None
    ckpt_meta: dict[str, Any] = {}
    if not is_segad:
        if not args.init_ckpt.is_file():
            raise FileNotFoundError(f"Initial checkpoint not found: {args.init_ckpt}")
        init_ckpt_sha = file_sha256(args.init_ckpt)
        if do_train:
            model, ckpt_meta = _load_model_for_training(args.init_ckpt, canon_arm, dev)
            assert tcfg is not None
            validate_arm_invariants(tcfg, model.config, offline_mode=False)
        else:
            model, ckpt_meta = load_checkpoint(args.init_ckpt, device=dev, use_ema=True)

    if args.dry_run:
        plan = {
            "schema": "rxnrlvr-v4-1-dry-run/v1",
            "status": "dry_run_ok",
            "arm": canon_arm,
            "arm_display": arm_display,
            "do_train": bool(do_train),
            "eval_only": bool(args.eval_only or is_segad),
            "zero_spin_cond": bool(args.zero_spin_cond),
            "oracle": oracle_name,
            "dft_calls_used": 0,
            "device": str(dev),
            "init_ckpt": str(args.init_ckpt) if init_ckpt_sha else None,
            "init_ckpt_sha256": init_ckpt_sha,
            "n_train_reactants": len(train_records),
            "eval_splits": {sn: len(rc) for sn, _sp, _sh, rc in loaded_eval_splits},
            "max_train_oracle_calls": int(args.max_train_oracle_calls) if do_train else 0,
            "eval_max_calls_per_split": int(args.eval_max_calls_per_split),
            "save_milestones": list(milestones) if do_train else [],
            "out_dir": str(out_dir),
            "export_anon_dir": str(args.export_anon_dir) if args.export_anon_dir else None,
            "manifest_validation": manifest_validation,
            "repo_commit": _safe_git_sha(REPO_ROOT),
        }
        print(json.dumps(_sanitize_json(plan), indent=2, allow_nan=False))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt_path = out_dir / "ckpt_final.pt"
    final_buf_path = out_dir / "elite_buffer_final.npz"

    all_ref_reactants: list[tuple[np.ndarray, np.ndarray]] = [
        (r.atomic_numbers, r.r_coords_ang) for r in train_records
    ]
    for _sn, _sp, _sh, rc in loaded_eval_splits:
        all_ref_reactants.extend((r.atomic_numbers, r.r_coords_ang) for r in rc)

    reward_cfg = RewardConfig(both_r_penalty=0.35)
    oracle = build_online_oracle(oracle_name, reference_reactants=all_ref_reactants)
    irc_lbfgs_finish_steps = int(getattr(args, "irc_lbfgs_finish_steps", 0) or 0)
    gad_finish_prfo_steps = int(getattr(args, "gad_finish_prfo_steps", 0) or 0)
    verifier = MatrixFreeSaddleVerifier(
        oracle,
        reward_cfg=reward_cfg,
        n_lanczos=int(args.n_lanczos),
        check_irc=True,
        irc_steps=int(args.irc_steps),
        irc_lbfgs_finish_steps=irc_lbfgs_finish_steps,
        gad_finish_prfo_steps=gad_finish_prfo_steps,
        stationary_grad_rms_tol=float(args.stationary_grad_rms_tol),
        stationary_grad_max_tol=float(args.stationary_grad_max_tol),
    )

    train_result: dict[str, Any] | None = None
    milestone_records: list[dict[str, Any]] = []
    final_ckpt_sha: str | None = init_ckpt_sha
    buf_sha_out: str | None = None
    buf_summary_out: dict[str, Any] | None = None
    train_calls_used = 0
    elite_buffer_size = 0
    n_iters = 0
    n_one_r = 0
    n_gad_one_r = 0
    n_stationary_ok = 0
    n_mixed_pos_adv = 0
    max_all_fail_pos_adv = 0.0
    train_status_counts: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}

    if do_train:
        assert model is not None and tcfg is not None
        trainer = SingleEndedRLVRTrainer(model, tcfg, device=dev)
        train_result = trainer.train_single_ended_rlvr(
            train_records,
            verifier,
            anchor_records=anchor_records,
            checkpoint_path=final_ckpt_path,
            checkpoint_dir=out_dir,
            elite_buffer_path=final_buf_path if tcfg.enable_elite_admission else None,
        )
        train_calls_used = int(train_result["total_oracle_calls"])
        n_iters = int(train_result["iterations_completed"])
        elite_buffer_size = int(train_result["elite_buffer_size"])
        n_mixed_pos_adv = int(train_result.get("n_mixed_non_one_r_pos_adv", 0))
        n_stationary_ok = int(train_result.get("n_stationary_one_r", 0))
        max_all_fail_pos_adv = float(train_result.get("max_all_fail_non_one_r_pos_adv_frac", 0.0))
        if max_all_fail_pos_adv != 0.0:
            raise AssertionError(
                f"Invariant violation: arm={canon_arm} max_all_fail_pos_adv={max_all_fail_pos_adv} != 0.0"
            )
        if tcfg.clamp_mixed_non_one_r_nonpos and n_mixed_pos_adv != 0:
            raise AssertionError(
                f"Invariant violation: arm={canon_arm} n_mixed_non_one_r_pos_adv={n_mixed_pos_adv} != 0"
            )
        for k in ALL_STATUS_KEYS:
            train_status_counts[k] = int(train_result["cumulative_status_counts"].get(k, 0))
        n_one_r = int(train_status_counts["verified_one_R"])
        n_gad_one_r = sum(int(h.get("gad_verified_one_R", 0)) for h in train_result.get("history", []))
        milestone_records = _rename_milestone_files(train_result.get("milestone_checkpoints", []), out_dir)
        final_ckpt_sha = file_sha256(final_ckpt_path) if final_ckpt_path.is_file() else None
        if final_buf_path.is_file():
            buf_sha_out = file_sha256(final_buf_path)
        buf_summary_out = trainer.elite_buffer.summary()
    elif (not is_segad) and (canon_arm == "A") and (not args.eval_only):
        if args.init_ckpt.resolve() != final_ckpt_path.resolve():
            shutil.copy2(args.init_ckpt, final_ckpt_path)
        ckpt_0k = out_dir / "ckpt_0k.pt"
        if args.init_ckpt.resolve() != ckpt_0k.resolve():
            shutil.copy2(args.init_ckpt, ckpt_0k)
        final_ckpt_sha = file_sha256(final_ckpt_path)

    eval_results: dict[str, dict[str, Any]] = {}
    anon_exports: dict[str, dict[str, Any]] = {}
    eval_calls_total = 0

    if loaded_eval_splits:
        executor: ProcessPoolExecutor | None = None
        if eff_workers > 1 and oracle_name != "mock":
            v_kwargs = verifier.to_worker_kwargs()
            ctx = mp.get_context("spawn")
            executor = ProcessPoolExecutor(
                max_workers=eff_workers,
                mp_context=ctx,
                initializer=_init_verify_worker,
                initargs=(oracle_name, {}, v_kwargs),
            )
        try:
            for s_idx, (sname, spath, ssha, recs) in enumerate(loaded_eval_splits):
                metrics, cands = _evaluate_split(
                    sname,
                    recs,
                    arm_label=canon_arm,
                    model=model,
                    verifier=verifier,
                    eval_k=int(args.eval_k),
                    n_ode_steps=int(args.eval_n_ode_steps),
                    gad_steps_eval=int(args.gad_steps_eval),
                    max_calls=int(args.eval_max_calls_per_split),
                    strict_hard_budget=strict_hard_budget,
                    seed=int(args.seed) + 10_007 * (s_idx + 1),
                    device=dev,
                    zero_spin_cond=bool(args.zero_spin_cond),
                    gad_seed_with_predicted_mode=bool(args.gad_seed_with_predicted_mode),
                    stationary_grad_rms_tol=float(args.stationary_grad_rms_tol),
                    stationary_grad_max_tol=float(args.stationary_grad_max_tol),
                    executor=executor,
                    n_workers=eff_workers,
                )
                metrics["split_path"] = str(spath)
                metrics["split_sha256"] = ssha
                cand_path = out_dir / f"candidates_{sname}.json"
                _atomic_write_json(
                    cand_path,
                    {
                        "schema": "rxnrlvr-v4-1-candidates/v1",
                        "split": sname,
                        "arm": canon_arm,
                        "seed": int(args.seed),
                        "zero_spin_cond": bool(args.zero_spin_cond),
                        "n_candidates": len(cands),
                        "candidates": cands,
                    },
                )
                metrics["candidates_path"] = str(cand_path)
                metrics["candidates_sha256"] = file_sha256(cand_path)
                eval_results[sname] = metrics
                eval_calls_total += int(metrics["oracle_calls"])
                print(
                    f"[V4-1 EVAL {canon_arm} | {sname}] n={metrics['n_reactants']} K={args.eval_k} "
                    f"ge1={metrics['ge1']:.3f} ge2={metrics['ge2']:.3f} ge3={metrics['ge3']:.3f} "
                    f"uniq={metrics['uniq_channels']} stat={metrics['stationary_one_r']} "
                    f"medEa={metrics['med_min_barrier']} lb30={metrics['low_barrier_30_ge1']:.3f} "
                    f"calls={metrics['oracle_calls']} wall={metrics['wall_sec']:.1f}s",
                    flush=True,
                )
                if args.export_anon_dir is not None:
                    anon_exports[sname] = _export_anonymous_candidates(
                        sname,
                        canon_arm,
                        cands,
                        export_anon_dir=args.export_anon_dir,
                        mapping_key_dir=out_dir,
                        seed=int(args.seed),
                        arm_tag=args.tag,
                    )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    wall_s = round(time.monotonic() - t0, 3)
    summary: dict[str, Any] = {
        "schema": "rxnrlvr-v4-1-train-eval/v1",
        "arm": canon_arm,
        "arm_display": arm_display,
        "eval_only": bool(args.eval_only or is_segad or canon_arm == "A"),
        "zero_spin_cond": bool(args.zero_spin_cond),
        "tag": args.tag,
        "seed": int(args.seed),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" and torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "oracle": oracle_name,
        "dft_calls_used": 0,
        "init_ckpt_path": str(args.init_ckpt) if init_ckpt_sha else None,
        "init_ckpt_sha256": init_ckpt_sha,
        "partial_load": ckpt_meta.get("partial_load"),
        "rl_pool_path": str(args.rl_pool) if rl_pool_sha else None,
        "rl_pool_sha256": rl_pool_sha,
        "n_train_reactants": len(train_records),
        "t1x_anchor_path": str(args.t1x_anchor) if anchor_sha else None,
        "t1x_anchor_sha256": anchor_sha,
        "elite_buffer_size": int(elite_buffer_size),
        "n_iters": int(n_iters),
        "n_one_r": int(n_one_r),
        "n_gad_one_r": int(n_gad_one_r),
        "n_stationary_ok": int(n_stationary_ok),
        "n_mixed_non_one_r_pos_adv": int(n_mixed_pos_adv),
        "max_all_fail_pos_adv": float(max_all_fail_pos_adv),
        "wall_s": wall_s,
        "oracle_calls_used": int(train_calls_used + eval_calls_total),
        "train_oracle_calls_used": int(train_calls_used),
        "eval_oracle_calls_used": int(eval_calls_total),
        "train_status_counts": train_status_counts,
        "milestone_checkpoints": milestone_records,
        "final_checkpoint_path": str(final_ckpt_path) if final_ckpt_path.is_file() else (
            str(args.init_ckpt) if init_ckpt_sha else None
        ),
        "final_checkpoint_sha256": final_ckpt_sha,
        "elite_buffer_path": str(final_buf_path) if final_buf_path.is_file() else None,
        "elite_buffer_sha256": buf_sha_out,
        "elite_buffer_summary": buf_summary_out,
        "eval_splits": eval_results,
        "anon_exports": anon_exports,
        "manifest_validation": manifest_validation,
        "model_config": model.config.to_dict() if model is not None else None,
        "train_config": tcfg.to_dict() if tcfg is not None else None,
        "train_result": train_result,
    }
    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, summary)
    print(
        f"=== [V4-1 DONE] arm={canon_arm} iters={n_iters} one_r={n_one_r} stat={n_stationary_ok} "
        f"elites={elite_buffer_size} mixed_pos={n_mixed_pos_adv} af_pos={max_all_fail_pos_adv:.1f} "
        f"calls={summary['oracle_calls_used']} (train={train_calls_used}, eval={eval_calls_total}) "
        f"dft=0 wall={wall_s:.1f}s ===",
        flush=True,
    )
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
