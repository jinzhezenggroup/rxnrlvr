#!/usr/bin/env python3
"""V3-1 (#11): Train one orthogonal Milestone v3 arm (A–F, D0/D1, F0) on World B or a frozen elite buffer.

Strictly enforces:
- Single-threaded OpenMP/BLAS before any numeric import (for n2 192-core tblite safety).
- Hard Gate V3-G0 pre-check guard (overridable only with ``--skip-g0-check`` for unit tests/mocks).
- Zero DFT / black-box auditor calls (only ``tblite_gfn2_xtb`` or ``mock`` accepted).
- Strict R-only single-ended dataset loading (``load_records_npz(..., require_single_ended=True)``).
- Runtime orthogonal toggle invariants (``validate_arm_invariants``) and ``all_fail_non_one_r_pos_adv_frac == 0.0``.
- Milestone checkpointing (``ckpt_15k.pt``, ``ckpt_30k.pt``, ``ckpt_45k.pt``, ``ckpt_final.pt``) + SHA-256.
- Offline paired ``D0``/``D1``/``F0`` training with ``oracle_calls_used == 0`` on a frozen elite buffer.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import math
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rxnrlvr.data import load_records_npz
from rxnrlvr.geometry import covalent_adjacency
from rxnrlvr.models.flow import ConservedSaddleConfig
from rxnrlvr.oracles import (
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    PERIODIC_TABLE_ELEMENTS,
    QuantumOracle,
    build_oracle,
)
from rxnrlvr.rlvr.trainer import (
    ALL_STATUS_KEYS,
    ARM_DISPLAY_NAMES,
    PhysicsSearchEliteBuffer,
    SingleEndedRLVRTrainer,
    file_sha256,
    load_checkpoint,
    make_arm_model_config,
    make_arm_train_config,
    normalize_arm_name,
    validate_arm_invariants,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier, RewardConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INIT_CKPT = Path("/data/lhshen/rxnrlvr/runs/v2_1b/se3d_seed0.pt")
DEFAULT_TRAIN_NPZ = Path("/data/lhshen/rxnrlvr/frozen_v3/v3_radical_rl_pool.npz")
DEFAULT_OUT_BASE = Path("/data/lhshen/rxnrlvr/runs/v3_1")
DEFAULT_G0_MANIFEST = REPO_ROOT / "manifests" / "v3_radical_splits_v1.json"
DEFAULT_G0_PILOT_G4P = REPO_ROOT / "docs" / "evidence" / "v3_0_cost_pilot_gpu4pyscf.json"
DEFAULT_G0_PILOT_GQC = REPO_ROOT / "docs" / "evidence" / "v3_0_cost_pilot_generativeqc.json"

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


def validate_online_oracle_name(name: str) -> str:
    """Strictly allow only ``tblite_gfn2_xtb`` or ``mock``; explicitly reject any DFT/auditor oracle."""
    key = name.strip().lower()
    if key in FORBIDDEN_DFT_ORACLES or "dft" in key or "pyscf" in key or "generativeqc" in key or "gqc" in key:
        raise ValueError(
            f"Issue #11 forbids DFT / black-box auditor oracle {name!r} during online training "
            "(strictly 0 DFT calls allowed). Use --oracle tblite_gfn2_xtb or --oracle mock."
        )
    if key not in ALLOWED_V3_1_ORACLES:
        raise ValueError(
            f"Unsupported V3-1 oracle {name!r}. Allowed: {sorted(ALLOWED_V3_1_ORACLES)}."
        )
    return key


class ReactantOnlyMultiMockOracle(QuantumOracle):
    """Lightweight E(3)-invariant analytical double-well mock oracle for offline pipeline tests.

    Synthesizes a deterministic double-well PES strictly from each reactant's ``(Z, r_coords_ang)``
    (zero product/TS leakage), keyed by ``(n_atoms, tuple(Z))``. Supports variable-size batches.
    """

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
        # Pick the first covalent bond (preferring one involving a terminal atom) and stretch it.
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
        raise ValueError(f"Refusing non-circular auditor oracle {name!r} in V3-1 training.")
    return oracle


def verify_gate_v3_g0_passed(
    *,
    manifest_path: Path,
    pilot_gpu4pyscf_path: Path,
    pilot_generativeqc_path: Path,
) -> dict[str, Any]:
    """Fail-closed Gate V3-G0 pre-check required before launching any real #11 training/eval job."""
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
            "Gate V3-G0 pre-check FAILED (refusing to start #11; pass --skip-g0-check ONLY for unit tests/mock dry-runs):\n"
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


def _milestone_label(calls: int) -> str:
    if calls > 0 and calls % 1000 == 0:
        return f"{calls // 1000}k"
    return f"calls{calls}"


def _rename_milestone_files(
    milestone_records: list[dict[str, Any]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Rename trainer ``*_calls{m}.pt`` milestones to canonical ``ckpt_15k.pt`` / ``elite_buffer_15k.npz``."""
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


def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg.strip().lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(dev_arg)


def _load_model_for_arm(
    init_ckpt: Path,
    canon_arm: str,
    device: torch.device,
    *,
    sde_noise_scale_b: float = 0.0,
    keep_d0_mode_head: bool = False,
) -> tuple[Any, dict[str, Any]]:
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Initial checkpoint not found: {init_ckpt}")
    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    base_cfg = ConservedSaddleConfig.from_dict(payload["model_config"])
    model_extra: dict[str, Any] = {}
    if sde_noise_scale_b > 0.0:
        model_extra["sde_noise_scale_b"] = float(sde_noise_scale_b)
    if canon_arm == "D0" and keep_d0_mode_head:
        model_extra["predict_mode"] = True
        model_extra["mode_loss_weight"] = 0.0
    target_cfg = make_arm_model_config(base_cfg, canon_arm, **model_extra)
    base_d = base_cfg.to_dict()
    tgt_d = target_cfg.to_dict()
    overrides = {k: v for k, v in tgt_d.items() if base_d.get(k) != v}
    del payload
    model, meta = load_checkpoint(
        init_ckpt,
        device=device,
        use_ema=True,
        config_overrides=overrides if overrides else None,
    )
    return model, meta


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="V3-1 (#11): Train one orthogonal Milestone v3 arm (A–F, D0/D1, F0) with 0 DFT calls."
    )
    ap.add_argument(
        "--arm",
        required=True,
        choices=("A", "B", "C", "D", "D0", "D1", "E", "F0", "F"),
        help="Arm code (D is normalized to D1).",
    )
    ap.add_argument(
        "--mode",
        choices=("auto", "online", "offline"),
        default="auto",
        help="Execution mode ('auto': offline for A/D0/F0, online for B/C/D1/E/F).",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_INIT_CKPT)
    ap.add_argument("--train-npz", type=Path, default=DEFAULT_TRAIN_NPZ)
    ap.add_argument("--anchor-npz", type=Path, default=None, help="Optional labeled World A T1x anchor NPZ.")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--oracle", type=str, default="tblite_gfn2_xtb", help="Allowed: tblite_gfn2_xtb | mock.")
    ap.add_argument("--max-oracle-calls", type=int, default=None)
    ap.add_argument("--max-wall-sec", type=float, default=12_600.0)
    ap.add_argument("--milestones", type=int, nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rl-iterations", type=int, default=400)
    ap.add_argument("--rxns-per-iter", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--sde-steps", type=int, default=12)
    ap.add_argument("--noise-scale", type=float, default=0.30)
    ap.add_argument("--pg-space", type=str, default=None, choices=(None, "coord", "joint", "event", "none"))
    ap.add_argument("--sde-noise-scale-b", type=float, default=0.0)
    ap.add_argument("--rl-lr", type=float, default=2.0e-5)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--gad-top-k", type=int, default=2)
    ap.add_argument("--gad-steps", type=int, default=16)
    ap.add_argument("--gad-seed-with-predicted-mode", action="store_true")
    ap.add_argument("--n-lanczos", type=int, default=6)
    ap.add_argument("--irc-steps", type=int, default=22)
    ap.add_argument("--elite-batch-size", type=int, default=8)
    ap.add_argument("--anchor-loss-weight", type=float, default=0.15)
    ap.add_argument("--anchor-batch-size", type=int, default=8)
    ap.add_argument("--mode-loss-weight", type=float, default=None)
    ap.add_argument("--distill-steps-per-iter", type=int, default=1)
    ap.add_argument("--verify-call-reserve", type=int, default=None)
    ap.add_argument("--gad-call-reserve", type=int, default=None)
    ap.add_argument("--no-strict-hard-budget", action="store_true")
    ap.add_argument("--offline-buffer", type=Path, default=None)
    ap.add_argument("--offline-cutoff-calls", type=int, default=None)
    ap.add_argument("--offline-steps", type=int, default=500)
    ap.add_argument("--offline-eval-every", type=int, default=50)
    ap.add_argument("--tag", type=str, default=None, help="Optional label suffix (e.g. '15k') for offline runs.")
    ap.add_argument("--keep-d0-mode-head", action="store_true")
    ap.add_argument("--g0-manifest", type=Path, default=DEFAULT_G0_MANIFEST)
    ap.add_argument("--g0-pilot-gpu4pyscf", type=Path, default=DEFAULT_G0_PILOT_G4P)
    ap.add_argument("--g0-pilot-generativeqc", type=Path, default=DEFAULT_G0_PILOT_GQC)
    ap.add_argument("--skip-g0-check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def run(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    t0 = time.monotonic()

    canon_arm = normalize_arm_name(args.arm)
    oracle_name = validate_online_oracle_name(args.oracle)

    if args.mode == "auto":
        is_offline = canon_arm in {"A", "D0", "F0"}
    else:
        is_offline = args.mode == "offline"

    if canon_arm == "A" and args.mode == "online":
        raise ValueError("Arm A (Frozen_SFT) is strictly 0-call frozen baseline; use --mode offline or auto.")
    if canon_arm == "F0" and args.mode == "online":
        raise ValueError("Arm F0 (Factorized_NoRL_Control) is strictly offline (0 extra online calls).")
    if is_offline and canon_arm not in {"A", "D0", "D1", "F0"}:
        raise ValueError(
            f"Arm {canon_arm} cannot run in --mode offline; only A, D0, D1, F0 support offline execution."
        )

    out_dir: Path = args.out_dir if args.out_dir is not None else (DEFAULT_OUT_BASE / f"arm_{canon_arm}")
    if args.skip_g0_check:
        g0_info: dict[str, Any] = {"checked": False, "skipped_by_flag": True}
    else:
        g0_info = verify_gate_v3_g0_passed(
            manifest_path=args.g0_manifest,
            pilot_gpu4pyscf_path=args.g0_pilot_gpu4pyscf,
            pilot_generativeqc_path=args.g0_pilot_generativeqc,
        )

    default_calls = 0 if (canon_arm == "A" or is_offline) else 45_000
    max_calls = default_calls if args.max_oracle_calls is None else int(args.max_oracle_calls)
    if args.milestones is not None:
        milestones = tuple(int(m) for m in args.milestones)
    else:
        milestones = () if (canon_arm == "A" or is_offline) else (15_000, 30_000, 45_000)

    eff_workers = 1 if oracle_name == "mock" else max(1, int(args.workers))
    cfg_overrides: dict[str, Any] = {
        "seed": int(args.seed),
        "max_oracle_calls": max_calls,
        "max_wall_sec": float(args.max_wall_sec),
        "checkpoint_call_milestones": milestones,
        "strict_hard_budget": not bool(args.no_strict_hard_budget),
        "rl_iterations": int(args.rl_iterations),
        "rxns_per_iter": int(args.rxns_per_iter),
        "group_size": int(args.group_size),
        "sde_steps": int(args.sde_steps),
        "noise_scale": float(args.noise_scale),
        "rl_lr": float(args.rl_lr),
        "ppo_epochs": int(args.ppo_epochs),
        "kl_beta": float(args.kl_beta),
        "gad_top_k_per_rxn": int(args.gad_top_k),
        "gad_steps": int(args.gad_steps),
        "gad_seed_with_predicted_mode": bool(args.gad_seed_with_predicted_mode),
        "elite_batch_size": int(args.elite_batch_size),
        "anchor_loss_weight": float(args.anchor_loss_weight),
        "anchor_batch_size": int(args.anchor_batch_size),
        "distill_steps_per_iter": int(args.distill_steps_per_iter),
        "verify_call_reserve": args.verify_call_reserve,
        "gad_call_reserve": args.gad_call_reserve,
        "n_verify_workers": eff_workers,
        "oracle_worker_name": oracle_name if (eff_workers > 1 and oracle_name != "mock") else None,
        "oracle_worker_kwargs": {},
    }
    if args.pg_space is not None:
        cfg_overrides["pg_space"] = args.pg_space
    if args.sde_noise_scale_b > 0.0:
        cfg_overrides["sde_noise_scale_b"] = float(args.sde_noise_scale_b)
    if args.mode_loss_weight is not None:
        cfg_overrides["mode_loss_weight"] = float(args.mode_loss_weight)

    tcfg = make_arm_train_config(canon_arm, offline=is_offline, **cfg_overrides)

    # Validate single-ended dataset firewall whenever train-npz is required (or exists during offline check).
    train_records: list[Any] = []
    train_npz_sha: str | None = None
    need_train_npz = (not is_offline) and (canon_arm != "A")
    if need_train_npz or (args.train_npz is not None and args.train_npz.is_file()):
        train_records = load_records_npz(args.train_npz, require_single_ended=True)
        train_npz_sha = file_sha256(args.train_npz)
        if need_train_npz and not train_records:
            raise ValueError(f"Training NPZ {args.train_npz} is empty.")

    anchor_records: list[Any] | None = None
    anchor_npz_sha: str | None = None
    if args.anchor_npz is not None:
        anchor_records = load_records_npz(args.anchor_npz, require_single_ended=False)
        anchor_npz_sha = file_sha256(args.anchor_npz)

    offline_buf_sha: str | None = None
    offline_buf_obj: PhysicsSearchEliteBuffer | None = None
    if is_offline and canon_arm != "A":
        if args.offline_buffer is None:
            raise ValueError(f"Offline arm {canon_arm} requires --offline-buffer <frozen_elites.npz>.")
        if not args.offline_buffer.is_file():
            raise FileNotFoundError(f"Offline elite buffer not found: {args.offline_buffer}")
        offline_buf_sha = file_sha256(args.offline_buffer)
        offline_buf_obj = PhysicsSearchEliteBuffer.load(args.offline_buffer)
        matching = offline_buf_obj.entries(max_oracle_calls_cutoff=args.offline_cutoff_calls)
        if not matching:
            raise ValueError(
                f"Offline elite buffer {args.offline_buffer} has 0 entries matching cutoff={args.offline_cutoff_calls}."
            )

    dev = _resolve_device(args.device)
    init_ckpt_sha = file_sha256(args.init_ckpt)
    model, ckpt_meta = _load_model_for_arm(
        args.init_ckpt,
        canon_arm,
        dev,
        sde_noise_scale_b=args.sde_noise_scale_b,
        keep_d0_mode_head=args.keep_d0_mode_head,
    )
    validate_arm_invariants(tcfg, model.config, offline_mode=is_offline)

    if args.dry_run:
        plan = {
            "schema": "rxnrlvr-v3-1-train-dry-run/v1",
            "status": "dry_run_ok",
            "arm": canon_arm,
            "arm_display": ARM_DISPLAY_NAMES[canon_arm],
            "mode": "offline" if is_offline else "online",
            "device": str(dev),
            "oracle": oracle_name,
            "max_oracle_calls": max_calls,
            "milestones": list(milestones),
            "oracle_calls_used": 0,
            "dft_calls_used": 0,
            "init_ckpt": str(args.init_ckpt),
            "init_ckpt_sha256": init_ckpt_sha,
            "partial_load": ckpt_meta.get("partial_load"),
            "train_npz": str(args.train_npz) if train_npz_sha else None,
            "train_npz_sha256": train_npz_sha,
            "n_train_reactants": len(train_records),
            "offline_buffer": str(args.offline_buffer) if args.offline_buffer else None,
            "offline_buffer_sha256": offline_buf_sha,
            "offline_buffer_size": len(offline_buf_obj) if offline_buf_obj is not None else 0,
            "offline_cutoff_calls": args.offline_cutoff_calls,
            "g0_check": g0_info,
            "out_dir": str(out_dir),
            "wall_sec": round(time.monotonic() - t0, 3),
        }
        print(json.dumps(_sanitize_json(plan), indent=2, allow_nan=False))
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    final_ckpt_path = out_dir / f"ckpt{suffix}_final.pt" if suffix else (out_dir / "ckpt_final.pt")
    final_buf_path = out_dir / "elite_buffer_final.npz"
    summary_path = out_dir / (f"arm_{canon_arm}{suffix}_summary.json")

    trainer = SingleEndedRLVRTrainer(model, tcfg, device=dev)
    milestone_records: list[dict[str, Any]] = []
    oracle_calls_used = 0
    all_fail_pos_adv_frac = 0.0
    cum_status = {k: 0 for k in ALL_STATUS_KEYS}
    buf_sha_out: str | None = None
    buf_summary_out: dict[str, Any] | None = None

    if canon_arm == "A":
        # Frozen 0k baseline: 0 oracle calls, preserve exact se3d_seed0.pt bytes & SHA-256 alongside ckpt_0k.pt.
        init_res = args.init_ckpt.resolve()
        if init_res != final_ckpt_path.resolve():
            shutil.copy2(args.init_ckpt, final_ckpt_path)
        ckpt_0k = out_dir / "ckpt_0k.pt"
        if init_res != ckpt_0k.resolve():
            shutil.copy2(args.init_ckpt, ckpt_0k)
        final_sha = file_sha256(final_ckpt_path)
        assert final_sha == init_ckpt_sha
        milestone_records = [
            {
                "label": "0k",
                "milestone_calls": 0,
                "actual_oracle_calls": 0,
                "iteration": 0,
                "path": str(ckpt_0k),
                "sha256": init_ckpt_sha,
            }
        ]
        train_result: dict[str, Any] = {
            "arm_name": "A",
            "stop_reason": "frozen_baseline_zero_calls",
            "iterations_completed": 0,
            "total_oracle_calls": 0,
            "all_fail_non_one_r_pos_adv_frac": 0.0,
        }
    elif is_offline:
        assert offline_buf_obj is not None
        train_result = trainer.train_offline_distill(
            offline_buf_obj,
            steps=int(args.offline_steps),
            anchor_records=anchor_records,
            checkpoint_path=final_ckpt_path,
            max_oracle_calls_cutoff=args.offline_cutoff_calls,
            eval_every=int(args.offline_eval_every),
        )
        oracle_calls_used = int(train_result["oracle_calls_used"])
        if oracle_calls_used != 0:
            raise AssertionError(f"Offline arm {canon_arm} must spend 0 oracle calls, got {oracle_calls_used}")
        final_sha = file_sha256(final_ckpt_path)
        buf_summary_out = offline_buf_obj.summary()
        buf_sha_out = offline_buf_sha
    else:
        ref_reactants = [(r.atomic_numbers, r.r_coords_ang) for r in train_records]
        oracle = build_v3_1_oracle(oracle_name, reference_reactants=ref_reactants)
        verifier = MatrixFreeSaddleVerifier(
            oracle,
            reward_cfg=RewardConfig(both_r_penalty=0.35),
            n_lanczos=int(args.n_lanczos),
            check_irc=True,
            irc_steps=int(args.irc_steps),
        )
        train_result = trainer.train_single_ended_rlvr(
            train_records,
            verifier,
            anchor_records=anchor_records,
            checkpoint_path=final_ckpt_path,
            checkpoint_dir=out_dir,
            elite_buffer_path=final_buf_path if tcfg.enable_elite_admission else None,
        )
        oracle_calls_used = int(train_result["total_oracle_calls"])
        all_fail_pos_adv_frac = float(train_result["all_fail_non_one_r_pos_adv_frac"])
        if all_fail_pos_adv_frac != 0.0:
            raise AssertionError(
                f"Arm {canon_arm} invariant violation: all_fail_non_one_r_pos_adv_frac={all_fail_pos_adv_frac}"
            )
        for k in ALL_STATUS_KEYS:
            cum_status[k] = int(train_result["cumulative_status_counts"].get(k, 0))
        milestone_records = _rename_milestone_files(train_result.get("milestone_checkpoints", []), out_dir)
        final_sha = file_sha256(final_ckpt_path)
        if final_buf_path.is_file():
            buf_sha_out = file_sha256(final_buf_path)
        buf_summary_out = trainer.elite_buffer.summary()

    wall_sec = round(time.monotonic() - t0, 3)
    gpu_sec = wall_sec if dev.type == "cuda" else 0.0
    summary = {
        "schema": "rxnrlvr-v3-1-train/v1",
        "issue": "#11",
        "arm": canon_arm,
        "arm_display": ARM_DISPLAY_NAMES[canon_arm],
        "mode": "offline" if is_offline else "online",
        "tag": args.tag,
        "seed": int(args.seed),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" and torch.cuda.is_available() else "cpu",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "repo_commit": _safe_git_sha(REPO_ROOT),
        "g0_check": g0_info,
        "init_ckpt_path": str(args.init_ckpt),
        "init_ckpt_sha256": init_ckpt_sha,
        "partial_load": ckpt_meta.get("partial_load"),
        "train_npz_path": str(args.train_npz) if train_npz_sha else None,
        "train_npz_sha256": train_npz_sha,
        "n_train_reactants": len(train_records),
        "anchor_npz_path": str(args.anchor_npz) if anchor_npz_sha else None,
        "anchor_npz_sha256": anchor_npz_sha,
        "offline_buffer_path": str(args.offline_buffer) if args.offline_buffer else None,
        "offline_buffer_sha256": offline_buf_sha,
        "offline_cutoff_calls": args.offline_cutoff_calls,
        "oracle": oracle_name,
        "oracle_calls_used": int(oracle_calls_used),
        "dft_calls_used": 0,
        "all_fail_non_one_r_pos_adv_frac": float(all_fail_pos_adv_frac),
        "cumulative_status_counts": cum_status,
        "milestone_checkpoints": milestone_records,
        "final_checkpoint_path": str(final_ckpt_path),
        "final_checkpoint_sha256": final_sha,
        "elite_buffer_path": str(final_buf_path) if final_buf_path.is_file() else (str(args.offline_buffer) if args.offline_buffer else None),
        "elite_buffer_sha256": buf_sha_out,
        "elite_buffer_summary": buf_summary_out,
        "wall_sec": wall_sec,
        "gpu_sec": gpu_sec,
        "model_config": model.config.to_dict(),
        "train_config": tcfg.to_dict(),
        "train_result": train_result,
    }
    _atomic_write_json(summary_path, summary)
    print(
        f"=== [V3-1 TRAIN DONE] arm={canon_arm} mode={'offline' if is_offline else 'online'} "
        f"calls={oracle_calls_used} dft=0 af_pos={all_fail_pos_adv_frac:.1f} "
        f"milestones={len(milestone_records)} sha={final_sha[:12]} wall={wall_sec:.1f}s ===",
        flush=True,
    )
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
