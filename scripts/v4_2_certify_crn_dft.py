#!/usr/bin/env python3
"""V4.2: Strictly torch-free hybrid-DFT certification of discovered CRN steps.

Designed to run inside ``xtbflow-qc`` (GPU4PySCF, zero PyTorch dependency). Reads one or
more ``crn_dft_queue_*.json`` files emitted by ``scripts/v4_2_run_crn_discovery.py`` and
certifies each candidate step via :func:`rxnrlvr.crn.certify.certify_step_full_dft` on an
isolated :class:`rxnrlvr.oracles.PySCFDftOracle` (default ``wB97X/def2-SVP``,
``grid_level=2``, ``density_fit=False``, ``grid_response=True``, ``optimizer=geometric_tric``).

Scientific & audit invariants:
- Strictly **zero cross-fallback** (enforced via ``assert_single_engine_no_cross_fallback``).
- Never mixes ``density_fit=True`` and ``density_fit=False`` disk caches or resumed verdicts.
- Hard fail-closed ``--max-calls`` budget cap on uncached DFT calls.
- Recomputes electronic-barrier Eyring branching fractions directly from strictly DFT-certified
  barriers (explicitly labeled ``eyring_electronic_barrier_no_zpe_no_entropy``, NOT RRKM).
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import math
import re
import socket
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.crn import (
    ElementaryStep,
    compute_eyring_branching,
    compute_root_reachable_strict_subgraph,
)
from rxnrlvr.crn.certify import (
    _oracle_accounting_snapshot,
    _oracle_provenance,
    assert_single_engine_no_cross_fallback,
    certify_step_full_dft,
)
from rxnrlvr.io_utils import (
    assert_not_mapping_key_path,
    atomic_write_json as _io_atomic_write_json,
    default_data_dir,
    safe_git_sha,
    sanitize_json_obj,
    sha256_bytes,
)
from rxnrlvr.oracles import PySCFDftOracle

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = default_data_dir() / "v4" / "crn_dft"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha(root: Path) -> str:
    return safe_git_sha(root)


def _slug(text: str, default: str = "queue") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip()).strip("_")
    return cleaned or default


def _assert_not_blind_key(path: Path) -> None:
    assert_not_mapping_key_path(Path(path.name), context="v4_2_certify_crn_dft")
    try:
        rn = path.resolve().name
        if rn != path.name:
            assert_not_mapping_key_path(Path(rn), context="v4_2_certify_crn_dft")
    except OSError:
        pass


def _json_sanitize(obj: Any) -> Any:
    return sanitize_json_obj(obj)


def _atomic_write_json(path: Path, payload: Any) -> str:
    return _io_atomic_write_json(path, payload, write_sha256=True)


def _parse_float_list(spec: str) -> tuple[float, ...]:
    vals = [float(tok.strip()) for tok in str(spec).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated float list, got {spec!r}")
    for v in vals:
        if (not math.isfinite(v)) or v <= 0.0:
            raise ValueError(f"Temperature must be finite and > 0 K, got {v!r}")
    return tuple(vals)


def _protocol_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "xc": str(args.xc).lower(),
        "basis": str(args.basis).lower(),
        "grid_level": int(args.grid_level),
        "density_fit": bool(args.density_fit),
        "grid_response": bool(args.grid_response),
        "hessian_method": str(args.hessian_method).lower(),
        "optimizer": str(args.optimizer).lower(),
        "endpoint_optimizer": str(args.endpoint_optimizer).lower(),
        "max_prfo_steps": int(args.max_prfo_steps),
        "irc_steps": int(args.irc_steps),
        "conv_tol": float(args.conv_tol),
        "max_cycle": int(args.max_cycle),
        "final_hessian_on_fail": bool(args.final_hessian_on_fail),
        "seed_target_mode": bool(args.seed_target_mode),
        "verify_endpoint_hessians": bool(args.verify_endpoint_hessians),
        "max_endpoint_grad_rms_meh": float(args.max_endpoint_grad_rms_meh),
        "ts_nu2_min_cm1": float(args.ts_nu2_min_cm1),
        "min_imag_tol_cm1": float(args.min_imag_tol_cm1),
        "certify_rerouted_endpoints": bool(args.certify_rerouted_endpoints),
    }


def _truncate_and_fsync(path: Path, size: int) -> None:
    with path.open("r+b") as fh:
        fh.truncate(int(size))
        fh.flush()
        os.fsync(fh.fileno())


def _load_resume_checkpoint(ckpt_jsonl: Path, proto_sig: dict[str, Any]) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not ckpt_jsonl.is_file():
        return done
    raw_bytes = ckpt_jsonl.read_bytes()
    if not raw_bytes.strip():
        if raw_bytes:
            _truncate_and_fsync(ckpt_jsonl, 0)
        return done

    raw_lines = raw_bytes.splitlines(keepends=True)
    valid_end = 0
    last_had_newline = True
    for line_no, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            valid_end += len(raw_line)
            last_had_newline = raw_line.endswith(b"\n")
            continue
        try:
            row = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if line_no == len(raw_lines):
                print(
                    f"[WARN] Truncating partial trailing line {line_no} in {ckpt_jsonl} "
                    f"(to {valid_end} bytes): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                _truncate_and_fsync(ckpt_jsonl, valid_end)
                break
            raise ValueError(f"Corrupt JSONL line {line_no} in {ckpt_jsonl}: {exc}") from exc
        valid_end += len(raw_line)
        last_had_newline = raw_line.endswith(b"\n")
        if not isinstance(row, dict) or "step_id" not in row:
            continue
        raw_sig = row.get("protocol_signature")
        if isinstance(raw_sig, dict) and "endpoint_optimizer" not in raw_sig:
            raw_sig = {**raw_sig, "endpoint_optimizer": "lbfgs"}
        if raw_sig != proto_sig:
            raise ValueError(
                f"Resume checkpoint {ckpt_jsonl} protocol mismatch (refusing to mix incompatible "
                f"DFT/density_fit/optimizer/endpoint_optimizer verdicts). Pass --no-resume or a fresh --out-dir."
            )
        done[str(row["step_id"])] = row

    if valid_end > 0 and not last_had_newline:
        with ckpt_jsonl.open("ab") as fh:
            fh.write(b"\n")
            fh.flush()
            os.fsync(fh.fileno())
    return done


def _append_checkpoint_row(ckpt_jsonl: Path, row: dict[str, Any]) -> None:
    ckpt_jsonl.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_sanitize(row), allow_nan=False) + "\n"
    with ckpt_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _candidate_to_step(cand: dict[str, Any]) -> tuple[ElementaryStep, np.ndarray | None]:
    z_raw = cand.get("z", cand.get("atomic_numbers"))
    if z_raw is None:
        raise ValueError(f"Candidate {cand.get('step_id')!r} missing atomic numbers ('z').")
    z = np.asarray(z_raw, dtype=np.int32).ravel()
    n = int(len(z))

    q_raw = cand.get("charge")
    u_raw = cand.get("uhf")
    if q_raw is None or isinstance(q_raw, bool) or not math.isfinite(float(q_raw)):
        raise ValueError(f"Candidate {cand.get('step_id')!r} missing explicit finite charge.")
    if u_raw is None or isinstance(u_raw, bool) or int(u_raw) < 0:
        raise ValueError(f"Candidate {cand.get('step_id')!r} missing explicit non-negative int uhf.")
    q = float(q_raw)
    uhf = int(u_raw)

    r_ang = np.asarray(cand["r_coords_ang"], dtype=np.float64).reshape(n, 3)
    ts_ang = np.asarray(cand["ts_coords_ang"], dtype=np.float64).reshape(n, 3)
    p_ang = np.asarray(cand["p_coords_ang"], dtype=np.float64).reshape(n, 3)

    def _flt(key: str, fallback: str | None = None, default: float = 0.0) -> float:
        val = cand.get(key)
        if val is None and fallback is not None:
            val = cand.get(fallback)
        if val is None:
            return default
        fv = float(val)
        return fv if math.isfinite(fv) else default

    step = ElementaryStep(
        step_id=str(cand["step_id"]),
        source_key=str(cand.get("r_key", cand.get("source_key", ""))),
        target_key=str(cand.get("p_key", cand.get("target_key", ""))),
        channel_key=str(cand.get("channel_key", "")),
        generation=int(cand.get("generation", 1)),
        ts_coords_ang=ts_ang,
        r_coords_ang=r_ang,
        p_coords_ang=p_ang,
        ts_energy_eh=_flt("ts_energy_eh", default=0.0),
        r_energy_eh=_flt("r_energy_eh", default=0.0),
        p_energy_eh=_flt("p_energy_eh", default=0.0),
        barrier_fwd_kcal=_flt("gfn2_barrier_fwd_kcal", "barrier_fwd_kcal", default=float("nan")),
        barrier_rev_kcal=_flt("gfn2_barrier_rev_kcal", "barrier_rev_kcal", default=float("nan")),
        nu1_cm1=_flt("gfn2_nu1_cm1", "nu1_cm1", default=0.0),
        nu2_cm1=_flt("gfn2_nu2_cm1", "nu2_cm1", default=0.0),
        grad_rms_eh_bohr=_flt("gfn2_grad_rms_eh_bohr", "grad_rms_eh_bohr", default=float("nan")),
        charge=q,
        uhf=uhf,
        atomic_numbers=z,
    )

    seed_vecs_mw: np.ndarray | None = None
    v1_raw = cand.get("v1_mw_unit")
    if v1_raw is not None:
        arr = np.asarray(v1_raw, dtype=np.float64).reshape(-1)
        if arr.size == 3 * n and bool(np.all(np.isfinite(arr))):
            nrm = float(np.linalg.norm(arr))
            if nrm > 1.0e-12:
                seed_vecs_mw = (arr / nrm)[:, None]
    return step, seed_vecs_mw


def _budget_skipped_row(
    cand: dict[str, Any],
    proto_sig: dict[str, Any],
    engine_name: str,
    *,
    priority_rank: int | None = None,
    engine_method: str = "",
    engine_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a budget-skipped certification row matching the full certified-row schema."""
    p_rank = cand.get("priority_rank") if priority_rank is None else priority_rank
    return {
        "step_id": str(cand["step_id"]),
        "priority_rank": p_rank,
        "reactant_id": str(cand.get("reactant_id", "")),
        "r_key": str(cand.get("r_key", cand.get("source_key", ""))),
        "p_key": str(cand.get("p_key", cand.get("target_key", ""))),
        "channel_key": str(cand.get("channel_key", "")),
        "is_dissociation": bool(cand.get("is_dissociation", False)),
        "spin_assignment_status": cand.get("spin_assignment_status"),
        "fragment_formulas": cand.get("fragment_formulas", []),
        "reverse_step_id": cand.get("reverse_step_id"),
        "cofragment_energy_offset_eh": cand.get("cofragment_energy_offset_eh", 0.0),
        "gfn2_barrier_fwd_kcal": cand.get("gfn2_barrier_fwd_kcal"),
        "passed_full_certification": False,
        "rerouted_certified": False,
        "optts_converged": False,
        "ts_is_index1": False,
        "ts_nu1_cm1": None,
        "ts_nu2_cm1": None,
        "ts_n_imag": 0,
        "ts_grad_rms_meh": None,
        "ts_grad_max_meh": None,
        "ts_energy_eh": None,
        "ts_spin_contamination": None,
        "irc_label": "budget_exhausted",
        "irc_connects_discovered_r": False,
        "irc_connects_discovered_p": False,
        "endpoint_a_key": "",
        "endpoint_b_key": "",
        "r_dft_energy_eh": None,
        "p_dft_energy_eh": None,
        "r_min_nu1_cm1": None,
        "p_min_nu1_cm1": None,
        "r_is_minimum": False,
        "p_is_minimum": False,
        "dft_barrier_fwd_kcal": None,
        "dft_barrier_rev_kcal": None,
        "dft_reaction_energy_kcal": None,
        "dft_minus_gfn2_barrier_kcal": None,
        "ts_coords_dft_ang": cand.get("ts_coords_ang", []),
        "r_coords_dft_ang": cand.get("r_coords_ang", []),
        "p_coords_dft_ang": cand.get("p_coords_ang", []),
        "dft_calls_optts_hess": 0,
        "dft_calls_irc_minima": 0,
        "total_dft_calls": 0,
        "wall_sec": 0.0,
        "r_grad_rms_meh": None,
        "p_grad_rms_meh": None,
        "endpoint_a_grad_rms_meh": None,
        "endpoint_b_grad_rms_meh": None,
        "r_grad_converged": False,
        "p_grad_converged": False,
        "max_endpoint_grad_rms_meh": float(proto_sig.get("max_endpoint_grad_rms_meh", 1.5)),
        "r_has_no_imag_strict": False,
        "p_has_no_imag_strict": False,
        "ts_nu2_positive": False,
        "connectivity_method": "bidirectional_endpoint_connectivity",
        "bidirectional_endpoint_connectivity_label": "budget_exhausted",
        "bidirectional_endpoint_connectivity_connects_r": False,
        "bidirectional_endpoint_connectivity_connects_p": False,
        "hessian_method_requested": str(proto_sig.get("hessian_method", "analytic")),
        "hessian_method_ts": "",
        "hessian_method_r": "",
        "hessian_method_p": "",
        "engine_track": "gpu4pyscf",
        "engine_name": engine_name,
        "engine_method": str(engine_method),
        "engine_provenance": dict(engine_provenance) if engine_provenance is not None else {},
        "hessian_calls": 0,
        "hvp_calls": 0,
        "hessian_gpu_sec": 0.0,
        "hvp_gpu_sec": 0.0,
        "cache_hits": 0,
        "uncached_dft_calls": 0,
        "budget_exhausted": True,
        "failure_reason": "budget_exhausted",
        "endpoint_hessians_verified": False,
        "optimizer": str(proto_sig.get("optimizer", "geometric_tric")),
        "init_grad_rms_meh": None,
        "min_grad_rms_meh": None,
        "endpoint_optimizer": str(proto_sig["endpoint_optimizer"]),
        "curvature_unconfirmed": False,
        "density_fit": bool(proto_sig["density_fit"]),
        "protocol_signature": proto_sig,
        "finished_utc": _utc_now_iso(),
    }


def _recompute_dft_eyring(
    rows: list[dict[str, Any]],
    *,
    root_species_key: str | None,
    temperatures_k: tuple[float, ...],
    include_rerouted: bool = False,
    reference_mode: str = "common_reactant",
) -> dict[str, Any]:
    step_dicts: list[dict[str, Any]] = []
    for row in rows:
        if bool(row.get("curvature_unconfirmed", False)):
            continue
        ok = bool(row.get("passed_full_certification")) or (
            include_rerouted and bool(row.get("rerouted_certified"))
        )
        if not ok:
            continue
        ea = row.get("dft_barrier_fwd_kcal")
        if ea is None or (not math.isfinite(float(ea))):
            continue
        tgt_key = str(row.get("p_key", ""))
        if include_rerouted and bool(row.get("rerouted_certified")) and not bool(row.get("passed_full_certification")):
            ea_k = str(row.get("endpoint_a_key", ""))
            eb_k = str(row.get("endpoint_b_key", ""))
            src_k = str(row.get("r_key", ""))
            if ea_k == src_k and eb_k:
                tgt_key = eb_k
            elif eb_k == src_k and ea_k:
                tgt_key = ea_k
        step_dicts.append(
            {
                "step_id": str(row["step_id"]),
                "source_key": str(row.get("r_key", "")),
                "target_key": tgt_key,
                "channel_key": str(row.get("channel_key", "")),
                "barrier_fwd_kcal": float(ea),
                "ts_energy_eh": row.get("ts_energy_eh"),
                "r_dft_energy_eh": row.get("r_dft_energy_eh"),
                "r_energy_eh": row.get("r_dft_energy_eh"),
                "protocol_signature": row.get("protocol_signature"),
            }
        )
    return compute_eyring_branching(
        {"root_species_key": root_species_key, "steps": step_dicts},
        temperatures_k=temperatures_k,
        reference_mode=str(reference_mode),
    )


def _barrier_error_stats(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    diffs: list[float] = []
    for r in rows:
        if not bool(r.get("passed_full_certification")):
            continue
        d = r.get("dft_minus_gfn2_barrier_kcal")
        if d is not None and math.isfinite(float(d)):
            diffs.append(float(d))
    if not diffs:
        return {"n": 0, "mae_kcal": None, "medae_kcal": None, "mean_signed_kcal": None, "max_abs_kcal": None}
    arr = np.asarray(diffs, dtype=np.float64)
    abs_arr = np.abs(arr)
    return {
        "n": int(len(diffs)),
        "mae_kcal": round(float(np.mean(abs_arr)), 4),
        "medae_kcal": round(float(np.median(abs_arr)), 4),
        "mean_signed_kcal": round(float(np.mean(arr)), 4),
        "max_abs_kcal": round(float(np.max(abs_arr)), 4),
    }


def _certify_queue(
    queue_path: Path,
    *,
    oracle: PySCFDftOracle,
    args: argparse.Namespace,
    proto_sig: dict[str, Any],
    temps: tuple[float, ...],
) -> tuple[Path, dict[str, Any]]:
    _assert_not_blind_key(queue_path)
    raw_bytes = queue_path.read_bytes()
    queue_sha = sha256_bytes(raw_bytes)
    q_data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(q_data, dict) or not isinstance(q_data.get("candidates"), list):
        raise ValueError(f"Invalid CRN DFT queue JSON: {queue_path}")

    candidates: list[dict[str, Any]] = list(q_data["candidates"])
    if args.max_candidates is not None:
        candidates = candidates[: max(0, int(args.max_candidates))]

    stem = queue_path.stem
    if stem.startswith("crn_dft_queue_"):
        tag = _slug(stem[len("crn_dft_queue_") :], default="queue")
    else:
        tag = _slug(stem, default="queue")

    ckpt_jsonl = args.out_dir / f".crn_dft_ckpt_{tag}.jsonl"
    if not args.resume and ckpt_jsonl.exists():
        ckpt_jsonl.unlink()
    resumed = _load_resume_checkpoint(ckpt_jsonl, proto_sig) if args.resume else {}

    t0 = time.monotonic()
    acc_start = _oracle_accounting_snapshot(oracle)
    rows_out: list[dict[str, Any]] = []

    print(
        f"=== [V4.2 CRN DFT Certify] queue={queue_path.name} n_cands={len(candidates)} "
        f"resumed={len(resumed)} xc={args.xc}/{args.basis} grid={args.grid_level} "
        f"df={args.density_fit} grid_resp={args.grid_response} opt={args.optimizer} "
        f"ep_opt={args.endpoint_optimizer} max_calls={args.max_calls} ===",
        flush=True,
    )

    for idx, cand in enumerate(candidates):
        sid = str(cand["step_id"])
        if sid in resumed:
            rows_out.append(resumed[sid])
            print(
                f"  [{idx + 1}/{len(candidates)} {sid}] RESUMED "
                f"passed={resumed[sid].get('passed_full_certification')} "
                f"reason={resumed[sid].get('failure_reason')}",
                flush=True,
            )
            continue

        hess_used = int(getattr(oracle, "n_hessian_calls", 0))
        hit_call_cap = int(oracle.total_calls) >= int(args.max_calls)
        hit_hess_cap = (args.max_hessian_calls is not None) and (hess_used >= int(args.max_hessian_calls))
        if hit_call_cap or hit_hess_cap:
            engine_m_skip, engine_p_skip = _oracle_provenance(oracle, "gpu4pyscf")
            row = _budget_skipped_row(
                cand,
                proto_sig,
                oracle.name,
                priority_rank=cand.get("priority_rank", idx + 1),
                engine_method=engine_m_skip,
                engine_provenance=engine_p_skip,
            )
            rows_out.append(row)
            print(
                f"  [{idx + 1}/{len(candidates)} {sid}] SKIPPED budget_exhausted "
                f"(calls={oracle.total_calls}/{args.max_calls}, "
                f"hess={hess_used}/{args.max_hessian_calls})",
                flush=True,
            )
            continue

        step, seed_vecs_mw = _candidate_to_step(cand)
        print(
            f"  [{idx + 1}/{len(candidates)} {sid}] n={len(step.atomic_numbers)} q={step.charge:+.0f} "
            f"uhf={step.uhf} dissoc={bool(cand.get('is_dissociation', False))} "
            f"gfn2_Ea={step.barrier_fwd_kcal:.2f} kcal/mol ...",
            flush=True,
        )
        cert = certify_step_full_dft(
            oracle,
            step,
            max_prfo_steps=int(args.max_prfo_steps),
            irc_steps=int(args.irc_steps),
            verify_endpoint_hessians=bool(args.verify_endpoint_hessians),
            max_endpoint_grad_rms_meh=float(args.max_endpoint_grad_rms_meh),
            min_imag_tol_cm1=float(args.min_imag_tol_cm1),
            ts_nu2_min_cm1=float(args.ts_nu2_min_cm1),
            hessian_method=str(args.hessian_method),
            grid_response=bool(args.grid_response),
            seed_vecs_mw=seed_vecs_mw,
            expected_track="gpu4pyscf",
            optimizer=str(args.optimizer),
            final_hessian_on_fail=bool(args.final_hessian_on_fail),
            seed_target_mode=bool(args.seed_target_mode),
            certify_rerouted_endpoints=bool(args.certify_rerouted_endpoints),
            endpoint_optimizer=str(args.endpoint_optimizer),
        )
        gfn2_ea = cand.get("gfn2_barrier_fwd_kcal")
        dft_minus_gfn2: float | None = None
        if gfn2_ea is not None and math.isfinite(float(gfn2_ea)) and math.isfinite(float(cert.dft_barrier_fwd_kcal)):
            dft_minus_gfn2 = float(cert.dft_barrier_fwd_kcal) - float(gfn2_ea)

        row = asdict(cert)
        row.update(
            {
                "priority_rank": cand.get("priority_rank", idx + 1),
                "reactant_id": str(cand.get("reactant_id", "")),
                "r_key": str(cand.get("r_key", cand.get("source_key", ""))),
                "p_key": str(cand.get("p_key", cand.get("target_key", ""))),
                "channel_key": str(cand.get("channel_key", "")),
                "is_dissociation": bool(cand.get("is_dissociation", False)),
                "spin_assignment_status": cand.get("spin_assignment_status"),
                "fragment_formulas": cand.get("fragment_formulas", []),
                "reverse_step_id": cand.get("reverse_step_id"),
                "cofragment_energy_offset_eh": cand.get("cofragment_energy_offset_eh", 0.0),
                "gfn2_barrier_fwd_kcal": gfn2_ea,
                "dft_minus_gfn2_barrier_kcal": dft_minus_gfn2,
                "density_fit": bool(args.density_fit),
                "protocol_signature": proto_sig,
                "finished_utc": _utc_now_iso(),
            }
        )
        rows_out.append(row)
        # Only persist completed non-budget-exhausted entries so reruns with higher budget retry skipped steps
        if not bool(cert.budget_exhausted):
            _append_checkpoint_row(ckpt_jsonl, row)

        print(
            f"  [{idx + 1}/{len(candidates)} {sid}] PASSED={cert.passed_full_certification} "
            f"rerouted={cert.rerouted_certified} conv={cert.optts_converged} idx1={cert.ts_is_index1} "
            f"nu1={cert.ts_nu1_cm1:.1f} nu2={cert.ts_nu2_cm1:.1f} grms={cert.ts_grad_rms_meh:.2f}mEh "
            f"conn={cert.bidirectional_endpoint_connectivity_label} "
            f"dft_Ea={cert.dft_barrier_fwd_kcal:.2f} reason={cert.failure_reason} "
            f"calls={cert.total_dft_calls} (uncached={cert.uncached_dft_calls}, hits={cert.cache_hits}) "
            f"wall={cert.wall_sec}s",
            flush=True,
        )

    acc_end = _oracle_accounting_snapshot(oracle)
    engine_method, engine_prov = _oracle_provenance(oracle, "gpu4pyscf")
    reason_counts = Counter(
        "passed"
        if bool(r.get("passed_full_certification"))
        else str(r.get("failure_reason") or "failed_unknown")
        for r in rows_out
    )
    root_key = q_data.get("root_species_key")
    root_subgraph = (
        compute_root_reachable_strict_subgraph(rows_out, str(root_key))
        if root_key is not None and str(root_key).strip()
        else None
    )
    eyring_ref_mode = str(getattr(args, "eyring_reference_mode", "common_reactant"))
    companion_ref_mode = "local_barrier" if eyring_ref_mode == "common_reactant" else "common_reactant"
    eyring_strict = _recompute_dft_eyring(
        rows_out,
        root_species_key=root_key,
        temperatures_k=temps,
        include_rerouted=False,
        reference_mode=eyring_ref_mode,
    )
    eyring_strict_companion = _recompute_dft_eyring(
        rows_out,
        root_species_key=root_key,
        temperatures_k=temps,
        include_rerouted=False,
        reference_mode=companion_ref_mode,
    )
    eyring_with_rerouted = (
        _recompute_dft_eyring(
            rows_out,
            root_species_key=root_key,
            temperatures_k=temps,
            include_rerouted=True,
            reference_mode=eyring_ref_mode,
        )
        if args.certify_rerouted_endpoints
        else None
    )

    n_passed = sum(
        1
        for r in rows_out
        if bool(r.get("passed_full_certification")) and not bool(r.get("curvature_unconfirmed", False))
    )
    n_rerouted = sum(1 for r in rows_out if bool(r.get("rerouted_certified")))
    n_budget = sum(1 for r in rows_out if bool(r.get("budget_exhausted")))
    payload: dict[str, Any] = {
        "schema": "rxnrlvr-crn-dft-certified/v4",
        "created_utc": _utc_now_iso(),
        "host": socket.gethostname(),
        "repo_commit": _git_sha(REPO_ROOT),
        "queue_path": str(queue_path),
        "queue_sha256": queue_sha,
        "label": q_data.get("label"),
        "mode": q_data.get("mode"),
        "reactant_id": q_data.get("reactant_id"),
        "formula": q_data.get("formula"),
        "root_species_key": root_key,
        "protocol": {
            **proto_sig,
            "engine_track": "gpu4pyscf",
            "engine_name": oracle.name,
            "engine_method": engine_method,
            "engine_provenance": engine_prov,
            "cross_fallback_allowed": False,
            "max_prfo_steps": int(args.max_prfo_steps),
            "irc_steps": int(args.irc_steps),
            "final_hessian_on_fail": bool(args.final_hessian_on_fail),
            "seed_target_mode": bool(args.seed_target_mode),
            "conv_tol": float(args.conv_tol),
            "max_cycle": int(args.max_cycle),
            "cache_dir": str(oracle.cache_dir) if oracle.cache_dir is not None else None,
            "connectivity_method": "bidirectional_endpoint_connectivity",
            "eyring_reference_mode": eyring_ref_mode,
            "eyring_reference_state_policy": eyring_strict.get("reference_state_policy"),
        },
        "summary": {
            "n_candidates": len(rows_out),
            "n_passed_full_certification": n_passed,
            "n_rerouted_certified": n_rerouted,
            "n_budget_exhausted": n_budget,
            "pass_rate": round(float(n_passed) / float(len(rows_out)), 6) if rows_out else 0.0,
            "outcome_counts": dict(sorted(reason_counts.items())),
            "dft_minus_gfn2_barrier_stats": _barrier_error_stats(rows_out),
            "n_strict_steps_reachable_from_root": (
                root_subgraph["n_strict_steps_reachable_from_root"] if root_subgraph is not None else None
            ),
            "root_disconnected": root_subgraph["root_disconnected"] if root_subgraph is not None else None,
            "root_incident_all_failed": (
                root_subgraph["root_incident_all_failed"] if root_subgraph is not None else None
            ),
            "root_reachability_warning": root_subgraph["warning"] if root_subgraph is not None else None,
            "eyring_reference_mode": eyring_strict.get("reference_mode"),
            "eyring_reference_state_policy": eyring_strict.get("reference_state_policy"),
            "eyring_warnings": eyring_strict.get("warnings", []),
        },
        "accounting": {
            "queue_uncached_calls": int(round(acc_end["total_calls"] - acc_start["total_calls"])),
            "queue_hessian_calls": int(round(acc_end["n_hessian_calls"] - acc_start["n_hessian_calls"])),
            "queue_cache_hits": int(round(acc_end["n_cache_hits"] - acc_start["n_cache_hits"])),
            "run_total_uncached_calls": int(round(acc_end["total_calls"])),
            "max_calls": int(args.max_calls),
            "max_hessian_calls": args.max_hessian_calls,
            "wall_sec": round(time.monotonic() - t0, 2),
        },
        "root_reachable_strict_subgraph": root_subgraph,
        "eyring_branching_dft": eyring_strict,
        "eyring_branching_dft_sensitivity": eyring_strict_companion,
        "eyring_branching_dft_including_rerouted": eyring_with_rerouted,
        "certifications": rows_out,
    }
    out_path = args.out_dir / f"crn_dft_certified_{tag}.json"
    _atomic_write_json(out_path, payload)
    print(
        f"=== [V4.2 CRN DFT DONE] queue={queue_path.name} passed={n_passed}/{len(rows_out)} "
        f"rerouted={n_rerouted} budget_hit={n_budget} "
        f"uncached={payload['accounting']['run_total_uncached_calls']}/{args.max_calls} "
        f"-> {out_path.name} ===",
        flush=True,
    )
    return out_path, payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V4.2: Torch-free hybrid-DFT certification of CRN steps.")
    ap.add_argument("--queue", type=Path, nargs="+", required=True, help="One or more crn_dft_queue_*.json files.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional isolated disk cache dir (auto-segregated by density_fit).")

    ap.add_argument("--xc", type=str, default="wb97x")
    ap.add_argument("--basis", type=str, default="def2-svp")
    ap.add_argument("--grid-level", type=int, default=2)
    ap.add_argument("--density-fit", action="store_true", help="Enable density fitting (default False; never mixed with False cache).")
    ap.add_argument("--grid-response", dest="grid_response", action="store_true")
    ap.add_argument("--no-grid-response", dest="grid_response", action="store_false")
    ap.set_defaults(grid_response=True)
    ap.add_argument("--hessian-method", choices=("analytic", "fd", "lanczos", "auto"), default="analytic")
    ap.add_argument("--optimizer", choices=("geometric_tric", "prfo_v4", "prfo"), default="geometric_tric")
    ap.add_argument("--endpoint-optimizer", choices=("lbfgs", "geometric_tric"), default="lbfgs")
    ap.add_argument("--max-prfo-steps", type=int, default=80)
    ap.add_argument("--irc-steps", type=int, default=26)
    ap.add_argument("--max-endpoint-grad-rms-meh", type=float, default=1.5)
    ap.add_argument("--ts-nu2-min-cm1", type=float, default=0.0)
    ap.add_argument("--min-imag-tol-cm1", type=float, default=0.0)
    ap.add_argument("--final-hessian-on-fail", dest="final_hessian_on_fail", action="store_true")
    ap.add_argument("--no-final-hessian-on-fail", dest="final_hessian_on_fail", action="store_false")
    ap.set_defaults(final_hessian_on_fail=False)
    ap.add_argument("--verify-endpoint-hessians", dest="verify_endpoint_hessians", action="store_true")
    ap.add_argument("--no-verify-endpoint-hessians", dest="verify_endpoint_hessians", action="store_false")
    ap.set_defaults(verify_endpoint_hessians=True)
    ap.add_argument("--certify-rerouted-endpoints", action="store_true")
    ap.add_argument("--seed-target-mode", action="store_true")

    ap.add_argument("--max-calls", type=int, default=4_000, help="Hard fail-closed uncached DFT call cap.")
    ap.add_argument("--max-hessian-calls", type=int, default=None)
    ap.add_argument("--max-candidates", type=int, default=None)
    ap.add_argument("--conv-tol", type=float, default=1.0e-8)
    ap.add_argument("--max-cycle", type=int, default=120)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--temperatures-k", type=str, default="298.15,600.0,1000.0")
    ap.add_argument(
        "--eyring-reference-mode",
        choices=("common_reactant", "local_barrier"),
        default="common_reactant",
        help=(
            "Primary Eyring reactant energy reference mode (default: common_reactant / "
            "Curtin-Hammett regime; complementary sensitivity table is always emitted)."
        ),
    )
    ap.add_argument("--resume", dest="resume", action="store_true")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.set_defaults(resume=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if not args.grid_response:
        print(
            "WARNING: --no-grid-response requested; GPU4PySCF 1.8.1 requires grid_response=True "
            "for UKS/RKS analytic Hessian parity.",
            file=sys.stderr,
            flush=True,
        )

    temps = _parse_float_list(args.temperatures_k)
    proto_sig = _protocol_signature(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_tag = "df" if args.density_fit else "nodf"
    cache_dir = args.cache_dir if args.cache_dir is not None else (args.out_dir / f"cache_gpu4pyscf_{df_tag}")

    oracle = PySCFDftOracle(
        xc=str(args.xc),
        basis=str(args.basis),
        grid_level=int(args.grid_level),
        use_gpu=not bool(args.cpu_only),
        conv_tol=float(args.conv_tol),
        max_cycle=int(args.max_cycle),
        cache_dir=cache_dir,
        max_calls=int(args.max_calls),
        max_hessian_calls=args.max_hessian_calls,
        hessian_grid_response=bool(args.grid_response),
        density_fit=bool(args.density_fit),
    )
    summaries: list[dict[str, Any]] = []
    try:
        assert_single_engine_no_cross_fallback(oracle, expected_track="gpu4pyscf")

        for q_path in args.queue:
            if not q_path.is_file():
                raise FileNotFoundError(f"Queue file not found: {q_path}")
            out_path, payload = _certify_queue(q_path, oracle=oracle, args=args, proto_sig=proto_sig, temps=temps)
            summaries.append(
                {
                    "queue_path": str(q_path),
                    "certified_path": str(out_path),
                    "reactant_id": payload.get("reactant_id"),
                    "label": payload.get("label"),
                    "mode": payload.get("mode"),
                    "summary": payload["summary"],
                    "root_reachable_strict_subgraph": payload.get("root_reachable_strict_subgraph"),
                    "eyring_reference_mode": payload.get("eyring_branching_dft", {}).get("reference_mode"),
                    "eyring_reference_state_policy": payload.get("eyring_branching_dft", {}).get(
                        "reference_state_policy"
                    ),
                }
            )

        if len(summaries) > 1:
            sum_path = args.out_dir / "crn_dft_certified_summary.json"
            _atomic_write_json(
                sum_path,
                {
                    "schema": "rxnrlvr-crn-dft-summary/v4",
                    "created_utc": _utc_now_iso(),
                    "repo_commit": _git_sha(REPO_ROOT),
                    "protocol": proto_sig,
                    "n_queues": len(summaries),
                    "total_uncached_calls": int(oracle.total_calls),
                    "max_calls": int(args.max_calls),
                    "queues": summaries,
                },
            )
    finally:
        if hasattr(oracle, "close"):
            oracle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
