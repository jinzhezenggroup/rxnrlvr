"""SFT and single-ended zero-label Flow-GRPO / DiffusionNFT + async BE-GAD self-play trainer for rxnrlvr.

Modular components live in torch-free submodules (``arms.py``, ``rewards.py``, ``buffer.py``,
``eval.py``) and are re-exported here for 100% backwards-compatible imports.
"""
from __future__ import annotations

import copy
import math
import multiprocessing as mp
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import MODE_CANONICAL_METRIC, be_change_reaction_seed
from rxnrlvr.io_utils import sha256_file
from rxnrlvr.models.flow import (
    V3_OPTIONAL_STATE_PREFIXES,
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    EventPolicyRollout,
    FlowBatch,
    SDERollout,
    center_masked,
    collate_records,
    convert_mode_space_torch,
    extract_coords_and_be,
    extract_modes,
    load_pretrained_partial,
    project_conserved_be,
)
from rxnrlvr.oracles import MoleculeInput, OracleBudgetExceededError
from rxnrlvr.rlvr.arms import (
    _ARM_ALIAS_MAP,
    _DEFAULT_ANCHOR_LOSS_WEIGHT,
    ARM_DISPLAY_NAMES,
    RLVRConfig,
    TrainConfig,
    _build_scale_buckets,
    _scale_quadrant_bucket,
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
    _extract_canonical_mode_mw,
    _json_float,
    _kabsch_align_with_rotation,
    symmetrize_record_rp,
)
from rxnrlvr.rlvr.eval import (
    _FORBIDDEN_SINGLE_ENDED_META_KEYS,
    _init_verify_worker,
    _make_budget_exhausted_result,
    _run_gad_single_with_seed,
    _run_verify_single_with_seed,
    _strip_record_for_single_ended,
    _worker_gad_single,
    _worker_verify_double,
    _worker_verify_single,
    build_verifier_worker_kwargs,
    estimate_gad_call_reserve,
    estimate_verify_call_reserve,
    evaluate_double_ended_oracle,
    evaluate_fixed_x0_direction_control,
    evaluate_single_ended_oracle,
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
from rxnrlvr.thread_env import spawn_worker_init
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    VerificationResult,
)


def mask_batch_zero_spin_cond(batch: FlowBatch) -> FlowBatch:
    """Return a copy of ``batch`` with model-input ``charge/uhf/s_r/q_glob`` zeroed.

    Delegates to :meth:`FlowBatch.zero_spin_cond`. Quantum oracles and exported candidates
    MUST continue receiving exact ``charge`` and ``uhf``.
    """
    return batch.zero_spin_cond()


def file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 digest for a file."""
    return sha256_file(path)


class EMAState:
    """Exponential moving average shadow weights for SFT checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def copy_from(self, model: nn.Module) -> None:
        """Synchronize shadow weights to ``model`` in-place without reallocating tensors."""
        for k, v in model.state_dict().items():
            self.shadow[k].copy_(v.detach())

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v)
            else:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def apply_to(self, model: nn.Module) -> dict[str, Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup


def save_checkpoint(
    path: str | Path,
    model: ConservedSaddleFlow,
    *,
    ema_state: EMAState | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_config": model.config.to_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    if ema_state is not None:
        payload["ema_state"] = {k: v.detach().cpu() for k, v in ema_state.shadow.items()}
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out


def load_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
    config_overrides: dict[str, Any] | None = None,
    strict: bool | None = None,
    allow_missing_prefixes: tuple[str, ...] | None = None,
    allow_unexpected_prefixes: tuple[str, ...] = (),
) -> tuple[ConservedSaddleFlow, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ConservedSaddleConfig.from_dict(payload["model_config"])
    if config_overrides:
        cfg = cfg.with_overrides(**config_overrides)
    model = ConservedSaddleFlow(cfg).to(device)
    state_key = "ema_state" if (use_ema and "ema_state" in payload) else "model_state"
    meta = dict(payload.get("metadata", {}))
    use_strict = (not config_overrides) if strict is None else bool(strict)
    if use_strict:
        model.load_state_dict(payload[state_key], strict=True)
    else:
        prefixes = V3_OPTIONAL_STATE_PREFIXES if allow_missing_prefixes is None else allow_missing_prefixes
        report = load_pretrained_partial(
            model,
            payload[state_key],
            allow_missing_prefixes=prefixes,
            allow_unexpected_prefixes=allow_unexpected_prefixes,
        )
        meta["partial_load"] = {
            "n_loaded": len(report["loaded_keys"]),
            "missing_keys": report["missing_keys"],
            "unexpected_keys": report["unexpected_keys"],
        }
    return model, meta


def analytic_per_dof_kl(
    mean_new: Tensor, mean_ref: Tensor, std: float, mask: Tensor
) -> Tensor:
    """Exact per-DOF zero-CoM Gaussian KL ``||mu_new - mu_ref||^2 / (2 * std^2 * dof)``."""
    diff = center_masked(mean_new - mean_ref, mask)
    sq = (diff * diff).sum(dim=(1, 2))
    dof = (3.0 * (mask.sum(dim=1).to(mean_new.dtype) - 1.0)).clamp_min(1.0)
    return 0.5 * sq / (std * std * dof)


def analytic_per_dof_be_kl(
    mean_new_b: Tensor, mean_ref_b: Tensor, std_b: float, mask: Tensor
) -> Tensor:
    """Exact per-DOF conserved-BE Gaussian KL on ``{V = V^T, sum V = 0}``."""
    diff = project_conserved_be(mean_new_b - mean_ref_b, mask)
    sq = (diff * diff).sum(dim=(1, 2))
    n_at = mask.sum(dim=1).to(mean_new_b.dtype)
    dof = (0.5 * n_at * (n_at + 1.0) - 1.0).clamp_min(1.0)
    return 0.5 * sq / (std_b * std_b * dof)


class SingleEndedRLVRTrainer:
    """End-to-end trainer for closed-shell SFT, single-ended Flow-GRPO / DiffusionNFT + BE-GAD, and arms A–H."""

    def __init__(
        self,
        model: ConservedSaddleFlow,
        config: TrainConfig | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self.cfg = config or TrainConfig()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device)
        validate_arm_invariants(self.cfg, self.model.config)
        min_bar_fwd = (
            max(float(self.cfg.elite_min_barrier_kcal), float(self.cfg.min_barrier_v4_kcal))
            if self.cfg.reward_mode == "v4_smooth"
            else float(self.cfg.elite_min_barrier_kcal)
        )
        admission_cfg = EliteAdmissionConfig(
            multi_channel=bool(self.cfg.multi_channel_elites),
            require_stationary_grad=bool(self.cfg.elite_require_stationary_grad),
            max_grad_rms_eh_bohr=self.cfg.elite_max_grad_rms_eh_bohr,
            max_grad_max_eh_bohr=self.cfg.elite_max_grad_max_eh_bohr,
            min_barrier_kcal=min_bar_fwd,
            min_barrier_rev_kcal=(
                float(self.cfg.min_barrier_v4_kcal) if self.cfg.reward_mode == "v4_smooth" else None
            ),
            max_barrier_kcal=float(self.cfg.elite_max_barrier_kcal),
            max_spin_contamination=self.cfg.elite_max_spin_contamination,
        )
        self.elite_buffer = PhysicsSearchEliteBuffer(admission_cfg)
        self.known_channels_by_rxn: dict[str, set[str]] = {}
        self.total_oracle_calls: int = 0

    @property
    def elite_archive(self) -> dict[tuple[str, str], tuple[float, ReactionRecord]]:
        """Backwards-compatible lightweight view over :attr:`elite_buffer` (avoids duplicate RAM storage)."""
        return {
            key: (entry.quality, entry.to_reaction_record(include_mode=True))
            for key, entry in self.elite_buffer.store.items()
        }

    def _extract_canonical_modes(
        self, u_gen: Tensor | None, x_coords: Tensor, batch: FlowBatch
    ) -> list[np.ndarray | None]:
        """Extract per-sample canonical mass-weighted ``[v-]`` modes, converting space if needed."""
        if u_gen is None:
            return [None] * batch.batch_size
        u_canon = u_gen
        if self.model.config.mode_space != MODE_CANONICAL_METRIC:
            u_canon = convert_mode_space_torch(
                u_gen,
                batch.atomic_numbers,
                batch.mask,
                src_space=self.model.config.mode_space,
                dst_space=MODE_CANONICAL_METRIC,
                coords=x_coords,
                tr_project=True,
            )
        return extract_modes(u_canon, batch.mask)

    def train_sft(
        self,
        train_records: list[ReactionRecord],
        val_records: list[ReactionRecord] | None = None,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Supervised clean-target OT-CFM pretraining with EMA, prepacked GPU batching, and R<->P symmetrization."""
        cfg = self.cfg
        if not train_records:
            raise ValueError("train_records must be non-empty")
        for rec in train_records:
            rec.ensure_reactant_metadata()
        if val_records:
            for rec in val_records:
                rec.ensure_reactant_metadata()

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        mode = self.model.config.mode
        all_train: list[ReactionRecord] = list(train_records)
        if cfg.symmetrize_endpoints:
            for rec in train_records:
                if rec.p_coords_ang is not None and rec.ts_coords_ang is not None:
                    rr = symmetrize_record_rp(rec)
                    rr.ensure_reactant_metadata()
                    all_train.append(rr)

        # Pre-collate entire SFT dataset onto target device once for zero-overhead GPU slicing
        packed_train = collate_records(
            all_train, device=self.device, mode=mode, include_targets=True
        )
        packed_val = (
            collate_records(val_records, device=self.device, mode=mode, include_targets=True)
            if val_records
            else None
        )
        n_train = packed_train.batch_size

        torch.manual_seed(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.sft_lr,
            betas=(cfg.sft_beta1, 0.999),
            weight_decay=cfg.sft_weight_decay,
        )
        ema = EMAState(self.model, decay=cfg.sft_ema_decay)
        ema_start = min(500, cfg.sft_steps // 10)
        t_start = time.monotonic()
        history: list[dict[str, float]] = []
        best_val = float("inf")
        best_ema_shadow: dict[str, Tensor] | None = None
        last_step = 0

        for step in range(1, cfg.sft_steps + 1):
            if (time.monotonic() - t_start) > cfg.max_wall_sec:
                break
            last_step = step
            if step <= cfg.sft_warmup_steps and cfg.sft_warmup_steps > 0:
                lr_scale = float(step) / float(cfg.sft_warmup_steps)
            else:
                denom = max(cfg.sft_steps - cfg.sft_warmup_steps, 1)
                prog = min(1.0, float(step - cfg.sft_warmup_steps) / float(denom))
                lr_scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.sft_lr * lr_scale

            idxs = torch.randint(0, n_train, (cfg.sft_batch_size,), device=self.device, generator=gen)
            batch = packed_train.index_select(idxs)

            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = self.model.cfm_loss(batch, generator=gen)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.sft_grad_clip)
            optimizer.step()
            if step <= ema_start:
                ema.copy_from(self.model)
            else:
                ema.update(self.model)

            if step % max(cfg.sft_eval_every, 1) == 0 or step == cfg.sft_steps:
                entry: dict[str, float] = {
                    "step": float(step),
                    "train_total": float(losses["total"].item()),
                    "train_geom": float(losses["geometry"].item()),
                    "train_dist": float(losses["distance"].item()),
                    "train_event": float(losses["event"].item()),
                    "wall_sec": float(time.monotonic() - t_start),
                }
                if packed_val is not None:
                    backup = ema.apply_to(self.model)
                    val_loss = self._eval_packed_cfm_loss(packed_val, batch_size=cfg.sft_batch_size)
                    self.model.load_state_dict(backup, strict=True)
                    entry["val_total"] = val_loss
                    if val_loss < best_val:
                        best_val = val_loss
                        best_ema_shadow = {k: v.detach().clone() for k, v in ema.shadow.items()}
                history.append(entry)
                print(
                    f"[SFT step {step:6d}/{cfg.sft_steps}] "
                    f"train={entry['train_total']:.4f} "
                    f"(g={entry['train_geom']:.4f} d={entry['train_dist']:.4f} e={entry['train_event']:.4f}) "
                    + (f"val={entry['val_total']:.4f} " if "val_total" in entry else "")
                    + f"wall={entry['wall_sec']:.1f}s",
                    flush=True,
                )

        if best_ema_shadow is not None:
            ema.shadow = best_ema_shadow
        ema.apply_to(self.model)

        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                ema_state=ema,
                metadata={
                    "stage": "sft",
                    "steps_completed": int(last_step),
                    "best_val_loss": best_val if math.isfinite(best_val) else None,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
        return {
            "steps_completed": int(last_step),
            "best_val_loss": best_val if math.isfinite(best_val) else None,
            "wall_sec": float(time.monotonic() - t_start),
            "history": history,
        }

    @torch.no_grad()
    def _eval_packed_cfm_loss(self, packed: Any, *, batch_size: int = 64) -> float:
        self.model.eval()
        gen = torch.Generator(device=self.device)
        gen.manual_seed(12345)
        n = packed.batch_size
        totals: list[float] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idxs = torch.arange(start, end, device=self.device)
            batch = packed.index_select(idxs)
            losses = self.model.cfm_loss(batch, generator=gen)
            totals.append(float(losses["total"].item()) * (end - start))
        return float(sum(totals) / max(n, 1))

    def _register_elite(
        self,
        rec: ReactionRecord,
        ts_coords_ang: np.ndarray,
        ver: VerificationResult,
        *,
        source: str = "gad",
        search_cost_evals: int | None = None,
        discovered_at_oracle_calls: int | None = None,
        mode_vec_mw: np.ndarray | None = None,
    ) -> bool:
        """Insert a verified stationary ``one_R`` saddle into the multi-channel elite buffer."""
        at_calls = self.total_oracle_calls if discovered_at_oracle_calls is None else int(discovered_at_oracle_calls)
        admitted, _reason = self.elite_buffer.admit(
            rec,
            ts_coords_ang,
            ver,
            source=source,
            search_cost_evals=search_cost_evals,
            discovered_at_oracle_calls=at_calls,
            mode_vec_mw=mode_vec_mw,
        )
        if not admitted:
            return False
        assert ver.channel_key is not None
        self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(ver.channel_key)
        return True

    def _collate_elite_entries(
        self, entries: list[EliteEntry], *, include_mode: bool, include_cond_delta_b: bool
    ) -> Any:
        recs = [e.to_reaction_record(include_mode=include_mode) for e in entries]
        cond_dbs: list[np.ndarray | None] | None = None
        if include_cond_delta_b:
            cond_dbs = [
                (e.delta_b if e.delta_b is not None else ((e.b_p - e.b_r) if e.b_p is not None else None))
                for e in entries
            ]
        return collate_records(
            recs,
            device=self.device,
            mode="single_ended",
            include_targets=True,
            cond_delta_bs=cond_dbs,
        )

    def _save_milestone_checkpoints(
        self,
        *,
        milestones: tuple[int, ...],
        saved_milestones: set[int],
        milestone_records: list[dict[str, Any]],
        checkpoint_path: str | Path | None,
        checkpoint_dir: str | Path | None,
        elite_buffer_path: str | Path | None,
        iteration: int,
        cumulative_status_counts: dict[str, int],
        t_start: float,
        all_fail_pos_adv_frac: float,
        force_final_milestone: bool = False,
    ) -> None:
        if not milestones:
            return
        if checkpoint_dir is not None:
            out_dir = Path(checkpoint_dir)
            stem = Path(checkpoint_path).stem if checkpoint_path is not None else f"arm_{self.cfg.arm_name or 'rlvr'}"
        elif checkpoint_path is not None:
            cp = Path(checkpoint_path)
            out_dir = cp.parent
            stem = cp.stem
        else:
            return

        for m in sorted({int(x) for x in milestones if int(x) >= 0}):
            if m in saved_milestones:
                continue
            reached = self.total_oracle_calls >= m
            final_cap_match = force_final_milestone and (m == int(self.cfg.max_oracle_calls))
            if not (reached or final_cap_match):
                continue
            m_path = out_dir / f"{stem}_calls{m}.pt"
            buf_snap_path: str | None = None
            buf_snap_sha: str | None = None
            if elite_buffer_path is not None and len(self.elite_buffer) > 0:
                bp = Path(elite_buffer_path)
                snap = bp.parent / f"{bp.stem}_calls{m}{bp.suffix or '.npz'}"
                self.elite_buffer.save(snap)
                buf_snap_path = str(snap)
                buf_snap_sha = file_sha256(snap)
            save_checkpoint(
                m_path,
                self.model,
                metadata={
                    "stage": "single_ended_rlvr_milestone",
                    "arm_name": self.cfg.arm_name,
                    "milestone_calls": int(m),
                    "actual_oracle_calls": int(self.total_oracle_calls),
                    "iteration": int(iteration),
                    "elite_archive_size": len(self.elite_buffer),
                    "elite_buffer_size": len(self.elite_buffer),
                    "elite_channel_entropy": self.elite_buffer.channel_entropy(),
                    "all_fail_non_one_r_pos_adv_frac": float(all_fail_pos_adv_frac),
                    "cumulative_status_counts": dict(cumulative_status_counts),
                    "wall_sec": float(time.monotonic() - t_start),
                    "elite_buffer_snapshot": buf_snap_path,
                    "elite_buffer_snapshot_sha256": buf_snap_sha,
                    "train_config": self.cfg.to_dict(),
                },
            )
            sha = file_sha256(m_path)
            milestone_records.append(
                {
                    "milestone_calls": int(m),
                    "actual_oracle_calls": int(self.total_oracle_calls),
                    "iteration": int(iteration),
                    "path": str(m_path),
                    "sha256": sha,
                    "elite_buffer_snapshot": buf_snap_path,
                    "elite_buffer_snapshot_sha256": buf_snap_sha,
                }
            )
            saved_milestones.add(m)

    def _sample_reactant_batch(
        self,
        pool: list[ReactionRecord],
        buckets: dict[str, list[int]],
        k: int,
        rng: np.random.Generator,
    ) -> list[ReactionRecord]:
        if (not self.cfg.scale_balanced_sampling) or len(buckets) <= 1:
            idxs = rng.choice(len(pool), size=min(k, len(pool)), replace=len(pool) < k)
            return [pool[int(i)] for i in idxs]
        bucket_names = list(buckets.keys())
        rng.shuffle(bucket_names)
        chosen: list[ReactionRecord] = []
        ptr = 0
        while len(chosen) < k:
            bname = bucket_names[ptr % len(bucket_names)]
            cand_idxs = buckets[bname]
            chosen.append(pool[int(cand_idxs[int(rng.integers(0, len(cand_idxs)))])])
            ptr += 1
        return chosen

    def train_single_ended_rlvr(
        self,
        rl_pool: list[ReactionRecord],
        verifier: MatrixFreeSaddleVerifier,
        *,
        anchor_records: list[ReactionRecord] | None = None,
        checkpoint_path: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        elite_buffer_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run single-ended zero-label Flow-GRPO / DiffusionNFT / BE-GAD / Event-RL across arms A–H."""
        cfg = self.cfg
        if self.model.config.mode != "single_ended":
            raise ValueError("train_single_ended_rlvr requires a mode='single_ended' model")
        if cfg.arm_name is not None and normalize_arm_name(cfg.arm_name) == "A":
            validate_arm_invariants(cfg, self.model.config, offline_mode=True)
            empty_counts = {k: 0 for k in ALL_STATUS_KEYS}
            ckpt_sha: str | None = None
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path,
                    self.model,
                    metadata={
                        "stage": "single_ended_rlvr",
                        "arm_name": "A",
                        "stop_reason": "frozen_baseline_zero_calls",
                        "iterations_completed": 0,
                        "total_oracle_calls": 0,
                        "train_config": cfg.to_dict(),
                    },
                )
                ckpt_sha = file_sha256(checkpoint_path)
            return {
                "arm_name": "A",
                "stop_reason": "frozen_baseline_zero_calls",
                "iterations_completed": 0,
                "total_oracle_calls": 0,
                "wall_sec": 0.0,
                "elite_archive_size": 0,
                "elite_buffer_size": 0,
                "elite_unique_rxns": 0,
                "elite_channel_entropy": 0.0,
                "elite_rejected_counts": {},
                "all_fail_non_one_r_pos_adv_frac": 0.0,
                "max_all_fail_non_one_r_pos_adv_frac": 0.0,
                "n_mixed_non_one_r_pos_adv": 0,
                "n_stationary_one_r": 0,
                "elite_buffer_stationary_count": 0,
                "n_all_fail_groups": 0,
                "n_total_groups": 0,
                "total_gad_budget_exhausted": 0,
                "milestone_checkpoints": [],
                "checkpoint_sha256": ckpt_sha,
                "elite_buffer_sha256": None,
                "cumulative_status_counts": empty_counts,
                "gad_status_counts": dict(empty_counts),
                "history": [],
            }
        if cfg.offline_only:
            raise ValueError("offline_only=True arm must use train_offline_distill() (0 online oracle calls).")
        validate_arm_invariants(cfg, self.model.config, offline_mode=False)
        if not rl_pool:
            raise ValueError("rl_pool must be non-empty")

        anchor_weight = cfg.resolved_anchor_loss_weight

        # Hard zero-leakage firewall: physically strip all target/product fields & leaked metadata keys on entry!
        pool = [_strip_record_for_single_ended(r) for r in rl_pool]
        for rec in pool:
            rec.ensure_reactant_metadata()

        t_start = time.monotonic()
        cumulative_status_counts: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
        gad_status_counts: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
        history: list[dict[str, Any]] = []
        saved_milestones: set[int] = set()
        milestone_records: list[dict[str, Any]] = []
        total_all_fail_non_one_r = 0
        total_all_fail_pos_adv = 0
        total_all_fail_groups = 0
        total_groups = 0
        total_gad_budget_exhausted = 0
        total_mixed_pos_adv = 0
        total_stationary_one_r = 0
        max_iter_af_pos_frac = 0.0
        stat_rms_tol = float(cfg.elite_max_grad_rms_eh_bohr) if cfg.elite_max_grad_rms_eh_bohr is not None else 2.5e-3
        stat_max_tol = float(cfg.elite_max_grad_max_eh_bohr) if cfg.elite_max_grad_max_eh_bohr is not None else 5.0e-3
        max_s2_tol = float(cfg.elite_max_spin_contamination) if cfg.elite_max_spin_contamination is not None else 0.25

        def _is_valid_one_r_for_mode(vr: VerificationResult) -> bool:
            if cfg.reward_mode == "v4_smooth":
                return is_valid_v4_one_r_result(
                    vr,
                    min_barrier_kcal=float(cfg.min_barrier_v4_kcal),
                    max_spin_contamination=max_s2_tol,
                )
            return bool(is_verified_one_r_result(vr) and vr.channel_key is not None)

        def _is_stationary_one_r(vr: VerificationResult) -> bool:
            base_ok = _is_valid_one_r_for_mode(vr) if cfg.reward_mode == "v4_smooth" else is_verified_one_r_result(vr)
            return bool(
                base_ok
                and math.isfinite(float(vr.grad_rms_eh_bohr))
                and float(vr.grad_rms_eh_bohr) <= stat_rms_tol
                and math.isfinite(float(vr.grad_max_eh_bohr))
                and float(vr.grad_max_eh_bohr) <= stat_max_tol
            )

        # Always recompute reactant single-point energies with the active verifier.oracle
        # (never reuse a pre-cached energy from a different PES, e.g. tblite vs AIMNet2!)
        remaining_init = max(0, int(cfg.max_oracle_calls) - self.total_oracle_calls)
        if cfg.strict_hard_budget and remaining_init == 0:
            stop_reason = "budget_exhausted_oracle_calls"
        else:
            n_eval_r = len(pool) if not cfg.strict_hard_budget else min(len(pool), remaining_init)
            if n_eval_r > 0:
                e_mols = [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in pool[:n_eval_r]]
                e_res = verifier.oracle.evaluate_batch(e_mols, want_forces=False)
                self.total_oracle_calls += len(e_mols)
                for rec, ok, e_eh in zip(pool[:n_eval_r], e_res.converged, e_res.energies_eh, strict=True):
                    rec.r_energy_eh = float(e_eh) if (bool(ok) and np.isfinite(e_eh)) else None
            stop_reason = "completed"

        buckets = _build_scale_buckets(pool, adaptive=bool(cfg.adaptive_scale_bucket))

        is_factorized_event = bool(cfg.factorized_event and cfg.pg_space == "event")
        is_nft = bool(cfg.enable_policy_grad and cfg.pg_space == "nft")
        eff_ns_b = float(cfg.sde_noise_scale_b) if cfg.sde_noise_scale_b > 0.0 else float(self.model.config.sde_noise_scale_b)
        if cfg.pg_space == "coord":
            eff_ns_b = 0.0

        ref_model: ConservedSaddleFlow | None = None
        if cfg.enable_policy_grad:
            ref_model = copy.deepcopy(self.model).to(self.device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

        old_model: ConservedSaddleFlow | None = None
        if is_nft:
            old_model = copy.deepcopy(self.model).to(self.device)
            old_model.eval()
            for p in old_model.parameters():
                p.requires_grad_(False)

        optimizer: torch.optim.AdamW | None = None
        event_optimizer: torch.optim.AdamW | None = None
        geom_optimizer: torch.optim.AdamW | None = None
        if is_factorized_event:
            ev_params = self.model.event_policy_parameters()
            gm_params = self.model.geometry_parameters()
            event_optimizer = torch.optim.AdamW(ev_params, lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay) if ev_params else None
            geom_optimizer = torch.optim.AdamW(gm_params, lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay) if gm_params else None
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay
            )

        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)

        executor: ProcessPoolExecutor | None = None
        if cfg.n_verify_workers > 1 and cfg.oracle_worker_name:
            v_kwargs = build_verifier_worker_kwargs(verifier)
            ctx = mp.get_context("spawn")
            executor = ProcessPoolExecutor(
                max_workers=cfg.n_verify_workers,
                mp_context=ctx,
                initializer=spawn_worker_init,
                initargs=(
                    "rxnrlvr.rlvr.eval:_init_verify_worker",
                    (cfg.oracle_worker_name, dict(cfg.oracle_worker_kwargs), v_kwargs),
                    "1",
                ),
            )

        observed_max_verify = 0
        observed_max_gad = 0
        budget_hit = stop_reason == "budget_exhausted_oracle_calls"

        def _verify_reserve_for(n_atoms: int, *, need_r_sp: bool = True) -> int:
            if cfg.verify_call_reserve is not None:
                base = max(1, int(cfg.verify_call_reserve))
            else:
                base = estimate_verify_call_reserve(verifier, n_atoms, need_r_sp=need_r_sp)
            return max(base, observed_max_verify)

        def _gad_reserve_for(n_atoms: int, gad_steps_item: int, *, need_r_sp: bool = True) -> int:
            if cfg.gad_call_reserve is not None:
                base = max(1, int(cfg.gad_call_reserve))
            else:
                base = estimate_gad_call_reserve(
                    verifier, n_atoms, gad_steps_item, need_r_sp=need_r_sp
                )
                if cfg.verify_call_reserve is not None:
                    base = max(
                        base,
                        3 * max(int(gad_steps_item), 0) + max(1, int(cfg.verify_call_reserve)),
                    )
            return max(base, observed_max_gad)

        def _dispatch_verify(payloads: list[tuple[Any, ...]]) -> list[VerificationResult]:
            nonlocal observed_max_verify, budget_hit
            if not payloads:
                return []
            if executor is not None:
                if cfg.strict_hard_budget:
                    rem = max(0, int(cfg.max_oracle_calls) - self.total_oracle_calls)
                    n_allow = 0
                    reserved = 0
                    for p in payloads:
                        res_i = _verify_reserve_for(len(p[0]), need_r_sp=(p[7] is None))
                        if reserved + res_i > rem:
                            break
                        reserved += res_i
                        n_allow += 1
                    if n_allow == 0:
                        budget_hit = True
                        return [_make_budget_exhausted_result(n_oracle_evals=0) for _ in payloads]
                    outs = list(executor.map(_worker_verify_single, payloads[:n_allow]))
                    if n_allow < len(payloads):
                        budget_hit = True
                        outs.extend(_make_budget_exhausted_result(n_oracle_evals=0) for _ in range(len(payloads) - n_allow))
                else:
                    outs = list(executor.map(_worker_verify_single, payloads))
                for vr in outs:
                    if vr.status == "budget_exhausted":
                        budget_hit = True
                    self.total_oracle_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                return outs

            outs_seq: list[VerificationResult] = []
            for p in payloads:
                if cfg.strict_hard_budget:
                    res_i = _verify_reserve_for(len(p[0]), need_r_sp=(p[7] is None))
                    if self.total_oracle_calls + res_i > int(cfg.max_oracle_calls):
                        budget_hit = True
                        outs_seq.append(_make_budget_exhausted_result(n_oracle_evals=0))
                        continue
                seed_mw = p[8] if len(p) > 8 else None
                calls_before = int(getattr(getattr(verifier, "oracle", None), "total_calls", 0))
                try:
                    vr = _run_verify_single_with_seed(
                        verifier,
                        MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                        MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                        b_r=p[5],
                        b_pred=p[6],
                        e_r_eh=p[7],
                        seed_mode_mw=seed_mw,
                    )
                except OracleBudgetExceededError:
                    budget_hit = True
                    calls_after = int(getattr(getattr(verifier, "oracle", None), "total_calls", calls_before))
                    vr = _make_budget_exhausted_result(n_oracle_evals=max(0, calls_after - calls_before))
                if vr.status == "budget_exhausted":
                    budget_hit = True
                self.total_oracle_calls += int(vr.n_oracle_evals)
                if vr.n_oracle_evals > 0:
                    observed_max_verify = max(observed_max_verify, int(vr.n_oracle_evals))
                outs_seq.append(vr)
            return outs_seq

        def _dispatch_gad(payloads: list[tuple[Any, ...]]) -> list[tuple[np.ndarray, VerificationResult]]:
            nonlocal observed_max_gad, budget_hit
            if not payloads:
                return []
            if executor is not None:
                if cfg.strict_hard_budget:
                    rem = max(0, int(cfg.max_oracle_calls) - self.total_oracle_calls)
                    n_allow = 0
                    reserved = 0
                    for p in payloads:
                        res_i = _gad_reserve_for(len(p[0]), int(p[8]), need_r_sp=(p[7] is None))
                        if reserved + res_i > rem:
                            break
                        reserved += res_i
                        n_allow += 1
                    if n_allow == 0:
                        budget_hit = True
                        return [(p[1], _make_budget_exhausted_result(n_oracle_evals=0)) for p in payloads]
                    outs = list(executor.map(_worker_gad_single, payloads[:n_allow]))
                    if n_allow < len(payloads):
                        budget_hit = True
                        outs.extend(
                            (p[1], _make_budget_exhausted_result(n_oracle_evals=0)) for p in payloads[n_allow:]
                        )
                else:
                    outs = list(executor.map(_worker_gad_single, payloads))
                for _xr, vr in outs:
                    if vr.status == "budget_exhausted":
                        budget_hit = True
                    self.total_oracle_calls += int(vr.n_oracle_evals)
                    if vr.n_oracle_evals > 0:
                        observed_max_gad = max(observed_max_gad, int(vr.n_oracle_evals))
                return outs

            outs_seq: list[tuple[np.ndarray, VerificationResult]] = []
            for p in payloads:
                if cfg.strict_hard_budget:
                    res_i = _gad_reserve_for(len(p[0]), int(p[8]), need_r_sp=(p[7] is None))
                    if self.total_oracle_calls + res_i > int(cfg.max_oracle_calls):
                        budget_hit = True
                        outs_seq.append((p[1], _make_budget_exhausted_result(n_oracle_evals=0)))
                        continue
                seed_mw = p[9] if len(p) > 9 else None
                calls_before = int(getattr(getattr(verifier, "oracle", None), "total_calls", 0))
                try:
                    r_mol, vr = _run_gad_single_with_seed(
                        verifier,
                        MoleculeInput(p[0], p[1], charge=p[3], uhf=p[4]),
                        MoleculeInput(p[0], p[2], charge=p[3], uhf=p[4]),
                        b_r=p[5],
                        b_pred=p[6],
                        gad_steps=p[8],
                        e_r_eh=p[7],
                        seed_mode_mw=seed_mw,
                    )
                    x_ref = r_mol.coords_ang
                except OracleBudgetExceededError:
                    budget_hit = True
                    calls_after = int(getattr(getattr(verifier, "oracle", None), "total_calls", calls_before))
                    x_ref = np.asarray(p[1], dtype=np.float64)
                    vr = _make_budget_exhausted_result(n_oracle_evals=max(0, calls_after - calls_before))
                if vr.status == "budget_exhausted":
                    budget_hit = True
                self.total_oracle_calls += int(vr.n_oracle_evals)
                if vr.n_oracle_evals > 0:
                    observed_max_gad = max(observed_max_gad, int(vr.n_oracle_evals))
                outs_seq.append((x_ref, vr))
            return outs_seq

        def _backward_elite_and_anchor(
            *,
            include_elite: bool = True,
            include_anchor: bool = True,
            include_cond_delta_b: bool = False,
        ) -> tuple[bool, float, float, float]:
            did_backward = False
            e_loss_val = 0.0
            m_loss_val = 0.0
            a_loss_val = 0.0
            eff_mode_w = cfg.mode_loss_weight if cfg.enable_mode_distillation else 0.0
            if (
                include_elite
                and cfg.enable_elite_distillation
                and cfg.elite_loss_weight > 0.0
                and len(self.elite_buffer) > 0
            ):
                sampled_entries = self.elite_buffer.sample(
                    cfg.elite_batch_size,
                    rng,
                    barrier_temp_kcal=cfg.elite_barrier_temp_kcal,
                    channel_balanced=cfg.elite_channel_balanced,
                    per_reactant_boltzmann=cfg.per_reactant_boltzmann,
                    replace=False,
                )
                if sampled_entries:
                    e_batch = self._collate_elite_entries(
                        sampled_entries,
                        include_mode=cfg.enable_mode_distillation,
                        include_cond_delta_b=include_cond_delta_b,
                    )
                    if cfg.zero_spin_cond:
                        e_batch = e_batch.zero_spin_cond()
                    e_out = self.model.cfm_loss(
                        e_batch,
                        generator=gen,
                        mode_loss_weight=eff_mode_w,
                        mode_time_weight_power=cfg.mode_time_weight_power,
                    )
                    e_loss = cfg.elite_loss_weight * e_out["total"]
                    e_loss.backward()
                    did_backward = True
                    e_loss_val = float(e_loss.item())
                    m_loss_val = float(e_out["mode"].item())
            if include_anchor and anchor_weight > 0.0 and anchor_records:
                a_idxs = rng.integers(
                    0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                )
                a_batch = collate_records(
                    [anchor_records[int(i)] for i in a_idxs],
                    device=self.device,
                    mode="single_ended",
                    include_targets=True,
                )
                if cfg.zero_spin_cond:
                    a_batch = a_batch.zero_spin_cond()
                a_out = self.model.cfm_loss(a_batch, generator=gen, mode_loss_weight=0.0)
                a_loss = anchor_weight * a_out["total"]
                a_loss.backward()
                did_backward = True
                a_loss_val = float(a_loss.item())
            return did_backward, e_loss_val, m_loss_val, a_loss_val

        def _run_distill_and_anchor_step(
            opt: torch.optim.AdamW | None,
            params: list[nn.Parameter],
            *,
            include_elite: bool = True,
            include_anchor: bool = True,
            include_cond_delta_b: bool | None = None,
        ) -> tuple[float, float, float]:
            if opt is None or not params:
                return 0.0, 0.0, 0.0
            has_elite = (
                include_elite
                and cfg.enable_elite_distillation
                and cfg.elite_loss_weight > 0.0
                and len(self.elite_buffer) > 0
            )
            has_anchor = include_anchor and anchor_weight > 0.0 and bool(anchor_records)
            if not (has_elite or has_anchor):
                return 0.0, 0.0, 0.0
            opt.zero_grad(set_to_none=True)
            did_backward, e_loss_val, m_loss_val, a_loss_val = _backward_elite_and_anchor(
                include_elite=has_elite,
                include_anchor=has_anchor,
                include_cond_delta_b=(
                    cfg.factorized_event if include_cond_delta_b is None else bool(include_cond_delta_b)
                ),
            )
            if did_backward:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
            return e_loss_val, m_loss_val, a_loss_val

        try:
            for it in range(1, cfg.rl_iterations + 1):
                elapsed = time.monotonic() - t_start
                if budget_hit or self.total_oracle_calls >= int(cfg.max_oracle_calls):
                    stop_reason = "budget_exhausted_oracle_calls"
                    break
                if elapsed >= cfg.max_wall_sec:
                    stop_reason = "budget_exhausted_wall_time"
                    break

                rxn_batch = self._sample_reactant_batch(pool, buckets, cfg.rxns_per_iter, rng)
                base_batch = collate_records(
                    rxn_batch, device=self.device, mode="single_ended", include_targets=False
                )
                rep_batch = base_batch.repeat_interleave(cfg.group_size)
                model_rep_batch = rep_batch.zero_spin_cond() if cfg.zero_spin_cond else rep_batch
                n_total_cand = len(rxn_batch) * cfg.group_size
                advantages = np.zeros(n_total_cand, dtype=np.float64)
                shaped_rewards = np.zeros(n_total_cand, dtype=np.float64)
                iter_status: dict[str, int] = {k: 0 for k in ALL_STATUS_KEYS}
                raw_unique_chans: list[int] = []
                iter_af_non_one_r = 0
                iter_af_pos_adv = 0
                iter_af_groups = 0
                iter_mixed_pos_adv = 0
                iter_stationary_one_r = 0
                gad_hits = 0
                gad_budget_exhausted_count = 0
                ppo_loss_val = 0.0
                kl_val = 0.0
                elite_loss_val = 0.0
                mode_loss_val = 0.0
                anchor_loss_val = 0.0
                event_entropy_val = 0.0
                mean_search_cost = 0.0
                nft_metrics: dict[str, float] = {}
                raw_results: list[VerificationResult] = []

                if is_factorized_event:
                    # --- Arm F: Factorized event-level ΔB GRPO + conditional (X‡, [v-]) distillation ---
                    assert ref_model is not None
                    self.model.eval()
                    ev_rollout: EventPolicyRollout = self.model.sample_event_policy(model_rep_batch, generator=gen)
                    event_entropy_val = float(ev_rollout.entropy.mean().item())
                    x_gen, b_gen, u_gen = self.model.sample_ode_with_mode(
                        model_rep_batch,
                        n_steps=cfg.sde_steps,
                        deterministic_prior=False,
                        cond_delta_b=ev_rollout.delta_b,
                        generator=gen,
                    )
                    cand_xs, cand_bs = extract_coords_and_be(x_gen, b_gen, rep_batch.mask)
                    cand_us = self._extract_canonical_modes(u_gen, x_gen, rep_batch)

                    f_payloads: list[tuple[Any, ...]] = []
                    for idx_c in range(n_total_cand):
                        rec = rxn_batch[idx_c // cfg.group_size]
                        seed_mw = cand_us[idx_c] if cfg.gad_seed_with_predicted_mode else None
                        f_payloads.append(
                            (
                                rec.atomic_numbers,
                                cand_xs[idx_c],
                                rec.r_coords_ang,
                                rec.charge,
                                rec.uhf,
                                rec.b_r,
                                cand_bs[idx_c],
                                rec.r_energy_eh,
                                cfg.gad_steps,
                                seed_mw,
                            )
                        )
                    f_outs = _dispatch_gad(f_payloads)
                    raw_results = [vr for _xr, vr in f_outs]
                    search_costs = [int(vr.n_oracle_evals) for vr in raw_results]
                    mean_search_cost = float(np.mean(search_costs)) if search_costs else 0.0

                    known_snapshot = {
                        rec.reaction_id: set(self.known_channels_by_rxn.get(rec.reaction_id, set()))
                        for rec in rxn_batch
                    }
                    for r_i, rec in enumerate(rxn_batch):
                        s0 = r_i * cfg.group_size
                        s1 = s0 + cfg.group_size
                        grp_vr = raw_results[s0:s1]
                        grp_costs = search_costs[s0:s1]
                        known = known_snapshot[rec.reaction_id]
                        sh = compute_event_level_group_rewards(
                            grp_vr,
                            grp_costs,
                            known_channel_keys=known,
                            enable_diversity=cfg.enable_diversity,
                            w_barrier=cfg.event_reward_w_barrier,
                            barrier_temp_kcal=cfg.event_reward_barrier_temp_kcal,
                            w_cost=cfg.event_reward_w_cost,
                            cost_scale_evals=cfg.event_reward_cost_scale_evals,
                            w_novelty=cfg.event_reward_w_novelty,
                            duplicate_decay_base=cfg.event_reward_duplicate_decay_base,
                        )
                        is_val = [is_valid_event_result(v) for v in grp_vr]
                        active_g = [v.status != "budget_exhausted" for v in grp_vr]
                        adv_g, st_g = compute_masked_group_advantages(
                            sh,
                            is_val,
                            active_mask=active_g,
                            clamp_mixed_non_one_r_nonpos=cfg.clamp_mixed_non_one_r_nonpos,
                        )
                        shaped_rewards[s0:s1] = sh
                        advantages[s0:s1] = adv_g
                        iter_af_non_one_r += int(st_g["n_all_fail_non_one_r"])
                        iter_af_pos_adv += int(st_g["n_all_fail_non_one_r_pos_adv"])
                        iter_af_groups += int(st_g["is_all_fail"])
                        iter_mixed_pos_adv += int(st_g["n_mixed_non_one_r_pos_adv"])
                        total_groups += 1

                        chans_this: set[str] = set()
                        for g_j, vr in enumerate(grp_vr):
                            iter_status[vr.status] = iter_status.get(vr.status, 0) + 1
                            cumulative_status_counts[vr.status] = cumulative_status_counts.get(vr.status, 0) + 1
                            if _is_stationary_one_r(vr):
                                iter_stationary_one_r += 1
                            valid_ev = (
                                _is_valid_one_r_for_mode(vr)
                                if cfg.reward_mode == "v4_smooth"
                                else is_valid_event_result(vr)
                            )
                            if valid_ev and vr.channel_key is not None:
                                chans_this.add(vr.channel_key)
                                self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(vr.channel_key)
                                gad_hits += 1
                                if cfg.enable_elite_admission:
                                    x_ref = f_outs[s0 + g_j][0]
                                    self._register_elite(
                                        rec,
                                        x_ref,
                                        vr,
                                        source="gad",
                                        search_cost_evals=vr.n_oracle_evals,
                                        discovered_at_oracle_calls=self.total_oracle_calls,
                                    )
                        raw_unique_chans.append(len(chans_this))

                    # Update π_φ(ΔB | R) via event-level GRPO (ZERO gradient into geom_head/mode_head!)
                    any_active = any(vr.status != "budget_exhausted" for vr in raw_results)
                    if event_optimizer is not None and any_active:
                        adv_t = torch.as_tensor(advantages, dtype=rep_batch.r_pos.dtype, device=self.device)
                        active_t = torch.as_tensor(
                            [vr.status != "budget_exhausted" for vr in raw_results],
                            dtype=rep_batch.r_pos.dtype,
                            device=self.device,
                        )
                        active_denom = active_t.sum().clamp_min(1.0)
                        old_lp = ev_rollout.log_prob.detach()
                        with torch.no_grad():
                            ref_eval = ref_model.evaluate_event_policy(ev_rollout, model_rep_batch)
                        self.model.train()
                        ev_params = self.model.event_policy_parameters()
                        for _ep in range(cfg.ppo_epochs):
                            event_optimizer.zero_grad(set_to_none=True)
                            new_eval = self.model.evaluate_event_policy(ev_rollout, model_rep_batch)
                            log_ratio = (new_eval["log_prob"] - old_lp).clamp(-10.0, 10.0)
                            ratio = torch.exp(log_ratio)
                            unclipped = ratio * adv_t
                            clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                            pg_loss = -(torch.minimum(unclipped, clipped) * active_t).sum() / active_denom
                            kl_ev = (self.model.event_policy_kl(new_eval, ref_eval) * active_t).sum() / active_denom
                            ev_loss = pg_loss + cfg.event_kl_beta * kl_ev
                            ev_loss.backward()
                            torch.nn.utils.clip_grad_norm_(ev_params, cfg.grad_clip)
                            event_optimizer.step()
                            ppo_loss_val = float(pg_loss.item())
                            kl_val = float(kl_ev.item())

                    # Update p_θ(X‡, [v-] | R, ΔB) purely via elite distillation (ZERO coord PG!)
                    self.model.train()
                    gm_params = self.model.geometry_parameters()
                    for _ds in range(max(1, int(cfg.distill_steps_per_iter))):
                        elite_loss_val, mode_loss_val, anchor_loss_val = _run_distill_and_anchor_step(
                            geom_optimizer, gm_params
                        )
                else:
                    # --- Arms B, C, D0, D1, E, B_v4, D1_v4, G_NFT, H_NFT_D1 (and legacy v2) ---
                    # 1. Raw unrefined rollout (ODE from lagged old_model for NFT; SDE for Flow-GRPO/distill)
                    traj: SDERollout | None = None
                    x1_raw_t: Tensor | None = None
                    b1_raw_t: Tensor | None = None
                    if is_nft:
                        assert old_model is not None
                        old_model.eval()
                        x_gen_nft, b_gen_nft, u_gen_nft = old_model.sample_ode_with_mode(
                            model_rep_batch,
                            n_steps=int(cfg.nft_n_ode_steps),
                            deterministic_prior=False,
                            generator=gen,
                        )
                        x1_raw_t = x_gen_nft.detach()
                        b1_raw_t = b_gen_nft.detach()
                        cand_xs, cand_bs = extract_coords_and_be(x1_raw_t, b1_raw_t, rep_batch.mask)
                        cand_us = self._extract_canonical_modes(u_gen_nft, x1_raw_t, rep_batch)
                    else:
                        self.model.eval()
                        traj = self.model.sample_sde(
                            model_rep_batch,
                            n_steps=cfg.sde_steps,
                            noise_scale=cfg.noise_scale,
                            noise_scale_b=eff_ns_b,
                            generator=gen,
                        )
                        cand_xs, cand_bs = extract_coords_and_be(
                            traj.final_coords, traj.final_be, rep_batch.mask
                        )
                        cand_us = self._extract_canonical_modes(traj.final_mode, traj.final_coords, rep_batch)

                    # 2. Verify raw rollouts (single-ended, product-free, budget-gated)
                    verify_payloads: list[tuple[Any, ...]] = []
                    for idx_c in range(n_total_cand):
                        rec = rxn_batch[idx_c // cfg.group_size]
                        seed_mw = cand_us[idx_c] if cfg.gad_seed_with_predicted_mode else None
                        verify_payloads.append(
                            (
                                rec.atomic_numbers,
                                cand_xs[idx_c],
                                rec.r_coords_ang,
                                rec.charge,
                                rec.uhf,
                                rec.b_r,
                                cand_bs[idx_c],
                                rec.r_energy_eh,
                                seed_mw,
                            )
                        )
                    raw_results = _dispatch_verify(verify_payloads)

                    # 3. Group-relative advantages STRICTLY from raw unrefined rollouts
                    known_snapshot = {
                        rec.reaction_id: set(self.known_channels_by_rxn.get(rec.reaction_id, set()))
                        for rec in rxn_batch
                    }
                    for r_i, rec in enumerate(rxn_batch):
                        s0 = r_i * cfg.group_size
                        s1 = s0 + cfg.group_size
                        grp = raw_results[s0:s1]
                        known = known_snapshot[rec.reaction_id]
                        adv_g, sh, st_g = compute_grpo_group_advantages(
                            grp,
                            known_channel_keys=known,
                            reward_cfg=verifier.cfg,
                            enable_diversity=cfg.enable_diversity,
                            clip_value=1.0 if is_nft else 3.0,
                            clamp_mixed_non_one_r_nonpos=cfg.clamp_mixed_non_one_r_nonpos,
                            adv_eps=float(cfg.nft_adv_eps) if is_nft else 1.0e-8,
                            std_tol=1.0e-8 if is_nft else 1.0e-6,
                            reward_mode=cfg.reward_mode,
                            min_barrier_kcal=float(cfg.min_barrier_v4_kcal),
                            stationary_grad_rms_tol=stat_rms_tol,
                            max_spin_contamination=max_s2_tol,
                        )
                        shaped_rewards[s0:s1] = sh
                        advantages[s0:s1] = adv_g
                        iter_af_non_one_r += int(st_g["n_all_fail_non_one_r"])
                        iter_af_pos_adv += int(st_g["n_all_fail_non_one_r_pos_adv"])
                        iter_af_groups += int(st_g["is_all_fail"])
                        iter_mixed_pos_adv += int(st_g["n_mixed_non_one_r_pos_adv"])
                        total_groups += 1

                        chans_this_rxn: set[str] = set()
                        for g_j, vr in enumerate(grp):
                            iter_status[vr.status] = iter_status.get(vr.status, 0) + 1
                            cumulative_status_counts[vr.status] = cumulative_status_counts.get(vr.status, 0) + 1
                            if _is_stationary_one_r(vr):
                                iter_stationary_one_r += 1
                            if _is_valid_one_r_for_mode(vr) and vr.channel_key is not None:
                                chans_this_rxn.add(vr.channel_key)
                                self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(vr.channel_key)
                                if cfg.enable_elite_admission and cfg.elite_source in ("raw", "both"):
                                    self._register_elite(
                                        rec,
                                        cand_xs[s0 + g_j],
                                        vr,
                                        source="raw",
                                        search_cost_evals=vr.n_oracle_evals,
                                        discovered_at_oracle_calls=self.total_oracle_calls,
                                    )
                        raw_unique_chans.append(len(chans_this_rxn))

                    # 4. Decoupled async BE-GAD branch -> multi-channel elite buffer ONLY (never modifies raw advantages!)
                    if cfg.enable_gad_self_play and (not budget_hit) and self.total_oracle_calls < int(cfg.max_oracle_calls):
                        gad_payloads: list[tuple[Any, ...]] = []
                        gad_recs: list[ReactionRecord] = []
                        gad_raw_evals: list[int] = []
                        eff_gad_top_k = (
                            int(cfg.gad_top_k_per_group)
                            if int(cfg.gad_top_k_per_group) > 0
                            else int(cfg.gad_top_k_per_rxn)
                        )
                        use_shaped_gad_rank = (cfg.reward_mode == "v4_smooth") or (int(cfg.gad_top_k_per_group) > 0)
                        for r_i, rec in enumerate(rxn_batch):
                            s0 = r_i * cfg.group_size
                            s1 = s0 + cfg.group_size
                            if use_shaped_gad_rank:
                                order = sorted(
                                    range(s0, s1),
                                    key=lambda idx_c: (
                                        -(
                                            float(shaped_rewards[idx_c])
                                            if math.isfinite(float(shaped_rewards[idx_c]))
                                            else float("-inf")
                                        ),
                                        (
                                            float(raw_results[idx_c].grad_rms_eh_bohr)
                                            if math.isfinite(float(raw_results[idx_c].grad_rms_eh_bohr))
                                            else float("inf")
                                        ),
                                    ),
                                )
                            else:
                                order = sorted(
                                    range(s0, s1),
                                    key=lambda idx_c: -(
                                        float(raw_results[idx_c].reward)
                                        if math.isfinite(float(raw_results[idx_c].reward))
                                        else float("-inf")
                                    ),
                                )
                            picked = 0
                            for idx_c in order:
                                if picked >= eff_gad_top_k:
                                    break
                                if raw_results[idx_c].status in ("clash", "budget_exhausted"):
                                    continue
                                x_seed = cand_xs[idx_c]
                                seed_mw = cand_us[idx_c] if cfg.gad_seed_with_predicted_mode else None
                                if (
                                    cfg.cold_start_be_kick_ang > 0.0
                                    and raw_unique_chans[r_i] == 0
                                    and picked == eff_gad_top_k - 1
                                    and rec.b_r is not None
                                ):
                                    seed_dir = be_change_reaction_seed(
                                        rec.r_coords_ang, cand_bs[idx_c] - rec.b_r
                                    )
                                    if seed_dir is not None:
                                        x_seed = rec.r_coords_ang + cfg.cold_start_be_kick_ang * seed_dir
                                        seed_mw = None
                                gad_payloads.append(
                                    (
                                        rec.atomic_numbers,
                                        x_seed,
                                        rec.r_coords_ang,
                                        rec.charge,
                                        rec.uhf,
                                        rec.b_r,
                                        cand_bs[idx_c],
                                        rec.r_energy_eh,
                                        cfg.gad_steps,
                                        seed_mw,
                                    )
                                )
                                gad_recs.append(rec)
                                gad_raw_evals.append(int(raw_results[idx_c].n_oracle_evals))
                                picked += 1

                        if gad_payloads:
                            gad_outs = _dispatch_gad(gad_payloads)
                            gad_costs: list[int] = []
                            for rec_g, raw_ev, (x_ref, vr_g) in zip(gad_recs, gad_raw_evals, gad_outs, strict=True):
                                gad_status_counts[vr_g.status] = gad_status_counts.get(vr_g.status, 0) + 1
                                if vr_g.status == "budget_exhausted":
                                    gad_budget_exhausted_count += 1
                                    total_gad_budget_exhausted += 1
                                    continue
                                tot_cost = raw_ev + int(vr_g.n_oracle_evals)
                                gad_costs.append(tot_cost)
                                if _is_valid_one_r_for_mode(vr_g) and vr_g.channel_key is not None:
                                    gad_hits += 1
                                    if _is_stationary_one_r(vr_g):
                                        iter_stationary_one_r += 1
                                    self.known_channels_by_rxn.setdefault(rec_g.reaction_id, set()).add(vr_g.channel_key)
                                    if cfg.enable_elite_admission and cfg.elite_source in ("search", "both"):
                                        self._register_elite(
                                            rec_g,
                                            x_ref,
                                            vr_g,
                                            source="gad",
                                            search_cost_evals=tot_cost,
                                            discovered_at_oracle_calls=self.total_oracle_calls,
                                        )
                            if gad_costs:
                                mean_search_cost = float(np.mean(gad_costs))

                    # 5. Optimization: DiffusionNFT or Flow-GRPO + elite distillation + anchor replay
                    assert optimizer is not None
                    all_params = list(self.model.parameters())
                    self.model.train()
                    any_active = any(vr.status != "budget_exhausted" for vr in raw_results)
                    did_pg_anchor = False
                    if is_nft:
                        if (
                            ref_model is not None
                            and old_model is not None
                            and x1_raw_t is not None
                            and b1_raw_t is not None
                            and any_active
                        ):
                            adv_t = torch.as_tensor(advantages, dtype=rep_batch.r_pos.dtype, device=self.device)
                            active_bool_t = torch.as_tensor(
                                [vr.status != "budget_exhausted" for vr in raw_results],
                                dtype=torch.bool,
                                device=self.device,
                            )
                            old_model.eval()
                            ref_model.eval()
                            for _epoch in range(max(1, int(cfg.nft_epochs))):
                                optimizer.zero_grad(set_to_none=True)
                                nft_out = self.model.diffusion_nft_loss(
                                    model_rep_batch,
                                    x1_raw_t,
                                    b1_raw_t,
                                    adv_t,
                                    old_model,
                                    ref_model=ref_model,
                                    beta=float(cfg.nft_beta),
                                    reg_weight=float(cfg.nft_reg_weight),
                                    event_loss_weight=float(cfg.nft_event_loss_weight),
                                    mode_loss_weight=0.0,
                                    use_smoothing=bool(cfg.nft_use_smoothing),
                                    use_time_weight=bool(cfg.nft_time_weighting),
                                    time_sampling=str(cfg.nft_time_sampling),
                                    t_min=float(cfg.nft_t_min),
                                    t_max=float(cfg.nft_t_max),
                                    active_mask=active_bool_t,
                                    generator=gen,
                                )
                                nft_out["loss"].backward()
                                nft_metrics = {
                                    "nft_loss": float(nft_out["loss"].item()),
                                    "nft_x": float(nft_out["nft_x"].item()),
                                    "nft_b": float(nft_out["nft_b"].item()),
                                    "nft_reg": float(nft_out["reg"].item()),
                                    "nft_mean_q": float(nft_out["mean_q"].item()),
                                    "nft_frac_zero_adv": float(nft_out["frac_zero_adv"].item()),
                                    "nft_delta_old_rms": float(nft_out["delta_old_rms"].item()),
                                }
                                ppo_loss_val = nft_metrics["nft_loss"]
                                kl_val = nft_metrics["nft_reg"]

                                _did_a, _el, _ml, a_val = _backward_elite_and_anchor(
                                    include_elite=False,
                                    include_anchor=True,
                                    include_cond_delta_b=False,
                                )
                                if _did_a:
                                    anchor_loss_val = a_val
                                    did_pg_anchor = True

                                torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
                                optimizer.step()

                            # Keep old_model strictly frozen across inner epochs; EMA-update once at iter end.
                            if it % max(1, int(cfg.nft_update_old_every)) == 0:
                                rho = float(cfg.nft_ema_decay)
                                with torch.no_grad():
                                    for p_old, p in zip(old_model.parameters(), self.model.parameters(), strict=True):
                                        if p.is_floating_point():
                                            p_old.mul_(rho).add_(p.detach(), alpha=1.0 - rho)
                                        else:
                                            p_old.copy_(p.detach())
                                    for b_old, b in zip(old_model.buffers(), self.model.buffers(), strict=True):
                                        if b.is_floating_point():
                                            b_old.mul_(rho).add_(b.detach(), alpha=1.0 - rho)
                                        else:
                                            b_old.copy_(b.detach())
                        if cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0 and len(self.elite_buffer) > 0:
                            for _ds in range(max(1, int(cfg.distill_steps_per_iter))):
                                el_v, ml_v, al_v = _run_distill_and_anchor_step(
                                    optimizer,
                                    all_params,
                                    include_elite=True,
                                    include_anchor=(not did_pg_anchor),
                                    include_cond_delta_b=False,
                                )
                                elite_loss_val = el_v
                                mode_loss_val = ml_v
                                if not did_pg_anchor:
                                    anchor_loss_val = al_v
                    elif cfg.enable_policy_grad:
                        n_stoch = int(traj.log_probs.shape[0]) if traj is not None else 0
                        if traj is not None and ref_model is not None and any_active and n_stoch > 0:
                            adv_t = torch.as_tensor(advantages, dtype=rep_batch.r_pos.dtype, device=self.device)
                            active_t = torch.as_tensor(
                                [vr.status != "budget_exhausted" for vr in raw_results],
                                dtype=rep_batch.r_pos.dtype,
                                device=self.device,
                            )
                            active_denom = active_t.sum().clamp_min(1.0)
                            ref_means_x: list[Tensor] = []
                            ref_stds_x: list[float] = []
                            ref_means_b: list[Tensor] = []
                            ref_stds_b: list[float] = []
                            with torch.no_grad():
                                for k in range(n_stoch):
                                    _rlp, rmx, rsx, rmb, rsb = ref_model.evaluate_sde_step_joint(
                                        traj, model_rep_batch, k, noise_scale=cfg.noise_scale, noise_scale_b=eff_ns_b
                                    )
                                    ref_means_x.append(rmx)
                                    ref_stds_x.append(rsx)
                                    ref_means_b.append(rmb)
                                    ref_stds_b.append(rsb)

                            for _epoch in range(cfg.ppo_epochs):
                                optimizer.zero_grad(set_to_none=True)
                                ep_ppo = 0.0
                                ep_kl = 0.0
                                for k in range(n_stoch):
                                    new_lp_k, new_mx, _sx, new_mb, _sb = self.model.evaluate_sde_step_joint(
                                        traj, model_rep_batch, k, noise_scale=cfg.noise_scale, noise_scale_b=eff_ns_b
                                    )
                                    old_lp_k = traj.log_probs[k].detach()
                                    log_ratio = (new_lp_k - old_lp_k).clamp(-10.0, 10.0)
                                    ratio = torch.exp(log_ratio)
                                    unclipped = ratio * adv_t
                                    clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                                    pg_loss = -(torch.minimum(unclipped, clipped) * active_t).sum() / active_denom
                                    kl_k = torch.zeros((), device=self.device, dtype=new_mx.dtype)
                                    if ref_stds_x[k] > 0.0:
                                        kl_k = kl_k + (
                                            analytic_per_dof_kl(
                                                new_mx, ref_means_x[k], ref_stds_x[k], rep_batch.mask
                                            )
                                            * active_t
                                        ).sum() / active_denom
                                    if ref_stds_b[k] > 0.0:
                                        kl_k = kl_k + (
                                            analytic_per_dof_be_kl(
                                                new_mb, ref_means_b[k], ref_stds_b[k], rep_batch.mask
                                            )
                                            * active_t
                                        ).sum() / active_denom
                                    step_loss = (pg_loss + cfg.kl_beta * kl_k) / float(n_stoch)
                                    step_loss.backward()
                                    ep_ppo += float(pg_loss.item()) / float(n_stoch)
                                    ep_kl += float(kl_k.item()) / float(n_stoch)

                                _did_a, _el, _ml, a_val = _backward_elite_and_anchor(
                                    include_elite=False,
                                    include_anchor=True,
                                    include_cond_delta_b=False,
                                )
                                if _did_a:
                                    anchor_loss_val = a_val
                                    did_pg_anchor = True

                                torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
                                optimizer.step()
                                ppo_loss_val = ep_ppo
                                kl_val = ep_kl

                        if cfg.enable_elite_distillation and cfg.elite_loss_weight > 0.0 and len(self.elite_buffer) > 0:
                            for _ds in range(max(1, int(cfg.distill_steps_per_iter))):
                                el_v, ml_v, al_v = _run_distill_and_anchor_step(
                                    optimizer,
                                    all_params,
                                    include_elite=True,
                                    include_anchor=(not did_pg_anchor),
                                    include_cond_delta_b=False,
                                )
                                elite_loss_val = el_v
                                mode_loss_val = ml_v
                                if not did_pg_anchor:
                                    anchor_loss_val = al_v
                    else:
                        # Pure distillation arms (C, D0, D1, D1_v4): zero policy gradient!
                        for _ds in range(max(1, int(cfg.distill_steps_per_iter))):
                            elite_loss_val, mode_loss_val, anchor_loss_val = _run_distill_and_anchor_step(
                                optimizer, all_params
                            )

                iter_af_pos_frac = float(iter_af_pos_adv / iter_af_non_one_r) if iter_af_non_one_r > 0 else 0.0
                if iter_af_pos_frac != 0.0:
                    raise AssertionError(
                        f"Invariant violation (#10) at iter {it}: all_fail_non_one_r_pos_adv_frac={iter_af_pos_frac} != 0.0"
                    )
                if cfg.clamp_mixed_non_one_r_nonpos and iter_mixed_pos_adv != 0:
                    raise AssertionError(
                        f"Invariant violation (v4) at iter {it}: n_mixed_non_one_r_pos_adv={iter_mixed_pos_adv} != 0"
                    )
                total_all_fail_non_one_r += iter_af_non_one_r
                total_all_fail_pos_adv += iter_af_pos_adv
                total_all_fail_groups += iter_af_groups
                total_mixed_pos_adv += iter_mixed_pos_adv
                total_stationary_one_r += iter_stationary_one_r
                max_iter_af_pos_frac = max(max_iter_af_pos_frac, iter_af_pos_frac)

                n_cand = max(len(raw_results), 1)
                row_log: dict[str, Any] = {
                    "iter": it,
                    "arm_name": cfg.arm_name,
                    "mean_raw_reward": float(np.mean([r.reward for r in raw_results])) if raw_results else 0.0,
                    "mean_shaped_reward": float(np.mean(shaped_rewards)),
                    "raw_index1_rate": float(
                        sum(1 for r in raw_results if r.converged and r.is_index1_saddle) / n_cand
                    ),
                    "raw_one_R_rate": float(iter_status["verified_one_R"] / n_cand),
                    "raw_valid_one_R_rate": float(
                        sum(1 for r in raw_results if _is_valid_one_r_for_mode(r)) / n_cand
                    ),
                    "raw_non_stationary_rate": float(iter_status["non_stationary"] / n_cand),
                    "raw_both_R_rate": float(iter_status["index1_both_R"] / n_cand),
                    "raw_no_R_rate": float(iter_status["index1_no_R"] / n_cand),
                    "raw_non_index1_rate": float(iter_status["non_index1"] / n_cand),
                    "raw_clash_rate": float(iter_status["clash"] / n_cand),
                    "raw_scf_fail_rate": float(iter_status["scf_fail"] / n_cand),
                    "raw_budget_exhausted_count": int(iter_status["budget_exhausted"]),
                    "gad_budget_exhausted_count": int(gad_budget_exhausted_count),
                    "status_counts": dict(iter_status),
                    "mean_unique_channels_per_rxn": float(np.mean(raw_unique_chans)) if raw_unique_chans else 0.0,
                    "all_fail_groups": iter_af_groups,
                    "all_fail_non_one_r_pos_adv_frac": iter_af_pos_frac,
                    "n_mixed_non_one_r_pos_adv": int(iter_mixed_pos_adv),
                    "n_stationary_one_r": int(iter_stationary_one_r),
                    "gad_verified_one_R": gad_hits,
                    "mean_search_cost_evals": mean_search_cost,
                    "elite_archive_size": len(self.elite_buffer),
                    "elite_buffer_size": len(self.elite_buffer),
                    "elite_unique_rxns": self.elite_buffer.unique_reactants(),
                    "elite_channel_entropy": self.elite_buffer.channel_entropy(),
                    "event_policy_entropy": event_entropy_val,
                    "ppo_loss": ppo_loss_val,
                    "kl_per_dof": kl_val,
                    "elite_cfm_loss": elite_loss_val,
                    "mode_loss": mode_loss_val,
                    "anchor_cfm_loss": anchor_loss_val,
                    "total_oracle_calls": self.total_oracle_calls,
                    "wall_sec": float(time.monotonic() - t_start),
                }
                if nft_metrics:
                    row_log.update(nft_metrics)
                history.append(row_log)
                print(
                    f"[RLVR iter {it:3d}/{cfg.rl_iterations}"
                    + (f" arm={cfg.arm_name}" if cfg.arm_name else "")
                    + f"] rew={row_log['mean_raw_reward']:.3f} "
                    f"idx1={row_log['raw_index1_rate']*100:.1f}% "
                    f"one_R={row_log['raw_one_R_rate']*100:.1f}% "
                    f"both_R={row_log['raw_both_R_rate']*100:.1f}% "
                    f"chans={row_log['mean_unique_channels_per_rxn']:.2f} "
                    f"af_pos={iter_af_pos_frac:.1f} "
                    f"gad={gad_hits} elites={len(self.elite_buffer)} "
                    f"kl={kl_val:.4f} calls={self.total_oracle_calls} "
                    f"wall={row_log['wall_sec']:.1f}s",
                    flush=True,
                )

                self._save_milestone_checkpoints(
                    milestones=cfg.checkpoint_call_milestones,
                    saved_milestones=saved_milestones,
                    milestone_records=milestone_records,
                    checkpoint_path=checkpoint_path,
                    checkpoint_dir=checkpoint_dir,
                    elite_buffer_path=elite_buffer_path,
                    iteration=it,
                    cumulative_status_counts=cumulative_status_counts,
                    t_start=t_start,
                    all_fail_pos_adv_frac=iter_af_pos_frac,
                    force_final_milestone=False,
                )
                if budget_hit or self.total_oracle_calls >= int(cfg.max_oracle_calls):
                    stop_reason = "budget_exhausted_oracle_calls"
                    break
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        run_af_pos_frac = (
            float(total_all_fail_pos_adv / total_all_fail_non_one_r) if total_all_fail_non_one_r > 0 else 0.0
        )
        if run_af_pos_frac != 0.0:
            raise AssertionError(
                f"Invariant violation (#10): run all_fail_non_one_r_pos_adv_frac={run_af_pos_frac} != 0.0"
            )

        if stop_reason == "budget_exhausted_oracle_calls":
            self._save_milestone_checkpoints(
                milestones=cfg.checkpoint_call_milestones,
                saved_milestones=saved_milestones,
                milestone_records=milestone_records,
                checkpoint_path=checkpoint_path,
                checkpoint_dir=checkpoint_dir,
                elite_buffer_path=elite_buffer_path,
                iteration=len(history),
                cumulative_status_counts=cumulative_status_counts,
                t_start=t_start,
                all_fail_pos_adv_frac=run_af_pos_frac,
                force_final_milestone=True,
            )

        buf_sha: str | None = None
        if elite_buffer_path is not None:
            self.elite_buffer.save(elite_buffer_path)
            buf_sha = file_sha256(elite_buffer_path)

        ckpt_sha_out: str | None = None
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                metadata={
                    "stage": "single_ended_rlvr",
                    "arm_name": cfg.arm_name,
                    "stop_reason": stop_reason,
                    "iterations_completed": len(history),
                    "total_oracle_calls": self.total_oracle_calls,
                    "elite_archive_size": len(self.elite_buffer),
                    "elite_buffer_size": len(self.elite_buffer),
                    "elite_channel_entropy": self.elite_buffer.channel_entropy(),
                    "all_fail_non_one_r_pos_adv_frac": run_af_pos_frac,
                    "n_mixed_non_one_r_pos_adv": int(total_mixed_pos_adv),
                    "n_stationary_one_r": int(total_stationary_one_r),
                    "milestone_checkpoints": milestone_records,
                    "cumulative_status_counts": cumulative_status_counts,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
            ckpt_sha_out = file_sha256(checkpoint_path)

        elite_buf_stat_cnt = sum(
            1
            for e in self.elite_buffer.store.values()
            if math.isfinite(float(e.grad_rms_eh_bohr))
            and float(e.grad_rms_eh_bohr) <= stat_rms_tol
            and math.isfinite(float(e.grad_max_eh_bohr))
            and float(e.grad_max_eh_bohr) <= stat_max_tol
        )
        return {
            "arm_name": cfg.arm_name,
            "stop_reason": stop_reason,
            "iterations_completed": len(history),
            "total_oracle_calls": self.total_oracle_calls,
            "wall_sec": float(time.monotonic() - t_start),
            "elite_archive_size": len(self.elite_buffer),
            "elite_buffer_size": len(self.elite_buffer),
            "elite_buffer_stationary_count": int(elite_buf_stat_cnt),
            "elite_unique_rxns": self.elite_buffer.unique_reactants(),
            "elite_channel_entropy": self.elite_buffer.channel_entropy(),
            "elite_rejected_counts": dict(self.elite_buffer.rejected_counts),
            "all_fail_non_one_r_pos_adv_frac": run_af_pos_frac,
            "max_all_fail_non_one_r_pos_adv_frac": max_iter_af_pos_frac,
            "n_mixed_non_one_r_pos_adv": int(total_mixed_pos_adv),
            "n_stationary_one_r": int(total_stationary_one_r),
            "n_all_fail_groups": total_all_fail_groups,
            "n_total_groups": total_groups,
            "total_gad_budget_exhausted": total_gad_budget_exhausted,
            "milestone_checkpoints": milestone_records,
            "checkpoint_sha256": ckpt_sha_out,
            "elite_buffer_sha256": buf_sha,
            "cumulative_status_counts": cumulative_status_counts,
            "gad_status_counts": gad_status_counts,
            "history": history,
        }

    def train_offline_distill(
        self,
        elite_buffer: PhysicsSearchEliteBuffer | str | Path,
        *,
        steps: int = 500,
        anchor_records: list[ReactionRecord] | None = None,
        checkpoint_path: str | Path | None = None,
        max_oracle_calls_cutoff: int | None = None,
        eval_every: int = 100,
    ) -> dict[str, Any]:
        """Strictly offline, zero-oracle-call distillation on a frozen :class:`PhysicsSearchEliteBuffer`.

        Supports paired ``D0`` (no ``[v-]``) vs ``D1`` (with ``[v-]``) and ``F0`` (pure supervised
        factorized ``p_phi(ΔB | R) p_theta(X‡, [v-] | R, ΔB)``, zero policy gradient) from the
        exact same frozen buffer. Accepts no oracle/verifier so ``oracle_calls_used == 0`` by design.
        """
        cfg = self.cfg
        if cfg.enable_policy_grad:
            raise ValueError("train_offline_distill requires enable_policy_grad=False.")
        validate_arm_invariants(cfg, self.model.config, offline_mode=True)
        anchor_weight = cfg.resolved_anchor_loss_weight

        buf = (
            elite_buffer
            if isinstance(elite_buffer, PhysicsSearchEliteBuffer)
            else PhysicsSearchEliteBuffer.load(elite_buffer)
        )
        pool = buf.entries(max_oracle_calls_cutoff=max_oracle_calls_cutoff)
        if not pool:
            raise ValueError("Frozen elite_buffer has no entries matching max_oracle_calls_cutoff.")

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay
        )
        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)
        t_start = time.monotonic()
        eff_mode_w = cfg.mode_loss_weight if cfg.enable_mode_distillation else 0.0
        all_params = list(self.model.parameters())
        history: list[dict[str, float]] = []
        last_step = 0

        for step in range(1, int(steps) + 1):
            if (time.monotonic() - t_start) > cfg.max_wall_sec:
                break
            last_step = step
            entries = buf.sample(
                cfg.elite_batch_size,
                rng,
                barrier_temp_kcal=cfg.elite_barrier_temp_kcal,
                channel_balanced=cfg.elite_channel_balanced,
                per_reactant_boltzmann=cfg.per_reactant_boltzmann,
                max_oracle_calls_cutoff=max_oracle_calls_cutoff,
                replace=False,
            )
            e_batch = self._collate_elite_entries(
                entries,
                include_mode=cfg.enable_mode_distillation,
                include_cond_delta_b=self.model.config.factorized_event,
            )
            if cfg.zero_spin_cond:
                e_batch = e_batch.zero_spin_cond()
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            cfm_out = self.model.cfm_loss(
                e_batch,
                generator=gen,
                mode_loss_weight=eff_mode_w,
                mode_time_weight_power=cfg.mode_time_weight_power,
            )
            total = cfg.elite_loss_weight * cfm_out["total"]

            ev_nll_val = 0.0
            if self.model.config.factorized_event and cfg.event_distill_weight > 0.0:
                tgt_db = (e_batch.b_p - e_batch.b_r) if e_batch.b_p is not None else e_batch.cond_delta_b
                if tgt_db is not None:
                    ev_nll = self.model.event_nll_loss(e_batch, target_delta_b=tgt_db, generator=gen)
                    total = total + cfg.event_distill_weight * ev_nll
                    ev_nll_val = float(ev_nll.item())

            anchor_val = 0.0
            if anchor_weight > 0.0 and anchor_records:
                a_idxs = rng.integers(
                    0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                )
                a_batch = collate_records(
                    [anchor_records[int(i)] for i in a_idxs],
                    device=self.device,
                    mode="single_ended",
                    include_targets=True,
                )
                if cfg.zero_spin_cond:
                    a_batch = a_batch.zero_spin_cond()
                a_loss = anchor_weight * self.model.cfm_loss(
                    a_batch, generator=gen, mode_loss_weight=0.0
                )["total"]
                total = total + a_loss
                anchor_val = float(a_loss.item())

            total.backward()
            torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip)
            optimizer.step()

            if step % max(int(eval_every), 1) == 0 or step == int(steps):
                history.append(
                    {
                        "step": float(step),
                        "total_loss": float(total.item()),
                        "cfm_geom": float(cfm_out["geometry"].item()),
                        "cfm_dist": float(cfm_out["distance"].item()),
                        "cfm_event": float(cfm_out["event"].item()),
                        "mode_loss": float(cfm_out["mode"].item()),
                        "event_nll": ev_nll_val,
                        "anchor_loss": anchor_val,
                        "wall_sec": float(time.monotonic() - t_start),
                    }
                )

        ckpt_sha: str | None = None
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                metadata={
                    "stage": "offline_distill",
                    "arm_name": cfg.arm_name,
                    "steps_completed": int(last_step),
                    "oracle_calls_used": 0,
                    "buffer_size": len(pool),
                    "buffer_channel_entropy": buf.channel_entropy(max_oracle_calls_cutoff=max_oracle_calls_cutoff),
                    "max_oracle_calls_cutoff": max_oracle_calls_cutoff,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
            ckpt_sha = file_sha256(checkpoint_path)

        return {
            "arm_name": cfg.arm_name,
            "steps_completed": int(last_step),
            "oracle_calls_used": 0,
            "buffer_size": len(pool),
            "buffer_channel_entropy": buf.channel_entropy(max_oracle_calls_cutoff=max_oracle_calls_cutoff),
            "checkpoint_sha256": ckpt_sha,
            "wall_sec": float(time.monotonic() - t_start),
            "history": history,
        }


__all__ = [
    "ALL_STATUS_KEYS",
    "ARM_DISPLAY_NAMES",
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
    "build_verifier_worker_kwargs",
    "compute_event_level_group_rewards",
    "compute_grpo_group_advantages",
    "compute_masked_group_advantages",
    "compute_v4_smooth_group_rewards",
    "estimate_gad_call_reserve",
    "estimate_verify_call_reserve",
    "evaluate_double_ended_oracle",
    "evaluate_fixed_x0_direction_control",
    "evaluate_single_ended_oracle",
    "file_sha256",
    "is_valid_event_result",
    "is_valid_v4_one_r_result",
    "is_verified_one_r_result",
    "load_checkpoint",
    "make_arm_model_config",
    "make_arm_train_config",
    "mask_batch_zero_spin_cond",
    "normalize_arm_name",
    "save_checkpoint",
    "symmetrize_record_rp",
    "validate_arm_invariants",
]
