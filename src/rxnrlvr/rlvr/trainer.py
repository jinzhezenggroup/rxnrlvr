"""SFT and single-ended zero-label Flow-GRPO + async BE-GAD self-play trainer for rxnrlvr."""
from __future__ import annotations

import copy
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import be_change_reaction_seed, kabsch_align
from rxnrlvr.models.flow import (
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    SDERollout,
    center_masked,
    collate_records,
    extract_coords_and_be,
)
from rxnrlvr.oracles import MoleculeInput, build_oracle
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
    shape_single_ended_group_rewards,
)


# ---------------------------------------------------------------------------
# Process-pool worker state (spawn-safe, pinned single-thread OpenMP for tblite)
# ---------------------------------------------------------------------------
_WORKER_VERIFIER: MatrixFreeSaddleVerifier | None = None


def _init_verify_worker(
    oracle_name: str,
    oracle_kwargs: dict[str, Any],
    verifier_kwargs: dict[str, Any],
) -> None:
    global _WORKER_VERIFIER
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    oracle = build_oracle(oracle_name, **oracle_kwargs)
    vk = dict(verifier_kwargs)
    rc_dict = vk.pop("reward_cfg", None)
    reward_cfg = RewardConfig(**rc_dict) if rc_dict else RewardConfig()
    _WORKER_VERIFIER = MatrixFreeSaddleVerifier(oracle, reward_cfg=reward_cfg, **vk)


def _worker_verify_single(payload: tuple[Any, ...]) -> VerificationResult:
    assert _WORKER_VERIFIER is not None
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh = payload
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    return _WORKER_VERIFIER.verify_single_ended(
        mol_ts, mol_r, b_r=b_r, b_pred=b_pred, e_r_eh=e_r_eh
    )


def _worker_gad_single(payload: tuple[Any, ...]) -> tuple[np.ndarray, VerificationResult]:
    assert _WORKER_VERIFIER is not None
    z, x_ts, x_r, charge, uhf, b_r, b_pred, e_r_eh, gad_steps = payload
    mol_ts = MoleculeInput(z, x_ts, charge=charge, uhf=uhf)
    mol_r = MoleculeInput(z, x_r, charge=charge, uhf=uhf)
    refined, ver = _WORKER_VERIFIER.search_and_verify_single_ended(
        mol_ts, mol_r, b_r=b_r, b_pred=b_pred, gad_steps=gad_steps, e_r_eh=e_r_eh
    )
    return refined.coords_ang, ver


def _worker_verify_double(payload: tuple[Any, ...]) -> VerificationResult:
    assert _WORKER_VERIFIER is not None
    z, x_ts, x_r, x_p, charge, uhf, e_r_eh, e_p_eh = payload
    return _WORKER_VERIFIER.verify_double_ended(
        MoleculeInput(z, x_ts, charge=charge, uhf=uhf),
        MoleculeInput(z, x_r, charge=charge, uhf=uhf),
        MoleculeInput(z, x_p, charge=charge, uhf=uhf),
        e_r_eh=e_r_eh,
        e_p_eh=e_p_eh,
    )


# ---------------------------------------------------------------------------
# Configuration, EMA, and Checkpointing
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Bounded compute and optimization configuration for SFT and Single-Ended RLVR."""

    # SFT
    sft_steps: int = 60_000
    sft_batch_size: int = 64
    sft_lr: float = 5.0e-4
    sft_beta1: float = 0.95
    sft_weight_decay: float = 1.0e-4
    sft_grad_clip: float = 1.0
    sft_ema_decay: float = 0.999
    sft_warmup_steps: int = 1_000
    symmetrize_endpoints: bool = True
    sft_eval_every: int = 2_000

    # Single-ended online Flow-GRPO + async BE-GAD self-play
    rl_iterations: int = 60
    rxns_per_iter: int = 4
    group_size: int = 12
    sde_steps: int = 12
    noise_scale: float = 0.30
    rl_lr: float = 2.0e-5
    rl_weight_decay: float = 1.0e-4
    ppo_epochs: int = 2
    clip_eps: float = 0.20
    kl_beta: float = 0.04
    grad_clip: float = 1.0
    enable_diversity: bool = True
    multi_channel_elites: bool = True
    enable_gad_self_play: bool = True
    gad_top_k_per_rxn: int = 2
    gad_steps: int = 16
    cold_start_be_kick_ang: float = 0.0
    elite_loss_weight: float = 0.50
    elite_batch_size: int = 8
    anchor_loss_weight: float = 0.15
    anchor_batch_size: int = 8
    scale_balanced_sampling: bool = True
    seed: int = 42

    # Hard compute & budget caps (stop-at-first-limit)
    max_oracle_calls: int = 150_000
    max_wall_sec: float = 14_400.0

    # Parallel CPU worker pool for CPU oracles (e.g. tblite_gfn2_xtb)
    n_verify_workers: int = 1
    oracle_worker_name: str | None = None
    oracle_worker_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EMAState:
    """Exponential moving average shadow weights for SFT checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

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
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> tuple[ConservedSaddleFlow, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ConservedSaddleConfig.from_dict(payload["model_config"])
    model = ConservedSaddleFlow(cfg).to(device)
    state_key = "ema_state" if (use_ema and "ema_state" in payload) else "model_state"
    model.load_state_dict(payload[state_key], strict=True)
    return model, dict(payload.get("metadata", {}))


def symmetrize_record_rp(rec: ReactionRecord) -> ReactionRecord:
    """Return the reverse reaction ``(P -> R, same TS)`` strictly for SFT training augmentation."""
    if rec.p_coords_ang is None or rec.ts_coords_ang is None:
        return rec
    rec.ensure_reactant_metadata()
    p_c = rec.p_coords_ang - rec.p_coords_ang.mean(axis=0, keepdims=True)
    ts_aligned = kabsch_align(rec.ts_coords_ang, p_c)
    r_aligned = kabsch_align(rec.r_coords_ang, p_c)
    return ReactionRecord(
        reaction_id=f"{rec.reaction_id}__rev",
        dataset=rec.dataset,
        atomic_numbers=rec.atomic_numbers.copy(),
        r_coords_ang=p_c,
        p_coords_ang=r_aligned,
        ts_coords_ang=ts_aligned,
        b_r=rec.b_p.copy() if rec.b_p is not None else None,
        b_p=rec.b_r.copy() if rec.b_r is not None else None,
        charge=rec.charge,
        uhf=rec.uhf,
        ref_barrier_fwd_kcal=rec.ref_barrier_rev_kcal,
        ref_barrier_rev_kcal=rec.ref_barrier_fwd_kcal,
        mechanism_class=rec.mechanism_class,
        formula=rec.formula,
        parent_group=rec.parent_group,
        r_elec_cond=rec.p_elec_cond.copy() if rec.p_elec_cond is not None else None,
        p_elec_cond=rec.r_elec_cond.copy() if rec.r_elec_cond is not None else None,
        r_energy_eh=rec.p_energy_eh,
        p_energy_eh=rec.r_energy_eh,
    )


def _scale_quadrant_bucket(rec: ReactionRecord) -> str:
    if rec.uhf > 0:
        return "open_shell_large" if rec.n_atoms >= 26 else "open_shell_small"
    if abs(rec.charge) > 0.5:
        return "charged"
    if rec.n_atoms >= 28:
        return "closed_large"
    return "closed_small"


def analytic_per_dof_kl(
    mean_new: Tensor, mean_ref: Tensor, std: float, mask: Tensor
) -> Tensor:
    """Exact per-DOF zero-CoM Gaussian KL ``||mu_new - mu_ref||^2 / (2 * std^2 * dof)``."""
    diff = center_masked(mean_new - mean_ref, mask)
    sq = (diff * diff).sum(dim=(1, 2))
    dof = (3.0 * (mask.sum(dim=1).to(mean_new.dtype) - 1.0)).clamp_min(1.0)
    return 0.5 * sq / (std * std * dof)


class SingleEndedRLVRTrainer:
    """End-to-end trainer for closed-shell SFT and single-ended zero-label Flow-GRPO + BE-GAD."""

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
        self.elite_archive: dict[tuple[str, str], tuple[float, ReactionRecord]] = {}
        self.known_channels_by_rxn: dict[str, set[str]] = {}
        self.total_oracle_calls: int = 0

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

        for step in range(1, cfg.sft_steps + 1):
            if (time.monotonic() - t_start) > cfg.max_wall_sec:
                break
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
                ema = EMAState(self.model, decay=cfg.sft_ema_decay)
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
                    "steps_completed": int(history[-1]["step"]) if history else 0,
                    "best_val_loss": best_val if math.isfinite(best_val) else None,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )
        return {
            "steps_completed": int(history[-1]["step"]) if history else 0,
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
    ) -> bool:
        """Insert a verified ``one_R`` saddle into the multi-channel elite archive."""
        if (not ver.is_index1_saddle) or ver.irc_label != "one_R" or ver.channel_key is None:
            return False
        slot = ver.channel_key if self.cfg.multi_channel_elites else "__single__"
        key = (rec.reaction_id, slot)
        self.known_channels_by_rxn.setdefault(rec.reaction_id, set()).add(ver.channel_key)
        quality = -ver.grad_rms_eh_bohr + 0.05 * ver.reward
        prev = self.elite_archive.get(key)
        if prev is not None and prev[0] >= quality:
            return False
        ts_aligned = kabsch_align(ts_coords_ang, rec.r_coords_ang)
        elite_rec = ReactionRecord(
            reaction_id=f"{rec.reaction_id}__{ver.channel_key[:8]}",
            dataset=rec.dataset,
            atomic_numbers=rec.atomic_numbers.copy(),
            r_coords_ang=rec.r_coords_ang.copy(),
            p_coords_ang=None,  # strictly product-free
            ts_coords_ang=ts_aligned,
            b_r=rec.b_r.copy() if rec.b_r is not None else None,
            b_p=ver.b_p_irc.copy() if ver.b_p_irc is not None else None,
            charge=rec.charge,
            uhf=rec.uhf,
            formula=rec.formula,
            reactant_graph_key=rec.reactant_graph_key,
            parent_group=rec.parent_group,
            r_elec_cond=rec.r_elec_cond.copy() if rec.r_elec_cond is not None else None,
            p_elec_cond=None,
            r_energy_eh=rec.r_energy_eh,
            metadata={"channel_key": ver.channel_key, "grad_rms": ver.grad_rms_eh_bohr},
        )
        self.elite_archive[key] = (quality, elite_rec)
        return True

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
    ) -> dict[str, Any]:
        """Run single-ended zero-label Flow-GRPO + decoupled BE-GAD multi-channel self-play."""
        cfg = self.cfg
        if self.model.config.mode != "single_ended":
            raise ValueError("train_single_ended_rlvr requires a mode='single_ended' model")
        if not rl_pool:
            raise ValueError("rl_pool must be non-empty")

        # Hard zero-leakage firewall: physically strip all target/product fields on entry!
        pool = [r.strip_targets_for_single_ended() for r in rl_pool]
        for rec in pool:
            rec.ensure_reactant_metadata()

        # Always recompute reactant single-point energies with the active verifier.oracle
        # (never reuse a pre-cached energy from a different PES, e.g. tblite vs AIMNet2!)
        e_mols = [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in pool]
        e_res = verifier.oracle.evaluate_batch(e_mols, want_forces=False)
        self.total_oracle_calls += len(e_mols)
        for rec, ok, e_eh in zip(pool, e_res.converged, e_res.energies_eh, strict=True):
            rec.r_energy_eh = float(e_eh) if (bool(ok) and np.isfinite(e_eh)) else None

        buckets: dict[str, list[int]] = {}
        for i, rec in enumerate(pool):
            buckets.setdefault(_scale_quadrant_bucket(rec), []).append(i)

        ref_model = copy.deepcopy(self.model).to(self.device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.rl_lr, weight_decay=cfg.rl_weight_decay
        )
        rng = np.random.default_rng(cfg.seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)

        executor: ProcessPoolExecutor | None = None
        if cfg.n_verify_workers > 1 and cfg.oracle_worker_name:
            v_kwargs = {
                "reward_cfg": asdict(verifier.cfg),
                "n_lanczos": verifier.n_lanczos,
                "use_exact_hessian": verifier.use_exact_hessian,
                "check_irc": verifier.check_irc,
                "irc_steps": verifier.irc_steps,
                "delta_bohr": verifier.delta_bohr,
            }
            ctx = mp.get_context("spawn")
            executor = ProcessPoolExecutor(
                max_workers=cfg.n_verify_workers,
                mp_context=ctx,
                initializer=_init_verify_worker,
                initargs=(cfg.oracle_worker_name, dict(cfg.oracle_worker_kwargs), v_kwargs),
            )

        t_start = time.monotonic()
        stop_reason = "completed"
        history: list[dict[str, Any]] = []
        cumulative_status_counts: dict[str, int] = {
            "clash": 0,
            "scf_fail": 0,
            "non_index1": 0,
            "index1_both_R": 0,
            "index1_no_R": 0,
            "verified_one_R": 0,
        }

        try:
            for it in range(1, cfg.rl_iterations + 1):
                elapsed = time.monotonic() - t_start
                if self.total_oracle_calls >= cfg.max_oracle_calls:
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

                # 1. Raw SDE rollout (unrefined)
                self.model.eval()
                traj: SDERollout = self.model.sample_sde(
                    rep_batch, n_steps=cfg.sde_steps, noise_scale=cfg.noise_scale, generator=gen
                )
                cand_xs, cand_bs = extract_coords_and_be(
                    traj.final_coords, traj.final_be, rep_batch.mask
                )

                # 2. Verify ALL raw SDE rollouts (single-ended, product-free)
                verify_payloads: list[tuple[Any, ...]] = []
                for idx_c in range(len(cand_xs)):
                    rec = rxn_batch[idx_c // cfg.group_size]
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
                        )
                    )

                if executor is not None:
                    raw_results = list(executor.map(_worker_verify_single, verify_payloads))
                else:
                    raw_results = [
                        verifier.verify_single_ended(
                            MoleculeInput(p[0], p[1], p[3], p[4]),
                            MoleculeInput(p[0], p[2], p[3], p[4]),
                            b_r=p[5],
                            b_pred=p[6],
                            e_r_eh=p[7],
                        )
                        for p in verify_payloads
                    ]
                self.total_oracle_calls += sum(r.n_oracle_evals for r in raw_results)

                # 3. Group-relative Flow-GRPO advantages STRICTLY from raw SDE rollouts
                advantages = np.zeros(len(raw_results), dtype=np.float64)
                shaped_rewards = np.zeros(len(raw_results), dtype=np.float64)
                iter_status: dict[str, int] = {k: 0 for k in cumulative_status_counts}
                raw_unique_chans: list[int] = []

                for r_i, rec in enumerate(rxn_batch):
                    s0 = r_i * cfg.group_size
                    s1 = s0 + cfg.group_size
                    grp = raw_results[s0:s1]
                    known = self.known_channels_by_rxn.get(rec.reaction_id, set())
                    sh = shape_single_ended_group_rewards(
                        grp,
                        known_channel_keys=known,
                        reward_cfg=verifier.cfg,
                        enable_diversity=cfg.enable_diversity,
                    )
                    shaped_rewards[s0:s1] = sh
                    std_g = float(np.std(sh))
                    if std_g > 1.0e-6:
                        advantages[s0:s1] = np.clip((sh - float(np.mean(sh))) / (std_g + 1.0e-8), -3.0, 3.0)

                    chans_this_rxn: set[str] = set()
                    for g_j, vr in enumerate(grp):
                        iter_status[vr.status] = iter_status.get(vr.status, 0) + 1
                        cumulative_status_counts[vr.status] = cumulative_status_counts.get(vr.status, 0) + 1
                        if vr.is_index1_saddle and vr.irc_label == "one_R" and vr.channel_key is not None:
                            chans_this_rxn.add(vr.channel_key)
                            self._register_elite(rec, cand_xs[s0 + g_j], vr)
                    raw_unique_chans.append(len(chans_this_rxn))

                # 4. Decoupled async BE-GAD branch -> multi-channel elite archive ONLY
                gad_hits = 0
                if cfg.enable_gad_self_play and self.total_oracle_calls < cfg.max_oracle_calls:
                    gad_payloads: list[tuple[Any, ...]] = []
                    gad_recs: list[ReactionRecord] = []
                    for r_i, rec in enumerate(rxn_batch):
                        s0 = r_i * cfg.group_size
                        s1 = s0 + cfg.group_size
                        order = sorted(range(s0, s1), key=lambda idx_c: -raw_results[idx_c].reward)
                        picked = 0
                        for idx_c in order:
                            if picked >= cfg.gad_top_k_per_rxn:
                                break
                            if raw_results[idx_c].status == "clash":
                                continue
                            x_seed = cand_xs[idx_c]
                            if (
                                cfg.cold_start_be_kick_ang > 0.0
                                and raw_unique_chans[r_i] == 0
                                and picked == cfg.gad_top_k_per_rxn - 1
                                and rec.b_r is not None
                            ):
                                seed_dir = be_change_reaction_seed(
                                    rec.r_coords_ang, cand_bs[idx_c] - rec.b_r
                                )
                                if seed_dir is not None:
                                    x_seed = rec.r_coords_ang + cfg.cold_start_be_kick_ang * seed_dir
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
                                )
                            )
                            gad_recs.append(rec)
                            picked += 1

                    if gad_payloads:
                        if executor is not None:
                            gad_outs = list(executor.map(_worker_gad_single, gad_payloads))
                        else:
                            gad_outs = []
                            for p in gad_payloads:
                                r_mol, vr = verifier.search_and_verify_single_ended(
                                    MoleculeInput(p[0], p[1], p[3], p[4]),
                                    MoleculeInput(p[0], p[2], p[3], p[4]),
                                    b_r=p[5],
                                    b_pred=p[6],
                                    gad_steps=p[8],
                                    e_r_eh=p[7],
                                )
                                gad_outs.append((r_mol.coords_ang, vr))
                        for rec_g, (x_ref, vr_g) in zip(gad_recs, gad_outs, strict=True):
                            self.total_oracle_calls += vr_g.n_oracle_evals
                            if vr_g.is_index1_saddle and vr_g.irc_label == "one_R":
                                gad_hits += 1
                                self._register_elite(rec_g, x_ref, vr_g)

                # 5. Memory-efficient Flow-GRPO update (per-SDE-step gradient accumulation)
                adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
                n_stoch = int(traj.log_probs.shape[0])
                ref_means: list[Tensor] = []
                ref_stds: list[float] = []
                with torch.no_grad():
                    for k in range(n_stoch):
                        _rlp, rmean, rstd = ref_model.evaluate_sde_step(
                            traj, rep_batch, k, noise_scale=cfg.noise_scale
                        )
                        ref_means.append(rmean)
                        ref_stds.append(rstd)

                ppo_loss_val = 0.0
                kl_val = 0.0
                elite_loss_val = 0.0
                anchor_loss_val = 0.0

                self.model.train()
                for _epoch in range(cfg.ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    ep_ppo = 0.0
                    ep_kl = 0.0
                    for k in range(n_stoch):
                        new_lp_k, new_mean_k, _std_k = self.model.evaluate_sde_step(
                            traj, rep_batch, k, noise_scale=cfg.noise_scale
                        )
                        old_lp_k = traj.log_probs[k].detach()
                        log_ratio = (new_lp_k - old_lp_k).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        unclipped = ratio * adv_t
                        clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                        pg_loss = -torch.minimum(unclipped, clipped).mean()
                        kl_k = analytic_per_dof_kl(
                            new_mean_k, ref_means[k], ref_stds[k], rep_batch.mask
                        ).mean()
                        step_loss = (pg_loss + cfg.kl_beta * kl_k) / float(n_stoch)
                        step_loss.backward()
                        ep_ppo += float(pg_loss.item()) / float(n_stoch)
                        ep_kl += float(kl_k.item()) / float(n_stoch)

                    if cfg.elite_loss_weight > 0.0 and self.elite_archive:
                        elites = [v[1] for v in self.elite_archive.values()]
                        e_idxs = rng.choice(
                            len(elites),
                            size=min(cfg.elite_batch_size, len(elites)),
                            replace=False,
                        )
                        e_batch = collate_records(
                            [elites[int(i)] for i in e_idxs],
                            device=self.device,
                            mode="single_ended",
                            include_targets=True,
                        )
                        e_loss = cfg.elite_loss_weight * self.model.cfm_loss(e_batch, generator=gen)["total"]
                        e_loss.backward()
                        elite_loss_val = float(e_loss.item())

                    if cfg.anchor_loss_weight > 0.0 and anchor_records:
                        a_idxs = rng.integers(
                            0, len(anchor_records), size=min(cfg.anchor_batch_size, len(anchor_records))
                        )
                        a_batch = collate_records(
                            [anchor_records[int(i)] for i in a_idxs],
                            device=self.device,
                            mode="single_ended",
                            include_targets=True,
                        )
                        a_loss = cfg.anchor_loss_weight * self.model.cfm_loss(a_batch, generator=gen)["total"]
                        a_loss.backward()
                        anchor_loss_val = float(a_loss.item())

                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    ppo_loss_val = ep_ppo
                    kl_val = ep_kl

                n_cand = max(len(raw_results), 1)
                row_log = {
                    "iter": it,
                    "mean_raw_reward": float(np.mean([r.reward for r in raw_results])),
                    "mean_shaped_reward": float(np.mean(shaped_rewards)),
                    "raw_index1_rate": float(
                        sum(1 for r in raw_results if r.is_index1_saddle) / n_cand
                    ),
                    "raw_one_R_rate": float(iter_status["verified_one_R"] / n_cand),
                    "raw_both_R_rate": float(iter_status["index1_both_R"] / n_cand),
                    "raw_clash_rate": float(iter_status["clash"] / n_cand),
                    "raw_scf_fail_rate": float(iter_status["scf_fail"] / n_cand),
                    "mean_unique_channels_per_rxn": float(np.mean(raw_unique_chans)),
                    "gad_verified_one_R": gad_hits,
                    "elite_archive_size": len(self.elite_archive),
                    "elite_unique_rxns": len({k[0] for k in self.elite_archive}),
                    "ppo_loss": ppo_loss_val,
                    "kl_per_dof": kl_val,
                    "elite_cfm_loss": elite_loss_val,
                    "anchor_cfm_loss": anchor_loss_val,
                    "total_oracle_calls": self.total_oracle_calls,
                    "wall_sec": float(time.monotonic() - t_start),
                }
                history.append(row_log)
                print(
                    f"[RLVR iter {it:3d}/{cfg.rl_iterations}] "
                    f"rew={row_log['mean_raw_reward']:.3f} "
                    f"idx1={row_log['raw_index1_rate']*100:.1f}% "
                    f"one_R={row_log['raw_one_R_rate']*100:.1f}% "
                    f"both_R={row_log['raw_both_R_rate']*100:.1f}% "
                    f"chans={row_log['mean_unique_channels_per_rxn']:.2f} "
                    f"gad={gad_hits} elites={len(self.elite_archive)} "
                    f"kl={kl_val:.4f} calls={self.total_oracle_calls} "
                    f"wall={row_log['wall_sec']:.1f}s",
                    flush=True,
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                self.model,
                metadata={
                    "stage": "single_ended_rlvr",
                    "stop_reason": stop_reason,
                    "iterations_completed": len(history),
                    "total_oracle_calls": self.total_oracle_calls,
                    "elite_archive_size": len(self.elite_archive),
                    "cumulative_status_counts": cumulative_status_counts,
                    "wall_sec": float(time.monotonic() - t_start),
                    "train_config": cfg.to_dict(),
                },
            )

        return {
            "stop_reason": stop_reason,
            "iterations_completed": len(history),
            "total_oracle_calls": self.total_oracle_calls,
            "wall_sec": float(time.monotonic() - t_start),
            "elite_archive_size": len(self.elite_archive),
            "elite_unique_rxns": len({k[0] for k in self.elite_archive}),
            "cumulative_status_counts": cumulative_status_counts,
            "history": history,
        }


@torch.no_grad()
def evaluate_single_ended_oracle(
    model: ConservedSaddleFlow,
    records: list[ReactionRecord],
    verifier: MatrixFreeSaddleVerifier,
    *,
    k_samples: int = 8,
    n_ode_steps: int = 30,
    seed: int = 42,
    device: torch.device | str | None = None,
    n_verify_workers: int = 1,
    oracle_worker_name: str | None = None,
    oracle_worker_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Product-free single-ended evaluation reporting hit rates, channel diversity, and failure ledger."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    stripped = [r.strip_targets_for_single_ended() for r in records]
    for rec in stripped:
        rec.ensure_reactant_metadata()

    missing = [r for r in stripped if r.r_energy_eh is None]
    oracle_calls = 0
    if missing:
        res_e = verifier.oracle.evaluate_batch(
            [MoleculeInput(r.atomic_numbers, r.r_coords_ang, r.charge, r.uhf) for r in missing],
            want_forces=False,
        )
        oracle_calls += len(missing)
        for rec, ok, e_eh in zip(missing, res_e.converged, res_e.energies_eh, strict=True):
            if bool(ok) and np.isfinite(e_eh):
                rec.r_energy_eh = float(e_eh)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    payloads: list[tuple[Any, ...]] = []
    rec_index_for_payload: list[int] = []

    for r_idx, rec in enumerate(stripped):
        b1 = collate_records([rec], device=dev, mode="single_ended", include_targets=False)
        bk = b1.repeat_interleave(k_samples)
        x_gen, b_gen = model.sample_ode(bk, n_steps=n_ode_steps, deterministic_prior=False, generator=gen)
        xs, bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
        for x_c, b_c in zip(xs, bs, strict=True):
            payloads.append(
                (rec.atomic_numbers, x_c, rec.r_coords_ang, rec.charge, rec.uhf, rec.b_r, b_c, rec.r_energy_eh)
            )
            rec_index_for_payload.append(r_idx)

    if n_verify_workers > 1 and oracle_worker_name:
        v_kwargs = {
            "reward_cfg": asdict(verifier.cfg),
            "n_lanczos": verifier.n_lanczos,
            "use_exact_hessian": verifier.use_exact_hessian,
            "check_irc": verifier.check_irc,
            "irc_steps": verifier.irc_steps,
            "delta_bohr": verifier.delta_bohr,
        }
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_verify_workers,
            mp_context=ctx,
            initializer=_init_verify_worker,
            initargs=(oracle_worker_name, dict(oracle_worker_kwargs or {}), v_kwargs),
        ) as ex:
            results = list(ex.map(_worker_verify_single, payloads))
    else:
        results = [
            verifier.verify_single_ended(
                MoleculeInput(p[0], p[1], p[3], p[4]),
                MoleculeInput(p[0], p[2], p[3], p[4]),
                b_r=p[5],
                b_pred=p[6],
                e_r_eh=p[7],
            )
            for p in payloads
        ]

    oracle_calls += sum(r.n_oracle_evals for r in results)
    status_counts: dict[str, int] = {
        "clash": 0,
        "scf_fail": 0,
        "non_index1": 0,
        "index1_both_R": 0,
        "index1_no_R": 0,
        "verified_one_R": 0,
    }
    per_rxn: list[dict[str, Any]] = []
    for r_idx, rec in enumerate(stripped):
        grp = [results[i] for i, ri in enumerate(rec_index_for_payload) if ri == r_idx]
        chans = {
            vr.channel_key
            for vr in grp
            if vr.is_index1_saddle and vr.irc_label == "one_R" and vr.channel_key is not None
        }
        for vr in grp:
            status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
        best = max(grp, key=lambda v: v.reward)
        per_rxn.append(
            {
                "reaction_id": rec.reaction_id,
                "n_atoms": rec.n_atoms,
                "charge": rec.charge,
                "multiplicity": rec.multiplicity,
                "any_index1": any(v.is_index1_saddle for v in grp),
                "any_verified_one_R": len(chans) > 0,
                "n_unique_one_R_channels": len(chans),
                "n_verified_one_R_samples": sum(1 for v in grp if v.status == "verified_one_R"),
                "n_both_R_samples": sum(1 for v in grp if v.status == "index1_both_R"),
                "best_reward": best.reward,
                "best_grad_rms": best.grad_rms_eh_bohr if math.isfinite(best.grad_rms_eh_bohr) else None,
                "best_nu1_cm1": best.nu1_cm1,
            }
        )

    n_rxn = max(len(stripped), 1)
    n_tot = max(len(results), 1)
    return {
        "n_reactants": len(stripped),
        "k_samples": k_samples,
        "n_total_candidates": len(results),
        "total_oracle_calls": oracle_calls,
        "sample_index1_rate": float(sum(1 for r in results if r.is_index1_saddle) / n_tot),
        "sample_verified_one_R_rate": float(status_counts["verified_one_R"] / n_tot),
        "sample_both_R_rate": float(status_counts["index1_both_R"] / n_tot),
        "reactant_any_index1_rate": float(sum(1 for d in per_rxn if d["any_index1"]) / n_rxn),
        "reactant_any_one_R_rate": float(sum(1 for d in per_rxn if d["any_verified_one_R"]) / n_rxn),
        "mean_unique_one_R_channels_per_reactant": float(
            np.mean([d["n_unique_one_R_channels"] for d in per_rxn])
        ),
        "status_counts": status_counts,
        "per_reactant": per_rxn,
    }


@torch.no_grad()
def evaluate_double_ended_oracle(
    model: ConservedSaddleFlow,
    records: list[ReactionRecord],
    verifier: MatrixFreeSaddleVerifier,
    *,
    k_samples: int = 4,
    n_ode_steps: int = 30,
    seed: int = 42,
    device: torch.device | str | None = None,
    n_verify_workers: int = 1,
    oracle_worker_name: str | None = None,
    oracle_worker_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Double-ended ablation evaluation (TS stripped before rollout) for scale-consistency checks."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    stripped = [r.strip_ts_for_double_ended_rlvr() for r in records]
    oracle_calls = 0
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    payloads: list[tuple[Any, ...]] = []
    rec_index_for_payload: list[int] = []

    for r_idx, rec in enumerate(stripped):
        if rec.p_coords_ang is None:
            continue
        b1 = collate_records([rec], device=dev, mode="double_ended", include_targets=False)
        bk = b1.repeat_interleave(k_samples)
        x_gen, b_gen = model.sample_ode(bk, n_steps=n_ode_steps, deterministic_prior=False, generator=gen)
        xs, _bs = extract_coords_and_be(x_gen, b_gen, bk.mask)
        for x_c in xs:
            payloads.append(
                (rec.atomic_numbers, x_c, rec.r_coords_ang, rec.p_coords_ang, rec.charge, rec.uhf, rec.r_energy_eh, rec.p_energy_eh)
            )
            rec_index_for_payload.append(r_idx)

    if n_verify_workers > 1 and oracle_worker_name:
        v_kwargs = {
            "reward_cfg": asdict(verifier.cfg),
            "n_lanczos": verifier.n_lanczos,
            "use_exact_hessian": verifier.use_exact_hessian,
            "check_irc": verifier.check_irc,
            "irc_steps": verifier.irc_steps,
            "delta_bohr": verifier.delta_bohr,
        }
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_verify_workers,
            mp_context=ctx,
            initializer=_init_verify_worker,
            initargs=(oracle_worker_name, dict(oracle_worker_kwargs or {}), v_kwargs),
        ) as ex:
            results = list(ex.map(_worker_verify_double, payloads))
    else:
        results = [
            verifier.verify_double_ended(
                MoleculeInput(p[0], p[1], p[4], p[5]),
                MoleculeInput(p[0], p[2], p[4], p[5]),
                MoleculeInput(p[0], p[3], p[4], p[5]),
                e_r_eh=p[6],
                e_p_eh=p[7],
            )
            for p in payloads
        ]

    oracle_calls += sum(r.n_oracle_evals for r in results)
    per_rxn_idx1: list[bool] = []
    per_rxn_irc: list[bool] = []
    status_counts: dict[str, int] = {}
    for vr in results:
        status_counts[vr.status] = status_counts.get(vr.status, 0) + 1
    for r_idx in range(len(stripped)):
        grp = [results[i] for i, ri in enumerate(rec_index_for_payload) if ri == r_idx]
        if not grp:
            continue
        per_rxn_idx1.append(any(v.is_index1_saddle for v in grp))
        per_rxn_irc.append(any(v.status == "verified_double" for v in grp))

    n_rxn = max(len(per_rxn_idx1), 1)
    n_tot = max(len(results), 1)
    return {
        "n_reactions": len(per_rxn_idx1),
        "k_samples": k_samples,
        "total_oracle_calls": oracle_calls,
        "sample_index1_rate": float(sum(1 for r in results if r.is_index1_saddle) / n_tot),
        "sample_verified_double_rate": float(sum(1 for r in results if r.status == "verified_double") / n_tot),
        "best_of_k_index1_rate": float(sum(per_rxn_idx1) / n_rxn),
        "best_of_k_verified_double_rate": float(sum(per_rxn_irc) / n_rxn),
        "status_counts": status_counts,
    }
