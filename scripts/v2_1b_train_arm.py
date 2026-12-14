#!/usr/bin/env python3
"""Train and evaluate one V2-1B SFT arm (se3d, se2d, or double_ended) on Transition1x."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rxnrlvr.data import ReactionRecord, load_records_npz
from rxnrlvr.models.flow import (
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    collate_records,
    extract_coords_and_be,
)
from rxnrlvr.oracles import TbliteGFN2Oracle
from rxnrlvr.rlvr.metrics import (
    CATALOG_DELTAS,
    decode_be_conserved,
    evaluate_catalog_query,
    parent_group_means,
    parent_grouped_bootstrap,
    reactant_automorphisms,
)
from rxnrlvr.rlvr.trainer import (
    SingleEndedRLVRTrainer,
    TrainConfig,
    evaluate_double_ended_oracle,
)
from rxnrlvr.verifier.saddle import MatrixFreeSaddleVerifier


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def evaluate_t1x_catalog(
    model: ConservedSaddleFlow,
    test_records: list[ReactionRecord],
    *,
    n_samples: int = 32,
    nfe: int = 50,
    batch_queries: int = 16,
    seed: int = 0,
    device: torch.device,
) -> dict[str, Any]:
    """Strict reactant-only single-ended T1x catalog evaluation with 10,000x parent-grouped bootstrap."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 777)

    t0 = time.monotonic()
    cand_x_by_id: dict[str, np.ndarray] = {}
    cand_b_by_id: dict[str, np.ndarray] = {}

    for start in range(0, len(test_records), batch_queries):
        chunk_raw = test_records[start : start + batch_queries]
        chunk_se = [r.strip_targets_for_single_ended() for r in chunk_raw]
        base_b = collate_records(chunk_se, device=device, mode="single_ended", include_targets=False)
        rep_b = base_b.repeat_interleave(n_samples)
        x_gen, b_gen = model.sample_ode(rep_b, n_steps=nfe, deterministic_prior=False, generator=gen)
        xs, bs = extract_coords_and_be(x_gen, b_gen, rep_b.mask)
        for q_i, rec in enumerate(chunk_se):
            s0 = q_i * n_samples
            s1 = s0 + n_samples
            cand_x_by_id[rec.reaction_id] = np.stack(xs[s0:s1], axis=0)
            cand_b_by_id[rec.reaction_id] = np.stack(bs[s0:s1], axis=0)
    sample_sec = time.monotonic() - t0

    t1 = time.monotonic()
    rows: list[dict[str, Any]] = []
    parent_by_id: dict[str, str] = {}
    for rec in test_records:
        assert rec.b_r is not None and rec.b_p is not None and rec.ts_coords_ang is not None
        x_arr = cand_x_by_id[rec.reaction_id]
        b_arr = cand_b_by_id[rec.reaction_id]
        mats = [decode_be_conserved(rec.atomic_numbers, b_arr[k], charge=0, uhf=0)[0] for k in range(len(x_arr))]
        perms, cap = reactant_automorphisms(rec.atomic_numbers, rec.b_r)
        res = evaluate_catalog_query(
            rec.atomic_numbers,
            rec.b_r,
            rec.r_coords_ang,
            rec.b_p,
            rec.ts_coords_ang,
            mats,
            x_arr,
            perms,
        )
        res["reaction_id"] = rec.reaction_id
        res["parent_group"] = rec.parent_group
        res["automorphism_cap_hit"] = cap
        rows.append(res)
        parent_by_id[rec.reaction_id] = rec.parent_group
    eval_sec = time.monotonic() - t1

    hit01_by_id = {r["reaction_id"]: float(r["hit"]["0.1"]) for r in rows}
    hit02_by_id = {r["reaction_id"]: float(r["hit"]["0.2"]) for r in rows}
    hit05_by_id = {r["reaction_id"]: float(r["hit"]["0.5"]) for r in rows}
    event_by_id = {r["reaction_id"]: float(r["hit_event"]) for r in rows}
    valid_by_id = {r["reaction_id"]: float(r["valid_frac"]) for r in rows}
    g01_by_id = {r["reaction_id"]: float(r["geom_only_hit"]["0.1"]) for r in rows}
    g05_by_id = {r["reaction_id"]: float(r["geom_only_hit"]["0.5"]) for r in rows}

    hit_rmsds = [r["best_rmsd"] for r in rows if r["best_rmsd"] is not None]
    geom_rmsds = [r["geom_only_best_rmsd"] for r in rows if r["geom_only_best_rmsd"] is not None]
    cons_vals = [r["consistency"] for r in rows if r["consistency"] is not None]

    hit_curve = {}
    for d in CATALOG_DELTAS:
        ds = str(d)
        pm = parent_group_means({r["reaction_id"]: float(r["hit"][ds]) for r in rows}, parent_by_id)
        hit_curve[ds] = parent_grouped_bootstrap(pm, n_boot=10_000, seed=20261214)

    return {
        "n_queries": len(rows),
        "n_parents": len(set(parent_by_id.values())),
        "n_samples": n_samples,
        "nfe": nfe,
        "sample_sec": round(sample_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "parent_grouped_hit_0.1": parent_grouped_bootstrap(parent_group_means(hit01_by_id, parent_by_id)),
        "parent_grouped_hit_0.2": parent_grouped_bootstrap(parent_group_means(hit02_by_id, parent_by_id)),
        "parent_grouped_hit_0.5": parent_grouped_bootstrap(parent_group_means(hit05_by_id, parent_by_id)),
        "parent_grouped_event_recall": parent_grouped_bootstrap(parent_group_means(event_by_id, parent_by_id)),
        "parent_grouped_be_validity": parent_grouped_bootstrap(parent_group_means(valid_by_id, parent_by_id)),
        "parent_grouped_geom_only_hit_0.1": parent_grouped_bootstrap(parent_group_means(g01_by_id, parent_by_id)),
        "parent_grouped_geom_only_hit_0.5": parent_grouped_bootstrap(parent_group_means(g05_by_id, parent_by_id)),
        "query_mean_hit_0.1": float(np.mean(list(hit01_by_id.values()))),
        "query_mean_be_validity": float(np.mean(list(valid_by_id.values()))),
        "median_event_hit_rmsd_ang": float(np.median(hit_rmsds)) if hit_rmsds else None,
        "median_geom_only_rmsd_ang": float(np.median(geom_rmsds)) if geom_rmsds else None,
        "mean_event_geom_consistency": float(np.mean(cons_vals)) if cons_vals else None,
        "mean_unique_valid_events": float(np.mean([r["unique_valid_events"] for r in rows])),
        "hit_curve": hit_curve,
    }


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ap = argparse.ArgumentParser(description="Train and evaluate one V2-1B SFT arm.")
    ap.add_argument("--arm", choices=("se3d", "se2d", "double_ended"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--max-wall-sec", type=float, default=6600.0)
    ap.add_argument("--t1x-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/frozen"))
    ap.add_argument("--cyclo-blind", type=Path, default=Path("/data/lhshen/xtbflow-v2/frozen/cyclo70_blind_test.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/runs/v2_1b"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arm}_seed{args.seed}"
    print(f"=== Starting V2-1B arm={tag} on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) ===", flush=True)

    train_recs = load_records_npz(args.t1x_dir / "t1x_elec_train.npz")
    val_recs = load_records_npz(args.t1x_dir / "t1x_elec_val.npz")
    test_recs = load_records_npz(args.t1x_dir / "t1x_elec_test.npz")

    if args.arm == "se3d":
        mcfg = ConservedSaddleConfig(
            mode="single_ended",
            condition_on_x_r=True,
            predict_event=True,
            prior_type="isotropic_around_anchor",
            sigma_x=0.45,
            sigma_b=0.50,
            smoothing_sigma_x=0.15,
            smoothing_sigma_b=0.04,
            r_cut=6.5,
        )
    elif args.arm == "se2d":
        mcfg = ConservedSaddleConfig(
            mode="single_ended",
            condition_on_x_r=False,
            predict_event=True,
            prior_type="graph_harmonic",
            sigma_x=1.0,
            sigma_b=0.50,
            smoothing_sigma_x=0.15,
            smoothing_sigma_b=0.04,
            r_cut=6.5,
        )
    else:
        mcfg = ConservedSaddleConfig(
            mode="double_ended",
            condition_on_x_r=True,
            predict_event=False,
            prior_type="isotropic_around_anchor",
            sigma_x=0.12,
            sigma_b=0.0,
            smoothing_sigma_x=0.0,
            smoothing_sigma_b=0.0,
            r_cut=6.5,
        )

    torch.manual_seed(args.seed)
    model = ConservedSaddleFlow(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] parameters={n_params:,}", flush=True)

    tcfg = TrainConfig(
        sft_steps=args.steps,
        sft_batch_size=args.batch_size,
        sft_lr=args.lr,
        sft_beta1=0.95,
        sft_weight_decay=1.0e-4,
        sft_grad_clip=2.0,
        sft_ema_decay=0.999,
        sft_warmup_steps=1_000,
        symmetrize_endpoints=True,
        sft_eval_every=10_000,
        max_wall_sec=args.max_wall_sec,
        seed=args.seed,
    )

    ckpt_path = args.out_dir / f"{tag}.pt"
    trainer = SingleEndedRLVRTrainer(model, tcfg, device=device)
    train_summary = trainer.train_sft(train_recs, val_recs, checkpoint_path=ckpt_path)
    ckpt_sha = _sha256(ckpt_path)

    result: dict[str, Any] = {
        "arm": args.arm,
        "seed": args.seed,
        "tag": tag,
        "n_params": n_params,
        "model_config": mcfg.to_dict(),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "train_summary": train_summary,
    }

    if args.arm in ("se3d", "se2d"):
        print(f"[{tag}] Evaluating on T1x-test (n={len(test_recs)}, S=32, nfe=50)...", flush=True)
        cat_metrics = evaluate_t1x_catalog(
            model, test_recs, n_samples=32, nfe=50, batch_queries=16, seed=args.seed, device=device
        )
        result["t1x_test_catalog"] = cat_metrics
        print(
            f"[{tag}] T1x-test hit@0.1={cat_metrics['parent_grouped_hit_0.1']['mean']*100:.2f}% "
            f"medEv={cat_metrics['median_event_hit_rmsd_ang']} "
            f"be_valid={cat_metrics['parent_grouped_be_validity']['mean']*100:.2f}% "
            f"geom_hit@0.1={cat_metrics['parent_grouped_geom_only_hit_0.1']['mean']*100:.2f}%",
            flush=True,
        )
    else:
        print(f"[{tag}] Evaluating double-ended scale parity on CYCLO70-blind...", flush=True)
        cyc_recs = load_records_npz(args.cyclo_blind)
        oracle = TbliteGFN2Oracle()
        ver = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=12)
        cyc_eval = evaluate_double_ended_oracle(
            model,
            cyc_recs,
            ver,
            k_samples=4,
            n_ode_steps=30,
            seed=args.seed,
            device=device,
            n_verify_workers=args.workers,
            oracle_worker_name="tblite_gfn2_xtb",
        )
        result["cyclo70_blind_double_ended"] = cyc_eval
        print(
            f"[{tag}] CYCLO70-blind best-of-4 index1={cyc_eval['best_of_k_index1_rate']*100:.1f}% "
            f"verified_double={cyc_eval['best_of_k_verified_double_rate']*100:.1f}% "
            f"calls={cyc_eval['total_oracle_calls']}",
            flush=True,
        )

    out_json = args.out_dir / f"{tag}_metrics.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[{tag}] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
