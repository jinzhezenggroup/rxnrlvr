#!/usr/bin/env python3
"""Precompute reactant/product tblite electronic features for Transition1x and cache under /data."""
from __future__ import annotations

import argparse
import json
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
import time
from pathlib import Path

from rxnrlvr.data import (
    audit_zero_overlap,
    load_t1x_m0_records,
    precompute_reactant_electronic_features,
    save_records_npz,
)


def main() -> None:

    ap = argparse.ArgumentParser(description="Precompute T1x electronic features via tblite.")
    ap.add_argument(
        "--t1x-npz",
        type=Path,
        default=Path(os.environ.get("RXNRLVR_T1X_NPZ", str(Path.home() / "data/t1x/t1x_m0_v1.npz"))),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/data/lhshen/rxnrlvr/frozen"))
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}
    loaded: dict[str, list] = {}

    for split in ("train", "val", "test"):
        recs = load_t1x_m0_records(args.t1x_npz, split=split)
        st = precompute_reactant_electronic_features(
            recs,
            include_product=True,  # used for train symmetrization & double-ended parity; stripped in SE eval
            batch_size=32,
            n_workers=args.workers,
            oracle_worker_name="tblite_gfn2_xtb",
        )
        out_path = args.out_dir / f"t1x_elec_{split}.npz"
        sha = save_records_npz(recs, out_path)
        loaded[split] = recs
        summary[split] = {
            **st,
            "n_parents": len({r.parent_group for r in recs}),
            "path": str(out_path),
            "sha256": sha,
            "bytes": out_path.stat().st_size,
        }
        print(f"[{split}] n={len(recs)} parents={summary[split]['n_parents']} r_conv={st['r_converged']} p_conv={st['p_converged']} sha={sha[:12]}", flush=True)

    overlap = audit_zero_overlap(loaded["train"], loaded["test"])
    summary["train_vs_test_overlap"] = overlap
    summary["wall_sec"] = round(time.monotonic() - t0, 2)
    meta_path = args.out_dir / "t1x_elec_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wall_sec": summary["wall_sec"], "zero_overlap": overlap["zero_leakage_pass"]}))


if __name__ == "__main__":
    main()
