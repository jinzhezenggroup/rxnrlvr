#!/usr/bin/env python3
"""Historical post-hoc review reproduction script for jinzhezenggroup/rxnrlvr at 8e33a8b.
Review by 6.3astra (PR #15; archived under scripts/archive/v3/).

Note: This script reproduced ``docs/evidence/v3_2_review_8e33a8b.json`` against baseline
commit ``8e33a8b``. On newer commits (HEAD), the ``graph_keys`` site-merging collision
and truncated-Lanczos ``saddle`` false-pass bugs have been fixed in ``src/rxnrlvr/`` and
are permanently covered by pytest regression tests, so running it on HEAD reflects the
fixed behavior rather than the historical ``8e33a8b`` counterexamples.

Run from a trusted checkout with Python 3.10+, NumPy and SciPy:
    python3 scripts/archive/v3/rxnrlvr_review.py
No model checkpoints, GPU, real QC calls or repository changes are needed.
All examples except archived_results() are synthetic. A reported issue is a
counterexample, not a count of errors among the published candidates.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import hmac
import json
import math
import os
import re
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[3]
if not (ROOT / "src/rxnrlvr/geometry.py").is_file():
    raise SystemExit("Please run from the rxnrlvr checkout.")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
sys.dont_write_bytecode = True

import numpy as np
from rxnrlvr.crn import certify
from rxnrlvr.geometry import (
    AU_TO_CM1, BOHR_PER_ANGSTROM, canonical_channel_key, graph_is_same_topology,
    kabsch_rmsd,
)
from rxnrlvr.oracles import HarmonicSaddleMockOracle, MoleculeInput
from rxnrlvr.qct.dynamics import project_tr_rot_basis, atomic_masses_au
from scripts.archive.v3 import v3_2_decode_and_verdict as dec


def decode(candidates, members, verdicts):
    return dec.decode_single_track(
        track="gpu4pyscf", anon_data={"verdicts": verdicts},
        cand_by_uuid=candidates, mapping_key={"uuid_to_members": members},
        world_c_summary=None, c_train={}, dual_lock={}, delta_eq=.10,
        low_barrier_max_kcal=None, n_boot=2000, seed=20261218, repo_root=ROOT,
    )


def coverage():
    """Call the actual decoder on complete UUID lists with missing observations."""
    cand, members = {}, {}
    for arm in dec.CANONICAL_ARM_ORDER:
        for i in range(32):
            key = f"{arm}_{i}"
            cand[key] = dict(reactant_id=f"R{i}", candidate_uuid=key)
            members[key] = [dict(arm=arm, k_1based=1)]
    for n in (0, 8):
        rows = []
        for u in cand:
            passed = u in {f"E_{i}" for i in range(n)}
            rows.append(dict(candidate_uuid=u, engine_track="gpu4pyscf",
                             budget_exhausted=not passed, passed_full_certification=passed,
                             dft_channel_key=f"chan_{u}" if passed else None,
                             dft_barrier_fwd_kcal=10 if passed else None,
                             failure_reason=None if passed else "budget_exhausted"))
        verdict = decode(cand, members, rows)["six_way_verdict"]
        print(f"Audited E={n}, all others budget-exhausted ->",
              verdict["verdict"], "D1≈E", verdict["diagnostics"]["D_approx_E_tost"],
              "single-track unlock flag", verdict["unlocks_issue_13"])


def load_clustering():
    """Load the actual NumPy-only export functions without importing the Torch stack."""
    scope = dict(globals())
    names = {"ARM_DISPLAY_NAMES", "_UUID_V4_RE", "_HEX_KEY_RE", "_WL3_DISPLAY_RE",
             "FORBIDDEN_ANON_KEY_EXACT", "FORBIDDEN_ANON_KEY_SUBSTRINGS",
             "FORBIDDEN_ANON_VALUE_TOKENS", "_SHORT_ARM_BOUNDARY_RE", "_SINGLE_ARM_LETTER_RE",
             "_sanitize_json", "_centered_coord_digest", "_e3_invariant_coord_digest",
             "_deterministic_uuid_v4", "assert_queue_json_blinded", "cluster_and_blind_candidates"}
    for path in ["src/rxnrlvr/rlvr/arms.py", "scripts/archive/v3/v3_1_eval_and_export_blind_queue.py"]:
        tree = ast.parse((ROOT / path).read_text(encoding="utf8"))
        picked = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                key = node.name
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                key = getattr(target, "id", "")
            else:
                continue
            if key in names:
                picked.append(node)
        tree.body = picked
        exec(compile(tree, path, "exec"), scope)
    return scope["cluster_and_blind_candidates"]


def prefix():
    cluster = load_clustering()
    x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    y = x.copy()
    y[1, 0] += .04
    early = dict(reactant_id="test_001", arm="A", k_index=0, charge=0., uhf=0,
                 b_r=np.zeros((3,3)).tolist(), atomic_numbers=[8,1,1],
                 r_coords_ang=x.tolist(), ts_coords_ang=x.tolist(),
                 canonical_channel_key="chan_1234567890abcdef",
                 gfn2_grad_rms_eh_bohr=.006, gfn2_barrier_fwd_kcal=12.)
    late = dict(early, arm="D0", k_index=3, ts_coords_ang=y.tolist(),
                gfn2_grad_rms_eh_bohr=.001)
    for raw in ([early], [early, late]):
        q, key, _ = cluster(raw)
        u2m = key["uuid_to_members"]
        cand = {c["candidate_uuid"]:c for c in q["candidates"]}
        chosen = next(c for c in cand.values() if c["k_min_first_seen"] == 1)
        u = chosen["candidate_uuid"]
        rep = next(m for m in u2m[u] if m["is_representative"])
        outcome = [dict(candidate_uuid=u, passed_full_certification=True,
                        budget_exhausted=False, dft_channel_key="chan_test",
                        dft_barrier_fwd_kcal=12.)]
        result = decode(cand, u2m, outcome)
        print("Prefix test with", len(raw), "candidate(s) -> K_min", chosen["k_min_first_seen"],
              "representative", rep["arm"], rep["k_1based"],
              "RMSD from early A", round(kabsch_rmsd(x, chosen["ts_coords_ang"]), 6),
              "A@2 credited if rep passes", result["arms"]["A"]["metrics_by_k"]["K=2"]["n_ge_1"])


def graph_keys():
    """Two atom-mapped n-pentane -> isopentane edits, unrelated by reactant symmetry."""
    def edge(g, i, j, val=1):
        g[i, j] = g[j, i] = val
    z = np.array([6]*5 + [1]*12)
    r = np.zeros((17,17), dtype=int)
    for i in range(4):
        edge(r, i, i+1)
    for h, i in enumerate([0,0,0,1,1,2,2,3,3,4,4,4], 5):
        edge(r, h, i)
    for i, h in [(0,10), (1,12)]:
        p = r.copy()
        edge(p, i, i+1, 0)
        edge(p, i, i+2)
        edge(p, i+2, h, 0)
        edge(p, i+1, h)
        assert np.array_equal(p.sum(1), r.sum(1)) and not graph_is_same_topology(z, r, p)
        ends = r[:5,:5].sum(1)[i:i+2].tolist()
        print("Broken bond endpoint carbon degrees", ends, "->", canonical_channel_key(z,r,p)[0])


def saddle():
    """A constructed 24-dimensional internal quadratic with two negative modes."""
    n = 10
    z = np.array([6]*n)
    x0 = np.random.default_rng(42).normal(size=(n,3))*2
    mol = MoleculeInput(z, x0, charge=0, uhf=0)
    mass = atomic_masses_au(z)
    q = project_tr_rot_basis(x0 * BOHR_PER_ANGSTROM, mass)
    freq = np.array([-800, *range(200, 2400, 100), -120], dtype=float)
    eig = np.sign(freq) * (freq / AU_TO_CM1)**2
    b = q * np.sqrt(mass).repeat(3)[:,None]
    h = (b*eig) @ b.T

    class Quadratic(HarmonicSaddleMockOracle):
        def __init__(self):
            self.total_calls = 0

        def _eval_single(self, x):
            dx = (x - x0).flatten() * BOHR_PER_ANGSTROM
            return float(dx @ h @ dx / 2), (-h @ dx).reshape(n,3)

    for method, k in [("fd",10), ("lanczos",10), ("lanczos",24)]:
        result, _ = certify._prfo_optimize_saddle_pluggable(
            Quadratic(), mol, hessian_method=method, hessian_fn=None,
            seed_hessian_mw=None, seed_vecs_mw=q[:, :1], n_lanczos=k,
            use_analytic_hvp=False, grid_response=None, max_steps=35,
            grad_rms_tol=.001, grad_max_tol=.0025, trust_bohr_init=.1,
            recompute_hessian_every=0, eps_bohr=.002, ts_nu2_min_cm1=0.)
        label = "full FD" if method == "fd" else f"Lanczos m={k}"
        print(label, "lowest frequencies", np.round(result.freqs_cm1[:2], 2),
              "converged", result.converged, "classified index 1", result.is_index1_saddle)


def archived_results():
    def read(name):
        path = ROOT / "docs/evidence" / (name + ".json")
        return json.loads(path.read_text(encoding="utf8"))
    online = read("v3_1_six_arm_matrix_online")
    print("World C checkpoints identified by exact digest match")
    for arm in ("D0","D1","F0","F"):
        used = online["world_c"]["arms"][arm]["checkpoint_sha256"]
        runs = online["training_runs"]
        print(arm, [(a, r["mode"], str(r["elite_buffer_sha256"])[:12])
                    for a, r in runs.items() if r["final_checkpoint_sha256"] == used])
    for track in ("gpu4pyscf", "generativeqc"):
        report = read("v3_2_verdict_" + track)
        blocks = {a: data["metrics_by_k"]["K=4"] for a,data in report["arms"].items()}
        print(track, "published", report["six_way_verdict"]["verdict"],
              "low-barrier filter", report["low_barrier_max_kcal"])
        for a in ("A", "D0", "Classical_SE_GAD"):
            print(a, blocks[a]["unique_uuid_counts"])
        if track != "generativeqc":
            continue
        # Compare units at the observed K=4 point only, without assuming
        # that the same point is optimal for a different deployment budget.
        if blocks["C"]["n_ge_1"] == blocks["A"]["n_ge_1"] > 0:
            saved = blocks["A"]["costs"]["test_ef_calls"] - blocks["C"]["costs"]["test_ef_calls"]
            if saved > 0:
                cost = report["arms"]["C"]["c_train_ef_calls"]
                print("C break-even using raw E/F, per hit vs per input at K=4:",
                      cost * blocks["C"]["n_ge_1"] / saved, cost * blocks["C"]["n_parents"] / saved)
        # Hypothetical sensitivity only. No link to a specific unaudited candidate is assumed.
        pairs = report["paired_comparisons"]["K=4"]
        print("D0-A archived CI", pairs["D0_vs_A"]["bootstrap_ge_1"]["ci95"])
        a_hits = {r["reactant_id"] for r in blocks["A"]["per_parent"] if r["has_ge_1_channel"]}
        trials = Counter()
        for i, row in enumerate(blocks["D0"]["per_parent"]):
            if row["has_ge_1_channel"] or row["reactant_id"] in a_hits:
                continue
            changed = {**blocks, "D0":copy.deepcopy(blocks["D0"])}
            changed["D0"]["per_parent"][i].update(has_ge_1_channel=True, n_unique_channels=1)
            pair = dict(pairs)
            for label, val in pairs.items():
                before, after = val["baseline"], val["other"]
                if "D0" not in (before, after):
                    continue
                pair[label] = dec._compare_arm_blocks(
                    before, changed[before], after, changed[after],
                    delta_eq=report["pre_registered_delta_eq"],
                    n_boot=report["bootstrap_resamples"], seed=report["bootstrap_seed"],
                    track=track, k_label="K=4")
            trial = dec.compute_six_way_verdict(
                arm_blocks_primary=changed, paired_primary=pair,
                world_c_summary=online["world_c"],delta_eq=report["pre_registered_delta_eq"])
            trials[(tuple(pair["D0_vs_A"]["bootstrap_ge_1"]["ci95"]),trial["verdict"])] += 1
        print("Sensitivity only, flip one D0 hit among both-miss parents, one at a time.")
        print("No assumption that a new hit exists. Intervals, verdicts and counts:",dict(trials))


if __name__ == "__main__":
    for check in (coverage, prefix, graph_keys, saddle, archived_results):
        print("\n---", check.__name__, "---")
        check()
