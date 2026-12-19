#!/usr/bin/env python3
"""Recompute the post hoc V4 review at fde4b50 from five compact artifacts.

Review by 6.3astra. Run python3 scripts/review_v4_results.py from the checkout.
Only the standard library is needed. Output goes to stdout. No model or DFT calls.
The compact files allow checks of reported memberships and results, not a fresh
blind decode or independent verification of unavailable raw geometries.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "fde4b506c91c92c29e12d61716150a18df8fa274"
A, H = "A_kekule_zs", "H_NFT_D1"
HARTREE_TO_KCAL = 627.5094740631  # src/rxnrlvr/geometry.py


def require(ok, message):
    if not ok:
        raise ValueError(message)


def survey(data):
    sweep = data["v4_0_xtb_gad_sweep"]
    merges = Counter()
    for comparison in sweep["merge_split_analysis"].values():
        for event in comparison["merged_examples"]:
            merges[(event["reactant_id"], tuple(event["pair"]),
                    tuple(event["early_channels"]), event["late_channel"])] += 1
    fields = ("n_verified_one_R", "n_stationary_and_verified_one_R", "n_unique_channels",
              "n_reactants_ge1_channel", "n_reactants_ge2_channels", "total_oracle_evals")
    return {
        "n_configs": sweep["n_configs"],
        "proposals_per_config": sweep["n_proposals_per_config"],
        "fixed_endpoint_16_lb0": {
            name: {field: cfg[field] for field in fields}
            for name, cfg in sweep["configs"].items() if name.endswith("_irc16_lb0")
        },
        "merge_examples_grouped": [
            dict(parent=p, pair=pair, before=early, after=late, comparisons=n)
            for (p, pair, early, late), n in merges.items()
        ],
    }


def compare_arms(pool, runs, audit):
    rows = audit["per_parent_breakdown"]
    parents = {p["reactant_id"] for p in rows}
    split = pool["splits"]["v4_radical_blind_test"]
    require(len(rows) == len(parents) == split["n_records"] == 35, "parent mismatch")
    require(parents == set(audit["parent_universe"]["reactant_ids"]), "parent universe")
    require(split["sha256"] == audit["parent_universe"]["split_npz_sha256"], "split digest")
    require(audit["primary_k"] == 4 and audit["pre_locked_low_barrier_kcal"] == 40, "protocol")
    credits, channels, rerouted = defaultdict(set), defaultdict(set), defaultdict(set)
    arm_table = {}
    for arm in audit["arm_order"]:
        run = runs["arms"][arm]
        sims = run["eval_splits"]
        require(sims["v4_blind"]["split_sha256"] == split["sha256"], arm)
        if run["train_oracle_calls_used"]:
            require(run["rl_pool_sha256"] == pool["splits"]["v4_radical_rl_pool"]["sha256"], arm)
        subset = [sims[key] for key in ("world_c", "bh9_04", "v4_blind")]
        vals = [p["by_arm"][arm] for p in rows]
        metric = audit["arms"][arm]["metrics_by_k"]["K=4"]
        counts = dict(
            ge1_count=sum(bool(v["channels"]) for v in vals),
            ge2_count=sum(len(v["channels"]) >= 2 for v in vals),
            uniq_channels=sum(len(v["channels"]) for v in vals),
            low_barrier_40_ge1_count=sum(any(c["min_dft_barrier_fwd_kcal"] <= 40
                                             for c in v["channels"]) for v in vals),
            audited=sum(v["n_audited"] for v in vals),
            unaudited=sum(v["n_unaudited"] for v in vals),
            passed=sum(v["n_passed"] for v in vals),
        )
        require(all(metric[k] == n for k, n in counts.items()), f"K=4 counts for {arm}")
        for p, v in zip(rows, vals):
            for ch in v["channels"]:
                for uid in ch["candidate_uuids"]:
                    credits[uid].add(arm)
                channels[p["reactant_id"], ch["dft_channel_key"]].add(arm)
            for ch in v["rerouted_channels"]:
                rerouted[p["reactant_id"], ch["dft_channel_key"]].add(arm)
        arm_table[arm] = {
            "train_calls": run["train_oracle_calls_used"],
            "xtb_pooled": {key: sum(s[key] for s in subset) for key in
                           ("n_reactants", "ge1_count", "ge2_count", "uniq_channels")},
            "xtb_v4_blind": {key: sims["v4_blind"][key] for key in
                             ("ge1_count", "ge2_count", "uniq_channels", "oracle_calls")},
            "dft_strict": dict(counts, audited_parents=sum(v["n_audited"] > 0 for v in vals)),
        }
    status = audit["frozen_anonymous_verdicts_40_summary"]
    require(len(credits) == status["passed_full_certification"], "strict UUID union")
    union = {(p["reactant_id"], c["dft_channel_key"]): c for p in rows
             for c in p["distinct_channels_union_strict"]}
    require(set(union) == set(channels), "channel union")
    low = [key for key, c in union.items() if c["min_dft_barrier_fwd_kcal"] <= 40]
    per_parent = Counter(key[0] for key in union)
    discordant = []
    for p in rows:
        a, h = (p["by_arm"][arm] for arm in (A, H))
        if bool(a["channels"]) != bool(h["channels"]):
            other = h if a["channels"] else a
            discordant.append(dict(parent=p["reactant_id"], hit_arm=A if a["channels"] else H,
                                   other_audited=other["n_audited"],
                                   other_unaudited=other["n_unaudited"]))
    return {
        "arms": arm_table,
        "strict_union": {
            "uuid_arm_credits": sum(map(len, credits.values())),
            "unique_passed_uuids": len(credits),
            "uuids_by_number_of_credited_arms": dict(sorted(Counter(map(len, credits.values())).items())),
            "parent_channel_pairs": len(union), "parents": len(per_parent),
            "le_40_parent_channel_pairs": len(low), "le_40_parents": len({p for p, _ in low}),
            "multiple_channels": {
                p: [{k: c[k] for k in ("dft_channel_key", "min_dft_barrier_fwd_kcal", "arms_found")}
                    for (rid, _), c in union.items() if rid == p]
                for p, n in per_parent.items() if n >= 2
            },
        },
        "rerouted_separate": [
            dict(parent=k[0], channel=k[1], rerouted_arms=sorted(v), strict_arms=sorted(channels.get(k, ())))
            for k, v in rerouted.items()
        ],
        "H_vs_A": {
            "discordant_parents": discordant,
            "other_unaudited_total": sum(v["other_unaudited"] for v in discordant),
            "shared_passed_uuids": sum({A, H} <= arms for arms in credits.values()),
            "jointly_audited_parents": sum(all(p["by_arm"][k]["n_audited"] for k in (A, H))
                                            for p in rows),
        },
    }

def crn_check(bundle):
    case = bundle["v4_2c_crn_dft_certification"]
    root = case["root_species_key"]
    steps = case["certifications"]
    passed = [s for s in steps if s["passed_full_certification"]]
    by_source = defaultdict(list)
    for s in passed:
        by_source[s["r_key"]].append(s)
    reached = {root}
    while True:
        more = {s["p_key"] for s in passed if s["r_key"] in reached} - reached
        if not more:
            break
        reached.update(more)

    info = case["eyring_branching_dft"]
    temperature = 298.15
    rt = info["constants"]["r_kcal_mol_k"] * temperature
    branches = {}
    for key, group in by_source.items():
        if len(group) != 2:
            continue
        x, y = group
        require(x["protocol_signature"] == y["protocol_signature"], "different DFT protocols")
        require(all(row["cofragment_energy_offset_eh"] == 0 for row in group), "fragment offset")
        dr = (y["r_dft_energy_eh"] - x["r_dft_energy_eh"]) * HARTREE_TO_KCAL
        dts = (y["ts_energy_eh"] - x["ts_energy_eh"]) * HARTREE_TO_KCAL
        dea = y["dft_barrier_fwd_kcal"] - x["dft_barrier_fwd_kcal"]
        require(math.isclose(dts - dr, dea, abs_tol=1e-6), "energy mismatch")
        rows = info["by_temperature_k"][f"{temperature:.2f}"]["by_source"][key]["channels"]
        reported = next(r["branching_fraction"] for r in rows if r["step_id"] == x["step_id"])
        frac = 1 / (1 + math.exp(-dea / rt))
        require(math.isclose(frac, reported, abs_tol=1e-8), "Eyring replay mismatch")
        branches[key] = {
            "step_x": x["step_id"], "step_y": y["step_id"],
            "delta_R_y_minus_x_kcal_mol": dr, "delta_TS_y_minus_x_kcal_mol": dts,
            "delta_barrier_y_minus_x_kcal_mol": dea,
            "fraction_x_local_barriers": reported,
            "fraction_x_common_reference_sensitivity": 1 / (1 + math.exp(-dts / rt)),
        }
    return {
        "parent": case["reactant_id"], "arm": case["label"], "root": root,
        "audited_steps": len(steps), "strict_steps": len(passed),
        "strict_steps_reachable_from_root": sum(s["r_key"] in reached for s in passed),
        "root_incident_steps": [
            {k: s[k] for k in ("priority_rank", "step_id", "failure_reason", "ts_nu2_cm1")}
            for s in steps if root in (s["r_key"], s["p_key"])
        ],
        "two_exit_sources_298K": branches,
        "interpretation": (
            "At 298.15 K, compare local electronic barriers with a common energy reference, "
            "assuming equal prefactors. This sensitivity check establishes neither conformer "
            "equilibration nor a physical branching ratio."
        ),
    }


def main():
    digests = {}

    def read(path):
        raw = (ROOT / path).read_bytes()
        digests[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    pool = read("manifests/v4_radical_splits_v1.json")
    sweep = read("docs/evidence/v4_0_be_ablation_and_gad_sweep.json")
    runs = read("docs/evidence/v4_1_seven_arm_online.json")
    bundle = read("docs/evidence/v4_2_crn_dft_and_optts_replay.json")
    audit = read("docs/evidence/v4_2_decoded_v4blind_gpu4pyscf.json")
    out = {
        "reviewer": "6.3astra", "reviewed_commit": BASE, "sha256_inputs": digests,
        "scope": "Post hoc compact-archive checks. No new training or DFT. No changes to verdicts.",
        "sweep": survey(sweep), "K4": compare_arms(pool, runs, audit),
        "network": crn_check(bundle),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
