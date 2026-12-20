"""Offline mock unit tests for Issue #11 (V3-1) training, evaluation, and blinded queue export scripts.

Runs strictly on CPU with ``--oracle mock`` and ``--skip-g0-check`` (except the explicit G0-guard test).
Spends 0 real ``tblite`` and 0 DFT calls.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.archive

torch = pytest.importorskip("torch")

from rxnrlvr.data import ReactionRecord, save_records_npz
from rxnrlvr.geometry import kabsch_rmsd
from rxnrlvr.models.flow import ConservedSaddleConfig, ConservedSaddleFlow
from rxnrlvr.rlvr.trainer import (
    ALL_STATUS_KEYS,
    PhysicsSearchEliteBuffer,
    file_sha256,
    save_checkpoint,
)
from rxnrlvr.verifier.saddle import VerificationResult

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "archive" / "v3" / "v3_1_train_arm.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "archive" / "v3" / "v3_1_eval_and_export_blind_queue.py"


def _load_script_module(path: Path, mod_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def train_mod() -> ModuleType:
    return _load_script_module(TRAIN_SCRIPT, "v3_1_train_arm_under_test")


@pytest.fixture(scope="module")
def eval_mod() -> ModuleType:
    return _load_script_module(EVAL_SCRIPT, "v3_1_eval_and_export_under_test")


def _make_tiny_records(*, include_targets: bool = False) -> list[ReactionRecord]:
    # Two small 4-atom and 5-atom molecules with explicit charge and open-shell uhf=1.
    z0 = np.array([6, 1, 1, 1], dtype=np.int32)
    r0 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.08, 0.0, 0.0],
            [-0.54, 0.935, 0.0],
            [-0.54, -0.935, 0.0],
        ],
        dtype=np.float64,
    )
    r0 -= r0.mean(axis=0, keepdims=True)
    p0 = r0.copy()
    p0[1, 0] += 1.45
    p0 -= p0.mean(axis=0, keepdims=True)
    ts0 = 0.5 * (r0 + p0)
    ts0 -= ts0.mean(axis=0, keepdims=True)

    z1 = np.array([6, 8, 1, 1, 1], dtype=np.int32)
    r1 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.38, 0.0, 0.0],
            [-0.45, 0.98, 0.0],
            [-0.45, -0.98, 0.0],
            [1.90, 0.80, 0.0],
        ],
        dtype=np.float64,
    )
    r1 -= r1.mean(axis=0, keepdims=True)
    p1 = r1.copy()
    p1[4] += np.array([1.2, 0.8, 0.0])
    p1 -= p1.mean(axis=0, keepdims=True)
    ts1 = 0.5 * (r1 + p1)
    ts1 -= ts1.mean(axis=0, keepdims=True)

    recs = []
    for rid, z, r_c, ts_c, p_c, formula in (
        ("rxn_000", z0, r0, ts0, p0, "CH3"),
        ("rxn_001", z1, r1, ts1, p1, "CH3O"),
    ):
        rec = ReactionRecord(
            reaction_id=rid,
            dataset="unit_mock",
            atomic_numbers=z,
            r_coords_ang=r_c,
            charge=0.0,
            uhf=1,
            p_coords_ang=p_c if include_targets else None,
            ts_coords_ang=ts_c if include_targets else None,
            ref_barrier_fwd_kcal=18.5 if include_targets else None,
            formula=formula,
            parent_group=f"pg_{rid}",
        )
        rec.ensure_reactant_metadata()
        recs.append(rec)
    return recs


@pytest.fixture()
def v3_fixtures(tmp_path: Path) -> dict[str, Any]:
    torch.manual_seed(7)
    base_cfg = ConservedSaddleConfig(
        mode="single_ended",
        hidden_dim=32,
        vec_dim=16,
        edge_dim=16,
        n_layers=2,
        n_rbf=8,
        n_rbf_endpoint=8,
        r_cut=5.0,
        predict_mode=False,
        factorized_event=False,
    )
    base_model = ConservedSaddleFlow(base_cfg)
    sft_ckpt = tmp_path / "se3d_tiny.pt"
    save_checkpoint(sft_ckpt, base_model, metadata={"step": 100})

    d1_cfg = ConservedSaddleConfig(
        mode="single_ended",
        hidden_dim=32,
        vec_dim=16,
        edge_dim=16,
        n_layers=2,
        n_rbf=8,
        n_rbf_endpoint=8,
        r_cut=5.0,
        predict_mode=True,
        mode_loss_weight=0.25,
        factorized_event=False,
    )
    d1_model = ConservedSaddleFlow(d1_cfg)
    d1_ckpt = tmp_path / "d1_tiny.pt"
    save_checkpoint(d1_ckpt, d1_model, metadata={"step": 200})

    f_cfg = ConservedSaddleConfig(
        mode="single_ended",
        hidden_dim=32,
        vec_dim=16,
        edge_dim=16,
        n_layers=2,
        n_rbf=8,
        n_rbf_endpoint=8,
        r_cut=5.0,
        predict_mode=True,
        mode_loss_weight=0.25,
        factorized_event=True,
    )
    f_model = ConservedSaddleFlow(f_cfg)
    f_ckpt = tmp_path / "f_tiny.pt"
    save_checkpoint(f_ckpt, f_model, metadata={"step": 200})

    se_recs = _make_tiny_records(include_targets=False)
    labeled_recs = _make_tiny_records(include_targets=True)
    train_npz = tmp_path / "world_b_se.npz"
    dev_npz = tmp_path / "dev_se.npz"
    blind_npz = tmp_path / "v3_radical_blind_test.npz"
    labeled_npz = tmp_path / "labeled_leaky.npz"
    save_records_npz(se_recs, train_npz, single_ended_only=True, require_unimolecular=False)
    save_records_npz(se_recs, dev_npz, single_ended_only=True, require_unimolecular=False)
    save_records_npz(se_recs, blind_npz, single_ended_only=True, require_unimolecular=False)
    save_records_npz(labeled_recs, labeled_npz, single_ended_only=False, require_unimolecular=False)

    # Frozen PhysicsSearchEliteBuffer with 2 entries at different discovery call counts (for cutoff tests).
    buf = PhysicsSearchEliteBuffer()
    for rec, lrec, disc_calls, ckey in (
        (se_recs[0], labeled_recs[0], 10_000, "chan_aaa111222333444"),
        (se_recs[1], labeled_recs[1], 25_000, "chan_bbb111222333444"),
    ):
        n = rec.n_atoms
        assert rec.b_r is not None
        assert lrec.ts_coords_ang is not None
        # Valid BE-conserving product matrix (break bond 0-1 by 1, add 1 electron to diagonal of 0 and 1).
        b_p = np.asarray(rec.b_r, dtype=np.float64).copy()
        if b_p[0, 1] >= 1.0:
            b_p[0, 1] -= 1.0
            b_p[1, 0] -= 1.0
            b_p[0, 0] += 1.0
            b_p[1, 1] += 1.0
        v_mw = np.zeros((n, 3), dtype=np.float64)
        v_mw[0, 0] = -1.0
        v_mw[1, 0] = 1.0
        v_mw /= np.linalg.norm(v_mw)
        ver = VerificationResult(
            status="verified_one_R",
            converged=True,
            energy_eh=-39.5,
            barrier_fwd_kcal=22.4,
            barrier_rev_kcal=8.1,
            grad_rms_eh_bohr=1.0e-4,
            grad_max_eh_bohr=2.0e-4,
            min_dist_ang=1.05,
            nu1_cm1=-620.0,
            nu2_cm1=145.0,
            n_imag=1,
            is_index1_saddle=True,
            v1_cart_unit=v_mw.copy(),
            irc_label="one_R",
            irc_connected=True,
            irc_score=1.0,
            channel_key=ckey,
            channel_display="C-H_cleave",
            x_p_irc_ang=lrec.p_coords_ang,
            b_p_irc=b_p.astype(np.float32),
            spin_contamination=0.01,
            reward=1.35,
            reward_components={"total": 1.35},
            n_oracle_evals=40,
            v1_mw_unit=v_mw.copy(),
        )
        ok, reason = buf.admit(
            rec,
            lrec.ts_coords_ang,
            ver,
            source="gad",
            search_cost_evals=40,
            discovered_at_oracle_calls=disc_calls,
            mode_vec_mw=v_mw,
        )
        assert ok, f"Failed to seed elite buffer: {reason}"
    buf_path = tmp_path / "frozen_elites.npz"
    buf.save(buf_path)

    return {
        "tmp_path": tmp_path,
        "sft_ckpt": sft_ckpt,
        "d1_ckpt": d1_ckpt,
        "f_ckpt": f_ckpt,
        "train_npz": train_npz,
        "dev_npz": dev_npz,
        "blind_npz": blind_npz,
        "labeled_npz": labeled_npz,
        "buf_path": buf_path,
        "se_recs": se_recs,
    }


def _valid_pilot(*, abort_stage: bool = False) -> dict[str, Any]:
    return {
        "stages": {
            "fd": {"pass": True, "capability_aborted": False, "budget_exhausted": False, "max_abs_err_eh_bohr": 1.0e-7},
            "hessian": {"analytic_2cm1_gate_pass": True, "capability_aborted": abort_stage, "budget_exhausted": False},
            "cost_pilot": {"n_attempted": 3, "n_passed": 3, "capability_aborted": False, "budget_exhausted": False},
        }
    }


def _write_g0_files(base: Path, *, data_pass: bool = True, abort_stage: bool = False, dry_run: bool = False) -> tuple[Path, Path, Path]:
    base.mkdir(parents=True, exist_ok=True)
    m = base / "manifest.json"
    p1 = base / "pilot_g4p.json"
    p2 = base / "pilot_gqc.json"
    m.write_text(
        json.dumps(
            {
                "gate_v3_g0_data_pass": data_pass,
                "dry_run": dry_run,
                "four_way_zero_overlap_audit": {"zero_leakage_pass": True},
            }
        ),
        encoding="utf-8",
    )
    p1.write_text(json.dumps(_valid_pilot(abort_stage=False)), encoding="utf-8")
    p2.write_text(json.dumps(_valid_pilot(abort_stage=abort_stage)), encoding="utf-8")
    return m, p1, p2


@pytest.mark.parametrize("arm", ["A", "B", "C", "D", "D0", "D1", "E", "F0", "F"])
def test_train_dry_run_all_arms(train_mod: ModuleType, v3_fixtures: dict[str, Any], arm: str, capsys: Any) -> None:
    argv = [
        "--arm", arm,
        "--device", "cpu",
        "--oracle", "mock",
        "--init-ckpt", str(v3_fixtures["sft_ckpt"]),
        "--train-npz", str(v3_fixtures["train_npz"]),
        "--skip-g0-check",
        "--dry-run",
    ]
    if arm in {"D0", "F0"}:
        argv += ["--offline-buffer", str(v3_fixtures["buf_path"])]
    rc = train_mod.run(argv)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry_run_ok"
    assert out["oracle_calls_used"] == 0
    assert out["dft_calls_used"] == 0
    assert out["arm"] == ("D1" if arm == "D" else arm)


@pytest.mark.parametrize(
    "bad_oracle",
    ["gpu4pyscf", "pyscf", "pyscf_dft", "hybrid_dft", "generativeqc", "gqc", "track_a", "track_b", "aimnet2"],
)
def test_reject_dft_oracles(train_mod: ModuleType, eval_mod: ModuleType, bad_oracle: str) -> None:
    with pytest.raises(ValueError, match="DFT|auditor|forbids"):
        train_mod.validate_online_oracle_name(bad_oracle)
    with pytest.raises(ValueError, match="DFT|auditor|forbids"):
        eval_mod.validate_online_oracle_name(bad_oracle)


def test_reject_non_single_ended_npz(train_mod: ModuleType, eval_mod: ModuleType, v3_fixtures: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        train_mod.run(
            [
                "--arm", "B",
                "--device", "cpu",
                "--oracle", "mock",
                "--init-ckpt", str(v3_fixtures["sft_ckpt"]),
                "--train-npz", str(v3_fixtures["labeled_npz"]),
                "--skip-g0-check",
                "--dry-run",
            ]
        )
    with pytest.raises(ValueError):
        eval_mod.run(
            [
                "--mode", "world_c",
                "--device", "cpu",
                "--oracle", "mock",
                "--blind-npz", str(v3_fixtures["labeled_npz"]),
                "--arm-ckpt", f"A:{v3_fixtures['sft_ckpt']}",
                "--skip-g0-check",
            ]
        )


def test_g0_guard_enforced_when_not_skipped(train_mod: ModuleType, eval_mod: ModuleType, v3_fixtures: dict[str, Any]) -> None:
    tmp = v3_fixtures["tmp_path"]
    missing = tmp / "does_not_exist.json"
    with pytest.raises(RuntimeError, match="Gate V3-G0 pre-check FAILED"):
        train_mod.run(
            [
                "--arm", "A",
                "--device", "cpu",
                "--oracle", "mock",
                "--init-ckpt", str(v3_fixtures["sft_ckpt"]),
                "--train-npz", str(v3_fixtures["train_npz"]),
                "--g0-manifest", str(missing),
                "--g0-pilot-gpu4pyscf", str(missing),
                "--g0-pilot-generativeqc", str(missing),
                "--dry-run",
            ]
        )

    m_bad, p1, p2_ok = _write_g0_files(tmp / "g0_bad_data", data_pass=False, abort_stage=False)
    with pytest.raises(RuntimeError, match="gate_v3_g0_data_pass"):
        train_mod.verify_gate_v3_g0_passed(
            manifest_path=m_bad, pilot_gpu4pyscf_path=p1, pilot_generativeqc_path=p2_ok
        )

    m_dry, p1_d, p2_d = _write_g0_files(tmp / "g0_dry", dry_run=True)
    with pytest.raises(RuntimeError, match="dry_run"):
        train_mod.verify_gate_v3_g0_passed(manifest_path=m_dry, pilot_gpu4pyscf_path=p1_d, pilot_generativeqc_path=p2_d)

    # Legacy integer 1 flags must fail closed on dry_run, budget_exhausted, and capability_aborted (#93/#95).
    m_i1, p1_i1, p2_i1 = _write_g0_files(tmp / "g0_int1")
    for flag_key in ("budget_exhausted", "capability_aborted"):
        pd = _valid_pilot()
        pd["stages"]["cost_pilot"][flag_key] = 1
        p1_i1.write_text(json.dumps(pd), encoding="utf-8")
        for mod in (train_mod, eval_mod):
            with pytest.raises(RuntimeError, match=flag_key):
                mod.verify_gate_v3_g0_passed(manifest_path=m_i1, pilot_gpu4pyscf_path=p1_i1, pilot_generativeqc_path=p2_i1)
    p1_i1.write_text(json.dumps(_valid_pilot()), encoding="utf-8")
    md_i1 = json.loads(m_i1.read_text(encoding="utf-8"))
    md_i1["dry_run"] = 1
    m_i1.write_text(json.dumps(md_i1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="dry_run"):
        train_mod.verify_gate_v3_g0_passed(manifest_path=m_i1, pilot_gpu4pyscf_path=p1_i1, pilot_generativeqc_path=p2_i1)

    m_ok, p1_ok, p2_ab = _write_g0_files(tmp / "g0_bad_abort", data_pass=True, abort_stage=True)
    with pytest.raises(RuntimeError, match="capability_aborted"):
        eval_mod.verify_gate_v3_g0_passed(
            manifest_path=m_ok, pilot_gpu4pyscf_path=p1_ok, pilot_generativeqc_path=p2_ab
        )

    # Failed fd, missing cost_pilot, n_passed=0, failed hessian, and failed zero_leakage_pass all rejected.
    m_f, p1_f, p2_f = _write_g0_files(tmp / "g0_bad_stages")
    p1_data = _valid_pilot()
    p1_data["stages"]["fd"]["pass"] = False
    p1_f.write_text(json.dumps(p1_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="fd"):
        train_mod.verify_gate_v3_g0_passed(manifest_path=m_f, pilot_gpu4pyscf_path=p1_f, pilot_generativeqc_path=p2_f)

    p1_data = _valid_pilot()
    p1_data["stages"]["cost_pilot"]["n_passed"] = 0
    p1_f.write_text(json.dumps(p1_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="cost_pilot"):
        eval_mod.verify_gate_v3_g0_passed(manifest_path=m_f, pilot_gpu4pyscf_path=p1_f, pilot_generativeqc_path=p2_f)

    p1_data = _valid_pilot()
    del p1_data["stages"]["hessian"]
    p1_f.write_text(json.dumps(p1_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required stage 'hessian'"):
        train_mod.verify_gate_v3_g0_passed(manifest_path=m_f, pilot_gpu4pyscf_path=p1_f, pilot_generativeqc_path=p2_f)

    # Lanczos fallback passes when analytic_2cm1_gate_pass is False and all lanczos_checks pass.
    p1_data = _valid_pilot()
    p1_data["stages"]["hessian"] = {"analytic_2cm1_gate_pass": False, "lanczos_checks": [{"passes_5cm1_gate": True}]}
    p1_f.write_text(json.dumps(p1_data), encoding="utf-8")
    assert train_mod.verify_gate_v3_g0_passed(manifest_path=m_f, pilot_gpu4pyscf_path=p1_f, pilot_generativeqc_path=p2_f)["passed"] is True

    m_data = json.loads(m_f.read_text(encoding="utf-8"))
    m_data["four_way_zero_overlap_audit"]["zero_leakage_pass"] = False
    m_f.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="zero_leakage_pass"):
        train_mod.verify_gate_v3_g0_passed(manifest_path=m_f, pilot_gpu4pyscf_path=p1_f, pilot_generativeqc_path=p2_f)

    mg, pg1, pg2 = _write_g0_files(tmp / "g0_good", data_pass=True, abort_stage=False)
    info = train_mod.verify_gate_v3_g0_passed(manifest_path=mg, pilot_gpu4pyscf_path=pg1, pilot_generativeqc_path=pg2)
    assert info["passed"] is True
    assert len(info["manifest_sha256"]) == 64


def test_tiny_end_to_end_arms_A_D1_D0_F0_F(train_mod: ModuleType, v3_fixtures: dict[str, Any]) -> None:
    tmp = v3_fixtures["tmp_path"]
    sft = v3_fixtures["sft_ckpt"]
    sft_sha = file_sha256(sft)
    train_npz = v3_fixtures["train_npz"]
    buf_path = v3_fixtures["buf_path"]
    runs = tmp / "runs_v3_1"

    # Arm A: 0 oracle calls, exact SHA-256 copy.
    out_a = runs / "arm_A"
    assert train_mod.run([
        "--arm", "A", "--device", "cpu", "--oracle", "mock",
        "--init-ckpt", str(sft), "--out-dir", str(out_a), "--skip-g0-check",
    ]) == 0
    sum_a = json.loads((out_a / "arm_A_summary.json").read_text())
    assert sum_a["oracle_calls_used"] == 0
    assert sum_a["dft_calls_used"] == 0
    assert sum_a["final_checkpoint_sha256"] == sft_sha
    assert file_sha256(out_a / "ckpt_0k.pt") == sft_sha
    assert file_sha256(out_a / "ckpt_final.pt") == sft_sha

    # Arm D1 online: saves final ckpt, milestone ckpt, and elite_buffer_final.npz; af_pos == 0.0.
    out_d1 = runs / "arm_D1"
    assert train_mod.run([
        "--arm", "D1", "--mode", "online", "--device", "cpu", "--oracle", "mock",
        "--init-ckpt", str(sft), "--train-npz", str(train_npz), "--out-dir", str(out_d1),
        "--max-oracle-calls", "400", "--milestones", "1", "400",
        "--rl-iterations", "2", "--rxns-per-iter", "1", "--group-size", "2",
        "--sde-steps", "2", "--gad-top-k", "1", "--gad-steps", "2",
        "--n-lanczos", "2", "--irc-steps", "2", "--skip-g0-check",
    ]) == 0
    sum_d1 = json.loads((out_d1 / "arm_D1_summary.json").read_text())
    assert sum_d1["dft_calls_used"] == 0
    assert sum_d1["all_fail_non_one_r_pos_adv_frac"] == 0.0
    assert sum_d1["oracle_calls_used"] <= 400
    assert set(sum_d1["cumulative_status_counts"].keys()) == set(ALL_STATUS_KEYS)
    assert (out_d1 / "ckpt_final.pt").is_file()
    assert (out_d1 / "elite_buffer_final.npz").is_file()
    assert len(sum_d1["milestone_checkpoints"]) >= 1
    assert Path(sum_d1["milestone_checkpoints"][0]["path"]).is_file()

    # Arm D0 offline with cutoff=15000 (0 oracle calls; only 1st buffer entry <= 15000).
    out_d0 = runs / "arm_D0"
    assert train_mod.run([
        "--arm", "D0", "--mode", "offline", "--device", "cpu", "--oracle", "mock",
        "--init-ckpt", str(sft), "--offline-buffer", str(buf_path),
        "--offline-cutoff-calls", "15000", "--offline-steps", "2", "--offline-eval-every", "1",
        "--tag", "15k", "--out-dir", str(out_d0), "--skip-g0-check",
    ]) == 0
    sum_d0 = json.loads((out_d0 / "arm_D0_15k_summary.json").read_text())
    assert sum_d0["oracle_calls_used"] == 0
    assert sum_d0["dft_calls_used"] == 0
    assert (out_d0 / "ckpt_15k_final.pt").is_file()

    # Arm F0 offline (0 oracle calls, factorized event supervised).
    out_f0 = runs / "arm_F0"
    assert train_mod.run([
        "--arm", "F0", "--mode", "offline", "--device", "cpu", "--oracle", "mock",
        "--init-ckpt", str(sft), "--offline-buffer", str(buf_path),
        "--offline-steps", "2", "--offline-eval-every", "1",
        "--out-dir", str(out_f0), "--skip-g0-check",
    ]) == 0
    sum_f0 = json.loads((out_f0 / "arm_F0_summary.json").read_text())
    assert sum_f0["oracle_calls_used"] == 0
    assert sum_f0["dft_calls_used"] == 0
    assert (out_f0 / "ckpt_final.pt").is_file()

    # Arm F online (factorized event-level GRPO).
    out_f = runs / "arm_F"
    assert train_mod.run([
        "--arm", "F", "--mode", "online", "--device", "cpu", "--oracle", "mock",
        "--init-ckpt", str(sft), "--train-npz", str(train_npz), "--out-dir", str(out_f),
        "--max-oracle-calls", "400", "--milestones", "1",
        "--rl-iterations", "1", "--rxns-per-iter", "1", "--group-size", "2",
        "--sde-steps", "2", "--gad-top-k", "1", "--gad-steps", "2",
        "--n-lanczos", "2", "--irc-steps", "2", "--skip-g0-check",
    ]) == 0
    sum_f = json.loads((out_f / "arm_F_summary.json").read_text())
    assert sum_f["dft_calls_used"] == 0
    assert sum_f["all_fail_non_one_r_pos_adv_frac"] == 0.0
    assert sum_f["oracle_calls_used"] <= 400
    assert sum_f["model_config"]["factorized_event"] is True
    assert (out_f / "ckpt_final.pt").is_file()


def test_eval_dev_curve_fixed_x0_and_world_c_resume(eval_mod: ModuleType, v3_fixtures: dict[str, Any]) -> None:
    tmp = v3_fixtures["tmp_path"]
    sft = v3_fixtures["sft_ckpt"]
    d1 = v3_fixtures["d1_ckpt"]
    f_ck = v3_fixtures["f_ckpt"]
    dev_npz = v3_fixtures["dev_npz"]
    blind_npz = v3_fixtures["blind_npz"]

    # dev_curve refuses blind_test filename.
    with pytest.raises(ValueError, match="blind-test"):
        eval_mod.run([
            "--mode", "dev_curve", "--device", "cpu", "--oracle", "mock",
            "--dev-npz", str(blind_npz), "--ckpt-spec", f"A:0k:{sft}", "--skip-g0-check",
        ])

    # dev_curve runs cleanly on dev_npz.
    dev_out = tmp / "eval_dev"
    assert eval_mod.run([
        "--mode", "dev_curve", "--device", "cpu", "--oracle", "mock",
        "--dev-npz", str(dev_npz),
        "--ckpt-spec", f"A:0k:{sft}",
        "--ckpt-spec", f"D1:15k:{d1}",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "500",
        "--out-dir", str(dev_out), "--skip-g0-check",
    ]) == 0
    dev_sum = json.loads((dev_out / "v3_1_dev_curve.json").read_text())
    assert dev_sum["dft_calls_used"] == 0
    assert dev_sum["total_oracle_calls"] <= 500
    assert len(dev_sum["entries"]) == 2
    assert set(dev_sum["entries"][0]["metrics_by_k"]["K=2"]["status_counts"].keys()) == set(ALL_STATUS_KEYS)

    # fixed_x0 runs cleanly with perturb or sft.
    fx_out = tmp / "eval_fx"
    assert eval_mod.run([
        "--mode", "fixed_x0", "--device", "cpu", "--oracle", "mock",
        "--dev-npz", str(dev_npz), "--d1-ckpt", str(d1), "--sft-ckpt", str(sft),
        "--x0-source", "sft", "--n-ode-steps", "2", "--gad-steps", "2",
        "--n-lanczos", "2", "--irc-steps", "2",
        "--out-dir", str(fx_out), "--skip-g0-check",
    ]) == 0
    fx_sum = json.loads((fx_out / "v3_1_fixed_x0_control.json").read_text())
    assert fx_sum["dft_calls_used"] == 0
    assert (fx_out / "v3_1_fixed_x0_coords.json").is_file()
    assert len(fx_sum["frozen_x0_sha256"]) == 64

    # world_c runs with strict total cap + --include-segad + incremental files, then --resume skips A.
    wc_out = tmp / "eval_wc"
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz),
        "--arm-ckpt", f"A:{sft}",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "600",
        "--out-dir", str(wc_out), "--skip-g0-check",
    ]) == 0
    assert (wc_out / "world_c_arm_A.json").is_file()

    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz),
        "--arm-ckpt", f"A:{sft}",
        "--arm-ckpt", f"D1:{d1}",
        "--arm-ckpt", f"F:{f_ck}",
        "--include-segad", "--segad-trials", "2",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "600",
        "--resume", "--out-dir", str(wc_out), "--skip-g0-check",
    ]) == 0
    wc_sum = json.loads((wc_out / "v3_1_world_c_summary.json").read_text())
    assert wc_sum["dft_calls_used"] == 0
    assert wc_sum["total_oracle_calls"] <= 600
    assert "A" in wc_sum["resumed_arms"]
    assert set(wc_sum["arm_order"]) == {"A", "D1", "F", "Classical_SE_GAD"}
    assert wc_sum["arms"]["F"]["is_factorized"] is True
    assert wc_sum["arms"]["F"]["metrics_by_k"]["K=2"]["policy_event_entropy_nats"] is not None
    assert "D1" in wc_sum["paired_vs_A"]
    assert (wc_out / "world_c_arm_Classical_SE_GAD.json").is_file()


def test_export_queue_clustering_blinding_bijection_and_evidence(
    eval_mod: ModuleType, tmp_path: Path
) -> None:
    z = [6, 1, 1, 1]
    r_coords = np.array(
        [[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.93, 0.0], [-0.54, -0.93, 0.15]], dtype=np.float64
    )
    b_r = np.zeros((4, 4), dtype=np.float64)
    ts_base = r_coords.copy()
    ts_base[1, 0] += 0.72

    # Proper 3D rotation matrix (det = +1) + translation + tiny 0.005 Å jitter -> RMSD << 0.05 Å.
    theta = 0.87
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ts_rot_trans = (ts_base @ rot.T) + np.array([3.4, -2.1, 7.8]) + 0.002
    assert kabsch_rmsd(ts_rot_trans, ts_base) < 0.05

    # Distinct conformer with RMSD >= 0.05 Å (should stay separate even on same reactant & channel!).
    ts_conf2 = ts_base.copy()
    ts_conf2[3, 2] += 0.65
    assert kabsch_rmsd(ts_conf2, ts_base) >= 0.05

    def _cand(
        arm: str,
        rid: str,
        ckey: str,
        ts: np.ndarray,
        k_idx: int,
        grad_rms: float,
        barrier: float,
        p_rank: int = 0,
    ) -> dict[str, Any]:
        return {
            "arm": arm,
            "reactant_id": rid,
            "atomic_numbers": z,
            "charge": 0.0,
            "uhf": 1,
            "r_coords_ang": r_coords.tolist(),
            "ts_coords_ang": ts.tolist(),
            "b_r": b_r.tolist(),
            "canonical_channel_key": ckey,
            "channel_display": "C-H_break",
            "b_p_discovered": b_r.tolist(),
            "v1_mw_unit": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "v1_cart_unit": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "gfn2_barrier_fwd_kcal": barrier,
            "gfn2_barrier_rev_kcal": 5.0,
            "gfn2_energy_eh": -39.1,
            "gfn2_nu1_cm1": -580.0,
            "gfn2_nu2_cm1": 120.0,
            "gfn2_grad_rms_eh_bohr": grad_rms,
            "gfn2_grad_max_eh_bohr": grad_rms * 2.0,
            "gfn2_spin_contamination": 0.02,
            "k_index": k_idx,
            "parent_rank": p_rank,
            "search_cost_evals": 35,
        }

    wc_dir = tmp_path / "wc"
    wc_dir.mkdir()
    arm_a_cands = [
        _cand("A", "rxn_000", "chan_0011223344556677", ts_base, k_idx=2, grad_rms=5.0e-4, barrier=20.0),
    ]
    arm_d1_cands = [
        # Duplicate of A's TS under rigid rotation+translation with tighter grad_rms & earlier k_idx=0!
        _cand("D1", "rxn_000", "chan_0011223344556677", ts_rot_trans, k_idx=0, grad_rms=1.0e-4, barrier=20.0, p_rank=0),
        # Same reactant + channel, different conformer (RMSD >= 0.05 Å) -> separate cluster!
        _cand("D1", "rxn_000", "chan_0011223344556677", ts_conf2, k_idx=1, grad_rms=2.0e-4, barrier=24.0, p_rank=1),
        # Different channel -> separate cluster!
        _cand("D1", "rxn_000", "chan_8899aabbccddeeff", ts_base, k_idx=0, grad_rms=2.0e-4, barrier=26.0, p_rank=2),
    ]
    arm_segad_cands = [
        # Third duplicate in cluster 1 + different reactant cluster!
        _cand("Classical_SE_GAD", "rxn_000", "chan_0011223344556677", ts_base, k_idx=3, grad_rms=8.0e-4, barrier=20.0),
        _cand("Classical_SE_GAD", "rxn_001", "chan_0011223344556677", ts_base, k_idx=1, grad_rms=3.0e-4, barrier=19.0),
    ]
    for arm_name, cands in (("A", arm_a_cands), ("D1", arm_d1_cands), ("Classical_SE_GAD", arm_segad_cands)):
        (wc_dir / f"world_c_arm_{arm_name}.json").write_text(
            json.dumps(
                {
                    "schema": "rxnrlvr-v3-1-world-c-arm/v1",
                    "arm": arm_name,
                    "blind_npz_sha256": "deadbeef" * 8,
                    "candidates": cands,
                }
            ),
            encoding="utf-8",
        )
    (wc_dir / "v3_1_world_c_summary.json").write_text(
        json.dumps({"schema": "rxnrlvr-v3-1-world-c-summary/v1", "total_oracle_calls": 123, "dft_calls_used": 0, "arms": {}, "paired_vs_A": {}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "exported"
    ev_path = tmp_path / "evidence.json"
    assert eval_mod.run([
        "--mode", "export_queue",
        "--world-c-dir", str(wc_dir),
        "--out-dir", str(out_dir),
        "--rmsd-tol-ang", "0.05",
        "--shuffle-seed", "99",
        "--out-evidence", str(ev_path),
    ]) == 0

    anon_p = out_dir / "v3_1_blind_dft_queue_anon.json"
    map_p = out_dir / "v3_1_arm_mapping_key.json"
    sum_p = out_dir / "v3_1_export_summary.json"
    anon_raw = anon_p.read_text(encoding="utf-8")
    anon = json.loads(anon_raw)
    mkey = json.loads(map_p.read_text(encoding="utf-8"))
    esum = json.loads(sum_p.read_text(encoding="utf-8"))

    # 6 raw -> 4 unique (3 merged into cluster 1, 1 conformer2, 1 diff channel, 1 diff reactant).
    assert esum["n_raw_candidates"] == 6
    assert esum["n_unique_candidates"] == 4
    assert anon["n_candidates"] == 4
    assert mkey["n_unique_candidates"] == 4
    assert abs(esum["dedup_ratio"] - 1.5) < 1.0e-12

    # Verified SHA-256s.
    anon_sha = hashlib.sha256(anon_p.read_bytes()).hexdigest()
    map_sha = hashlib.sha256(map_p.read_bytes()).hexdigest()
    assert mkey["anon_queue_sha256"] == anon_sha
    assert esum["anon_queue_sha256"] == anon_sha
    assert esum["mapping_key_sha256"] == map_sha

    # Exact bijection between anon UUIDs and mapping key, and total member count == 6.
    anon_uuids = {c["candidate_uuid"] for c in anon["candidates"]}
    map_uuids = set(mkey["uuid_to_members"].keys())
    assert anon_uuids == map_uuids
    assert len(anon_uuids) == 4
    assert sum(len(v) for v in mkey["uuid_to_members"].values()) == 6

    # Merged cluster chose tightest grad_rms (1e-4) and k_min_first_seen == 1 (0-based k_index=0 -> 1).
    merged_uuids = [u for u, ms in mkey["uuid_to_members"].items() if len(ms) == 3]
    assert len(merged_uuids) == 1
    mu = merged_uuids[0]
    mc = next(c for c in anon["candidates"] if c["candidate_uuid"] == mu)
    assert mc["k_min_first_seen"] == 1
    assert abs(mc["gfn2_grad_rms_eh_bohr"] - 1.0e-4) < 1.0e-12
    assert {m["arm"] for m in mkey["uuid_to_members"][mu]} == {"A", "D1", "Classical_SE_GAD"}

    # Zero arm/method label substrings in raw anonymous JSON text.
    raw_l = anon_raw.lower()
    for forbidden in ("classical_se_gad", "segad", "se_gad", "frozen_sft", "pure_grpo", "arm_a", "arm_d1", "grpo", "distill", "factorized", "rxnrlvr"):
        assert forbidden not in raw_l, f"Leaked {forbidden!r} into anon JSON"
    for c_sent in ("D1", "D0", "F0", "Classical_SE_GAD", '"arm"'):
        assert c_sent not in anon_raw

    # Blinding assertion MUST fail if an arm label is intentionally injected.
    tainted = json.loads(anon_raw)
    tainted["candidates"][0]["channel_display"] = "from_D1_run"
    with pytest.raises(AssertionError, match="Blind queue assertion FAILED"):
        eval_mod.assert_queue_json_blinded(tainted, observed_arm_labels={"A", "D1"})

    tainted_key = json.loads(anon_raw)
    tainted_key["candidates"][0]["source_arm"] = "X"
    with pytest.raises(AssertionError, match="Blind queue assertion FAILED"):
        eval_mod.assert_queue_json_blinded(tainted_key)

    # Evidence assembly contains aggregate counts & SHAs, zero DFT calls, and NOT the sealed uuid_to_members.
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev["total_oracle_calls_accounting"]["world_c_calls"] == 123
    assert ev["total_oracle_calls_accounting"]["total_dft_calls"] == 0
    assert ev["blind_queue_export"]["anon_queue_sha256"] == anon_sha
    assert "uuid_to_members" not in ev_path.read_text(encoding="utf-8")

    # Arm-label invariance: renaming all arms yields byte-identical anonymized queue.
    renamed = []
    remap = {"A": "Q_ONE", "D1": "Q_TWO", "Classical_SE_GAD": "Q_THREE"}
    for c in arm_a_cands + arm_d1_cands + arm_segad_cands:
        cc = dict(c)
        cc["arm"] = remap[c["arm"]]
        renamed.append(cc)
    anon_renamed, _, _ = eval_mod.cluster_and_blind_candidates(list(reversed(renamed)), rmsd_tol_ang=0.05, shuffle_seed=99)
    assert anon_renamed == anon

    # Exact-tie rotated identical geometries are invariant to input order reversal.
    tie_a = _cand("A", "rxn_000", "chan_0011223344556677", ts_base, k_idx=0, grad_rms=1.0e-4, barrier=20.0)
    tie_b = _cand("D1", "rxn_000", "chan_0011223344556677", (ts_base @ rot.T) + np.array([1.0, 2.0, 3.0]), k_idx=0, grad_rms=1.0e-4, barrier=20.0)
    a1, _, _ = eval_mod.cluster_and_blind_candidates([tie_a, tie_b], rmsd_tol_ang=0.05, shuffle_seed=7)
    a2, _, _ = eval_mod.cluster_and_blind_candidates([tie_b, tie_a], rmsd_tol_ang=0.05, shuffle_seed=7)
    assert a1 == a2

    # Mirror-image enantiomers stay separate under default SO(3) and merge under O(3).
    ts_chiral = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.3, 0.0], [0.0, 0.0, 1.5]], dtype=np.float64)
    ts_mirror = -ts_chiral
    en_a = _cand("A", "rxn_000", "chan_0011223344556677", ts_chiral, k_idx=0, grad_rms=1.0e-4, barrier=20.0)
    en_b = _cand("D1", "rxn_000", "chan_0011223344556677", ts_mirror, k_idx=0, grad_rms=1.0e-4, barrier=20.0)
    so3_q, _, _ = eval_mod.cluster_and_blind_candidates([en_a, en_b], rmsd_tol_ang=0.05, allow_improper_reflection=False)
    o3_q, _, _ = eval_mod.cluster_and_blind_candidates([en_a, en_b], rmsd_tol_ang=0.05, allow_improper_reflection=True)
    assert so3_q["n_candidates"] == 2 and so3_q["dedup_alignment_group"] == "SO(3)"
    assert o3_q["n_candidates"] == 1 and o3_q["dedup_alignment_group"] == "O(3)"

    # WL3 channel_display with hex 'f0'/'d0'/'d1' & BH9/rdb7 IDs pass; _HEX_KEY_RE prefix bypasses fail.
    wl3_cand = dict(anon["candidates"][0])
    wl3_cand["reactant_id"] = "BH9_01_1TS"
    wl3_cand["canonical_channel_key"] = "chan_d0d1f03d8ea3e5e3"
    wl3_cand["channel_display"] = "WL3:aabbccddeeff,f03d8ea3e5e3 [B=[]|F=[(1, 6)]]"
    eval_mod.assert_queue_json_blinded(
        {"schema": "blind-quantum-audit-queue/v1", "candidates": [wl3_cand]},
        observed_arm_labels={"A", "D0", "D1", "F0", "Classical_SE_GAD"},
    )
    for bad_key in ("from_d1_0011223344556677", "d0_0011223344556677"):
        bad = dict(wl3_cand, canonical_channel_key=bad_key)
        with pytest.raises(AssertionError, match="Blind queue assertion FAILED"):
            eval_mod.assert_queue_json_blinded(
                {"schema": "blind-quantum-audit-queue/v1", "candidates": [bad]},
                observed_arm_labels={"D0", "D1"},
            )
    bad_wl3 = dict(wl3_cand, channel_display="WL3:aabbccddeeff [B=from_D1|F=[]]")
    with pytest.raises(AssertionError, match="Blind queue assertion FAILED"):
        eval_mod.assert_queue_json_blinded({"schema": "blind-quantum-audit-queue/v1", "candidates": [bad_wl3]})

    # Resolved-path dedup, wrong schema, duplicate arm, mismatched blind_npz_sha256, and non-zero DFT in evidence.
    out_dedup = tmp_path / "exported_dedup"
    rel_a = wc_dir / "." / "world_c_arm_A.json"
    assert eval_mod.run([
        "--mode", "export_queue",
        "--world-c-dir", str(wc_dir),
        "--arm-eval-json", str(rel_a),
        "--out-dir", str(out_dedup),
    ]) == 0
    assert json.loads((out_dedup / "v3_1_export_summary.json").read_text())["n_raw_candidates"] == 6

    bad_dir = tmp_path / "wc_bad"
    bad_dir.mkdir()
    (bad_dir / "world_c_arm_A.json").write_text(json.dumps({"schema": "WRONG/v9", "arm": "A", "blind_npz_sha256": "aa", "candidates": []}))
    with pytest.raises(ValueError, match="Invalid schema"):
        eval_mod.run(["--mode", "export_queue", "--world-c-dir", str(bad_dir)])

    dup_dir = tmp_path / "wc_dup"
    dup_dir.mkdir()
    (dup_dir / "world_c_arm_A.json").write_text(json.dumps({"schema": "rxnrlvr-v3-1-world-c-arm/v1", "arm": "A", "blind_npz_sha256": "aa", "candidates": []}))
    (dup_dir / "world_c_arm_A_copy.json").write_text(json.dumps({"schema": "rxnrlvr-v3-1-world-c-arm/v1", "arm": "A", "blind_npz_sha256": "aa", "candidates": []}))
    with pytest.raises(ValueError, match="Duplicate arm"):
        eval_mod.run(["--mode", "export_queue", "--world-c-dir", str(dup_dir)])

    sha_dir = tmp_path / "wc_sha"
    sha_dir.mkdir()
    (sha_dir / "world_c_arm_A.json").write_text(json.dumps({"schema": "rxnrlvr-v3-1-world-c-arm/v1", "arm": "A", "blind_npz_sha256": "aa", "candidates": []}))
    (sha_dir / "world_c_arm_B.json").write_text(json.dumps({"schema": "rxnrlvr-v3-1-world-c-arm/v1", "arm": "B", "blind_npz_sha256": "bb", "candidates": []}))
    with pytest.raises(ValueError, match="Mismatched blind_npz_sha256"):
        eval_mod.run(["--mode", "export_queue", "--world-c-dir", str(sha_dir)])

    (wc_dir / "v3_1_world_c_summary.json").write_text(
        json.dumps({"schema": "rxnrlvr-v3-1-world-c-summary/v1", "total_oracle_calls": 10, "dft_calls_used": 999, "arms": {}, "paired_vs_A": {}})
    )
    with pytest.raises(AssertionError, match="Non-zero dft_calls_used"):
        eval_mod._assemble_online_evidence(
            train_runs_dir=None, dev_curve_json=None, fixed_x0_json=None, world_c_dir=wc_dir, export_summary=esum
        )


def test_review_85_regressions(
    train_mod: ModuleType, eval_mod: ModuleType, v3_fixtures: dict[str, Any]
) -> None:
    from rxnrlvr.oracles import MoleculeInput

    tmp = v3_fixtures["tmp_path"]
    sft = v3_fixtures["sft_ckpt"]
    d1 = v3_fixtures["d1_ckpt"]
    f_ck = v3_fixtures["f_ckpt"]
    blind_npz = v3_fixtures["blind_npz"]
    buf_path = v3_fixtures["buf_path"]
    se_recs = v3_fixtures["se_recs"]

    # #5: reject --mode offline on B, C, E, F.
    for arm in ("B", "C", "E", "F"):
        with pytest.raises(ValueError, match="cannot run in --mode offline"):
            train_mod.run([
                "--arm", arm, "--mode", "offline", "--device", "cpu", "--oracle", "mock",
                "--init-ckpt", str(sft), "--offline-buffer", str(buf_path), "--skip-g0-check", "--dry-run",
            ])

    # Minor: ReactantOnlyMultiMockOracle accepts `molecules=` keyword argument matching QuantumOracle.
    mol = MoleculeInput(se_recs[0].atomic_numbers, se_recs[0].r_coords_ang, charge=0.0, uhf=1)
    for mod in (train_mod, eval_mod):
        ora = mod.ReactantOnlyMultiMockOracle()
        res = ora.evaluate_batch(molecules=[mol], want_forces=False)
        assert res.calls_consumed == 1

    # Minor: Arm A in-place init_ckpt == out_dir/ckpt_final.pt does not raise SameFileError.
    same_dir = tmp / "arm_A_inplace"
    same_dir.mkdir()
    same_ckpt = same_dir / "ckpt_final.pt"
    same_ckpt.write_bytes(sft.read_bytes())
    assert train_mod.run([
        "--arm", "A", "--device", "cpu", "--oracle", "mock",
        "--init-ckpt", str(same_ckpt), "--out-dir", str(same_dir), "--skip-g0-check",
    ]) == 0
    assert (same_dir / "ckpt_0k.pt").read_bytes() == sft.read_bytes()

    # Minor: symlink to blind_test or bh9_04_external_ood rejected by dev_curve.
    sym_blind = tmp / "totally_innocent_dev.npz"
    sym_blind.symlink_to(blind_npz)
    with pytest.raises(ValueError, match="blind-test/OOD"):
        eval_mod.run([
            "--mode", "dev_curve", "--device", "cpu", "--oracle", "mock",
            "--dev-npz", str(sym_blind), "--ckpt-spec", f"A:0k:{sft}", "--skip-g0-check",
        ])

    # #7: _precompute_reactant_energies clears foreign NPZ r_energy_eh and recomputes with active oracle.
    for r in se_recs:
        r.r_energy_eh = -100.0
    ora = eval_mod.ReactantOnlyMultiMockOracle([(r.atomic_numbers, r.r_coords_ang) for r in se_recs])
    sp_n = eval_mod._precompute_reactant_energies(se_recs, ora)
    assert sp_n == len(se_recs)
    assert all(r.r_energy_eh is not None and abs(r.r_energy_eh - (-100.0)) > 1.0 for r in se_recs)

    # #7: Position-independent eval seed (D1 alone vs A + D1).
    wc_solo = tmp / "wc_solo"
    wc_pair = tmp / "wc_pair"
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"D1:{d1}",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "600",
        "--seed", "777", "--out-dir", str(wc_solo), "--skip-g0-check",
    ]) == 0
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"A:{sft}", "--arm-ckpt", f"D1:{d1}",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "600",
        "--seed", "777", "--out-dir", str(wc_pair), "--skip-g0-check",
    ]) == 0
    d1_solo = json.loads((wc_solo / "world_c_arm_D1.json").read_text())
    d1_pair = json.loads((wc_pair / "world_c_arm_D1.json").read_text())
    assert d1_solo["seed"] == d1_pair["seed"]

    # #3 & #8 & minor: persistent SP cache across partial/full resume, stale ckpt/hyperparam rejected,
    # comparable event_entropy_nats, SE-GAD db_sig=None, and equal_budget_vs_A_Kmax when segad_trials > k_max.
    wc_r = tmp / "wc_resume"
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"A:{sft}",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "1000",
        "--out-dir", str(wc_r), "--skip-g0-check",
    ]) == 0
    s1 = json.loads((wc_r / "v3_1_world_c_summary.json").read_text())
    assert s1["shared_reactant_sp_calls"] == 2
    assert s1["new_reactant_sp_calls_this_run"] == 2
    assert (wc_r / "shared_reactant_energies.json").is_file()

    # Partial resume adding F + SE-GAD (segad_trials=4 > k_max=2): SP is NOT re-charged.
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"A:{sft}", "--arm-ckpt", f"F:{f_ck}",
        "--include-segad", "--segad-trials", "4",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "1000",
        "--resume", "--out-dir", str(wc_r), "--skip-g0-check",
    ]) == 0
    s2 = json.loads((wc_r / "v3_1_world_c_summary.json").read_text())
    assert "A" in s2["resumed_arms"]
    assert s2["shared_reactant_sp_calls"] == 2
    assert s2["new_reactant_sp_calls_this_run"] == 0
    assert s2["arms"]["Classical_SE_GAD"]["metrics_by_k"]["K=2"]["event_entropy_nats"] is None
    assert s2["arms"]["Classical_SE_GAD"]["metrics_by_k"]["K=2"]["empirical_delta_b_entropy_nats"] is None
    f_k2 = s2["arms"]["F"]["metrics_by_k"]["K=2"]
    assert f_k2["event_entropy_nats"] == f_k2["empirical_delta_b_entropy_nats"]
    assert f_k2["policy_event_entropy_nats"] is not None
    assert "equal_budget_vs_A_Kmax" in s2["paired_vs_A"]["Classical_SE_GAD"]

    # Full resume preserves shared_reactant_sp_calls == 2 and total_oracle_calls.
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"A:{sft}", "--arm-ckpt", f"F:{f_ck}",
        "--include-segad", "--segad-trials", "4",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "1000",
        "--resume", "--out-dir", str(wc_r), "--skip-g0-check",
    ]) == 0
    s3 = json.loads((wc_r / "v3_1_world_c_summary.json").read_text())
    assert set(s3["resumed_arms"]) == {"A", "F", "Classical_SE_GAD"}
    assert s3["shared_reactant_sp_calls"] == 2
    assert s3["total_oracle_calls"] == s2["total_oracle_calls"]

    # Stale resume rejected when checkpoint or n_ode_steps changes.
    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"A:{d1}",
        "--k-max", "2", "--n-ode-steps", "2", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "1000",
        "--resume", "--out-dir", str(wc_r), "--skip-g0-check",
    ]) == 0
    s4 = json.loads((wc_r / "v3_1_world_c_summary.json").read_text())
    assert "A" not in s4["resumed_arms"]
    assert s4["arms"]["A"]["checkpoint_sha256"] == file_sha256(d1)

    assert eval_mod.run([
        "--mode", "world_c", "--device", "cpu", "--oracle", "mock",
        "--blind-npz", str(blind_npz), "--arm-ckpt", f"A:{d1}",
        "--k-max", "2", "--n-ode-steps", "3", "--gad-steps", "1",
        "--n-lanczos", "2", "--irc-steps", "2", "--max-oracle-calls", "1000",
        "--resume", "--out-dir", str(wc_r), "--skip-g0-check",
    ]) == 0
    s5 = json.loads((wc_r / "v3_1_world_c_summary.json").read_text())
    assert "A" not in s5["resumed_arms"]
    assert s5["arms"]["A"]["n_ode_steps"] == 3

    # Minor: _assemble_online_evidence rejects duplicate (arm, tag) training summaries.
    tr_dup = tmp / "tr_dup"
    (tr_dup / "d1").mkdir(parents=True)
    (tr_dup / "d2").mkdir(parents=True)
    stub = {"arm": "A", "tag": None, "oracle_calls_used": 0, "dft_calls_used": 0}
    (tr_dup / "d1" / "arm_A_summary.json").write_text(json.dumps(stub))
    (tr_dup / "d2" / "arm_A_summary.json").write_text(json.dumps(stub))
    with pytest.raises(ValueError, match="Duplicate training summary key"):
        eval_mod._assemble_online_evidence(
            train_runs_dir=tr_dup, dev_curve_json=None, fixed_x0_json=None, world_c_dir=None,
            export_summary={"dft_calls_used": 0},
        )
