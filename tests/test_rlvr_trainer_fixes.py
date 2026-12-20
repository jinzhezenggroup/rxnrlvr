"""Regression tests for modular RLVR split, worker kwargs/reserves, non_stationary tier,
unified anchor weight, v4_smooth novelty protection, radical RDKit mols, flow guards, and mode eval."""
from __future__ import annotations

import copy
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from rxnrlvr.data import ReactionRecord, make_synthetic_dataset  # noqa: E402
from rxnrlvr.geometry import approximate_be_from_graph, covalent_adjacency  # noqa: E402
from rxnrlvr.models.flow import (  # noqa: E402
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    collate_records,
)
from rxnrlvr.oracles import HarmonicSaddleMockOracle, MoleculeInput  # noqa: E402
import rxnrlvr.rlvr as rlvr_pkg  # noqa: E402
import rxnrlvr.rlvr.arms as rlvr_arms  # noqa: E402
import rxnrlvr.rlvr.buffer as rlvr_buffer  # noqa: E402
import rxnrlvr.rlvr.eval as rlvr_eval  # noqa: E402
import rxnrlvr.rlvr.rewards as rlvr_rewards  # noqa: E402
import rxnrlvr.rlvr.trainer as rlvr_trainer  # noqa: E402
from rxnrlvr.rlvr.metrics import be_to_rdkit_mol  # noqa: E402
from rxnrlvr.thread_env import spawn_worker_init  # noqa: E402
from rxnrlvr.verifier.saddle import (  # noqa: E402
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mk_ver(
    *,
    status: str = "verified_one_R",
    converged: bool = True,
    is_index1: bool = True,
    irc_label: str = "one_R",
    channel_key: str | None = "chan_a",
    reward: float = 1.2,
    grad_rms: float = 1.0e-3,
    grad_max: float = 2.0e-3,
    barrier_fwd: float = 20.0,
    barrier_rev: float = 22.0,
    spin_contam: float = 0.02,
    n_evals: int = 5,
    b_p_irc: np.ndarray | None = None,
    v1_mw_unit: np.ndarray | None = None,
) -> VerificationResult:
    return VerificationResult(
        status=status,
        converged=converged,
        energy_eh=-10.0,
        barrier_fwd_kcal=barrier_fwd,
        barrier_rev_kcal=barrier_rev,
        grad_rms_eh_bohr=grad_rms,
        grad_max_eh_bohr=grad_max,
        min_dist_ang=1.0,
        nu1_cm1=-600.0 if is_index1 else 100.0,
        nu2_cm1=200.0,
        n_imag=1 if is_index1 else 0,
        is_index1_saddle=is_index1,
        v1_cart_unit=None,
        irc_label=irc_label,
        irc_connected=(irc_label == "one_R"),
        irc_score=1.0 if irc_label == "one_R" else 0.0,
        channel_key=channel_key,
        channel_display=channel_key,
        x_p_irc_ang=None,
        b_p_irc=b_p_irc,
        spin_contamination=spin_contam,
        reward=reward,
        n_oracle_evals=n_evals,
        v1_mw_unit=v1_mw_unit,
    )


def _tiny_model_cfg(**overrides: Any) -> ConservedSaddleConfig:
    base = ConservedSaddleConfig(
        mode="single_ended",
        hidden_dim=16,
        vec_dim=6,
        edge_dim=12,
        n_layers=1,
        n_rbf=8,
        n_rbf_endpoint=6,
    )
    return base.with_overrides(**overrides) if overrides else base


@dataclass
class _StubBatchRes:
    converged: np.ndarray
    energies_eh: np.ndarray


class _StubOracle:
    def __init__(self, energy: float = -10.0) -> None:
        self.energy = float(energy)
        self.calls = 0

    def evaluate_batch(self, mols: list[MoleculeInput], want_forces: bool = True) -> _StubBatchRes:
        _ = want_forces
        self.calls += len(mols)
        return _StubBatchRes(
            np.ones(len(mols), dtype=bool),
            np.full(len(mols), self.energy, dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# 1. Modular split backwards compatibility & strict top-level torch-free contract
# ---------------------------------------------------------------------------
def test_modular_submodules_exports_and_torch_free_contract() -> None:
    # Backwards-compatible identity re-exports from rlvr/trainer.py and rlvr/__init__.py
    assert rlvr_arms.RLVRConfig is rlvr_arms.TrainConfig
    assert rlvr_trainer.TrainConfig is rlvr_arms.TrainConfig
    assert rlvr_trainer.RLVRConfig is rlvr_arms.TrainConfig
    assert rlvr_pkg.TrainConfig is rlvr_arms.TrainConfig
    assert rlvr_pkg.RLVRConfig is rlvr_arms.TrainConfig
    assert rlvr_trainer.make_arm_train_config is rlvr_arms.make_arm_train_config
    assert rlvr_trainer.ALL_STATUS_KEYS is rlvr_rewards.ALL_STATUS_KEYS
    assert rlvr_trainer.compute_v4_smooth_group_rewards is rlvr_rewards.compute_v4_smooth_group_rewards
    assert rlvr_trainer.is_valid_v4_one_r_result is rlvr_rewards.is_valid_v4_one_r_result
    assert rlvr_trainer.PhysicsSearchEliteBuffer is rlvr_buffer.PhysicsSearchEliteBuffer
    assert rlvr_trainer.symmetrize_record_rp is rlvr_buffer.symmetrize_record_rp
    assert rlvr_trainer.evaluate_single_ended_oracle is rlvr_eval.evaluate_single_ended_oracle
    assert rlvr_trainer.evaluate_double_ended_oracle is rlvr_eval.evaluate_double_ended_oracle
    assert rlvr_trainer.evaluate_fixed_x0_direction_control is rlvr_eval.evaluate_fixed_x0_direction_control
    assert rlvr_trainer._init_verify_worker is rlvr_eval._init_verify_worker
    assert rlvr_trainer._worker_verify_single is rlvr_eval._worker_verify_single
    assert rlvr_trainer._worker_gad_single is rlvr_eval._worker_gad_single
    assert rlvr_trainer._worker_verify_double is rlvr_eval._worker_verify_double

    # Subprocess test with torch hard-blocked: arms, rewards, buffer, eval, metrics, and rlvr pkg all import cleanly
    code = """
import sys
class _BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("torch blocked for torch-free QC contract test")
        return None
sys.meta_path.insert(0, _BlockTorch())
import rxnrlvr.rlvr.arms as arms
import rxnrlvr.rlvr.rewards as rewards
import rxnrlvr.rlvr.buffer as buf
import rxnrlvr.rlvr.eval as ev
import rxnrlvr.rlvr.metrics as met
import rxnrlvr.rlvr as pkg
assert "torch" not in sys.modules
assert arms.RLVRConfig is arms.TrainConfig
assert "non_stationary" in rewards.ALL_STATUS_KEYS
assert pkg.PhysicsSearchEliteBuffer is buf.PhysicsSearchEliteBuffer
assert pkg.evaluate_single_ended_oracle is ev.evaluate_single_ended_oracle
assert pkg.SingleEndedRLVRTrainer is None
print("TORCH_FREE_OK")
"""
    env = {"PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "TORCH_FREE_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Full 14-field worker v_kwargs forwarding (all 3 pool call sites) & reserves
# ---------------------------------------------------------------------------
def test_worker_v_kwargs_all_14_fields_and_all_three_pool_sites(monkeypatch: pytest.MonkeyPatch) -> None:
    recs = make_synthetic_dataset(1, seed=7)
    rec0 = recs[0]
    assert rec0.ts_coords_ang is not None and rec0.p_coords_ang is not None
    rcfg = RewardConfig(imag_min_cm1=135.0, min_barrier_kcal=2.5)
    oracle = HarmonicSaddleMockOracle(rec0.r_coords_ang, rec0.ts_coords_ang, rec0.p_coords_ang)
    ver = MatrixFreeSaddleVerifier(
        oracle,
        reward_cfg=rcfg,
        n_lanczos=9,
        use_exact_hessian=True,
        check_irc=False,
        irc_steps=13,
        delta_bohr=1.5e-3,
        full_fd_hessian_max_atoms=14,
        hessian_mode="full_fd",
        irc_lbfgs_finish_steps=7,
        gad_finish_prfo_steps=5,
        prefer_negative_curvature=False,
        require_stationary_grad=True,
        stationary_grad_rms_tol=1.2e-3,
        stationary_grad_max_tol=2.3e-3,
    )

    vk = rlvr_eval.build_verifier_worker_kwargs(ver)
    expected_keys = {
        "reward_cfg",
        "n_lanczos",
        "use_exact_hessian",
        "check_irc",
        "irc_steps",
        "delta_bohr",
        "full_fd_hessian_max_atoms",
        "hessian_mode",
        "irc_lbfgs_finish_steps",
        "gad_finish_prfo_steps",
        "prefer_negative_curvature",
        "require_stationary_grad",
        "stationary_grad_rms_tol",
        "stationary_grad_max_tol",
    }
    assert expected_keys.issubset(vk.keys())
    assert vk["n_lanczos"] == 9
    assert vk["use_exact_hessian"] is True
    assert vk["check_irc"] is False
    assert vk["irc_steps"] == 13
    assert vk["delta_bohr"] == pytest.approx(1.5e-3)
    assert vk["full_fd_hessian_max_atoms"] == 14
    assert vk["hessian_mode"] == "full_fd"
    assert vk["irc_lbfgs_finish_steps"] == 7
    assert vk["gad_finish_prfo_steps"] == 5
    assert vk["prefer_negative_curvature"] is False
    assert vk["require_stationary_grad"] is True
    assert vk["stationary_grad_rms_tol"] == pytest.approx(1.2e-3)
    assert vk["stationary_grad_max_tol"] == pytest.approx(2.3e-3)
    assert vk["reward_cfg"]["imag_min_cm1"] == pytest.approx(135.0)

    # Round-trip through _init_verify_worker preserves ALL 14 fields on worker verifier
    monkeypatch.setattr(rlvr_eval, "build_oracle", lambda _name, **_kw: oracle)
    rlvr_eval._init_verify_worker("mock", {}, vk)
    wv = rlvr_eval._WORKER_VERIFIER
    assert wv is not None
    assert wv.full_fd_hessian_max_atoms == 14
    assert wv.hessian_mode == "full_fd"
    assert wv.prefer_negative_curvature is False
    assert wv.require_stationary_grad is True
    assert wv.stationary_grad_rms_tol == pytest.approx(1.2e-3)
    assert wv.stationary_grad_max_tol == pytest.approx(2.3e-3)
    assert wv.irc_lbfgs_finish_steps == 7
    assert wv.gad_finish_prfo_steps == 5
    assert wv.cfg.imag_min_cm1 == pytest.approx(135.0)
    rlvr_eval._WORKER_VERIFIER = None

    # Fallback path (verifier without to_worker_kwargs) still forwards all 14 fields
    class _NoHookVerifier:
        cfg = rcfg
        n_lanczos = 9
        use_exact_hessian = True
        check_irc = False
        irc_steps = 13
        delta_bohr = 1.5e-3
        full_fd_hessian_max_atoms = 14
        hessian_mode = "full_fd"
        irc_lbfgs_finish_steps = 7
        gad_finish_prfo_steps = 5
        prefer_negative_curvature = False
        require_stationary_grad = True
        stationary_grad_rms_tol = 1.2e-3
        stationary_grad_max_tol = 2.3e-3

    vk_fb = rlvr_eval.build_verifier_worker_kwargs(_NoHookVerifier())
    assert vk_fb == vk

    # Delegation hook: when verifier implements to_worker_kwargs(), use it directly
    class _HookVerifier:
        def to_worker_kwargs(self) -> dict[str, Any]:
            return {"custom_hook": True, "hessian_mode": "full_fd"}

    assert rlvr_eval.build_verifier_worker_kwargs(_HookVerifier()) == {
        "custom_hook": True,
        "hessian_mode": "full_fd",
    }

    # Capture v_kwargs across ALL 3 ProcessPoolExecutor call sites (trainer + eval single + eval double)
    captured: list[dict[str, Any]] = []
    captured_inits: list[tuple[Any, str, str]] = []

    class _FakeExecutor:
        def __init__(self, *, max_workers, mp_context, initializer, initargs):
            _ = (max_workers, mp_context)
            assert initializer is spawn_worker_init
            target_qualname, inner_args, threads = initargs
            captured_inits.append((initializer, str(target_qualname), str(threads)))
            captured.append(dict(inner_args[2]))

        def __enter__(self) -> _FakeExecutor:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def shutdown(self, wait: bool = True) -> None:
            _ = wait

        def map(self, fn, payloads):
            out = []
            for p in payloads:
                if fn is rlvr_eval._worker_gad_single:
                    out.append((np.asarray(p[1], dtype=np.float64), _mk_ver(n_evals=2)))
                else:
                    out.append(_mk_ver(n_evals=2))
            return out

    monkeypatch.setattr(rlvr_trainer, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(rlvr_eval, "ProcessPoolExecutor", _FakeExecutor)

    m_se = ConservedSaddleFlow(_tiny_model_cfg(mode="single_ended")).eval()
    m_de = ConservedSaddleFlow(_tiny_model_cfg(mode="double_ended")).eval()

    # Site 1: SingleEndedRLVRTrainer.train_single_ended_rlvr
    cfg_tr = rlvr_arms.make_arm_train_config(
        "B",
        rl_iterations=1,
        rxns_per_iter=1,
        group_size=2,
        sde_steps=2,
        ppo_epochs=1,
        max_oracle_calls=500,
        checkpoint_call_milestones=(),
        anchor_loss_weight=0.0,
        n_verify_workers=2,
        oracle_worker_name="mock",
    )
    tr = rlvr_trainer.SingleEndedRLVRTrainer(m_se, cfg_tr, device="cpu")
    tr.train_single_ended_rlvr(recs, ver)

    # Site 2: evaluate_single_ended_oracle
    rlvr_eval.evaluate_single_ended_oracle(
        m_se, recs, ver, k_samples=1, n_ode_steps=2, device="cpu",
        n_verify_workers=2, oracle_worker_name="mock",
    )

    # Site 3: evaluate_double_ended_oracle
    rlvr_eval.evaluate_double_ended_oracle(
        m_de, recs, ver, k_samples=1, n_ode_steps=2, device="cpu",
        n_verify_workers=2, oracle_worker_name="mock",
    )

    assert len(captured) == 3
    for init_fn, target_q, threads_s in captured_inits:
        assert init_fn is spawn_worker_init
        assert target_q == "rxnrlvr.rlvr.eval:_init_verify_worker"
        assert threads_s == "1"
    for site_vk in captured:
        assert expected_keys.issubset(site_vk.keys())
        assert site_vk["full_fd_hessian_max_atoms"] == 14
        assert site_vk["hessian_mode"] == "full_fd"
        assert site_vk["prefer_negative_curvature"] is False
        assert site_vk["require_stationary_grad"] is True
        assert site_vk["stationary_grad_rms_tol"] == pytest.approx(1.2e-3)
        assert site_vk["stationary_grad_max_tol"] == pytest.approx(2.3e-3)
        assert site_vk["irc_lbfgs_finish_steps"] == 7
        assert site_vk["gad_finish_prfo_steps"] == 5


def test_strict_budget_reserves_include_full_fd_lbfgs_prfo_and_hooks() -> None:
    rec0 = make_synthetic_dataset(1, seed=13)[0]
    assert rec0.ts_coords_ang is not None and rec0.p_coords_ang is not None
    oracle = HarmonicSaddleMockOracle(rec0.r_coords_ang, rec0.ts_coords_ang, rec0.p_coords_ang)
    v_lanczos = MatrixFreeSaddleVerifier(
        oracle, n_lanczos=6, check_irc=True, irc_steps=10,
        hessian_mode="lanczos", full_fd_hessian_max_atoms=0,
        irc_lbfgs_finish_steps=0, gad_finish_prfo_steps=0,
    )
    v_full_fd = MatrixFreeSaddleVerifier(
        oracle, n_lanczos=6, check_irc=True, irc_steps=10,
        hessian_mode="full_fd", full_fd_hessian_max_atoms=0,
        irc_lbfgs_finish_steps=0, gad_finish_prfo_steps=0,
    )
    v_auto_fd = MatrixFreeSaddleVerifier(
        oracle, n_lanczos=6, check_irc=True, irc_steps=10,
        hessian_mode="lanczos", full_fd_hessian_max_atoms=12,
        irc_lbfgs_finish_steps=5, gad_finish_prfo_steps=10,
    )

    r_lan = rlvr_eval.estimate_verify_call_reserve(v_lanczos, 10, need_r_sp=True)
    r_fd = rlvr_eval.estimate_verify_call_reserve(v_full_fd, 10, need_r_sp=True)
    r_auto_small = rlvr_eval.estimate_verify_call_reserve(v_auto_fd, 10, need_r_sp=True)
    r_auto_large = rlvr_eval.estimate_verify_call_reserve(v_auto_fd, 20, need_r_sp=True)

    # Full FD (6*10=60) must reserve strictly more than Lanczos (2*6=12)
    assert r_fd > r_lan
    # full_fd_hessian_max_atoms=12 triggers full FD + L-BFGS finish steps for N=10
    assert r_auto_small > r_fd
    # For N=20 > 12, auto switches back to Lanczos + L-BFGS finish steps
    assert r_auto_large > r_lan and r_auto_large < r_auto_small

    # GAD reserve must account for gad_finish_prfo_steps
    g_no_prfo = rlvr_eval.estimate_gad_call_reserve(v_full_fd, 10, 16, need_r_sp=True)
    g_with_prfo = rlvr_eval.estimate_gad_call_reserve(v_auto_fd, 10, 16, need_r_sp=True)
    assert g_with_prfo > g_no_prfo + 6 * 10

    # Fallback reserve path (without worst_case_*_calls) matches MatrixFreeSaddleVerifier exactly
    class _PlainVerifier:
        n_lanczos = 6
        use_exact_hessian = False
        check_irc = True
        irc_steps = 10
        full_fd_hessian_max_atoms = 12
        hessian_mode = "lanczos"
        irc_lbfgs_finish_steps = 5
        gad_finish_prfo_steps = 10

    pv = _PlainVerifier()
    assert rlvr_eval.estimate_verify_call_reserve(pv, 10, need_r_sp=True) == r_auto_small
    assert rlvr_eval.estimate_verify_call_reserve(pv, 20, need_r_sp=True) == r_auto_large
    assert rlvr_eval.estimate_gad_call_reserve(pv, 10, 16, need_r_sp=True) == g_with_prfo

    # Delegation hooks: worst_case_verify_calls / worst_case_gad_calls
    class _BudgetHookVerifier:
        def worst_case_verify_calls(self, n_atoms: int) -> int:
            return 100 + n_atoms

        def worst_case_gad_calls(self, n_atoms: int, gad_steps: int) -> int:
            return 500 + n_atoms + gad_steps

    hv = _BudgetHookVerifier()
    assert rlvr_eval.estimate_verify_call_reserve(hv, 8) == 108
    assert rlvr_eval.estimate_gad_call_reserve(hv, 8, 12) == 520


# ---------------------------------------------------------------------------
# 3. non_stationary status in ALL_STATUS_KEYS, row_log, and v4_smooth ordering
# ---------------------------------------------------------------------------
def test_non_stationary_reward_ordering_and_trainer_status_logging() -> None:
    assert "non_stationary" in rlvr_rewards.ALL_STATUS_KEYS

    res = [
        _mk_ver(status="verified_one_R", channel_key="ok", grad_rms=1.0e-3, barrier_fwd=15.0, barrier_rev=15.0),
        _mk_ver(status="non_stationary", channel_key="ns_lo", grad_rms=3.0e-3),
        _mk_ver(status="non_stationary", channel_key="ns_hi", grad_rms=5.0e-2),
        _mk_ver(status="non_stationary", channel_key="ns_inf", grad_rms=float("inf")),
        _mk_ver(status="index1_no_R", irc_label="no_R", channel_key=None, grad_rms=0.0),
        _mk_ver(status="index1_both_R", irc_label="both_R", channel_key=None, grad_rms=0.0),
        _mk_ver(status="non_index1", is_index1=False, irc_label="not_run", channel_key=None, grad_rms=0.0),
        _mk_ver(status="non_stationary", channel_key="ns_bad_s2", grad_rms=3.0e-3, spin_contam=0.40),
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None),
    ]
    rew = rlvr_rewards.compute_v4_smooth_group_rewards(res)
    assert rew[0] > 0.0
    # non_stationary tier strictly in [-0.20, -0.05] <= 0.0, monotone in grad_rms
    assert -0.20 <= rew[3] < rew[2] < rew[1] <= -0.05
    # Strictly above index1_no_R / index1_both_R (even at g_rms=0) and non_index1, never -0.75
    assert rew[3] > rew[4] and rew[3] > rew[5]
    assert rew[4] > rew[6]
    assert rew[1] > -0.75
    # Bad spin contamination still rejected to -0.75
    assert rew[7] == pytest.approx(-0.75)
    assert rew[8] == pytest.approx(-1.0)

    # Trainer row_log emits raw_non_stationary_rate and tracks cumulative_status_counts["non_stationary"]
    class _NonStatVerifierStub:
        def __init__(self) -> None:
            self.oracle = _StubOracle()
            self.cfg = RewardConfig()
            self.n_lanczos = 4
            self.use_exact_hessian = False
            self.check_irc = True
            self.irc_steps = 4
            self.delta_bohr = 2.0e-3

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
            _ = (mol_ts, mol_r, b_r, b_pred, e_r_eh, seed_mode_mw)
            return _mk_ver(status="non_stationary", channel_key="c_ns", grad_rms=6.0e-3, n_evals=3)

    recs = make_synthetic_dataset(1, seed=3)
    m = ConservedSaddleFlow(_tiny_model_cfg())
    cfg = rlvr_arms.make_arm_train_config(
        "G_NFT",
        rl_iterations=1,
        rxns_per_iter=1,
        group_size=3,
        nft_n_ode_steps=2,
        nft_epochs=1,
        max_oracle_calls=200,
        verify_call_reserve=3,
        checkpoint_call_milestones=(),
        anchor_loss_weight=0.0,
    )
    tr = rlvr_trainer.SingleEndedRLVRTrainer(m, cfg, device="cpu")
    out = tr.train_single_ended_rlvr(recs, _NonStatVerifierStub())  # type: ignore[arg-type]
    assert out["cumulative_status_counts"]["non_stationary"] == 3
    assert out["history"][0]["raw_non_stationary_rate"] == pytest.approx(1.0)
    assert out["history"][0]["status_counts"]["non_stationary"] == 3


# ---------------------------------------------------------------------------
# 4. Unified anchor_loss_weight / t1x_anchor_weight across all trainer paths
# ---------------------------------------------------------------------------
def test_unified_anchor_weight_reconciliation_and_all_training_paths() -> None:
    # Default: synchronized to 0.15
    c_def = rlvr_arms.RLVRConfig()
    assert c_def.anchor_loss_weight == pytest.approx(0.15)
    assert c_def.t1x_anchor_weight == pytest.approx(0.15)
    assert c_def.resolved_anchor_loss_weight == pytest.approx(0.15)

    # Single-alias overrides synchronize both
    c_a = rlvr_arms.TrainConfig(anchor_loss_weight=0.0)
    assert c_a.anchor_loss_weight == 0.0 and c_a.t1x_anchor_weight == 0.0
    c_t = rlvr_arms.TrainConfig(t1x_anchor_weight=0.07)
    assert c_t.anchor_loss_weight == pytest.approx(0.07)
    assert c_t.t1x_anchor_weight == pytest.approx(0.07)

    # Equal explicit values succeed
    c_eq = rlvr_arms.TrainConfig(anchor_loss_weight=0.08, t1x_anchor_weight=0.08)
    assert c_eq.resolved_anchor_loss_weight == pytest.approx(0.08)

    # Conflicting explicit values raise ValueError (even when one matches default 0.15)
    with pytest.raises(ValueError, match="Conflicting anchor weights"):
        rlvr_arms.TrainConfig(anchor_loss_weight=0.20, t1x_anchor_weight=0.05)
    with pytest.raises(ValueError, match="Conflicting anchor weights"):
        rlvr_arms.TrainConfig(anchor_loss_weight=0.15, t1x_anchor_weight=0.05)
    with pytest.raises(ValueError):
        rlvr_arms.TrainConfig(anchor_loss_weight=-0.1)

    # make_arm_train_config reconciles single override cleanly and rejects conflicting pair
    g_zero_a = rlvr_arms.make_arm_train_config("G_NFT", anchor_loss_weight=0.0)
    assert g_zero_a.anchor_loss_weight == 0.0 and g_zero_a.t1x_anchor_weight == 0.0
    g_zero_t = rlvr_arms.make_arm_train_config("G_NFT", t1x_anchor_weight=0.0)
    assert g_zero_t.anchor_loss_weight == 0.0 and g_zero_t.t1x_anchor_weight == 0.0
    b_t = rlvr_arms.make_arm_train_config("B", t1x_anchor_weight=0.04)
    assert b_t.anchor_loss_weight == pytest.approx(0.04) and b_t.t1x_anchor_weight == pytest.approx(0.04)
    with pytest.raises(ValueError, match="Conflicting anchor weights"):
        rlvr_arms.make_arm_train_config("G_NFT", anchor_loss_weight=0.2, t1x_anchor_weight=0.05)

    # End-to-end verification across DiffusionNFT, Flow-GRPO, pure distill, and offline distill
    class _OneRVerifierStub:
        def __init__(self) -> None:
            self.oracle = _StubOracle()
            self.cfg = RewardConfig()
            self.n_lanczos = 4
            self.use_exact_hessian = False
            self.check_irc = True
            self.irc_steps = 4
            self.delta_bohr = 2.0e-3

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
            _ = (mol_ts, mol_r, b_pred, e_r_eh, seed_mode_mw)
            return _mk_ver(status="verified_one_R", channel_key="c1", b_p_irc=b_r, n_evals=2)

    recs = make_synthetic_dataset(2, seed=11)

    # (a) DiffusionNFT respects anchor_loss_weight=0.0 (previously ignored it!)
    cfg_nft_zero = rlvr_arms.make_arm_train_config(
        "G_NFT", rl_iterations=1, rxns_per_iter=1, group_size=2, nft_n_ode_steps=2, nft_epochs=1,
        max_oracle_calls=200, verify_call_reserve=2, checkpoint_call_milestones=(),
        anchor_loss_weight=0.0, anchor_batch_size=1,
    )
    tr_nft_0 = rlvr_trainer.SingleEndedRLVRTrainer(ConservedSaddleFlow(_tiny_model_cfg()), cfg_nft_zero, device="cpu")
    out_nft_0 = tr_nft_0.train_single_ended_rlvr(recs[:1], _OneRVerifierStub(), anchor_records=recs)  # type: ignore[arg-type]
    assert out_nft_0["history"][0]["anchor_cfm_loss"] == 0.0

    # (b) Flow-GRPO respects t1x_anchor_weight=0.2 (previously ignored it!)
    cfg_grpo_t1x = rlvr_arms.make_arm_train_config(
        "B_v4", rl_iterations=1, rxns_per_iter=1, group_size=2, sde_steps=2, ppo_epochs=1,
        max_oracle_calls=200, verify_call_reserve=2, checkpoint_call_milestones=(),
        t1x_anchor_weight=0.2, anchor_batch_size=1,
    )
    tr_grpo = rlvr_trainer.SingleEndedRLVRTrainer(ConservedSaddleFlow(_tiny_model_cfg()), cfg_grpo_t1x, device="cpu")
    out_grpo = tr_grpo.train_single_ended_rlvr(recs[:1], _OneRVerifierStub(), anchor_records=recs)  # type: ignore[arg-type]
    assert out_grpo["history"][0]["anchor_cfm_loss"] > 0.0

    # (c) Pure distill (Arm C) respects t1x_anchor_weight=0.0 (zero anchor) & >0 (active anchor)
    cfg_c_0 = rlvr_arms.make_arm_train_config(
        "C", rl_iterations=1, rxns_per_iter=1, group_size=2, sde_steps=2,
        max_oracle_calls=200, verify_call_reserve=2, checkpoint_call_milestones=(),
        t1x_anchor_weight=0.0, anchor_batch_size=1,
    )
    tr_c0 = rlvr_trainer.SingleEndedRLVRTrainer(ConservedSaddleFlow(_tiny_model_cfg()), cfg_c_0, device="cpu")
    out_c0 = tr_c0.train_single_ended_rlvr(recs[:1], _OneRVerifierStub(), anchor_records=recs)  # type: ignore[arg-type]
    assert out_c0["history"][0]["anchor_cfm_loss"] == 0.0

    # (d) train_offline_distill respects t1x_anchor_weight=0.25
    buf = rlvr_buffer.PhysicsSearchEliteBuffer()
    assert recs[0].ts_coords_ang is not None
    assert buf.admit(recs[0], recs[0].ts_coords_ang, _mk_ver(b_p_irc=recs[0].b_p))[0]
    cfg_d0 = rlvr_arms.make_arm_train_config(
        "D0", offline=True, elite_batch_size=1, t1x_anchor_weight=0.25, anchor_batch_size=1
    )
    tr_d0 = rlvr_trainer.SingleEndedRLVRTrainer(ConservedSaddleFlow(_tiny_model_cfg()), cfg_d0, device="cpu")
    out_d0 = tr_d0.train_offline_distill(buf, steps=1, anchor_records=recs, eval_every=1)
    assert out_d0["history"][0]["anchor_loss"] > 0.0


# ---------------------------------------------------------------------------
# 5. v4_smooth novelty protection against low-barrier artifacts
# ---------------------------------------------------------------------------
def test_v4_smooth_low_barrier_artifact_does_not_burn_novelty_or_gad_hits() -> None:
    recs = make_synthetic_dataset(1, seed=19)
    rec0 = recs[0]

    class _ArtifactThenRealVerifier:
        def __init__(self) -> None:
            self.oracle = _StubOracle()
            self.cfg = RewardConfig(novelty_bonus=0.20)
            self.n_lanczos = 4
            self.use_exact_hessian = False
            self.check_irc = True
            self.irc_steps = 4
            self.delta_bohr = 2.0e-3
            self.verify_calls = 0
            self.gad_calls = 0

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
            _ = (mol_ts, mol_r, b_pred, e_r_eh, seed_mode_mw)
            idx = self.verify_calls
            self.verify_calls += 1
            if idx < 2:
                # Iter 1: low-barrier artifact (< 1.5 kcal/mol) on channel "chan_x"
                return _mk_ver(
                    status="verified_one_R", channel_key="chan_x",
                    barrier_fwd=0.2, barrier_rev=20.0, grad_rms=1.0e-3, b_p_irc=b_r, n_evals=2,
                )
            # Iter 2: legitimate saddle on the SAME channel "chan_x"
            return _mk_ver(
                status="verified_one_R", channel_key="chan_x",
                barrier_fwd=18.0, barrier_rev=20.0, grad_rms=1.0e-3, b_p_irc=b_r, n_evals=2,
            )

        def search_and_verify_single_ended(
            self, mol_ts, mol_r, *, b_r=None, b_pred=None, gad_steps=16, e_r_eh=None, seed_mode_mw=None
        ):
            _ = (mol_r, b_pred, gad_steps, e_r_eh, seed_mode_mw)
            idx = self.gad_calls
            self.gad_calls += 1
            if idx == 0:
                # Iter 1 GAD also returns low-barrier artifact
                return mol_ts, _mk_ver(
                    status="verified_one_R", channel_key="chan_x",
                    barrier_fwd=0.3, barrier_rev=20.0, grad_rms=1.0e-3, b_p_irc=b_r, n_evals=3,
                )
            return mol_ts, _mk_ver(
                status="verified_one_R", channel_key="chan_x",
                barrier_fwd=18.0, barrier_rev=20.0, grad_rms=1.0e-3, b_p_irc=b_r, n_evals=3,
            )

    m_cfg = rlvr_arms.make_arm_model_config(_tiny_model_cfg(), "H_NFT_D1")
    model = ConservedSaddleFlow(m_cfg)
    cfg = rlvr_arms.make_arm_train_config(
        "H_NFT_D1",
        rl_iterations=2,
        rxns_per_iter=1,
        group_size=2,
        nft_n_ode_steps=2,
        nft_epochs=1,
        gad_top_k_per_group=1,
        max_oracle_calls=500,
        verify_call_reserve=2,
        gad_call_reserve=3,
        checkpoint_call_milestones=(),
        anchor_loss_weight=0.0,
    )
    ver = _ArtifactThenRealVerifier()
    tr = rlvr_trainer.SingleEndedRLVRTrainer(model, cfg, device="cpu")
    out = tr.train_single_ended_rlvr([rec0], ver)  # type: ignore[arg-type]

    # Iter 1: low-barrier artifact MUST NOT count as GAD hit, unique channel, or burn novelty
    h0, h1 = out["history"][0], out["history"][1]
    assert h0["gad_verified_one_R"] == 0
    assert h0["mean_unique_channels_per_rxn"] == 0.0
    assert h0["n_stationary_one_r"] == 0

    # Iter 2: legitimate saddle on "chan_x" STILL receives full novelty_bonus=0.20!
    legit_grp = [
        _mk_ver(status="verified_one_R", channel_key="chan_x", barrier_fwd=18.0, barrier_rev=20.0, grad_rms=1.0e-3),
        _mk_ver(status="verified_one_R", channel_key="chan_x", barrier_fwd=18.0, barrier_rev=20.0, grad_rms=1.0e-3),
    ]
    r_with_nov = rlvr_rewards.compute_v4_smooth_group_rewards(
        legit_grp, known_channel_keys=set(), novelty_bonus=0.20
    )
    r_without_nov = rlvr_rewards.compute_v4_smooth_group_rewards(
        legit_grp, known_channel_keys={"chan_x"}, novelty_bonus=0.20
    )
    assert float(np.mean(r_with_nov)) > float(np.mean(r_without_nov)) + 0.05
    assert h1["mean_shaped_reward"] == pytest.approx(float(np.mean(r_with_nov)), abs=1.0e-10)
    assert h1["gad_verified_one_R"] == 1
    assert "chan_x" in tr.known_channels_by_rxn[rec0.reaction_id]


# ---------------------------------------------------------------------------
# 6. be_to_rdkit_mol sets radical electrons for open-shell radicals
# ---------------------------------------------------------------------------
def test_be_to_rdkit_mol_sets_radical_electrons_open_and_closed_shell() -> None:
    pytest.importorskip("rdkit")

    # Methyl radical CH3•: C has 3 C-H bonds and 1 unpaired electron (b[0,0] = 1)
    z_ch3 = np.array([6, 1, 1, 1], dtype=np.int32)
    b_ch3 = np.array(
        [
            [1, 1, 1, 1],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    mol_ch3 = be_to_rdkit_mol(z_ch3, b_ch3, sanitize=True)
    assert mol_ch3.GetAtomWithIdx(0).GetNumRadicalElectrons() == 1
    assert mol_ch3.GetAtomWithIdx(0).GetFormalCharge() == 0
    assert all(mol_ch3.GetAtomWithIdx(i).GetNumRadicalElectrons() == 0 for i in (1, 2, 3))

    # Methoxy radical CH3O•: O has 1 C-O bond and 5 non-bonding electrons (b[1,1] = 5 -> 1 radical)
    z_ch3o = np.array([6, 8, 1, 1, 1], dtype=np.int32)
    b_ch3o = np.array(
        [
            [0, 1, 1, 1, 1],
            [1, 5, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    mol_ch3o = be_to_rdkit_mol(z_ch3o, b_ch3o, sanitize=True)
    assert mol_ch3o.GetAtomWithIdx(1).GetNumRadicalElectrons() == 1
    assert mol_ch3o.GetAtomWithIdx(1).GetFormalCharge() == 0
    assert mol_ch3o.GetAtomWithIdx(0).GetNumRadicalElectrons() == 0

    # Closed-shell water H2O: O has b[0,0] = 4 -> 0 radical electrons
    z_h2o = np.array([8, 1, 1], dtype=np.int32)
    b_h2o = np.array([[4, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=np.int64)
    mol_h2o = be_to_rdkit_mol(z_h2o, b_h2o, sanitize=True)
    assert all(mol_h2o.GetAtomWithIdx(i).GetNumRadicalElectrons() == 0 for i in range(3))


# ---------------------------------------------------------------------------
# 7. double_ended + factorized_event rejection, FlowBatch.zero_spin_cond, EMA in-place
# ---------------------------------------------------------------------------
def test_flow_double_ended_factorized_rejection_zero_spin_cond_and_ema_inplace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="factorized_event"):
        ConservedSaddleFlow(_tiny_model_cfg(mode="double_ended", factorized_event=True))

    # FlowBatch.zero_spin_cond zeroes charge, uhf, s_r (col 1), q_glob (col 3) without mutating input
    z = np.array([6, 6, 1, 1], dtype=np.int32)
    coords = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.5, 0.9, 0.0], [1.9, -0.9, 0.0]], dtype=np.float64)
    adj = covalent_adjacency(z, coords)
    rec = ReactionRecord(
        reaction_id="rad_zsc",
        dataset="syn",
        atomic_numbers=z,
        r_coords_ang=coords,
        p_coords_ang=coords + 0.1,
        ts_coords_ang=coords + 0.05,
        b_r=approximate_be_from_graph(z, adj, charge=1.0, uhf=1).astype(np.float32),
        b_p=approximate_be_from_graph(z, adj, charge=1.0, uhf=1).astype(np.float32),
        charge=1.0,
        uhf=1,
        r_elec_cond=np.array([[0.1, 0.7, 2.5, 0.4]] * 4, dtype=np.float32),
        p_elec_cond=np.array([[0.2, -0.5, 2.1, 0.4]] * 4, dtype=np.float32),
    )
    batch = collate_records([rec], device="cpu", mode="double_ended", include_targets=False)
    zsc = batch.zero_spin_cond()
    assert float(zsc.charge.abs().max().item()) == 0.0
    assert float(zsc.uhf.abs().max().item()) == 0.0
    assert float(zsc.r_elec[..., 1].abs().max().item()) == 0.0
    assert float(zsc.r_elec[..., 3].abs().max().item()) == 0.0
    assert torch.allclose(zsc.r_elec[..., 0], batch.r_elec[..., 0])
    assert torch.allclose(zsc.r_elec[..., 2], batch.r_elec[..., 2])
    assert zsc.p_elec is not None and batch.p_elec is not None
    assert float(zsc.p_elec[..., 1].abs().max().item()) == 0.0
    assert float(zsc.p_elec[..., 3].abs().max().item()) == 0.0
    # Original batch not mutated
    assert float(batch.charge.item()) == pytest.approx(1.0)
    assert float(batch.uhf.item()) == pytest.approx(1.0)

    # EMAState.copy_from copies in-place without reallocating shadow tensors
    model = ConservedSaddleFlow(_tiny_model_cfg())
    ema = rlvr_trainer.EMAState(model, decay=0.99)
    ptrs_before = {k: v.data_ptr() for k, v in ema.shadow.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25)
    ema.copy_from(model)
    assert {k: v.data_ptr() for k, v in ema.shadow.items()} == ptrs_before
    for k, v in model.state_dict().items():
        assert torch.equal(ema.shadow[k], v)

    # During train_sft warmup (step <= ema_start), EMAState is instantiated ONCE (never reallocated per step)
    init_calls = {"n": 0}
    orig_ema_init = rlvr_trainer.EMAState.__init__

    def _spy_ema_init(self, m, decay=0.999):
        init_calls["n"] += 1
        return orig_ema_init(self, m, decay=decay)

    monkeypatch.setattr(rlvr_trainer.EMAState, "__init__", _spy_ema_init)
    recs = make_synthetic_dataset(2, seed=23)
    sft_cfg = rlvr_arms.TrainConfig(
        sft_steps=20, sft_batch_size=2, sft_eval_every=20, sft_warmup_steps=2, symmetrize_endpoints=False
    )
    tr = rlvr_trainer.SingleEndedRLVRTrainer(copy.deepcopy(model), sft_cfg, device="cpu")
    tr.train_sft(recs)
    assert init_calls["n"] == 1


# ---------------------------------------------------------------------------
# 8. evaluate_single_ended_oracle uses sample_ode_with_mode & forwards seed_mode_mw
# ---------------------------------------------------------------------------
def test_evaluate_single_ended_oracle_sample_ode_with_mode_and_seed_forwarding() -> None:
    recs = make_synthetic_dataset(1, seed=29)

    # (a) predict_mode=True model uses sample_ode_with_mode and forwards seed_mode_mw to supporting verifier
    m_mode = ConservedSaddleFlow(_tiny_model_cfg(predict_mode=True, mode_loss_weight=0.5)).eval()
    calls = {"ode": 0, "ode_mode": 0}
    orig_ode = m_mode.sample_ode
    orig_ode_mode = m_mode.sample_ode_with_mode

    def _spy_ode(*args: Any, **kwargs: Any):
        calls["ode"] += 1
        return orig_ode(*args, **kwargs)

    def _spy_ode_mode(*args: Any, **kwargs: Any):
        calls["ode_mode"] += 1
        return orig_ode_mode(*args, **kwargs)

    m_mode.sample_ode = _spy_ode  # type: ignore[method-assign]
    m_mode.sample_ode_with_mode = _spy_ode_mode  # type: ignore[method-assign]

    class _SeedRecordingVerifier:
        def __init__(self) -> None:
            self.oracle = _StubOracle()
            self.cfg = RewardConfig()
            self.seen_seeds: list[np.ndarray | None] = []

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
            _ = (mol_ts, mol_r, b_r, b_pred, e_r_eh)
            self.seen_seeds.append(seed_mode_mw)
            return _mk_ver(n_evals=1)

    ver_rec = _SeedRecordingVerifier()
    rlvr_eval.evaluate_single_ended_oracle(m_mode, recs, ver_rec, k_samples=2, n_ode_steps=2, device="cpu")  # type: ignore[arg-type]
    assert calls["ode_mode"] == 1
    assert calls["ode"] == 0
    assert len(ver_rec.seen_seeds) == 2
    for smw in ver_rec.seen_seeds:
        assert smw is not None
        assert smw.shape == (recs[0].n_atoms, 3)
        assert np.all(np.isfinite(smw))
        assert abs(float(np.linalg.norm(smw)) - 1.0) < 1.0e-5

    # (b) Legacy verifier without seed_mode_mw kwarg still works cleanly without TypeError
    class _LegacyVerifier:
        def __init__(self) -> None:
            self.oracle = _StubOracle()
            self.cfg = RewardConfig()
            self.n_calls = 0

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None):
            _ = (mol_ts, mol_r, b_r, b_pred, e_r_eh)
            self.n_calls += 1
            return _mk_ver(n_evals=1)

    ver_leg = _LegacyVerifier()
    rlvr_eval.evaluate_single_ended_oracle(m_mode, recs, ver_leg, k_samples=2, n_ode_steps=2, device="cpu")  # type: ignore[arg-type]
    assert ver_leg.n_calls == 2

    # (c) Non-mode model preserves existing sample_ode path and passes seed_mode_mw=None
    m_plain = ConservedSaddleFlow(_tiny_model_cfg(predict_mode=False)).eval()
    plain_calls = {"ode": 0, "ode_mode": 0}
    orig_p_ode = m_plain.sample_ode
    orig_p_ode_mode = m_plain.sample_ode_with_mode

    def _spy_p_ode(*args: Any, **kwargs: Any):
        plain_calls["ode"] += 1
        return orig_p_ode(*args, **kwargs)

    def _spy_p_ode_mode(*args: Any, **kwargs: Any):
        plain_calls["ode_mode"] += 1
        return orig_p_ode_mode(*args, **kwargs)

    m_plain.sample_ode = _spy_p_ode  # type: ignore[method-assign]
    m_plain.sample_ode_with_mode = _spy_p_ode_mode  # type: ignore[method-assign]

    ver_plain = _SeedRecordingVerifier()
    rlvr_eval.evaluate_single_ended_oracle(m_plain, recs, ver_plain, k_samples=2, n_ode_steps=2, device="cpu")  # type: ignore[arg-type]
    assert plain_calls["ode"] == 1
    assert plain_calls["ode_mode"] == 1  # called internally by sample_ode
    assert all(s is None for s in ver_plain.seen_seeds)


# ---------------------------------------------------------------------------
# 9. P0 #1: Non-finite barrier & budget_exhausted reward/advantage gating
# ---------------------------------------------------------------------------
def test_p0_reward_gating_nonfinite_barrier_and_budget_exhausted() -> None:
    nan_bar = _mk_ver(status="verified_one_R", barrier_fwd=float("nan"), reward=1.5)
    no_chan = _mk_ver(status="verified_one_R", channel_key=None, reward=1.5)
    bud_nan_s2 = _mk_ver(
        status="budget_exhausted",
        converged=False,
        is_index1=False,
        irc_label="not_run",
        channel_key=None,
        reward=0.0,
        spin_contam=float("nan"),
        n_evals=0,
    )
    good = _mk_ver(status="verified_one_R", barrier_fwd=18.0, reward=1.2)

    assert rlvr_rewards.is_verified_one_r_result(nan_bar) is False
    assert rlvr_rewards.is_verified_one_r_result(no_chan) is False
    assert rlvr_rewards.is_verified_one_r_result(bud_nan_s2) is False
    assert rlvr_rewards.is_verified_one_r_result(good) is True

    # All-fail group with NaN-barrier "verified_one_R" & budget_exhausted(s2=NaN):
    # non-valid results strictly <= 0.0, budget_exhausted exact 0.0, advantages exact 0.0
    adv_af, sh_af, stats_af = rlvr_rewards.compute_grpo_group_advantages(
        [nan_bar, no_chan, bud_nan_s2],
        reward_cfg=RewardConfig(),
        reward_mode="v3",
    )
    assert sh_af[0] <= 0.0
    assert sh_af[1] <= 0.0
    assert sh_af[2] == pytest.approx(0.0)
    assert np.all(adv_af == 0.0)
    assert stats_af["n_all_fail_non_one_r"] == 2
    assert stats_af["n_all_fail_non_one_r_pos_adv"] == 0

    # Mixed group: valid gets positive advantage, non-finite barrier stays <= 0.0 and non-positive
    adv_mix, sh_mix, stats_mix = rlvr_rewards.compute_grpo_group_advantages(
        [good, nan_bar, bud_nan_s2],
        reward_cfg=RewardConfig(),
        reward_mode="v3",
        clamp_mixed_non_one_r_nonpos=True,
    )
    assert sh_mix[0] > 0.0
    assert sh_mix[1] <= 0.0
    assert sh_mix[2] == pytest.approx(0.0)
    assert adv_mix[0] > 0.0
    assert adv_mix[1] <= 0.0
    assert adv_mix[2] == pytest.approx(0.0)
    assert stats_mix["n_mixed_non_one_r_pos_adv"] == 0


# ---------------------------------------------------------------------------
# 10. P0 #9 & P1 #24: Paired direction control symmetry, batch endpoint recompute, budget catch
# ---------------------------------------------------------------------------
def test_p0_eval_direction_control_symmetry_and_endpoint_recompute() -> None:
    from rxnrlvr.oracles import OracleBatchResult, OracleBudgetExceededError, OracleCapabilities, QuantumOracle

    recs = make_synthetic_dataset(1, seed=41)
    # Inject deliberately stale/wrong cached energies from another PES
    recs[0].r_energy_eh = -9999.0
    recs[0].p_energy_eh = -8888.0

    class _CountingOra(QuantumOracle):
        name = "eval_count_mock"
        capabilities = OracleCapabilities(
            name="eval_count_mock",
            supported_elements=frozenset(range(1, 119)),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            engine_track="mock",
        )

        def __init__(self, *, fail_budget_after: int | None = None) -> None:
            self.total_calls = 0
            self.fail_budget_after = fail_budget_after
            self.batch_sizes: list[int] = []

        def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
            self.batch_sizes.append(len(molecules))
            if self.fail_budget_after is not None and self.total_calls + len(molecules) > self.fail_budget_after:
                self.total_calls += 1
                raise OracleBudgetExceededError("budget exhausted")
            self.total_calls += len(molecules)
            return OracleBatchResult(
                energies_eh=np.full(len(molecules), -10.5, dtype=np.float64),
                forces_eh_bohr=[np.zeros((m.n_atoms, 3), dtype=np.float64) for m in molecules] if want_forces else None,
                converged=np.ones(len(molecules), dtype=bool),
                s2_expectation=np.array([m.exact_s2 for m in molecules], dtype=np.float64),
                calls_consumed=len(molecules),
            )

    class _SpyDirVerifier:
        def __init__(self, ora: QuantumOracle) -> None:
            self.oracle = ora
            self.cfg = RewardConfig()
            self.gad_calls: list[tuple[bool, float | None]] = []
            self.double_calls: list[tuple[float | None, float | None]] = []

        def search_and_verify_single_ended(
            self, mol_ts, mol_r, *, b_r=None, b_pred=None, gad_steps=16, e_r_eh=None, seed_mode_mw=None
        ):
            _ = (mol_r, b_r, b_pred, gad_steps)
            self.gad_calls.append((seed_mode_mw is not None, e_r_eh))
            return mol_ts, _mk_ver(n_evals=2)

        def verify_double_ended(self, mol_ts, mol_r, mol_p, *, e_r_eh=None, e_p_eh=None):
            _ = (mol_ts, mol_r, mol_p)
            self.double_calls.append((e_r_eh, e_p_eh))
            return _mk_ver(status="verified_double", irc_label="double_ok", n_evals=2)

    m_mode = ConservedSaddleFlow(_tiny_model_cfg(predict_mode=True, mode_loss_weight=0.5)).eval()
    ora1 = _CountingOra()
    ver1 = _SpyDirVerifier(ora1)
    x0_list = [recs[0].r_coords_ang.copy(), recs[0].r_coords_ang.copy()]
    out_dir = rlvr_eval.evaluate_fixed_x0_direction_control(
        m_mode, [recs[0], recs[0]], x0_list, ver1, gad_steps=4, device="cpu"  # type: ignore[arg-type]
    )
    # 2 d1_mode calls (seeded) + 2 heuristic calls (unseeded), ALL via search_and_verify_single_ended
    # and ALL receiving recomputed e_r_eh = -10.5 (never stale -9999.0)!
    assert len(ver1.gad_calls) == 4
    assert [c[0] for c in ver1.gad_calls] == [False, True, False, True]
    assert all(c[1] == pytest.approx(-10.5) for c in ver1.gad_calls)
    assert ora1.batch_sizes == [2]
    assert out_dir["n_samples"] == 2

    # Double-ended batch recomputes endpoints ONCE (2 molecules), NOT k_samples*2 times
    m_de = ConservedSaddleFlow(_tiny_model_cfg(mode="double_ended")).eval()
    ora2 = _CountingOra()
    ver2 = _SpyDirVerifier(ora2)
    rlvr_eval.evaluate_double_ended_oracle(
        m_de, recs, ver2, k_samples=3, n_ode_steps=2, device="cpu"  # type: ignore[arg-type]
    )
    assert ora2.batch_sizes == [2]
    assert len(ver2.double_calls) == 3
    assert all(er == pytest.approx(-10.5) and ep == pytest.approx(-10.5) for er, ep in ver2.double_calls)

    # evaluate_single_ended_oracle counts is_verified_one_r_result (rejecting NaN-barrier) & catches budget error
    class _MixedVerifier:
        def __init__(self) -> None:
            self.oracle = _CountingOra()
            self.cfg = RewardConfig()
            self.n = 0

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
            _ = (mol_ts, mol_r, b_r, b_pred, e_r_eh, seed_mode_mw)
            self.n += 1
            if self.n == 1:
                return _mk_ver(status="verified_one_R", barrier_fwd=float("nan"), reward=1.2, n_evals=3)
            self.oracle.total_calls += 2
            raise OracleBudgetExceededError("seq budget hit")

    v_mix = _MixedVerifier()
    res_se = rlvr_eval.evaluate_single_ended_oracle(
        m_mode, recs, v_mix, k_samples=2, n_ode_steps=2, device="cpu"  # type: ignore[arg-type]
    )
    assert res_se["sample_verified_one_R_rate"] == 0.0
    assert res_se["status_counts"]["budget_exhausted"] == 1
    assert res_se["total_oracle_calls"] == 6  # 1 (reactant SP) + 3 (cand 1) + 2 (cand 2 before budget error)


# ---------------------------------------------------------------------------
# 11. P1 #18/#19/#23/#25: Flow NaN-safety/guards, lazy rlvr/__init__, arms, metrics, atomic save
# ---------------------------------------------------------------------------
def test_p1_flow_guards_arms_metrics_and_lazy_rlvr_init(tmp_path: Path) -> None:
    import json
    import rxnrlvr.models as models_pkg
    from rxnrlvr.models.flow import (
        center_masked,
        convert_mode_space_torch,
        normalize_tangent,
        project_conserved_be,
    )
    from rxnrlvr.rlvr.metrics import decode_be_conserved, parent_grouped_bootstrap

    # (a) models/__init__ exports newly exposed public symbols
    for sym in (
        "CANONICAL_MODE_SPACE",
        "V3_OPTIONAL_STATE_PREFIXES",
        "ConservedEventPolicyHead",
        "EquivariantTangentHead",
        "convert_mode_space_torch",
        "project_tangent_tr",
        "sign_invariant_mode_loss",
    ):
        assert hasattr(models_pkg, sym), f"Missing models export {sym}"

    # (b) NaN-safe masking + float64 BE conservation
    mask = torch.tensor([[True, True, False]], dtype=torch.bool)
    x = torch.tensor([[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [float("nan"), float("nan"), float("nan")]]])
    xc = center_masked(x, mask)
    assert torch.isfinite(xc).all()
    assert torch.allclose(xc[0, 0], torch.tensor([-1.0, 0.0, 0.0]))
    assert torch.allclose(xc[0, 2], torch.zeros(3))

    db = torch.tensor([[[0.2, 0.4, float("nan")], [0.4, -0.1, float("nan")], [float("nan"), float("nan"), float("nan")]]])
    dbp = project_conserved_be(db, mask)
    assert torch.isfinite(dbp).all()
    assert abs(float(dbp[0, :2, :2].sum().item())) < 1.0e-6
    assert torch.allclose(dbp[0, 2, :], torch.zeros(3))

    u = torch.tensor([[[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]]])
    un = normalize_tangent(u, mask)
    assert torch.isfinite(un).all()
    assert abs(float(un[0, :2].norm().item()) - 1.0) < 1.0e-6

    # (c) convert_mode_space_torch converts cartesian <-> cartesian_mw even when tr_project=False
    from rxnrlvr.models.flow import project_tangent_tr

    z_t = torch.tensor([[6, 1, 1]], dtype=torch.long)
    coords_t = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32)
    m_all = torch.tensor([[True, True, True]], dtype=torch.bool)
    v_raw = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    v_cart = project_tangent_tr(v_raw, coords_t, m_all, masses=None, space="cartesian", normalize=True)
    v_mw = convert_mode_space_torch(
        v_cart, z_t, m_all, src_space="cartesian", dst_space="cartesian_mw", coords=coords_t, tr_project=False
    )
    v_back = convert_mode_space_torch(
        v_mw, z_t, m_all, src_space="cartesian_mw", dst_space="cartesian", coords=coords_t, tr_project=False
    )
    assert not torch.allclose(v_mw, v_cart)  # Eckart mass-weighted COM differs from unweighted COM!
    assert torch.allclose(v_back, v_cart, atol=1.0e-5)

    # (d) Firewall checks mid_pos/mode_mask; cond_delta_b guarded; step_idx bounds checked
    m_se = ConservedSaddleFlow(_tiny_model_cfg(predict_mode=True, factorized_event=False)).eval()
    rec0 = make_synthetic_dataset(1, seed=5)[0]
    b_bad = collate_records([rec0], device="cpu", mode="single_ended", include_targets=True)
    with pytest.raises(ValueError, match="firewall violation"):
        m_se._assert_inference_firewall(b_bad)
    b_clean = collate_records([rec0], device="cpu", mode="single_ended", include_targets=False)
    with pytest.raises(ValueError, match="cond_delta_b"):
        m_se.predict_mode(b_clean, cond_delta_b=torch.zeros_like(b_clean.b_r))

    roll = m_se.sample_sde(b_clean, n_steps=3, noise_scale=0.1)
    with pytest.raises(ValueError, match="step_idx"):
        m_se.evaluate_sde_step_joint(roll, b_clean, step_idx=2, noise_scale=0.1)
    m_no_ev = ConservedSaddleFlow(_tiny_model_cfg(predict_event=False)).eval()
    roll_ne = m_no_ev.sample_sde(b_clean, n_steps=3, noise_scale=0.1)
    lp_empty, _, _ = m_no_ev.evaluate_sde_policy(roll_ne, b_clean, noise_scale=0.0, noise_scale_b=0.1)
    assert lp_empty.shape == (0, 1)

    # (e) Arms: gad_top_k_per_rxn override not shadowed on H_NFT_D1; F0 offline=False rejected
    cfg_h = rlvr_arms.make_arm_train_config("H_NFT_D1", gad_top_k_per_rxn=5)
    assert cfg_h.gad_top_k_per_rxn == 5
    assert cfg_h.gad_top_k_per_group == 5
    with pytest.raises(ValueError, match="offline-only"):
        rlvr_arms.make_arm_train_config("F0", offline=False)
    with pytest.raises(ValueError, match="sde_steps"):
        rlvr_arms.validate_arm_invariants(
            rlvr_arms.make_arm_train_config("B", sde_steps=1),
            _tiny_model_cfg(),
            offline_mode=False,
        )

    # (f) decode_be_conserved: NaN guard, H valence (2*off+diag <= 2), open-shell multiplicity (uhf=1)
    z_rad = np.array([6, 6, 1, 1, 1], dtype=np.int32)  # C2H3 (2*4 + 3 = 11 valence e- -> uhf=1)
    b_nan_dec, b_nan_fb = decode_be_conserved(z_rad, np.full((5, 5), float("nan")), charge=0.0, uhf=1)
    assert b_nan_dec is None and b_nan_fb.shape == (5, 5)
    # Construct continuous BE matrix trying to place 3 odd diagonals (quartet) on a uhf=1 doublet
    b_tri = np.zeros((5, 5), dtype=np.float64)
    b_tri[0, 0] = 1.0  # odd (C)
    b_tri[1, 1] = 1.0  # odd (C)
    b_tri[2, 2] = 1.0  # odd (H)
    b_tri[0, 1] = b_tri[1, 0] = 2.0
    b_tri[0, 3] = b_tri[3, 0] = 1.0
    b_tri[1, 4] = b_tri[4, 1] = 1.0
    b_dec, _ = decode_be_conserved(z_rad, b_tri, charge=0.0, uhf=1)
    assert b_dec is not None
    n_odd = int(np.sum(np.diag(b_dec) % 2 == 1))
    assert n_odd == 1  # Strictly doublet (<= uhf=1, matching parity), never triradical quartet!
    for i in range(len(z_rad)):
        if z_rad[i] == 1:
            off_i = int(b_dec[i].sum() - b_dec[i, i])
            assert 2 * off_i + int(b_dec[i, i]) <= 2
    assert parent_grouped_bootstrap({})["mean"] == 0.0

    # (g) Atomic buffer save sanitizes NaN -> null (strict JSON inside NPZ meta_json)
    buf = rlvr_buffer.PhysicsSearchEliteBuffer()
    rec_e = make_synthetic_dataset(1, seed=19)[0]
    assert rec_e.ts_coords_ang is not None
    ok_adm, _ = buf.admit(
        rec_e,
        rec_e.ts_coords_ang,
        _mk_ver(barrier_fwd=15.0, barrier_rev=18.0, grad_rms=1.0e-3, grad_max=2.0e-3),
        extra_metadata={"nan_metric": float("nan")},
    )
    assert ok_adm is True
    out_buf = tmp_path / "elite_buf.npz"
    buf.save(out_buf)
    with np.load(out_buf, allow_pickle=False) as npz:
        raw_meta = bytes(npz["meta_json"].tobytes()).decode("utf-8")
    assert "NaN" not in raw_meta
    parsed = json.loads(raw_meta)
    assert parsed["entries"][0]["metadata"]["nan_metric"] is None
    reloaded = rlvr_buffer.PhysicsSearchEliteBuffer.load(out_buf)
    assert len(reloaded) == 1

    # (h) Lazy rlvr/__init__.py never eagerly loads torch when importing rlvr.metrics
    code = (
        "import sys; import rxnrlvr.rlvr.metrics as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
        "assert hasattr(m, 'decode_be_conserved')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
