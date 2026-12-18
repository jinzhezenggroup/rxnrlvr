"""Unit tests for Milestone v3 Issue #10 items 2, 3, and 4 (flow tangent head, all-fail GRPO, A–F arms)."""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rxnrlvr.data import ReactionRecord, make_synthetic_dataset  # noqa: E402
from rxnrlvr.geometry import (  # noqa: E402
    approximate_be_from_graph,
    atomic_masses_au,
    covalent_adjacency,
)
from rxnrlvr.models.flow import (  # noqa: E402
    CANONICAL_MODE_SPACE,
    V3_OPTIONAL_STATE_PREFIXES,
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    center_masked,
    collate_records,
    convert_mode_space_torch,
    load_pretrained_partial,
    project_tangent_tr,
    project_zero_row_sum_be,
    sign_invariant_mode_loss,
)
from rxnrlvr.oracles import HarmonicSaddleMockOracle, MoleculeInput  # noqa: E402
from rxnrlvr.rlvr.trainer import (  # noqa: E402
    ARM_DISPLAY_NAMES,
    EMAState,
    EliteAdmissionConfig,
    PhysicsSearchEliteBuffer,
    SingleEndedRLVRTrainer,
    TrainConfig,
    analytic_per_dof_be_kl,
    analytic_per_dof_kl,
    compute_event_level_group_rewards,
    compute_grpo_group_advantages,
    compute_masked_group_advantages,
    evaluate_fixed_x0_direction_control,
    evaluate_single_ended_oracle,
    is_valid_event_result,
    load_checkpoint,
    make_arm_model_config,
    make_arm_train_config,
    normalize_arm_name,
    save_checkpoint,
    validate_arm_invariants,
)
from rxnrlvr.verifier.saddle import (  # noqa: E402
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
)


def _activate_heads(model: ConservedSaddleFlow, seed: int = 123) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.geom_head.proj.weight.copy_(0.2 * torch.randn(model.geom_head.proj.weight.shape, generator=gen))
        if model.be_head is not None:
            for layer in (model.be_head.pair[-1], model.be_head.diag[-1]):
                layer.weight.copy_(0.15 * torch.randn(layer.weight.shape, generator=gen))
                layer.bias.copy_(0.05 * torch.randn(layer.bias.shape, generator=gen))
        if model.mode_head is not None:
            model.mode_head.proj.weight.copy_(0.2 * torch.randn(model.mode_head.proj.weight.shape, generator=gen))
        if model.event_policy_head is not None:
            model.event_policy_head.pair_head[-1].weight.copy_(
                0.2 * torch.randn(model.event_policy_head.pair_head[-1].weight.shape, generator=gen)
            )
            model.event_policy_head.stop_head[-1].weight.copy_(
                0.2 * torch.randn(model.event_policy_head.stop_head[-1].weight.shape, generator=gen)
            )
        if model.cond_db_edge is not None:
            model.cond_db_edge[-1].weight.copy_(0.1 * torch.randn(model.cond_db_edge[-1].weight.shape, generator=gen))
        if model.cond_db_node is not None:
            model.cond_db_node[-1].weight.copy_(0.1 * torch.randn(model.cond_db_node[-1].weight.shape, generator=gen))


def _variable_radical_records() -> list[ReactionRecord]:
    recs = make_synthetic_dataset(2, seed=5)
    z6 = np.array([6, 6, 1, 1, 8, 1], dtype=np.int32)
    r6 = np.array(
        [
            [-1.2, 0.0, 0.0],
            [0.3, 0.1, 0.0],
            [-1.7, 0.9, 0.2],
            [-1.6, -0.8, -0.3],
            [1.6, 0.0, 0.1],
            [0.8, 0.9, 0.2],
        ],
        dtype=np.float64,
    )
    r6 = r6 - r6.mean(axis=0, keepdims=True)
    p6 = r6.copy()
    p6[5] += np.array([0.8, -0.3, 0.0])
    p6 = p6 - p6.mean(axis=0, keepdims=True)
    ts6 = 0.5 * (r6 + p6)
    adj_r6 = covalent_adjacency(z6, r6)
    adj_p6 = covalent_adjacency(z6, p6)
    rec6 = ReactionRecord(
        reaction_id="rad6",
        dataset="synthetic",
        atomic_numbers=z6,
        r_coords_ang=r6,
        p_coords_ang=p6,
        ts_coords_ang=ts6,
        b_r=approximate_be_from_graph(z6, adj_r6, charge=0.0, uhf=1).astype(np.float32),
        b_p=approximate_be_from_graph(z6, adj_p6, charge=0.0, uhf=1).astype(np.float32),
        charge=0.0,
        uhf=1,
        r_elec_cond=np.linspace(-0.2, 0.2, 24, dtype=np.float32).reshape(6, 4),
    )
    rec6.ensure_reactant_metadata()
    return [recs[0], rec6]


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
    n_evals: int = 10,
    v1_cart_unit: np.ndarray | None = None,
    v1_mw_unit: np.ndarray | None = None,
    b_p_irc: np.ndarray | None = None,
    x_p_irc_ang: np.ndarray | None = None,
) -> VerificationResult:
    ver = VerificationResult(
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
        v1_cart_unit=v1_cart_unit,
        irc_label=irc_label,
        irc_connected=(irc_label == "one_R"),
        irc_score=1.0 if irc_label == "one_R" else 0.0,
        channel_key=channel_key,
        channel_display=channel_key,
        x_p_irc_ang=x_p_irc_ang,
        b_p_irc=b_p_irc,
        spin_contamination=spin_contam,
        reward=reward,
        n_oracle_evals=n_evals,
    )
    if v1_mw_unit is not None:
        setattr(ver, "v1_mw_unit", v1_mw_unit)
    return ver


def _random_o3(seed: int, det_sign: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) * det_sign < 0.0:
        q[:, 0] *= -1.0
    assert abs(np.linalg.det(q) - det_sign) < 1.0e-12
    return q


def _canonical_mw_mode_for_rec(rec: ReactionRecord, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    masses = atomic_masses_au(rec.atomic_numbers)
    coords = rec.ts_coords_ang if rec.ts_coords_ang is not None else rec.r_coords_ang
    raw = rng.normal(size=(rec.n_atoms, 3))
    sqrt_m = np.sqrt(masses)[:, None]
    r_com = (masses[:, None] * coords).sum(axis=0, keepdims=True) / masses.sum()
    r = coords - r_com
    raw -= sqrt_m * ((sqrt_m * raw).sum(axis=0, keepdims=True) / masses.sum())
    inertia = sum(masses[i] * (np.dot(r[i], r[i]) * np.eye(3) - np.outer(r[i], r[i])) for i in range(rec.n_atoms))
    ang = np.cross(r, sqrt_m * raw).sum(axis=0)
    omega = np.linalg.pinv(inertia) @ ang
    raw -= sqrt_m * np.cross(omega[None, :], r)
    return raw / np.linalg.norm(raw)


@dataclass
class _BatchEvalRes:
    converged: np.ndarray
    energies_eh: np.ndarray
    forces_eh_bohr: np.ndarray | None = None
    s2_expectation: np.ndarray | None = None


class _CountingMockOracle:
    def __init__(self) -> None:
        self.calls: int = 0

    def evaluate_batch(self, mols: list[MoleculeInput], want_forces: bool = True) -> _BatchEvalRes:
        n = len(mols)
        self.calls += n
        _ = want_forces
        return _BatchEvalRes(
            converged=np.ones(n, dtype=bool),
            energies_eh=np.full(n, -10.0, dtype=np.float64),
        )


class _ScriptedVerifier:
    """Minimal deterministic verifier stub for testing trainer orthogonality, budgets, and GRPO."""

    def __init__(
        self,
        *,
        raw_mode: str = "all_fail",
        gad_mode: str = "one_r",
        verify_evals: int = 8,
        gad_evals: int = 12,
    ) -> None:
        self.oracle = _CountingMockOracle()
        self.cfg = RewardConfig()
        self.n_lanczos = 4
        self.use_exact_hessian = False
        self.check_irc = True
        self.irc_steps = 10
        self.delta_bohr = 2.0e-3
        self.raw_mode = raw_mode
        self.gad_mode = gad_mode
        self.verify_evals = int(verify_evals)
        self.gad_evals = int(gad_evals)
        self.verify_calls = 0
        self.gad_calls = 0
        self._fail_cycle = [
            ("clash", False, False, "not_run", -0.95),
            ("scf_fail", False, False, "not_run", -0.80),
            ("non_index1", True, False, "not_run", 0.35),     # spoofed positive -> must be capped <= 0
            ("index1_both_R", True, True, "both_R", 0.25),    # spoofed positive -> must be capped <= 0
            ("index1_no_R", True, True, "no_R", 0.90),        # spoofed positive -> must be capped <= 0
        ]

    def _build_res(self, mode: str, mol_ts: MoleculeInput, b_r: np.ndarray | None, evals: int, idx: int) -> VerificationResult:
        self.oracle.calls += evals
        n = mol_ts.n_atoms
        if mode == "one_r":
            chan = f"chan_{idx % 2}"
            b_p = b_r.copy() if b_r is not None else np.zeros((n, n), dtype=np.float32)
            v_mw = np.zeros((n, 3), dtype=np.float64)
            v_mw[0, 0] = 1.0
            v_mw[1, 0] = -1.0
            v_mw /= np.linalg.norm(v_mw)
            return _mk_ver(
                status="verified_one_R",
                converged=True,
                is_index1=True,
                irc_label="one_R",
                channel_key=chan,
                reward=1.35 + 0.1 * (idx % 2),
                grad_rms=8.0e-4,
                grad_max=1.5e-3,
                barrier_fwd=15.0 + 5.0 * (idx % 2),
                n_evals=evals,
                v1_mw_unit=v_mw,
                b_p_irc=b_p,
            )
        st, conv, idx1, irc, rew = self._fail_cycle[idx % len(self._fail_cycle)]
        return _mk_ver(
            status=st,
            converged=conv,
            is_index1=idx1,
            irc_label=irc,
            channel_key=None,
            reward=rew,
            n_evals=evals,
        )

    def verify_single_ended(
        self,
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
    ) -> VerificationResult:
        _ = (mol_r, b_pred, e_r_eh, seed_mode_mw)
        idx = self.verify_calls
        self.verify_calls += 1
        return self._build_res(self.raw_mode, mol_ts, b_r, self.verify_evals, idx)

    def search_and_verify_single_ended(
        self,
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        gad_steps: int = 16,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
    ) -> tuple[MoleculeInput, VerificationResult]:
        _ = (mol_r, b_pred, gad_steps, e_r_eh, seed_mode_mw)
        idx = self.gad_calls
        self.gad_calls += 1
        refined = MoleculeInput(
            mol_ts.atomic_numbers.copy(),
            mol_ts.coords_ang.copy() + 0.01,
            charge=mol_ts.charge,
            uhf=mol_ts.uhf,
        )
        return refined, self._build_res(self.gad_mode, refined, b_r, self.gad_evals, idx)


# ---------------------------------------------------------------------------
# 1. All-fail zero-advantage & on-policy decoupling (#10 item 3)
# ---------------------------------------------------------------------------
def test_all_fail_zero_advantage_and_defense_in_depth_capping() -> None:
    # Even if an unpatched verifier returns positive rewards on index1_no_R / non_index1 / invalid s2,
    # compute_grpo_group_advantages caps non-verified_one_R <= 0.0 and forces all-fail advantages == 0.0.
    group_fail = [
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=-0.95),
        _mk_ver(status="scf_fail", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=-0.80),
        _mk_ver(status="non_index1", converged=True, is_index1=False, irc_label="not_run", channel_key=None, reward=0.60),
        _mk_ver(status="index1_both_R", converged=True, is_index1=True, irc_label="both_R", channel_key=None, reward=0.40),
        _mk_ver(status="index1_no_R", converged=True, is_index1=True, irc_label="no_R", channel_key=None, reward=1.50),
        _mk_ver(status="verified_one_R", converged=True, is_index1=True, irc_label="one_R", channel_key="c_bad", reward=1.40, spin_contam=float("nan")),
        _mk_ver(status="verified_one_R", converged=False, is_index1=True, irc_label="one_R", channel_key="c_unconv", reward=1.40),
    ]
    adv, shaped, stats = compute_grpo_group_advantages(group_fail, known_channel_keys=set(), reward_cfg=RewardConfig())
    assert np.all(shaped <= 0.0)
    assert np.all(adv == 0.0)
    assert stats["is_all_fail"] is True
    assert stats["n_one_r"] == 0
    assert stats["all_fail_non_one_r_pos_adv_frac"] == 0.0

    # Mixed group with budget_exhausted slot: verified_one_R gets > 0, budget_exhausted gets exact 0.0.
    group_mixed = [
        _mk_ver(status="verified_one_R", reward=1.5, channel_key="c_ok"),
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=-0.9),
        _mk_ver(status="scf_fail", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=-0.8),
        _mk_ver(status="budget_exhausted", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=0.0),
    ]
    adv_m, _sh_m, st_m = compute_grpo_group_advantages(group_mixed)
    assert st_m["is_all_fail"] is False
    assert adv_m[0] > 0.0
    assert adv_m[1] < 0.0 and adv_m[2] < 0.0
    assert adv_m[3] == 0.0
    assert st_m["all_fail_non_one_r_pos_adv_frac"] == 0.0


def test_trainer_all_fail_zero_advantage_and_no_gad_pg_leakage() -> None:
    torch.manual_seed(7)
    recs = make_synthetic_dataset(2, seed=3)
    base_cfg = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)

    # Arm B with all-fail verifier & kl_beta=0, anchor_loss_weight=0 -> zero PG, weights strictly unchanged.
    model_b = ConservedSaddleFlow(make_arm_model_config(base_cfg, "B"))
    _activate_heads(model_b, seed=11)
    init_sd = {k: v.detach().clone() for k, v in model_b.state_dict().items()}
    cfg_b = make_arm_train_config(
        "B", rl_iterations=2, rxns_per_iter=2, group_size=4, sde_steps=4, ppo_epochs=1,
        kl_beta=0.0, anchor_loss_weight=0.0, checkpoint_call_milestones=(),
    )
    ver_b = _ScriptedVerifier(raw_mode="all_fail", gad_mode="one_r")
    tr_b = SingleEndedRLVRTrainer(model_b, cfg_b, device="cpu")
    out_b = tr_b.train_single_ended_rlvr(recs, ver_b)  # type: ignore[arg-type]
    assert ver_b.gad_calls == 0
    assert len(tr_b.elite_buffer) == 0 and len(tr_b.elite_archive) == 0
    assert out_b["all_fail_non_one_r_pos_adv_frac"] == 0.0
    assert out_b["n_all_fail_groups"] == out_b["n_total_groups"] == 4
    assert all(r["all_fail_non_one_r_pos_adv_frac"] == 0.0 and r["ppo_loss"] == 0.0 for r in out_b["history"])
    for k, v in model_b.state_dict().items():
        assert torch.allclose(v, init_sd[k], atol=1.0e-7), f"Arm B weight {k} moved on all-fail group!"

    # Arm E: raw fails while GAD succeeds -> GAD populates elite buffer, PG stays strictly 0.0 (no GAD leakage!).
    model_e = ConservedSaddleFlow(make_arm_model_config(base_cfg, "E"))
    _activate_heads(model_e, seed=12)
    cfg_e = make_arm_train_config(
        "E", rl_iterations=1, rxns_per_iter=1, group_size=3, sde_steps=4, ppo_epochs=1,
        gad_top_k_per_rxn=1, kl_beta=0.0, anchor_loss_weight=0.0, checkpoint_call_milestones=(),
    )
    ver_e = _ScriptedVerifier(raw_mode="all_fail", gad_mode="one_r")
    tr_e = SingleEndedRLVRTrainer(model_e, cfg_e, device="cpu")
    out_e = tr_e.train_single_ended_rlvr(recs[:1], ver_e)  # type: ignore[arg-type]
    assert ver_e.gad_calls == 1
    assert len(tr_e.elite_buffer) == 1
    assert out_e["history"][0]["ppo_loss"] == 0.0
    assert out_e["history"][0]["all_fail_non_one_r_pos_adv_frac"] == 0.0
    assert out_e["history"][0]["elite_cfm_loss"] > 0.0


# ---------------------------------------------------------------------------
# 2. [v-] tangent head, O(3) equivariance, L_mode, partial checkpoint load
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("det_sign", [1.0, -1.0])
@pytest.mark.parametrize("mode_space", ["mass_weighted", "cartesian"])
def test_tangent_head_o3_equivariance_eckart_and_sign_invariance(det_sign: float, mode_space: str) -> None:
    torch.manual_seed(17)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=24, vec_dim=10, edge_dim=16, n_layers=2,
        n_rbf=10, n_rbf_endpoint=6, predict_mode=True, mode_loss_weight=0.5, mode_space=mode_space,
    )
    model = ConservedSaddleFlow(cfg).double().eval()
    _activate_heads(model, seed=21)
    recs = _variable_radical_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    gen = torch.Generator().manual_seed(9)
    x_cur, b_cur = model.draw_prior(batch, deterministic=False, generator=gen)
    t = torch.tensor([0.3, 0.7], dtype=torch.float64)

    with torch.no_grad():
        x1, b1, u = model.forward_with_mode(x_cur, b_cur, t, batch)
    assert u is not None

    # Unit norm, zero padding, and TR orthogonality
    for i, rec in enumerate(recs):
        n = rec.n_atoms
        ui = u[i, :n].numpy()
        xi = x1[i, :n].numpy()
        assert abs(float(np.linalg.norm(ui)) - 1.0) < 1.0e-5
        if n < batch.max_atoms:
            assert float(u[i, n:].abs().max().item()) == 0.0
        w = atomic_masses_au(rec.atomic_numbers) if mode_space == "mass_weighted" else np.ones(n)
        sw = np.sqrt(w)[:, None]
        com = (w[:, None] * xi).sum(axis=0, keepdims=True) / w.sum()
        # Translation orthogonality: sum sqrt(w) u = 0
        assert float(np.linalg.norm((sw * ui).sum(axis=0))) < 1.0e-5
        # Rotation orthogonality: sum (r - com) x (sqrt(w) u) = 0
        assert float(np.linalg.norm(np.cross(xi - com, sw * ui).sum(axis=0))) < 1.0e-5

    # O(3) rotation / reflection + translation
    q = torch.as_tensor(_random_o3(101 if det_sign > 0 else 202, det_sign), dtype=torch.float64)
    shift = torch.tensor([[[3.5, -1.7, 2.2]]], dtype=torch.float64)
    b_rot = copy.copy(batch)
    b_rot.r_pos = center_masked(batch.r_pos @ q.T + shift, batch.mask)
    x_rot = center_masked(x_cur @ q.T + shift, batch.mask)

    with torch.no_grad():
        x1_r, b1_r, u_r = model.forward_with_mode(x_rot, b_cur, t, b_rot)
    assert u_r is not None
    m = batch.mask.unsqueeze(-1).to(torch.float64)
    assert float((x1_r - (x1 @ q.T) * m).abs().max().item()) < 2.0e-5
    assert float((b1_r - b1).abs().max().item()) < 2.0e-5
    assert float((u_r - (u @ q.T) * m).abs().max().item()) < 2.0e-5

    # Sign-invariant L_mode = 1 - <u_hat, u_ts>^2
    l_same = sign_invariant_mode_loss(u, u, batch.mask)
    l_flip = sign_invariant_mode_loss(-u, u, batch.mask)
    assert float(l_same.item()) < 1.0e-6
    assert abs(float(l_same.item() - l_flip.item())) < 1.0e-12


def test_tangent_head_nonzero_init_grad_degenerate_and_space_conversion() -> None:
    torch.manual_seed(23)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=16, vec_dim=8, edge_dim=12, n_layers=1,
        n_rbf=8, n_rbf_endpoint=6, predict_mode=True, mode_loss_weight=1.0,
    )
    model = ConservedSaddleFlow(cfg)
    recs = make_synthetic_dataset(2, seed=2)
    modes = [_canonical_mw_mode_for_rec(r, seed=i + 1) for i, r in enumerate(recs)]
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=True, mode_vecs=modes)
    out = model.cfm_loss(batch, generator=torch.Generator().manual_seed(5))
    assert float(out["mode"].item()) >= 0.0
    out["mode"].backward()
    assert model.mode_head is not None and model.mode_head.proj.weight.grad is not None
    grad_norm = float(model.mode_head.proj.weight.grad.norm().item())
    assert math.isfinite(grad_norm) and grad_norm > 0.0

    # Degenerate collinear (N=3) + empty mode_mask -> NaN-free backward
    z3 = np.array([8, 6, 8], dtype=np.int32)
    r3 = np.array([[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    ts3 = r3.copy()
    ts3[2, 0] += 0.2
    rec_lin = ReactionRecord("co2", "syn", z3, r3, charge=0.0, uhf=0, ts_coords_ang=ts3)
    b_lin = collate_records([rec_lin], device="cpu", mode="single_ended", include_targets=True)
    b_lin.mode_vec = torch.zeros_like(b_lin.r_pos)
    b_lin.mode_mask = torch.zeros(1, dtype=torch.bool)
    model.zero_grad()
    out_lin = model.cfm_loss(b_lin)
    assert float(out_lin["mode"].item()) == 0.0
    out_lin["total"].backward()
    assert all(torch.all(torch.isfinite(p.grad)) for p in model.parameters() if p.grad is not None)

    # Space conversion MW -> Cart -> MW round-trip up to sign
    u_mw = torch.as_tensor(modes[0], dtype=torch.float64).unsqueeze(0)
    z0 = torch.as_tensor(recs[0].atomic_numbers, dtype=torch.long).unsqueeze(0)
    x0 = torch.as_tensor(recs[0].ts_coords_ang, dtype=torch.float64).unsqueeze(0)  # type: ignore[arg-type]
    m0 = torch.ones((1, recs[0].n_atoms), dtype=torch.bool)
    u_c = convert_mode_space_torch(u_mw, z0, m0, src_space="mass_weighted", dst_space="cartesian", coords=x0, tr_project=True)
    u_rt = convert_mode_space_torch(u_c, z0, m0, src_space="cartesian", dst_space="mass_weighted", coords=x0, tr_project=True)
    assert float(sign_invariant_mode_loss(u_mw, u_rt, m0).item()) < 1.0e-10


def test_se3d_style_partial_checkpoint_loading(tmp_path: Path) -> None:
    torch.manual_seed(31)
    v2_cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=20, vec_dim=8, edge_dim=16, n_layers=2,
        n_rbf=10, n_rbf_endpoint=6, predict_mode=False, factorized_event=False,
    )
    v2_model = ConservedSaddleFlow(v2_cfg).eval()
    _activate_heads(v2_model, seed=32)
    ema = EMAState(v2_model, decay=0.999)
    ckpt = tmp_path / "se3d_seed0.pt"
    save_checkpoint(ckpt, v2_model, ema_state=ema, metadata={"stage": "sft"})

    recs = _variable_radical_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False)
    x_cur, b_cur = v2_model.draw_prior(batch, deterministic=True)
    t = torch.tensor([0.5, 0.5])
    with torch.no_grad():
        x_ref, b_ref = v2_model(x_cur, b_cur, t, batch)

    # Upgrade to D1 (predict_mode=True)
    d1_model, meta_d1 = load_checkpoint(ckpt, device="cpu", config_overrides={"predict_mode": True, "mode_loss_weight": 0.5})
    d1_model.eval()
    assert meta_d1["partial_load"]["unexpected_keys"] == []
    assert all(k.startswith("mode_head.") for k in meta_d1["partial_load"]["missing_keys"])
    with torch.no_grad():
        x_d1, b_d1 = d1_model(x_cur, b_cur, t, batch)
    assert torch.allclose(x_d1, x_ref, atol=1.0e-6)
    assert torch.allclose(b_d1, b_ref, atol=1.0e-6)

    # Upgrade to F (predict_mode=True, factorized_event=True) -> zero-init residual keeps initial (x1, b1) identical!
    f_model, meta_f = load_checkpoint(
        ckpt, device="cpu", config_overrides={"predict_mode": True, "factorized_event": True}
    )
    f_model.eval()
    assert all(k.startswith(V3_OPTIONAL_STATE_PREFIXES) for k in meta_f["partial_load"]["missing_keys"])
    with torch.no_grad():
        x_f, b_f, u_f = f_model.forward_with_mode(x_cur, b_cur, t, batch, cond_delta_b=torch.zeros_like(b_cur))
    assert u_f is not None
    assert torch.allclose(x_f, x_ref, atol=1.0e-6)
    assert torch.allclose(b_f, b_ref, atol=1.0e-6)

    # Reject disallowed missing backbone key, unexpected key, and shape mismatch
    sd = {k: v.clone() for k, v in v2_model.state_dict().items()}
    bad_miss = {k: v for k, v in sd.items() if k != "in_norm.weight"}
    with pytest.raises(RuntimeError, match="disallowed missing"):
        load_pretrained_partial(d1_model, bad_miss)
    bad_unexp = dict(sd, **{"bogus.weight": torch.zeros(1)})
    with pytest.raises(RuntimeError, match="disallowed unexpected"):
        load_pretrained_partial(d1_model, bad_unexp)
    bad_shape = dict(sd, **{"in_norm.weight": torch.zeros(999)})
    with pytest.raises(RuntimeError, match="shape mismatch"):
        load_pretrained_partial(d1_model, bad_shape)


# ---------------------------------------------------------------------------
# 3. Joint (X, B) ODE-SDE parity & BE conservation (#6 c2)
# ---------------------------------------------------------------------------
def test_joint_sde_log_prob_parity_be_conservation_and_kl() -> None:
    torch.manual_seed(41)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=20, vec_dim=8, edge_dim=16, n_layers=2,
        n_rbf=10, n_rbf_endpoint=6, sde_noise_scale_b=0.25,
    )
    model = ConservedSaddleFlow(cfg).double().eval()
    _activate_heads(model, seed=42)
    ref = copy.deepcopy(model).eval()

    recs = _variable_radical_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    traj = model.sample_sde(batch, n_steps=6, noise_scale=0.30, noise_scale_b=0.25, generator=torch.Generator().manual_seed(7))
    lp_eval, _means, _stds = model.evaluate_sde_policy(traj, batch, noise_scale=0.30, noise_scale_b=0.25)
    assert float((lp_eval - traj.log_probs).abs().max().item()) < 1.0e-5

    # Exact BE symmetry & float64 zero-sum drift across every SDE step
    for k in range(traj.bs.shape[0]):
        db = traj.bs[k] - batch.b_r
        assert float((db - db.transpose(1, 2)).abs().max().item()) == 0.0
        assert float(db.sum(dim=(1, 2)).abs().max().item()) < 1.0e-14

    # Exact zero KL at theta == ref; strictly positive after perturbing be_head
    for k in range(traj.log_probs.shape[0]):
        _, mx, sx, mb, sb = model.evaluate_sde_step_joint(traj, batch, k, noise_scale=0.30, noise_scale_b=0.25)
        _, rmx, _, rmb, _ = ref.evaluate_sde_step_joint(traj, batch, k, noise_scale=0.30, noise_scale_b=0.25)
        assert sb > 0.0
        assert float(analytic_per_dof_kl(mx, rmx, sx, batch.mask).abs().max().item()) == 0.0
        assert float(analytic_per_dof_be_kl(mb, rmb, sb, batch.mask).abs().max().item()) == 0.0

    assert model.be_head is not None
    with torch.no_grad():
        model.be_head.pair[-1].weight.add_(0.05)
    _, _, _, mb2, sb0 = model.evaluate_sde_step_joint(traj, batch, 0, noise_scale=0.30, noise_scale_b=0.25)
    _, _, _, rmb0, _ = ref.evaluate_sde_step_joint(traj, batch, 0, noise_scale=0.30, noise_scale_b=0.25)
    assert float(analytic_per_dof_be_kl(mb2, rmb0, sb0, batch.mask).min().item()) > 0.0


# ---------------------------------------------------------------------------
# 4. Factorized event policy p_phi(ΔB | R) & firewall (#10 item 4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("det_sign", [1.0, -1.0])
def test_factorized_event_policy_conservation_o3_and_exact_log_prob(det_sign: float) -> None:
    torch.manual_seed(51)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=20, vec_dim=8, edge_dim=16, n_layers=2,
        n_rbf=10, n_rbf_endpoint=6, predict_mode=True, factorized_event=True,
        event_max_breaks=3, event_max_forms=3, event_policy_detach_backbone=True,
    )
    model = ConservedSaddleFlow(cfg).double().eval()
    _activate_heads(model, seed=52)
    ref = copy.deepcopy(model).eval()

    recs = _variable_radical_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    rollout = model.sample_event_policy(batch, forbid_noop=True, generator=torch.Generator().manual_seed(13))
    db = rollout.delta_b
    bp = batch.b_r + db

    # Exact symmetry, exact zero-row-sum, exact zero-total-sum, and valid BE bounds
    assert float((db - db.transpose(1, 2)).abs().max().item()) == 0.0
    assert float(db.sum(dim=-1).abs().max().item()) < 1.0e-15
    assert float(db.sum(dim=(1, 2)).abs().max().item()) < 1.0e-15
    for i, rec in enumerate(recs):
        n = rec.n_atoms
        bpi = bp[i, :n, :n]
        off = bpi[~torch.eye(n, dtype=torch.bool)]
        diag = torch.diagonal(bpi)
        assert float(off.min().item()) >= -1.0e-6 and float(off.max().item()) <= 3.0 + 1.0e-6
        assert float(diag.min().item()) >= -1.0e-6 and float(diag.max().item()) <= 8.0 + 1.0e-6
        assert float(db[i, :n, :n].abs().sum().item()) > 0.0  # forbid_noop=True

    # Exact log-prob parity and zero KL at phi == ref
    ev_new = model.evaluate_event_policy(rollout, batch)
    ev_ref = ref.evaluate_event_policy(rollout, batch)
    assert float((ev_new["log_prob"] - rollout.log_prob).abs().max().item()) < 1.0e-6
    assert torch.allclose(ev_new["delta_b"], db, atol=1.0e-12)
    assert float(model.event_policy_kl(ev_new, ev_ref).abs().max().item()) == 0.0
    assert float(ev_new["entropy"].min().item()) >= 0.0

    # O(3) invariance (including reflections + translation)
    q = torch.as_tensor(_random_o3(301 if det_sign > 0 else 402, det_sign), dtype=torch.float64)
    shift = torch.tensor([[[2.0, -3.0, 1.5]]], dtype=torch.float64)
    b_rot = copy.copy(batch)
    b_rot.r_pos = center_masked(batch.r_pos @ q.T + shift, batch.mask)
    ev_rot = model.evaluate_event_policy(rollout, b_rot)
    assert float((ev_rot["log_prob"] - ev_new["log_prob"]).abs().max().item()) < 1.0e-5
    assert float((ev_rot["entropy"] - ev_new["entropy"]).abs().max().item()) < 1.0e-5

    # Gradients flow into event_policy_head, NOT into geom_head / mode_head / backbone (detach=True)
    model.train()
    model.zero_grad()
    ev_tr = model.evaluate_event_policy(rollout, batch)
    (-ev_tr["log_prob"].mean()).backward()
    assert model.event_policy_head is not None
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.event_policy_head.parameters())
    assert all(p.grad is None for p in model.geom_head.parameters())
    assert all(p.grad is None for p in model.layers.parameters())

    # Single-atom edge case (P = 0) does not crash
    rec1 = ReactionRecord("h_atom", "syn", np.array([1], np.int32), np.zeros((1, 3)), charge=0.0, uhf=1)
    b1 = collate_records([rec1], device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    r1 = model.eval().sample_event_policy(b1, forbid_noop=True)
    assert float(r1.delta_b.abs().max().item()) == 0.0
    assert float(r1.log_prob.abs().max().item()) == 0.0

    # Zero-row-sum projection helper check
    raw = torch.randn((2, batch.max_atoms, batch.max_atoms), dtype=torch.float64)
    pz = project_zero_row_sum_be(raw, batch.mask)
    assert float((pz - pz.transpose(1, 2)).abs().max().item()) == 0.0
    assert float(pz.sum(dim=-1).abs().max().item()) < 1.0e-15


def test_single_ended_firewall_blocks_all_targets_and_cond_db() -> None:
    recs = make_synthetic_dataset(2, seed=4)
    modes = [_canonical_mw_mode_for_rec(r) for r in recs]
    with pytest.raises(ValueError, match="firewall violation"):
        collate_records(recs, device="cpu", mode="single_ended", include_targets=False, mode_vecs=modes)

    cfg_nf = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, predict_mode=True, factorized_event=False)
    model_nf = ConservedSaddleFlow(cfg_nf).eval()
    clean = collate_records(recs, device="cpu", mode="single_ended", include_targets=False)
    clean_with_mode = copy.copy(clean)
    clean_with_mode.mode_vec = torch.zeros_like(clean.r_pos)
    with pytest.raises(ValueError, match="firewall violation"):
        model_nf.predict_mode(clean_with_mode)
    clean_with_db = copy.copy(clean)
    clean_with_db.cond_delta_b = torch.zeros_like(clean.b_r)
    with pytest.raises(ValueError, match="firewall violation"):
        model_nf.sample_ode(clean_with_db, n_steps=2)

    cfg_f = cfg_nf.with_overrides(factorized_event=True)
    model_f = ConservedSaddleFlow(cfg_f).eval()
    leaked = collate_records(recs, device="cpu", mode="single_ended", include_targets=True)
    with pytest.raises(ValueError, match="firewall violation"):
        model_f.sample_event_policy(leaked)


# ---------------------------------------------------------------------------
# 5. Physics-search elite buffer admission, sampling, Kabsch rotation, I/O
# ---------------------------------------------------------------------------
def test_elite_buffer_gate_sampling_kabsch_and_roundtrip(tmp_path: Path) -> None:
    recs = _variable_radical_records()
    rec0, rec1 = recs[0], recs[1]
    assert rec0.ts_coords_ang is not None and rec0.b_r is not None and rec0.b_p is not None
    assert rec1.ts_coords_ang is not None and rec1.b_r is not None and rec1.b_p is not None

    buf = PhysicsSearchEliteBuffer(
        EliteAdmissionConfig(
            multi_channel=True,
            require_stationary_grad=True,
            max_grad_rms_eh_bohr=2.5e-3,
            max_grad_max_eh_bohr=5.0e-3,
            max_spin_contamination=0.20,
            require_mode_vec=True,
        )
    )
    v0 = _canonical_mw_mode_for_rec(rec0, seed=1)
    # Reject invalid candidates
    rejects = [
        (_mk_ver(converged=False, v1_mw_unit=v0), "not_converged"),
        (_mk_ver(is_index1=False, v1_mw_unit=v0), "not_index1"),
        (_mk_ver(status="index1_no_R", irc_label="no_R", v1_mw_unit=v0), "not_one_r"),
        (_mk_ver(grad_rms=5.0e-3, v1_mw_unit=v0), "high_grad_rms"),
        (_mk_ver(grad_max=9.0e-3, v1_mw_unit=v0), "high_grad_max"),
        (_mk_ver(barrier_fwd=250.0, v1_mw_unit=v0), "barrier_out_of_range"),
        (_mk_ver(spin_contam=0.50, v1_mw_unit=v0), "high_spin_contamination"),
        (_mk_ver(spin_contam=float("nan"), v1_mw_unit=v0), "invalid_spin_state"),
        (_mk_ver(v1_mw_unit=None, v1_cart_unit=None), "missing_mode_vec"),
    ]
    for vr, expected_reason in rejects:
        ok, reason = buf.admit(rec0, rec0.ts_coords_ang, vr)
        assert (ok, reason) == (False, expected_reason)
    assert len(buf) == 0

    # Kabsch alignment rotates [v-] by exact same proper rotation R (no distortion!)
    q_rot = _random_o3(77, 1.0)
    ts0_rot = rec0.ts_coords_ang @ q_rot.T + np.array([[5.0, -3.0, 2.0]])
    v0_rot = v0 @ q_rot.T
    ok, reason = buf.admit(
        rec0,
        ts0_rot,
        _mk_ver(channel_key="chan_low", barrier_fwd=10.0, barrier_rev=float("nan"), n_evals=42, v1_mw_unit=v0_rot, b_p_irc=rec0.b_p),
        source="gad",
        search_cost_evals=55,
        discovered_at_oracle_calls=12_000,
    )
    assert ok and reason == "admitted"
    e0 = buf.store[(rec0.reaction_id, "chan_low")]
    assert e0.mode_vec is not None
    assert e0.search_cost_evals == 55
    assert e0.barrier_fwd_kcal == 10.0
    assert e0.product_graph_key
    assert e0.mode_space == CANONICAL_MODE_SPACE
    # Compare against Kabsch-aligned original (ts0 -> r0) rotated v0
    from rxnrlvr.rlvr.trainer import _kabsch_align_with_rotation

    _ts_ref, r_ref = _kabsch_align_with_rotation(rec0.ts_coords_ang, rec0.r_coords_ang)
    v0_expected = v0 @ r_ref.T
    cos = abs(float(np.sum(e0.mode_vec * v0_expected)))
    assert 1.0 - cos * cos < 1.0e-10

    # Admit two more entries: chan_low on rec1 (so chan_low appears twice) and chan_high on rec0 (higher E_a)
    v1 = _canonical_mw_mode_for_rec(rec1, seed=2)
    assert buf.admit(
        rec1, rec1.ts_coords_ang,
        _mk_ver(channel_key="chan_low", barrier_fwd=10.0, v1_mw_unit=v1, b_p_irc=rec1.b_p),
        discovered_at_oracle_calls=20_000,
    )[0]
    assert buf.admit(
        rec0, rec0.ts_coords_ang,
        _mk_ver(channel_key="chan_high", barrier_fwd=40.0, v1_mw_unit=v0, b_p_irc=rec0.b_p),
        discovered_at_oracle_calls=35_000,
    )[0]

    # Channel balancing (when barrier_temp=None): chan_low (2 entries) and chan_high (1 entry) each sum to 0.5
    pool = buf.entries()
    w_bal = buf.sampling_weights(pool, barrier_temp_kcal=None, channel_balanced=True)
    p_low = sum(float(w_bal[i]) for i, e in enumerate(pool) if e.channel_key == "chan_low")
    p_high = sum(float(w_bal[i]) for i, e in enumerate(pool) if e.channel_key == "chan_high")
    assert abs(p_low - 0.5) < 1.0e-12 and abs(p_high - 0.5) < 1.0e-12

    # Low-barrier weighting: chan_low (10 kcal/mol) beats chan_high (40 kcal/mol) by exp(30/15) = exp(2)
    w_lb = buf.sampling_weights(pool, barrier_temp_kcal=15.0, channel_balanced=True)
    pl = sum(float(w_lb[i]) for i, e in enumerate(pool) if e.channel_key == "chan_low")
    ph = sum(float(w_lb[i]) for i, e in enumerate(pool) if e.channel_key == "chan_high")
    assert abs((pl / ph) - math.exp(2.0)) < 1.0e-10

    # Oracle-call cutoff (15k snapshot)
    assert len(buf.entries(max_oracle_calls_cutoff=15_000)) == 1
    assert len(buf.entries(max_oracle_calls_cutoff=25_000)) == 2

    # Pickle-free round-trip serialization (variable sizes + nan + empty buffer)
    p_buf = tmp_path / "elites.npz"
    buf.save(p_buf)
    loaded = PhysicsSearchEliteBuffer.load(p_buf)
    assert len(loaded) == 3
    le0 = loaded.store[(rec0.reaction_id, "chan_low")]
    assert np.allclose(le0.ts_coords_ang, e0.ts_coords_ang, atol=0.0)
    assert le0.mode_vec is not None and np.allclose(le0.mode_vec, e0.mode_vec, atol=0.0)
    assert math.isnan(le0.barrier_rev_kcal)
    assert le0.search_cost_evals == 55
    assert loaded.rejected_counts == buf.rejected_counts
    # Strictly product-coordinate-free ReactionRecord
    r_d0 = le0.to_reaction_record(include_mode=False)
    r_d1 = le0.to_reaction_record(include_mode=True)
    assert r_d0.p_coords_ang is None and "mode_vec" not in r_d0.metadata
    assert r_d1.p_coords_ang is None and "mode_vec" in r_d1.metadata

    # Empty buffer round-trip
    p_empty = tmp_path / "empty.npz"
    PhysicsSearchEliteBuffer().save(p_empty)
    assert len(PhysicsSearchEliteBuffer.load(p_empty)) == 0


# ---------------------------------------------------------------------------
# 6. Orthogonal arm matrix, milestones, offline D0/D1/F0, Arm F, fixed-x0
# ---------------------------------------------------------------------------
def test_orthogonal_arm_presets_and_runtime_invariant_assertions() -> None:
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1)
    assert normalize_arm_name("D") == "D1"
    assert normalize_arm_name("Frozen_SFT") == "A"
    assert normalize_arm_name("Event_RL_Plus_Distill") == "F"

    for arm in ARM_DISPLAY_NAMES:
        tcfg = make_arm_train_config(arm)
        mcfg = make_arm_model_config(base, arm)
        validate_arm_invariants(tcfg, mcfg)
        if arm in {"B", "C", "D1", "E", "F"}:
            assert tcfg.max_oracle_calls == 45_000
            assert tcfg.checkpoint_call_milestones == (15_000, 30_000, 45_000)

    # Leak rejections
    with pytest.raises(ValueError):
        make_arm_train_config("B", enable_gad_self_play=True)
    with pytest.raises(ValueError):
        make_arm_train_config("B", elite_loss_weight=0.1)
    with pytest.raises(ValueError):
        make_arm_train_config("B", enable_elite_admission=True)
    with pytest.raises(ValueError):
        make_arm_train_config("C", enable_policy_grad=True)
    with pytest.raises(ValueError):
        make_arm_train_config("C", enable_gad_self_play=True)
    with pytest.raises(ValueError):
        make_arm_train_config("D0", mode_loss_weight=0.1)
    with pytest.raises(ValueError):
        make_arm_train_config("F", pg_space="coord")
    with pytest.raises(ValueError):
        make_arm_train_config("F0", enable_policy_grad=True)
    with pytest.raises(ValueError):
        make_arm_train_config("A", max_oracle_calls=10)

    # Post-creation mutation caught by SingleEndedRLVRTrainer.__init__
    cfg_b = make_arm_train_config("B")
    cfg_b.enable_gad_self_play = True
    with pytest.raises(ValueError):
        SingleEndedRLVRTrainer(ConservedSaddleFlow(base), cfg_b, device="cpu")

    # Model/train config mismatch caught (D1 requires predict_mode=True)
    with pytest.raises(ValueError):
        validate_arm_invariants(make_arm_train_config("D1"), base.with_overrides(predict_mode=False))


def test_arm_a_zero_calls_arm_c_raw_only_and_milestone_hard_budget(tmp_path: Path) -> None:
    torch.manual_seed(61)
    recs = make_synthetic_dataset(2, seed=6)
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)

    # Arm A: 0 oracle calls
    ver_a = _ScriptedVerifier(raw_mode="one_r")
    tr_a = SingleEndedRLVRTrainer(ConservedSaddleFlow(make_arm_model_config(base, "A")), make_arm_train_config("A"), device="cpu")
    out_a = tr_a.train_single_ended_rlvr(recs, ver_a, checkpoint_path=tmp_path / "arm_A.pt")  # type: ignore[arg-type]
    assert out_a["total_oracle_calls"] == 0 and ver_a.oracle.calls == 0
    assert (tmp_path / "arm_A.pt").exists()

    # Arm C: pure raw one_R distillation, no PG, no GAD, milestone checkpoints, strict hard budget
    ver_c = _ScriptedVerifier(raw_mode="one_r", verify_evals=10)
    cfg_c = make_arm_train_config(
        "C", rl_iterations=10, rxns_per_iter=1, group_size=2, sde_steps=3,
        max_oracle_calls=50, checkpoint_call_milestones=(20, 40, 50), strict_hard_budget=True,
        verify_call_reserve=10, anchor_loss_weight=0.0,
    )
    tr_c = SingleEndedRLVRTrainer(ConservedSaddleFlow(make_arm_model_config(base, "C")), cfg_c, device="cpu")
    out_c = tr_c.train_single_ended_rlvr(
        recs[:1], ver_c, checkpoint_path=tmp_path / "arm_C.pt", elite_buffer_path=tmp_path / "buf_C.npz"  # type: ignore[arg-type]
    )
    assert ver_c.gad_calls == 0
    assert out_c["stop_reason"] == "budget_exhausted_oracle_calls"
    assert out_c["total_oracle_calls"] <= 50
    assert all(r["ppo_loss"] == 0.0 for r in out_c["history"])
    assert len(tr_c.elite_buffer) > 0
    assert (tmp_path / "buf_C.npz").exists()
    # Milestone checkpoints saved with valid SHA-256
    assert len(out_c["milestone_checkpoints"]) >= 2
    for mc in out_c["milestone_checkpoints"]:
        p = Path(mc["path"])
        assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == mc["sha256"]


def test_paired_offline_d0_vs_d1_and_f0_zero_oracle_calls(tmp_path: Path) -> None:
    torch.manual_seed(71)
    recs = _variable_radical_records()
    buf = PhysicsSearchEliteBuffer()
    for i, rec in enumerate(recs):
        assert rec.ts_coords_ang is not None and rec.b_p is not None
        ok, _ = buf.admit(
            rec, rec.ts_coords_ang,
            _mk_ver(channel_key=f"ch_{i}", v1_mw_unit=_canonical_mw_mode_for_rec(rec, seed=i + 10), b_p_irc=rec.b_p),
            discovered_at_oracle_calls=1_000 * (i + 1),
        )
        assert ok
    buf_path = buf.save(tmp_path / "frozen_elites.npz")

    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)
    sft_model = ConservedSaddleFlow(base)
    sft_path = save_checkpoint(tmp_path / "se3d.pt", sft_model, ema_state=EMAState(sft_model))

    # D0 (no [v-]) and D1 (with [v-]) from the exact same frozen buffer & checkpoint, 0 oracle calls
    m_d0, _ = load_checkpoint(sft_path, config_overrides={"predict_mode": True, "mode_loss_weight": 0.0})
    m_d1, _ = load_checkpoint(sft_path, config_overrides={"predict_mode": True, "mode_loss_weight": 0.5})
    assert m_d0.mode_head is not None and m_d1.mode_head is not None
    m_d1.mode_head.load_state_dict(m_d0.mode_head.state_dict())
    d0_mode_w0 = m_d0.mode_head.proj.weight.detach().clone()

    tr_d0 = SingleEndedRLVRTrainer(m_d0, make_arm_train_config("D0", offline=True, seed=9, elite_batch_size=2, anchor_loss_weight=0.0, rl_lr=1.0e-3))
    tr_d1 = SingleEndedRLVRTrainer(m_d1, make_arm_train_config("D1", offline=True, seed=9, elite_batch_size=2, anchor_loss_weight=0.0, rl_lr=1.0e-3))
    out_d0 = tr_d0.train_offline_distill(buf_path, steps=4, eval_every=2, checkpoint_path=tmp_path / "d0.pt")
    out_d1 = tr_d1.train_offline_distill(buf_path, steps=4, eval_every=2, checkpoint_path=tmp_path / "d1.pt")
    assert out_d0["oracle_calls_used"] == 0 and out_d1["oracle_calls_used"] == 0
    assert all(h["mode_loss"] == 0.0 for h in out_d0["history"])
    assert any(h["mode_loss"] > 0.0 for h in out_d1["history"])
    assert torch.allclose(m_d0.mode_head.proj.weight, d0_mode_w0)
    assert not torch.allclose(m_d1.mode_head.proj.weight, d0_mode_w0)

    # F0 (pure supervised factorized event + geometry + mode, 0 oracle calls, no PG)
    m_f0, _ = load_checkpoint(sft_path, config_overrides={"predict_mode": True, "mode_loss_weight": 0.5, "factorized_event": True})
    tr_f0 = SingleEndedRLVRTrainer(m_f0, make_arm_train_config("F0", seed=9, elite_batch_size=2, anchor_loss_weight=0.0, rl_lr=1.0e-3))
    out_f0 = tr_f0.train_offline_distill(buf_path, steps=4, eval_every=2, checkpoint_path=tmp_path / "f0.pt")
    assert out_f0["oracle_calls_used"] == 0
    assert all(h["event_nll"] > 0.0 and math.isfinite(h["total_loss"]) for h in out_f0["history"])


def test_arm_f_online_event_rl_and_event_reward_monotonicity(tmp_path: Path) -> None:
    # Event-level reward monotonicity: novel > known, low barrier > high barrier, low cost > high cost, non-one_R <= 0
    res_list = [
        _mk_ver(channel_key="novel_low_fast", barrier_fwd=10.0),
        _mk_ver(channel_key="novel_low_slow", barrier_fwd=10.0),
        _mk_ver(channel_key="novel_high_fast", barrier_fwd=60.0),
        _mk_ver(channel_key="known_low_fast", barrier_fwd=10.0),
        _mk_ver(channel_key="novel_low_fast", barrier_fwd=10.0),  # duplicate
        _mk_ver(status="index1_no_R", irc_label="no_R", channel_key=None, reward=1.5),
    ]
    costs = [20, 200, 20, 20, 20, 10]
    ev_r = compute_event_level_group_rewards(res_list, costs, known_channel_keys={"known_low_fast"})
    assert ev_r[0] > ev_r[1]  # faster search beats slower
    assert ev_r[0] > ev_r[2]  # lower barrier beats higher
    assert ev_r[0] > ev_r[3]  # novel beats known
    assert ev_r[0] > ev_r[4]  # first occurrence beats duplicate
    assert ev_r[5] <= 0.0     # non-one_R strictly capped <= 0

    # Arm F closed-loop smoke
    torch.manual_seed(81)
    recs = make_synthetic_dataset(2, seed=8)
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)
    m_f = ConservedSaddleFlow(make_arm_model_config(base, "F"))
    cfg_f = make_arm_train_config(
        "F", rl_iterations=2, rxns_per_iter=1, group_size=3, sde_steps=3, ppo_epochs=1,
        max_oracle_calls=500, checkpoint_call_milestones=(), anchor_loss_weight=0.0,
    )
    ver_f = _ScriptedVerifier(gad_mode="one_r", gad_evals=10)
    tr_f = SingleEndedRLVRTrainer(m_f, cfg_f, device="cpu")
    out_f = tr_f.train_single_ended_rlvr(recs[:1], ver_f, checkpoint_path=tmp_path / "arm_F.pt")  # type: ignore[arg-type]
    assert out_f["iterations_completed"] == 2
    assert ver_f.verify_calls == 0 and ver_f.gad_calls == 6
    assert out_f["all_fail_non_one_r_pos_adv_frac"] == 0.0
    assert len(tr_f.elite_buffer) > 0
    assert all(h["event_policy_entropy"] >= 0.0 and math.isfinite(h["ppo_loss"]) for h in out_f["history"])


def test_fixed_x0_paired_direction_control() -> None:
    torch.manual_seed(91)
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None and rec.b_p is not None
    oracle = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    verifier = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=16)

    cfg = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6, predict_mode=True)
    model_d1 = ConservedSaddleFlow(cfg).eval()
    x0 = rec.ts_coords_ang + np.random.default_rng(4).normal(0.0, 0.03, size=rec.ts_coords_ang.shape)
    rep = evaluate_fixed_x0_direction_control(
        model_d1, [rec], [x0], verifier, b_pred_list=[rec.b_p], gad_steps=8, device="cpu"
    )
    assert rep["n_samples"] == 1
    assert rep["total_oracle_calls"] > 0
    assert len(rep["per_sample"]) == 1
    assert "heuristic" in rep["per_sample"][0] and "d1_mode" in rep["per_sample"][0]

    # Clash x0 handled cleanly without raising inside GAD
    x0_clash = x0.copy()
    x0_clash[1] = x0_clash[0] + np.array([0.05, 0.0, 0.0])
    rep_clash = evaluate_fixed_x0_direction_control(
        model_d1, [rec], [x0_clash], verifier, b_pred_list=[rec.b_p], gad_steps=4, device="cpu"
    )
    assert rep_clash["per_sample"][0]["heuristic"]["status"] == "clash"
    assert rep_clash["per_sample"][0]["d1_mode"]["status"] == "clash"


def test_nan_padded_mode_safety_joint_pg_guard_and_d1_online_smoke() -> None:
    # NaN in padded coords/mode and invalid mode_mask must yield finite loss & NaN-free gradients
    u_pred = torch.randn((2, 4, 3), dtype=torch.float64, requires_grad=True)
    coords = torch.randn((2, 4, 3), dtype=torch.float64)
    coords[0, 3, :] = float("nan")
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    proj = project_tangent_tr(u_pred, coords, mask, space="cartesian")
    assert torch.all(torch.isfinite(proj))
    u_tgt = torch.randn((2, 4, 3), dtype=torch.float64)
    u_tgt[1, :, :] = float("nan")
    mode_mask = torch.tensor([True, False])
    loss = sign_invariant_mode_loss(proj, u_tgt, mask, mode_mask=mode_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert u_pred.grad is not None and torch.all(torch.isfinite(u_pred.grad))

    # pg_space='joint' requires sde_noise_scale_b > 0
    with pytest.raises(ValueError, match="sde_noise_scale_b"):
        make_arm_train_config("B", pg_space="joint", sde_noise_scale_b=0.0)
    make_arm_train_config("B", pg_space="joint", sde_noise_scale_b=0.2)

    # Online D1: admits search-refined elites only (ignores raw one_R), zero PG, nonzero L_mode
    torch.manual_seed(95)
    recs = make_synthetic_dataset(1, seed=1)
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)
    m_d1 = ConservedSaddleFlow(make_arm_model_config(base, "D1"))
    cfg_d1 = make_arm_train_config(
        "D1", offline=False, rl_iterations=1, rxns_per_iter=1, group_size=2, sde_steps=3,
        gad_top_k_per_rxn=1, anchor_loss_weight=0.0, checkpoint_call_milestones=(),
    )
    ver = _ScriptedVerifier(raw_mode="one_r", gad_mode="all_fail")
    tr_d1 = SingleEndedRLVRTrainer(m_d1, cfg_d1, device="cpu")
    out_raw_only = tr_d1.train_single_ended_rlvr(recs, ver)  # type: ignore[arg-type]
    assert len(tr_d1.elite_buffer) == 0  # D1 must NOT admit unrefined raw one_R
    assert out_raw_only["history"][0]["ppo_loss"] == 0.0

    # Arm F: when elite buffer is empty & anchor=0, event PG updates event_policy_head and leaves geom_head unchanged
    m_f = ConservedSaddleFlow(make_arm_model_config(base, "F"))
    geom_w0 = m_f.geom_head.proj.weight.detach().clone()
    cfg_f = make_arm_train_config(
        "F", rl_iterations=1, rxns_per_iter=1, group_size=3, sde_steps=3, ppo_epochs=1,
        anchor_loss_weight=0.0, checkpoint_call_milestones=(),
    )
    tr_f = SingleEndedRLVRTrainer(m_f, cfg_f, device="cpu")
    tr_f.train_single_ended_rlvr(recs, _ScriptedVerifier(gad_mode="all_fail"))  # type: ignore[arg-type]
    assert len(tr_f.elite_buffer) == 0
    assert torch.allclose(m_f.geom_head.proj.weight, geom_w0)


# ---------------------------------------------------------------------------
# 7. Adversarial regression tests for #47 review items 1–9
# ---------------------------------------------------------------------------
def test_review_item1_event_nll_exact_permutation_invariance_and_normalization() -> None:
    torch.manual_seed(101)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1,
        n_rbf=8, n_rbf_endpoint=6, factorized_event=True, event_max_breaks=2, event_max_forms=1,
        event_forbid_noop=True,
    )
    model = ConservedSaddleFlow(cfg).double().eval()
    _activate_heads(model, seed=102)

    # 4-atom molecule with two bonds: (0,1) and (2,3)
    z = np.array([6, 6, 8, 8], dtype=np.int32)
    r = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 2.5, 0.1], [1.3, 2.6, -0.1]], dtype=np.float64)
    r -= r.mean(axis=0, keepdims=True)
    b_r = np.array(
        [[3, 1, 0, 0], [1, 3, 0, 0], [0, 0, 5, 1], [0, 0, 1, 5]], dtype=np.float32
    )
    db = np.array(
        [[1, -1, 0, 0], [-1, 1, 0, 0], [0, 0, 1, -1], [0, 0, -1, 1]], dtype=np.float32
    )
    b_p = b_r + db
    rec = ReactionRecord("p1", "syn", z, r, charge=0.0, uhf=0, b_r=b_r, b_p=b_p)
    b = collate_records([rec], device="cpu", mode="single_ended", include_targets=True, dtype=torch.float64)
    loss_1 = model.event_nll_loss(b, forbid_noop=False)

    # Relabel atoms [2, 3, 0, 1] -> exact permutation invariance!
    perm = np.array([2, 3, 0, 1], dtype=np.int64)
    rec_p = ReactionRecord(
        "p2", "syn", z[perm], r[perm], charge=0.0, uhf=0,
        b_r=b_r[np.ix_(perm, perm)], b_p=b_p[np.ix_(perm, perm)],
    )
    bp_batch = collate_records([rec_p], device="cpu", mode="single_ended", include_targets=True, dtype=torch.float64)
    loss_2 = model.event_nll_loss(bp_batch, forbid_noop=False)
    assert abs(float(loss_1.item() - loss_2.item())) < 1.0e-11

    # Compare exact marginal NLL against brute-force enumeration of both break orders: (0,1)->(2,3) and (2,3)->(0,1)
    assert model.event_policy_head is not None
    iu_i, iu_j = torch.triu_indices(4, 4, offset=1)
    pairs = [(int(iu_i[k]), int(iu_j[k])) for k in range(len(iu_i))]
    idx_01 = pairs.index((0, 1))
    idx_23 = pairs.index((2, 3))
    stop_idx = len(pairs)
    b_clean = collate_records([rec], device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    from rxnrlvr.models.flow import EventPolicyRollout

    p_sum = 0.0
    for a0, a1 in ((idx_01, idx_23), (idx_23, idx_01)):
        acts = torch.tensor([[a0, a1, stop_idx]], dtype=torch.long)
        ro = EventPolicyRollout(actions=acts, delta_b=torch.zeros_like(b_clean.b_r), log_prob=torch.zeros(1), entropy=torch.zeros(1), forbid_noop=False, max_atoms=4)
        ev = model.evaluate_event_policy(ro, b_clean)
        p_sum += math.exp(float(ev["log_prob"].item()))
    assert abs(math.exp(-float(loss_1.item())) - p_sum) < 1.0e-12

    # Zero-target ΔB with forbid_noop=True relaxes cleanly to finite NLL
    loss_zero = model.event_nll_loss(b, target_delta_b=torch.zeros_like(b.b_r), forbid_noop=True)
    assert math.isfinite(float(loss_zero.item()))

    # Exceeding max_breaks=2 raises when skip_exceeding_max_edits=False and returns finite 0 when True
    db_too_many = db.copy()
    db_too_many[0, 1] -= 2
    db_too_many[1, 0] -= 2
    with pytest.raises(ValueError, match="exceeding max"):
        model.event_nll_loss(b, target_delta_b=torch.as_tensor(db_too_many, dtype=torch.float64).unsqueeze(0), skip_exceeding_max_edits=False)
    loss_skip = model.event_nll_loss(b, target_delta_b=torch.as_tensor(db_too_many, dtype=torch.float64).unsqueeze(0), skip_exceeding_max_edits=True)
    assert float(loss_skip.item()) == 0.0

    # EventPolicyRollout max_atoms mismatch fails loudly
    bad_ro = EventPolicyRollout(actions=torch.zeros((1, 3), dtype=torch.long), delta_b=torch.zeros_like(b_clean.b_r), log_prob=torch.zeros(1), entropy=torch.zeros(1), forbid_noop=False, max_atoms=6)
    with pytest.raises(ValueError, match="max_atoms mismatch"):
        model.evaluate_event_policy(bad_ro, b_clean)


def test_review_item2_strict_hard_budget_variable_cost_no_overshoot() -> None:
    torch.manual_seed(111)
    recs = make_synthetic_dataset(1, seed=2)
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)

    class _VariableCostVerifier(_ScriptedVerifier):
        def __init__(self) -> None:
            super().__init__(raw_mode="all_fail", verify_evals=1)
            self.n_lanczos = 6
            self.check_irc = True
            self.irc_steps = 20
            # Worst-case verify reserve = 1 (r_energy cached) + 12 + 40 = 53!

        def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
            idx = self.verify_calls
            self.verify_calls += 1
            # First call is cheap scf_fail (1 call); second would be full 53-call verify!
            cost = 1 if idx == 0 else 53
            return self._build_res("all_fail", mol_ts, b_r, cost, idx)

    # Budget = 60: 1 init E(R) + 1 cheap scf_fail = 2 -> remaining 58 >= 53 -> runs 2nd (55) -> remaining 5 < 53 -> stops!
    ver = _VariableCostVerifier()
    cfg = make_arm_train_config(
        "C", rl_iterations=5, rxns_per_iter=1, group_size=4, sde_steps=3,
        max_oracle_calls=60, checkpoint_call_milestones=(), strict_hard_budget=True, anchor_loss_weight=0.0,
    )
    out = SingleEndedRLVRTrainer(ConservedSaddleFlow(base), cfg, device="cpu").train_single_ended_rlvr(recs, ver)  # type: ignore[arg-type]
    assert out["total_oracle_calls"] <= 60
    assert out["stop_reason"] == "budget_exhausted_oracle_calls"
    assert ver.verify_calls == 2
    assert out["cumulative_status_counts"]["budget_exhausted"] == 2
    # sum(iter_status.values()) == len(raw_results) strictly!
    assert sum(out["history"][0]["status_counts"].values()) == 4

    # Budget = 50 (< worst-case 53): even 1st call cannot overshoot; 1 init E(R), 0 verify calls!
    ver2 = _VariableCostVerifier()
    cfg2 = make_arm_train_config(
        "C", rl_iterations=2, rxns_per_iter=1, group_size=2, sde_steps=3,
        max_oracle_calls=50, checkpoint_call_milestones=(), strict_hard_budget=True, anchor_loss_weight=0.0,
    )
    out2 = SingleEndedRLVRTrainer(ConservedSaddleFlow(base), cfg2, device="cpu").train_single_ended_rlvr(recs, ver2)  # type: ignore[arg-type]
    assert out2["total_oracle_calls"] == 1 and ver2.verify_calls == 0
    assert out2["stop_reason"] == "budget_exhausted_oracle_calls"


def test_review_item3_4_5_6_7_8_9_regressions(tmp_path: Path) -> None:
    # Item 3: verified_one_R with NaN barrier or channel_key=None MUST NOT leak positive reward in event rewards
    r_nan_bar = _mk_ver(status="verified_one_R", channel_key="c1", barrier_fwd=float("nan"), reward=1.5)
    r_no_chan = _mk_ver(status="verified_one_R", channel_key=None, barrier_fwd=15.0, reward=1.5)
    r_nan_rew = _mk_ver(status="verified_one_R", channel_key="c2", barrier_fwd=15.0, reward=float("nan"))
    assert not is_valid_event_result(r_nan_bar)
    assert not is_valid_event_result(r_no_chan)
    assert not is_valid_event_result(r_nan_rew)
    ev_r = compute_event_level_group_rewards([r_nan_bar, r_no_chan, r_nan_rew], [10, 10, 10])
    assert np.all(ev_r <= 0.0)
    adv, st = compute_masked_group_advantages(ev_r, [is_valid_event_result(x) for x in (r_nan_bar, r_no_chan, r_nan_rew)])
    assert st["is_all_fail"] is True and np.all(adv == 0.0)

    # Item 4: evaluate_single_ended_oracle uses sample_event_policy for factorized F/F0 (not frozen be_head)
    torch.manual_seed(121)
    recs = make_synthetic_dataset(1, seed=0)
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)
    m_f = ConservedSaddleFlow(make_arm_model_config(base, "F")).eval()
    called = {"n": 0}
    orig_sep = m_f.sample_event_policy

    def _spy_sep(*args: Any, **kwargs: Any) -> Any:
        called["n"] += 1
        return orig_sep(*args, **kwargs)

    m_f.sample_event_policy = _spy_sep  # type: ignore[method-assign]
    ver_eval = _ScriptedVerifier(raw_mode="one_r", verify_evals=2)
    evaluate_single_ended_oracle(m_f, recs, ver_eval, k_samples=2, n_ode_steps=2, device="cpu")  # type: ignore[arg-type]
    assert called["n"] == 1

    # Item 5: elite buffer rejects NaN reward (does not overwrite valid elite) & pure-TR zero-projected mode
    rec0 = recs[0]
    assert rec0.ts_coords_ang is not None and rec0.b_p is not None
    v_valid = _canonical_mw_mode_for_rec(rec0, seed=5)
    buf = PhysicsSearchEliteBuffer(EliteAdmissionConfig(require_mode_vec=True))
    assert buf.admit(rec0, rec0.ts_coords_ang, _mk_ver(channel_key="c1", reward=1.5, v1_mw_unit=v_valid, b_p_irc=rec0.b_p))[0]
    ok_nan, r_nan = buf.admit(rec0, rec0.ts_coords_ang, _mk_ver(channel_key="c1", reward=float("nan"), v1_mw_unit=v_valid, b_p_irc=rec0.b_p))
    assert (ok_nan, r_nan) == (False, "non_finite_reward")
    assert buf.store[(rec0.reaction_id, "c1")].reward == 1.5
    # Pure MW translation vector -> projects to 0 -> rejected as degenerate_mode_vec!
    masses = atomic_masses_au(rec0.atomic_numbers)
    pure_tr = np.zeros((rec0.n_atoms, 3), dtype=np.float64)
    pure_tr[:, 0] = np.sqrt(masses)
    pure_tr /= np.linalg.norm(pure_tr)
    ok_tr, r_tr = buf.admit(rec0, rec0.ts_coords_ang, _mk_ver(channel_key="c2", reward=1.5, v1_mw_unit=pure_tr, b_p_irc=rec0.b_p))
    assert (ok_tr, r_tr) == (False, "degenerate_mode_vec")

    # Item 6: _encode_backbone ignores padded columns (incl. NaN) of cond_delta_b
    v_recs = _variable_radical_records()
    vb = collate_records(v_recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    m_fd = ConservedSaddleFlow(make_arm_model_config(base, "F")).double().eval()
    _activate_heads(m_fd, seed=131)
    cdb_clean = torch.zeros_like(vb.b_r)
    cdb_dirty = cdb_clean.clone()
    cdb_dirty[0, 0, -1] = float("nan")
    cdb_dirty[0, -1, 0] = 10.0
    t = torch.tensor([0.5, 0.5], dtype=torch.float64)
    with torch.no_grad():
        x_c, _, _ = m_fd.forward_with_mode(vb.r_pos, vb.b_r, t, vb, cond_delta_b=cdb_clean)
        x_d, _, _ = m_fd.forward_with_mode(vb.r_pos, vb.b_r, t, vb, cond_delta_b=cdb_dirty)
    assert torch.all(torch.isfinite(x_d))
    assert torch.allclose(x_c, x_d, atol=1.0e-12)

    # Item 7: load_pretrained_partial is atomic on rejection (model weights stay untouched!)
    m_tgt = ConservedSaddleFlow(base.with_overrides(predict_mode=True))
    w_before = m_tgt.in_norm.weight.detach().clone()
    bad_sd = {k: v.clone() + 99.0 for k, v in ConservedSaddleFlow(base).state_dict().items()}
    bad_sd["unexpected.key"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unmodified"):
        load_pretrained_partial(m_tgt, bad_sd)
    assert torch.allclose(m_tgt.in_norm.weight, w_before, atol=0.0)

    # Item 8: draw_prior matches isotropic BE covariance when sde_noise_scale_b > 0
    m_iso = ConservedSaddleFlow(base.with_overrides(sde_noise_scale_b=0.25, sigma_b=1.0)).double()
    b_iso = collate_records([rec0], device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64).repeat_interleave(400)
    _, b0_iso = m_iso.draw_prior(b_iso, generator=torch.Generator().manual_seed(3))
    n_at = rec0.n_atoms
    d_be = 0.5 * n_at * (n_at + 1) - 1.0
    emp_var = float((b0_iso - b_iso.b_r).square().sum(dim=(1, 2)).mean().item())
    assert abs(emp_var - d_be) < 1.2  # Exact d_be (vs ~1.58 * d_be for anisotropic sample_conserved_be_noise)

    # Item 9: offline D0/D1 forbid GAD/admission/nonzero budget; Arm F requires event_policy_detach_backbone=True
    with pytest.raises(ValueError, match="offline D0"):
        make_arm_train_config("D0", offline=True, max_oracle_calls=1000)
    with pytest.raises(ValueError, match="offline D0"):
        make_arm_train_config("D0", offline=True, enable_gad_self_play=True)
    with pytest.raises(ValueError, match="offline D1"):
        make_arm_train_config("D1", offline=True, enable_elite_admission=True)
    with pytest.raises(ValueError, match="event_policy_detach_backbone"):
        validate_arm_invariants(
            make_arm_train_config("F"),
            make_arm_model_config(base, "F", event_policy_detach_backbone=False),
        )

    # Minor: F0 offline distillation with delta_b only (b_p=None) still trains event_nll_loss
    buf_db = PhysicsSearchEliteBuffer()
    assert buf_db.admit(rec0, rec0.ts_coords_ang, _mk_ver(channel_key="c_db", v1_mw_unit=v_valid, b_p_irc=rec0.b_p))[0]
    buf_db.store[(rec0.reaction_id, "c_db")].b_p = None  # only delta_b remains
    assert buf_db.store[(rec0.reaction_id, "c_db")].delta_b is not None
    m_f0 = ConservedSaddleFlow(make_arm_model_config(base, "F0"))
    tr_f0 = SingleEndedRLVRTrainer(m_f0, make_arm_train_config("F0", elite_batch_size=1, anchor_loss_weight=0.0))
    out_f0 = tr_f0.train_offline_distill(buf_db, steps=2, eval_every=1)
    assert all(h["event_nll"] > 0.0 for h in out_f0["history"])
    _ = tmp_path

    # Minor: evaluate_sde_policy shape matches sample_sde when noise_scale == noise_scale_b == 0
    m_det = ConservedSaddleFlow(base).eval()
    b_det = collate_records([rec0], device="cpu", mode="single_ended", include_targets=False)
    tr_det = m_det.sample_sde(b_det, n_steps=4, noise_scale=0.0, noise_scale_b=0.0)
    lp_det, _, _ = m_det.evaluate_sde_policy(tr_det, b_det, noise_scale=0.0, noise_scale_b=0.0)
    assert lp_det.shape == tr_det.log_probs.shape == (0, 1)


