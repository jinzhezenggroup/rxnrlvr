"""Unit tests for v4 DiffusionNFT, v4_smooth reward, trainer bug fixes, v4 arms, and v4_1 CLI."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from rxnrlvr.data import ReactionRecord, make_synthetic_dataset, save_records_npz  # noqa: E402
from rxnrlvr.geometry import approximate_be_from_graph, covalent_adjacency  # noqa: E402
from rxnrlvr.models.flow import (  # noqa: E402
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    active_pairs,
    center_masked,
    collate_records,
)
from rxnrlvr.oracles import MoleculeInput  # noqa: E402
from rxnrlvr.rlvr.trainer import (  # noqa: E402
    ARM_DISPLAY_NAMES,
    PhysicsSearchEliteBuffer,
    SingleEndedRLVRTrainer,
    _build_scale_buckets,
    _scale_quadrant_bucket,
    compute_grpo_group_advantages,
    compute_masked_group_advantages,
    compute_v4_smooth_group_rewards,
    evaluate_double_ended_oracle,
    evaluate_single_ended_oracle,
    make_arm_model_config,
    make_arm_train_config,
    mask_batch_zero_spin_cond,
    normalize_arm_name,
    save_checkpoint,
    validate_arm_invariants,
)
from rxnrlvr.verifier.saddle import RewardConfig, VerificationResult  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _activate_heads(model: ConservedSaddleFlow, seed: int = 123) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.geom_head.proj.weight.copy_(
            0.2 * torch.randn(model.geom_head.proj.weight.shape, generator=gen, dtype=model.geom_head.proj.weight.dtype)
        )
        if model.be_head is not None:
            for layer in (model.be_head.pair[-1], model.be_head.diag[-1]):
                layer.weight.copy_(0.15 * torch.randn(layer.weight.shape, generator=gen, dtype=layer.weight.dtype))
                layer.bias.copy_(0.05 * torch.randn(layer.bias.shape, generator=gen, dtype=layer.bias.dtype))
        if model.mode_head is not None:
            model.mode_head.proj.weight.copy_(
                0.2 * torch.randn(model.mode_head.proj.weight.shape, generator=gen, dtype=model.mode_head.proj.weight.dtype)
            )


def _random_o3(seed: int, det_sign: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) * det_sign < 0.0:
        q[:, 0] *= -1.0
    assert abs(np.linalg.det(q) - det_sign) < 1.0e-12
    return q


def _variable_records() -> list[ReactionRecord]:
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
    r6 -= r6.mean(axis=0, keepdims=True)
    p6 = r6.copy()
    p6[5] += np.array([0.8, -0.3, 0.0])
    p6 -= p6.mean(axis=0, keepdims=True)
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
    b_p_irc: np.ndarray | None = None,
    v1_mw_unit: np.ndarray | None = None,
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
    return ver


def _masked_mse_x(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(a.dtype)
    return (((a - b).square() * m[..., None]).sum(dim=(1, 2)) / (3.0 * m.sum(dim=1).clamp_min(1.0))).mean()


# ---------------------------------------------------------------------------
# 1. DiffusionNFT O(3) invariance, equivariance, zero-CoM, BE conservation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("det_sign", [1.0, -1.0])
def test_diffusion_nft_o3_invariance_translation_and_conservation(det_sign: float) -> None:
    torch.manual_seed(11)
    cfg = ConservedSaddleConfig(
        mode="single_ended",
        hidden_dim=20,
        vec_dim=8,
        edge_dim=14,
        n_layers=2,
        n_rbf=10,
        n_rbf_endpoint=6,
        smoothing_sigma_x=0.15,
        smoothing_sigma_b=0.04,
    )
    model = ConservedSaddleFlow(cfg).double().eval()
    old_model = copy.deepcopy(model).double().eval()
    ref_model = copy.deepcopy(model).double().eval()
    _activate_heads(model, seed=101)
    _activate_heads(old_model, seed=202)
    _activate_heads(ref_model, seed=303)

    recs = _variable_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    gen = torch.Generator().manual_seed(77)
    t = torch.tensor([0.25, 0.78], dtype=torch.float64)
    x1_raw = center_masked(batch.r_pos + 0.15 * torch.randn(batch.r_pos.shape, generator=gen, dtype=torch.float64), batch.mask)
    x_t = center_masked(batch.r_pos + 0.20 * torch.randn(batch.r_pos.shape, generator=gen, dtype=torch.float64), batch.mask)
    m_pair = active_pairs(batch.mask).double()
    b1_raw = (batch.b_r + 0.05 * (torch.randn(batch.b_r.shape, generator=gen, dtype=torch.float64))) * m_pair
    b1_raw = 0.5 * (b1_raw + b1_raw.transpose(1, 2))
    b_t = batch.b_r.clone() * m_pair
    adv = torch.tensor([0.8, -0.6], dtype=torch.float64)

    out_base = model.diffusion_nft_loss(
        batch, x1_raw, b1_raw, adv, old_model, ref_model=ref_model,
        beta=1.0, reg_weight=0.05, event_loss_weight=0.5, t=t, x_t=x_t, b_t=b_t,
    )

    rot = _random_o3(seed=33 if det_sign > 0 else 44, det_sign=det_sign)
    rot_t = torch.as_tensor(rot, dtype=torch.float64)
    recs_rot: list[ReactionRecord] = []
    for rec in recs:
        rr = rec.strip_targets_for_single_ended()
        rr.r_coords_ang = (rr.r_coords_ang @ rot.T).copy()
        rr.ensure_reactant_metadata()
        recs_rot.append(rr)
    batch_rot = collate_records(recs_rot, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    x1_rot = center_masked(x1_raw @ rot_t.T, batch.mask)
    xt_rot = center_masked(x_t @ rot_t.T, batch.mask)

    out_rot = model.diffusion_nft_loss(
        batch_rot, x1_rot, b1_raw, adv, old_model, ref_model=ref_model,
        beta=1.0, reg_weight=0.05, event_loss_weight=0.5, t=t, x_t=xt_rot, b_t=b_t,
    )
    for key in ("loss", "nft_x", "nft_b", "reg", "delta_old_rms"):
        assert abs(float(out_rot[key].item() - out_base[key].item())) < 1.0e-5, f"O(3) mismatch on {key}"

    # Translation invariance of x1_raw and x_t
    shift = torch.tensor([[[12.5, -7.2, 3.1]]], dtype=torch.float64)
    out_shift = model.diffusion_nft_loss(
        batch, x1_raw + shift, b1_raw, adv, old_model, ref_model=ref_model,
        beta=1.0, reg_weight=0.05, event_loss_weight=0.5, t=t, x_t=x_t - shift, b_t=b_t,
    )
    assert abs(float(out_shift["loss"].item() - out_base["loss"].item())) < 1.0e-10

    # Branch-level O(3) equivariance, zero-CoM, and symmetric zero-sum BE conservation
    with torch.no_grad():
        x_th, b_th = model(x_t, b_t, t, batch)
        x_ol, b_ol = old_model(x_t, b_t, t, batch)
        xp, xn, bp, bn = ConservedSaddleFlow.nft_implicit_branches(x_ol, x_th, b_ol, b_th, beta=0.75)

        x_th_r, _ = model(xt_rot, b_t, t, batch_rot)
        x_ol_r, _ = old_model(xt_rot, b_t, t, batch_rot)
        xp_r, xn_r, _, _ = ConservedSaddleFlow.nft_implicit_branches(x_ol_r, x_th_r, b_ol, b_th, beta=0.75)

        assert float((xp_r - xp @ rot_t.T).abs().max().item()) < 1.0e-5
        assert float((xn_r - xn @ rot_t.T).abs().max().item()) < 1.0e-5
        m_atom = batch.mask.double()[..., None]
        assert float((xp * m_atom).sum(dim=1).abs().max().item()) < 1.0e-12
        assert float((xn * m_atom).sum(dim=1).abs().max().item()) < 1.0e-12
        assert float((xp * (1.0 - m_atom)).abs().max().item()) == 0.0
        assert float((bp - bp.transpose(1, 2)).abs().max().item()) < 1.0e-12
        assert float((bn - bn.transpose(1, 2)).abs().max().item()) < 1.0e-12
        sum_br = (batch.b_r * m_pair).sum(dim=(1, 2))
        assert float(((bp * m_pair).sum(dim=(1, 2)) - sum_br).abs().max().item()) < 1.0e-12
        assert float(((bn * m_pair).sum(dim=(1, 2)) - sum_br).abs().max().item()) < 1.0e-12


# ---------------------------------------------------------------------------
# 2. Exact algebraic identities at adv=0, adv=-1, adv=+1 and regularization
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_diffusion_nft_advantage_identities_zero_neg_pos_and_reg(beta: float) -> None:
    torch.manual_seed(21)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6
    )
    recs = _variable_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    gen = torch.Generator().manual_seed(99)
    t = torch.tensor([0.35, 0.70], dtype=torch.float64)
    x1_raw = center_masked(batch.r_pos + 0.40 * torch.randn(batch.r_pos.shape, generator=gen, dtype=torch.float64), batch.mask)
    x_t = center_masked(batch.r_pos + 0.15 * torch.randn(batch.r_pos.shape, generator=gen, dtype=torch.float64), batch.mask)
    b1_raw = batch.b_r.clone()
    b_t = batch.b_r.clone()

    # (a) adv == 0 with theta == theta_old -> exact ZERO gradient toward x1_raw even when x1_raw != x_old!
    m_same = ConservedSaddleFlow(cfg).double()
    _activate_heads(m_same, seed=15)
    old_m = copy.deepcopy(m_same).eval()
    for p in old_m.parameters():
        p.requires_grad_(False)
    adv_zero = torch.zeros(2, dtype=torch.float64)
    out0 = m_same.diffusion_nft_loss(
        batch, x1_raw, b1_raw, adv_zero, old_m, ref_model=old_m,
        beta=beta, reg_weight=0.05, event_loss_weight=0.5, t=t, x_t=x_t, b_t=b_t,
    )
    assert abs(float(out0["mean_q"].item()) - 0.5) < 1.0e-12
    assert abs(float(out0["frac_zero_adv"].item()) - 1.0) < 1.0e-12
    assert abs(float(out0["reg"].item())) < 1.0e-15
    assert abs(float(out0["delta_old_rms"].item())) < 1.0e-15
    m_same.zero_grad(set_to_none=True)
    out0["loss"].backward()
    max_g = max(float(p.grad.abs().max().item()) for p in m_same.parameters() if p.grad is not None)
    assert max_g < 1.0e-12, f"Expected exact zero grad at adv=0 & theta=theta_old, got {max_g}"

    # (b) Distinct theta != theta_old: verify exact quadratic identities at adv in {0, -1, +1}
    m_diff = ConservedSaddleFlow(cfg).double().eval()
    _activate_heads(m_diff, seed=25)
    with torch.no_grad():
        x_th, _ = m_diff(x_t, b_t, t, batch)
        x_ol, _ = old_m(x_t, b_t, t, batch)

    o_z = m_diff.diffusion_nft_loss(
        batch, x1_raw, b1_raw, torch.zeros(2, dtype=torch.float64), old_m,
        beta=beta, reg_weight=0.0, event_loss_weight=0.0, t=t, x_t=x_t, b_t=b_t,
    )
    expected_z = _masked_mse_x(x_ol, x1_raw, batch.mask) + (beta * beta) * _masked_mse_x(x_th, x_ol, batch.mask)
    assert abs(float(o_z["nft_x"].item() - expected_z.item())) < 1.0e-12

    o_neg = m_diff.diffusion_nft_loss(
        batch, x1_raw, b1_raw, torch.full((2,), -5.0, dtype=torch.float64), old_m,  # clipped to -1
        beta=beta, reg_weight=0.0, event_loss_weight=0.0, t=t, x_t=x_t, b_t=b_t,
    )
    assert float(o_neg["nft_x"].item()) >= 0.0
    assert abs(float(o_neg["mean_q"].item()) - 0.0) < 1.0e-12
    expected_neg = _masked_mse_x((1.0 + beta) * x_ol - beta * x_th, x1_raw, batch.mask)
    assert abs(float(o_neg["nft_x"].item() - expected_neg.item())) < 1.0e-12

    o_pos = m_diff.diffusion_nft_loss(
        batch, x1_raw, b1_raw, torch.full((2,), 5.0, dtype=torch.float64), old_m,  # clipped to +1
        beta=beta, reg_weight=0.0, event_loss_weight=0.0, t=t, x_t=x_t, b_t=b_t,
    )
    assert abs(float(o_pos["mean_q"].item()) - 1.0) < 1.0e-12
    expected_pos = _masked_mse_x((1.0 - beta) * x_ol + beta * x_th, x1_raw, batch.mask)
    assert abs(float(o_pos["nft_x"].item() - expected_pos.item())) < 1.0e-12

    # (c) Bounded below at adv=-1 even for huge outlier x1_raw
    o_huge = m_diff.diffusion_nft_loss(
        batch, 100.0 * x1_raw, b1_raw, torch.full((2,), -1.0, dtype=torch.float64), old_m,
        beta=beta, reg_weight=0.0, event_loss_weight=0.0, t=t, x_t=x_t, b_t=b_t,
    )
    assert math.isfinite(float(o_huge["loss"].item())) and float(o_huge["loss"].item()) >= 0.0

    # (d) Gradient step direction at beta=1.0: adv=-1 repels from x_raw toward 2*x_old - x_raw; adv=+1 pulls toward x_raw
    if beta == 1.0:
        for sign_val in (-1.0, 1.0):
            m_step = copy.deepcopy(old_m)
            for p in m_step.parameters():
                p.requires_grad_(True)
            with torch.no_grad():
                x_before, _ = m_step(x_t, b_t, t, batch)
            d_raw_before = float(_masked_mse_x(x_before, x1_raw, batch.mask).item())
            d_mirror_before = float(_masked_mse_x(x_before, 2.0 * x_ol - x1_raw, batch.mask).item())
            out_s = m_step.diffusion_nft_loss(
                batch, x1_raw, b1_raw, torch.full((2,), sign_val, dtype=torch.float64), old_m,
                beta=1.0, reg_weight=0.0, event_loss_weight=0.0, t=t, x_t=x_t, b_t=b_t,
            )
            m_step.zero_grad(set_to_none=True)
            out_s["loss"].backward()
            gnorm = math.sqrt(sum(float(p.grad.square().sum().item()) for p in m_step.parameters() if p.grad is not None))
            assert gnorm > 1.0e-8
            step = 1.0e-4 / max(gnorm, 1.0)
            with torch.no_grad():
                for p in m_step.parameters():
                    if p.grad is not None:
                        p.sub_(step * p.grad)
                x_after, _ = m_step(x_t, b_t, t, batch)
            d_raw_after = float(_masked_mse_x(x_after, x1_raw, batch.mask).item())
            d_mirror_after = float(_masked_mse_x(x_after, 2.0 * x_ol - x1_raw, batch.mask).item())
            if sign_val < 0.0:
                assert d_raw_after > d_raw_before
                assert d_mirror_after < d_mirror_before
            else:
                assert d_raw_after < d_raw_before


# ---------------------------------------------------------------------------
# 3. Inactive mask (budget_exhausted), NaN safety, and mode_time_weight_power
# ---------------------------------------------------------------------------
def test_diffusion_nft_inactive_mask_nan_safety_and_mode_time_weight() -> None:
    torch.manual_seed(31)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1,
        n_rbf=8, n_rbf_endpoint=6, predict_mode=True, mode_loss_weight=0.5,
    )
    model = ConservedSaddleFlow(cfg).double()
    old_m = copy.deepcopy(model).eval()
    _activate_heads(model, seed=1)
    _activate_heads(old_m, seed=2)
    recs = _variable_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    x1_raw = batch.r_pos.clone()
    b1_raw = batch.b_r.clone()
    x1_raw[1] = float("nan")  # inactive row poisoned with NaN
    b1_raw[1] = float("nan")
    act = torch.tensor([True, False])
    out = model.diffusion_nft_loss(
        batch, x1_raw, b1_raw, torch.tensor([1.0, float("nan")], dtype=torch.float64), old_m,
        active_mask=act, time_sampling="logit_normal",
    )
    assert math.isfinite(float(out["loss"].item()))
    out["loss"].backward()
    assert all(torch.all(torch.isfinite(p.grad)) for p in model.parameters() if p.grad is not None)

    # All-inactive batch returns safe differentiable zero
    model.zero_grad(set_to_none=True)
    out_empty = model.diffusion_nft_loss(
        batch, x1_raw, b1_raw, torch.zeros(2, dtype=torch.float64), old_m,
        active_mask=torch.tensor([False, False]),
    )
    assert float(out_empty["loss"].item()) == 0.0
    out_empty["loss"].backward()

    # cfm_loss with mode_time_weight_power=2.0
    for rec in recs:
        mv = np.zeros((rec.n_atoms, 3), dtype=np.float64)
        mv[0, 0] = 1.0
        mv[1, 0] = -1.0
        mv /= np.linalg.norm(mv)
        rec.metadata["mode_vec"] = mv
    b_tgt = collate_records(recs, device="cpu", mode="single_ended", include_targets=True, dtype=torch.float64)
    cfm_out = model.cfm_loss(b_tgt, mode_loss_weight=0.5, mode_time_weight_power=2.0)
    assert math.isfinite(float(cfm_out["mode"].item())) and float(cfm_out["mode"].item()) >= 0.0


# ---------------------------------------------------------------------------
# 4. compute_masked_group_advantages mixed-group non-positive clamp
# ---------------------------------------------------------------------------
def test_compute_masked_group_advantages_clamp_mixed_non_one_r() -> None:
    rewards = np.array([0.5, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, 0.0], dtype=np.float64)
    valid = np.array([True, False, False, False, False, False, False, False, False])
    active = np.array([True, True, True, True, True, True, True, True, False])  # last is budget_exhausted

    # Unclamped (v3 default): index1_no_R at 0.0 sits above mean (-3.5/8 = -0.4375) -> positive adv!
    adv_u, st_u = compute_masked_group_advantages(
        rewards, valid, active_mask=active, clamp_mixed_non_one_r_nonpos=False
    )
    assert st_u["is_all_fail"] is False
    assert st_u["n_mixed_non_one_r_pos_adv"] == 3
    assert np.all(adv_u[1:4] > 0.0)
    assert adv_u[8] == 0.0

    # Clamped (v4): ALL non-one_R <= 0.0, valid one_R still > 0.0, budget_exhausted == 0.0
    adv_c, st_c = compute_masked_group_advantages(
        rewards, valid, active_mask=active, clip_value=1.0, adv_eps=1.0e-2, clamp_mixed_non_one_r_nonpos=True
    )
    assert st_c["n_mixed_non_one_r_pos_adv"] == 0
    assert st_c["n_mixed_non_one_r_pos_adv_pre_clamp"] == 3
    assert adv_c[0] > 0.0
    assert np.all(adv_c[1:8] <= 0.0)
    assert np.all(adv_c[1:4] == 0.0)
    assert adv_c[8] == 0.0
    assert st_c["all_fail_non_one_r_pos_adv_frac"] == 0.0

    # All-fail group strictly exact 0.0 under both modes
    for clamp in (False, True):
        adv_f, st_f = compute_masked_group_advantages(
            np.array([-0.2, -0.5, -1.0, 0.0]),
            [False, False, False, False],
            active_mask=[True, True, True, False],
            clamp_mixed_non_one_r_nonpos=clamp,
        )
        assert st_f["is_all_fail"] is True
        assert np.all(adv_f == 0.0)
        assert st_f["all_fail_non_one_r_pos_adv_frac"] == 0.0

    # End-to-end compute_grpo_group_advantages with reward_mode='v4_smooth' and clamp_mixed_non_one_r_nonpos=True
    grp_v4 = [
        _mk_ver(status="verified_one_R", channel_key="ok", barrier_fwd=15.0, barrier_rev=15.0),
        _mk_ver(status="index1_no_R", irc_label="no_R", channel_key=None, grad_rms=1.0e-3),
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None),
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None),
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None),
        _mk_ver(status="verified_one_R", channel_key="lowb", barrier_fwd=0.1, barrier_rev=15.0),  # artifact -> <= 0
    ]
    adv_v4, sh_v4, st_v4 = compute_grpo_group_advantages(
        grp_v4, reward_mode="v4_smooth", clip_value=1.0, adv_eps=1.0e-2, clamp_mixed_non_one_r_nonpos=True
    )
    assert sh_v4[0] > 0.0 and np.all(sh_v4[1:] <= 0.0)
    assert adv_v4[0] > 0.0 and np.all(adv_v4[1:] <= 0.0)
    assert st_v4["n_mixed_non_one_r_pos_adv"] == 0


# ---------------------------------------------------------------------------
# 5. Per-reactant Boltzmann elite buffer weighting
# ---------------------------------------------------------------------------
def test_per_reactant_boltzmann_sampling_weights() -> None:
    rec0, rec1 = _variable_records()
    assert rec0.ts_coords_ang is not None and rec1.ts_coords_ang is not None
    buf = PhysicsSearchEliteBuffer()
    assert buf.admit(rec0, rec0.ts_coords_ang, _mk_ver(channel_key="c0_lo", barrier_fwd=5.0, b_p_irc=rec0.b_p))[0]
    assert buf.admit(rec0, rec0.ts_coords_ang, _mk_ver(channel_key="c0_hi", barrier_fwd=20.0, b_p_irc=rec0.b_p))[0]
    assert buf.admit(rec1, rec1.ts_coords_ang, _mk_ver(channel_key="c1_lo", barrier_fwd=50.0, b_p_irc=rec1.b_p))[0]
    assert buf.admit(rec1, rec1.ts_coords_ang, _mk_ver(channel_key="c1_hi", barrier_fwd=80.0, b_p_irc=rec1.b_p))[0]

    pool = buf.entries()
    idx_by_ch = {e.channel_key: i for i, e in enumerate(pool)}

    w_glob = buf.sampling_weights(pool, barrier_temp_kcal=15.0, channel_balanced=True, per_reactant_boltzmann=False)
    ratio_glob = w_glob[idx_by_ch["c0_lo"]] / w_glob[idx_by_ch["c1_lo"]]
    assert abs(ratio_glob - math.exp(3.0)) < 1.0e-10

    w_pr = buf.sampling_weights(pool, barrier_temp_kcal=15.0, channel_balanced=True, per_reactant_boltzmann=True)
    # 5 kcal/mol parent and 50 kcal/mol parent receive identical max weight!
    assert abs(w_pr[idx_by_ch["c0_lo"]] - w_pr[idx_by_ch["c1_lo"]]) < 1.0e-12
    assert abs((w_pr[idx_by_ch["c0_lo"]] / w_pr[idx_by_ch["c0_hi"]]) - math.exp(1.0)) < 1.0e-10
    assert abs((w_pr[idx_by_ch["c1_lo"]] / w_pr[idx_by_ch["c1_hi"]]) - math.exp(2.0)) < 1.0e-10


# ---------------------------------------------------------------------------
# 6. v4_smooth reward strictly <= 0 for non-one_R, barrier floor, grad mod
# ---------------------------------------------------------------------------
def test_v4_smooth_reward_strictly_nonpositive_barrier_floor_and_grad_mod() -> None:
    non_valid = [
        _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=5.0),
        _mk_ver(status="scf_fail", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=5.0, spin_contam=float("nan")),
        _mk_ver(status="non_index1", converged=True, is_index1=False, irc_label="not_run", channel_key=None, grad_rms=0.0, reward=5.0),
        _mk_ver(status="non_index1", converged=True, is_index1=False, irc_label="not_run", channel_key=None, grad_rms=float("inf"), reward=5.0),
        _mk_ver(status="index1_both_R", converged=True, is_index1=True, irc_label="both_R", channel_key=None, grad_rms=0.0, reward=5.0),
        _mk_ver(status="index1_no_R", converged=True, is_index1=True, irc_label="no_R", channel_key=None, grad_rms=0.0, reward=5.0),
        _mk_ver(status="budget_exhausted", converged=False, is_index1=False, irc_label="not_run", channel_key=None, reward=0.0),
        # Invalid verified_one_R variants
        _mk_ver(status="verified_one_R", converged=False, channel_key="c1"),
        _mk_ver(status="verified_one_R", is_index1=False, channel_key="c1"),
        _mk_ver(status="verified_one_R", channel_key=None),
        _mk_ver(status="verified_one_R", spin_contam=float("nan"), channel_key="c1"),
        _mk_ver(status="verified_one_R", spin_contam=0.30, channel_key="c1"),
        _mk_ver(status="verified_one_R", barrier_fwd=0.01, barrier_rev=10.0, channel_key="c_art1"),
        _mk_ver(status="verified_one_R", barrier_fwd=10.0, barrier_rev=0.50, channel_key="c_art2"),
        _mk_ver(status="verified_one_R", barrier_fwd=10.0, barrier_rev=float("nan"), channel_key="c_art3"),
        _mk_ver(status="verified_one_R", barrier_fwd=-1.0, barrier_rev=10.0, channel_key="c_art4"),
    ]
    r_bad = compute_v4_smooth_group_rewards(non_valid)
    assert np.all(np.isfinite(r_bad))
    assert np.all(r_bad <= 0.0)
    assert r_bad[0] == -1.0  # clash
    assert r_bad[1] == -1.0  # scf_fail
    assert abs(r_bad[2] - (-0.45)) < 1.0e-12  # non_index1 at g=0
    assert abs(r_bad[4] - (-0.20)) < 1.0e-12  # index1_both_R at g=0
    assert abs(r_bad[5] - (-0.20)) < 1.0e-12  # index1_no_R at g=0
    assert r_bad[6] == 0.0   # budget_exhausted
    assert r_bad[10] == -0.75  # NaN <S^2>
    assert r_bad[11] == -0.75  # Δ<S^2> > 0.25
    assert r_bad[12] < 0.0 and r_bad[13] < 0.0  # sub-1.5 kcal/mol artifacts

    # Valid verified_one_R ordering: stationary > noisy, novel > known, low barrier > high barrier, unique > dup
    valid_list = [
        _mk_ver(channel_key="c_novel", barrier_fwd=10.0, barrier_rev=10.0, grad_rms=1.0e-3),  # 0: best
        _mk_ver(channel_key="c_novel", barrier_fwd=10.0, barrier_rev=10.0, grad_rms=1.0e-3),  # 1: duplicate
        _mk_ver(channel_key="c_noisy", barrier_fwd=10.0, barrier_rev=10.0, grad_rms=15.0e-3), # 2: noisy
        _mk_ver(channel_key="c_highb", barrier_fwd=80.0, barrier_rev=80.0, grad_rms=1.0e-3),  # 3: high barrier
        _mk_ver(channel_key="c_known", barrier_fwd=10.0, barrier_rev=10.0, grad_rms=1.0e-3),  # 4: known
    ]
    r_ok = compute_v4_smooth_group_rewards(valid_list, known_channel_keys={"c_known"}, novelty_bonus=0.20)
    assert np.all(r_ok > 0.0)
    assert r_ok[0] > r_ok[1]
    assert r_ok[0] > r_ok[2]
    assert r_ok[0] > r_ok[3]
    assert r_ok[0] > r_ok[4]


# ---------------------------------------------------------------------------
# 7. v4 arms & legacy v3 arms invariants
# ---------------------------------------------------------------------------
def test_v4_arms_and_legacy_v3_arms_invariants() -> None:
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1)

    for arm in ("B_v4", "D1_v4", "G_NFT", "H_NFT_D1"):
        assert arm in ARM_DISPLAY_NAMES
        assert normalize_arm_name(arm) == arm
        tcfg = make_arm_train_config(arm)
        mcfg = make_arm_model_config(base, arm)
        validate_arm_invariants(tcfg, mcfg)
        assert tcfg.reward_mode == "v4_smooth"
        assert tcfg.adaptive_scale_bucket is True

    g_cfg = make_arm_train_config("G_NFT")
    assert g_cfg.pg_space == "nft" and g_cfg.nft_beta == 1.0 and (not g_cfg.enable_gad_self_play)
    h_cfg = make_arm_train_config("H_NFT_D1")
    assert h_cfg.pg_space == "nft" and h_cfg.nft_beta == 1.0 and h_cfg.enable_gad_self_play and h_cfg.gad_top_k_per_group == 2
    assert h_cfg.per_reactant_boltzmann is True and h_cfg.mode_time_weight_power == 2.0
    d1v4 = make_arm_train_config("D1_v4")
    assert d1v4.pg_space == "none" and d1v4.per_reactant_boltzmann is True and d1v4.mode_time_weight_power == 2.0

    # Leak rejections
    with pytest.raises(ValueError):
        make_arm_train_config("G_NFT", enable_gad_self_play=True)
    with pytest.raises(ValueError):
        make_arm_train_config("G_NFT", clamp_mixed_non_one_r_nonpos=False)
    with pytest.raises(ValueError):
        make_arm_train_config("G_NFT", pg_space="coord")
    with pytest.raises(ValueError):
        make_arm_train_config("H_NFT_D1", per_reactant_boltzmann=False)
    with pytest.raises(ValueError):
        validate_arm_invariants(make_arm_train_config("H_NFT_D1"), base.with_overrides(predict_mode=False))
    with pytest.raises(ValueError):
        make_arm_train_config("D1_v4", enable_policy_grad=True)
    with pytest.raises(ValueError):
        make_arm_train_config("B_v4", enable_gad_self_play=True)

    # All 8 legacy v3 arms remain 100% intact with v3 defaults
    for arm in ("A", "B", "C", "D0", "D1", "E", "F0", "F"):
        tcfg = make_arm_train_config(arm)
        mcfg = make_arm_model_config(base, arm)
        validate_arm_invariants(tcfg, mcfg)
        assert tcfg.reward_mode == "v3"
        assert tcfg.clamp_mixed_non_one_r_nonpos is False
        assert tcfg.per_reactant_boltzmann is False
        assert tcfg.adaptive_scale_bucket is False
        assert tcfg.mode_time_weight_power == 0.0
        if arm in {"B", "C", "D1", "E", "F"}:
            assert tcfg.max_oracle_calls == 45_000


# ---------------------------------------------------------------------------
# 8. Trainer NFT smoke, bug fixes, zero_spin_cond, and v4_1 CLI smoke
# ---------------------------------------------------------------------------
@dataclass
class _StubBatchRes:
    converged: np.ndarray
    energies_eh: np.ndarray


class _StubOracle:
    def __init__(self, energy: float = -12.34) -> None:
        self.energy = float(energy)
        self.calls = 0

    def evaluate_batch(self, mols: list[MoleculeInput], want_forces: bool = True) -> _StubBatchRes:
        _ = want_forces
        self.calls += len(mols)
        return _StubBatchRes(np.ones(len(mols), dtype=bool), np.full(len(mols), self.energy, dtype=np.float64))


class _MixedVerifierStub:
    def __init__(self, *, verify_evals: int = 5, gad_evals: int = 8, energy: float = -12.34) -> None:
        self.oracle = _StubOracle(energy=energy)
        self.cfg = RewardConfig()
        self.n_lanczos = 4
        self.use_exact_hessian = False
        self.check_irc = True
        self.irc_steps = 8
        self.delta_bohr = 2.0e-3
        self.verify_evals = verify_evals
        self.gad_evals = gad_evals
        self.verify_calls = 0
        self.gad_calls = 0
        self.seen_e_r: list[float | None] = []
        self.seen_charges: list[float] = []
        self.seen_uhfs: list[int] = []

    def verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, e_r_eh=None, seed_mode_mw=None):
        _ = (mol_r, b_pred, seed_mode_mw)
        idx = self.verify_calls
        self.verify_calls += 1
        self.seen_e_r.append(e_r_eh)
        self.seen_charges.append(float(mol_ts.charge))
        self.seen_uhfs.append(int(mol_ts.uhf))
        if idx % 4 == 0:
            return _mk_ver(status="verified_one_R", channel_key=f"ch_{idx}", n_evals=self.verify_evals, b_p_irc=b_r)
        if idx % 4 == 1:
            return _mk_ver(status="index1_no_R", irc_label="no_R", channel_key=None, grad_rms=1.0e-3, n_evals=self.verify_evals)
        return _mk_ver(status="clash", converged=False, is_index1=False, irc_label="not_run", channel_key=None, n_evals=self.verify_evals)

    def search_and_verify_single_ended(self, mol_ts, mol_r, *, b_r=None, b_pred=None, gad_steps=16, e_r_eh=None, seed_mode_mw=None):
        _ = (mol_r, b_pred, gad_steps, e_r_eh, seed_mode_mw)
        idx = self.gad_calls
        self.gad_calls += 1
        n = mol_ts.n_atoms
        vmw = np.zeros((n, 3), dtype=np.float64)
        vmw[0, 0] = 1.0
        vmw[1, 0] = -1.0
        vmw /= np.linalg.norm(vmw)
        return mol_ts, _mk_ver(
            status="verified_one_R", channel_key=f"gch_{idx}", grad_rms=8.0e-4, grad_max=1.5e-3,
            n_evals=self.gad_evals, b_p_irc=b_r, v1_mw_unit=vmw,
        )

    def verify_double_ended(self, mol_ts, mol_r, mol_p, *, e_r_eh=None, e_p_eh=None):
        _ = (mol_ts, mol_r, mol_p, e_r_eh, e_p_eh)
        return _mk_ver(status="scf_fail", converged=False, is_index1=True, irc_label="not_run", channel_key=None, n_evals=1)


def test_trainer_nft_bug_fixes_zero_spin_cond_and_cli_smoke(tmp_path: Path) -> None:
    # 1. Adaptive scale bucket splits 9-20 atom radicals into 2 buckets
    small_rads = []
    for na in (9, 10, 11, 14, 18, 20):
        z = np.array([6] * (na // 2) + [1] * (na - na // 2), dtype=np.int32)
        coords = np.zeros((na, 3), dtype=np.float64)
        coords[:, 0] = np.arange(na, dtype=np.float64) * 1.4
        small_rads.append(ReactionRecord(f"r{na}", "syn", z, coords, charge=0.0, uhf=1))
    assert len(_build_scale_buckets(small_rads, adaptive=False)) == 1
    b_adapt = _build_scale_buckets(small_rads, adaptive=True)
    assert set(b_adapt.keys()) == {"open_shell_small", "open_shell_large"}
    assert _scale_quadrant_bucket(small_rads[0], open_shell_split_atoms=12.0) == "open_shell_small"

    # 2. evaluate_single_ended_oracle recompute_r_energy default=True & zero_spin_cond preserves oracle charge/uhf
    recs = _variable_records()
    recs[1].r_energy_eh = -999.0
    base = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=6, edge_dim=12, n_layers=1, n_rbf=8, n_rbf_endpoint=6)
    m_a = ConservedSaddleFlow(base).eval()
    ver_r = _MixedVerifierStub(energy=-12.34)
    evaluate_single_ended_oracle(m_a, [recs[1]], ver_r, k_samples=1, n_ode_steps=2, device="cpu", zero_spin_cond=True)  # type: ignore[arg-type]
    assert ver_r.seen_e_r == [-12.34]
    assert ver_r.seen_uhfs == [1]  # oracle STILL sees true uhf=1!
    ver_keep = _MixedVerifierStub(energy=-12.34)
    evaluate_single_ended_oracle(m_a, [recs[1]], ver_keep, k_samples=1, n_ode_steps=2, device="cpu", recompute_r_energy=False)  # type: ignore[arg-type]
    assert ver_keep.seen_e_r == [-999.0]

    # mask_batch_zero_spin_cond leaves q_r (col 0) and W_r (col 2) intact while zeroing s_r (1), q_glob (3), charge, uhf
    b_rad = collate_records([recs[1]], device="cpu", mode="single_ended", include_targets=False)
    b_masked = mask_batch_zero_spin_cond(b_rad)
    assert float(b_masked.charge.abs().max().item()) == 0.0
    assert float(b_masked.uhf.abs().max().item()) == 0.0
    assert float(b_masked.r_elec[..., 1].abs().max().item()) == 0.0
    assert float(b_masked.r_elec[..., 3].abs().max().item()) == 0.0
    assert torch.allclose(b_masked.r_elec[..., 0], b_rad.r_elec[..., 0])
    assert torch.allclose(b_masked.r_elec[..., 2], b_rad.r_elec[..., 2])

    # 3. evaluate_double_ended_oracle requires converged AND is_index1_saddle
    m_de = ConservedSaddleFlow(base.with_overrides(mode="double_ended")).eval()
    de_out = evaluate_double_ended_oracle(m_de, recs[:1], _MixedVerifierStub(), k_samples=2, n_ode_steps=2, device="cpu")  # type: ignore[arg-type]
    assert de_out["best_of_k_index1_rate"] == 0.0

    # 4. G_NFT and H_NFT_D1 trainer smoke (incl. budget truncation & gad_top_k_per_group=1)
    torch.manual_seed(41)
    m_g = ConservedSaddleFlow(make_arm_model_config(base, "G_NFT"))
    _activate_heads(m_g, seed=42)
    cfg_g = make_arm_train_config(
        "G_NFT", rl_iterations=2, rxns_per_iter=1, group_size=4, nft_n_ode_steps=2, nft_epochs=2,
        max_oracle_calls=31, verify_call_reserve=5, checkpoint_call_milestones=(), t1x_anchor_weight=0.0,
    )
    ver_g = _MixedVerifierStub(verify_evals=5)
    tr_g = SingleEndedRLVRTrainer(m_g, cfg_g, device="cpu")
    out_g = tr_g.train_single_ended_rlvr(recs[:1], ver_g)  # type: ignore[arg-type]
    assert ver_g.gad_calls == 0
    assert out_g["n_mixed_non_one_r_pos_adv"] == 0
    assert out_g["max_all_fail_non_one_r_pos_adv_frac"] == 0.0
    assert out_g["cumulative_status_counts"]["budget_exhausted"] > 0
    assert all(math.isfinite(h["nft_loss"]) and math.isfinite(h["nft_reg"]) for h in out_g["history"])

    m_h = ConservedSaddleFlow(make_arm_model_config(base, "H_NFT_D1"))
    _activate_heads(m_h, seed=43)
    cfg_h = make_arm_train_config(
        "H_NFT_D1", rl_iterations=2, rxns_per_iter=1, group_size=4, nft_n_ode_steps=2, nft_epochs=1,
        gad_top_k_per_group=1, max_oracle_calls=2000, verify_call_reserve=5, gad_call_reserve=8,
        checkpoint_call_milestones=(), elite_batch_size=2, t1x_anchor_weight=0.05, anchor_batch_size=1,
    )
    ver_h = _MixedVerifierStub(verify_evals=5, gad_evals=8)
    tr_h = SingleEndedRLVRTrainer(m_h, cfg_h, device="cpu")
    out_h = tr_h.train_single_ended_rlvr(recs[:1], ver_h, anchor_records=recs[:1])  # type: ignore[arg-type]
    assert ver_h.gad_calls == 2  # 1 per iter due to gad_top_k_per_group=1
    assert out_h["elite_buffer_size"] >= 1
    assert out_h["n_mixed_non_one_r_pos_adv"] == 0
    assert out_h["n_stationary_one_r"] >= 1
    assert all(math.isfinite(h["nft_loss"]) and h["elite_cfm_loss"] > 0.0 and h["mode_loss"] >= 0.0 for h in out_h["history"])

    # 5. scripts/v4_1_train_and_eval.py CLI smoke (G_NFT + A --eval-only --zero-spin-cond + Classical_SE_GAD + DFT guard)
    script_path = REPO_ROOT / "scripts" / "v4_1_train_and_eval.py"
    spec = importlib.util.spec_from_file_location("v4_1_train_and_eval", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    se_recs = [r.strip_targets_for_single_ended() for r in recs[:1]]
    pool_npz = tmp_path / "pool.npz"
    save_records_npz(se_recs, pool_npz, single_ended_only=True)
    ckpt_path = save_checkpoint(tmp_path / "init.pt", ConservedSaddleFlow(base))

    with pytest.raises(ValueError, match="DFT"):
        mod.run(["--arm", "G_NFT", "--oracle", "gpu4pyscf", "--dry-run"])

    out_a = tmp_path / "out_a"
    anon_dir = tmp_path / "anon"
    rc_a = mod.run([
        "--arm", "A", "--eval-only", "--zero-spin-cond", "--oracle", "mock",
        "--init-ckpt", str(ckpt_path), "--eval-splits", f"dev={pool_npz}",
        "--eval-k", "1", "--eval-n-ode-steps", "2", "--gad-steps-eval", "2",
        "--n-lanczos", "2", "--irc-steps", "4", "--out-dir", str(out_a),
        "--export-anon-dir", str(anon_dir), "--device", "cpu",
    ])
    assert rc_a == 0
    sum_a = json.loads((out_a / "summary.json").read_text(encoding="utf-8"))
    assert sum_a["zero_spin_cond"] is True and sum_a["dft_calls_used"] == 0 and sum_a["n_iters"] == 0
    assert "dev" in sum_a["eval_splits"] and "low_barrier_30_ge1" in sum_a["eval_splits"]["dev"]
    anon_info = sum_a["anon_exports"]["dev"]
    anon_text = Path(anon_info["anon_path"]).read_text(encoding="utf-8")
    assert '"arm"' not in anon_text and "Frozen_SFT" not in anon_text
    assert Path(anon_info["mapping_key_path"]).parent == out_a

    rc_seg = mod.run([
        "--arm", "Classical_SE_GAD", "--oracle", "mock", "--eval-splits", f"dev={pool_npz}",
        "--eval-k", "1", "--gad-steps-eval", "2", "--n-lanczos", "2", "--irc-steps", "4",
        "--out-dir", str(tmp_path / "out_seg"), "--device", "cpu",
    ])
    assert rc_seg == 0

    out_g_dir = tmp_path / "out_g"
    rc_g = mod.run([
        "--arm", "G_NFT", "--oracle", "mock", "--init-ckpt", str(ckpt_path),
        "--rl-pool", str(pool_npz), "--rl-iterations", "1", "--reactants-per-iter", "1",
        "--group-size", "2", "--nft-n-ode-steps", "2", "--nft-epochs", "1",
        "--n-lanczos", "2", "--irc-steps", "4", "--max-train-oracle-calls", "5000",
        "--save-milestones", "", "--out-dir", str(out_g_dir), "--device", "cpu",
    ])
    assert rc_g == 0
    sum_g = json.loads((out_g_dir / "summary.json").read_text(encoding="utf-8"))
    assert sum_g["dft_calls_used"] == 0 and sum_g["max_all_fail_pos_adv"] == 0.0 and sum_g["n_mixed_non_one_r_pos_adv"] == 0
