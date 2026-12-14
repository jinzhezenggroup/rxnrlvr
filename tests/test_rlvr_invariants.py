"""Five mandatory mathematical & physical invariant tests + synthetic closed-loop for rxnrlvr (#213)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from rxnrlvr.data import ReactionRecord, make_synthetic_dataset
from rxnrlvr.geometry import approximate_be_from_graph, covalent_adjacency
from rxnrlvr.models.flow import (
    ConservedSaddleConfig,
    ConservedSaddleFlow,
    center_masked,
    collate_records,
    project_conserved_be,
)
from rxnrlvr.oracles import HarmonicSaddleMockOracle, MoleculeInput
from rxnrlvr.rlvr.metrics import decode_be_conserved, exact_mcnemar_pvalue, wilson_ci
from rxnrlvr.rlvr.trainer import (
    SingleEndedRLVRTrainer,
    TrainConfig,
    analytic_per_dof_kl,
    evaluate_single_ended_oracle,
    load_checkpoint,
)
from rxnrlvr.verifier.saddle import (
    MatrixFreeSaddleVerifier,
    RewardConfig,
    VerificationResult,
    damped_irc_single_ended,
    exact_numerical_hessian_modes,
    gentlest_ascent_search,
    matrix_free_lowest_modes,
    shape_single_ended_group_rewards,
)


def _activate_output_heads(model: ConservedSaddleFlow, seed: int = 123) -> None:
    """Replace zero-initialized final head layers with non-zero weights for non-trivial invariant checks."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.geom_head.proj.weight.copy_(
            0.2 * torch.randn(model.geom_head.proj.weight.shape, generator=gen)
        )
        if model.be_head is not None:
            for layer in (model.be_head.pair[-1], model.be_head.diag[-1]):
                layer.weight.copy_(0.15 * torch.randn(layer.weight.shape, generator=gen))
                layer.bias.copy_(0.05 * torch.randn(layer.bias.shape, generator=gen))


def _variable_size_records() -> list[ReactionRecord]:
    recs = make_synthetic_dataset(2, seed=5)
    # Build a second 6-atom molecule so batch padding mask is exercised!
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
        reaction_id="var6",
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
        p_elec_cond=np.linspace(-0.1, 0.3, 24, dtype=np.float32).reshape(6, 4),
    )
    rec6.ensure_reactant_metadata()
    return [recs[0], rec6]


# ---------------------------------------------------------------------------
# Invariant 1: Exact O(3) Equivariance (rotations & reflections) + Zero-CoM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["single_ended", "double_ended"])
@pytest.mark.parametrize("det_sign", [1.0, -1.0])
def test_invariant_1_o3_equivariance_and_zero_com(mode: str, det_sign: float) -> None:
    torch.manual_seed(11)
    cfg = ConservedSaddleConfig(
        mode=mode, hidden_dim=32, vec_dim=12, edge_dim=24, n_layers=2, n_rbf=12, n_rbf_endpoint=8
    )
    model = ConservedSaddleFlow(cfg).eval()
    _activate_output_heads(model, seed=19)

    recs = _variable_size_records()
    batch = collate_records(recs, device="cpu", mode=mode, include_targets=False)
    gen = torch.Generator().manual_seed(7)
    x_cur, b_cur = model.draw_prior(batch, deterministic=False, generator=gen)
    t = torch.tensor([0.35, 0.72], dtype=torch.float32)

    with torch.no_grad():
        x1, b1 = model.forward(x_cur, b_cur, t, batch)

    # Zero-CoM check
    m = batch.mask.unsqueeze(-1).to(x1.dtype)
    com = (x1 * m).sum(dim=1) / m.sum(dim=1)
    assert float(com.abs().max().item()) < 1.0e-5

    # Construct orthogonal Q in O(3) with det(Q) == det_sign and random translation
    rng = np.random.default_rng(101 if det_sign > 0 else 202)
    q_np, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_np) * det_sign < 0:
        q_np[:, 0] *= -1.0
    assert abs(np.linalg.det(q_np) - det_sign) < 1.0e-12
    q = torch.as_tensor(q_np, dtype=torch.float32)
    shift = torch.tensor([[[4.2, -2.1, 1.8]]], dtype=torch.float32)

    def _xform(coords: Tensor | None) -> Tensor | None:
        if coords is None:
            return None
        return center_masked(coords @ q.T + shift, batch.mask)

    batch_rot = copy.copy(batch)
    batch_rot.r_pos = _xform(batch.r_pos)  # type: ignore[assignment]
    batch_rot.p_pos = _xform(batch.p_pos)
    batch_rot.mid_pos = _xform(batch.mid_pos)
    x_cur_rot = _xform(x_cur)
    assert x_cur_rot is not None

    with torch.no_grad():
        x1_rot, b1_rot = model.forward(x_cur_rot, b_cur, t, batch_rot)

    x1_expected = (x1 @ q.T) * m
    equiv_err = float((x1_rot - x1_expected).abs().max().item())
    be_inv_err = float((b1_rot - b1).abs().max().item())
    assert equiv_err < 2.0e-5, f"O(3) equivariance error {equiv_err} >= 2e-5"
    assert be_inv_err < 2.0e-5, f"O(3) BE invariance error {be_inv_err} >= 2e-5"


# ---------------------------------------------------------------------------
# Invariant 2: Exact BE Symmetry (0) & Float64 Zero-Sum Conservation (< 1e-15)
# ---------------------------------------------------------------------------
def test_invariant_2_be_electron_conservation_float64() -> None:
    torch.manual_seed(22)
    cfg = ConservedSaddleConfig(
        mode="single_ended", hidden_dim=32, vec_dim=12, edge_dim=24, n_layers=2, n_rbf=12, n_rbf_endpoint=8
    )
    model = ConservedSaddleFlow(cfg).double().eval()
    _activate_output_heads(model, seed=29)

    recs = _variable_size_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False, dtype=torch.float64)
    gen = torch.Generator().manual_seed(3)
    x_cur, b_cur = model.draw_prior(batch, deterministic=False, generator=gen)
    t = torch.tensor([0.25, 0.80], dtype=torch.float64)

    # Check raw projection operator
    raw = torch.randn((2, batch.max_atoms, batch.max_atoms), dtype=torch.float64)
    proj = project_conserved_be(raw, batch.mask)
    assert float((proj - proj.transpose(1, 2)).abs().max().item()) == 0.0
    assert float(proj.sum(dim=(1, 2)).abs().max().item()) < 1.0e-15

    # Check full model BE head conservation
    with torch.no_grad():
        _x1, b1 = model.forward(x_cur, b_cur, t, batch)
    db = b1 - batch.b_r
    sym_err = float((db - db.transpose(1, 2)).abs().max().item())
    drift = float(db.sum(dim=(1, 2)).abs().max().item())
    assert sym_err == 0.0, f"BE symmetry error must be 0, got {sym_err}"
    assert drift < 1.0e-15, f"BE zero-sum float64 drift {drift} >= 1e-15"

    # Check integer conserved BE decoder on formaldehyde (CH2O: 12 valence electrons)
    z_ch2o = np.array([6, 8, 1, 1], dtype=np.int32)
    b_ch2o = np.array(
        [[0.0, 2.0, 1.0, 1.0], [2.0, 4.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    b_dec, _ = decode_be_conserved(z_ch2o, b_ch2o + 0.04 * np.eye(4), charge=0.0, uhf=0)
    assert b_dec is not None
    assert int(b_dec.sum()) == 12


# ---------------------------------------------------------------------------
# Invariant 3: ODE-SDE Log-Prob Parity (< 1e-5) & Exact Zero KL at theta=ref
# ---------------------------------------------------------------------------
def test_invariant_3_sde_log_prob_parity_and_exact_zero_kl() -> None:
    torch.manual_seed(33)
    cfg = ConservedSaddleConfig(
        mode="single_ended",
        prior_type="isotropic_around_anchor",
        hidden_dim=32,
        vec_dim=12,
        edge_dim=24,
        n_layers=2,
        n_rbf=12,
        n_rbf_endpoint=8,
    )
    model = ConservedSaddleFlow(cfg).eval()
    _activate_output_heads(model, seed=37)
    ref_model = copy.deepcopy(model).eval()

    recs = _variable_size_records()
    batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=False)
    gen = torch.Generator().manual_seed(42)

    traj = model.sample_sde(batch, n_steps=8, noise_scale=0.30, generator=gen)
    lp_eval, means_eval, stds = model.evaluate_sde_policy(traj, batch, noise_scale=0.30)
    lp_diff = float((lp_eval - traj.log_probs).abs().max().item())
    assert lp_diff < 1.0e-5, f"sample_sde vs evaluate_sde_policy log_prob diff {lp_diff} >= 1e-5"

    # Per-step helper matches full evaluation exactly and KL == 0 at theta == theta_ref
    for k in range(int(traj.log_probs.shape[0])):
        lp_k, mean_k, std_k = model.evaluate_sde_step(traj, batch, k, noise_scale=0.30)
        _lp_r, mean_ref_k, _std_r = ref_model.evaluate_sde_step(traj, batch, k, noise_scale=0.30)
        assert float((lp_k - traj.log_probs[k]).abs().max().item()) < 1.0e-5
        kl_k = analytic_per_dof_kl(mean_k, mean_ref_k, std_k, batch.mask)
        assert float(kl_k.abs().max().item()) == 0.0

    # Perturbing policy weights produces strictly positive KL
    with torch.no_grad():
        model.geom_head.proj.weight.add_(0.05)
    _lp2, mean_pert, std0 = model.evaluate_sde_step(traj, batch, 0, noise_scale=0.30)
    kl_pert = analytic_per_dof_kl(mean_pert, means_eval[0], std0, batch.mask)
    assert float(kl_pert.min().item()) > 0.0


# ---------------------------------------------------------------------------
# Invariant 4: Single-Ended Firewall & Anti-Mode-Collapse Group Reward Shaping
# ---------------------------------------------------------------------------
def test_invariant_4_firewall_and_anti_mode_collapse_rewards() -> None:
    cfg = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=8, edge_dim=16, n_layers=1)
    model = ConservedSaddleFlow(cfg).eval()
    recs = make_synthetic_dataset(2, seed=4)

    # Batch with ts_pos / b_p must be rejected during single-ended sampling
    leaked_batch = collate_records(recs, device="cpu", mode="single_ended", include_targets=True)
    assert leaked_batch.ts_pos is not None
    with pytest.raises(ValueError, match="firewall violation"):
        model.sample_ode(leaked_batch, n_steps=4)
    with pytest.raises(ValueError, match="firewall violation"):
        model.sample_sde(leaked_batch, n_steps=4)

    # Anti-mode-collapse monotonicity: 2 distinct channels strictly beat 2 duplicates,
    # and unseen novel channel beats already-known channel.
    rcfg = RewardConfig()

    def _mk_ver(status: str, irc_label: str, chan: str | None, rew: float) -> VerificationResult:
        return VerificationResult(
            status=status,
            converged=True,
            energy_eh=0.0,
            barrier_fwd_kcal=25.0,
            barrier_rev_kcal=25.0,
            grad_rms_eh_bohr=1e-3,
            grad_max_eh_bohr=2e-3,
            min_dist_ang=1.0,
            nu1_cm1=-600.0,
            nu2_cm1=200.0,
            n_imag=1,
            is_index1_saddle=True,
            v1_cart_unit=None,
            irc_label=irc_label,
            irc_connected=(irc_label == "one_R"),
            irc_score=1.0 if irc_label == "one_R" else 0.0,
            channel_key=chan,
            channel_display=chan,
            x_p_irc_ang=None,
            b_p_irc=None,
            spin_contamination=0.0,
            reward=rew,
            n_oracle_evals=10,
        )

    dup_group = [
        _mk_ver("verified_one_R", "one_R", "chan_A", 1.20),
        _mk_ver("verified_one_R", "one_R", "chan_A", 1.18),
    ]
    div_group = [
        _mk_ver("verified_one_R", "one_R", "chan_A", 1.20),
        _mk_ver("verified_one_R", "one_R", "chan_B", 1.18),
    ]
    sh_dup = shape_single_ended_group_rewards(dup_group, known_channel_keys={"chan_A"}, reward_cfg=rcfg)
    sh_div = shape_single_ended_group_rewards(div_group, known_channel_keys={"chan_A"}, reward_cfg=rcfg)
    assert sh_div[1] > sh_dup[1], "Distinct novel channel must strictly beat duplicate channel"
    assert sh_div.sum() > sh_dup.sum()

    # Check statistics helpers
    ci = wilson_ci(8, 10)
    assert 0.0 < ci[0] < 0.8 < ci[1] < 1.0
    mc = exact_mcnemar_pvalue([False] * 10, [True] * 8 + [False] * 2)
    assert mc["p_value"] < 0.01


# ---------------------------------------------------------------------------
# Invariant 5: Matrix-Free Lanczos Spectral Parity (< 1 cm^-1), BE-GAD,
#              Single-Ended Damped IRC, and 3-Iter SFT -> RLVR Closed Loop
# ---------------------------------------------------------------------------
def test_invariant_5_lanczos_parity_gad_irc_and_closed_loop(tmp_path: Path) -> None:
    recs = make_synthetic_dataset(4, seed=0)
    rec0 = recs[0]
    assert rec0.ts_coords_ang is not None and rec0.p_coords_ang is not None
    assert rec0.b_r is not None and rec0.b_p is not None
    oracle = HarmonicSaddleMockOracle(rec0.r_coords_ang, rec0.ts_coords_ang, rec0.p_coords_ang)

    mol_ts = MoleculeInput(rec0.atomic_numbers, rec0.ts_coords_ang, charge=0.0, uhf=0)
    mol_r = MoleculeInput(rec0.atomic_numbers, rec0.r_coords_ang, charge=0.0, uhf=0)

    # 5a. Matrix-free Lanczos matches full numerical Hessian lowest imaginary mode < 1 cm^-1
    f_exact, _v_ex, ok_ex, _ = exact_numerical_hessian_modes(oracle, mol_ts)
    f_lanc, v_lanc, ok_la, _ = matrix_free_lowest_modes(oracle, mol_ts, n_lanczos=6)
    assert ok_ex and ok_la and v_lanc is not None
    assert f_exact[0] < -100.0, f"Expected true imaginary mode, got {f_exact[0]}"
    assert f_exact[1] > 0.0, f"Expected Morse index-1 saddle, got nu2={f_exact[1]}"
    assert abs(float(f_lanc[0] - f_exact[0])) < 1.0, (
        f"Lanczos nu1={f_lanc[0]:.3f} vs exact Hessian nu1={f_exact[0]:.3f} differs >= 1 cm^-1"
    )

    # 5b. Single-ended damped IRC classifies true TS as one_R with canonical channel key
    irc = damped_irc_single_ended(oracle, mol_ts, v_lanc, mol_r, n_steps=25)
    assert irc["irc_label"] == "one_R"
    assert irc["irc_connected"] is True
    assert irc["channel_key"] is not None
    assert irc["b_p_irc"] is not None

    # 5c. Perturbed TS + BE-seeded GAD lowers nuclear force RMS and verifies as verified_one_R
    rng = np.random.default_rng(7)
    mol_pert = MoleculeInput(
        rec0.atomic_numbers,
        rec0.ts_coords_ang + rng.normal(0.0, 0.05, size=rec0.ts_coords_ang.shape),
        charge=0.0,
        uhf=0,
    )
    _, f_before, _, _ = oracle.evaluate_one(mol_pert)
    assert f_before is not None
    g_before = float(np.sqrt(np.mean(f_before * f_before)))
    mol_ref, _v_gad, n_gad = gentlest_ascent_search(oracle, mol_pert, n_steps=16)
    _, f_after, _, _ = oracle.evaluate_one(mol_ref)
    assert f_after is not None and n_gad > 0
    g_after = float(np.sqrt(np.mean(f_after * f_after)))
    assert g_after < g_before

    verifier = MatrixFreeSaddleVerifier(oracle, n_lanczos=6, check_irc=True, irc_steps=20)
    ver_ts = verifier.verify_single_ended(mol_ts, mol_r, b_r=rec0.b_r, b_pred=rec0.b_p)
    assert ver_ts.status == "verified_one_R"
    assert ver_ts.is_index1_saddle is True

    # Verify both_R suppression (no index1_bonus on both_R; verified_one_R strictly beats both_R)
    rcfg_chk = RewardConfig()
    assert rcfg_chk.both_r_penalty >= 0.30
    # Construct a conformational saddle whose two minima share R's covalent graph -> both_R
    p_conf = rec0.r_coords_ang.copy()
    p_conf[0, 2] += 0.30
    ts_conf = 0.5 * (rec0.r_coords_ang + p_conf)
    mol_both = MoleculeInput(rec0.atomic_numbers, ts_conf, charge=0.0, uhf=0)
    sym_oracle = HarmonicSaddleMockOracle(rec0.r_coords_ang, ts_conf, p_conf)
    ver_sym = MatrixFreeSaddleVerifier(sym_oracle, reward_cfg=rcfg_chk, n_lanczos=6, check_irc=True, irc_steps=20)
    v_both = ver_sym.verify_single_ended(mol_both, mol_r, b_r=rec0.b_r, b_pred=rec0.b_p)
    assert v_both.status == "index1_both_R"
    assert ver_ts.reward > v_both.reward + 0.50

    # Verify multi_channel_elites=False enforces single-slot archive per reactant
    def _mk_v(chan: str, rew: float) -> VerificationResult:
        return VerificationResult(
            status="verified_one_R", converged=True, energy_eh=0.0,
            barrier_fwd_kcal=25.0, barrier_rev_kcal=25.0,
            grad_rms_eh_bohr=1e-3, grad_max_eh_bohr=2e-3, min_dist_ang=1.0,
            nu1_cm1=-600.0, nu2_cm1=200.0, n_imag=1, is_index1_saddle=True,
            v1_cart_unit=None, irc_label="one_R", irc_connected=True,
            irc_score=1.0, channel_key=chan, channel_display=chan,
            x_p_irc_ang=None, b_p_irc=None, spin_contamination=0.0,
            reward=rew, n_oracle_evals=10,
        )

    small_cfg = ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=4, edge_dim=8, n_layers=1)
    tr_single = SingleEndedRLVRTrainer(ConservedSaddleFlow(small_cfg), TrainConfig(multi_channel_elites=False), device="cpu")
    tr_single._register_elite(rec0, rec0.ts_coords_ang, _mk_v("chan_A", 1.2))
    tr_single._register_elite(rec0, rec0.ts_coords_ang, _mk_v("chan_B", 1.5))
    assert len(tr_single.elite_archive) == 1
    tr_multi = SingleEndedRLVRTrainer(ConservedSaddleFlow(small_cfg), TrainConfig(multi_channel_elites=True), device="cpu")
    tr_multi._register_elite(rec0, rec0.ts_coords_ang, _mk_v("chan_A", 1.2))
    tr_multi._register_elite(rec0, rec0.ts_coords_ang, _mk_v("chan_B", 1.5))
    assert len(tr_multi.elite_archive) == 2

    # 5d. End-to-end 3-iteration SFT -> Single-Ended Flow-GRPO + BE-GAD closed loop
    torch.manual_seed(99)
    cfg = ConservedSaddleConfig(
        mode="single_ended",
        hidden_dim=24,
        vec_dim=8,
        edge_dim=16,
        n_layers=2,
        n_rbf=12,
        n_rbf_endpoint=8,
        sigma_x=0.12,
    )
    model = ConservedSaddleFlow(cfg)
    tcfg = TrainConfig(
        sft_steps=25,
        sft_batch_size=4,
        sft_lr=2.0e-3,
        sft_warmup_steps=5,
        sft_eval_every=25,
        symmetrize_endpoints=False,
        rl_iterations=3,
        rxns_per_iter=2,
        group_size=4,
        sde_steps=6,
        noise_scale=0.20,
        rl_lr=1.0e-4,
        ppo_epochs=1,
        enable_diversity=True,
        enable_gad_self_play=True,
        gad_top_k_per_rxn=1,
        gad_steps=8,
        anchor_batch_size=2,
        max_oracle_calls=5000,
        seed=99,
    )
    trainer = SingleEndedRLVRTrainer(model, tcfg, device="cpu")
    sft_ckpt = tmp_path / "sft.pt"
    sft_out = trainer.train_sft(recs, recs[:2], checkpoint_path=sft_ckpt)
    assert sft_out["steps_completed"] == 25
    assert sft_ckpt.exists()

    rl_ckpt = tmp_path / "rlvr.pt"
    rl_out = trainer.train_single_ended_rlvr(
        recs[:2], verifier, anchor_records=recs, checkpoint_path=rl_ckpt
    )
    assert rl_out["iterations_completed"] == 3
    assert rl_out["stop_reason"] == "completed"
    assert rl_out["total_oracle_calls"] > 0
    assert all(np.isfinite(row["ppo_loss"]) and np.isfinite(row["kl_per_dof"]) for row in rl_out["history"])
    assert rl_ckpt.exists()

    # Reload checkpoint and run product-free single-ended evaluation
    reloaded, meta = load_checkpoint(rl_ckpt, device="cpu", use_ema=False)
    assert meta["stage"] == "single_ended_rlvr"
    ev = evaluate_single_ended_oracle(reloaded, recs[:2], verifier, k_samples=2, n_ode_steps=6, device="cpu")
    assert ev["n_reactants"] == 2
    assert sum(ev["status_counts"].values()) == 4


def test_real_tblite_verifier_smoke_if_available() -> None:
    pytest.importorskip("tblite")
    from rxnrlvr.oracles import TbliteGFN2Oracle

    ora = TbliteGFN2Oracle()
    ver = MatrixFreeSaddleVerifier(ora, n_lanczos=4, check_irc=False)
    # H2O near equilibrium (should cleanly converge as non_index1)
    mol_h2o = MoleculeInput(
        np.array([8, 1, 1], np.int32),
        np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]),
        charge=0.0,
        uhf=0,
    )
    res = ver.verify_single_ended(mol_h2o, mol_h2o)
    assert res.converged is True
    assert res.status == "non_index1"
    assert res.is_index1_saddle is False
    assert np.isfinite(res.reward)
