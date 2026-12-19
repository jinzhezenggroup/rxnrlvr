"""Size-consistent electronic-state-conditioned conserved event-geometry flow (ConservedSaddleFlow).

Clean-room implementation combining:
- Exact zero-sum BE electron conservation projection (symmetry error 0, float64 drift < 1e-15).
- Clean-target (X1, B1) prediction with clipped velocity time weighting w(t) and late t^2 distance L1.
- Size-consistent O(3)-equivariant PaiNN scalar-vector + symmetric pair-update layers with smooth
  cosine radial cutoff (r_cut = 6.5 Å), local effective coordination normalization (deg_eff),
  full periodic-table Z embedding, and reactant-only electronic descriptors [q_r, s_r, W_r, Q_tot].
- Exact marginal-preserving ODE-to-SDE conversion with per-DOF zero-CoM Gaussian log-probabilities
  and per-step evaluation for memory-efficient Flow-GRPO gradient accumulation.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import (
    AMU_TO_ELECTRON_MASS,
    ATOMIC_MASS_AMU,
    covalent_adjacency,
    harmonic_laplacian_factor,
    shortest_path_distances,
)

try:
    from rxnrlvr.geometry import (
        MODE_CANONICAL_METRIC,
        atomic_masses_au_torch as _geom_atomic_masses_au_torch,
        cart_mode_to_mw_torch as _geom_cart_mode_to_mw_torch,
        mode_alignment_loss_torch as _geom_mode_alignment_loss_torch,
        mw_mode_to_cart_torch as _geom_mw_mode_to_cart_torch,
        project_mode_tr_torch as _geom_project_mode_tr_torch,
    )
    _HAS_GEOM_MODE_HELPERS = True
except ImportError:  # Pre-merge isolated workspace fallback until swarm-eng-geometry lands.
    MODE_CANONICAL_METRIC = "mass_weighted"
    _geom_atomic_masses_au_torch = None  # type: ignore[assignment]
    _geom_cart_mode_to_mw_torch = None  # type: ignore[assignment]
    _geom_mode_alignment_loss_torch = None  # type: ignore[assignment]
    _geom_mw_mode_to_cart_torch = None  # type: ignore[assignment]
    _geom_project_mode_tr_torch = None  # type: ignore[assignment]
    _HAS_GEOM_MODE_HELPERS = False

UPDATE_VEC_EPS: float = 1.0e-6
MAX_SPD_DIST: int = 8
N_SPD_BINS: int = MAX_SPD_DIST + 2  # 0..8 + 9=disconnected/padded
CANONICAL_MODE_SPACE: str = MODE_CANONICAL_METRIC
VALID_MODE_SPACES: frozenset[str] = frozenset({"mass_weighted", "cartesian", "cartesian_mw"})
V3_OPTIONAL_STATE_PREFIXES: tuple[str, ...] = (
    "mode_head.",
    "event_policy_head.",
    "cond_db_edge.",
    "cond_db_node.",
)


@dataclass(frozen=True)
class ConservedSaddleConfig:
    """Configuration for :class:`ConservedSaddleFlow`."""

    mode: str = "single_ended"                   # "single_ended" | "double_ended"
    condition_on_x_r: bool = True                # False enables pure-2D graph-only mode
    predict_event: bool = True                   # Conserved BE event head
    prior_type: str = "isotropic_around_anchor"  # "isotropic_around_anchor" | "harmonic_around_anchor" | "graph_harmonic"
    hidden_dim: int = 160
    vec_dim: int = 40
    edge_dim: int = 80
    n_layers: int = 6
    n_rbf: int = 32
    n_rbf_endpoint: int = 16
    r_cut: float = 6.5
    max_z: int = 100
    elec_dim: int = 4                            # 4D reactant-only; double_ended uses 2*elec_dim = 8D
    sigma_x: float = 0.35                        # 0.35-0.45 Å single-ended; 0.12 Å double-ended
    sigma_b: float = 0.50
    smoothing_sigma_x: float = 0.0               # Optional SFT-only x_t denoising regularization
    smoothing_sigma_b: float = 0.0
    use_time_weight: bool = True
    time_weight_clip: float = 0.90
    geometry_loss_weight: float = 1.5
    distance_loss_weight: float = 2.0
    event_loss_weight: float = 1.0
    use_pair_updates: bool = True
    use_spd_features: bool = True
    # v3 [v-] unstable tangent head (RP^(3N-7))
    predict_mode: bool = False                   # Enable O(3)-equivariant unstable tangent head
    mode_loss_weight: float = 0.0                # Weight for sign-invariant L_mode = 1 - <u_hat, u_ts>^2
    mode_tr_project: bool = True                 # Project predicted tangent orthogonal to translations & rotations
    mode_init_std: float = 0.02                  # Small non-zero init to avoid L_mode=1 zero-gradient saddle at u=0
    mode_space: str = CANONICAL_MODE_SPACE       # "mass_weighted" | "cartesian" | "cartesian_mw"
    # v3 shared-backbone template-free factorized p_phi(ΔB | R) p_theta(X‡, [v-] | R, ΔB)
    factorized_event: bool = False               # Enable explicit event policy π_φ(ΔB | R) + ΔB-conditioned geometry flow
    event_max_breaks: int = 4                    # Max single-bond-order break edits per event
    event_max_forms: int = 4                     # Max single-bond-order form edits per event
    event_policy_detach_backbone: bool = True    # Detach shared backbone for π_φ so event PG avoids perturbing p_θ
    event_forbid_noop: bool = True               # Forbid ΔB = 0 when at least one valid form edit exists
    # Optional joint (X, B) stochastic reverse-SDE noise for Flow-GRPO (#6 c2; 0.0 preserves v2 deterministic b)
    sde_noise_scale_b: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConservedSaddleConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def with_overrides(self, **kwargs: Any) -> ConservedSaddleConfig:
        unknown = set(kwargs) - set(self.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown ConservedSaddleConfig override(s): {sorted(unknown)}")
        return replace(self, **kwargs)


@dataclass
class FlowBatch:
    """Padded minibatch for :class:`ConservedSaddleFlow` with explicit target isolation."""

    atomic_numbers: Tensor               # (B, M) int64
    mask: Tensor                         # (B, M) bool
    r_pos: Tensor                        # (B, M, 3)
    b_r: Tensor                          # (B, M, M)
    spd: Tensor                          # (B, M, M) int64
    harm_factor: Tensor                  # (B, M, M)
    r_elec: Tensor                       # (B, M, 4)
    charge: Tensor                       # (B,)
    uhf: Tensor                          # (B,)
    p_pos: Tensor | None = None          # (B, M, 3) (None in single-ended inference/RLVR!)
    mid_pos: Tensor | None = None        # (B, M, 3) (double-ended IDPP midpoint)
    p_elec: Tensor | None = None         # (B, M, 4) (double-ended only)
    ts_pos: Tensor | None = None         # (B, M, 3) (SFT/self-play training target only!)
    b_p: Tensor | None = None            # (B, M, M) (SFT/self-play training target only!)
    mode_vec: Tensor | None = None       # (B, M, 3) target canonical unit tangent [v-] (training target only!)
    mode_mask: Tensor | None = None      # (B,) bool indicating items with a valid mode_vec target
    cond_delta_b: Tensor | None = None   # (B, M, M) conditioning ΔB for factorized p_θ(X‡, [v-] | R, ΔB)
    sample_weight: Tensor | None = None  # (B,) optional per-sample loss weight

    @property
    def batch_size(self) -> int:
        return int(self.atomic_numbers.shape[0])

    @property
    def max_atoms(self) -> int:
        return int(self.atomic_numbers.shape[1])

    def anchor(self, mode: str, prior_type: str) -> Tensor:
        if prior_type == "graph_harmonic":
            return torch.zeros_like(self.r_pos)
        if mode == "double_ended":
            if self.mid_pos is not None:
                return center_masked(self.mid_pos, self.mask)
            if self.p_pos is not None:
                return center_masked(0.5 * (self.r_pos + self.p_pos), self.mask)
        return center_masked(self.r_pos, self.mask)

    def repeat_interleave(self, repeats: int) -> FlowBatch:
        def _rep(t: Tensor | None) -> Tensor | None:
            return t.repeat_interleave(repeats, dim=0) if t is not None else None

        return FlowBatch(
            atomic_numbers=self.atomic_numbers.repeat_interleave(repeats, dim=0),
            mask=self.mask.repeat_interleave(repeats, dim=0),
            r_pos=self.r_pos.repeat_interleave(repeats, dim=0),
            b_r=self.b_r.repeat_interleave(repeats, dim=0),
            spd=self.spd.repeat_interleave(repeats, dim=0),
            harm_factor=self.harm_factor.repeat_interleave(repeats, dim=0),
            r_elec=self.r_elec.repeat_interleave(repeats, dim=0),
            charge=self.charge.repeat_interleave(repeats, dim=0),
            uhf=self.uhf.repeat_interleave(repeats, dim=0),
            p_pos=_rep(self.p_pos),
            mid_pos=_rep(self.mid_pos),
            p_elec=_rep(self.p_elec),
            ts_pos=_rep(self.ts_pos),
            b_p=_rep(self.b_p),
            mode_vec=_rep(self.mode_vec),
            mode_mask=_rep(self.mode_mask),
            cond_delta_b=_rep(self.cond_delta_b),
            sample_weight=_rep(self.sample_weight),
        )

    def index_select(self, indices: Tensor) -> FlowBatch:
        """Fast GPU/CPU zero-copy minibatch slicing with dynamic max-atom trimming."""
        sub_mask = self.mask.index_select(0, indices)
        m_max = max(int(sub_mask.sum(dim=1).max().item()), 1)

        def _sel_atom(t: Tensor | None) -> Tensor | None:
            return t.index_select(0, indices)[:, :m_max] if t is not None else None

        def _sel_pair(t: Tensor | None) -> Tensor | None:
            return t.index_select(0, indices)[:, :m_max, :m_max] if t is not None else None

        return FlowBatch(
            atomic_numbers=self.atomic_numbers.index_select(0, indices)[:, :m_max],
            mask=sub_mask[:, :m_max],
            r_pos=self.r_pos.index_select(0, indices)[:, :m_max],
            b_r=self.b_r.index_select(0, indices)[:, :m_max, :m_max],
            spd=self.spd.index_select(0, indices)[:, :m_max, :m_max],
            harm_factor=self.harm_factor.index_select(0, indices)[:, :m_max, :m_max],
            r_elec=self.r_elec.index_select(0, indices)[:, :m_max],
            charge=self.charge.index_select(0, indices),
            uhf=self.uhf.index_select(0, indices),
            p_pos=_sel_atom(self.p_pos),
            mid_pos=_sel_atom(self.mid_pos),
            p_elec=_sel_atom(self.p_elec),
            ts_pos=_sel_atom(self.ts_pos),
            b_p=_sel_pair(self.b_p),
            mode_vec=_sel_atom(self.mode_vec),
            mode_mask=self.mode_mask.index_select(0, indices) if self.mode_mask is not None else None,
            cond_delta_b=_sel_pair(self.cond_delta_b),
            sample_weight=self.sample_weight.index_select(0, indices) if self.sample_weight is not None else None,
        )


@dataclass
class SDERollout:
    """Recorded SDE rollout trajectory for exact Flow-GRPO log-prob re-evaluation."""

    xs: Tensor             # (K+1, B, M, 3)
    bs: Tensor             # (K+1, B, M, M)
    ts: Tensor             # (K,)
    log_probs: Tensor      # (K_stoch, B) per-DOF zero-CoM Gaussian log-probs
    final_coords: Tensor   # (B, M, 3)
    final_be: Tensor       # (B, M, M)
    final_mode: Tensor | None = None  # (B, M, 3) predicted unit tangent at final step (when predict_mode=True)
    noise_scale_b: float = 0.0        # Conserved-BE reverse-SDE noise scale used during rollout


@dataclass
class EventPolicyRollout:
    """Recorded conserved discrete bond-edit rollout from ``pi_phi(ΔB | R)``."""

    actions: Tensor        # (B, max_breaks + max_forms) int64
    delta_b: Tensor        # (B, M, M) exact symmetric zero-row-sum ΔB
    log_prob: Tensor       # (B,) exact sum of active-step log pi_phi(a_t | s_t)
    entropy: Tensor        # (B,) exact sum of active-step categorical entropies
    forbid_noop: bool = True
    max_atoms: int | None = None  # Padded M used to encode upper-triangular pair indices


def active_pairs(mask: Tensor) -> Tensor:
    return mask[:, :, None] & mask[:, None, :]


def center_masked(coords: Tensor, mask: Tensor) -> Tensor:
    """Subtract masked centroid per molecule and zero out padded atoms."""
    m = mask.unsqueeze(-1).to(coords.dtype)
    denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (coords * m).sum(dim=1, keepdim=True) / denom
    return (coords - mean) * m


def project_conserved_be(v: Tensor, mask: Tensor) -> Tensor:
    """Orthogonal projection onto ``{V = V^T, sum_{i,j in active} V_ij = 0}``."""
    m = active_pairs(mask).to(v.dtype)
    v_sym = 0.5 * (v + v.transpose(1, 2)) * m
    count = m.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    return (v_sym - v_sym.sum(dim=(1, 2), keepdim=True) / count) * m


def sample_zero_com_noise(
    mask: Tensor,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> Tensor:
    eps = torch.randn((*mask.shape, 3), device=mask.device, dtype=dtype, generator=generator)
    return center_masked(eps, mask)


def sample_conserved_be_noise(
    mask: Tensor,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> Tensor:
    bsz, n = mask.shape
    g = torch.randn((bsz, n, n), device=mask.device, dtype=dtype, generator=generator)
    eps = (g + g.transpose(1, 2)) / math.sqrt(2.0)
    eye = torch.eye(n, dtype=torch.bool, device=mask.device)[None]
    eps = torch.where(eye, g, eps)
    return project_conserved_be(eps, mask)


def sample_isotropic_conserved_be_noise(
    mask: Tensor,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Exact Frobenius-isotropic standard Gaussian on ``{V = V^T, sum_{i,j in active} V_ij = 0}``."""
    bsz, n = mask.shape
    g = torch.randn((bsz, n, n), device=mask.device, dtype=dtype, generator=generator)
    return project_conserved_be(g, mask)


def project_zero_row_sum_be(v: Tensor, mask: Tensor) -> Tensor:
    """Symmetrize off-diagonal entries and set ``D_ii = -sum_{j != i} D_ij`` (zero row & total sum)."""
    m_pair = active_pairs(mask)
    n = v.shape[1]
    eye = torch.eye(n, dtype=torch.bool, device=v.device)[None]
    off_mask = (m_pair & (~eye)).to(v.dtype)
    off = 0.5 * (v + v.transpose(1, 2)) * off_mask
    diag = -off.sum(dim=-1) * mask.to(v.dtype)
    return (off + torch.diag_embed(diag)) * m_pair.to(v.dtype)


def atomic_masses_au_tensor(
    atomic_numbers: Tensor,
    *,
    mask: Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Return atomic masses in electron masses (atomic units) matching ``geometry.atomic_masses_au_torch``."""
    if _HAS_GEOM_MODE_HELPERS and _geom_atomic_masses_au_torch is not None:
        return _geom_atomic_masses_au_torch(atomic_numbers, mask=mask, dtype=dtype)
    z_clamped = atomic_numbers.clamp_min(0)
    max_z = max(int(z_clamped.max().item()) if z_clamped.numel() > 0 else 0, 100)
    table = [1.0] * (max_z + 1)
    for z in range(1, max_z + 1):
        table[z] = ATOMIC_MASS_AMU.get(z, float(z) * 2.0) * AMU_TO_ELECTRON_MASS
    lut = torch.tensor(table, dtype=dtype, device=atomic_numbers.device)
    out = lut[z_clamped]
    if mask is not None:
        out = torch.where(mask, out, torch.ones_like(out))
    return out


def project_tangent_tr(
    v: Tensor,
    coords: Tensor,
    mask: Tensor,
    *,
    masses: Tensor | None = None,
    space: str = CANONICAL_MODE_SPACE,
    normalize: bool = False,
) -> Tensor:
    """O(3)-equivariant batched projection removing rigid translations and rotations.

    Delegates to ``geometry.project_mode_tr_torch`` when available, with an identical float64
    detached-frame ``I^+`` fallback so degenerate inertia tensors never produce NaN gradients.
    """
    if space not in VALID_MODE_SPACES:
        raise ValueError(f"Unsupported mode space: {space!r} (expected one of {sorted(VALID_MODE_SPACES)})")
    if _HAS_GEOM_MODE_HELPERS and _geom_project_mode_tr_torch is not None:
        if space == "mass_weighted":
            return _geom_project_mode_tr_torch(
                v, coords, masses=masses, mask=mask, normalize=normalize, detach_frame=True, eps=1.0e-12
            )
        if space == "cartesian":
            return _geom_project_mode_tr_torch(
                v, coords, masses=None, mask=mask, normalize=normalize, detach_frame=True, eps=1.0e-12
            )
        # cartesian_mw: Eckart-projected Cartesian M^(-1/2) u_mw
        if masses is not None and _geom_cart_mode_to_mw_torch is not None and _geom_mw_mode_to_cart_torch is not None:
            v_mw = _geom_cart_mode_to_mw_torch(
                v, coords, masses, mask=mask, normalize=False, detach_frame=True, eps=1.0e-12
            )
            return _geom_mw_mode_to_cart_torch(
                v_mw, coords, masses, mask=mask, project_cart_tr=False, normalize=normalize, detach_frame=True, eps=1.0e-12
            )
    m_bool = mask.unsqueeze(-1)
    m_f = mask.to(torch.float64)
    m_atom = m_f.unsqueeze(-1)
    v64 = torch.where(m_bool, v.to(torch.float64), torch.zeros_like(v, dtype=torch.float64))
    x64 = torch.where(m_bool, coords.detach().to(torch.float64), torch.zeros_like(coords, dtype=torch.float64))

    if space in ("mass_weighted", "cartesian_mw") and masses is not None:
        w = masses.detach().to(torch.float64).clamp_min(1.0e-12) * m_f
    else:
        w = m_f
    sqrt_w = torch.sqrt(w).unsqueeze(-1)
    if space == "cartesian_mw":
        v64 = v64 * sqrt_w

    w_sum = w.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0e-12)
    com = (w.unsqueeze(-1) * x64).sum(dim=1, keepdim=True) / w_sum
    r = (x64 - com) * m_atom

    c_tr = (sqrt_w * v64).sum(dim=1, keepdim=True) / w_sum
    v64 = (v64 - sqrt_w * c_tr) * m_atom

    ang_mom = torch.linalg.cross(r, sqrt_w * v64, dim=-1).sum(dim=1)
    r_sq = (r * r).sum(dim=-1)
    eye3 = torch.eye(3, dtype=torch.float64, device=v.device).unsqueeze(0)
    inertia = (w * r_sq).sum(dim=1).view(-1, 1, 1) * eye3 - torch.einsum("bm,bmi,bmj->bij", w, r, r)
    inertia = 0.5 * (inertia + inertia.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(inertia)
    evals = evals.detach()
    evecs = evecs.detach()
    lam_max = evals[:, -1:].clamp_min(1.0)
    tol = 1.0e-8 * lam_max
    inv_evals = torch.where(evals > tol, 1.0 / evals.clamp_min(tol), torch.zeros_like(evals))
    inv_inertia = torch.einsum("bik,bk,bjk->bij", evecs, inv_evals, evecs)
    omega = torch.einsum("bij,bj->bi", inv_inertia, ang_mom)
    rot_disp = torch.linalg.cross(omega.unsqueeze(1).expand_as(r), r, dim=-1)
    v64 = (v64 - sqrt_w * rot_disp) * m_atom

    if space == "cartesian_mw":
        inv_sqrt_w = torch.where(m_atom > 0.5, 1.0 / sqrt_w.clamp_min(1.0e-12), torch.zeros_like(sqrt_w))
        v64 = v64 * inv_sqrt_w
    out = (v64 * m_atom).to(v.dtype)
    return normalize_tangent(out, mask) if normalize else out


def normalize_tangent(v: Tensor, mask: Tensor, *, eps: float = 1.0e-12) -> Tensor:
    """Normalize a masked ``(B, M, 3)`` tangent vector to unit Euclidean norm."""
    m = mask.unsqueeze(-1).to(v.dtype)
    vm = v * m
    norm = torch.sqrt((vm * vm).sum(dim=(1, 2), keepdim=True).clamp_min(0.0) + eps)
    return vm / norm


def convert_mode_space_torch(
    vec: Tensor,
    atomic_numbers: Tensor,
    mask: Tensor,
    *,
    src_space: str,
    dst_space: str,
    coords: Tensor | None = None,
    tr_project: bool = False,
) -> Tensor:
    """Convert unit tangent ``(B, M, 3)`` between mass-weighted and Cartesian representations."""
    if src_space not in VALID_MODE_SPACES or dst_space not in VALID_MODE_SPACES:
        raise ValueError(f"Unsupported mode conversion: {src_space!r} -> {dst_space!r}")
    masses = atomic_masses_au_tensor(atomic_numbers, mask=mask, dtype=torch.float64)
    if _HAS_GEOM_MODE_HELPERS and coords is not None and _geom_mw_mode_to_cart_torch is not None and _geom_cart_mode_to_mw_torch is not None:
        if src_space == "mass_weighted" and dst_space == "cartesian":
            return _geom_mw_mode_to_cart_torch(
                vec, coords, masses, mask=mask, project_cart_tr=tr_project, normalize=True, detach_frame=True, eps=1.0e-12
            ).to(vec.dtype)
        if src_space == "mass_weighted" and dst_space == "cartesian_mw":
            return _geom_mw_mode_to_cart_torch(
                vec, coords, masses, mask=mask, project_cart_tr=False, normalize=True, detach_frame=True, eps=1.0e-12
            ).to(vec.dtype)
        if src_space in ("cartesian", "cartesian_mw") and dst_space == "mass_weighted":
            return _geom_cart_mode_to_mw_torch(
                vec, coords, masses, mask=mask, normalize=True, detach_frame=True, eps=1.0e-12
            ).to(vec.dtype)
    m_atom = mask.unsqueeze(-1).to(torch.float64)
    sqrt_m = torch.sqrt(masses).unsqueeze(-1)
    inv_sqrt_m = torch.where(m_atom > 0.5, 1.0 / sqrt_m.clamp_min(1.0e-12), torch.zeros_like(sqrt_m))
    v = vec.to(torch.float64) * m_atom

    if src_space == "mass_weighted" and dst_space in ("cartesian", "cartesian_mw"):
        v = v * inv_sqrt_m
    elif src_space in ("cartesian", "cartesian_mw") and dst_space == "mass_weighted":
        v = v * sqrt_m

    if tr_project and coords is not None:
        v = project_tangent_tr(v, coords, mask, masses=masses, space=dst_space, normalize=False)
    return normalize_tangent(v, mask).to(vec.dtype)


def sign_invariant_mode_loss(
    u_pred: Tensor,
    u_target: Tensor,
    mask: Tensor,
    *,
    mode_mask: Tensor | None = None,
    sample_weight: Tensor | None = None,
    eps: float = 1.0e-12,
    reduction: str = "mean",
) -> Tensor:
    """Sign-invariant projective tangent loss ``L_mode = 1 - <u_hat, u_ts>^2`` in ``RP^(3N-7)``."""
    m_atom = mask.unsqueeze(-1)
    up_safe = torch.where(m_atom, u_pred, torch.zeros_like(u_pred))
    ut_safe = torch.where(m_atom, u_target, torch.zeros_like(u_target))
    if mode_mask is not None:
        mm = mode_mask.view(*mode_mask.shape, 1, 1)
        up_safe = torch.where(mm, up_safe, torch.zeros_like(up_safe))
        ut_safe = torch.where(mm, ut_safe, torch.zeros_like(ut_safe))
    if _HAS_GEOM_MODE_HELPERS and _geom_mode_alignment_loss_torch is not None:
        per_item = _geom_mode_alignment_loss_torch(
            up_safe, ut_safe, mask=mask, valid_mask=mode_mask, normalize=True, reduction="none", eps=eps
        )
    else:
        up = normalize_tangent(up_safe, mask, eps=eps)
        ut = normalize_tangent(ut_safe, mask, eps=eps)
        cos = (up * ut).sum(dim=(1, 2)).clamp(-1.0, 1.0)
        per_item = 1.0 - cos * cos
        if mode_mask is not None:
            per_item = torch.where(mode_mask, per_item, torch.zeros_like(per_item))
    if reduction == "none":
        return per_item
    weights = torch.ones_like(per_item)
    if mode_mask is not None:
        weights = weights * mode_mask.to(per_item.dtype)
    if sample_weight is not None:
        weights = weights * sample_weight.to(per_item.dtype)
    denom = weights.sum()
    if float(denom.detach().item()) <= 0.0:
        return per_item.sum() * 0.0
    if reduction == "sum":
        return (per_item * weights).sum()
    return (per_item * weights).sum() / denom


def _pair_geometry(
    x: Tensor, mask: Tensor, eps: float = 1.0e-8
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``dx[b,i,j] = x[b,i] - x[b,j]``, ``dist``, ``unit``, and ``pair_mask``."""
    n = x.shape[1]
    eye = torch.eye(n, dtype=torch.bool, device=x.device)[None]
    pair_mask = mask[:, :, None] & mask[:, None, :] & (~eye)
    diff = x[:, :, None, :] - x[:, None, :, :]
    dist = torch.sqrt((diff * diff).sum(dim=-1) + eps)
    inv_d = torch.where(pair_mask, 1.0 / dist, torch.zeros_like(dist))
    unit = diff * inv_d[..., None]
    dist = torch.where(pair_mask, dist, torch.zeros_like(dist))
    return diff, dist, unit, pair_mask


def collate_records(
    records: list[ReactionRecord],
    *,
    device: torch.device | str,
    mode: str = "single_ended",
    include_targets: bool = True,
    dtype: torch.dtype = torch.float32,
    mode_vecs: list[np.ndarray | None] | None = None,
    cond_delta_bs: list[np.ndarray | None] | None = None,
    sample_weights: list[float] | None = None,
) -> FlowBatch:
    """Collate variable-size :class:`ReactionRecord` items with strict firewall enforcement."""
    dev = torch.device(device)
    b_sz = len(records)
    m_max = max(r.n_atoms for r in records)
    z = torch.zeros((b_sz, m_max), dtype=torch.long, device=dev)
    mask = torch.zeros((b_sz, m_max), dtype=torch.bool, device=dev)
    r_pos = torch.zeros((b_sz, m_max, 3), dtype=dtype, device=dev)
    b_r = torch.zeros((b_sz, m_max, m_max), dtype=dtype, device=dev)
    spd = torch.full((b_sz, m_max, m_max), N_SPD_BINS - 1, dtype=torch.long, device=dev)
    harm = torch.zeros((b_sz, m_max, m_max), dtype=dtype, device=dev)
    r_elec = torch.zeros((b_sz, m_max, 4), dtype=dtype, device=dev)
    charge = torch.zeros(b_sz, dtype=dtype, device=dev)
    uhf = torch.zeros(b_sz, dtype=dtype, device=dev)

    want_p = mode == "double_ended"
    has_p = want_p and all(r.p_coords_ang is not None for r in records)
    p_pos = torch.zeros((b_sz, m_max, 3), dtype=dtype, device=dev) if has_p else None
    mid_pos = torch.zeros((b_sz, m_max, 3), dtype=dtype, device=dev) if has_p else None
    p_elec = torch.zeros((b_sz, m_max, 4), dtype=dtype, device=dev) if has_p else None

    has_ts = include_targets and all(r.ts_coords_ang is not None for r in records)
    has_bp = include_targets and all(r.b_p is not None for r in records)
    ts_pos = torch.zeros((b_sz, m_max, 3), dtype=dtype, device=dev) if has_ts else None
    b_p = torch.zeros((b_sz, m_max, m_max), dtype=dtype, device=dev) if has_bp else None

    if not include_targets and mode_vecs is not None:
        raise ValueError("Cannot pass target mode_vecs when include_targets=False (firewall violation).")
    resolved_modes: list[np.ndarray | None] = []
    if include_targets:
        if mode_vecs is not None:
            if len(mode_vecs) != b_sz:
                raise ValueError(f"mode_vecs length {len(mode_vecs)} != batch size {b_sz}")
            resolved_modes = list(mode_vecs)
        else:
            resolved_modes = [r.metadata.get("mode_vec") for r in records]
    has_any_mode = any(mv is not None for mv in resolved_modes)
    mode_vec_t = torch.zeros((b_sz, m_max, 3), dtype=dtype, device=dev) if has_any_mode else None
    mode_mask_t = torch.zeros(b_sz, dtype=torch.bool, device=dev) if has_any_mode else None

    has_cond_db = cond_delta_bs is not None and any(db is not None for db in cond_delta_bs)
    if cond_delta_bs is not None and len(cond_delta_bs) != b_sz:
        raise ValueError(f"cond_delta_bs length {len(cond_delta_bs)} != batch size {b_sz}")
    cond_db_t = torch.zeros((b_sz, m_max, m_max), dtype=dtype, device=dev) if has_cond_db else None
    if sample_weights is not None and len(sample_weights) != b_sz:
        raise ValueError(f"sample_weights length {len(sample_weights)} != batch size {b_sz}")
    sw_t = torch.as_tensor(sample_weights, dtype=dtype, device=dev) if sample_weights is not None else None

    for i, rec in enumerate(records):
        rec.ensure_reactant_metadata()
        n = rec.n_atoms
        z[i, :n] = torch.as_tensor(rec.atomic_numbers, dtype=torch.long, device=dev)
        mask[i, :n] = True
        r_pos[i, :n] = torch.as_tensor(rec.r_coords_ang, dtype=dtype, device=dev)
        assert rec.b_r is not None
        b_r[i, :n, :n] = torch.as_tensor(rec.b_r, dtype=dtype, device=dev)

        # Cache SPD & harmonic factor on record metadata to accelerate repeated SFT/RLVR epochs
        adj_r = rec.metadata.get("_adj_r")
        if adj_r is None:
            adj_r = covalent_adjacency(rec.atomic_numbers, rec.r_coords_ang)
            rec.metadata["_adj_r"] = adj_r
        spd_np = rec.metadata.get("_spd")
        if spd_np is None:
            spd_np = shortest_path_distances(adj_r, max_dist=MAX_SPD_DIST)
            rec.metadata["_spd"] = spd_np
        harm_np = rec.metadata.get("_harm")
        if harm_np is None:
            harm_np = harmonic_laplacian_factor(adj_r)
            rec.metadata["_harm"] = harm_np

        spd[i, :n, :n] = torch.as_tensor(spd_np, dtype=torch.long, device=dev)
        harm[i, :n, :n] = torch.as_tensor(harm_np, dtype=dtype, device=dev)

        if rec.r_elec_cond is not None:
            r_elec[i, :n] = torch.as_tensor(rec.r_elec_cond, dtype=dtype, device=dev)
        else:
            r_elec[i, :n, 3] = math.tanh(float(rec.charge) / 2.0)
        charge[i] = float(rec.charge)
        uhf[i] = float(rec.uhf)

        if has_p and p_pos is not None and mid_pos is not None and p_elec is not None:
            assert rec.p_coords_ang is not None
            p_pos[i, :n] = torch.as_tensor(rec.p_coords_ang, dtype=dtype, device=dev)
            mid_pos[i, :n] = torch.as_tensor(rec.midpoint_ang, dtype=dtype, device=dev)
            if rec.p_elec_cond is not None:
                p_elec[i, :n] = torch.as_tensor(rec.p_elec_cond, dtype=dtype, device=dev)
            else:
                p_elec[i, :n, 3] = math.tanh(float(rec.charge) / 2.0)
        if has_ts and ts_pos is not None and rec.ts_coords_ang is not None:
            ts_pos[i, :n] = torch.as_tensor(rec.ts_coords_ang, dtype=dtype, device=dev)
        if has_bp and b_p is not None and rec.b_p is not None:
            b_p[i, :n, :n] = torch.as_tensor(rec.b_p, dtype=dtype, device=dev)
        if has_any_mode and mode_vec_t is not None and mode_mask_t is not None:
            mv = resolved_modes[i]
            if mv is not None:
                mv_arr = np.asarray(mv, dtype=np.float64).reshape(n, 3)
                mv_norm = float(np.linalg.norm(mv_arr))
                if np.all(np.isfinite(mv_arr)) and mv_norm > 1.0e-12:
                    mode_vec_t[i, :n] = torch.as_tensor(mv_arr / mv_norm, dtype=dtype, device=dev)
                    mode_mask_t[i] = True
        if has_cond_db and cond_db_t is not None and cond_delta_bs is not None:
            db_c = cond_delta_bs[i]
            if db_c is not None:
                db_arr = np.asarray(db_c, dtype=np.float64).reshape(n, n)
                cond_db_t[i, :n, :n] = torch.as_tensor(db_arr, dtype=dtype, device=dev)

    return FlowBatch(
        atomic_numbers=z,
        mask=mask,
        r_pos=center_masked(r_pos, mask),
        b_r=b_r * active_pairs(mask).to(dtype),
        spd=spd,
        harm_factor=harm,
        r_elec=r_elec * mask.unsqueeze(-1).to(dtype),
        charge=charge,
        uhf=uhf,
        p_pos=center_masked(p_pos, mask) if p_pos is not None else None,
        mid_pos=center_masked(mid_pos, mask) if mid_pos is not None else None,
        p_elec=p_elec * mask.unsqueeze(-1).to(dtype) if p_elec is not None else None,
        ts_pos=center_masked(ts_pos, mask) if ts_pos is not None else None,
        b_p=b_p * active_pairs(mask).to(dtype) if b_p is not None else None,
        mode_vec=mode_vec_t * mask.unsqueeze(-1).to(dtype) if mode_vec_t is not None else None,
        mode_mask=mode_mask_t,
        cond_delta_b=cond_db_t * active_pairs(mask).to(dtype) if cond_db_t is not None else None,
        sample_weight=sw_t,
    )


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int = 32, r_max: float = 6.5) -> None:
        super().__init__()
        centers = torch.linspace(0.0, r_max, n_rbf)
        width = r_max / max(n_rbf - 1, 1)
        self.register_buffer("centers", centers)
        self.inv_w2 = float(1.0 / (width * width))

    def forward(self, dist: Tensor) -> Tensor:
        diff = dist.unsqueeze(-1) - self.centers.to(dist.dtype)
        return torch.exp(-(diff * diff) * self.inv_w2)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, n_freq: int = 16) -> None:
        super().__init__()
        freqs = torch.arange(1, n_freq + 1, dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: Tensor) -> Tensor:
        arg = t[:, None] * self.freqs[None, :].to(t.dtype)
        return self.mlp(torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1))


class SizeConsistentPairLayer(nn.Module):
    """Size-consistent O(3)-equivariant PaiNN scalar-vector + symmetric pair-update block."""

    def __init__(
        self,
        fs: int,
        fv: int,
        fe: int,
        *,
        n_dir_channels: int = 2,
        update_edges: bool = True,
    ) -> None:
        super().__init__()
        self.fs = fs
        self.fv = fv
        self.fe = fe
        self.n_dir_channels = n_dir_channels
        self.update_edges = update_edges

        self.norm = nn.LayerNorm(fs)
        self.time = nn.Linear(fs, fs)
        out_c = fs + (1 + n_dir_channels) * fv
        self.phi = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, out_c))
        self.filter = nn.Linear(fe, out_c)

        # Bias-free vector mixing preserves exact O(3) equivariance (rotations & reflections)
        self.U = nn.Linear(fv, fv, bias=False)
        self.V = nn.Linear(fv, fv, bias=False)
        self.update = nn.Sequential(nn.Linear(fs + fv, fs), nn.SiLU(), nn.Linear(fs, fv + 2 * fs))
        self.inner_to_s = nn.Linear(fv, fs)

        if update_edges:
            self.edge_norm = nn.LayerNorm(fe)
            self.edge_update = nn.Sequential(
                nn.Linear(fe + 2 * fs + fv, fe),
                nn.SiLU(),
                nn.Linear(fe, fe),
            )
        else:
            self.edge_norm = None
            self.edge_update = None

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        edge: Tensor,
        dir_units: list[Tensor],
        phi_cut: Tensor,
        pair_mask: Tensor,
        atom_mask: Tensor,
        t_emb: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        fs, fv = self.fs, self.fv
        h = self.norm(s) + self.time(t_emb)[:, None, :]
        w_env = (phi_cut * pair_mask.to(phi_cut.dtype))[..., None]
        w = self.filter(edge) * w_env
        x = self.phi(h)[:, None, :, :] * w

        # Size-consistent local effective coordination normalization
        deg_eff = (phi_cut * pair_mask.to(phi_cut.dtype)).sum(dim=2).clamp_min(1.0)
        inv_sqrt_deg = deg_eff.rsqrt()[..., None]
        inv_deg = (1.0 / deg_eff)[..., None]

        splits = [fs, fv] + [fv] * self.n_dir_channels
        chunks = torch.split(x, splits, dim=-1)
        ds, dvv = chunks[0], chunks[1]
        dir_weights = chunks[2:]

        s = s + ds.sum(dim=2) * inv_sqrt_deg
        dv = (v[:, None, :, :, :] * dvv[:, :, :, None, :]).sum(dim=2)
        for u_dir, w_dir in zip(dir_units, dir_weights, strict=True):
            dv = dv + (u_dir[..., None] * w_dir[:, :, :, None, :]).sum(dim=2)
        v = v + dv * inv_deg[..., None]

        # Parameter-free O(3)-invariant vector RMS stabilization
        s_hat = F.layer_norm(s, (fs,))
        v_hat = v * torch.rsqrt(v.square().sum(dim=2).mean(dim=-1) + UPDATE_VEC_EPS)[..., None, None]
        uv, vv = self.U(v_hat), self.V(v_hat)
        vv_norm = torch.sqrt(vv.square().sum(dim=2) + 1.0e-8)
        a = self.update(torch.cat([s_hat, vv_norm], dim=-1))
        a_vv, a_sv, a_ss = torch.split(a, [fv, fs, fs], dim=-1)
        s = s + a_ss + a_sv * self.inner_to_s((uv * vv).sum(dim=2))
        v = v + a_vv[:, :, None, :] * uv

        m = atom_mask.to(s.dtype)
        s = s * m[..., None]
        v = v * m[..., None, None]

        if self.update_edges and self.edge_norm is not None and self.edge_update is not None:
            s_e = F.layer_norm(s, (fs,))
            v_e = v * torch.rsqrt(v.square().sum(dim=2).mean(dim=-1) + UPDATE_VEC_EPS)[..., None, None]
            si = s_e[:, :, None, :]
            sj = s_e[:, None, :, :]
            vv_pair = (v_e[:, :, None, :, :] * v_e[:, None, :, :, :]).sum(dim=3)
            e_in = torch.cat([self.edge_norm(edge), si + sj, si * sj, vv_pair], dim=-1)
            de = self.edge_update(e_in) * w_env
            de = 0.5 * (de + de.transpose(1, 2))
            edge = (edge + de) * pair_mask[..., None].to(edge.dtype)
        return s, v, edge


class ConservedBEHead(nn.Module):
    """Symmetric pair + diagonal head strictly projected onto the zero-sum conserved BE subspace."""

    def __init__(self, fs: int, fv: int, fe: int) -> None:
        super().__init__()
        self.pair = nn.Sequential(
            nn.Linear(2 * fs + fe + fv, fs),
            nn.SiLU(),
            nn.Linear(fs, fs),
            nn.SiLU(),
            nn.Linear(fs, 1),
        )
        self.diag = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, 1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)
        nn.init.zeros_(self.diag[-1].weight)
        nn.init.zeros_(self.diag[-1].bias)

    def forward(
        self, s: Tensor, v: Tensor, edge: Tensor, pair_mask: Tensor, atom_mask: Tensor
    ) -> Tensor:
        si, sj = s[:, :, None, :], s[:, None, :, :]
        vv = (v[:, :, None, :, :] * v[:, None, :, :, :]).sum(dim=3)
        feat = torch.cat([si + sj, si * sj, edge, vv], dim=-1)
        off = self.pair(feat).squeeze(-1)
        off = 0.5 * (off + off.transpose(1, 2)) * pair_mask.to(s.dtype)
        diag = self.diag(s).squeeze(-1) * atom_mask.to(s.dtype)
        eye = torch.eye(s.shape[1], dtype=torch.bool, device=s.device)[None]
        raw = torch.where(eye, torch.diag_embed(diag), off)
        return project_conserved_be(raw, atom_mask)


class EquivariantDisplacementHead(nn.Module):
    """Zero-CoM O(3)-equivariant 3D coordinate update head."""

    def __init__(self, fs: int, fv: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, fv))
        self.proj = nn.Linear(fv, 1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, s: Tensor, v: Tensor, atom_mask: Tensor) -> Tensor:
        g = self.gate(s)[:, :, None, :]
        dx = self.proj(v * g).squeeze(-1)
        return center_masked(dx, atom_mask)


class EquivariantTangentHead(nn.Module):
    """O(3)-equivariant, TR-projected unit unstable tangent head in ``RP^(3N-7)``."""

    def __init__(
        self,
        fs: int,
        fv: int,
        *,
        init_std: float = 0.02,
        tr_project: bool = True,
        mode_space: str = CANONICAL_MODE_SPACE,
    ) -> None:
        super().__init__()
        if mode_space not in VALID_MODE_SPACES:
            raise ValueError(f"Unsupported mode_space: {mode_space!r}")
        self.gate = nn.Sequential(nn.Linear(fs, fs), nn.SiLU(), nn.Linear(fs, fv))
        self.proj = nn.Linear(fv, 1, bias=False)
        self.tr_project = bool(tr_project)
        self.mode_space = str(mode_space)
        # Small non-zero init avoids the zero-gradient saddle of L_mode = 1 - <u, u_ts>^2 at u = 0.
        nn.init.normal_(self.proj.weight, mean=0.0, std=max(float(init_std), 1.0e-4))

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        atom_mask: Tensor,
        *,
        coords_ref: Tensor | None = None,
        masses: Tensor | None = None,
        space: str | None = None,
    ) -> Tensor:
        g = self.gate(s)[:, :, None, :]
        raw = self.proj(v * g).squeeze(-1)
        eff_space = self.mode_space if space is None else space
        if self.tr_project and coords_ref is not None:
            proj = project_tangent_tr(raw, coords_ref, atom_mask, masses=masses, space=eff_space)
        elif eff_space in ("mass_weighted", "cartesian_mw") and masses is not None:
            m_f = atom_mask.to(raw.dtype)
            m_atom = m_f.unsqueeze(-1)
            w = masses.detach().to(raw.dtype).clamp_min(1.0e-12) * m_f
            sqrt_w = torch.sqrt(w).unsqueeze(-1)
            w_sum = w.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0e-12)
            rw = raw * sqrt_w if eff_space == "cartesian_mw" else raw
            c_tr = (sqrt_w * rw * m_atom).sum(dim=1, keepdim=True) / w_sum
            rw = (rw - sqrt_w * c_tr) * m_atom
            if eff_space == "cartesian_mw":
                inv_sw = torch.where(m_atom > 0.5, 1.0 / sqrt_w.clamp_min(1.0e-12), torch.zeros_like(sqrt_w))
                proj = rw * inv_sw
            else:
                proj = rw
        else:
            proj = center_masked(raw, atom_mask)
        return normalize_tangent(proj, atom_mask)


class ConservedEventPolicyHead(nn.Module):
    """Template-free, O(3)-invariant 2-phase autoregressive discrete BE-edit policy ``pi_phi(ΔB | R)``.

    Phase 0 emits up to ``max_breaks`` single-bond-order breaks (``ΔB_ij = ΔB_ji = -1``,
    ``ΔB_ii = ΔB_jj = +1``) ending at ``STOP``. Phase 1 emits up to ``max_forms`` single-bond-order
    forms (``ΔB_ij = ΔB_ji = +1``, ``ΔB_ii = ΔB_jj = -1``) ending at ``STOP``. Every sampled
    ``ΔB`` is exact symmetric, exact zero-row-sum (hence exact zero-total-sum), and keeps
    ``b_r + ΔB`` within ``0 <= off <= 3`` and ``0 <= diag <= 8``.
    """

    def __init__(
        self,
        fs: int,
        fv: int,
        fe: int,
        *,
        max_breaks: int = 4,
        max_forms: int = 4,
    ) -> None:
        super().__init__()
        self.max_breaks = int(max_breaks)
        self.max_forms = int(max_forms)
        self.pair_proj = nn.Sequential(
            nn.Linear(2 * fs + fe + fv, fe),
            nn.SiLU(),
            nn.Linear(fe, fe),
            nn.SiLU(),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(fe + 6, fe),
            nn.SiLU(),
            nn.Linear(fe, 1),
        )
        self.stop_base = nn.Sequential(nn.Linear(fs, fe), nn.SiLU())
        self.stop_head = nn.Sequential(
            nn.Linear(fe + 3, fe),
            nn.SiLU(),
            nn.Linear(fe, 1),
        )
        nn.init.zeros_(self.pair_head[-1].weight)
        nn.init.zeros_(self.pair_head[-1].bias)
        nn.init.zeros_(self.stop_head[-1].weight)
        nn.init.zeros_(self.stop_head[-1].bias)

    def _precompute_features(
        self, s: Tensor, v: Tensor, edge: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b_sz, m_max, _ = s.shape
        dtype = s.dtype
        device = s.device
        iu_i, iu_j = torch.triu_indices(m_max, m_max, offset=1, device=device)
        if iu_i.numel() > 0:
            si = s[:, iu_i, :]
            sj = s[:, iu_j, :]
            e_ij = edge[:, iu_i, iu_j, :]
            vv_ij = (v[:, iu_i, :, :] * v[:, iu_j, :, :]).sum(dim=2)
            pair_base = self.pair_proj(torch.cat([si + sj, si * sj, e_ij, vv_ij], dim=-1))
        else:
            pair_base = torch.empty((b_sz, 0, self.stop_base[0].out_features), device=device, dtype=dtype)
        m_f = mask.unsqueeze(-1).to(dtype)
        node_pool = (s * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        stop_base = self.stop_base(node_pool)
        return pair_base, stop_base, iu_i, iu_j

    def _step_log_probs(
        self,
        pair_base: Tensor,
        stop_base: Tensor,
        iu_i: Tensor,
        iu_j: Tensor,
        b_state: Tensor,
        b_r: Tensor,
        delta_b: Tensor,
        mask: Tensor,
        n_breaks: Tensor,
        n_forms: Tensor,
        phase: int,
        forbid_noop: bool,
    ) -> tuple[Tensor, Tensor]:
        b_sz = mask.shape[0]
        device = mask.device
        dtype = pair_base.dtype
        n_pairs = int(iu_i.numel())

        if n_pairs > 0:
            pair_active = mask[:, iu_i] & mask[:, iu_j]
            b_st_ij = b_state[:, iu_i, iu_j]
            b_r_ij = b_r[:, iu_i, iu_j]
            db_ij = delta_b[:, iu_i, iu_j]
            diag_i = b_state[:, iu_i, iu_i]
            diag_j = b_state[:, iu_j, iu_j]
            phase_feat = torch.full((b_sz, n_pairs), float(phase), device=device, dtype=dtype)
            dyn_pair = torch.stack(
                [
                    b_st_ij / 3.0,
                    b_r_ij / 3.0,
                    db_ij / 3.0,
                    (diag_i + diag_j) / 8.0,
                    (diag_i - diag_j).abs() / 8.0,
                    phase_feat,
                ],
                dim=-1,
            )
            pair_logits = self.pair_head(torch.cat([pair_base, dyn_pair], dim=-1)).squeeze(-1)
            if phase == 0:
                valid_pairs = (
                    pair_active
                    & (b_st_ij >= 0.999)
                    & (diag_i <= 7.001)
                    & (diag_j <= 7.001)
                )
            else:
                not_broken = db_ij >= -0.001
                valid_pairs = (
                    pair_active
                    & not_broken
                    & (b_st_ij <= 2.001)
                    & (diag_i >= 0.999)
                    & (diag_j >= 0.999)
                )
            n_valid_pairs = valid_pairs.sum(dim=1).to(dtype).clamp_min(1.0)
            has_any_pair = valid_pairs.any(dim=1)
        else:
            pair_logits = torch.empty((b_sz, 0), device=device, dtype=dtype)
            valid_pairs = torch.empty((b_sz, 0), device=device, dtype=torch.bool)
            n_valid_pairs = torch.ones(b_sz, device=device, dtype=dtype)
            has_any_pair = torch.zeros(b_sz, device=device, dtype=torch.bool)

        dyn_stop = torch.stack(
            [
                n_breaks.to(dtype) / float(max(self.max_breaks, 1)),
                n_forms.to(dtype) / float(max(self.max_forms, 1)),
                torch.full((b_sz,), float(phase), device=device, dtype=dtype),
            ],
            dim=-1,
        )
        # Size-consistent prior bias keeps initial P(STOP) ~ 0.5 independent of atom count N.
        stop_logit = self.stop_head(torch.cat([stop_base, dyn_stop], dim=-1)).squeeze(-1) + torch.log(
            n_valid_pairs
        )
        if phase == 1 and forbid_noop:
            valid_stop = ((n_breaks + n_forms) > 0) | (~has_any_pair)
        else:
            valid_stop = torch.ones(b_sz, device=device, dtype=torch.bool)

        logits = torch.cat([pair_logits, stop_logit.unsqueeze(-1)], dim=-1)
        valid = torch.cat([valid_pairs, valid_stop.unsqueeze(-1)], dim=-1)
        masked_logits = logits.masked_fill(~valid, float("-inf"))
        log_probs = F.log_softmax(masked_logits, dim=-1)
        return log_probs, valid

    @staticmethod
    def _apply_edit_(
        b_state: Tensor,
        delta_b: Tensor,
        iu_i: Tensor,
        iu_j: Tensor,
        action: Tensor,
        pick_mask: Tensor,
        sign: float,
    ) -> None:
        if not bool(pick_mask.any().item()):
            return
        with torch.no_grad():
            b_idx = torch.nonzero(pick_mask, as_tuple=False).squeeze(-1)
            p_idx = action[b_idx]
            ii = iu_i[p_idx]
            jj = iu_j[p_idx]
            b_state[b_idx, ii, jj] += sign
            b_state[b_idx, jj, ii] += sign
            b_state[b_idx, ii, ii] -= sign
            b_state[b_idx, jj, jj] -= sign
            delta_b[b_idx, ii, jj] += sign
            delta_b[b_idx, jj, ii] += sign
            delta_b[b_idx, ii, ii] -= sign
            delta_b[b_idx, jj, jj] -= sign

    @torch.no_grad()
    def sample(
        self,
        s: Tensor,
        v: Tensor,
        edge: Tensor,
        b_r: Tensor,
        mask: Tensor,
        *,
        forbid_noop: bool = True,
        generator: torch.Generator | None = None,
    ) -> EventPolicyRollout:
        b_sz = mask.shape[0]
        device = mask.device
        dtype = s.dtype
        pair_base, stop_base, iu_i, iu_j = self._precompute_features(s, v, edge, mask)
        stop_idx = int(iu_i.numel())
        total_steps = self.max_breaks + self.max_forms

        b_r_clean = torch.where(active_pairs(mask), b_r.detach().to(dtype), torch.zeros_like(b_r, dtype=dtype))
        b_state = b_r_clean.clone()
        delta_b = torch.zeros_like(b_state)
        n_breaks = torch.zeros(b_sz, dtype=torch.long, device=device)
        n_forms = torch.zeros(b_sz, dtype=torch.long, device=device)
        actions = torch.full((b_sz, total_steps), stop_idx, dtype=torch.long, device=device)
        total_lp = torch.zeros(b_sz, dtype=dtype, device=device)
        total_ent = torch.zeros(b_sz, dtype=dtype, device=device)

        step_offset = 0
        for phase, n_phase_steps, sign in ((0, self.max_breaks, -1.0), (1, self.max_forms, 1.0)):
            phase_active = torch.ones(b_sz, dtype=torch.bool, device=device)
            for _ in range(n_phase_steps):
                log_probs, valid = self._step_log_probs(
                    pair_base, stop_base, iu_i, iu_j, b_state, b_r_clean, delta_b,
                    mask, n_breaks, n_forms, phase, forbid_noop,
                )
                lp_safe = log_probs.masked_fill(~valid, 0.0)
                probs = torch.exp(lp_safe) * valid.to(dtype)
                step_ent = -(probs * lp_safe).sum(dim=-1)
                sampled = torch.multinomial(probs.clamp_min(0.0), num_samples=1, generator=generator).squeeze(-1)
                action = torch.where(phase_active, sampled, torch.full_like(sampled, stop_idx))
                actions[:, step_offset] = action

                act_lp = lp_safe.gather(1, action.unsqueeze(1)).squeeze(1)
                active_f = phase_active.to(dtype)
                total_lp = total_lp + act_lp * active_f
                total_ent = total_ent + step_ent * active_f

                pick_mask = phase_active & (action < stop_idx)
                stop_mask = phase_active & (action == stop_idx)
                self._apply_edit_(b_state, delta_b, iu_i, iu_j, action, pick_mask, sign)
                if phase == 0:
                    n_breaks = n_breaks + pick_mask.to(torch.long)
                else:
                    n_forms = n_forms + pick_mask.to(torch.long)
                phase_active = phase_active & (~stop_mask)
                step_offset += 1

        delta_b = delta_b * active_pairs(mask).to(dtype)
        return EventPolicyRollout(
            actions=actions,
            delta_b=delta_b,
            log_prob=total_lp,
            entropy=total_ent,
            forbid_noop=bool(forbid_noop),
            max_atoms=int(mask.shape[1]),
        )

    def evaluate(
        self,
        s: Tensor,
        v: Tensor,
        edge: Tensor,
        b_r: Tensor,
        mask: Tensor,
        actions: Tensor,
        *,
        forbid_noop: bool = True,
        max_atoms: int | None = None,
    ) -> dict[str, Any]:
        b_sz = mask.shape[0]
        if max_atoms is not None and int(mask.shape[1]) != int(max_atoms):
            raise ValueError(
                f"EventPolicyRollout max_atoms mismatch: rollout encoded M={max_atoms}, "
                f"batch has M={int(mask.shape[1])} (do not trim padding without re-indexing actions)."
            )
        device = mask.device
        dtype = s.dtype
        pair_base, stop_base, iu_i, iu_j = self._precompute_features(s, v, edge, mask)
        stop_idx = int(iu_i.numel())
        total_steps = self.max_breaks + self.max_forms
        if actions.shape != (b_sz, total_steps):
            raise ValueError(f"Expected actions shape {(b_sz, total_steps)}, got {tuple(actions.shape)}")

        b_r_clean = torch.where(active_pairs(mask), b_r.detach().to(dtype), torch.zeros_like(b_r, dtype=dtype))
        b_state = b_r_clean.clone()
        delta_b = torch.zeros_like(b_state)
        n_breaks = torch.zeros(b_sz, dtype=torch.long, device=device)
        n_forms = torch.zeros(b_sz, dtype=torch.long, device=device)
        total_lp = torch.zeros(b_sz, dtype=dtype, device=device)
        total_ent = torch.zeros(b_sz, dtype=dtype, device=device)
        step_log_probs: list[Tensor] = []
        step_valid: list[Tensor] = []
        step_active: list[Tensor] = []

        step_offset = 0
        for phase, n_phase_steps, sign in ((0, self.max_breaks, -1.0), (1, self.max_forms, 1.0)):
            phase_active = torch.ones(b_sz, dtype=torch.bool, device=device)
            for _ in range(n_phase_steps):
                log_probs, valid = self._step_log_probs(
                    pair_base, stop_base, iu_i, iu_j, b_state, b_r_clean, delta_b,
                    mask, n_breaks, n_forms, phase, forbid_noop,
                )
                action = actions[:, step_offset].to(device)
                act_valid = valid.gather(1, action.unsqueeze(1)).squeeze(1)
                if bool((phase_active & (~act_valid)).any().item()):
                    raise ValueError(
                        f"EventPolicyRollout contains an invalid action at step {step_offset} (phase={phase})."
                    )
                lp_safe = log_probs.masked_fill(~valid, 0.0)
                probs = torch.exp(lp_safe) * valid.to(dtype)
                step_ent = -(probs * lp_safe).sum(dim=-1)
                act_lp = lp_safe.gather(1, action.unsqueeze(1)).squeeze(1)
                active_f = phase_active.to(dtype)
                total_lp = total_lp + act_lp * active_f
                total_ent = total_ent + step_ent * active_f

                step_log_probs.append(log_probs)
                step_valid.append(valid)
                step_active.append(phase_active.clone())

                pick_mask = phase_active & (action < stop_idx)
                stop_mask = phase_active & (action == stop_idx)
                self._apply_edit_(b_state, delta_b, iu_i, iu_j, action, pick_mask, sign)
                if phase == 0:
                    n_breaks = n_breaks + pick_mask.to(torch.long)
                else:
                    n_forms = n_forms + pick_mask.to(torch.long)
                phase_active = phase_active & (~stop_mask)
                step_offset += 1

        return {
            "log_prob": total_lp,
            "entropy": total_ent,
            "step_log_probs": step_log_probs,
            "step_valid": step_valid,
            "step_active": step_active,
            "delta_b": delta_b * active_pairs(mask).to(dtype),
        }

    def _exact_phase_log_prob_single(
        self,
        pair_base_1: Tensor,
        stop_base_1: Tensor,
        iu_i: Tensor,
        iu_j: Tensor,
        b_init_1: Tensor,
        b_r_1: Tensor,
        db_init_1: Tensor,
        mask_1: Tensor,
        n_breaks_init: int,
        n_forms_init: int,
        counts: list[tuple[int, int]],
        phase: int,
        n_phase_steps: int,
        sign: float,
        forbid_noop: bool,
        *,
        exact_dp_max_states: int = 64,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        """Exact permutation-invariant marginal ``log P_phase(counts)`` via multiset DP (or Jensen bound)."""
        device = b_init_1.device
        dtype = b_init_1.dtype
        stop_idx = int(iu_i.numel())
        pairs = [p for p, _c in counts]
        tgt = tuple(c for _p, c in counts)
        m = len(pairs)
        k_tot = sum(tgt)

        # Compute deterministic post-phase state (independent of edit emission order).
        with torch.no_grad():
            b_end = b_init_1.clone()
            db_end = db_init_1.clone()
            for p_idx, cnt in counts:
                ii = int(iu_i[p_idx].item())
                jj = int(iu_j[p_idx].item())
                delta = sign * float(cnt)
                b_end[0, ii, jj] += delta
                b_end[0, jj, ii] += delta
                b_end[0, ii, ii] -= delta
                b_end[0, jj, jj] -= delta
                db_end[0, ii, jj] += delta
                db_end[0, jj, ii] += delta
                db_end[0, ii, ii] -= delta
                db_end[0, jj, jj] -= delta

        if n_phase_steps == 0:
            return torch.zeros((), device=device, dtype=dtype), b_end, db_end

        n_states = 1
        for c in tgt:
            n_states *= c + 1

        if n_states <= exact_dp_max_states:
            # Exact dynamic program summing P(trajectory) over all distinct permutations of the multiset.
            c0 = (0,) * m
            dp: dict[tuple[int, ...], Tensor] = {c0: torch.zeros((), device=device, dtype=dtype)}
            for step in range(k_tot):
                states = list(dp.keys())
                s_cnt = len(states)
                with torch.no_grad():
                    b_batch = b_init_1.expand(s_cnt, -1, -1).clone()
                    db_batch = db_init_1.expand(s_cnt, -1, -1).clone()
                    for s_i, st in enumerate(states):
                        for j, cnt in enumerate(st):
                            if cnt == 0:
                                continue
                            ii = int(iu_i[pairs[j]].item())
                            jj = int(iu_j[pairs[j]].item())
                            delta = sign * float(cnt)
                            b_batch[s_i, ii, jj] += delta
                            b_batch[s_i, jj, ii] += delta
                            b_batch[s_i, ii, ii] -= delta
                            b_batch[s_i, jj, jj] -= delta
                            db_batch[s_i, ii, jj] += delta
                            db_batch[s_i, jj, ii] += delta
                            db_batch[s_i, ii, ii] -= delta
                            db_batch[s_i, jj, jj] -= delta
                    nb_t = torch.full(
                        (s_cnt,), n_breaks_init + (step if phase == 0 else 0), dtype=torch.long, device=device
                    )
                    nf_t = torch.full(
                        (s_cnt,), n_forms_init + (step if phase == 1 else 0), dtype=torch.long, device=device
                    )
                lp_mat, val_mat = self._step_log_probs(
                    pair_base_1.expand(s_cnt, -1, -1),
                    stop_base_1.expand(s_cnt, -1),
                    iu_i,
                    iu_j,
                    b_batch,
                    b_r_1.expand(s_cnt, -1, -1),
                    db_batch,
                    mask_1.expand(s_cnt, -1),
                    nb_t,
                    nf_t,
                    phase,
                    forbid_noop,
                )
                val_cpu = val_mat.detach().cpu().tolist()
                next_terms: dict[tuple[int, ...], list[Tensor]] = {}
                for s_i, st in enumerate(states):
                    cur_lp = dp[st]
                    for j in range(m):
                        if st[j] >= tgt[j]:
                            continue
                        p_idx = pairs[j]
                        if not val_cpu[s_i][p_idx]:
                            continue
                        st_next = st[:j] + (st[j] + 1,) + st[j + 1 :]
                        next_terms.setdefault(st_next, []).append(cur_lp + lp_mat[s_i, p_idx])
                if not next_terms:
                    return None, b_end, db_end
                dp = {
                    st_n: (terms[0] if len(terms) == 1 else torch.logsumexp(torch.stack(terms, dim=0), dim=0))
                    for st_n, terms in next_terms.items()
                }
            log_p = dp.get(tgt)
            if log_p is None:
                return None, b_end, db_end
        else:
            # Valid Jensen lower bound on log P(multiset): E_pi[log P(pi)] + log(n_distinct_perms).
            seq: list[int] = []
            for p_idx, cnt in counts:
                seq.extend([p_idx] * cnt)
            perm = torch.randperm(
                k_tot,
                generator=generator,
                device=generator.device if generator is not None else None,
            ).tolist()
            ordered = [seq[i] for i in perm]
            b_cur = b_init_1.clone()
            db_cur = db_init_1.clone()
            log_p = torch.zeros((), device=device, dtype=dtype)
            for step, p_idx in enumerate(ordered):
                nb_t = torch.tensor(
                    [n_breaks_init + (step if phase == 0 else 0)], dtype=torch.long, device=device
                )
                nf_t = torch.tensor(
                    [n_forms_init + (step if phase == 1 else 0)], dtype=torch.long, device=device
                )
                lp_mat, val_mat = self._step_log_probs(
                    pair_base_1, stop_base_1, iu_i, iu_j, b_cur, b_r_1, db_cur, mask_1, nb_t, nf_t, phase, forbid_noop
                )
                if not bool(val_mat[0, p_idx].item()):
                    return None, b_end, db_end
                log_p = log_p + lp_mat[0, p_idx]
                act_t = torch.tensor([p_idx], dtype=torch.long, device=device)
                self._apply_edit_(b_cur, db_cur, iu_i, iu_j, act_t, torch.ones(1, dtype=torch.bool, device=device), sign)
            log_m = math.lgamma(k_tot + 1) - sum(math.lgamma(c + 1) for c in tgt)
            log_p = log_p + float(log_m)

        if k_tot < n_phase_steps:
            nb_end = torch.tensor(
                [n_breaks_init + (k_tot if phase == 0 else 0)], dtype=torch.long, device=device
            )
            nf_end = torch.tensor(
                [n_forms_init + (k_tot if phase == 1 else 0)], dtype=torch.long, device=device
            )
            lp_stop, val_stop = self._step_log_probs(
                pair_base_1, stop_base_1, iu_i, iu_j, b_end, b_r_1, db_end, mask_1, nb_end, nf_end, phase, forbid_noop
            )
            if not bool(val_stop[0, stop_idx].item()):
                return None, b_end, db_end
            log_p = log_p + lp_stop[0, stop_idx]
        return log_p, b_end, db_end

    def nll_loss(
        self,
        s: Tensor,
        v: Tensor,
        edge: Tensor,
        b_r: Tensor,
        mask: Tensor,
        target_delta_b: Tensor,
        *,
        sample_weight: Tensor | None = None,
        forbid_noop: bool = True,
        skip_exceeding_max_edits: bool = True,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Exact permutation-invariant marginal NLL ``-log pi_phi(ΔB | R)`` over valid edit orders.

        Uses exact multiset dynamic programming whenever ``prod(c_j + 1) <= 64`` (always exact for
        default ``max_breaks = max_forms = 4``, where ``prod <= 16``), and a valid Jensen upper
        bound for larger edit counts. Targets exceeding ``max_breaks``/``max_forms`` are excluded
        rather than truncated in atom-index order (or raise ``ValueError`` if
        ``skip_exceeding_max_edits=False``). When ``target_delta_b == 0`` for a sample,
        ``forbid_noop`` relaxes to ``False`` for that sample so ``STOP`` remains finite.
        """
        b_sz = mask.shape[0]
        device = mask.device
        dtype = s.dtype
        pair_base, stop_base, iu_i, iu_j = self._precompute_features(s, v, edge, mask)
        stop_idx = int(iu_i.numel())
        b_r_clean = torch.where(active_pairs(mask), b_r.detach().to(dtype), torch.zeros_like(b_r, dtype=dtype))

        valid_losses: list[Tensor] = []
        valid_weights: list[Tensor] = []
        if stop_idx > 0:
            db_clean = torch.where(
                active_pairs(mask), target_delta_b.detach().to(dtype), torch.zeros_like(b_r_clean)
            )
            db_sym = 0.5 * (db_clean + db_clean.transpose(1, 2))
            db_up = torch.round(db_sym[:, iu_i, iu_j]).to(torch.long).detach().cpu().tolist()
            m_up = (mask[:, iu_i] & mask[:, iu_j]).detach().cpu().tolist()
        else:
            db_up = [[] for _ in range(b_sz)]
            m_up = [[] for _ in range(b_sz)]

        for b in range(b_sz):
            b_counts: list[tuple[int, int]] = []
            f_counts: list[tuple[int, int]] = []
            for p_idx, (val, ok) in enumerate(zip(db_up[b], m_up[b], strict=True)):
                if (not ok) or val == 0:
                    continue
                if val < 0:
                    b_counts.append((p_idx, int(-val)))
                else:
                    f_counts.append((p_idx, int(val)))
            k_b = sum(c for _p, c in b_counts)
            k_f = sum(c for _p, c in f_counts)
            if k_b > self.max_breaks or k_f > self.max_forms:
                if not skip_exceeding_max_edits:
                    raise ValueError(
                        f"Target ΔB at batch index {b} has ({k_b} breaks, {k_f} forms), "
                        f"exceeding max ({self.max_breaks}, {self.max_forms})."
                    )
                continue

            forbid_b = bool(forbid_noop) and (k_b + k_f > 0)
            b_r_1 = b_r_clean[b : b + 1]
            db_0_1 = torch.zeros_like(b_r_1)
            mask_1 = mask[b : b + 1]
            pb_1 = pair_base[b : b + 1]
            sb_1 = stop_base[b : b + 1]

            lp_brk, b_mid, db_mid = self._exact_phase_log_prob_single(
                pb_1, sb_1, iu_i, iu_j, b_r_1, b_r_1, db_0_1, mask_1,
                0, 0, b_counts, phase=0, n_phase_steps=self.max_breaks, sign=-1.0,
                forbid_noop=forbid_b, generator=generator,
            )
            if lp_brk is None:
                continue
            lp_frm, _b_end, _db_end = self._exact_phase_log_prob_single(
                pb_1, sb_1, iu_i, iu_j, b_mid, b_r_1, db_mid, mask_1,
                k_b, 0, f_counts, phase=1, n_phase_steps=self.max_forms, sign=1.0,
                forbid_noop=forbid_b, generator=generator,
            )
            if lp_frm is None:
                continue
            valid_losses.append(-(lp_brk + lp_frm))
            if sample_weight is not None:
                valid_weights.append(sample_weight[b].to(dtype))

        if not valid_losses:
            return (pair_base.sum() + stop_base.sum()) * 0.0
        losses = torch.stack(valid_losses, dim=0)
        if sample_weight is not None:
            w = torch.stack(valid_weights, dim=0)
            return (losses * w).sum() / w.sum().clamp_min(1.0e-12)
        return losses.mean()


class ConservedSaddleFlow(nn.Module):
    """Unified size-consistent conserved event-geometry clean-target flow & Flow-GRPO policy."""

    def __init__(self, config: ConservedSaddleConfig | None = None) -> None:
        super().__init__()
        self.config = config or ConservedSaddleConfig()
        cfg = self.config
        if cfg.mode not in {"single_ended", "double_ended"}:
            raise ValueError(f"Unsupported mode: {cfg.mode!r}")
        if cfg.mode == "double_ended" and not cfg.condition_on_x_r:
            raise ValueError("double_ended mode requires condition_on_x_r=True")
        if cfg.mode_space not in VALID_MODE_SPACES:
            raise ValueError(f"Unsupported mode_space: {cfg.mode_space!r}")

        self.z_emb = nn.Embedding(cfg.max_z, cfg.hidden_dim)
        self.t_emb = SinusoidalTimeEmbedding(cfg.hidden_dim)
        self.global_state_mlp = nn.Sequential(
            nn.Linear(2, cfg.hidden_dim), nn.SiLU(), nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        )
        elec_in = cfg.elec_dim * 2 if cfg.mode == "double_ended" else cfg.elec_dim
        self.elec_proj = nn.Sequential(
            nn.Linear(elec_in, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.node_be = nn.Linear(3, cfg.hidden_dim) if cfg.predict_event else None
        self.in_norm = nn.LayerNorm(cfg.hidden_dim)

        self.rbf_cur = GaussianRBF(cfg.n_rbf, r_max=cfg.r_cut)
        self.rbf_end = GaussianRBF(cfg.n_rbf_endpoint, r_max=cfg.r_cut)
        self.spd_emb = nn.Embedding(N_SPD_BINS, cfg.edge_dim) if cfg.use_spd_features else None

        edge_in = cfg.n_rbf
        n_dirs = 1
        if cfg.condition_on_x_r:
            edge_in += cfg.n_rbf_endpoint + 1
            n_dirs += 1
        if cfg.mode == "double_ended":
            edge_in += cfg.n_rbf_endpoint + 2
            n_dirs += 1
        if cfg.predict_event:
            edge_in += 4
        if cfg.use_spd_features:
            edge_in += cfg.edge_dim

        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, cfg.edge_dim),
            nn.SiLU(),
            nn.Linear(cfg.edge_dim, cfg.edge_dim),
        )
        n_vec_init = 0
        if cfg.condition_on_x_r:
            n_vec_init += 1
        if cfg.mode == "double_ended":
            n_vec_init += 1
        self.vec_init = nn.Linear(n_vec_init, cfg.vec_dim, bias=False) if n_vec_init > 0 else None

        self.layers = nn.ModuleList(
            [
                SizeConsistentPairLayer(
                    cfg.hidden_dim,
                    cfg.vec_dim,
                    cfg.edge_dim,
                    n_dir_channels=n_dirs,
                    update_edges=cfg.use_pair_updates,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.geom_head = EquivariantDisplacementHead(cfg.hidden_dim, cfg.vec_dim)
        self.be_head = (
            ConservedBEHead(cfg.hidden_dim, cfg.vec_dim, cfg.edge_dim)
            if cfg.predict_event
            else None
        )
        self.mode_head = (
            EquivariantTangentHead(
                cfg.hidden_dim,
                cfg.vec_dim,
                init_std=cfg.mode_init_std,
                tr_project=cfg.mode_tr_project,
                mode_space=cfg.mode_space,
            )
            if cfg.predict_mode
            else None
        )
        if cfg.factorized_event:
            self.event_policy_head: ConservedEventPolicyHead | None = ConservedEventPolicyHead(
                cfg.hidden_dim,
                cfg.vec_dim,
                cfg.edge_dim,
                max_breaks=cfg.event_max_breaks,
                max_forms=cfg.event_max_forms,
            )
            # Zero-init residual ΔB conditioning keeps pretrained se3d_seed0.pt backbone unchanged at init.
            self.cond_db_edge: nn.Sequential | None = nn.Sequential(
                nn.Linear(2, cfg.edge_dim),
                nn.SiLU(),
                nn.Linear(cfg.edge_dim, cfg.edge_dim),
            )
            self.cond_db_node: nn.Sequential | None = nn.Sequential(
                nn.Linear(2, cfg.hidden_dim),
                nn.SiLU(),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            )
            nn.init.zeros_(self.cond_db_edge[-1].weight)
            nn.init.zeros_(self.cond_db_edge[-1].bias)
            nn.init.zeros_(self.cond_db_node[-1].weight)
            nn.init.zeros_(self.cond_db_node[-1].bias)
        else:
            self.event_policy_head = None
            self.cond_db_edge = None
            self.cond_db_node = None

    def event_policy_parameters(self) -> list[nn.Parameter]:
        """Parameters owned by the event policy ``pi_phi(ΔB | R)``."""
        if self.event_policy_head is None:
            return []
        params = list(self.event_policy_head.parameters())
        if not self.config.event_policy_detach_backbone:
            excluded = {
                id(p)
                for mod in (self.geom_head, self.be_head, self.mode_head, self.cond_db_edge, self.cond_db_node)
                if mod is not None
                for p in mod.parameters()
            }
            for p in self.parameters():
                if id(p) not in excluded and id(p) not in {id(q) for q in params}:
                    params.append(p)
        return params

    def geometry_parameters(self) -> list[nn.Parameter]:
        """Parameters owned by the geometry/tangent flow ``p_theta(X‡, [v-] | R, ΔB)``."""
        ev_ids = {id(p) for p in self.event_policy_head.parameters()} if self.event_policy_head is not None else set()
        return [p for p in self.parameters() if id(p) not in ev_ids]

    def _assert_inference_firewall(self, batch: FlowBatch) -> None:
        if self.config.mode == "single_ended":
            if (
                batch.p_pos is not None
                or batch.ts_pos is not None
                or batch.b_p is not None
                or batch.p_elec is not None
                or batch.mode_vec is not None
            ):
                raise ValueError(
                    "Single-ended inference/RLVR firewall violation: product/TS/mode target fields must be None."
                )
            if (not self.config.factorized_event) and batch.cond_delta_b is not None:
                raise ValueError(
                    "Non-factorized single-ended firewall violation: cond_delta_b is only allowed when factorized_event=True."
                )
        else:
            if batch.ts_pos is not None or batch.mode_vec is not None:
                raise ValueError(
                    "Double-ended inference/RLVR firewall violation: ts_pos/mode_vec must be None."
                )

    def _encode_backbone(
        self,
        x_cur: Tensor,
        b_cur: Tensor,
        t: Tensor,
        batch: FlowBatch,
        *,
        cond_delta_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        cfg = self.config
        mask = batch.mask
        b_sz, m_max = mask.shape
        dtype = x_cur.dtype
        device = x_cur.device

        x_in = center_masked(x_cur, mask)
        _, d_cur, u_cur, pair_mask = _pair_geometry(x_in, mask)
        eye = torch.eye(m_max, dtype=torch.bool, device=device)[None]
        off = (~eye).to(dtype)

        dir_units: list[Tensor] = [u_cur]
        edge_parts: list[Tensor] = [self.rbf_cur(d_cur)]
        d_min = d_cur
        d_r: Tensor | None = None

        if cfg.condition_on_x_r:
            _, d_r, u_r, _ = _pair_geometry(batch.r_pos, mask)
            dir_units.append(u_r)
            edge_parts.extend([self.rbf_end(d_r), (d_cur - d_r)[..., None]])
            d_min = torch.minimum(d_min, d_r)

        if cfg.mode == "double_ended":
            if batch.p_pos is None or d_r is None:
                raise ValueError("double_ended mode requires batch.p_pos and condition_on_x_r=True")
            _, d_p, u_p, _ = _pair_geometry(batch.p_pos, mask)
            dir_units.append(u_p)
            d_mid = 0.5 * (d_r + d_p)
            edge_parts.extend([self.rbf_end(d_p), (d_p - d_r)[..., None], (d_cur - d_mid)[..., None]])
            d_min = torch.minimum(d_min, d_p)

        in_cut = pair_mask & (d_min < cfg.r_cut)
        phi_cut = 0.5 * (1.0 + torch.cos(math.pi * (d_min / cfg.r_cut).clamp(0.0, 1.0))) * in_cut.to(dtype)

        if cfg.predict_event:
            db_cur = b_cur - batch.b_r
            edge_parts.extend(
                [
                    (b_cur * off)[..., None] / 3.0,
                    (batch.b_r * off)[..., None] / 3.0,
                    (db_cur * off)[..., None] / 3.0,
                    ((batch.b_r > 0.5) & (~eye)).to(dtype)[..., None],
                ]
            )

        if cfg.use_spd_features and self.spd_emb is not None:
            edge_parts.append(self.spd_emb(batch.spd.clamp(0, N_SPD_BINS - 1)))

        edge = self.edge_mlp(torch.cat(edge_parts, dim=-1)) * pair_mask[..., None].to(dtype)
        eff_cond_db = cond_delta_b if cond_delta_b is not None else batch.cond_delta_b
        db_sym_cond: Tensor | None = None
        if cfg.factorized_event and eff_cond_db is not None:
            ap_mask = active_pairs(mask)
            db_clean = torch.where(ap_mask, eff_cond_db.to(dtype), torch.zeros_like(batch.b_r, dtype=dtype))
            db_sym_cond = 0.5 * (db_clean + db_clean.transpose(1, 2))
            if self.cond_db_edge is not None:
                pm_f = pair_mask.to(dtype)
                db_off = db_sym_cond * pm_f
                db_edge_feat = torch.stack(
                    [db_off / 3.0, (db_off.abs() > 0.25).to(dtype) * torch.sign(db_off)], dim=-1
                )
                edge = edge + self.cond_db_edge(db_edge_feat) * pm_f[..., None]
        edge = 0.5 * (edge + edge.transpose(1, 2))

        t_emb = self.t_emb(t)
        g_emb = self.global_state_mlp(
            torch.stack([batch.charge / 2.0, batch.uhf / 2.0], dim=-1)
        )
        if cfg.mode == "double_ended":
            pe = batch.p_elec if batch.p_elec is not None else batch.r_elec
            elec_feat = torch.cat([batch.r_elec, pe - batch.r_elec], dim=-1)
        else:
            elec_feat = batch.r_elec

        s = (
            self.z_emb(batch.atomic_numbers.clamp(0, cfg.max_z - 1))
            + t_emb[:, None, :]
            + g_emb[:, None, :]
            + self.elec_proj(elec_feat)
        )
        if cfg.predict_event and self.node_be is not None:
            diag_cur = torch.diagonal(b_cur, dim1=1, dim2=2) / 6.0
            diag_r = torch.diagonal(batch.b_r, dim1=1, dim2=2) / 6.0
            deg_r = (batch.b_r * off).sum(dim=-1) / 4.0
            s = s + self.node_be(torch.stack([diag_cur, diag_r, deg_r], dim=-1))
        s = self.in_norm(s) * mask[..., None].to(dtype)
        if cfg.factorized_event and db_sym_cond is not None and self.cond_db_node is not None:
            db_diag = torch.diagonal(db_sym_cond, dim1=1, dim2=2) * mask.to(dtype) / 4.0
            db_abs_deg = (db_sym_cond * pair_mask.to(dtype)).abs().sum(dim=-1) / 4.0
            db_node_feat = torch.stack([db_diag, db_abs_deg], dim=-1)
            s = (s + self.cond_db_node(db_node_feat)) * mask[..., None].to(dtype)

        if self.vec_init is not None:
            vec_inputs: list[Tensor] = []
            if cfg.condition_on_x_r:
                anchor = batch.anchor(cfg.mode, cfg.prior_type)
                vec_inputs.append((x_in - anchor)[..., None])
            if cfg.mode == "double_ended" and batch.p_pos is not None:
                vec_inputs.append(center_masked(batch.p_pos - batch.r_pos, mask)[..., None])
            v = self.vec_init(torch.cat(vec_inputs, dim=-1)) * mask[:, :, None, None].to(dtype)
        else:
            v = torch.zeros((b_sz, m_max, 3, cfg.vec_dim), device=device, dtype=dtype)

        for layer in self.layers:
            s, v, edge = layer(s, v, edge, dir_units, phi_cut, pair_mask, mask, t_emb)
        return s, v, edge, x_in, pair_mask

    def forward_with_mode(
        self,
        x_cur: Tensor,
        b_cur: Tensor,
        t: Tensor,
        batch: FlowBatch,
        *,
        cond_delta_b: Tensor | None = None,
        mode_ref_coords: Tensor | None = None,
        compute_mode: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Predict ``(x1_pred, b1_pred, u_hat)`` with O(3) equivariance, BE conservation, and ``[v-]``."""
        mask = batch.mask
        dtype = x_cur.dtype
        s, v, edge, x_in, pair_mask = self._encode_backbone(
            x_cur, b_cur, t, batch, cond_delta_b=cond_delta_b
        )
        dx = self.geom_head(s, v, mask)
        x1_pred = center_masked(x_in + dx, mask)
        if self.be_head is not None:
            db_pred = self.be_head(s, v, edge, pair_mask, mask)
            b1_pred = (batch.b_r + db_pred) * active_pairs(mask).to(dtype)
        else:
            b1_pred = batch.b_r * active_pairs(mask).to(dtype)
        if compute_mode and self.mode_head is not None:
            ref_x = mode_ref_coords if mode_ref_coords is not None else x1_pred
            masses = (
                atomic_masses_au_tensor(batch.atomic_numbers, mask=mask, dtype=torch.float64)
                if self.config.mode_space in ("mass_weighted", "cartesian_mw")
                else None
            )
            u_hat: Tensor | None = self.mode_head(
                s, v, mask, coords_ref=ref_x, masses=masses, space=self.config.mode_space
            )
        else:
            u_hat = None
        return x1_pred, b1_pred, u_hat

    def forward(
        self,
        x_cur: Tensor,
        b_cur: Tensor,
        t: Tensor,
        batch: FlowBatch,
    ) -> tuple[Tensor, Tensor]:
        """Predict clean targets ``(x1_pred, b1_pred)`` with strict O(3) equivariance & BE conservation."""
        x1_pred, b1_pred, _u_hat = self.forward_with_mode(
            x_cur, b_cur, t, batch, compute_mode=False
        )
        return x1_pred, b1_pred

    @torch.no_grad()
    def predict_mode(
        self,
        batch: FlowBatch,
        *,
        x_coords: Tensor | None = None,
        b_cur: Tensor | None = None,
        t_val: float = 1.0,
        cond_delta_b: Tensor | None = None,
        out_space: str | None = None,
    ) -> Tensor:
        """Predict canonical unit unstable tangent ``[v-]`` at a fixed geometry ``x_coords``."""
        if self.mode_head is None:
            raise RuntimeError("predict_mode requires ConservedSaddleConfig(predict_mode=True).")
        self._assert_inference_firewall(batch)
        x_in = center_masked(batch.r_pos if x_coords is None else x_coords, batch.mask)
        b_in = (batch.b_r if b_cur is None else b_cur) * active_pairs(batch.mask).to(x_in.dtype)
        t_vec = torch.full((batch.batch_size,), float(t_val), device=x_in.device, dtype=x_in.dtype)
        _x1, _b1, u_hat = self.forward_with_mode(
            x_in, b_in, t_vec, batch, cond_delta_b=cond_delta_b, mode_ref_coords=x_in
        )
        assert u_hat is not None
        if out_space is not None and out_space != self.config.mode_space:
            u_hat = convert_mode_space_torch(
                u_hat,
                batch.atomic_numbers,
                batch.mask,
                src_space=self.config.mode_space,
                dst_space=out_space,
                coords=x_in,
                tr_project=True,
            )
        return u_hat

    def _encode_reactant_for_event(self, batch: FlowBatch) -> tuple[Tensor, Tensor, Tensor]:
        """Encode strictly reactant-only ``R`` (no ``ts_pos``, ``b_p``, or ``cond_delta_b``) for ``pi_phi``."""
        t0 = torch.zeros(batch.batch_size, device=batch.r_pos.device, dtype=batch.r_pos.dtype)
        b_clean = FlowBatch(
            atomic_numbers=batch.atomic_numbers,
            mask=batch.mask,
            r_pos=batch.r_pos,
            b_r=batch.b_r,
            spd=batch.spd,
            harm_factor=batch.harm_factor,
            r_elec=batch.r_elec,
            charge=batch.charge,
            uhf=batch.uhf,
        )
        if self.config.event_policy_detach_backbone:
            with torch.no_grad():
                s, v, edge, _xin, _pm = self._encode_backbone(
                    b_clean.r_pos, b_clean.b_r, t0, b_clean, cond_delta_b=None
                )
            return s.detach(), v.detach(), edge.detach()
        s, v, edge, _xin, _pm = self._encode_backbone(
            b_clean.r_pos, b_clean.b_r, t0, b_clean, cond_delta_b=None
        )
        return s, v, edge

    @torch.no_grad()
    def sample_event_policy(
        self,
        batch: FlowBatch,
        *,
        forbid_noop: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> EventPolicyRollout:
        """Sample valid BE-conserving ``ΔB ~ pi_phi(ΔB | R)`` with exact log-prob and entropy."""
        if self.event_policy_head is None:
            raise RuntimeError("sample_event_policy requires ConservedSaddleConfig(factorized_event=True).")
        self._assert_inference_firewall(batch)
        s, v, edge = self._encode_reactant_for_event(batch)
        eff_forbid = self.config.event_forbid_noop if forbid_noop is None else bool(forbid_noop)
        return self.event_policy_head.sample(
            s, v, edge, batch.b_r, batch.mask, forbid_noop=eff_forbid, generator=generator
        )

    def evaluate_event_policy(
        self,
        rollout: EventPolicyRollout,
        batch: FlowBatch,
    ) -> dict[str, Any]:
        """Re-evaluate exact differentiable ``log pi_phi(ΔB | R)`` and step distributions for GRPO."""
        if self.event_policy_head is None:
            raise RuntimeError("evaluate_event_policy requires ConservedSaddleConfig(factorized_event=True).")
        self._assert_inference_firewall(batch)
        s, v, edge = self._encode_reactant_for_event(batch)
        return self.event_policy_head.evaluate(
            s,
            v,
            edge,
            batch.b_r,
            batch.mask,
            rollout.actions,
            forbid_noop=rollout.forbid_noop,
            max_atoms=rollout.max_atoms,
        )

    @staticmethod
    def event_policy_kl(eval_new: dict[str, Any], eval_ref: dict[str, Any]) -> Tensor:
        """Exact per-sample analytic categorical KL ``KL(pi_phi || pi_ref)`` summed over active steps."""
        lp_new_list: list[Tensor] = eval_new["step_log_probs"]
        lp_ref_list: list[Tensor] = eval_ref["step_log_probs"]
        valid_list: list[Tensor] = eval_new["step_valid"]
        active_list: list[Tensor] = eval_new["step_active"]
        if not lp_new_list:
            return torch.zeros_like(eval_new["log_prob"])
        kl = torch.zeros_like(eval_new["log_prob"])
        for lp_new, lp_ref, valid, active in zip(lp_new_list, lp_ref_list, valid_list, active_list, strict=True):
            lp_n = lp_new.masked_fill(~valid, 0.0)
            lp_r = lp_ref.detach().to(lp_new.dtype).masked_fill(~valid, 0.0)
            p_n = torch.exp(lp_n) * valid.to(lp_new.dtype)
            kl_t = (p_n * (lp_n - lp_r)).sum(dim=-1)
            kl = kl + kl_t * active.to(lp_new.dtype)
        return kl

    def event_nll_loss(
        self,
        batch: FlowBatch,
        *,
        target_delta_b: Tensor | None = None,
        forbid_noop: bool | None = None,
        skip_exceeding_max_edits: bool = True,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Pure supervised exact-marginal NLL ``-log pi_phi(ΔB | R)`` for ``F0`` (no policy gradient)."""
        if self.event_policy_head is None:
            raise RuntimeError("event_nll_loss requires ConservedSaddleConfig(factorized_event=True).")
        if target_delta_b is None:
            if batch.b_p is None:
                raise ValueError("event_nll_loss requires target_delta_b or batch.b_p")
            target_delta_b = batch.b_p - batch.b_r
        s, v, edge = self._encode_reactant_for_event(batch)
        eff_forbid = self.config.event_forbid_noop if forbid_noop is None else bool(forbid_noop)
        return self.event_policy_head.nll_loss(
            s,
            v,
            edge,
            batch.b_r,
            batch.mask,
            target_delta_b,
            sample_weight=batch.sample_weight,
            forbid_noop=eff_forbid,
            skip_exceeding_max_edits=skip_exceeding_max_edits,
            generator=generator,
        )

    def draw_prior(
        self,
        batch: FlowBatch,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        isotropic_be: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.config
        dtype = batch.r_pos.dtype
        anchor = batch.anchor(cfg.mode, cfg.prior_type)
        if deterministic:
            return anchor.clone(), batch.b_r.clone()

        eps_x = sample_zero_com_noise(batch.mask, dtype, generator=generator)
        if cfg.prior_type == "harmonic_around_anchor":
            eps_h = center_masked(torch.bmm(batch.harm_factor, eps_x), batch.mask)
            x0 = center_masked(anchor + cfg.sigma_x * eps_h, batch.mask)
        elif cfg.prior_type == "graph_harmonic":
            eps_h = center_masked(torch.bmm(batch.harm_factor, eps_x), batch.mask)
            x0 = center_masked(cfg.sigma_x * eps_h, batch.mask)
        else:
            x0 = center_masked(anchor + cfg.sigma_x * eps_x, batch.mask)

        use_iso_be = (cfg.sde_noise_scale_b > 0.0) if isotropic_be is None else bool(isotropic_be)
        if cfg.predict_event:
            eps_b = (
                sample_isotropic_conserved_be_noise(batch.mask, dtype, generator=generator)
                if use_iso_be
                else sample_conserved_be_noise(batch.mask, dtype, generator=generator)
            )
            b0 = batch.b_r + cfg.sigma_b * eps_b
        else:
            b0 = batch.b_r.clone()
        return x0, b0 * active_pairs(batch.mask).to(dtype)

    def _time_weight(self, t: Tensor) -> Tensor:
        cfg = self.config
        if not cfg.use_time_weight:
            return torch.ones_like(t)
        tc = float(cfg.time_weight_clip)
        raw = 1.0 / (1.0 - t.clamp(max=tc)).square()
        expected = (1.0 + tc) / (1.0 - tc)
        return raw / expected

    def cfm_loss(
        self,
        batch: FlowBatch,
        *,
        generator: torch.Generator | None = None,
        mode_loss_weight: float | None = None,
        mode_time_weight_power: float = 0.0,
        cond_delta_b: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Clean-target OT-CFM regression loss on ``(ts_pos, b_p)`` with optional ``L_mode``."""
        if batch.ts_pos is None:
            raise ValueError("cfm_loss requires batch.ts_pos")
        cfg = self.config
        mask = batch.mask
        b_sz = batch.batch_size
        dtype = batch.r_pos.dtype
        device = batch.r_pos.device
        m_pair = active_pairs(mask).to(dtype)

        t = torch.rand(b_sz, device=device, dtype=dtype, generator=generator)
        x0, b0 = self.draw_prior(batch, deterministic=False, generator=generator)
        x1 = center_masked(batch.ts_pos, mask)
        b1 = batch.b_p if batch.b_p is not None else batch.b_r

        eff_cond_db = cond_delta_b if cond_delta_b is not None else batch.cond_delta_b
        if cfg.factorized_event and eff_cond_db is None and batch.b_p is not None:
            eff_cond_db = (batch.b_p - batch.b_r) * m_pair

        tt = t.view(b_sz, 1, 1)
        x_t = center_masked((1.0 - tt) * x0 + tt * x1, mask)
        b_t = ((1.0 - tt) * b0 + tt * b1) * m_pair
        if cfg.smoothing_sigma_x > 0.0:
            x_t = center_masked(
                x_t + cfg.smoothing_sigma_x * sample_zero_com_noise(mask, dtype, generator=generator),
                mask,
            )
        if cfg.predict_event and cfg.smoothing_sigma_b > 0.0:
            b_t = (
                b_t + cfg.smoothing_sigma_b * sample_conserved_be_noise(mask, dtype, generator=generator)
            ) * m_pair

        eff_mode_w = cfg.mode_loss_weight if mode_loss_weight is None else float(mode_loss_weight)
        want_mode = bool(cfg.predict_mode and eff_mode_w > 0.0 and batch.mode_vec is not None)
        x1_pred, b1_pred, u_pred = self.forward_with_mode(
            x_t, b_t, t, batch, cond_delta_b=eff_cond_db, mode_ref_coords=x1, compute_mode=want_mode
        )
        w = self._time_weight(t)
        sw = batch.sample_weight.to(dtype) if batch.sample_weight is not None else torch.ones(b_sz, device=device, dtype=dtype)
        sw_denom = sw.sum().clamp_min(1.0e-12)
        m_atom = mask.to(dtype)

        per_x = ((x1_pred - x1).square() * m_atom[..., None]).sum(dim=(1, 2)) / (
            3.0 * m_atom.sum(dim=1).clamp_min(1.0)
        )
        loss_geom = (w * per_x * sw).sum() / sw_denom

        if cfg.distance_loss_weight > 0.0:
            _, d_pred, _, pmask = _pair_geometry(x1_pred, mask)
            _, d_true, _, _ = _pair_geometry(x1, mask)
            pm = pmask.to(dtype)
            pair_err = torch.sqrt((d_pred - d_true).square() + 1.0e-8) * pm
            per_dist = pair_err.sum(dim=(1, 2)) / pm.sum(dim=(1, 2)).clamp_min(1.0)
            loss_dist = ((t * t) * per_dist * sw).sum() / sw_denom
        else:
            loss_dist = torch.zeros((), device=device, dtype=dtype)

        if cfg.predict_event and batch.b_p is not None and not cfg.factorized_event:
            per_b = ((b1_pred - b1).square() * m_pair).sum(dim=(1, 2)) / m_pair.sum(dim=(1, 2)).clamp_min(1.0)
            loss_event = (w * per_b * sw).sum() / sw_denom
        else:
            loss_event = torch.zeros((), device=device, dtype=dtype)

        if want_mode and u_pred is not None:
            mode_p = float(mode_time_weight_power)
            if mode_p > 0.0:
                t_mode_w = t.clamp_min(1.0e-6).pow(mode_p)
                mode_sw = sw * t_mode_w
            else:
                mode_sw = batch.sample_weight
            loss_mode = sign_invariant_mode_loss(
                u_pred,
                batch.mode_vec,
                mask,
                mode_mask=batch.mode_mask,
                sample_weight=mode_sw,
            )
        else:
            loss_mode = torch.zeros((), device=device, dtype=dtype)

        total = (
            cfg.event_loss_weight * loss_event
            + cfg.geometry_loss_weight * loss_geom
            + cfg.distance_loss_weight * loss_dist
            + eff_mode_w * loss_mode
        )
        return {
            "total": total,
            "geometry": loss_geom,
            "distance": loss_dist,
            "event": loss_event,
            "mode": loss_mode,
        }

    @staticmethod
    def nft_implicit_branches(
        x1_old: Tensor,
        x1_theta: Tensor,
        b1_old: Tensor,
        b1_theta: Tensor,
        beta: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Form symmetric implicit positive/negative clean-target branches around ``theta_old``.

        Because ``(1 - beta) + beta = 1`` and ``(1 + beta) - beta = 1``, both branches preserve
        O(3) equivariance, zero-CoM, zero-padding, symmetry, and total BE electron conservation.
        """
        b_f = float(beta)
        x1_pos = (1.0 - b_f) * x1_old + b_f * x1_theta
        x1_neg = (1.0 + b_f) * x1_old - b_f * x1_theta
        b1_pos = (1.0 - b_f) * b1_old + b_f * b1_theta
        b1_neg = (1.0 + b_f) * b1_old - b_f * b1_theta
        return x1_pos, x1_neg, b1_pos, b1_neg

    def diffusion_nft_loss(
        self,
        batch: FlowBatch,
        x1_raw: Tensor,
        b1_raw: Tensor,
        advantages: Tensor,
        old_model: ConservedSaddleFlow,
        ref_model: ConservedSaddleFlow | None = None,
        *,
        beta: float = 1.0,
        reg_weight: float = 0.05,
        event_loss_weight: float = 0.5,
        mode_loss_weight: float = 0.0,
        v1_target: Tensor | None = None,
        is_positive_mask: Tensor | None = None,
        use_smoothing: bool = True,
        use_time_weight: bool = False,
        time_sampling: str = "uniform",
        t_min: float = 0.05,
        t_max: float = 0.95,
        active_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        t: Tensor | None = None,
        x_t: Tensor | None = None,
        b_t: Tensor | None = None,
        cond_delta_b: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Likelihood-free forward-process DiffusionNFT loss on unrefined ``(x1_raw, b1_raw)``.

        Uses ``rxnrlvr``'s time convention (``t=0`` prior, ``t=1`` clean target) and symmetric
        implicit clean-target branches around a frozen lagged ``old_model`` (``DiffusionNFT``
        arXiv:2509.16117 / ``Trèfle`` arXiv:2609.32073), avoiding SDE log-prob variance and
        path-smoothing score mismatch. ``distance_loss`` is intentionally omitted from the
        ``±beta`` branches to preserve the bounded-below Euclidean quadratic identity, and
        optional ``[v-]`` mode supervision is applied strictly positively to ``is_positive_mask``.
        """
        self._assert_inference_firewall(batch)
        b_f = float(beta)
        if b_f <= 0.0:
            raise ValueError(f"diffusion_nft_loss requires beta > 0, got {beta}")
        t_lo = float(t_min)
        t_hi = float(t_max)
        if not (0.0 <= t_lo <= t_hi <= 1.0):
            raise ValueError(f"diffusion_nft_loss requires 0 <= t_min <= t_max <= 1, got [{t_min}, {t_max}]")

        cfg = self.config
        mask = batch.mask
        b_sz = batch.batch_size
        m_max = batch.max_atoms
        dtype = batch.r_pos.dtype
        device = batch.r_pos.device
        m_pair_bool = active_pairs(mask)
        m_pair = m_pair_bool.to(dtype)
        m_atom = mask.to(dtype)

        if tuple(x1_raw.shape) != (b_sz, m_max, 3):
            raise ValueError(f"x1_raw shape {tuple(x1_raw.shape)} != expected {(b_sz, m_max, 3)}")
        if tuple(b1_raw.shape) != (b_sz, m_max, m_max):
            raise ValueError(f"b1_raw shape {tuple(b1_raw.shape)} != expected {(b_sz, m_max, m_max)}")
        if int(advantages.numel()) != b_sz:
            raise ValueError(f"advantages numel {int(advantages.numel())} != batch_size {b_sz}")

        if active_mask is None:
            act = torch.ones(b_sz, device=device, dtype=torch.bool)
        else:
            if int(active_mask.numel()) != b_sz:
                raise ValueError(f"active_mask numel {int(active_mask.numel())} != batch_size {b_sz}")
            act = active_mask.to(device=device, dtype=torch.bool).reshape(b_sz)
        act_f = act.to(dtype)
        if not bool(act.any().item()):
            zero_g = torch.zeros((), device=device, dtype=dtype)
            for p in self.parameters():
                if p.requires_grad:
                    zero_g = zero_g + p.sum() * 0.0
            zero_s = torch.zeros((), device=device, dtype=dtype)
            return {
                "loss": zero_g,
                "nft_x": zero_s,
                "nft_b": zero_s,
                "reg": zero_s,
                "mode": zero_s,
                "mean_q": zero_s,
                "frac_zero_adv": zero_s,
                "delta_old_rms": zero_s,
            }
        act_denom = act_f.sum().clamp_min(1.0)

        adv_raw = advantages.detach().to(device=device, dtype=dtype).reshape(b_sz)
        adv_raw = torch.where(act & torch.isfinite(adv_raw), adv_raw, torch.zeros_like(adv_raw))
        adv_bar = torch.clamp(adv_raw, -1.0, 1.0)
        q = 0.5 + 0.5 * adv_bar  # strictly in [0, 1]

        # Sanitize padded & inactive rows before centering so NaNs in inactive/padded slots cannot leak.
        valid_atom = mask[..., None] & act[:, None, None]
        valid_pair = m_pair_bool & act[:, None, None]
        x1_in = x1_raw.detach().to(device=device, dtype=dtype)
        b1_in = b1_raw.detach().to(device=device, dtype=dtype)
        x1 = center_masked(torch.where(valid_atom, x1_in, torch.zeros_like(x1_in)), mask)
        b1 = torch.where(valid_pair, b1_in, torch.zeros_like(b1_in))

        if t is None:
            if time_sampling == "uniform":
                t_used = t_lo + (t_hi - t_lo) * torch.rand(b_sz, device=device, dtype=dtype, generator=generator)
            elif time_sampling == "logit_normal":
                t_used = torch.sigmoid(
                    torch.randn(b_sz, device=device, dtype=dtype, generator=generator)
                ).clamp(t_lo, t_hi)
            else:
                raise ValueError(f"Unsupported time_sampling={time_sampling!r}; expected 'uniform' or 'logit_normal'")
        else:
            if int(t.numel()) != b_sz:
                raise ValueError(f"t numel {int(t.numel())} != batch_size {b_sz}")
            t_used = t.detach().to(device=device, dtype=dtype).reshape(b_sz)

        if x_t is None or b_t is None:
            x0, b0 = self.draw_prior(batch, deterministic=False, generator=generator)
            tt = t_used.view(b_sz, 1, 1)
            x_t_gen = center_masked((1.0 - tt) * x0 + tt * x1, mask)
            b_t_gen = ((1.0 - tt) * b0 + tt * b1) * m_pair
            if use_smoothing:
                if cfg.smoothing_sigma_x > 0.0:
                    x_t_gen = center_masked(
                        x_t_gen + cfg.smoothing_sigma_x * sample_zero_com_noise(mask, dtype, generator=generator),
                        mask,
                    )
                if cfg.predict_event and cfg.smoothing_sigma_b > 0.0:
                    b_t_gen = (
                        b_t_gen + cfg.smoothing_sigma_b * sample_conserved_be_noise(mask, dtype, generator=generator)
                    ) * m_pair
            x_t_used = x_t_gen
            b_t_used = b_t_gen
        else:
            x_t_used = x1  # overwritten immediately below
            b_t_used = b1

        if x_t is not None:
            if tuple(x_t.shape) != (b_sz, m_max, 3):
                raise ValueError(f"x_t shape {tuple(x_t.shape)} != expected {(b_sz, m_max, 3)}")
            xt_in = x_t.detach().to(device=device, dtype=dtype)
            x_t_used = center_masked(torch.where(valid_atom, xt_in, torch.zeros_like(xt_in)), mask)
        if b_t is not None:
            if tuple(b_t.shape) != (b_sz, m_max, m_max):
                raise ValueError(f"b_t shape {tuple(b_t.shape)} != expected {(b_sz, m_max, m_max)}")
            bt_in = b_t.detach().to(device=device, dtype=dtype)
            b_t_used = torch.where(valid_pair, bt_in, torch.zeros_like(bt_in))

        eff_cond_db = cond_delta_b if cond_delta_b is not None else batch.cond_delta_b
        eff_mode_w = float(mode_loss_weight)
        want_mode = bool(cfg.predict_mode and eff_mode_w > 0.0 and v1_target is not None)

        x1_theta, b1_theta, u_theta = self.forward_with_mode(
            x_t_used, b_t_used, t_used, batch, cond_delta_b=eff_cond_db, mode_ref_coords=x1, compute_mode=want_mode
        )
        eff_reg_w = float(reg_weight)
        with torch.no_grad():
            x1_old, b1_old, _ = old_model.forward_with_mode(
                x_t_used, b_t_used, t_used, batch, cond_delta_b=eff_cond_db, compute_mode=False
            )
            x1_old = x1_old.detach()
            b1_old = b1_old.detach()
            if ref_model is not None and eff_reg_w > 0.0:
                x1_ref, b1_ref, _ = ref_model.forward_with_mode(
                    x_t_used, b_t_used, t_used, batch, cond_delta_b=eff_cond_db, compute_mode=False
                )
                x1_ref = x1_ref.detach()
                b1_ref = b1_ref.detach()
            else:
                x1_ref = None
                b1_ref = None

        x1_pos, x1_neg, b1_pos, b1_neg = self.nft_implicit_branches(x1_old, x1_theta, b1_old, b1_theta, b_f)

        x_denom = (3.0 * m_atom.sum(dim=1)).clamp_min(1.0)
        b_denom = m_pair.sum(dim=(1, 2)).clamp_min(1.0)
        w = self._time_weight(t_used) if use_time_weight else torch.ones_like(t_used)

        mse_x_pos = ((x1_pos - x1).square() * m_atom[..., None]).sum(dim=(1, 2)) / x_denom
        mse_x_neg = ((x1_neg - x1).square() * m_atom[..., None]).sum(dim=(1, 2)) / x_denom
        per_nft_x = torch.where(act, w * (q * mse_x_pos + (1.0 - q) * mse_x_neg), torch.zeros_like(mse_x_pos))
        loss_nft_x = per_nft_x.sum() / act_denom

        eff_ev_w = float(event_loss_weight)
        if cfg.predict_event and not cfg.factorized_event:
            mse_b_pos = ((b1_pos - b1).square() * m_pair).sum(dim=(1, 2)) / b_denom
            mse_b_neg = ((b1_neg - b1).square() * m_pair).sum(dim=(1, 2)) / b_denom
            per_nft_b = torch.where(act, w * (q * mse_b_pos + (1.0 - q) * mse_b_neg), torch.zeros_like(mse_b_pos))
            loss_nft_b = per_nft_b.sum() / act_denom
        else:
            loss_nft_b = torch.zeros((), device=device, dtype=dtype)

        if x1_ref is not None and b1_ref is not None and eff_reg_w > 0.0:
            per_reg_x = ((x1_theta - x1_ref).square() * m_atom[..., None]).sum(dim=(1, 2)) / x_denom
            if cfg.predict_event and not cfg.factorized_event:
                per_reg_b = ((b1_theta - b1_ref).square() * m_pair).sum(dim=(1, 2)) / b_denom
            else:
                per_reg_b = torch.zeros_like(per_reg_x)
            per_reg = torch.where(act, per_reg_x + eff_ev_w * per_reg_b, torch.zeros_like(per_reg_x))
            loss_reg = per_reg.sum() / act_denom
        else:
            loss_reg = torch.zeros((), device=device, dtype=dtype)

        if want_mode and u_theta is not None and v1_target is not None:
            pos_m = act
            if is_positive_mask is not None:
                if int(is_positive_mask.numel()) != b_sz:
                    raise ValueError(
                        f"is_positive_mask numel {int(is_positive_mask.numel())} != batch_size {b_sz}"
                    )
                pos_m = pos_m & is_positive_mask.to(device=device, dtype=torch.bool).reshape(b_sz)
            loss_mode = sign_invariant_mode_loss(
                u_theta,
                v1_target.detach().to(device=device, dtype=dtype),
                mask,
                mode_mask=pos_m,
            )
        else:
            loss_mode = torch.zeros((), device=device, dtype=dtype)

        total = loss_nft_x + eff_ev_w * loss_nft_b + eff_reg_w * loss_reg
        if want_mode and u_theta is not None:
            total = total + eff_mode_w * loss_mode

        with torch.no_grad():
            mean_q = (q * act_f).sum() / act_denom
            frac_zero_adv = ((adv_bar.abs() <= 1.0e-12).to(dtype) * act_f).sum() / act_denom
            delta_sq = ((x1_theta.detach() - x1_old).square() * m_atom[..., None]).sum(dim=(1, 2)) / x_denom
            delta_old_rms = torch.sqrt(((delta_sq * act_f).sum() / act_denom).clamp_min(0.0))

        return {
            "loss": total,
            "nft_x": loss_nft_x,
            "nft_b": loss_nft_b,
            "reg": loss_reg,
            "mode": loss_mode,
            "mean_q": mean_q,
            "frac_zero_adv": frac_zero_adv,
            "delta_old_rms": delta_old_rms,
        }

    @torch.no_grad()
    def sample_ode_with_mode(
        self,
        batch: FlowBatch,
        *,
        n_steps: int = 30,
        deterministic_prior: bool = False,
        generator: torch.Generator | None = None,
        cond_delta_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Deterministic clean-target ODE rollout returning ``(x, b, u_hat_or_None)``."""
        self._assert_inference_firewall(batch)
        if (not self.config.factorized_event) and cond_delta_b is not None:
            raise ValueError("cond_delta_b requires factorized_event=True.")
        x, b = self.draw_prior(batch, deterministic=deterministic_prior, generator=generator)
        eff_cond_db = cond_delta_b if cond_delta_b is not None else batch.cond_delta_b
        b_sz = batch.batch_size
        device = x.device
        dtype = x.dtype
        m_pair = active_pairs(batch.mask).to(dtype)
        dt = 1.0 / float(n_steps)
        u_hat: Tensor | None = None
        for k in range(n_steps):
            t_k = torch.full((b_sz,), k * dt, device=device, dtype=dtype)
            is_last = k == (n_steps - 1)
            x1_pred, b1_pred, u_step = self.forward_with_mode(
                x, b, t_k, batch, cond_delta_b=eff_cond_db, compute_mode=is_last
            )
            if is_last:
                u_hat = u_step
            step_frac = 1.0 / float(n_steps - k)
            x = center_masked(x + step_frac * (x1_pred - x), batch.mask)
            if self.config.factorized_event and eff_cond_db is not None:
                b_target = (batch.b_r + eff_cond_db.to(dtype)) * m_pair
                b = b_target if is_last else (b + step_frac * (b_target - b)) * m_pair
            else:
                b = (b + step_frac * (b1_pred - b)) * m_pair
        return x, b, u_hat

    @torch.no_grad()
    def sample_ode(
        self,
        batch: FlowBatch,
        *,
        n_steps: int = 30,
        deterministic_prior: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Deterministic clean-target ODE rollout from ``t=0`` to ``t=1``."""
        x, b, _u = self.sample_ode_with_mode(
            batch, n_steps=n_steps, deterministic_prior=deterministic_prior, generator=generator
        )
        return x, b

    def _sde_step_params_joint(
        self,
        x_k: Tensor,
        b_k: Tensor,
        t_scalar: float,
        step_idx: int,
        n_steps: int,
        batch: FlowBatch,
        *,
        noise_scale: float,
        noise_scale_b: float = 0.0,
        is_last: bool,
        cond_delta_b: Tensor | None = None,
        return_mode: bool = False,
    ) -> tuple[Tensor, float, Tensor, float, Tensor | None]:
        """Exact clean-target reverse-SDE Gaussian step params for ``(x, b)`` and optional ``[v-]``."""
        cfg = self.config
        b_sz = batch.batch_size
        dtype = x_k.dtype
        m_pair = active_pairs(batch.mask).to(dtype)
        dt = 1.0 / float(n_steps)
        t_vec = torch.full((b_sz,), t_scalar, device=x_k.device, dtype=dtype)
        eff_cond_db = cond_delta_b if cond_delta_b is not None else batch.cond_delta_b
        x1_pred, b1_pred, u_hat = self.forward_with_mode(
            x_k, b_k, t_vec, batch, cond_delta_b=eff_cond_db, compute_mode=return_mode
        )

        step_frac = 1.0 / float(n_steps - step_idx)
        one_minus_t = max(1.0 - t_scalar, 0.08)

        if is_last or noise_scale <= 0.0:
            mean_x = center_masked(x_k + step_frac * (x1_pred - x_k), batch.mask)
            std_x = 0.0
        else:
            v_theta = (x1_pred - x_k) / one_minus_t
            anchor = batch.anchor(cfg.mode, cfg.prior_type)
            sigma0 = float(cfg.sigma_x)
            g_t = float(noise_scale) * sigma0 * math.sqrt(one_minus_t / (t_scalar + 0.08))
            score = -(x_k - (1.0 - t_scalar) * anchor - t_scalar * x1_pred) / (
                one_minus_t * one_minus_t * sigma0 * sigma0
            )
            score = center_masked(score, batch.mask)
            drift = v_theta + 0.5 * (g_t * g_t) * score
            mean_x = center_masked(x_k + dt * drift, batch.mask)
            std_x = g_t * math.sqrt(dt)

        if cfg.factorized_event and eff_cond_db is not None:
            b_target = (batch.b_r + eff_cond_db.to(dtype)) * m_pair
            mean_b = b_target if is_last else (b_k + step_frac * (b_target - b_k)) * m_pair
            std_b = 0.0
        elif is_last or noise_scale_b <= 0.0 or (not cfg.predict_event) or cfg.sigma_b <= 0.0:
            mean_b = (b_k + step_frac * (b1_pred - b_k)) * m_pair
            std_b = 0.0
        else:
            sigma0_b = float(cfg.sigma_b)
            v_b = (b1_pred - b_k) / one_minus_t
            g_tb = float(noise_scale_b) * sigma0_b * math.sqrt(one_minus_t / (t_scalar + 0.08))
            score_b = -(b_k - (1.0 - t_scalar) * batch.b_r - t_scalar * b1_pred) / (
                one_minus_t * one_minus_t * sigma0_b * sigma0_b
            )
            score_b = project_conserved_be(score_b, batch.mask)
            drift_b = project_conserved_be(v_b + 0.5 * (g_tb * g_tb) * score_b, batch.mask)
            mean_b = (batch.b_r + project_conserved_be((b_k - batch.b_r) + dt * drift_b, batch.mask)) * m_pair
            std_b = g_tb * math.sqrt(dt)

        return mean_x, std_x, mean_b, std_b, u_hat

    def _sde_step_params(
        self,
        x_k: Tensor,
        b_k: Tensor,
        t_scalar: float,
        step_idx: int,
        n_steps: int,
        batch: FlowBatch,
        *,
        noise_scale: float,
        is_last: bool,
    ) -> tuple[Tensor, Tensor, float]:
        """Exact clean-target marginal-preserving reverse-SDE Gaussian step mean & std."""
        mean_x, std_x, mean_b, _std_b, _u = self._sde_step_params_joint(
            x_k, b_k, t_scalar, step_idx, n_steps, batch,
            noise_scale=noise_scale, noise_scale_b=0.0, is_last=is_last,
        )
        return mean_x, mean_b, std_x

    @staticmethod
    def _zero_com_gaussian_log_prob(
        x_next: Tensor,
        mean: Tensor,
        std: float,
        mask: Tensor,
    ) -> Tensor:
        """Per-DOF zero-CoM Gaussian log-probability ``(B,)`` invariant to molecule size."""
        diff = center_masked(x_next - mean, mask)
        sq = (diff * diff).sum(dim=(1, 2))
        dof = (3.0 * (mask.sum(dim=1).to(x_next.dtype) - 1.0)).clamp_min(1.0)
        var = std * std
        log_p = -0.5 * (sq / var + dof * math.log(2.0 * math.pi * var))
        return log_p / dof

    @staticmethod
    def _conserved_be_gaussian_log_prob(
        b_next: Tensor,
        mean_b: Tensor,
        std_b: float,
        mask: Tensor,
    ) -> Tensor:
        """Per-DOF isotropic Gaussian log-prob on ``{V = V^T, sum V = 0}`` (``dim = n(n+1)/2 - 1``)."""
        diff = project_conserved_be(b_next - mean_b, mask)
        sq = (diff * diff).sum(dim=(1, 2))
        n_at = mask.sum(dim=1).to(b_next.dtype)
        dof = (0.5 * n_at * (n_at + 1.0) - 1.0).clamp_min(1.0)
        var = std_b * std_b
        log_p = -0.5 * (sq / var + dof * math.log(2.0 * math.pi * var))
        return log_p / dof

    @torch.no_grad()
    def sample_sde(
        self,
        batch: FlowBatch,
        *,
        n_steps: int = 12,
        noise_scale: float = 0.30,
        noise_scale_b: float | None = None,
        cond_delta_b: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> SDERollout:
        """Roll out exact reverse SDE and record ``(xs, bs, log_probs)`` for Flow-GRPO."""
        self._assert_inference_firewall(batch)
        if (not self.config.factorized_event) and cond_delta_b is not None:
            raise ValueError("cond_delta_b requires factorized_event=True.")
        eff_ns_b = self.config.sde_noise_scale_b if noise_scale_b is None else float(noise_scale_b)
        x, b = self.draw_prior(
            batch, deterministic=False, generator=generator, isotropic_be=(eff_ns_b > 0.0)
        )
        device = x.device
        dtype = x.dtype
        m_pair = active_pairs(batch.mask).to(dtype)
        dt = 1.0 / float(n_steps)
        xs = [x]
        bs = [b]
        ts: list[float] = []
        log_probs: list[Tensor] = []
        final_mode: Tensor | None = None

        for k in range(n_steps):
            t_scalar = k * dt
            ts.append(t_scalar)
            is_last = k == (n_steps - 1)
            mean_x, std_x, mean_b, std_b, u_hat = self._sde_step_params_joint(
                x,
                b,
                t_scalar,
                k,
                n_steps,
                batch,
                noise_scale=noise_scale,
                noise_scale_b=eff_ns_b,
                is_last=is_last,
                cond_delta_b=cond_delta_b,
                return_mode=is_last,
            )
            if is_last:
                final_mode = u_hat
            if is_last or std_x <= 0.0:
                x_next = mean_x
                lp_x: Tensor | None = None
            else:
                xi = sample_zero_com_noise(batch.mask, dtype, generator=generator)
                x_next = center_masked(mean_x + std_x * xi, batch.mask)
                lp_x = self._zero_com_gaussian_log_prob(x_next, mean_x, std_x, batch.mask)

            if is_last or std_b <= 0.0:
                b_next = mean_b
                lp_b: Tensor | None = None
            else:
                xi_b = sample_isotropic_conserved_be_noise(batch.mask, dtype, generator=generator)
                b_next = (mean_b + std_b * xi_b) * m_pair
                lp_b = self._conserved_be_gaussian_log_prob(b_next, mean_b, std_b, batch.mask)

            if not is_last and (lp_x is not None or lp_b is not None):
                lp_tot = lp_x if lp_x is not None else torch.zeros(batch.batch_size, device=device, dtype=dtype)
                if lp_b is not None:
                    lp_tot = lp_tot + lp_b
                log_probs.append(lp_tot)

            xs.append(x_next)
            bs.append(b_next)
            x, b = x_next, b_next

        lp_stack = (
            torch.stack(log_probs, dim=0)
            if log_probs
            else torch.zeros((0, batch.batch_size), device=device, dtype=dtype)
        )
        return SDERollout(
            xs=torch.stack(xs, dim=0),
            bs=torch.stack(bs, dim=0),
            ts=torch.tensor(ts, device=device, dtype=dtype),
            log_probs=lp_stack,
            final_coords=x,
            final_be=b,
            final_mode=final_mode,
            noise_scale_b=float(eff_ns_b),
        )

    def evaluate_sde_step_joint(
        self,
        traj: SDERollout,
        batch: FlowBatch,
        step_idx: int,
        *,
        noise_scale: float = 0.30,
        noise_scale_b: float | None = None,
        cond_delta_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, float, Tensor, float]:
        """Re-evaluate a single stochastic SDE step for joint ``(x, b)`` Flow-GRPO."""
        self._assert_inference_firewall(batch)
        if (not self.config.factorized_event) and cond_delta_b is not None:
            raise ValueError("cond_delta_b requires factorized_event=True.")
        eff_ns_b = traj.noise_scale_b if noise_scale_b is None else float(noise_scale_b)
        n_steps = int(traj.ts.shape[0])
        t_scalar = float(traj.ts[step_idx].item())
        mean_x, std_x, mean_b, std_b, _u = self._sde_step_params_joint(
            traj.xs[step_idx],
            traj.bs[step_idx],
            t_scalar,
            step_idx,
            n_steps,
            batch,
            noise_scale=noise_scale,
            noise_scale_b=eff_ns_b,
            is_last=False,
            cond_delta_b=cond_delta_b,
        )
        lp = torch.zeros(batch.batch_size, device=mean_x.device, dtype=mean_x.dtype)
        if std_x > 0.0:
            lp = lp + self._zero_com_gaussian_log_prob(traj.xs[step_idx + 1], mean_x, std_x, batch.mask)
        if std_b > 0.0:
            lp = lp + self._conserved_be_gaussian_log_prob(traj.bs[step_idx + 1], mean_b, std_b, batch.mask)
        return lp, mean_x, std_x, mean_b, std_b

    def evaluate_sde_step(
        self,
        traj: SDERollout,
        batch: FlowBatch,
        step_idx: int,
        *,
        noise_scale: float = 0.30,
        noise_scale_b: float | None = None,
        cond_delta_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, float]:
        """Re-evaluate a single stochastic SDE step for memory-efficient per-step grad accumulation."""
        lp, mean_x, std_x, _mean_b, _std_b = self.evaluate_sde_step_joint(
            traj,
            batch,
            step_idx,
            noise_scale=noise_scale,
            noise_scale_b=noise_scale_b,
            cond_delta_b=cond_delta_b,
        )
        return lp, mean_x, std_x

    def evaluate_sde_policy(
        self,
        traj: SDERollout,
        batch: FlowBatch,
        *,
        noise_scale: float = 0.30,
        noise_scale_b: float | None = None,
        cond_delta_b: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, list[float]]:
        """Re-evaluate all stochastic SDE step log-probs and means with gradients enabled."""
        self._assert_inference_firewall(batch)
        eff_ns_b = traj.noise_scale_b if noise_scale_b is None else float(noise_scale_b)
        if (noise_scale <= 0.0) and (eff_ns_b <= 0.0):
            return (
                torch.zeros((0, batch.batch_size), device=batch.r_pos.device, dtype=batch.r_pos.dtype),
                torch.zeros((0, batch.batch_size, batch.max_atoms, 3), device=batch.r_pos.device, dtype=batch.r_pos.dtype),
                [],
            )
        n_steps = int(traj.ts.shape[0])
        log_probs: list[Tensor] = []
        means: list[Tensor] = []
        stds: list[float] = []
        for k in range(n_steps - 1):
            lp, mean, std = self.evaluate_sde_step(
                traj,
                batch,
                k,
                noise_scale=noise_scale,
                noise_scale_b=noise_scale_b,
                cond_delta_b=cond_delta_b,
            )
            log_probs.append(lp)
            means.append(mean)
            stds.append(std)
        if not log_probs:
            return (
                torch.zeros((0, batch.batch_size), device=batch.r_pos.device, dtype=batch.r_pos.dtype),
                torch.zeros((0, batch.batch_size, batch.max_atoms, 3), device=batch.r_pos.device, dtype=batch.r_pos.dtype),
                [],
            )
        return torch.stack(log_probs, dim=0), torch.stack(means, dim=0), stds


def load_pretrained_partial(
    model: nn.Module,
    state_dict: dict[str, Tensor],
    *,
    allow_missing_prefixes: tuple[str, ...] = V3_OPTIONAL_STATE_PREFIXES,
    allow_unexpected_prefixes: tuple[str, ...] = (),
) -> dict[str, list[str]]:
    """Auditable partial state-dict loader for upgrading v2 checkpoints (e.g. ``se3d_seed0.pt``).

    Verifies exact tensor shapes for every shared key, rejects unexpected keys outside
    ``allow_unexpected_prefixes``, and rejects missing keys outside ``allow_missing_prefixes``.
    """
    model_sd = model.state_dict()
    model_keys = set(model_sd)
    ckpt_keys = set(state_dict)
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)

    shape_errors = [
        f"{k}: ckpt={tuple(state_dict[k].shape)} vs model={tuple(model_sd[k].shape)}"
        for k in sorted(model_keys & ckpt_keys)
        if tuple(model_sd[k].shape) != tuple(state_dict[k].shape)
    ]
    bad_missing = [k for k in missing if not k.startswith(allow_missing_prefixes)]
    bad_unexpected = [k for k in unexpected if not k.startswith(allow_unexpected_prefixes)]
    if shape_errors or bad_missing or bad_unexpected:
        parts: list[str] = []
        if shape_errors:
            parts.append("shape mismatch: " + "; ".join(shape_errors))
        if bad_missing:
            parts.append(f"disallowed missing keys: {bad_missing}")
        if bad_unexpected:
            parts.append(f"disallowed unexpected keys: {bad_unexpected}")
        raise RuntimeError("Partial checkpoint load failed (model left unmodified): " + "; ".join(parts))

    # Validate before mutating so a rejected checkpoint never partially overwrites weights.
    model.load_state_dict(state_dict, strict=False)
    return {
        "loaded_keys": sorted(model_keys & ckpt_keys),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def extract_modes(mode_pad: Tensor | None, mask: Tensor) -> list[np.ndarray | None]:
    """Unpad ``(B, M, 3)`` tangent vectors into per-molecule float64 numpy arrays."""
    b_sz = int(mask.shape[0])
    if mode_pad is None:
        return [None] * b_sz
    u_np = mode_pad.detach().cpu().numpy().astype(np.float64)
    m_np = mask.detach().cpu().numpy().astype(bool)
    out: list[np.ndarray | None] = []
    for i in range(b_sz):
        n = int(m_np[i].sum())
        out.append(u_np[i, :n].copy())
    return out


def extract_coords_and_be(
    coords_pad: Tensor, be_pad: Tensor, mask: Tensor
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Unpad ``(B, M, 3)`` coords and ``(B, M, M)`` BE matrices into per-molecule numpy arrays."""
    x_np = coords_pad.detach().cpu().numpy().astype(np.float64)
    b_np = be_pad.detach().cpu().numpy().astype(np.float64)
    m_np = mask.detach().cpu().numpy().astype(bool)
    xs: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    for i in range(x_np.shape[0]):
        n = int(m_np[i].sum())
        xs.append(x_np[i, :n].copy())
        bs.append(b_np[i, :n, :n].copy())
    return xs, bs
