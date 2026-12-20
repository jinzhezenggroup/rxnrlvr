"""Torch-free multi-channel physics-search elite buffer and R<->P record symmetrization."""
from __future__ import annotations

import io
import json
import math
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.data import ReactionRecord
from rxnrlvr.geometry import (
    MODE_CANONICAL_METRIC,
    atomic_masses_au,
    canonical_graph_key,
    cart_mode_to_mw,
    covalent_adjacency,
    kabsch_align,
    project_mode_mw,
)
from rxnrlvr.io_utils import sanitize_json_obj
from rxnrlvr.verifier.saddle import VerificationResult

ELITE_BUFFER_SCHEMA: str = "rxnrlvr-elite-buffer/v1"


def _kabsch_align_with_rotation(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Properly rotate & translate ``mobile`` onto ``target`` (det(R) = +1), returning ``(aligned, R)``."""
    p = np.asarray(mobile, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    p_mean = np.mean(p, axis=0, keepdims=True)
    q_mean = np.mean(q, axis=0, keepdims=True)
    p_c = p - p_mean
    q_c = q - q_mean
    cov = p_c.T @ q_c
    u, _s, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    sign_mat = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    rot = vt.T @ sign_mat @ u.T
    return (p_c @ rot.T) + q_mean, rot


def _extract_canonical_mode_mw(
    ver: VerificationResult, atomic_numbers: np.ndarray, ts_coords_ang: np.ndarray
) -> np.ndarray | None:
    """Return canonical mass-weighted unit ``[v-]`` from a :class:`VerificationResult`, or ``None``."""
    n_at = int(len(atomic_numbers))
    v_mw = getattr(ver, "v1_mw_unit", None)
    if v_mw is not None:
        arr = np.asarray(v_mw, dtype=np.float64).reshape(n_at, 3)
        if np.all(np.isfinite(arr)) and float(np.linalg.norm(arr)) > 1.0e-12:
            return arr / float(np.linalg.norm(arr))
    if ver.v1_cart_unit is not None:
        arr_c = np.asarray(ver.v1_cart_unit, dtype=np.float64).reshape(n_at, 3)
        if np.all(np.isfinite(arr_c)) and float(np.linalg.norm(arr_c)) > 1.0e-12:
            masses = atomic_masses_au(atomic_numbers)
            return cart_mode_to_mw(arr_c, ts_coords_ang, masses, normalize=True, canonicalize_sign=False)
    return None


def symmetrize_record_rp(rec: ReactionRecord) -> ReactionRecord:
    """Return the reverse reaction ``(P -> R, same TS)`` strictly for SFT training augmentation."""
    if rec.p_coords_ang is None or rec.ts_coords_ang is None:
        return rec
    rec.ensure_reactant_metadata()
    p_c = rec.p_coords_ang - rec.p_coords_ang.mean(axis=0, keepdims=True)
    ts_aligned, rot_ts = _kabsch_align_with_rotation(rec.ts_coords_ang, p_c)
    r_aligned = kabsch_align(rec.r_coords_ang, p_c)
    new_meta: dict[str, Any] = {}
    mv = rec.metadata.get("mode_vec")
    if mv is not None:
        mv_arr = np.asarray(mv, dtype=np.float64).reshape(rec.n_atoms, 3)
        if np.all(np.isfinite(mv_arr)) and float(np.linalg.norm(mv_arr)) > 1.0e-12:
            # Rotate [v-] by the exact same proper Kabsch rotation R (no translation).
            new_meta["mode_vec"] = (mv_arr @ rot_ts.T).copy()
            if "mode_space" in rec.metadata:
                new_meta["mode_space"] = rec.metadata["mode_space"]
    return ReactionRecord(
        reaction_id=f"{rec.reaction_id}__rev",
        dataset=rec.dataset,
        atomic_numbers=rec.atomic_numbers.copy(),
        r_coords_ang=p_c,
        p_coords_ang=r_aligned,
        ts_coords_ang=ts_aligned,
        b_r=rec.b_p.copy() if rec.b_p is not None else None,
        b_p=rec.b_r.copy() if rec.b_r is not None else None,
        charge=rec.charge,
        uhf=rec.uhf,
        ref_barrier_fwd_kcal=rec.ref_barrier_rev_kcal,
        ref_barrier_rev_kcal=rec.ref_barrier_fwd_kcal,
        mechanism_class=rec.mechanism_class,
        formula=rec.formula,
        parent_group=rec.parent_group,
        r_elec_cond=rec.p_elec_cond.copy() if rec.p_elec_cond is not None else None,
        p_elec_cond=rec.r_elec_cond.copy() if rec.r_elec_cond is not None else None,
        r_energy_eh=rec.p_energy_eh,
        p_energy_eh=rec.r_energy_eh,
        metadata=new_meta,
    )


def _json_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


@dataclass(frozen=True)
class EliteAdmissionConfig:
    """Strict stationary-convergence admission gate for :class:`PhysicsSearchEliteBuffer`."""

    multi_channel: bool = True
    require_stationary_grad: bool = True
    max_grad_rms_eh_bohr: float | None = 2.5e-3
    max_grad_max_eh_bohr: float | None = 5.0e-3
    min_barrier_kcal: float = -2.0
    min_barrier_rev_kcal: float | None = None
    max_barrier_kcal: float = 150.0
    max_spin_contamination: float | None = 0.25
    require_mode_vec: bool = False


@dataclass
class EliteEntry:
    """Structured physics-search tuple ``(x‡, [v-], ΔB, E_a, G_P, C_search)`` plus provenance."""

    reactant_id: str
    channel_key: str
    channel_display: str
    dataset: str
    source: str                           # "gad" | "raw" | "prfo" | "offline"
    atomic_numbers: np.ndarray            # (N,) int32
    r_coords_ang: np.ndarray              # (N, 3) float64
    b_r: np.ndarray                       # (N, N) float32
    charge: float
    uhf: int
    formula: str
    reactant_graph_key: str
    parent_group: str
    r_elec_cond: np.ndarray | None
    r_energy_eh: float | None
    ts_coords_ang: np.ndarray             # x‡ (N, 3) float64, Kabsch-aligned to r_coords_ang
    mode_vec: np.ndarray | None           # [v-] (N, 3) float64, canonical mass-weighted unit, rotated to ts_coords_ang
    mode_space: str                       # MODE_CANONICAL_METRIC ("mass_weighted")
    delta_b: np.ndarray | None            # ΔB = b_p - b_r (N, N) float32
    b_p: np.ndarray | None                # b_p_irc (N, N) float32
    barrier_fwd_kcal: float               # E_a (kcal/mol)
    barrier_rev_kcal: float               # kcal/mol (nan if unavailable)
    product_graph_key: str                # G_P canonical graph key
    product_graph_display: str            # G_P canonical display string
    search_cost_evals: int                # C_search (oracle E/F calls spent discovering/verifying)
    energy_eh: float
    grad_rms_eh_bohr: float
    grad_max_eh_bohr: float
    nu1_cm1: float
    nu2_cm1: float
    n_imag: int
    spin_contamination: float
    reward: float
    quality: float
    converged: bool = True
    is_index1_saddle: bool = True
    irc_label: str = "one_R"
    discovered_at_oracle_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_reaction_record(self, *, include_mode: bool = True) -> ReactionRecord:
        """Convert to a product-coordinate-free :class:`ReactionRecord` for CFM / ``L_mode`` distillation."""
        meta = dict(self.metadata)
        meta.update(
            {
                "channel_key": self.channel_key,
                "grad_rms": float(self.grad_rms_eh_bohr),
                "product_graph_key": self.product_graph_key,
                "search_cost_evals": int(self.search_cost_evals),
                "source": self.source,
            }
        )
        if include_mode and self.mode_vec is not None:
            meta["mode_vec"] = self.mode_vec.copy()
            meta["mode_space"] = self.mode_space
        else:
            meta.pop("mode_vec", None)
        return ReactionRecord(
            reaction_id=f"{self.reactant_id}__{self.channel_key[:8]}",
            dataset=self.dataset,
            atomic_numbers=self.atomic_numbers.copy(),
            r_coords_ang=self.r_coords_ang.copy(),
            p_coords_ang=None,  # strictly product-coordinate-free
            ts_coords_ang=self.ts_coords_ang.copy(),
            b_r=self.b_r.copy(),
            b_p=self.b_p.copy() if self.b_p is not None else None,
            charge=float(self.charge),
            uhf=int(self.uhf),
            formula=self.formula,
            reactant_graph_key=self.reactant_graph_key,
            parent_group=self.parent_group,
            r_elec_cond=self.r_elec_cond.copy() if self.r_elec_cond is not None else None,
            p_elec_cond=None,
            r_energy_eh=self.r_energy_eh,
            metadata=meta,
        )


class PhysicsSearchEliteBuffer:
    """Persistent, strictly gated multi-channel elite buffer storing ``(x‡, [v-], ΔB, E_a, G_P, C_search)``.

    Note: replacing an existing ``(reactant_id, slot)`` entry with a higher-quality saddle updates
    ``discovered_at_oracle_calls`` to the replacement call count. For exact point-in-time
    ``15k/30k/45k`` buffer prefixes, use the milestone ``.npz`` snapshots written during training
    rather than filtering a later 45k buffer via ``max_oracle_calls_cutoff``.
    """

    def __init__(self, config: EliteAdmissionConfig | None = None) -> None:
        self.cfg = config or EliteAdmissionConfig()
        self.store: dict[tuple[str, str], EliteEntry] = {}
        self.rejected_counts: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.store)

    def _reject(self, reason: str) -> tuple[bool, str]:
        self.rejected_counts[reason] = self.rejected_counts.get(reason, 0) + 1
        return False, reason

    def admit(
        self,
        rec: ReactionRecord,
        ts_coords_ang: np.ndarray,
        ver: VerificationResult,
        *,
        source: str = "gad",
        search_cost_evals: int | None = None,
        discovered_at_oracle_calls: int = 0,
        mode_vec_mw: np.ndarray | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Validate stationary-convergence gate and insert/replace entry at ``(reactant_id, slot)``."""
        cfg = self.cfg
        if not bool(ver.converged):
            return self._reject("not_converged")
        if not bool(ver.is_index1_saddle):
            return self._reject("not_index1")
        if (
            ver.status != "verified_one_R"
            or ver.irc_label != "one_R"
            or (not bool(ver.irc_connected))
            or ver.channel_key is None
        ):
            return self._reject("not_one_r")

        ts_arr = np.asarray(ts_coords_ang, dtype=np.float64).reshape(rec.n_atoms, 3)
        if not np.all(np.isfinite(ts_arr)):
            return self._reject("non_finite_coords")
        if not (math.isfinite(float(ver.grad_rms_eh_bohr)) and math.isfinite(float(ver.grad_max_eh_bohr))):
            return self._reject("non_finite_grad")
        if cfg.require_stationary_grad:
            if cfg.max_grad_rms_eh_bohr is not None and float(ver.grad_rms_eh_bohr) > float(cfg.max_grad_rms_eh_bohr):
                return self._reject("high_grad_rms")
            if cfg.max_grad_max_eh_bohr is not None and float(ver.grad_max_eh_bohr) > float(cfg.max_grad_max_eh_bohr):
                return self._reject("high_grad_max")
        if not math.isfinite(float(ver.barrier_fwd_kcal)):
            return self._reject("non_finite_barrier")
        if float(ver.barrier_fwd_kcal) < float(cfg.min_barrier_kcal) or float(ver.barrier_fwd_kcal) > float(cfg.max_barrier_kcal):
            return self._reject("barrier_out_of_range")
        if cfg.min_barrier_rev_kcal is not None:
            if not math.isfinite(float(ver.barrier_rev_kcal)):
                return self._reject("non_finite_barrier_rev")
            if float(ver.barrier_rev_kcal) < float(cfg.min_barrier_rev_kcal):
                return self._reject("barrier_rev_below_min")
        if not math.isfinite(float(ver.spin_contamination)):
            return self._reject("invalid_spin_state")
        if cfg.max_spin_contamination is not None and float(ver.spin_contamination) > float(cfg.max_spin_contamination):
            return self._reject("high_spin_contamination")
        if not math.isfinite(float(ver.reward)):
            return self._reject("non_finite_reward")

        raw_mode = (
            np.asarray(mode_vec_mw, dtype=np.float64).reshape(rec.n_atoms, 3)
            if mode_vec_mw is not None
            else _extract_canonical_mode_mw(ver, rec.atomic_numbers, ts_arr)
        )
        if raw_mode is not None and (
            (not np.all(np.isfinite(raw_mode))) or float(np.linalg.norm(raw_mode)) <= 1.0e-12
        ):
            raw_mode = None
        if cfg.require_mode_vec and raw_mode is None:
            return self._reject("missing_mode_vec")

        rec.ensure_reactant_metadata()
        assert rec.b_r is not None

        # Kabsch-align x‡ onto r_coords_ang and rotate canonical [v-] by the exact same proper R (no translation).
        ts_aligned, rot = _kabsch_align_with_rotation(ts_arr, rec.r_coords_ang)
        mode_aligned: np.ndarray | None = None
        if raw_mode is not None:
            masses = atomic_masses_au(rec.atomic_numbers)
            proj_mode = project_mode_mw(
                raw_mode @ rot.T, ts_aligned, masses, normalize=True, canonicalize_sign=False
            )
            if np.all(np.isfinite(proj_mode)) and float(np.linalg.norm(proj_mode)) > 1.0e-12:
                mode_aligned = proj_mode
        if cfg.require_mode_vec and mode_aligned is None:
            return self._reject("degenerate_mode_vec")

        slot = ver.channel_key if cfg.multi_channel else "__single__"
        key = (rec.reaction_id, slot)
        quality = -float(ver.grad_rms_eh_bohr) + 0.05 * float(ver.reward)
        if not math.isfinite(quality):
            return self._reject("non_finite_quality")
        prev = self.store.get(key)
        if prev is not None and prev.quality >= quality:
            return self._reject("not_better_than_existing")

        b_r_arr = np.asarray(rec.b_r, dtype=np.float32).copy()
        b_p_arr = np.asarray(ver.b_p_irc, dtype=np.float32).copy() if ver.b_p_irc is not None else None
        if (not np.all(np.isfinite(b_r_arr))) or (b_p_arr is not None and not np.all(np.isfinite(b_p_arr))):
            return self._reject("non_finite_be")
        delta_b_arr = (b_p_arr - b_r_arr).astype(np.float32) if b_p_arr is not None else None

        if ver.x_p_irc_ang is not None and np.all(np.isfinite(ver.x_p_irc_ang)):
            adj_p = covalent_adjacency(rec.atomic_numbers, ver.x_p_irc_ang)
            gp_key, gp_disp = canonical_graph_key(
                rec.atomic_numbers, adj_p, charge=rec.charge, uhf=rec.uhf
            )
        elif b_p_arr is not None:
            adj_p = (b_p_arr > 0.5).copy()
            np.fill_diagonal(adj_p, False)
            gp_key, gp_disp = canonical_graph_key(
                rec.atomic_numbers, adj_p, charge=rec.charge, uhf=rec.uhf
            )
        else:
            gp_key = ver.channel_key
            gp_disp = (ver.channel_display or "").split(" [")[0]

        entry = EliteEntry(
            reactant_id=rec.reaction_id,
            channel_key=ver.channel_key,
            channel_display=ver.channel_display or ver.channel_key,
            dataset=rec.dataset,
            source=str(source),
            atomic_numbers=np.asarray(rec.atomic_numbers, dtype=np.int32).copy(),
            r_coords_ang=np.asarray(rec.r_coords_ang, dtype=np.float64).copy(),
            b_r=b_r_arr,
            charge=float(rec.charge),
            uhf=int(rec.uhf),
            formula=rec.formula,
            reactant_graph_key=rec.reactant_graph_key,
            parent_group=rec.parent_group,
            r_elec_cond=np.asarray(rec.r_elec_cond, dtype=np.float32).copy() if rec.r_elec_cond is not None else None,
            r_energy_eh=float(rec.r_energy_eh) if (rec.r_energy_eh is not None and math.isfinite(float(rec.r_energy_eh))) else None,
            ts_coords_ang=ts_aligned,
            mode_vec=mode_aligned,
            mode_space=MODE_CANONICAL_METRIC,
            delta_b=delta_b_arr,
            b_p=b_p_arr,
            barrier_fwd_kcal=float(ver.barrier_fwd_kcal),
            barrier_rev_kcal=float(ver.barrier_rev_kcal),
            product_graph_key=gp_key,
            product_graph_display=gp_disp,
            search_cost_evals=int(ver.n_oracle_evals if search_cost_evals is None else search_cost_evals),
            energy_eh=float(ver.energy_eh),
            grad_rms_eh_bohr=float(ver.grad_rms_eh_bohr),
            grad_max_eh_bohr=float(ver.grad_max_eh_bohr),
            nu1_cm1=float(ver.nu1_cm1),
            nu2_cm1=float(ver.nu2_cm1),
            n_imag=int(ver.n_imag),
            spin_contamination=float(ver.spin_contamination),
            reward=float(ver.reward),
            quality=quality,
            converged=True,
            is_index1_saddle=True,
            irc_label="one_R",
            discovered_at_oracle_calls=int(discovered_at_oracle_calls),
            metadata=dict(extra_metadata or {}),
        )
        self.store[key] = entry
        return True, "admitted"

    def entries(
        self,
        *,
        require_mode: bool = False,
        max_oracle_calls_cutoff: int | None = None,
    ) -> list[EliteEntry]:
        out: list[EliteEntry] = []
        for entry in self.store.values():
            if require_mode and entry.mode_vec is None:
                continue
            if max_oracle_calls_cutoff is not None and entry.discovered_at_oracle_calls > int(max_oracle_calls_cutoff):
                continue
            out.append(entry)
        return out

    def sampling_weights(
        self,
        pool: list[EliteEntry],
        *,
        barrier_temp_kcal: float | None = 15.0,
        channel_balanced: bool = True,
        per_reactant_boltzmann: bool = False,
    ) -> np.ndarray:
        """Compute normalized channel-balanced + low-barrier Boltzmann sampling probabilities."""
        n = len(pool)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        w = np.ones(n, dtype=np.float64)
        if channel_balanced:
            counts: dict[str, int] = {}
            for e in pool:
                counts[e.channel_key] = counts.get(e.channel_key, 0) + 1
            for i, e in enumerate(pool):
                w[i] /= float(counts[e.channel_key])
        if barrier_temp_kcal is not None and math.isfinite(float(barrier_temp_kcal)) and float(barrier_temp_kcal) > 0.0:
            eas = np.array([e.barrier_fwd_kcal for e in pool], dtype=np.float64)
            finite = np.isfinite(eas)
            if np.any(finite):
                temp = max(float(barrier_temp_kcal), 1.0e-3)
                if per_reactant_boltzmann:
                    shift = np.zeros(n, dtype=np.float64)
                    by_rxn: dict[str, list[int]] = {}
                    for i, e in enumerate(pool):
                        by_rxn.setdefault(e.reactant_id, []).append(i)
                    for idxs in by_rxn.values():
                        r_eas = eas[idxs]
                        r_fin = np.isfinite(r_eas)
                        if np.any(r_fin):
                            r_min = float(np.min(r_eas[r_fin]))
                            r_max = float(np.max(r_eas[r_fin]))
                            for idx_i in idxs:
                                val = float(eas[idx_i]) if finite[idx_i] else r_max
                                shift[idx_i] = val - r_min
                else:
                    fill = float(np.max(eas[finite]))
                    eas = np.where(finite, eas, fill)
                    shift = eas - float(np.min(eas))
                w *= np.exp(-np.clip(shift / temp, 0.0, 60.0))
        total = float(np.sum(w))
        if total <= 0.0 or not math.isfinite(total):
            return np.full(n, 1.0 / float(n), dtype=np.float64)
        return w / total

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        barrier_temp_kcal: float | None = 15.0,
        channel_balanced: bool = True,
        per_reactant_boltzmann: bool = False,
        require_mode: bool = False,
        max_oracle_calls_cutoff: int | None = None,
        replace: bool = False,
    ) -> list[EliteEntry]:
        pool = self.entries(require_mode=require_mode, max_oracle_calls_cutoff=max_oracle_calls_cutoff)
        if not pool:
            return []
        probs = self.sampling_weights(
            pool,
            barrier_temp_kcal=barrier_temp_kcal,
            channel_balanced=channel_balanced,
            per_reactant_boltzmann=per_reactant_boltzmann,
        )
        k = int(batch_size) if replace else min(int(batch_size), len(pool))
        idxs = rng.choice(len(pool), size=k, replace=replace, p=probs)
        return [pool[int(i)] for i in idxs]

    def channel_entropy(self, *, max_oracle_calls_cutoff: int | None = None) -> float:
        """Shannon entropy (nats) over ``channel_key`` counts in the buffer."""
        pool = self.entries(max_oracle_calls_cutoff=max_oracle_calls_cutoff)
        if not pool:
            return 0.0
        counts: dict[str, int] = {}
        for e in pool:
            counts[e.channel_key] = counts.get(e.channel_key, 0) + 1
        tot = float(len(pool))
        return float(-sum((c / tot) * math.log(c / tot) for c in counts.values() if c > 0))

    def unique_reactants(self) -> int:
        return len({e.reactant_id for e in self.store.values()})

    def unique_channels(self) -> int:
        return len({e.channel_key for e in self.store.values()})

    def summary(self) -> dict[str, Any]:
        return {
            "size": len(self.store),
            "unique_reactants": self.unique_reactants(),
            "unique_channels": self.unique_channels(),
            "channel_entropy": self.channel_entropy(),
            "n_with_mode_vec": sum(1 for e in self.store.values() if e.mode_vec is not None),
            "rejected_counts": dict(self.rejected_counts),
        }

    def save(self, path: str | Path) -> Path:
        """Serialize buffer to a pickle-free compressed ``.npz`` archive with embedded JSON metadata."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        items = sorted(self.store.items(), key=lambda kv: kv[0])
        n = len(items)
        atom_off = np.zeros(n + 1, dtype=np.int64)
        pair_off = np.zeros(n + 1, dtype=np.int64)
        for i, (_k, e) in enumerate(items):
            na = int(len(e.atomic_numbers))
            atom_off[i + 1] = atom_off[i] + na
            pair_off[i + 1] = pair_off[i] + na * na

        tot_a = int(atom_off[-1])
        tot_p = int(pair_off[-1])
        z_all = np.zeros(tot_a, dtype=np.int32)
        r_all = np.zeros((tot_a, 3), dtype=np.float64)
        ts_all = np.zeros((tot_a, 3), dtype=np.float64)
        mode_all = np.zeros((tot_a, 3), dtype=np.float64)
        has_mode = np.zeros(n, dtype=bool)
        r_elec_all = np.zeros((tot_a, 4), dtype=np.float32)
        has_r_elec = np.zeros(n, dtype=bool)
        b_r_all = np.zeros(tot_p, dtype=np.float32)
        b_p_all = np.zeros(tot_p, dtype=np.float32)
        has_b_p = np.zeros(n, dtype=bool)
        db_all = np.zeros(tot_p, dtype=np.float32)
        has_db = np.zeros(n, dtype=bool)
        entries_meta: list[dict[str, Any]] = []

        for i, ((rid, slot), e) in enumerate(items):
            a0, a1 = int(atom_off[i]), int(atom_off[i + 1])
            p0, p1 = int(pair_off[i]), int(pair_off[i + 1])
            z_all[a0:a1] = e.atomic_numbers
            r_all[a0:a1] = e.r_coords_ang
            ts_all[a0:a1] = e.ts_coords_ang
            if e.mode_vec is not None:
                mode_all[a0:a1] = e.mode_vec
                has_mode[i] = True
            if e.r_elec_cond is not None:
                r_elec_all[a0:a1] = e.r_elec_cond
                has_r_elec[i] = True
            b_r_all[p0:p1] = e.b_r.reshape(-1)
            if e.b_p is not None:
                b_p_all[p0:p1] = e.b_p.reshape(-1)
                has_b_p[i] = True
            if e.delta_b is not None:
                db_all[p0:p1] = e.delta_b.reshape(-1)
                has_db[i] = True
            entries_meta.append(
                {
                    "slot": slot,
                    "reactant_id": rid,
                    "channel_key": e.channel_key,
                    "channel_display": e.channel_display,
                    "dataset": e.dataset,
                    "source": e.source,
                    "charge": float(e.charge),
                    "uhf": int(e.uhf),
                    "formula": e.formula,
                    "reactant_graph_key": e.reactant_graph_key,
                    "parent_group": e.parent_group,
                    "r_energy_eh": _json_float(e.r_energy_eh),
                    "mode_space": e.mode_space,
                    "barrier_fwd_kcal": _json_float(e.barrier_fwd_kcal),
                    "barrier_rev_kcal": _json_float(e.barrier_rev_kcal),
                    "product_graph_key": e.product_graph_key,
                    "product_graph_display": e.product_graph_display,
                    "search_cost_evals": int(e.search_cost_evals),
                    "energy_eh": _json_float(e.energy_eh),
                    "grad_rms_eh_bohr": _json_float(e.grad_rms_eh_bohr),
                    "grad_max_eh_bohr": _json_float(e.grad_max_eh_bohr),
                    "nu1_cm1": _json_float(e.nu1_cm1),
                    "nu2_cm1": _json_float(e.nu2_cm1),
                    "n_imag": int(e.n_imag),
                    "spin_contamination": _json_float(e.spin_contamination),
                    "reward": _json_float(e.reward),
                    "quality": _json_float(e.quality),
                    "converged": bool(e.converged),
                    "is_index1_saddle": bool(e.is_index1_saddle),
                    "irc_label": e.irc_label,
                    "discovered_at_oracle_calls": int(e.discovered_at_oracle_calls),
                    "metadata": e.metadata,
                }
            )

        payload_meta = {
            "schema": ELITE_BUFFER_SCHEMA,
            "config": asdict(self.cfg),
            "rejected_counts": dict(self.rejected_counts),
            "entries": entries_meta,
        }
        meta_json_str = json.dumps(sanitize_json_obj(payload_meta), allow_nan=False)
        meta_bytes = np.frombuffer(meta_json_str.encode("utf-8"), dtype=np.uint8)
        tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}")
        try:
            with tmp.open("wb") as fh:
                np.savez_compressed(
                    fh,
                    meta_json=meta_bytes,
                    atom_off=atom_off,
                    pair_off=pair_off,
                    atomic_numbers=z_all,
                    r_coords_ang=r_all,
                    ts_coords_ang=ts_all,
                    mode_vec=mode_all,
                    has_mode=has_mode,
                    r_elec_cond=r_elec_all,
                    has_r_elec=has_r_elec,
                    b_r=b_r_all,
                    b_p=b_p_all,
                    has_b_p=has_b_p,
                    delta_b=db_all,
                    has_delta_b=has_db,
                )
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, out)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return out

    @classmethod
    def load(cls, path: str | Path) -> PhysicsSearchEliteBuffer:
        """Load a serialized :class:`PhysicsSearchEliteBuffer` (strictly ``allow_pickle=False``)."""
        raw = Path(path).read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["meta_json"].tobytes()).decode("utf-8"))
            if meta.get("schema") != ELITE_BUFFER_SCHEMA:
                raise ValueError(f"Unsupported elite buffer schema: {meta.get('schema')!r}")
            cfg_dict = meta.get("config", {})
            cfg = EliteAdmissionConfig(
                **{k: v for k, v in cfg_dict.items() if k in EliteAdmissionConfig.__dataclass_fields__}
            )
            buf = cls(cfg)
            buf.rejected_counts = {str(k): int(v) for k, v in meta.get("rejected_counts", {}).items()}
            atom_off = npz["atom_off"]
            pair_off = npz["pair_off"]
            z_all = npz["atomic_numbers"]
            r_all = npz["r_coords_ang"]
            ts_all = npz["ts_coords_ang"]
            mode_all = npz["mode_vec"]
            has_mode = npz["has_mode"]
            r_elec_all = npz["r_elec_cond"]
            has_r_elec = npz["has_r_elec"]
            b_r_all = npz["b_r"]
            b_p_all = npz["b_p"]
            has_b_p = npz["has_b_p"]
            db_all = npz["delta_b"]
            has_db = npz["has_delta_b"]

            def _f(v: float | None) -> float:
                return float("nan") if v is None else float(v)

            for i, em in enumerate(meta["entries"]):
                a0, a1 = int(atom_off[i]), int(atom_off[i + 1])
                p0, p1 = int(pair_off[i]), int(pair_off[i + 1])
                na = a1 - a0
                entry = EliteEntry(
                    reactant_id=str(em["reactant_id"]),
                    channel_key=str(em["channel_key"]),
                    channel_display=str(em["channel_display"]),
                    dataset=str(em["dataset"]),
                    source=str(em["source"]),
                    atomic_numbers=z_all[a0:a1].copy(),
                    r_coords_ang=r_all[a0:a1].copy(),
                    b_r=b_r_all[p0:p1].reshape(na, na).copy(),
                    charge=float(em["charge"]),
                    uhf=int(em["uhf"]),
                    formula=str(em["formula"]),
                    reactant_graph_key=str(em["reactant_graph_key"]),
                    parent_group=str(em["parent_group"]),
                    r_elec_cond=r_elec_all[a0:a1].copy() if bool(has_r_elec[i]) else None,
                    r_energy_eh=None if em.get("r_energy_eh") is None else float(em["r_energy_eh"]),
                    ts_coords_ang=ts_all[a0:a1].copy(),
                    mode_vec=mode_all[a0:a1].copy() if bool(has_mode[i]) else None,
                    mode_space=str(em.get("mode_space", MODE_CANONICAL_METRIC)),
                    delta_b=db_all[p0:p1].reshape(na, na).copy() if bool(has_db[i]) else None,
                    b_p=b_p_all[p0:p1].reshape(na, na).copy() if bool(has_b_p[i]) else None,
                    barrier_fwd_kcal=_f(em.get("barrier_fwd_kcal")),
                    barrier_rev_kcal=_f(em.get("barrier_rev_kcal")),
                    product_graph_key=str(em["product_graph_key"]),
                    product_graph_display=str(em["product_graph_display"]),
                    search_cost_evals=int(em["search_cost_evals"]),
                    energy_eh=_f(em.get("energy_eh")),
                    grad_rms_eh_bohr=_f(em.get("grad_rms_eh_bohr")),
                    grad_max_eh_bohr=_f(em.get("grad_max_eh_bohr")),
                    nu1_cm1=_f(em.get("nu1_cm1")),
                    nu2_cm1=_f(em.get("nu2_cm1")),
                    n_imag=int(em["n_imag"]),
                    spin_contamination=_f(em.get("spin_contamination")),
                    reward=_f(em.get("reward")),
                    quality=_f(em.get("quality")),
                    converged=bool(em.get("converged", True)),
                    is_index1_saddle=bool(em.get("is_index1_saddle", True)),
                    irc_label=str(em.get("irc_label", "one_R")),
                    discovered_at_oracle_calls=int(em.get("discovered_at_oracle_calls", 0)),
                    metadata=dict(em.get("metadata", {})),
                )
                buf.store[(entry.reactant_id, str(em["slot"]))] = entry
        return buf


__all__ = [
    "ELITE_BUFFER_SCHEMA",
    "EliteAdmissionConfig",
    "EliteEntry",
    "PhysicsSearchEliteBuffer",
    "_extract_canonical_mode_mw",
    "_json_float",
    "_kabsch_align_with_rotation",
    "symmetrize_record_rp",
]
