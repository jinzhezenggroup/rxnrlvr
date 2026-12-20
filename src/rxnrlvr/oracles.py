"""Capability-gated pluggable QuantumOracle adapters for rxnrlvr.

Scientific contracts:
- Explicit ``(charge, uhf)`` electronic state and physical units at every boundary:
  public coordinates in Ångström, energies in Hartree (``Eh``), forces in ``Eh / bohr``.
- Strict capability gating: closed-shell-only MLIPs (``aimnet2_wb97m_d3``, ``aimnet2_rxn``)
  MUST raise ``ValueError`` on ``uhf > 0`` rather than silently ignoring spin multiplicity.
- Zero hardcoded private paths: external high-fidelity engines resolve via environment
  variables or constructor arguments and fail explicitly when absent.
- Built-in central finite-difference force parity verification.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    ANGSTROM_PER_BOHR,
    BOHR_PER_ANGSTROM,
    EV_ANG_TO_EH_BOHR,
    EV_TO_HARTREE,
    Z_TO_SYMBOL,
    pairwise_distances,
)

# GFN2-xTB valence atomic-orbital counts per element in tblite for Z=1..86
# (1: H/He 1s; 4: s+p for Li..Mg and heavier Group-1 alkalis K/Rb/Cs;
#  9: s+p+d for Al..Ar, Ca/Sr/Ba, all 3d/4d/5d transition metals, f-in-core lanthanides, and p-block).
_GFN2_NORB_BY_Z: dict[int, int] = {
    1: 1, 2: 1,
    3: 4, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4,
    11: 4, 12: 4, 13: 9, 14: 9, 15: 9, 16: 9, 17: 9, 18: 9,
    19: 4, 20: 9, 21: 9, 22: 9, 23: 9, 24: 9, 25: 9, 26: 9, 27: 9, 28: 9,
    29: 9, 30: 9, 31: 9, 32: 9, 33: 9, 34: 9, 35: 9, 36: 9,
    37: 4, 38: 9, 39: 9, 40: 9, 41: 9, 42: 9, 43: 9, 44: 9, 45: 9, 46: 9,
    47: 9, 48: 9, 49: 9, 50: 9, 51: 9, 52: 9, 53: 9, 54: 9,
    55: 4, 56: 9, 57: 9, 58: 9, 59: 9, 60: 9, 61: 9, 62: 9, 63: 9, 64: 9,
    65: 9, 66: 9, 67: 9, 68: 9, 69: 9, 70: 9, 71: 9, 72: 9, 73: 9, 74: 9,
    75: 9, 76: 9, 77: 9, 78: 9, 79: 9, 80: 9, 81: 9, 82: 9, 83: 9, 84: 9,
    85: 9, 86: 9,
}

AIMNET2_WB97M_ELEMENTS: frozenset[int] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
)
AIMNET2_RXN_ELEMENTS: frozenset[int] = frozenset({1, 6, 7, 8})
PERIODIC_TABLE_ELEMENTS: frozenset[int] = frozenset(range(1, 87))


class OracleBudgetExceededError(RuntimeError):
    """Raised fail-closed BEFORE an oracle call would exceed its independent budget cap."""


@dataclass(frozen=True)
class OracleCapabilities:
    """Explicit scientific capability & qualification contract for a QuantumOracle."""

    name: str
    supported_elements: frozenset[int]
    supports_open_shell: bool
    supports_charged: bool
    supports_electronic_features: bool
    variational_forces: bool
    fd_verified_max_err_eh_bohr: float | None = None
    is_non_circular_auditor: bool = False
    supports_analytic_hessian: bool = False
    supports_analytic_hvp: bool = False
    engine_track: str = "unknown"


@dataclass(frozen=True)
class MoleculeInput:
    """Single molecular configuration with explicit electronic state."""

    atomic_numbers: np.ndarray  # (N,) int32
    coords_ang: np.ndarray      # (N, 3) float64 in Ångström
    charge: float
    uhf: int                    # multiplicity - 1

    def __post_init__(self) -> None:
        if isinstance(self.charge, (bool, np.bool_)):
            raise ValueError(f"charge must be a finite number, not bool (got {self.charge!r})")
        try:
            chg_f = float(self.charge)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"charge must be a finite number, got {self.charge!r}") from exc
        if not np.isfinite(chg_f):
            raise ValueError(f"charge must be finite, got {self.charge!r}")

        if isinstance(self.uhf, (bool, np.bool_)):
            raise ValueError(f"uhf must be a non-negative integer, not bool (got {self.uhf!r})")
        if isinstance(self.uhf, (float, np.floating)):
            if not np.isfinite(self.uhf) or not float(self.uhf).is_integer():
                raise ValueError(f"uhf must be a non-negative integer, got {self.uhf!r}")
            uhf_i = int(self.uhf)
        else:
            try:
                uhf_i = int(self.uhf)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"uhf must be a non-negative integer, got {self.uhf!r}") from exc
        if uhf_i < 0:
            raise ValueError(f"uhf must be >= 0, got {self.uhf}")

        z_arr = np.asarray(self.atomic_numbers)
        if z_arr.ndim != 1:
            raise ValueError(f"atomic_numbers must be 1D (N,), got shape {z_arr.shape}")
        coords_arr = np.asarray(self.coords_ang)
        if coords_arr.ndim != 2 or coords_arr.shape != (int(z_arr.shape[0]), 3):
            raise ValueError(
                f"coords_ang must have shape ({int(z_arr.shape[0])}, 3), got {coords_arr.shape}"
            )

    @property
    def n_atoms(self) -> int:
        return int(len(self.atomic_numbers))

    @property
    def multiplicity(self) -> int:
        return int(self.uhf) + 1

    @property
    def exact_s2(self) -> float:
        s = 0.5 * float(self.uhf)
        return s * (s + 1.0)


@dataclass
class OracleBatchResult:
    """Batched energies (Eh), nuclear forces (Eh/bohr), spin, and optional atomic descriptors."""

    energies_eh: np.ndarray
    forces_eh_bohr: list[np.ndarray] | None
    converged: np.ndarray
    s2_expectation: np.ndarray
    q_atomic: list[np.ndarray] | None = None
    s_atomic: list[np.ndarray] | None = None
    wiberg_val: list[np.ndarray] | None = None
    wiberg_mat: list[np.ndarray] | None = None
    calls_consumed: int = 0
    exact_s2: np.ndarray | None = None
    spin_contamination: np.ndarray | None = None
    s2_warnings: list[str | None] | None = None
    errors: list[str | None] | None = None
    cache_hits: int = 0
    gpu_sec: float = 0.0


@dataclass
class HessianResult:
    """Cartesian second-derivative (Hessian) result in atomic units (``Eh / bohr^2``)."""

    hessian_cart_eh_bohr2: np.ndarray | None  # (3N, 3N) symmetrized float64
    converged: bool
    method: str
    calls_consumed: int = 0
    hessian_calls_consumed: int = 0
    gpu_sec: float = 0.0
    from_cache: bool = False
    raw_asymmetry_max: float = 0.0
    energy_eh: float | None = None
    s2_expectation: float | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HVPResult:
    """Cartesian Hessian-vector product ``H @ v`` in atomic units (``Eh / bohr^2`` * ``bohr``)."""

    hvp_cart_eh_bohr2: np.ndarray | None  # (N, 3) float64
    converged: bool
    method: str
    calls_consumed: int = 0
    hvp_calls_consumed: int = 0
    gpu_sec: float = 0.0
    from_cache: bool = False
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_numpy_f64(arr: Any) -> np.ndarray:
    """Convert NumPy or device array (e.g. CuPy with ``.get()``) to host float64 NumPy array."""
    if hasattr(arr, "get") and callable(arr.get):
        arr = arr.get()
    return np.asarray(arr, dtype=np.float64)


class OracleDiskCache:
    """Track-isolated atomic disk deduplication cache for converged DFT evaluations.

    Writes a ``.track_lock.json`` marker on first use and raises ``ValueError`` if a
    different engine track (e.g. ``gpu4pyscf`` vs ``generativeqc``) ever attempts to
    share the same directory.
    """

    def __init__(self, cache_dir: str | Path, *, track: str, namespace: str) -> None:
        self.root = Path(cache_dir)
        self.track = str(track)
        self.namespace = str(namespace)
        self.root.mkdir(parents=True, exist_ok=True)
        self._verify_or_write_track_lock()

    def _verify_or_write_track_lock(self) -> None:
        lock_path = self.root / ".track_lock.json"
        if lock_path.exists():
            info = json.loads(lock_path.read_text(encoding="utf-8"))
            prev_track = str(info.get("track", ""))
            if prev_track != self.track:
                raise ValueError(
                    f"Cross-track cache directory collision at {self.root}: "
                    f"locked to track={prev_track!r}, refusing track={self.track!r}."
                )
        else:
            payload = {"track": self.track, "namespace": self.namespace, "schema": "rxnrlvr-cache/v1"}
            raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            tmp = self.root / f".track_lock.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp"
            try:
                with tmp.open("wb") as fh:
                    fh.write(raw)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, lock_path)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

    def make_key(
        self,
        kind: str,
        method_sig: dict[str, Any],
        mol: MoleculeInput,
        *,
        extra_vec_bohr: np.ndarray | None = None,
    ) -> str:
        coords_bohr = np.round(
            np.asarray(mol.coords_ang, dtype=np.float64).reshape(-1, 3) * BOHR_PER_ANGSTROM,
            10,
        )
        # Canonicalize -0.0 -> +0.0
        coords_bohr = coords_bohr + 0.0
        h = hashlib.sha256()
        header = json.dumps(
            {
                "track": self.track,
                "kind": kind,
                "method_sig": method_sig,
                "charge": round(float(mol.charge), 6),
                "uhf": int(mol.uhf),
                "z": [int(z) for z in mol.atomic_numbers],
            },
            sort_keys=True,
        ).encode("utf-8")
        h.update(header)
        h.update(b"\0")
        h.update(np.ascontiguousarray(coords_bohr, dtype="<f8").tobytes())
        if extra_vec_bohr is not None:
            vec = np.round(np.asarray(extra_vec_bohr, dtype=np.float64).ravel(), 10) + 0.0
            h.update(b"\0")
            h.update(np.ascontiguousarray(vec, dtype="<f8").tobytes())
        return h.hexdigest()

    def _entry_path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npz"

    def get(self, key: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
        path = self._entry_path(key)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["_meta_json"]))
                if meta.get("track") != self.track:
                    raise ValueError(
                        f"Cross-track cache entry mismatch for {key}: "
                        f"expected {self.track!r}, got {meta.get('track')!r}"
                    )
                arrays = {k: np.array(data[k], copy=True) for k in data.files if k != "_meta_json"}
                return meta, arrays
        except ValueError:
            raise
        except Exception:
            return None

    def put(self, key: str, meta: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> None:
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        full_meta = {"track": self.track, **meta}
        payload: dict[str, Any] = {"_meta_json": np.array(json.dumps(full_meta, sort_keys=True))}
        if arrays:
            payload.update(arrays)
        tmp = path.with_name(f".{key}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp.npz")
        try:
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, **payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


class QuantumOracle(ABC):
    """Unified capability-checked interface for energies, forces, and electronic descriptors."""

    name: str = "abstract"
    capabilities: OracleCapabilities

    def validate_molecule(self, mol: MoleculeInput) -> None:
        """Fail explicitly if ``mol`` falls outside this oracle's verified capability contract."""
        cap = self.capabilities
        if not cap.supports_open_shell and int(mol.uhf) > 0:
            raise ValueError(
                f"Oracle {cap.name!r} does not support open-shell systems (uhf={mol.uhf})."
            )
        if not cap.supports_charged and abs(float(mol.charge)) > 1.0e-6:
            raise ValueError(
                f"Oracle {cap.name!r} does not support net-charged systems (charge={mol.charge})."
            )
        unsupported = sorted(
            {int(z) for z in mol.atomic_numbers if int(z) not in cap.supported_elements}
        )
        if unsupported:
            raise ValueError(
                f"Oracle {cap.name!r} does not support atomic numbers {unsupported}."
            )

    @abstractmethod
    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        """Evaluate energies (and optionally forces/descriptors) in Hartree and Eh/bohr."""

    def evaluate_one(
        self,
        molecule: MoleculeInput,
        *,
        want_forces: bool = True,
    ) -> tuple[float, np.ndarray | None, bool, float]:
        res = self.evaluate_batch([molecule], want_forces=want_forces)
        f0 = res.forces_eh_bohr[0] if res.forces_eh_bohr is not None else None
        return (
            float(res.energies_eh[0]),
            f0,
            bool(res.converged[0]),
            float(res.s2_expectation[0]),
        )

    def verify_finite_difference(
        self,
        molecule: MoleculeInput,
        *,
        delta_bohr: float = 1.0e-4,
        max_components: int | None = None,
    ) -> dict[str, Any]:
        """Central finite-difference force parity check in atomic units (Eh/bohr)."""
        self.validate_molecule(molecule)
        e0, f0, conv0, s2 = self.evaluate_one(molecule, want_forces=True)
        if not conv0 or f0 is None:
            return {
                "oracle": self.name,
                "converged": False,
                "max_abs_err_eh_bohr": float("nan"),
                "rms_err_eh_bohr": float("nan"),
                "n_components": 0,
                "n_calls": 1,
            }
        delta_ang = float(delta_bohr) * ANGSTROM_PER_BOHR
        coords = np.asarray(molecule.coords_ang, dtype=np.float64)
        pairs: list[tuple[int, int]] = [
            (ia, ic) for ia in range(molecule.n_atoms) for ic in range(3)
        ]
        if max_components is not None and len(pairs) > max_components:
            pairs = pairs[:max_components]

        displaced: list[MoleculeInput] = []
        for ia, ic in pairs:
            rp, rm = coords.copy(), coords.copy()
            rp[ia, ic] += delta_ang
            rm[ia, ic] -= delta_ang
            displaced.append(MoleculeInput(molecule.atomic_numbers, rp, molecule.charge, molecule.uhf))
            displaced.append(MoleculeInput(molecule.atomic_numbers, rm, molecule.charge, molecule.uhf))

        res = self.evaluate_batch(displaced, want_forces=False)
        errs: list[float] = []
        for idx, (ia, ic) in enumerate(pairs):
            if not (bool(res.converged[2 * idx]) and bool(res.converged[2 * idx + 1])):
                return {
                    "oracle": self.name,
                    "converged": False,
                    "max_abs_err_eh_bohr": float("nan"),
                    "rms_err_eh_bohr": float("nan"),
                    "n_components": len(errs),
                    "n_calls": 1 + len(displaced),
                }
            ep = float(res.energies_eh[2 * idx])
            em = float(res.energies_eh[2 * idx + 1])
            f_fd = -(ep - em) / (2.0 * float(delta_bohr))
            errs.append(abs(float(f0[ia, ic]) - f_fd))

        err_arr = np.asarray(errs, dtype=np.float64)
        return {
            "oracle": self.name,
            "converged": True,
            "energy_eh": e0,
            "s2_expectation": s2,
            "delta_bohr": float(delta_bohr),
            "n_components": len(errs),
            "n_calls": 1 + len(displaced),
            "max_abs_err_eh_bohr": float(np.max(err_arr)) if len(err_arr) else 0.0,
            "rms_err_eh_bohr": float(np.sqrt(np.mean(err_arr * err_arr))) if len(err_arr) else 0.0,
        }


def _extract_tblite_wiberg(bo_raw: np.ndarray, n_atoms: int) -> np.ndarray:
    """Decode tblite's Fortran-ordered ``bond-orders`` array into symmetric ``(N, N)`` total Wiberg."""
    flat = np.asarray(bo_raw, dtype=np.float64).ravel()
    if flat.size >= n_atoms * n_atoms:
        mat = flat[: n_atoms * n_atoms].reshape(n_atoms, n_atoms)
        mat = 0.5 * (mat + mat.T)
        np.fill_diagonal(mat, 0.0)
        return mat
    return np.zeros((n_atoms, n_atoms), dtype=np.float64)


def compute_s2_from_density_overlap(
    p_alpha: np.ndarray,
    p_beta: np.ndarray,
    overlap: np.ndarray,
) -> tuple[float, float, float]:
    """Compute unrestricted ``<S^2> = S_z(S_z + 1) + N_beta - Tr(P_alpha S P_beta S)``.

    Uses ``N_alpha = Tr(P_alpha S)``, ``N_beta = Tr(P_beta S)``, and
    ``S_z = 0.5 * (N_alpha - N_beta)``, so the expression is strictly symmetric under
    ``alpha <-> beta`` exchange and exact for arbitrary non-orthogonal AO overlaps ``S``.

    Returns ``(s2, n_alpha, n_beta)``.
    """
    pa = np.asarray(p_alpha, dtype=np.float64)
    pb = np.asarray(p_beta, dtype=np.float64)
    s_mat = np.asarray(overlap, dtype=np.float64)
    if (
        pa.ndim != 2
        or pb.ndim != 2
        or s_mat.ndim != 2
        or not (pa.shape == pb.shape == s_mat.shape)
        or pa.shape[0] != pa.shape[1]
    ):
        raise ValueError(
            f"Expected matching square (nao, nao) matrices, got "
            f"P_alpha={pa.shape}, P_beta={pb.shape}, S={s_mat.shape}."
        )
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)) and np.all(np.isfinite(s_mat))):
        raise ValueError("Non-finite values in density or overlap matrix.")
    pa_s = pa @ s_mat
    pb_s = pb @ s_mat
    n_alpha = float(np.trace(pa_s))
    n_beta = float(np.trace(pb_s))
    sz = 0.5 * (n_alpha - n_beta)
    tr_cross = float(np.einsum("ij,ji->", pa_s, pb_s))
    s2 = sz * (sz + 1.0) + n_beta - tr_cross
    return float(s2), n_alpha, n_beta


def compute_tblite_s2(
    res_dict: dict[str, Any],
    uhf: int,
) -> tuple[float | None, str | None]:
    """Extract real ``<S^2>`` from ``tblite`` ``Result.dict()`` (verified on tblite 0.7.0).

    In ``tblite`` with ``calc.set("save-integrals", 1)`` and ``calc.add("spin-polarization", 1.0)``,
    ``res_dict["density-matrix"]`` has shape ``(2, nao, nao)`` with ``P[0] = P_alpha`` and
    ``P[1] = P_beta``, and ``res_dict["overlap-matrix"]`` has shape ``(nao, nao)``.

    NEVER silently substitutes ideal ``exact_s2`` on open-shell (``uhf > 0``) molecules:
    returns ``(None, warning_message)`` if spin-resolved density or overlap is unavailable.
    """
    dm_raw = res_dict.get("density-matrix")
    s_raw = res_dict.get("overlap-matrix")
    dm = np.asarray(dm_raw, dtype=np.float64) if dm_raw is not None else None
    s_mat = np.asarray(s_raw, dtype=np.float64) if s_raw is not None else None

    if dm is not None and dm.ndim == 3 and dm.shape[0] == 2:
        if s_mat is None or s_mat.ndim != 2 or s_mat.shape != dm.shape[1:]:
            if int(uhf) == 0:
                return 0.0, None
            return None, (
                "tblite result missing matching 'overlap-matrix' "
                "(set calc.set('save-integrals', 1)); cannot compute real <S^2>."
            )
        try:
            s2, n_alpha, n_beta = compute_s2_from_density_overlap(dm[0], dm[1], s_mat)
        except ValueError as exc:
            if int(uhf) == 0:
                return 0.0, None
            return None, f"tblite <S^2> computation failed: {exc}"
        if not np.isfinite(s2):
            return None, "tblite <S^2> evaluated to non-finite value."
        warn: str | None = None
        if abs((n_alpha - n_beta) - float(uhf)) > 1.0e-2:
            warn = (
                f"tblite electron spin-excess mismatch: Tr((P_a - P_b) S)={n_alpha - n_beta:.4f} "
                f"vs expected uhf={int(uhf)} (N_a={n_alpha:.4f}, N_b={n_beta:.4f})."
            )
        return float(s2), warn

    if int(uhf) == 0:
        return 0.0, None
    return None, (
        "tblite open-shell result missing spin-resolved 'density-matrix' of shape (2, nao, nao) "
        "(ensure spin-polarization is enabled); cannot compute real <S^2>."
    )


def _extract_tblite_spin_pop(
    atomic_numbers: np.ndarray,
    res_dict: dict[str, Any],
    uhf: int,
) -> np.ndarray:
    """Compute exact Mulliken atomic spin populations ``s_i = sum_{mu in i} ((P_a - P_b) S)_{mu,mu}``."""
    n_at = len(atomic_numbers)
    if int(uhf) == 0:
        return np.zeros(n_at, dtype=np.float64)
    dm_raw = res_dict.get("density-matrix")
    if dm_raw is None:
        return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)
    dm = np.asarray(dm_raw, dtype=np.float64)
    if dm.ndim != 3 or dm.shape[0] != 2:
        return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)

    norb = dm.shape[1]
    counts = [_GFN2_NORB_BY_Z.get(int(z), -1) for z in atomic_numbers]
    if any(c < 0 for c in counts) or sum(counts) != norb:
        return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)
    try:
        s_raw = res_dict.get("overlap-matrix")
        if s_raw is not None:
            s_mat = np.asarray(s_raw, dtype=np.float64)
            if s_mat.shape != (norb, norb):
                raise ValueError("overlap-matrix shape mismatch")
        else:
            coeffs_raw = res_dict.get("orbital-coefficients")
            coeffs = np.asarray(coeffs_raw, dtype=np.float64)
            if coeffs.ndim != 3:
                return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)
            gram = coeffs[0] @ coeffs[0].T
            s_mat = np.linalg.pinv(gram, rcond=1.0e-10)
        diag_spin = np.einsum("ij,ji->i", dm[0] - dm[1], s_mat)
        out = np.zeros(n_at, dtype=np.float64)
        cursor = 0
        for i, cnt in enumerate(counts):
            out[i] = float(np.sum(diag_spin[cursor : cursor + cnt]))
            cursor += cnt
        return out
    except Exception:
        return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)


class TbliteGFN2Oracle(QuantumOracle):
    """Spin-polarized ``tblite`` GFN2-xTB oracle with Mulliken charge, spin, and Wiberg outputs.

    Note: On high-core nodes, always pin ``OMP_NUM_THREADS=1`` and parallelize across molecules
    via multiprocessing to avoid OpenMP barrier contention (~6,000x speedup on 192-CPU nodes).
    """

    name = "tblite_gfn2_xtb"
    capabilities = OracleCapabilities(
        name="tblite_gfn2_xtb",
        supported_elements=PERIODIC_TABLE_ELEMENTS,
        supports_open_shell=True,
        supports_charged=True,
        supports_electronic_features=True,
        variational_forces=True,
        fd_verified_max_err_eh_bohr=1.0e-6,
        is_non_circular_auditor=False,
        engine_track="semiempirical",
    )

    def __init__(
        self,
        *,
        method: str = "GFN2-xTB",
        accuracy: float = 0.1,
        max_iter: int = 250,
        spin_polarization: bool = True,
        electronic_temperature_k: float = 300.0,
        strict_s2: bool = False,
    ) -> None:
        self.method = str(method)
        self.accuracy = float(accuracy)
        self.max_iter = int(max_iter)
        self.spin_polarization = bool(spin_polarization)
        self.electronic_temperature_k = float(electronic_temperature_k)
        self.strict_s2 = bool(strict_s2)
        self.total_calls = 0

    def _eval_one_raw(
        self, mol: MoleculeInput, want_forces: bool
    ) -> tuple[
        float,
        np.ndarray | None,
        bool,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        str | None,
        str | None,
    ]:
        from tblite.interface import Calculator

        self.validate_molecule(mol)
        z = np.asarray(mol.atomic_numbers, dtype=np.int32)
        pos_b = np.asarray(mol.coords_ang, dtype=np.float64).reshape(-1, 3) * BOHR_PER_ANGSTROM
        n_at = mol.n_atoms
        s2_strict_exc: RuntimeError | None = None
        try:
            calc = Calculator(
                self.method,
                z,
                pos_b,
                charge=float(mol.charge),
                uhf=int(mol.uhf),
            )
            calc.set("verbosity", 0)
            calc.set("accuracy", self.accuracy)
            calc.set("max-iter", self.max_iter)
            # tblite expects electronic temperature in Hartree (atomic units), not Kelvin.
            calc.set("temperature", self.electronic_temperature_k * 3.1668115634556e-6)
            if int(mol.uhf) > 0:
                # Required in tblite 0.7.0 so res.dict() exposes 'overlap-matrix' for real <S^2>.
                calc.set("save-integrals", 1)
                if self.spin_polarization:
                    calc.add("spin-polarization", 1.0)
            res = calc.singlepoint()
            d = res.dict()
            e_val = float(d["energy"])
            grad = np.asarray(d["gradient"], dtype=np.float64).reshape(n_at, 3)
            forces = -grad if want_forces else None
            ok = bool(np.isfinite(e_val)) and (
                (not want_forces) or (forces is not None and bool(np.all(np.isfinite(forces))))
            )
            q_at = np.asarray(d["charges"], dtype=np.float64).reshape(n_at)
            s_at = _extract_tblite_spin_pop(z, d, int(mol.uhf))
            w_mat = _extract_tblite_wiberg(d["bond-orders"], n_at)
            w_val = w_mat.sum(axis=1)
            s2_opt: float | None = None
            s2_warn: str | None = None
            if ok:
                s2_opt, s2_warn = compute_tblite_s2(d, int(mol.uhf))
                if s2_opt is None:
                    msg = f"TbliteGFN2Oracle: {s2_warn} (recording s2=NaN; never substituting exact_s2)."
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)
                    if self.strict_s2:
                        s2_strict_exc = RuntimeError(msg)
                    s2_val = float("nan")
                else:
                    if s2_warn is not None:
                        warnings.warn(f"TbliteGFN2Oracle: {s2_warn}", RuntimeWarning, stacklevel=2)
                    s2_val = float(s2_opt)
            else:
                s2_val = float("nan")
            if s2_strict_exc is not None:
                raise s2_strict_exc
            return e_val, forces, ok, s2_val, q_at, s_at, w_val, w_mat, s2_warn, None
        except Exception as exc:
            if s2_strict_exc is not None and exc is s2_strict_exc:
                raise
            nan_f = np.full((n_at, 3), np.nan, dtype=np.float64) if want_forces else None
            zeros_n = np.zeros(n_at, dtype=np.float64)
            zeros_nn = np.zeros((n_at, n_at), dtype=np.float64)
            return (
                float("nan"),
                nan_f,
                False,
                float("nan"),
                zeros_n,
                zeros_n,
                zeros_n,
                zeros_nn,
                None,
                f"{type(exc).__name__}: {exc}",
            )

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        n = len(molecules)
        if n == 0:
            return OracleBatchResult(
                energies_eh=np.zeros(0, dtype=np.float64),
                forces_eh_bohr=[] if want_forces else None,
                converged=np.zeros(0, dtype=bool),
                s2_expectation=np.zeros(0, dtype=np.float64),
                q_atomic=[],
                s_atomic=[],
                wiberg_val=[],
                wiberg_mat=[],
                calls_consumed=0,
                exact_s2=np.zeros(0, dtype=np.float64),
                spin_contamination=np.zeros(0, dtype=np.float64),
                s2_warnings=[],
                errors=[],
            )

        rows = [self._eval_one_raw(m, want_forces) for m in molecules]
        self.total_calls += n
        s2_arr = np.array([r[3] for r in rows], dtype=np.float64)
        exact_arr = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        return OracleBatchResult(
            energies_eh=np.array([r[0] for r in rows], dtype=np.float64),
            forces_eh_bohr=[r[1] for r in rows] if want_forces else None,  # type: ignore[misc]
            converged=np.array([r[2] for r in rows], dtype=bool),
            s2_expectation=s2_arr,
            q_atomic=[r[4] for r in rows],
            s_atomic=[r[5] for r in rows],
            wiberg_val=[r[6] for r in rows],
            wiberg_mat=[r[7] for r in rows],
            calls_consumed=n,
            exact_s2=exact_arr,
            spin_contamination=s2_arr - exact_arr,
            s2_warnings=[r[8] for r in rows],
            errors=[r[9] for r in rows],
        )


class AIMNet2Oracle(QuantumOracle):
    """Capability-gated AIMNet2 oracle (strictly closed-shell only unless NSE-qualified)."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        variant: str = "aimnet2_wb97m_d3",
        aimnet_python: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"AIMNet2 model not found at {self.model_path}")
        self.variant = str(variant)
        self.name = self.variant
        self.aimnet_python = Path(aimnet_python) if aimnet_python is not None else None
        if variant == "aimnet2_rxn":
            self.capabilities = OracleCapabilities(
                name=variant,
                supported_elements=AIMNET2_RXN_ELEMENTS,
                supports_open_shell=False,
                supports_charged=False,
                supports_electronic_features=False,
                variational_forces=True,
                is_non_circular_auditor=False,
                engine_track="mlip",
            )
        elif variant == "aimnet2_wb97m_d3":
            self.capabilities = OracleCapabilities(
                name=variant,
                supported_elements=AIMNET2_WB97M_ELEMENTS,
                supports_open_shell=False,
                supports_charged=True,
                supports_electronic_features=False,
                variational_forces=True,
                is_non_circular_auditor=False,
                engine_track="mlip",
            )
        else:
            raise ValueError(
                f"Unsupported AIMNet2 variant {variant!r}; expected 'aimnet2_wb97m_d3' or 'aimnet2_rxn'."
            )
        self._calc: Any = None
        self._proc: subprocess.Popen[str] | None = None
        self.total_calls = 0

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None

    def __del__(self) -> None:
        self.close()

    def _can_run_in_process(self) -> bool:
        try:
            importlib.import_module("aimnet.calculators")
            return True
        except Exception:
            return False

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        for mol in molecules:
            self.validate_molecule(mol)
        n = len(molecules)
        if n == 0:
            return OracleBatchResult(
                energies_eh=np.zeros(0, dtype=np.float64),
                forces_eh_bohr=[] if want_forces else None,
                converged=np.zeros(0, dtype=bool),
                s2_expectation=np.zeros(0, dtype=np.float64),
                calls_consumed=0,
            )
        self.total_calls += n
        if self._can_run_in_process():
            return self._eval_in_process(molecules, want_forces=want_forces)
        if self.aimnet_python is None or not self.aimnet_python.exists():
            raise RuntimeError(
                f"aimnet package not importable in {sys.executable} and aimnet_python is not set."
            )
        return self._eval_subprocess(molecules, want_forces=want_forces)

    def _eval_in_process(
        self, molecules: list[MoleculeInput], *, want_forces: bool
    ) -> OracleBatchResult:
        from aimnet.calculators import AIMNet2Calculator

        if self._calc is None:
            self._calc = AIMNet2Calculator(str(self.model_path))

        energies = np.full(len(molecules), np.nan, dtype=np.float64)
        conv = np.zeros(len(molecules), dtype=bool)
        s2 = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        forces_out: list[np.ndarray] | None = [] if want_forces else None
        q_list: list[np.ndarray] = []
        errors: list[str | None] = [None] * len(molecules)

        for i, mol in enumerate(molecules):
            try:
                res = self._calc(
                    {
                        "coord": np.asarray(mol.coords_ang, dtype=np.float64),
                        "numbers": np.asarray(mol.atomic_numbers, dtype=np.int64),
                        "charge": float(mol.charge),
                        "mult": float(mol.multiplicity),
                    },
                    forces=want_forces,
                )
                e_raw = res["energy"]
                e_ev = float(e_raw.detach().item()) if hasattr(e_raw, "detach") else float(e_raw)
                e_ha = e_ev * EV_TO_HARTREE
                energies[i] = e_ha
                q_raw = res["charges"]
                q_np = q_raw.detach().cpu().numpy() if hasattr(q_raw, "detach") else np.asarray(q_raw)
                q_list.append(np.asarray(q_np, dtype=np.float64).reshape(mol.n_atoms))
                ok = bool(np.isfinite(e_ha))
                if not ok:
                    errors[i] = "nonfinite_energy"
                if want_forces and forces_out is not None:
                    f_raw = res["forces"]
                    f_np = f_raw.detach().cpu().numpy() if hasattr(f_raw, "detach") else np.asarray(f_raw)
                    f_ha_b = (
                        np.asarray(f_np, dtype=np.float64).reshape(mol.n_atoms, 3)
                        * EV_ANG_TO_EH_BOHR
                    )
                    f_ok = bool(np.all(np.isfinite(f_ha_b)))
                    if not f_ok and errors[i] is None:
                        errors[i] = "nonfinite_forces"
                    ok = ok and f_ok
                    forces_out.append(f_ha_b)
                conv[i] = ok
            except Exception as exc:
                conv[i] = False
                errors[i] = f"{type(exc).__name__}: {exc}"
                q_list.append(np.zeros(mol.n_atoms, dtype=np.float64))
                if want_forces and forces_out is not None:
                    forces_out.append(np.full((mol.n_atoms, 3), np.nan, dtype=np.float64))

        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            q_atomic=q_list,
            calls_consumed=len(molecules),
            errors=errors,
        )

    def _ensure_worker_proc(self) -> subprocess.Popen[str]:
        assert self.aimnet_python is not None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        worker = "\n".join(
            [
                "import contextlib, json, sys, numpy as np, torch",
                "torch.set_num_threads(1)",
                "model_path = sys.argv[1]",
                "with contextlib.redirect_stdout(sys.stderr):",
                "    from aimnet.calculators import AIMNet2Calculator",
                "    calc = AIMNet2Calculator(model_path)",
                "for line in sys.stdin:",
                "    line = line.strip()",
                "    if not line:",
                "        continue",
                "    req = json.loads(line)",
                "    out = []",
                "    with contextlib.redirect_stdout(sys.stderr):",
                "        for m in req['molecules']:",
                "            try:",
                "                r = calc(",
                "                    {",
                "                        'coord': np.asarray(m['coords_ang'], dtype=np.float64),",
                "                        'numbers': np.asarray(m['z'], dtype=np.int64),",
                "                        'charge': float(m['charge']),",
                "                        'mult': float(m['mult']),",
                "                    },",
                "                    forces=req['want_forces'],",
                "                )",
                "                e_val = r['energy']",
                "                e_ev = float(e_val.detach().item()) if hasattr(e_val, 'detach') else float(e_val)",
                "                q_raw = r['charges']",
                "                q_np = q_raw.detach().cpu().numpy() if hasattr(q_raw, 'detach') else np.asarray(q_raw)",
                "                f_list = None",
                "                if req['want_forces']:",
                "                    f_raw = r['forces']",
                "                    f_np = f_raw.detach().cpu().numpy() if hasattr(f_raw, 'detach') else np.asarray(f_raw)",
                "                    f_list = np.asarray(f_np, dtype=np.float64).tolist()",
                "                out.append({'ok': True, 'energy_ev': e_ev, 'charges': np.asarray(q_np, dtype=np.float64).tolist(), 'forces_ev_ang': f_list})",
                "            except Exception:",
                "                out.append({'ok': False, 'energy_ev': None, 'charges': None, 'forces_ev_ang': None})",
                "    sys.stdout.write(json.dumps(out) + '\\n')",
                "    sys.stdout.flush()",
            ]
        )
        sub_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        self._proc = subprocess.Popen(
            [str(self.aimnet_python), "-u", "-c", worker, str(self.model_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=sub_env,
        )
        return self._proc

    def _eval_subprocess(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool,
    ) -> OracleBatchResult:
        payload = {
            "want_forces": want_forces,
            "molecules": [
                {
                    "z": np.asarray(m.atomic_numbers, dtype=np.int64).tolist(),
                    "coords_ang": np.asarray(m.coords_ang, dtype=np.float64).tolist(),
                    "charge": float(m.charge),
                    "mult": float(m.multiplicity),
                }
                for m in molecules
            ],
        }
        proc = self._ensure_worker_proc()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        if not resp_line:
            self.close()
            raise RuntimeError("Persistent AIMNet2 worker exited unexpectedly.")
        rows = json.loads(resp_line)
        energies = np.full(len(molecules), np.nan, dtype=np.float64)
        conv = np.zeros(len(molecules), dtype=bool)
        forces_out: list[np.ndarray] | None = [] if want_forces else None
        q_list: list[np.ndarray] = []
        for i, row in enumerate(rows):
            n_at = molecules[i].n_atoms
            if row["ok"] and row["energy_ev"] is not None:
                e_ha = float(row["energy_ev"]) * EV_TO_HARTREE
                energies[i] = e_ha
                q_list.append(np.asarray(row["charges"], dtype=np.float64).reshape(n_at))
                ok = bool(np.isfinite(e_ha))
                if want_forces and forces_out is not None:
                    f_ha_b = (
                        np.asarray(row["forces_ev_ang"], dtype=np.float64).reshape(n_at, 3)
                        * EV_ANG_TO_EH_BOHR
                    )
                    ok = ok and bool(np.all(np.isfinite(f_ha_b)))
                    forces_out.append(f_ha_b)
                conv[i] = ok
            else:
                q_list.append(np.zeros(n_at, dtype=np.float64))
                if want_forces and forces_out is not None:
                    forces_out.append(np.full((n_at, 3), np.nan, dtype=np.float64))
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=np.array([m.exact_s2 for m in molecules], dtype=np.float64),
            q_atomic=q_list,
            calls_consumed=len(molecules),
        )


class PySCFDftOracle(QuantumOracle):
    """Independent non-circular black-box hybrid-DFT auditor (Track A: PySCF / GPU4PySCF).

    NEVER permitted in RLVR training, hyperparameter selection, or early stopping.
    Strictly isolated from Track B (``GenerativeQCOracle``) with its own deduplication
    cache directory, fail-closed budget enforcement, and zero cross-engine fallback.
    """

    engine_track: str = "gpu4pyscf"

    def __init__(
        self,
        *,
        xc: str = "wb97x",
        basis: str = "def2-svp",
        grid_level: int = 2,
        use_gpu: bool = True,
        conv_tol: float = 1.0e-8,
        max_cycle: int = 120,
        qc_python: str | Path | None = None,
        cache_dir: str | Path | None = None,
        max_calls: int | None = None,
        max_hessian_calls: int | None = None,
        hessian_call_weight: int = 1,
        hessian_grid_response: bool = True,
        density_fit: bool = False,
    ) -> None:
        if max_calls is not None and int(max_calls) < 0:
            raise ValueError(f"max_calls must be >= 0, got {max_calls}")
        if max_hessian_calls is not None and int(max_hessian_calls) < 0:
            raise ValueError(f"max_hessian_calls must be >= 0, got {max_hessian_calls}")
        if int(hessian_call_weight) < 1:
            raise ValueError(f"hessian_call_weight must be >= 1, got {hessian_call_weight}")

        self.xc = str(xc)
        self.basis = str(basis)
        self.grid_level = int(grid_level)
        self.use_gpu = bool(use_gpu)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.max_calls = int(max_calls) if max_calls is not None else None
        self.max_hessian_calls = int(max_hessian_calls) if max_hessian_calls is not None else None
        self.hessian_call_weight = int(hessian_call_weight)
        self.hessian_grid_response = bool(hessian_grid_response)
        self.density_fit = bool(density_fit)
        env_py = os.environ.get("RXNRLVR_QC_PYTHON") or os.environ.get("XTBFLOW_QC_PYTHON")
        self.qc_python = (
            Path(qc_python)
            if qc_python is not None
            else (Path(env_py) if env_py else None)
        )
        env_cache = os.environ.get("RXNRLVR_PYSCF_CACHE_DIR")
        resolved_cache = cache_dir if cache_dir is not None else env_cache
        self.cache_dir = Path(resolved_cache) if resolved_cache else None
        self.name = f"pyscf_{'gpu' if use_gpu else 'cpu'}_{xc}_{basis}"
        self._cache: OracleDiskCache | None = (
            OracleDiskCache(self.cache_dir, track=self.engine_track, namespace=self.name)
            if self.cache_dir is not None
            else None
        )
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=PERIODIC_TABLE_ELEMENTS,
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            supports_analytic_hessian=True,
            supports_analytic_hvp=False,
            engine_track=self.engine_track,
        )
        self.total_calls = 0
        self.n_energy_calls = 0
        self.n_force_calls = 0
        self.n_hessian_calls = 0
        self.n_hvp_calls = 0
        self.n_cache_hits = 0
        self.n_failures = 0
        self.sp_gpu_sec = 0.0
        self.hessian_gpu_sec = 0.0
        self.hvp_gpu_sec = 0.0
        self.cold_call_sec: float | None = None
        self.warm_call_secs: list[float] = []
        self.last_error: str | None = None

    def _method_signature(self, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        sig: dict[str, Any] = {
            "engine": "pyscf_gpu4pyscf",
            "xc": self.xc.lower(),
            "basis": self.basis.lower(),
            "grid_level": self.grid_level,
            "use_gpu": self.use_gpu,
            "conv_tol": self.conv_tol,
            "max_cycle": self.max_cycle,
            "density_fit": self.density_fit,
        }
        if extra:
            sig.update(extra)
        return sig

    def _check_budget(self, add_calls: int, *, add_hessian: int = 0) -> None:
        if self.max_calls is not None and self.total_calls + add_calls > self.max_calls:
            raise OracleBudgetExceededError(
                f"Track A ({self.name}) DFT call budget exceeded: "
                f"used={self.total_calls}, requested={add_calls}, cap={self.max_calls}."
            )
        if (
            self.max_hessian_calls is not None
            and add_hessian > 0
            and self.n_hessian_calls + add_hessian > self.max_hessian_calls
        ):
            raise OracleBudgetExceededError(
                f"Track A ({self.name}) analytic Hessian budget exceeded: "
                f"used={self.n_hessian_calls}, requested={add_hessian}, cap={self.max_hessian_calls}."
            )

    def _sync_cuda_if_needed(self) -> None:
        if not self.use_gpu:
            return
        cupy_mod = sys.modules.get("cupy")
        if cupy_mod is not None:
            try:
                cupy_mod.cuda.Stream.null.synchronize()
            except Exception:
                pass

    def _record_sp_timing(self, elapsed: float, n_items: int) -> None:
        self.sp_gpu_sec += float(elapsed)
        if n_items <= 0:
            return
        per_item = float(elapsed) / float(n_items)
        if self.cold_call_sec is None:
            self.cold_call_sec = per_item
            if n_items > 1:
                self.warm_call_secs.extend([per_item] * (n_items - 1))
        else:
            self.warm_call_secs.extend([per_item] * n_items)

    def get_accounting(self) -> dict[str, Any]:
        return {
            "engine_track": self.engine_track,
            "engine_name": self.name,
            "total_calls": int(self.total_calls),
            "n_energy_calls": int(self.n_energy_calls),
            "n_force_calls": int(self.n_force_calls),
            "n_hessian_calls": int(self.n_hessian_calls),
            "n_hvp_calls": int(self.n_hvp_calls),
            "hessian_call_weight": int(self.hessian_call_weight),
            "n_cache_hits": int(self.n_cache_hits),
            "n_failures": int(self.n_failures),
            "sp_gpu_sec": round(float(self.sp_gpu_sec), 6),
            "hessian_gpu_sec": round(float(self.hessian_gpu_sec), 6),
            "hvp_gpu_sec": round(float(self.hvp_gpu_sec), 6),
            "total_gpu_sec": round(float(self.sp_gpu_sec + self.hessian_gpu_sec + self.hvp_gpu_sec), 6),
            "cold_call_sec": round(float(self.cold_call_sec), 6) if self.cold_call_sec is not None else None,
            "warm_call_sec_mean": (
                round(float(np.mean(self.warm_call_secs)), 6) if self.warm_call_secs else None
            ),
            "max_calls": self.max_calls,
            "max_hessian_calls": self.max_hessian_calls,
            "remaining_calls": (self.max_calls - self.total_calls) if self.max_calls is not None else None,
        }

    def get_provenance(self) -> dict[str, Any]:
        versions: dict[str, str | None] = {"pyscf": None, "gpu4pyscf": None, "cupy": None}
        for pkg in ("pyscf", "gpu4pyscf", "cupy"):
            mod = sys.modules.get(pkg)
            if mod is None and self._can_run_in_process():
                try:
                    mod = importlib.import_module(pkg)
                except Exception:
                    mod = None
            if mod is not None:
                versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        return {
            "engine_track": self.engine_track,
            "engine_name": self.name,
            "method": f"{self.xc}/{self.basis}",
            "xc": self.xc,
            "basis": self.basis,
            "grid_level": self.grid_level,
            "use_gpu": self.use_gpu,
            "conv_tol": self.conv_tol,
            "max_cycle": self.max_cycle,
            "density_fit": self.density_fit,
            "hessian_grid_response": self.hessian_grid_response,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
            "versions": versions,
            "cross_fallback_allowed": False,
        }

    def validate_molecule(self, mol: MoleculeInput) -> None:
        super().validate_molecule(mol)
        q_f = float(mol.charge)
        q_i = int(round(q_f))
        if abs(q_f - float(q_i)) > 1.0e-6:
            raise ValueError(f"PySCFDftOracle requires integer charge, got {mol.charge!r}.")

    def _can_run_in_process(self) -> bool:
        try:
            importlib.import_module("pyscf")
            if self.use_gpu:
                importlib.import_module("gpu4pyscf")
            return True
        except Exception:
            return False

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        for mol in molecules:
            self.validate_molecule(mol)
        n = len(molecules)
        if n == 0:
            return OracleBatchResult(
                energies_eh=np.zeros(0, dtype=np.float64),
                forces_eh_bohr=[] if want_forces else None,
                converged=np.zeros(0, dtype=bool),
                s2_expectation=np.zeros(0, dtype=np.float64),
                calls_consumed=0,
                exact_s2=np.zeros(0, dtype=np.float64),
                spin_contamination=np.zeros(0, dtype=np.float64),
                errors=[],
                cache_hits=0,
                gpu_sec=0.0,
            )

        energies = np.full(n, np.nan, dtype=np.float64)
        conv = np.zeros(n, dtype=bool)
        s2 = np.full(n, np.nan, dtype=np.float64)
        exact_arr = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        forces_out: list[np.ndarray] | None = (
            [np.full((m.n_atoms, 3), np.nan, dtype=np.float64) for m in molecules]
            if want_forces
            else None
        )
        errors: list[str | None] = [None] * n

        sig = self._method_signature()
        uncached_idxs: list[int] = []
        cache_keys: dict[int, str] = {}
        hits = 0
        for i, mol in enumerate(molecules):
            if self._cache is not None:
                k_f = self._cache.make_key("sp_f", sig, mol)
                k_e = self._cache.make_key("sp", sig, mol)
                hit = self._cache.get(k_f)
                if hit is None and not want_forces:
                    hit = self._cache.get(k_e)
                if hit is not None:
                    meta, arrs = hit
                    if (not want_forces) or ("forces" in arrs):
                        energies[i] = float(meta["energy_eh"])
                        s2_raw = meta.get("s2_expectation")
                        s2[i] = float(s2_raw) if s2_raw is not None else float("nan")
                        if want_forces and forces_out is not None:
                            forces_out[i] = np.asarray(arrs["forces"], dtype=np.float64).reshape(
                                mol.n_atoms, 3
                            )
                        conv[i] = True
                        hits += 1
                        continue
                cache_keys[i] = k_f if want_forces else k_e
            uncached_idxs.append(i)

        self.n_cache_hits += hits
        n_miss = len(uncached_idxs)
        elapsed = 0.0
        if n_miss > 0:
            self._check_budget(n_miss)
            miss_mols = [molecules[i] for i in uncached_idxs]
            in_proc = self._can_run_in_process()
            if (not in_proc) and (self.qc_python is None or not self.qc_python.exists()):
                raise RuntimeError(
                    "PySCF/GPU4PySCF not importable in current interpreter; set RXNRLVR_QC_PYTHON "
                    "or pass qc_python pointing to the QC environment."
                )
            self.total_calls += n_miss
            if want_forces:
                self.n_force_calls += n_miss
            else:
                self.n_energy_calls += n_miss
            t0 = time.perf_counter()
            if in_proc:
                sub = self._eval_in_process(miss_mols, want_forces=want_forces)
                self._sync_cuda_if_needed()
            else:
                sub = self._eval_subprocess(miss_mols, want_forces=want_forces, _count_failures=False)
            elapsed = time.perf_counter() - t0
            self._record_sp_timing(elapsed, n_miss)

            for k, orig_i in enumerate(uncached_idxs):
                energies[orig_i] = float(sub.energies_eh[k])
                ok_k = bool(sub.converged[k])
                conv[orig_i] = ok_k
                s2[orig_i] = float(sub.s2_expectation[k])
                if sub.errors is not None:
                    errors[orig_i] = sub.errors[k]
                if want_forces and forces_out is not None and sub.forces_eh_bohr is not None:
                    forces_out[orig_i] = sub.forces_eh_bohr[k]
                if not ok_k:
                    self.n_failures += 1
                    if errors[orig_i]:
                        self.last_error = errors[orig_i]
                elif self._cache is not None and orig_i in cache_keys:
                    arr_payload: dict[str, np.ndarray] = {}
                    if want_forces and forces_out is not None:
                        arr_payload["forces"] = forces_out[orig_i]
                    self._cache.put(
                        cache_keys[orig_i],
                        {
                            "energy_eh": float(energies[orig_i]),
                            "s2_expectation": float(s2[orig_i]) if np.isfinite(s2[orig_i]) else None,
                            "want_forces": want_forces,
                        },
                        arr_payload,
                    )

        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            calls_consumed=n_miss,
            exact_s2=exact_arr,
            spin_contamination=s2 - exact_arr,
            errors=errors,
            cache_hits=hits,
            gpu_sec=elapsed,
        )

    def _eval_in_process(
        self, molecules: list[MoleculeInput], *, want_forces: bool
    ) -> OracleBatchResult:
        from pyscf import dft as cpu_dft
        from pyscf import gto

        gpu_rks = gpu_uks = None
        if self.use_gpu:
            from gpu4pyscf.dft import rks as gpu_rks_mod
            from gpu4pyscf.dft import uks as gpu_uks_mod

            gpu_rks, gpu_uks = gpu_rks_mod.RKS, gpu_uks_mod.UKS

        energies = np.full(len(molecules), np.nan, dtype=np.float64)
        conv = np.zeros(len(molecules), dtype=bool)
        s2 = np.array([0.0 if m.uhf == 0 else np.nan for m in molecules], dtype=np.float64)
        forces_out: list[np.ndarray] | None = [] if want_forces else None
        errors: list[str | None] = [None] * len(molecules)

        for i, mol_in in enumerate(molecules):
            n_at = mol_in.n_atoms
            try:
                atom_spec = [
                    (Z_TO_SYMBOL[int(z)], tuple(float(v) for v in xyz))
                    for z, xyz in zip(mol_in.atomic_numbers, mol_in.coords_ang, strict=True)
                ]
                mol = gto.M(
                    atom=atom_spec,
                    basis=self.basis,
                    charge=int(round(mol_in.charge)),
                    spin=int(mol_in.uhf),
                    verbose=0,
                )
                if self.use_gpu and gpu_rks is not None and gpu_uks is not None:
                    mf = gpu_uks(mol, xc=self.xc) if mol_in.uhf > 0 else gpu_rks(mol, xc=self.xc)
                else:
                    mf = cpu_dft.UKS(mol) if mol_in.uhf > 0 else cpu_dft.RKS(mol)
                    mf.xc = self.xc
                if self.density_fit:
                    mf = mf.density_fit()
                mf.grids.level = self.grid_level
                mf.conv_tol = self.conv_tol
                mf.max_cycle = self.max_cycle
                e_val = float(_to_numpy_f64(mf.kernel()).item())
                ok = bool(mf.converged) and bool(np.isfinite(e_val))
                energies[i] = e_val
                if not ok:
                    errors[i] = "scf_not_converged"
                if mol_in.uhf > 0 and ok:
                    s2_val = float(_to_numpy_f64(mf.spin_square()[0]).item())
                    s2[i] = s2_val
                elif not ok:
                    s2[i] = float("nan")
                if want_forces and forces_out is not None:
                    if ok:
                        g_ha_b = _to_numpy_f64(mf.nuc_grad_method().kernel()).reshape(n_at, 3)
                        f_ha_b = -g_ha_b
                        ok = ok and bool(np.all(np.isfinite(f_ha_b)))
                        if not ok:
                            errors[i] = "nonfinite_gradient"
                        forces_out.append(f_ha_b)
                    else:
                        forces_out.append(np.full((n_at, 3), np.nan, dtype=np.float64))
                conv[i] = ok
            except Exception as exc:
                conv[i] = False
                s2[i] = float("nan")
                errors[i] = f"{type(exc).__name__}: {exc}"
                if want_forces and forces_out is not None:
                    forces_out.append(np.full((n_at, 3), np.nan, dtype=np.float64))

        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            calls_consumed=len(molecules),
            errors=errors,
        )

    def _eval_subprocess(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool,
        _count_failures: bool = True,
    ) -> OracleBatchResult:
        assert self.qc_python is not None
        payload = {
            "xc": self.xc,
            "basis": self.basis,
            "grid_level": self.grid_level,
            "use_gpu": self.use_gpu,
            "conv_tol": self.conv_tol,
            "max_cycle": self.max_cycle,
            "density_fit": self.density_fit,
            "want_forces": want_forces,
            "molecules": [
                {
                    "symbols": [Z_TO_SYMBOL[int(z)] for z in m.atomic_numbers],
                    "coords_ang": np.asarray(m.coords_ang, dtype=np.float64).tolist(),
                    "charge": int(round(m.charge)),
                    "uhf": int(m.uhf),
                }
                for m in molecules
            ],
        }
        worker = "\n".join(
            [
                "import contextlib, json, sys, numpy as np",
                "def _np(x):",
                "    return np.asarray(x.get() if hasattr(x, 'get') else x, dtype=np.float64)",
                "req = json.load(sys.stdin)",
                "out = []",
                "with contextlib.redirect_stdout(sys.stderr):",
                "    from pyscf import gto, dft as cpu_dft",
                "    use_gpu = bool(req['use_gpu'])",
                "    if use_gpu:",
                "        from gpu4pyscf.dft import rks as grks, uks as guks",
                "    for m in req['molecules']:",
                "        try:",
                "            spec = [(s, tuple(c)) for s, c in zip(m['symbols'], m['coords_ang'])]",
                "            mol = gto.M(atom=spec, basis=req['basis'], charge=m['charge'], spin=m['uhf'], verbose=0)",
                "            if use_gpu:",
                "                mf = guks.UKS(mol, xc=req['xc']) if m['uhf'] > 0 else grks.RKS(mol, xc=req['xc'])",
                "            else:",
                "                mf = cpu_dft.UKS(mol) if m['uhf'] > 0 else cpu_dft.RKS(mol)",
                "                mf.xc = req['xc']",
                "            if req.get('density_fit'):",
                "                mf = mf.density_fit()",
                "            mf.grids.level = req['grid_level']",
                "            mf.conv_tol = req['conv_tol']",
                "            mf.max_cycle = req['max_cycle']",
                "            e = float(_np(mf.kernel()).item())",
                "            ok = bool(mf.converged) and bool(np.isfinite(e))",
                "            err = None if ok else 'scf_not_converged'",
                "            s2 = float(_np(mf.spin_square()[0]).item()) if (ok and m['uhf'] > 0) else (0.0 if ok else None)",
                "            f = None",
                "            if req['want_forces'] and ok:",
                "                g = _np(mf.nuc_grad_method().kernel())",
                "                if np.all(np.isfinite(g)):",
                "                    f = (-g).tolist()",
                "                else:",
                "                    ok = False",
                "                    err = 'nonfinite_gradient'",
                "            out.append({'ok': ok, 'e': e if ok else None, 's2': s2, 'f': f, 'err': err})",
                "        except Exception as exc:",
                "            out.append({'ok': False, 'e': None, 's2': None, 'f': None, 'err': f'{type(exc).__name__}: {exc}'})",
                "json.dump(out, sys.stdout)",
            ]
        )
        try:
            proc = subprocess.run(
                [str(self.qc_python), "-c", worker],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                check=True,
            )
            rows = json.loads(proc.stdout)
        except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            if isinstance(exc, subprocess.CalledProcessError):
                stderr_txt = (exc.stderr or "").strip()
                err_msg = (
                    f"CalledProcessError(returncode={exc.returncode}): {stderr_txt[-1000:]}"
                    if stderr_txt
                    else f"CalledProcessError(returncode={exc.returncode})"
                )
            else:
                err_msg = f"SubprocessInvalidJSON: {exc}"
            self.last_error = err_msg
            if _count_failures:
                self.n_failures += len(molecules)
            return OracleBatchResult(
                energies_eh=np.full(len(molecules), np.nan, dtype=np.float64),
                forces_eh_bohr=(
                    [np.full((m.n_atoms, 3), np.nan, dtype=np.float64) for m in molecules]
                    if want_forces
                    else None
                ),
                converged=np.zeros(len(molecules), dtype=bool),
                s2_expectation=np.full(len(molecules), np.nan, dtype=np.float64),
                calls_consumed=len(molecules),
                errors=[err_msg] * len(molecules),
            )
        energies = np.full(len(molecules), np.nan, dtype=np.float64)
        conv = np.zeros(len(molecules), dtype=bool)
        s2 = np.full(len(molecules), np.nan, dtype=np.float64)
        forces_out: list[np.ndarray] | None = [] if want_forces else None
        errors: list[str | None] = [None] * len(molecules)
        for i, r in enumerate(rows):
            n_at = molecules[i].n_atoms
            errors[i] = r.get("err")
            s2[i] = float(r["s2"]) if r.get("s2") is not None else float("nan")
            if r["ok"] and r["e"] is not None:
                energies[i] = float(r["e"])
                ok = True
                if want_forces and forces_out is not None:
                    f_arr = np.asarray(r["f"], dtype=np.float64).reshape(n_at, 3)
                    ok = bool(np.all(np.isfinite(f_arr)))
                    forces_out.append(f_arr)
                conv[i] = ok
            else:
                if want_forces and forces_out is not None:
                    forces_out.append(np.full((n_at, 3), np.nan, dtype=np.float64))
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            calls_consumed=len(molecules),
            errors=errors,
        )

    def compute_hessian_cart(
        self,
        molecule: MoleculeInput,
        *,
        grid_response: bool | None = None,
    ) -> HessianResult:
        """Compute analytic RKS/UKS Cartesian Hessian ``(3N, 3N)`` in ``Eh / bohr^2``.

        Recorded independently in ``n_hessian_calls`` and ``hessian_gpu_sec`` and charged
        against ``max_calls`` / ``max_hessian_calls`` fail-closed before execution.
        Never falls back to Track B (``GenerativeQCOracle``) or another functional.
        """
        self.validate_molecule(molecule)
        use_gr = self.hessian_grid_response if grid_response is None else bool(grid_response)
        spin_tag = "uks" if int(molecule.uhf) > 0 else "rks"
        backend_tag = "gpu4pyscf" if self.use_gpu else "pyscf_cpu"
        method_label = f"analytic_{backend_tag}_{spin_tag}"

        sig = self._method_signature(extra={"grid_response": use_gr})
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = self._cache.make_key("hess", sig, molecule)
            hit = self._cache.get(cache_key)
            if hit is not None:
                meta, arrs = hit
                if "hessian" in arrs:
                    self.n_cache_hits += 1
                    n3 = 3 * molecule.n_atoms
                    return HessianResult(
                        hessian_cart_eh_bohr2=np.asarray(arrs["hessian"], dtype=np.float64).reshape(n3, n3),
                        converged=True,
                        method=str(meta.get("method", method_label)),
                        calls_consumed=0,
                        hessian_calls_consumed=0,
                        gpu_sec=0.0,
                        from_cache=True,
                        raw_asymmetry_max=float(meta.get("raw_asymmetry_max", 0.0)),
                        energy_eh=meta.get("energy_eh"),
                        s2_expectation=meta.get("s2_expectation"),
                        metadata={"grid_response": use_gr, "cached": True},
                    )

        self._check_budget(self.hessian_call_weight, add_hessian=1)
        in_proc = self._can_run_in_process()
        if (not in_proc) and (self.qc_python is None or not self.qc_python.exists()):
            raise RuntimeError(
                "PySCF/GPU4PySCF not importable in current interpreter; set RXNRLVR_QC_PYTHON "
                "or pass qc_python pointing to the QC environment."
            )

        self.total_calls += self.hessian_call_weight
        self.n_hessian_calls += 1
        t0 = time.perf_counter()
        if in_proc:
            res = self._hessian_in_process(molecule, grid_response=use_gr, method_label=method_label)
            self._sync_cuda_if_needed()
        else:
            res = self._hessian_subprocess(
                molecule, grid_response=use_gr, method_label=method_label, _count_failures=False
            )
        elapsed = time.perf_counter() - t0
        self.hessian_gpu_sec += float(elapsed)
        res.gpu_sec = float(elapsed)
        res.calls_consumed = self.hessian_call_weight
        res.hessian_calls_consumed = 1

        if not res.converged or res.hessian_cart_eh_bohr2 is None:
            self.n_failures += 1
            if res.error:
                self.last_error = res.error
        elif self._cache is not None and cache_key is not None:
            self._cache.put(
                cache_key,
                {
                    "method": res.method,
                    "raw_asymmetry_max": res.raw_asymmetry_max,
                    "energy_eh": res.energy_eh,
                    "s2_expectation": res.s2_expectation,
                    "grid_response": use_gr,
                },
                {"hessian": res.hessian_cart_eh_bohr2},
            )
        return res

    def _hessian_in_process(
        self, mol_in: MoleculeInput, *, grid_response: bool, method_label: str
    ) -> HessianResult:
        from pyscf import dft as cpu_dft
        from pyscf import gto

        n_at = mol_in.n_atoms
        try:
            atom_spec = [
                (Z_TO_SYMBOL[int(z)], tuple(float(v) for v in xyz))
                for z, xyz in zip(mol_in.atomic_numbers, mol_in.coords_ang, strict=True)
            ]
            mol = gto.M(
                atom=atom_spec,
                basis=self.basis,
                charge=int(round(mol_in.charge)),
                spin=int(mol_in.uhf),
                verbose=0,
            )
            if self.use_gpu:
                from gpu4pyscf.dft import rks as gpu_rks_mod
                from gpu4pyscf.dft import uks as gpu_uks_mod

                # Explicitly import gpu4pyscf.hessian.{rks,uks} so UKS.Hessian/RKS.Hessian attach.
                if int(mol_in.uhf) > 0:
                    importlib.import_module("gpu4pyscf.hessian.uks")
                    mf = gpu_uks_mod.UKS(mol, xc=self.xc)
                else:
                    importlib.import_module("gpu4pyscf.hessian.rks")
                    mf = gpu_rks_mod.RKS(mol, xc=self.xc)
            else:
                mf = cpu_dft.UKS(mol) if int(mol_in.uhf) > 0 else cpu_dft.RKS(mol)
                mf.xc = self.xc
            if self.density_fit:
                mf = mf.density_fit()
            mf.grids.level = self.grid_level
            mf.conv_tol = self.conv_tol
            mf.max_cycle = self.max_cycle
            e_val = float(_to_numpy_f64(mf.kernel()).item())
            if (not bool(mf.converged)) or (not np.isfinite(e_val)):
                return HessianResult(
                    hessian_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    energy_eh=e_val if np.isfinite(e_val) else None,
                    error="scf_not_converged",
                    metadata={"grid_response": grid_response},
                )
            s2_val: float | None = (
                float(_to_numpy_f64(mf.spin_square()[0]).item()) if int(mol_in.uhf) > 0 else 0.0
            )
            hobj = mf.Hessian()
            if hasattr(hobj, "grid_response"):
                hobj.grid_response = bool(grid_response)
            h_raw = _to_numpy_f64(hobj.kernel())
            if h_raw.ndim == 4 and h_raw.shape == (n_at, n_at, 3, 3):
                h_cart = h_raw.transpose(0, 2, 1, 3).reshape(3 * n_at, 3 * n_at)
            elif h_raw.shape == (3 * n_at, 3 * n_at):
                h_cart = h_raw.copy()
            else:
                return HessianResult(
                    hessian_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    energy_eh=e_val,
                    s2_expectation=s2_val,
                    error=f"unexpected_hessian_shape:{h_raw.shape}",
                    metadata={"grid_response": grid_response},
                )
            if not bool(np.all(np.isfinite(h_cart))):
                return HessianResult(
                    hessian_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    energy_eh=e_val,
                    s2_expectation=s2_val,
                    error="nonfinite_hessian",
                    metadata={"grid_response": grid_response},
                )
            asym = float(np.max(np.abs(h_cart - h_cart.T)))
            h_sym = 0.5 * (h_cart + h_cart.T)
            return HessianResult(
                hessian_cart_eh_bohr2=h_sym,
                converged=True,
                method=method_label,
                raw_asymmetry_max=asym,
                energy_eh=e_val,
                s2_expectation=s2_val,
                metadata={"grid_response": grid_response},
            )
        except Exception as exc:
            return HessianResult(
                hessian_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                error=f"{type(exc).__name__}: {exc}",
                metadata={"grid_response": grid_response},
            )

    def _hessian_subprocess(
        self,
        mol_in: MoleculeInput,
        *,
        grid_response: bool,
        method_label: str,
        _count_failures: bool = True,
    ) -> HessianResult:
        assert self.qc_python is not None
        payload = {
            "xc": self.xc,
            "basis": self.basis,
            "grid_level": self.grid_level,
            "use_gpu": self.use_gpu,
            "conv_tol": self.conv_tol,
            "max_cycle": self.max_cycle,
            "density_fit": self.density_fit,
            "grid_response": bool(grid_response),
            "symbols": [Z_TO_SYMBOL[int(z)] for z in mol_in.atomic_numbers],
            "coords_ang": np.asarray(mol_in.coords_ang, dtype=np.float64).tolist(),
            "charge": int(round(mol_in.charge)),
            "uhf": int(mol_in.uhf),
        }
        worker = "\n".join(
            [
                "import contextlib, importlib, json, sys, numpy as np",
                "def _np(x):",
                "    return np.asarray(x.get() if hasattr(x, 'get') else x, dtype=np.float64)",
                "req = json.load(sys.stdin)",
                "out = {'ok': False, 'err': 'unknown'}",
                "with contextlib.redirect_stdout(sys.stderr):",
                "    try:",
                "        from pyscf import gto, dft as cpu_dft",
                "        spec = [(s, tuple(c)) for s, c in zip(req['symbols'], req['coords_ang'])]",
                "        mol = gto.M(atom=spec, basis=req['basis'], charge=req['charge'], spin=req['uhf'], verbose=0)",
                "        if req['use_gpu']:",
                "            from gpu4pyscf.dft import rks as grks, uks as guks",
                "            if req['uhf'] > 0:",
                "                importlib.import_module('gpu4pyscf.hessian.uks')",
                "                mf = guks.UKS(mol, xc=req['xc'])",
                "            else:",
                "                importlib.import_module('gpu4pyscf.hessian.rks')",
                "                mf = grks.RKS(mol, xc=req['xc'])",
                "        else:",
                "            mf = cpu_dft.UKS(mol) if req['uhf'] > 0 else cpu_dft.RKS(mol)",
                "            mf.xc = req['xc']",
                "        if req.get('density_fit'):",
                "            mf = mf.density_fit()",
                "        mf.grids.level = req['grid_level']",
                "        mf.conv_tol = req['conv_tol']",
                "        mf.max_cycle = req['max_cycle']",
                "        e = float(_np(mf.kernel()).item())",
                "        if (not bool(mf.converged)) or (not np.isfinite(e)):",
                "            out = {'ok': False, 'e': e if np.isfinite(e) else None, 'err': 'scf_not_converged'}",
                "        else:",
                "            s2 = float(_np(mf.spin_square()[0]).item()) if req['uhf'] > 0 else 0.0",
                "            hobj = mf.Hessian()",
                "            if hasattr(hobj, 'grid_response'):",
                "                hobj.grid_response = bool(req['grid_response'])",
                "            h = _np(hobj.kernel())",
                "            n = len(req['symbols'])",
                "            if h.ndim == 4 and h.shape == (n, n, 3, 3):",
                "                h = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)",
                "            if h.shape == (3 * n, 3 * n) and np.all(np.isfinite(h)):",
                "                asym = float(np.max(np.abs(h - h.T)))",
                "                out = {'ok': True, 'e': e, 's2': s2, 'asym': asym, 'h': (0.5 * (h + h.T)).tolist(), 'err': None}",
                "            else:",
                "                out = {'ok': False, 'e': e, 's2': s2, 'err': f'invalid_hessian_shape_or_nan:{list(h.shape)}'}",
                "    except Exception as exc:",
                "        out = {'ok': False, 'err': f'{type(exc).__name__}: {exc}'}",
                "json.dump(out, sys.stdout)",
            ]
        )
        try:
            proc = subprocess.run(
                [str(self.qc_python), "-c", worker],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
                check=True,
            )
            r = json.loads(proc.stdout)
        except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            if isinstance(exc, subprocess.CalledProcessError):
                stderr_txt = (exc.stderr or "").strip()
                err_msg = (
                    f"CalledProcessError(returncode={exc.returncode}): {stderr_txt[-1000:]}"
                    if stderr_txt
                    else f"CalledProcessError(returncode={exc.returncode})"
                )
            else:
                err_msg = f"SubprocessInvalidJSON: {exc}"
            self.last_error = err_msg
            if _count_failures:
                self.n_failures += 1
            return HessianResult(
                hessian_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                error=err_msg,
                metadata={"grid_response": grid_response},
            )
        if not r.get("ok"):
            return HessianResult(
                hessian_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                energy_eh=r.get("e"),
                s2_expectation=r.get("s2"),
                error=str(r.get("err", "subprocess_hessian_failed")),
                metadata={"grid_response": grid_response},
            )
        n3 = 3 * mol_in.n_atoms
        return HessianResult(
            hessian_cart_eh_bohr2=np.asarray(r["h"], dtype=np.float64).reshape(n3, n3),
            converged=True,
            method=method_label,
            raw_asymmetry_max=float(r.get("asym", 0.0)),
            energy_eh=r.get("e"),
            s2_expectation=r.get("s2"),
            metadata={"grid_response": grid_response},
        )


class HarmonicSaddleMockOracle(QuantumOracle):
    """Strictly E(3)-invariant analytical double-well PES with an exact Morse index-1 saddle."""

    name = "harmonic_saddle_mock"
    capabilities = OracleCapabilities(
        name="harmonic_saddle_mock",
        supported_elements=PERIODIC_TABLE_ELEMENTS,
        supports_open_shell=True,
        supports_charged=True,
        supports_electronic_features=True,
        variational_forces=True,
        fd_verified_max_err_eh_bohr=1.0e-7,
        is_non_circular_auditor=False,
        engine_track="mock",
    )

    def __init__(
        self,
        r_coords_ang: np.ndarray,
        ts_coords_ang: np.ndarray,
        p_coords_ang: np.ndarray,
        *,
        barrier_eh: float = 0.05,
        k_perp_eh_bohr2: float = 0.35,
    ) -> None:
        r_b = np.asarray(r_coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM
        ts_b = np.asarray(ts_coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM
        p_b = np.asarray(p_coords_ang, dtype=np.float64) * BOHR_PER_ANGSTROM
        self.n_atoms = int(ts_b.shape[0])
        self._iu = np.triu_indices(self.n_atoms, k=1)
        d_r = pairwise_distances(r_b)[self._iu]
        d_ts = pairwise_distances(ts_b)[self._iu]
        d_p = pairwise_distances(p_b)[self._iu]
        delta_rp = d_p - d_r
        norm_rp = float(np.linalg.norm(delta_rp))
        if norm_rp < 1.0e-8:
            raise ValueError("Reactant and product distance vectors must be distinct.")
        self.u_vec = delta_rp / norm_rp
        self.d_ts = d_ts
        self.s0 = max(0.5 * norm_rp, 0.25)
        self.barrier_eh = float(barrier_eh)
        self.k_perp = float(k_perp_eh_bohr2)
        self.total_calls = 0

    def _eval_single(self, coords_ang: np.ndarray) -> tuple[float, np.ndarray]:
        pos_b = np.asarray(coords_ang, dtype=np.float64).reshape(-1, 3) * BOHR_PER_ANGSTROM
        n_at = pos_b.shape[0]
        i_idx, j_idx = self._iu
        diff_vec = pos_b[i_idx] - pos_b[j_idx]
        dist = np.sqrt(np.maximum(np.sum(diff_vec * diff_vec, axis=-1), 1.0e-18))
        delta = dist - self.d_ts
        s = float(np.dot(self.u_vec, delta))
        r_perp = delta - s * self.u_vec
        ratio = s / self.s0
        e_val = self.barrier_eh * (1.0 - ratio * ratio) ** 2 + 0.5 * self.k_perp * float(
            np.dot(r_perp, r_perp)
        )
        de_ds = 4.0 * self.barrier_eh * (ratio * ratio - 1.0) * ratio / self.s0
        de_dd = de_ds * self.u_vec + self.k_perp * r_perp
        unit_vec = diff_vec / dist[:, None]
        pair_grad = de_dd[:, None] * unit_vec
        forces = np.zeros((n_at, 3), dtype=np.float64)
        np.add.at(forces, i_idx, -pair_grad)
        np.add.at(forces, j_idx, pair_grad)
        return float(e_val), forces

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        n = len(molecules)
        self.total_calls += n
        energies = np.zeros(n, dtype=np.float64)
        forces_out: list[np.ndarray] | None = [] if want_forces else None
        q_list, s_list, w_list = [], [], []
        for idx, mol in enumerate(molecules):
            e_i, f_i = self._eval_single(mol.coords_ang)
            energies[idx] = e_i
            if want_forces and forces_out is not None:
                forces_out.append(f_i)
            q_list.append(np.full(mol.n_atoms, float(mol.charge) / max(mol.n_atoms, 1)))
            s_list.append(np.full(mol.n_atoms, float(mol.uhf) / max(mol.n_atoms, 1)))
            w_list.append(np.ones(mol.n_atoms, dtype=np.float64))
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=np.ones(n, dtype=bool),
            s2_expectation=np.array([m.exact_s2 for m in molecules], dtype=np.float64),
            q_atomic=q_list,
            s_atomic=s_list,
            wiberg_val=w_list,
            calls_consumed=n,
        )


class CapabilityRoutedOracle(QuantumOracle):
    """Routes each molecule strictly by verified capability: primary high-fidelity MLIP (e.g.
    closed-shell AIMNet2 wB97M-D3) when inside its certified domain, else spin-polarized fallback
    (tblite GFN2-xTB). Guarantees all queries for one molecule use one consistent PES!
    """

    def __init__(self, primary: QuantumOracle, fallback: QuantumOracle) -> None:
        if primary.capabilities.is_non_circular_auditor or fallback.capabilities.is_non_circular_auditor:
            raise ValueError(
                "Cross-engine routing/fallback is strictly forbidden for non-circular DFT auditors "
                f"(got primary={primary.name!r}, fallback={fallback.name!r})."
            )
        self.primary = primary
        self.fallback = fallback
        self.name = f"routed_{primary.name}_or_{fallback.name}"
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=primary.capabilities.supported_elements | fallback.capabilities.supported_elements,
            supports_open_shell=primary.capabilities.supports_open_shell or fallback.capabilities.supports_open_shell,
            supports_charged=primary.capabilities.supports_charged or fallback.capabilities.supports_charged,
            supports_electronic_features=(
                primary.capabilities.supports_electronic_features
                and fallback.capabilities.supports_electronic_features
            ),
            variational_forces=primary.capabilities.variational_forces and fallback.capabilities.variational_forces,
            is_non_circular_auditor=False,
        )
        self.primary_calls = 0
        self.fallback_calls = 0
        self.total_calls = 0

    def _can_use_primary(self, mol: MoleculeInput) -> bool:
        try:
            self.primary.validate_molecule(mol)
            return True
        except ValueError:
            return False

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        n = len(molecules)
        if n == 0:
            has_elec = self.capabilities.supports_electronic_features
            return OracleBatchResult(
                energies_eh=np.zeros(0, dtype=np.float64),
                forces_eh_bohr=[] if want_forces else None,
                converged=np.zeros(0, dtype=bool),
                s2_expectation=np.zeros(0, dtype=np.float64),
                q_atomic=[] if has_elec else None,
                s_atomic=[] if has_elec else None,
                wiberg_val=[] if has_elec else None,
                wiberg_mat=[] if has_elec else None,
                calls_consumed=0,
                exact_s2=np.zeros(0, dtype=np.float64),
                spin_contamination=np.zeros(0, dtype=np.float64),
                errors=[],
            )
        p_idxs = [i for i, m in enumerate(molecules) if self._can_use_primary(m)]
        p_set = set(p_idxs)
        f_idxs = [i for i in range(n) if i not in p_set]

        energies = np.full(n, np.nan, dtype=np.float64)
        conv = np.zeros(n, dtype=bool)
        s2 = np.full(n, np.nan, dtype=np.float64)
        exact_s2 = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        spin_contam = np.full(n, np.nan, dtype=np.float64)
        forces_out: list[np.ndarray] | None = (
            [np.full((m.n_atoms, 3), np.nan, dtype=np.float64) for m in molecules]
            if want_forces
            else None
        )
        errors: list[str | None] = [None] * n
        s2_warnings: list[str | None] = [None] * n
        any_s2_warnings = False
        total_cache_hits = 0
        total_gpu_sec = 0.0
        total_calls_consumed = 0

        routed_subs: list[tuple[list[int], OracleBatchResult]] = []
        if p_idxs:
            res_p = self.primary.evaluate_batch([molecules[i] for i in p_idxs], want_forces=want_forces)
            self.primary_calls += len(p_idxs)
            routed_subs.append((p_idxs, res_p))
        if f_idxs:
            res_f = self.fallback.evaluate_batch([molecules[i] for i in f_idxs], want_forces=want_forces)
            self.fallback_calls += len(f_idxs)
            routed_subs.append((f_idxs, res_f))

        for idxs, res_sub in routed_subs:
            total_cache_hits += int(res_sub.cache_hits)
            total_gpu_sec += float(res_sub.gpu_sec)
            total_calls_consumed += int(res_sub.calls_consumed)
            if res_sub.s2_warnings is not None:
                any_s2_warnings = True
            for k, orig_i in enumerate(idxs):
                energies[orig_i] = float(res_sub.energies_eh[k])
                conv[orig_i] = bool(res_sub.converged[k])
                s2[orig_i] = float(res_sub.s2_expectation[k])
                if res_sub.exact_s2 is not None:
                    exact_s2[orig_i] = float(res_sub.exact_s2[k])
                if res_sub.spin_contamination is not None:
                    spin_contam[orig_i] = float(res_sub.spin_contamination[k])
                else:
                    spin_contam[orig_i] = s2[orig_i] - exact_s2[orig_i]
                if want_forces and forces_out is not None and res_sub.forces_eh_bohr is not None:
                    forces_out[orig_i] = res_sub.forces_eh_bohr[k]
                if res_sub.errors is not None:
                    errors[orig_i] = res_sub.errors[k]
                if res_sub.s2_warnings is not None:
                    s2_warnings[orig_i] = res_sub.s2_warnings[k]

        def _merge_opt_array_list(attr: str) -> list[np.ndarray] | None:
            if not routed_subs or not all(getattr(res_sub, attr) is not None for _, res_sub in routed_subs):
                return None
            merged: list[np.ndarray | None] = [None] * n
            for idxs, res_sub in routed_subs:
                src = getattr(res_sub, attr)
                assert src is not None
                for k, orig_i in enumerate(idxs):
                    merged[orig_i] = src[k]
            return merged  # type: ignore[return-value]

        self.total_calls += n
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            q_atomic=_merge_opt_array_list("q_atomic"),
            s_atomic=_merge_opt_array_list("s_atomic"),
            wiberg_val=_merge_opt_array_list("wiberg_val"),
            wiberg_mat=_merge_opt_array_list("wiberg_mat"),
            calls_consumed=total_calls_consumed,
            exact_s2=exact_s2,
            spin_contamination=spin_contam,
            s2_warnings=s2_warnings if any_s2_warnings else None,
            errors=errors,
            cache_hits=total_cache_hits,
            gpu_sec=total_gpu_sec,
        )


def build_oracle(name: str, **kwargs: Any) -> QuantumOracle:
    """Construct a capability-checked QuantumOracle by canonical backend name."""
    key = name.lower().strip()
    if key in ("tblite", "gfn2", "gfn2_xtb", "tblite_gfn2_xtb"):
        return TbliteGFN2Oracle(**kwargs)
    if key in ("aimnet2_wb97m_d3", "aimnet2_wb97m"):
        return AIMNet2Oracle(variant="aimnet2_wb97m_d3", **kwargs)
    if key in ("aimnet2_rxn",):
        return AIMNet2Oracle(variant="aimnet2_rxn", **kwargs)
    if key in ("hybrid_aimnet2_tblite", "routed_aimnet2_tblite"):
        primary = AIMNet2Oracle(
            variant="aimnet2_wb97m_d3",
            model_path=kwargs["model_path"],
            aimnet_python=kwargs.get("aimnet_python"),
        )
        fallback = TbliteGFN2Oracle()
        return CapabilityRoutedOracle(primary, fallback)
    if key in ("pyscf", "gpu4pyscf", "pyscf_dft", "hybrid_dft", "track_a"):
        return PySCFDftOracle(**kwargs)
    if key in ("generativeqc", "gqc", "track_b"):
        from rxnrlvr.generativeqc_oracle import GenerativeQCOracle

        return GenerativeQCOracle(**kwargs)
    if key in ("sc_rxn_xtb", "sc_rxn_xtb_cc", "gqc_rxn_3c"):
        env_hint = (
            "RXNRLVR_RXNSQM_SRC / RXNRLVR_XTBLOOM_LIB / RXNRLVR_SC_CKPT"
            if key.startswith("sc_")
            else "RXNRLVR_GQC_RXN_SRC / RXNRLVR_QC_PYTHON"
        )
        raise RuntimeError(
            f"External oracle {name!r} is not installed in this environment. "
            f"Configure {env_hint} once the engine is synced to n2."
        )
    raise ValueError(f"Unknown oracle name: {name!r}")


def __getattr__(name: str) -> Any:
    """Lazy re-export of ``GenerativeQCOracle`` without creating a module-load circular import."""
    if name == "GenerativeQCOracle":
        from rxnrlvr.generativeqc_oracle import GenerativeQCOracle

        return GenerativeQCOracle
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
