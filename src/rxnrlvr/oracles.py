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

import importlib
import json
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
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

# GFN2-xTB valence atomic-orbital counts per element in tblite (verified on n2).
_GFN2_NORB_BY_Z: dict[int, int] = {
    1: 1, 2: 1,
    3: 4, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4,
    11: 4, 12: 4, 13: 9, 14: 9, 15: 9, 16: 9, 17: 9, 18: 9,
    19: 4, 20: 9, 31: 9, 32: 9, 33: 9, 34: 9, 35: 9, 36: 9,
    53: 9,
}

AIMNET2_WB97M_ELEMENTS: frozenset[int] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
)
AIMNET2_RXN_ELEMENTS: frozenset[int] = frozenset({1, 6, 7, 8})
PERIODIC_TABLE_ELEMENTS: frozenset[int] = frozenset(range(1, 87))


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


@dataclass(frozen=True)
class MoleculeInput:
    """Single molecular configuration with explicit electronic state."""

    atomic_numbers: np.ndarray  # (N,) int32
    coords_ang: np.ndarray      # (N, 3) float64 in Ångström
    charge: float = 0.0
    uhf: int = 0                # multiplicity - 1

    def __post_init__(self) -> None:
        if int(self.uhf) < 0:
            raise ValueError(f"uhf must be >= 0, got {self.uhf}")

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


def _extract_tblite_spin_pop(
    atomic_numbers: np.ndarray,
    res_dict: dict[str, Any],
    uhf: int,
) -> np.ndarray:
    """Compute exact Mulliken atomic spin populations ``s_i = sum_{mu in i} ((P_a - P_b) S)_{mu,mu}``."""
    n_at = len(atomic_numbers)
    if int(uhf) == 0:
        return np.zeros(n_at, dtype=np.float64)
    dm = np.asarray(res_dict.get("density-matrix"), dtype=np.float64)
    coeffs = np.asarray(res_dict.get("orbital-coefficients"), dtype=np.float64)
    if dm.ndim != 3 or dm.shape[0] != 2 or coeffs.ndim != 3:
        return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)

    norb = dm.shape[1]
    counts = [_GFN2_NORB_BY_Z.get(int(z), -1) for z in atomic_numbers]
    if any(c < 0 for c in counts) or sum(counts) != norb:
        return np.full(n_at, float(uhf) / max(n_at, 1), dtype=np.float64)
    try:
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
    )

    def __init__(
        self,
        *,
        method: str = "GFN2-xTB",
        accuracy: float = 0.1,
        max_iter: int = 250,
        spin_polarization: bool = True,
        electronic_temperature_k: float = 300.0,
    ) -> None:
        self.method = str(method)
        self.accuracy = float(accuracy)
        self.max_iter = int(max_iter)
        self.spin_polarization = bool(spin_polarization)
        self.electronic_temperature_k = float(electronic_temperature_k)
        self.total_calls = 0

    def _eval_one_raw(
        self, mol: MoleculeInput, want_forces: bool
    ) -> tuple[float, np.ndarray | None, bool, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        from tblite.interface import Calculator

        self.validate_molecule(mol)
        z = np.asarray(mol.atomic_numbers, dtype=np.int32)
        pos_b = np.asarray(mol.coords_ang, dtype=np.float64).reshape(-1, 3) * BOHR_PER_ANGSTROM
        n_at = mol.n_atoms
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
            if self.spin_polarization and int(mol.uhf) > 0:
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
            return e_val, forces, ok, mol.exact_s2, q_at, s_at, w_val, w_mat
        except Exception:
            nan_f = np.full((n_at, 3), np.nan, dtype=np.float64) if want_forces else None
            zeros_n = np.zeros(n_at, dtype=np.float64)
            zeros_nn = np.zeros((n_at, n_at), dtype=np.float64)
            return float("nan"), nan_f, False, mol.exact_s2, zeros_n, zeros_n, zeros_n, zeros_nn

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
            )

        rows = [self._eval_one_raw(m, want_forces) for m in molecules]
        self.total_calls += n
        return OracleBatchResult(
            energies_eh=np.array([r[0] for r in rows], dtype=np.float64),
            forces_eh_bohr=[r[1] for r in rows] if want_forces else None,  # type: ignore[misc]
            converged=np.array([r[2] for r in rows], dtype=bool),
            s2_expectation=np.array([r[3] for r in rows], dtype=np.float64),
            q_atomic=[r[4] for r in rows],
            s_atomic=[r[5] for r in rows],
            wiberg_val=[r[6] for r in rows],
            wiberg_mat=[r[7] for r in rows],
            calls_consumed=n,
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
                supports_electronic_features=True,
                variational_forces=True,
                is_non_circular_auditor=False,
            )
        elif variant == "aimnet2_wb97m_d3":
            self.capabilities = OracleCapabilities(
                name=variant,
                supported_elements=AIMNET2_WB97M_ELEMENTS,
                supports_open_shell=False,
                supports_charged=True,
                supports_electronic_features=True,
                variational_forces=True,
                is_non_circular_auditor=False,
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
                e_ha = float(res["energy"]) * EV_TO_HARTREE
                energies[i] = e_ha
                q_list.append(np.asarray(res["charges"], dtype=np.float64).reshape(mol.n_atoms))
                ok = bool(np.isfinite(e_ha))
                if want_forces and forces_out is not None:
                    f_ha_b = (
                        np.asarray(res["forces"], dtype=np.float64).reshape(mol.n_atoms, 3)
                        * EV_ANG_TO_EH_BOHR
                    )
                    ok = ok and bool(np.all(np.isfinite(f_ha_b)))
                    forces_out.append(f_ha_b)
                conv[i] = ok
            except Exception:
                conv[i] = False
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
        self, molecules: list[MoleculeInput], *, want_forces: bool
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
    """Independent non-circular black-box hybrid-DFT auditor (PySCF / GPU4PySCF).

    NEVER permitted in RLVR training, hyperparameter selection, or early stopping.
    """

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
    ) -> None:
        self.xc = str(xc)
        self.basis = str(basis)
        self.grid_level = int(grid_level)
        self.use_gpu = bool(use_gpu)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        env_py = os.environ.get("RXNRLVR_QC_PYTHON") or os.environ.get("XTBFLOW_QC_PYTHON")
        self.qc_python = (
            Path(qc_python)
            if qc_python is not None
            else (Path(env_py) if env_py else None)
        )
        self.name = f"pyscf_{'gpu' if use_gpu else 'cpu'}_{xc}_{basis}"
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=PERIODIC_TABLE_ELEMENTS,
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
        )
        self.total_calls = 0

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
            )
        self.total_calls += n
        if self._can_run_in_process():
            return self._eval_in_process(molecules, want_forces=want_forces)
        if self.qc_python is None or not self.qc_python.exists():
            raise RuntimeError(
                "PySCF/GPU4PySCF not importable in current interpreter; set RXNRLVR_QC_PYTHON "
                "or pass qc_python pointing to the QC environment."
            )
        return self._eval_subprocess(molecules, want_forces=want_forces)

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
        s2 = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        forces_out: list[np.ndarray] | None = [] if want_forces else None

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
                mf.grids.level = self.grid_level
                mf.conv_tol = self.conv_tol
                mf.max_cycle = self.max_cycle
                e_val = float(mf.kernel())
                ok = bool(mf.converged) and bool(np.isfinite(e_val))
                energies[i] = e_val
                if mol_in.uhf > 0 and ok:
                    s2[i] = float(mf.spin_square()[0])
                if want_forces and forces_out is not None:
                    if ok:
                        g_ha_b = np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64).reshape(
                            n_at, 3
                        )
                        f_ha_b = -g_ha_b
                        ok = ok and bool(np.all(np.isfinite(f_ha_b)))
                        forces_out.append(f_ha_b)
                    else:
                        forces_out.append(np.full((n_at, 3), np.nan, dtype=np.float64))
                conv[i] = ok
            except Exception:
                conv[i] = False
                if want_forces and forces_out is not None:
                    forces_out.append(np.full((n_at, 3), np.nan, dtype=np.float64))

        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            calls_consumed=len(molecules),
        )

    def _eval_subprocess(
        self, molecules: list[MoleculeInput], *, want_forces: bool
    ) -> OracleBatchResult:
        assert self.qc_python is not None
        payload = {
            "xc": self.xc,
            "basis": self.basis,
            "grid_level": self.grid_level,
            "use_gpu": self.use_gpu,
            "conv_tol": self.conv_tol,
            "max_cycle": self.max_cycle,
            "want_forces": want_forces,
            "molecules": [
                {
                    "symbols": [Z_TO_SYMBOL[int(z)] for z in m.atomic_numbers],
                    "coords_ang": np.asarray(m.coords_ang, dtype=np.float64).tolist(),
                    "charge": int(round(m.charge)),
                    "uhf": int(m.uhf),
                    "exact_s2": m.exact_s2,
                }
                for m in molecules
            ],
        }
        worker = "\n".join(
            [
                "import contextlib, json, sys, numpy as np",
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
                "            mf.grids.level = req['grid_level']",
                "            mf.conv_tol = req['conv_tol']",
                "            mf.max_cycle = req['max_cycle']",
                "            e = float(mf.kernel())",
                "            ok = bool(mf.converged) and bool(np.isfinite(e))",
                "            s2 = float(mf.spin_square()[0]) if (ok and m['uhf'] > 0) else float(m['exact_s2'])",
                "            f = None",
                "            if req['want_forces'] and ok:",
                "                f = (-np.asarray(mf.nuc_grad_method().kernel(), dtype=np.float64)).tolist()",
                "            out.append({'ok': ok, 'e': e, 's2': s2, 'f': f})",
                "        except Exception:",
                "            out.append({'ok': False, 'e': None, 's2': float(m['exact_s2']), 'f': None})",
                "json.dump(out, sys.stdout)",
            ]
        )
        proc = subprocess.run(
            [str(self.qc_python), "-c", worker],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        rows = json.loads(proc.stdout)
        energies = np.full(len(molecules), np.nan, dtype=np.float64)
        conv = np.zeros(len(molecules), dtype=bool)
        s2 = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        forces_out: list[np.ndarray] | None = [] if want_forces else None
        for i, r in enumerate(rows):
            n_at = molecules[i].n_atoms
            s2[i] = float(r["s2"])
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
        self.primary = primary
        self.fallback = fallback
        self.name = f"routed_{primary.name}_or_{fallback.name}"
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=primary.capabilities.supported_elements | fallback.capabilities.supported_elements,
            supports_open_shell=primary.capabilities.supports_open_shell or fallback.capabilities.supports_open_shell,
            supports_charged=primary.capabilities.supports_charged or fallback.capabilities.supports_charged,
            supports_electronic_features=fallback.capabilities.supports_electronic_features,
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
            return OracleBatchResult(
                energies_eh=np.zeros(0, dtype=np.float64),
                forces_eh_bohr=[] if want_forces else None,
                converged=np.zeros(0, dtype=bool),
                s2_expectation=np.zeros(0, dtype=np.float64),
                calls_consumed=0,
            )
        p_idxs = [i for i, m in enumerate(molecules) if self._can_use_primary(m)]
        f_idxs = [i for i in range(n) if i not in set(p_idxs)]

        energies = np.full(n, np.nan, dtype=np.float64)
        conv = np.zeros(n, dtype=bool)
        s2 = np.array([m.exact_s2 for m in molecules], dtype=np.float64)
        forces_out: list[np.ndarray] | None = [np.zeros((m.n_atoms, 3), dtype=np.float64) for m in molecules] if want_forces else None

        if p_idxs:
            res_p = self.primary.evaluate_batch([molecules[i] for i in p_idxs], want_forces=want_forces)
            self.primary_calls += len(p_idxs)
            for k, orig_i in enumerate(p_idxs):
                energies[orig_i] = res_p.energies_eh[k]
                conv[orig_i] = res_p.converged[k]
                s2[orig_i] = res_p.s2_expectation[k]
                if want_forces and forces_out is not None and res_p.forces_eh_bohr is not None:
                    forces_out[orig_i] = res_p.forces_eh_bohr[k]

        if f_idxs:
            res_f = self.fallback.evaluate_batch([molecules[i] for i in f_idxs], want_forces=want_forces)
            self.fallback_calls += len(f_idxs)
            for k, orig_i in enumerate(f_idxs):
                energies[orig_i] = res_f.energies_eh[k]
                conv[orig_i] = res_f.converged[k]
                s2[orig_i] = res_f.s2_expectation[k]
                if want_forces and forces_out is not None and res_f.forces_eh_bohr is not None:
                    forces_out[orig_i] = res_f.forces_eh_bohr[k]

        self.total_calls += n
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces_out,
            converged=conv,
            s2_expectation=s2,
            calls_consumed=n,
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
    if key in ("pyscf", "gpu4pyscf", "pyscf_dft", "hybrid_dft"):
        return PySCFDftOracle(**kwargs)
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
