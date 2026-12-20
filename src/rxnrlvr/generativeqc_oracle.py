"""Independent non-circular hybrid-DFT auditor for Track B (GenerativeQC).

Torch-free module designed to run in a dedicated isolated ``generativeqc`` environment
(e.g. ``/data/lhshen/envs/rxnrlvr-gqc``) with zero imports of ``torch``, ``pyscf``, or
``gpu4pyscf``.

Hard physical & isolation contracts (Issue #10 / v3.2):
- Coordinates passed to GenerativeQC are strictly in **Bohr**:
  ``coords_bohr = coords_ang * BOHR_PER_ANGSTROM``.
- Explicit integer ``charge`` and ``multiplicity = uhf + 1`` on every call; fractional
  charges or implicit spin defaults are rejected with ``ValueError``.
- ``properties=("energy", "forces")`` is passed explicitly when forces are requested
  (GenerativeQC DFT defaults to energy-only).
- Method capabilities are queried dynamically from ``calc.capabilities``
  (``supported_properties``, ``supported_second_order``) and recorded as explicit metadata.
- Separate track-locked deduplication cache directory (``track="generativeqc"``),
  independent fail-closed budget accounting (SP / Hessian / HVP / GPU-sec / warm starts),
  and **zero cross-engine fallback** (failures are recorded as real Track B failures).
- Zero hardcoded private paths: all paths and method settings resolve from constructor
  arguments or ``RXNRLVR_GQC_*`` environment variables.
"""
from __future__ import annotations

import inspect
import os
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from rxnrlvr.geometry import BOHR_PER_ANGSTROM, Z_TO_SYMBOL
from rxnrlvr.io_utils import sanitize_json_obj
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HessianResult,
    HVPResult,
    MoleculeInput,
    OracleBatchResult,
    OracleBudgetExceededError,
    OracleCapabilities,
    OracleDiskCache,
    QuantumOracle,
    _to_numpy_f64,
)

DEFAULT_GQC_METHOD: str = "wb97m-v"
DEFAULT_GQC_BASIS: str = "def2-svp"
DEFAULT_GQC_GRID_BUDGET_BYTES: int = 8 * (1024**3)
DEFAULT_GQC_INTEGRAL_BUDGET_BYTES: int = 4 * (1024**3)
DEFAULT_GQC_OUTPUT_BUDGET_BYTES: int = 1 * (1024**3)
DEFAULT_GQC_RESPONSE_BUDGET_BYTES: int = 4 * (1024**3)
DEFAULT_GQC_NUMERIC_BUDGET_BYTES: int = 4 * (1024**3)

_EXACT_SPIN_PAIRS: dict[str, tuple[str, str]] = {
    "rhf": ("rhf", "uhf"),
    "uhf": ("rhf", "uhf"),
    "mp2": ("mp2", "ump2"),
    "ump2": ("mp2", "ump2"),
    "rccsd": ("rccsd", "uccsd"),
    "uccsd": ("rccsd", "uccsd"),
    "rccsd(t)": ("rccsd(t)", "uccsd(t)"),
    "ccsd(t)": ("rccsd(t)", "uccsd(t)"),
    "uccsd(t)": ("rccsd(t)", "uccsd(t)"),
    "r2scan-3c": ("r2scan-3c", "r2scan-3c-uks"),
    "r2scan-3c-rks": ("r2scan-3c", "r2scan-3c-uks"),
    "r2scan-3c-uks": ("r2scan-3c", "r2scan-3c-uks"),
    "wb97m-v": ("wb97m-v", "wb97m-v-uks"),
    "wb97m-v-rks": ("wb97m-v", "wb97m-v-uks"),
    "wb97m-v-uks": ("wb97m-v", "wb97m-v-uks"),
    "gfn1-xtb": ("gfn1-xtb", "gfn1-xtb"),
    "gfn1": ("gfn1-xtb", "gfn1-xtb"),
    "gfn2-xtb": ("gfn2-xtb", "gfn2-xtb"),
    "gfn2": ("gfn2-xtb", "gfn2-xtb"),
}


def resolve_gqc_spin_methods(
    method: str,
    *,
    rks_method: str | None = None,
    uks_method: str | None = None,
) -> tuple[str, str]:
    """Resolve explicit ``(rks_method, uks_method)`` selectors for GenerativeQC.

    GenerativeQC requires explicit spin suffixes for Kohn-Sham selectors (for example
    ``wb97x-rks`` / ``wb97x-uks``; bare ``wb97x`` is rejected by the native catalog).
    """
    raw = str(method).strip()
    if not raw:
        raise ValueError("GenerativeQC method name must be non-empty.")
    low = raw.lower()
    if low in _EXACT_SPIN_PAIRS:
        def_rks, def_uks = _EXACT_SPIN_PAIRS[low]
    elif low.endswith("-rks"):
        base = raw[:-4]
        def_rks, def_uks = raw, f"{base}-uks"
    elif low.endswith("-uks"):
        base = raw[:-4]
        def_rks, def_uks = f"{base}-rks", raw
    else:
        def_rks, def_uks = f"{raw}-rks", f"{raw}-uks"

    final_rks = str(rks_method).strip() if rks_method else def_rks
    final_uks = str(uks_method).strip() if uks_method else def_uks
    if final_uks.lower().endswith("-rks") or final_uks.lower() in ("rhf", "mp2", "rccsd", "rccsd(t)"):
        raise ValueError(
            f"Refusing restricted method {final_uks!r} for open-shell UKS channel."
        )
    return final_rks, final_uks


def _extract_capabilities_dict(calc: Any, method_name: str) -> dict[str, Any]:
    """Read ``calc.capabilities`` (``@property`` on HEAD; also supports callable)."""
    caps_attr = getattr(calc, "capabilities", None)
    caps = caps_attr() if callable(caps_attr) else caps_attr
    if caps is None:
        return {
            "method": method_name,
            "family": "unknown",
            "available": True,
            "supports_batch": False,
            "supported_properties": ["energy"],
            "supported_second_order": [],
        }

    props = {str(p).lower() for p in (getattr(caps, "supported_properties", None) or ())}
    so = {str(p).lower() for p in (getattr(caps, "supported_second_order", None) or ())}
    so_attr = getattr(calc, "second_order_capabilities", None)
    if so_attr is not None:
        so_extra = so_attr() if callable(so_attr) else so_attr
        if so_extra is not None:
            so |= {str(p).lower() for p in so_extra}

    return {
        "method": str(getattr(caps, "method", method_name)),
        "family": str(getattr(caps, "family", "unknown")),
        "available": bool(getattr(caps, "available", True)),
        "supports_batch": bool(getattr(caps, "supports_batch", False)),
        "supported_properties": sorted(props),
        "supported_second_order": sorted(so),
    }


def _mol_to_gqc_inputs(
    mol: MoleculeInput,
) -> tuple[list[tuple[str, tuple[float, float, float]]], np.ndarray, int, int]:
    """Convert ``MoleculeInput`` (Ångström) to GenerativeQC ``(atoms_bohr, coords_bohr, charge, mult)``."""
    coords_ang = np.asarray(mol.coords_ang, dtype=np.float64).reshape(-1, 3)
    if coords_ang.shape[0] != mol.n_atoms or not bool(np.all(np.isfinite(coords_ang))):
        raise ValueError(f"MoleculeInput coordinates must be finite ({mol.n_atoms}, 3) Ångström.")
    if isinstance(mol.charge, bool) or isinstance(mol.uhf, bool):
        raise TypeError(f"charge and uhf must be numeric, not bool (got charge={mol.charge!r}, uhf={mol.uhf!r}).")
    q_float = float(mol.charge)
    q_int = int(round(q_float))
    if abs(q_float - float(q_int)) > 1.0e-6:
        raise ValueError(f"GenerativeQC requires integer charge, got {mol.charge!r}.")
    uhf_int = int(mol.uhf)
    if uhf_int < 0:
        raise ValueError(f"uhf must be >= 0, got {uhf_int}.")
    multiplicity = uhf_int + 1

    # Explicit Ångström -> Bohr conversion (never pass Ångström to GenerativeQC!).
    coords_bohr = coords_ang * BOHR_PER_ANGSTROM
    atoms = [
        (Z_TO_SYMBOL[int(z)], (float(c[0]), float(c[1]), float(c[2])))
        for z, c in zip(mol.atomic_numbers, coords_bohr, strict=True)
    ]
    return atoms, coords_bohr, q_int, multiplicity


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else int(default)


def _parse_opt_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else None


def _parse_opt_float_env(name: str) -> float | None:
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw.strip() != "" else None


_NATIVE_CPU_ONLY_SECOND_ORDER_KWARGS: frozenset[str] = frozenset(
    {
        "numeric_budget_bytes",
        "response_budget_bytes",
        "max_eri_primitives",
        "max_map_terms",
    }
)


def _serialize_ks_options(ks_options: Any) -> Any:
    """Convert optional ``ks_options`` into a deterministic JSON-serializable representation."""
    if ks_options is None:
        return None
    if is_dataclass(ks_options) and not isinstance(ks_options, type):
        return sanitize_json_obj(asdict(ks_options))
    if isinstance(ks_options, dict):
        return sanitize_json_obj(ks_options)
    if isinstance(ks_options, (list, tuple, set, frozenset, str, int, float, bool)):
        return sanitize_json_obj(ks_options)
    raw_dict = getattr(ks_options, "__dict__", None)
    if isinstance(raw_dict, dict):
        return {
            "__type__": type(ks_options).__name__,
            **sanitize_json_obj({k: v for k, v in raw_dict.items() if not str(k).startswith("_")}),
        }
    return repr(ks_options)


def _filter_second_order_kwargs(
    fn: Callable[..., Any],
    calc: Any,
    budget_kwargs: dict[str, int | None],
) -> dict[str, Any]:
    """Filter second-order memory/work-budget kwargs to those accepted by ``fn`` and ``calc``.

    GenerativeQC's ``Calculator.hessian`` / ``hessian_vector_product`` reject
    ``numeric_budget_bytes``, ``response_budget_bytes``, ``max_eri_primitives``, and
    ``max_map_terms`` with ``NotImplementedError`` unless ``calc._native_cpu_second_order``
    is ``True`` (e.g. Python composite CPU Hessians such as ``wb97m-v`` or CUDA paths do
    not accept those four kwargs).
    """
    allow_native_cpu_budgets = (
        bool(getattr(calc, "_native_cpu_second_order"))
        if hasattr(calc, "_native_cpu_second_order")
        else True
    )
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None
    accepts_var_kw = sig is not None and any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    out: dict[str, Any] = {}
    for key, val in budget_kwargs.items():
        if val is None:
            continue
        if key in _NATIVE_CPU_ONLY_SECOND_ORDER_KWARGS and not allow_native_cpu_budgets:
            continue
        if sig is not None and (not accepts_var_kw) and key not in sig.parameters:
            continue
        out[key] = int(val)
    return out


class GenerativeQCOracle(QuantumOracle):
    """Independent non-circular hybrid-DFT auditor (Track B: ``jinzhezenggroup/generativeqc``).

    NEVER permitted in RLVR training, hyperparameter selection, or early stopping.
    Strictly isolated from Track A (``PySCFDftOracle``): separate track-locked cache
    directory, separate fail-closed budget enforcement, and zero cross-engine fallback.
    """

    engine_track: str = "generativeqc"

    def __init__(
        self,
        *,
        method: str | None = None,
        rks_method: str | None = None,
        uks_method: str | None = None,
        basis: str | None = None,
        basis_representation: str | None = None,
        device: str | None = None,
        second_order_device: str | None = None,
        device_id: int | None = None,
        density_fitting: str | bool | None = None,
        precision: str | None = None,
        max_iterations: int | None = None,
        energy_tolerance: float | None = None,
        density_tolerance: float | None = None,
        ks_options: Any = None,
        force_uks: bool = False,
        use_prepare_batch: bool = True,
        max_prepared_batches: int = 8,
        cache_dir: str | Path | None = None,
        artifact_cache_dir: str | Path | None = None,
        max_calls: int | None = None,
        max_hessian_calls: int | None = None,
        max_hvp_calls: int | None = None,
        hessian_call_weight: int = 1,
        hvp_call_weight: int = 1,
        grid_budget_bytes: int | None = None,
        integral_budget_bytes: int | None = None,
        output_budget_bytes: int | None = None,
        response_budget_bytes: int | None = None,
        numeric_budget_bytes: int | None = None,
        max_nonlocal_pairs: int | None = None,
        max_eri_primitives: int | None = None,
        max_map_terms: int | None = None,
        block_size: int | None = None,
        gqc_python: str | Path | None = None,
        calculator_factory: Callable[..., Any] | None = None,
    ) -> None:
        if max_calls is not None and int(max_calls) < 0:
            raise ValueError(f"max_calls must be >= 0, got {max_calls}")
        if max_hessian_calls is not None and int(max_hessian_calls) < 0:
            raise ValueError(f"max_hessian_calls must be >= 0, got {max_hessian_calls}")
        if max_hvp_calls is not None and int(max_hvp_calls) < 0:
            raise ValueError(f"max_hvp_calls must be >= 0, got {max_hvp_calls}")
        if int(hessian_call_weight) < 1 or int(hvp_call_weight) < 1:
            raise ValueError("hessian_call_weight and hvp_call_weight must be >= 1.")

        raw_method = method if method is not None else os.environ.get("RXNRLVR_GQC_METHOD", DEFAULT_GQC_METHOD)
        env_rks = os.environ.get("RXNRLVR_GQC_RKS_METHOD")
        env_uks = os.environ.get("RXNRLVR_GQC_UKS_METHOD")
        self.method = str(raw_method).strip()
        self.rks_method, self.uks_method = resolve_gqc_spin_methods(
            self.method,
            rks_method=rks_method if rks_method is not None else env_rks,
            uks_method=uks_method if uks_method is not None else env_uks,
        )
        self.basis = str(basis if basis is not None else os.environ.get("RXNRLVR_GQC_BASIS", DEFAULT_GQC_BASIS))
        self.basis_representation = str(
            basis_representation
            if basis_representation is not None
            else os.environ.get("RXNRLVR_GQC_BASIS_REPRESENTATION", "spherical")
        )
        self.device = str(device if device is not None else os.environ.get("RXNRLVR_GQC_DEVICE", "cuda")).lower()
        env_so_dev = os.environ.get("RXNRLVR_GQC_SECOND_ORDER_DEVICE")
        raw_so_dev = second_order_device if second_order_device is not None else env_so_dev
        # Strictly explicit opt-in (e.g. "cpu" when CUDA wheel lacks AOT Hessian); never silently fallback.
        self.second_order_device = (
            str(raw_so_dev).strip().lower() if (raw_so_dev and str(raw_so_dev).strip()) else None
        )
        self.device_id = int(device_id) if device_id is not None else _parse_int_env("RXNRLVR_GQC_DEVICE_ID", 0)
        if density_fitting is not None:
            self.density_fitting: str | bool = density_fitting
        else:
            self.density_fitting = os.environ.get("RXNRLVR_GQC_DENSITY_FITTING", "none")
        self.precision = str(precision if precision is not None else os.environ.get("RXNRLVR_GQC_PRECISION", "fp64"))
        self.max_iterations = (
            int(max_iterations) if max_iterations is not None else _parse_int_env("RXNRLVR_GQC_MAX_ITER", 120)
        )
        self.energy_tolerance = (
            float(energy_tolerance)
            if energy_tolerance is not None
            else _parse_opt_float_env("RXNRLVR_GQC_ENERGY_TOL")
        )
        self.density_tolerance = (
            float(density_tolerance)
            if density_tolerance is not None
            else _parse_opt_float_env("RXNRLVR_GQC_DENSITY_TOL")
        )
        self.ks_options = ks_options
        self.force_uks = bool(force_uks)
        self.use_prepare_batch = bool(use_prepare_batch)
        self.max_prepared_batches = max(1, int(max_prepared_batches))
        self.max_calls = int(max_calls) if max_calls is not None else None
        self.max_hessian_calls = int(max_hessian_calls) if max_hessian_calls is not None else None
        self.max_hvp_calls = int(max_hvp_calls) if max_hvp_calls is not None else None
        self.hessian_call_weight = int(hessian_call_weight)
        self.hvp_call_weight = int(hvp_call_weight)
        self.grid_budget_bytes = (
            int(grid_budget_bytes)
            if grid_budget_bytes is not None
            else _parse_int_env("RXNRLVR_GQC_GRID_BUDGET_BYTES", DEFAULT_GQC_GRID_BUDGET_BYTES)
        )
        self.integral_budget_bytes = (
            int(integral_budget_bytes)
            if integral_budget_bytes is not None
            else _parse_int_env("RXNRLVR_GQC_INTEGRAL_BUDGET_BYTES", DEFAULT_GQC_INTEGRAL_BUDGET_BYTES)
        )
        self.output_budget_bytes = (
            int(output_budget_bytes)
            if output_budget_bytes is not None
            else _parse_int_env("RXNRLVR_GQC_OUTPUT_BUDGET_BYTES", DEFAULT_GQC_OUTPUT_BUDGET_BYTES)
        )
        self.response_budget_bytes = (
            int(response_budget_bytes)
            if response_budget_bytes is not None
            else _parse_int_env("RXNRLVR_GQC_RESPONSE_BUDGET_BYTES", DEFAULT_GQC_RESPONSE_BUDGET_BYTES)
        )
        self.numeric_budget_bytes = (
            int(numeric_budget_bytes)
            if numeric_budget_bytes is not None
            else _parse_int_env("RXNRLVR_GQC_NUMERIC_BUDGET_BYTES", DEFAULT_GQC_NUMERIC_BUDGET_BYTES)
        )
        for bname, bval in (
            ("grid_budget_bytes", self.grid_budget_bytes),
            ("integral_budget_bytes", self.integral_budget_bytes),
            ("output_budget_bytes", self.output_budget_bytes),
            ("response_budget_bytes", self.response_budget_bytes),
            ("numeric_budget_bytes", self.numeric_budget_bytes),
        ):
            if bval < 1:
                raise ValueError(f"{bname} must be >= 1, got {bval}")
        if self.response_budget_bytes > self.numeric_budget_bytes:
            raise ValueError(
                f"response_budget_bytes ({self.response_budget_bytes}) must be <= "
                f"numeric_budget_bytes ({self.numeric_budget_bytes})."
            )
        self.max_nonlocal_pairs = (
            int(max_nonlocal_pairs)
            if max_nonlocal_pairs is not None
            else _parse_opt_int_env("RXNRLVR_GQC_MAX_NONLOCAL_PAIRS")
        )
        self.max_eri_primitives = (
            int(max_eri_primitives)
            if max_eri_primitives is not None
            else _parse_opt_int_env("RXNRLVR_GQC_MAX_ERI_PRIMITIVES")
        )
        self.max_map_terms = (
            int(max_map_terms)
            if max_map_terms is not None
            else _parse_opt_int_env("RXNRLVR_GQC_MAX_MAP_TERMS")
        )
        self.block_size = (
            int(block_size)
            if block_size is not None
            else _parse_opt_int_env("RXNRLVR_GQC_BLOCK_SIZE")
        )
        for cname, cval in (
            ("max_nonlocal_pairs", self.max_nonlocal_pairs),
            ("max_eri_primitives", self.max_eri_primitives),
            ("max_map_terms", self.max_map_terms),
            ("block_size", self.block_size),
        ):
            if cval is not None and cval < 1:
                raise ValueError(f"{cname} must be >= 1, got {cval}")
        env_py = os.environ.get("RXNRLVR_GQC_PYTHON")
        self.gqc_python = Path(gqc_python) if gqc_python is not None else (Path(env_py) if env_py else None)
        self._calculator_factory = calculator_factory

        env_cache = os.environ.get("RXNRLVR_GQC_CACHE_DIR")
        resolved_cache = cache_dir if cache_dir is not None else env_cache
        self.cache_dir = Path(resolved_cache) if resolved_cache else None
        env_art = os.environ.get("RXNRLVR_GQC_ARTIFACT_CACHE_DIR")
        if artifact_cache_dir is not None:
            self.artifact_cache_dir = Path(artifact_cache_dir)
        elif env_art:
            self.artifact_cache_dir = Path(env_art)
        elif self.cache_dir is not None:
            self.artifact_cache_dir = self.cache_dir / "gqc_artifacts"
        else:
            user_tag = str(os.getuid()) if hasattr(os, "getuid") else os.environ.get("USER", "user")
            self.artifact_cache_dir = Path(tempfile.gettempdir()) / f"rxnrlvr_gqc_artifacts_{user_tag}"

        self.name = f"generativeqc_{self.device}_{self.method}_{self.basis}"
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
            supports_analytic_hessian=False,
            supports_analytic_hvp=False,
            engine_track=self.engine_track,
        )
        self._calcs: dict[tuple[str, str], Any] = {}
        self.capability_metadata: dict[str, dict[str, Any]] = {}
        self._batch_disabled: set[str] = set()
        self._prepared_batches: OrderedDict[Any, Any] = OrderedDict()

        # Independent Track B accounting counters
        self.total_calls = 0
        self.n_energy_calls = 0
        self.n_force_calls = 0
        self.n_hessian_calls = 0
        self.n_hvp_calls = 0
        self.n_cache_hits = 0
        self.n_failures = 0
        self.n_warm_starts = 0
        self.n_cold_starts = 0
        self.sp_gpu_sec = 0.0
        self.hessian_gpu_sec = 0.0
        self.hvp_gpu_sec = 0.0
        self.cold_call_sec: float | None = None
        self.warm_call_secs: list[float] = []
        self.executed_backends_seen: set[str] = set()
        self.last_error: str | None = None

    def _spin_key(self, uhf: int) -> str:
        return "uks" if (int(uhf) > 0 or self.force_uks) else "rks"

    def _method_for_spin(self, spin_key: str) -> str:
        return self.uks_method if spin_key == "uks" else self.rks_method

    def _build_calculator(self, method_name: str, *, device: str | None = None) -> Any:
        dev = self.device if device is None else str(device).lower()
        if dev == "cuda":
            os.environ.setdefault("GENERATIVEQC_CUDA_AUTO_FETCH", "0")
        kwargs: dict[str, Any] = {
            "method": method_name,
            "basis": self.basis,
            "device": dev,
            "device_id": self.device_id if dev == "cuda" else 0,
            "basis_representation": self.basis_representation,
            "density_fitting": self.density_fitting,
            "max_iterations": self.max_iterations,
            "precision": self.precision,
        }
        if self.energy_tolerance is not None:
            kwargs["energy_tolerance"] = self.energy_tolerance
        if self.density_tolerance is not None:
            kwargs["density_tolerance"] = self.density_tolerance
        if self.ks_options is not None:
            kwargs["ks_options"] = self.ks_options

        if self._calculator_factory is not None:
            return self._calculator_factory(**kwargs)

        try:
            from generativeqc import Calculator
        except ImportError as exc:
            hint = (
                f" Configured gqc_python={self.gqc_python}; run Track B directly with that interpreter."
                if self.gqc_python is not None
                else " Set RXNRLVR_GQC_PYTHON or run inside the dedicated GenerativeQC environment."
            )
            raise RuntimeError(
                f"generativeqc package is not importable in {sys.executable}.{hint} "
                "(Zero cross-fallback: Track B refuses to fall back to PySCF/GPU4PySCF.)"
            ) from exc
        return Calculator(**kwargs)

    def _refresh_aggregate_capabilities(self) -> None:
        if not self.capability_metadata:
            return
        so_dev = self.second_order_device or self.device
        so_entries = [
            m for m in self.capability_metadata.values() if m.get("device", self.device) == so_dev
        ]
        if not so_entries:
            all_hess = False
            all_hvp = False
        else:
            all_hess = all("hessian" in m.get("supported_second_order", []) for m in so_entries)
            all_hvp = all("hvp" in m.get("supported_second_order", []) for m in so_entries)
        self.capabilities = replace(
            self.capabilities,
            supports_analytic_hessian=all_hess,
            supports_analytic_hvp=all_hvp,
        )

    def _get_calculator(
        self, spin_key: str, *, for_second_order: bool = False
    ) -> tuple[Any, dict[str, Any]]:
        dev = (self.second_order_device or self.device) if for_second_order else self.device
        ckey = (spin_key, dev)
        meta_key = spin_key if dev == self.device else f"{spin_key}_{dev}"
        if ckey in self._calcs:
            return self._calcs[ckey], self.capability_metadata[meta_key]
        method_name = self._method_for_spin(spin_key)
        calc = self._build_calculator(method_name, device=dev)
        meta = _extract_capabilities_dict(calc, method_name)
        meta["device"] = dev
        if not meta.get("available", False):
            raise RuntimeError(
                f"GenerativeQC method {method_name!r} (basis={self.basis!r}, device={dev!r}) "
                "reports available=False. (Zero cross-fallback.)"
            )
        self._calcs[ckey] = calc
        self.capability_metadata[meta_key] = meta
        self._refresh_aggregate_capabilities()
        return calc, meta

    def probe_capabilities(
        self, spin_keys: tuple[str, ...] = ("rks", "uks")
    ) -> dict[str, dict[str, Any]]:
        """Instantiate calculators and record resolved capability metadata (0 SCF calls)."""
        out: dict[str, dict[str, Any]] = {}
        for sk in spin_keys:
            try:
                _, meta = self._get_calculator(sk, for_second_order=False)
                out[sk] = {"ok": True, **meta}
            except Exception as exc:
                out[sk] = {
                    "ok": False,
                    "method": self._method_for_spin(sk),
                    "device": self.device,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            if self.second_order_device and self.second_order_device != self.device:
                so_key = f"{sk}_{self.second_order_device}"
                try:
                    _, meta_so = self._get_calculator(sk, for_second_order=True)
                    out[so_key] = {"ok": True, **meta_so}
                except Exception as exc:
                    out[so_key] = {
                        "ok": False,
                        "method": self._method_for_spin(sk),
                        "device": self.second_order_device,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        return out

    def _method_signature(self, spin_key: str, *, device: str | None = None) -> dict[str, Any]:
        sig: dict[str, Any] = {
            "engine": "generativeqc",
            "method": self._method_for_spin(spin_key).lower(),
            "basis": self.basis.lower(),
            "basis_representation": self.basis_representation.lower(),
            "device": self.device if device is None else str(device).lower(),
            "density_fitting": str(self.density_fitting).lower(),
            "precision": self.precision.lower(),
            "max_iterations": self.max_iterations,
            "energy_tolerance": self.energy_tolerance,
            "density_tolerance": self.density_tolerance,
        }
        if self.ks_options is not None:
            sig["ks_options"] = _serialize_ks_options(self.ks_options)
        return sig

    def _check_budget(self, add_calls: int, *, add_hessian: int = 0, add_hvp: int = 0) -> None:
        if self.max_calls is not None and self.total_calls + add_calls > self.max_calls:
            raise OracleBudgetExceededError(
                f"Track B ({self.name}) DFT call budget exceeded: "
                f"used={self.total_calls}, requested={add_calls}, cap={self.max_calls}."
            )
        if (
            self.max_hessian_calls is not None
            and add_hessian > 0
            and self.n_hessian_calls + add_hessian > self.max_hessian_calls
        ):
            raise OracleBudgetExceededError(
                f"Track B ({self.name}) analytic Hessian budget exceeded: "
                f"used={self.n_hessian_calls}, requested={add_hessian}, cap={self.max_hessian_calls}."
            )
        if (
            self.max_hvp_calls is not None
            and add_hvp > 0
            and self.n_hvp_calls + add_hvp > self.max_hvp_calls
        ):
            raise OracleBudgetExceededError(
                f"Track B ({self.name}) analytic HVP budget exceeded: "
                f"used={self.n_hvp_calls}, requested={add_hvp}, cap={self.max_hvp_calls}."
            )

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
            "hvp_call_weight": int(self.hvp_call_weight),
            "n_cache_hits": int(self.n_cache_hits),
            "n_failures": int(self.n_failures),
            "n_warm_starts": int(self.n_warm_starts),
            "n_cold_starts": int(self.n_cold_starts),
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
            "max_hvp_calls": self.max_hvp_calls,
            "remaining_calls": (self.max_calls - self.total_calls) if self.max_calls is not None else None,
        }

    def get_provenance(self) -> dict[str, Any]:
        gqc_mod = sys.modules.get("generativeqc")
        version = str(getattr(gqc_mod, "__version__", "unknown")) if gqc_mod is not None else None
        return {
            "engine_track": self.engine_track,
            "engine_name": self.name,
            "method": f"{self.method}/{self.basis}",
            "rks_method": self.rks_method,
            "uks_method": self.uks_method,
            "basis": self.basis,
            "basis_representation": self.basis_representation,
            "device": self.device,
            "second_order_device": self.second_order_device,
            "device_id": self.device_id,
            "density_fitting": self.density_fitting,
            "precision": self.precision,
            "max_iterations": self.max_iterations,
            "energy_tolerance": self.energy_tolerance,
            "density_tolerance": self.density_tolerance,
            "ks_options": _serialize_ks_options(self.ks_options),
            "force_uks": self.force_uks,
            "use_prepare_batch": self.use_prepare_batch,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
            "artifact_cache_dir": str(self.artifact_cache_dir),
            "second_order_budgets_bytes": {
                "grid_budget_bytes": self.grid_budget_bytes,
                "integral_budget_bytes": self.integral_budget_bytes,
                "output_budget_bytes": self.output_budget_bytes,
                "response_budget_bytes": self.response_budget_bytes,
                "numeric_budget_bytes": self.numeric_budget_bytes,
                "max_nonlocal_pairs": self.max_nonlocal_pairs,
                "max_eri_primitives": self.max_eri_primitives,
                "max_map_terms": self.max_map_terms,
                "block_size": self.block_size,
            },
            "version": version,
            "executed_backends_seen": sorted(self.executed_backends_seen),
            "capability_metadata": dict(self.capability_metadata),
            "cross_fallback_allowed": False,
        }

    def clear_prepared_batches(self) -> None:
        batches = getattr(self, "_prepared_batches", None)
        if not batches:
            return
        while batches:
            _, pb = batches.popitem(last=False)
            close_fn = getattr(pb, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def close(self) -> None:
        self.clear_prepared_batches()
        for calc in getattr(self, "_calcs", {}).values():
            clr = getattr(calc, "clear_cache", None)
            if callable(clr):
                try:
                    clr()
                except Exception:
                    pass

    def __del__(self) -> None:
        self.close()

    def _get_or_prepare_batch(
        self,
        spin_key: str,
        calc: Any,
        systems: list[list[tuple[str, tuple[float, float, float]]]],
        charges: list[int],
        mults: list[int],
    ) -> tuple[Any, bool]:
        sig = (
            spin_key,
            tuple(
                (tuple(sym for sym, _ in atoms), q, m)
                for atoms, q, m in zip(systems, charges, mults, strict=True)
            ),
        )
        if sig in self._prepared_batches:
            self._prepared_batches.move_to_end(sig)
            return self._prepared_batches[sig], True
        pb = calc.prepare_batch(systems, charges=charges, multiplicities=mults, warm_start=True)
        self._prepared_batches[sig] = pb
        while len(self._prepared_batches) > self.max_prepared_batches:
            _, old = self._prepared_batches.popitem(last=False)
            close_fn = getattr(old, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        return pb, False

    @staticmethod
    def _extract_s2(res_obj: Any, *, uhf: int, spin_key: str, ok: bool) -> float:
        if not ok:
            return float("nan")
        if int(uhf) == 0 and spin_key == "rks":
            return 0.0
        for attr in ("s2", "spin_squared", "s2_expectation"):
            val = getattr(res_obj, attr, None)
            if val is not None:
                fv = float(_to_numpy_f64(val).item())
                if np.isfinite(fv):
                    return fv
        # Never silently substitute exact_s2 when open-shell <S^2> is not exposed.
        return float("nan")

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

        converted = [_mol_to_gqc_inputs(m) for m in molecules]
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

        uncached_by_spin: dict[str, list[int]] = {}
        cache_keys: dict[int, str] = {}
        hits = 0
        for i, mol in enumerate(molecules):
            sk = self._spin_key(int(mol.uhf))
            if self._cache is not None:
                sig = self._method_signature(sk)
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
            uncached_by_spin.setdefault(sk, []).append(i)

        self.n_cache_hits += hits
        n_miss = sum(len(v) for v in uncached_by_spin.values())
        props: tuple[str, ...] = ("energy", "forces") if want_forces else ("energy",)
        total_elapsed = 0.0

        if n_miss > 0:
            # Fail-closed capability & budget checks before executing any SCF.
            self._check_budget(n_miss)
            calcs_ready: dict[str, tuple[Any, dict[str, Any]]] = {}
            for sk in uncached_by_spin:
                calc, meta = self._get_calculator(sk)
                if want_forces and "forces" not in meta.get("supported_properties", ()):
                    raise ValueError(
                        f"GenerativeQC method {meta['method']!r} on device={self.device!r} does not "
                        f"advertise 'forces' in supported_properties={meta.get('supported_properties')}. "
                        "(Zero cross-fallback.)"
                    )
                calcs_ready[sk] = (calc, meta)

            for sk, idxs in uncached_by_spin.items():
                calc, meta = calcs_ready[sk]
                use_batch = (
                    self.use_prepare_batch
                    and sk not in self._batch_disabled
                    and bool(meta.get("supports_batch", False))
                    and hasattr(calc, "prepare_batch")
                )
                self.total_calls += len(idxs)
                if want_forces:
                    self.n_force_calls += len(idxs)
                else:
                    self.n_energy_calls += len(idxs)

                if use_batch:
                    systems = [converted[i][0] for i in idxs]
                    coords_list = [converted[i][1] for i in idxs]
                    charges = [converted[i][2] for i in idxs]
                    mults = [converted[i][3] for i in idxs]
                    pb = None
                    try:
                        pb, reused = self._get_or_prepare_batch(sk, calc, systems, charges, mults)
                    except (NotImplementedError, TypeError) as exc:
                        self._batch_disabled.add(sk)
                        self.last_error = f"prepare_batch disabled ({sk}): {type(exc).__name__}: {exc}"
                        use_batch = False

                if use_batch and pb is not None:
                    t0 = time.perf_counter()
                    b_res: Any = None
                    batch_err: str | None = None
                    try:
                        b_res = pb.execute(
                            coordinates=coords_list if reused else None,
                            strict=False,
                            properties=props,
                        )
                    except Exception as exc:
                        batch_err = f"{type(exc).__name__}: {exc}"
                    finally:
                        elapsed = time.perf_counter() - t0
                        total_elapsed += elapsed
                        self._record_sp_timing(elapsed, len(idxs))

                    if batch_err is not None:
                        for orig_i in idxs:
                            errors[orig_i] = batch_err
                            self.n_failures += 1
                            self.n_cold_starts += 1
                        self.last_error = batch_err
                    else:
                        items = tuple(getattr(b_res, "items", ()))
                        if len(items) != len(idxs):
                            msg = f"PreparedBatch returned {len(items)} items for {len(idxs)} inputs."
                            for orig_i in idxs:
                                errors[orig_i] = msg
                                self.n_failures += 1
                                self.n_cold_starts += 1
                            self.last_error = msg
                        else:
                            for item, orig_i in zip(items, idxs, strict=True):
                                mol = molecules[orig_i]
                                warm_counted = False
                                try:
                                    backend = getattr(item, "executed_backend", None)
                                    if backend:
                                        self.executed_backends_seen.add(str(backend))
                                    if bool(getattr(item, "warm_start_used", False)):
                                        self.n_warm_starts += 1
                                    else:
                                        self.n_cold_starts += 1
                                    warm_counted = True
                                    succeeded = bool(getattr(item, "succeeded", True))
                                    item_conv = bool(getattr(item, "converged", False))
                                    e_raw = getattr(item, "energy", None)
                                    e_val = float(e_raw) if e_raw is not None else float("nan")
                                    ok = succeeded and item_conv and bool(np.isfinite(e_val))
                                    if not ok:
                                        msg = str(getattr(item, "status_message", "") or "batch_item_failed")
                                        errors[orig_i] = msg
                                        self.n_failures += 1
                                        self.last_error = msg
                                        continue
                                    if want_forces and forces_out is not None:
                                        f_raw = getattr(item, "forces", None)
                                        if f_raw is None:
                                            ok = False
                                            errors[orig_i] = "missing_forces"
                                        else:
                                            f_arr = _to_numpy_f64(f_raw).reshape(mol.n_atoms, 3)
                                            if not bool(np.all(np.isfinite(f_arr))):
                                                ok = False
                                                errors[orig_i] = "nonfinite_forces"
                                            else:
                                                forces_out[orig_i] = f_arr
                                    if not ok:
                                        self.n_failures += 1
                                        self.last_error = errors[orig_i]
                                        continue
                                    energies[orig_i] = e_val
                                    conv[orig_i] = True
                                    s2[orig_i] = self._extract_s2(item, uhf=int(mol.uhf), spin_key=sk, ok=True)
                                except Exception as exc:
                                    if not warm_counted:
                                        self.n_cold_starts += 1
                                    msg = f"{type(exc).__name__}: {exc}"
                                    errors[orig_i] = msg
                                    self.n_failures += 1
                                    self.last_error = msg
                else:
                    for orig_i in idxs:
                        mol = molecules[orig_i]
                        atoms, _, q_int, mult = converted[orig_i]
                        t0 = time.perf_counter()
                        res: Any = None
                        sp_err: str | None = None
                        try:
                            res = calc.singlepoint(
                                atoms,
                                charge=q_int,
                                multiplicity=mult,
                                properties=props,
                            )
                        except Exception as exc:
                            sp_err = f"{type(exc).__name__}: {exc}"
                        finally:
                            elapsed = time.perf_counter() - t0
                            total_elapsed += elapsed
                            self._record_sp_timing(elapsed, 1)
                            self.n_cold_starts += 1

                        if sp_err is not None:
                            errors[orig_i] = sp_err
                            self.n_failures += 1
                            self.last_error = sp_err
                            continue
                        try:
                            backend = getattr(res, "executed_backend", None)
                            if backend:
                                self.executed_backends_seen.add(str(backend))
                            e_raw = getattr(res, "energy", None)
                            e_val = float(e_raw) if e_raw is not None else float("nan")
                            ok = bool(getattr(res, "converged", False)) and bool(np.isfinite(e_val))
                            if not ok:
                                errors[orig_i] = "scf_not_converged"
                                self.n_failures += 1
                                self.last_error = errors[orig_i]
                                continue
                            if want_forces and forces_out is not None:
                                f_raw = getattr(res, "forces", None)
                                if f_raw is None:
                                    ok = False
                                    errors[orig_i] = "missing_forces"
                                else:
                                    f_arr = _to_numpy_f64(f_raw).reshape(mol.n_atoms, 3)
                                    if not bool(np.all(np.isfinite(f_arr))):
                                        ok = False
                                        errors[orig_i] = "nonfinite_forces"
                                    else:
                                        forces_out[orig_i] = f_arr
                            if not ok:
                                self.n_failures += 1
                                self.last_error = errors[orig_i]
                                continue
                            energies[orig_i] = e_val
                            conv[orig_i] = True
                            s2[orig_i] = self._extract_s2(res, uhf=int(mol.uhf), spin_key=sk, ok=True)
                        except Exception as exc:
                            msg = f"{type(exc).__name__}: {exc}"
                            errors[orig_i] = msg
                            self.n_failures += 1
                            self.last_error = msg

                # Persist converged evaluations into Track B's isolated cache
                if self._cache is not None:
                    for orig_i in idxs:
                        if conv[orig_i] and orig_i in cache_keys:
                            arr_payload: dict[str, np.ndarray] = {}
                            if want_forces and forces_out is not None:
                                arr_payload["forces"] = forces_out[orig_i]
                            self._cache.put(
                                cache_keys[orig_i],
                                {
                                    "energy_eh": float(energies[orig_i]),
                                    "s2_expectation": (
                                        float(s2[orig_i]) if np.isfinite(s2[orig_i]) else None
                                    ),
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
            gpu_sec=total_elapsed,
        )

    def compute_hessian_cart(self, molecule: MoleculeInput) -> HessianResult:
        """Compute native analytic Cartesian Hessian ``(3N, 3N)`` in ``Eh / bohr^2``.

        Fails closed with ``calls_consumed=0`` when ``'hessian'`` is absent from
        ``calc.capabilities.supported_second_order``. Never falls back to finite
        differences or Track A (``PySCFDftOracle``).
        """
        self.validate_molecule(molecule)
        sk = self._spin_key(int(molecule.uhf))
        method_label = f"analytic_generativeqc_{self._method_for_spin(sk)}"
        atoms, _, q_int, mult = _mol_to_gqc_inputs(molecule)

        so_dev = self.second_order_device or self.device
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = self._cache.make_key("hess", self._method_signature(sk, device=so_dev), molecule)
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
                        metadata={"cached": True, "device": so_dev},
                    )

        calc, cap_meta = self._get_calculator(sk, for_second_order=True)
        if "hessian" not in cap_meta.get("supported_second_order", ()) or not hasattr(calc, "hessian"):
            msg = (
                f"analytic_hessian_unsupported: {cap_meta['method']!r} "
                f"supported_second_order={cap_meta.get('supported_second_order')}"
            )
            self.last_error = msg
            return HessianResult(
                hessian_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                calls_consumed=0,
                hessian_calls_consumed=0,
                error=msg,
                metadata={"capability_metadata": cap_meta},
            )

        self._check_budget(self.hessian_call_weight, add_hessian=1)
        self.total_calls += self.hessian_call_weight
        self.n_hessian_calls += 1
        self.artifact_cache_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            extra_kw = _filter_second_order_kwargs(
                calc.hessian,
                calc,
                {
                    "grid_budget_bytes": self.grid_budget_bytes,
                    "integral_budget_bytes": self.integral_budget_bytes,
                    "output_budget_bytes": self.output_budget_bytes,
                    "response_budget_bytes": self.response_budget_bytes,
                    "numeric_budget_bytes": self.numeric_budget_bytes,
                    "max_nonlocal_pairs": self.max_nonlocal_pairs,
                    "max_eri_primitives": self.max_eri_primitives,
                    "max_map_terms": self.max_map_terms,
                    "block_size": self.block_size,
                },
            )
            h_res = calc.hessian(
                atoms,
                charge=q_int,
                multiplicity=mult,
                cache=str(self.artifact_cache_dir),
                **extra_kw,
            )
            elapsed = time.perf_counter() - t0
            self.hessian_gpu_sec += elapsed
            if not bool(getattr(h_res, "converged", True)):
                msg = str(getattr(h_res, "status_message", "") or "hessian_not_converged")
                self.n_failures += 1
                self.last_error = msg
                return HessianResult(
                    hessian_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    calls_consumed=self.hessian_call_weight,
                    hessian_calls_consumed=1,
                    gpu_sec=elapsed,
                    error=msg,
                )
            raw = getattr(h_res, "matrix", h_res)
            h_arr = _to_numpy_f64(raw)
            n_at = molecule.n_atoms
            if h_arr.ndim == 4 and h_arr.shape == (n_at, n_at, 3, 3):
                h_cart = h_arr.transpose(0, 2, 1, 3).reshape(3 * n_at, 3 * n_at)
            elif h_arr.shape == (3 * n_at, 3 * n_at):
                h_cart = h_arr.copy()
            else:
                msg = f"unexpected_hessian_shape:{h_arr.shape}"
                self.n_failures += 1
                self.last_error = msg
                return HessianResult(
                    hessian_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    calls_consumed=self.hessian_call_weight,
                    hessian_calls_consumed=1,
                    gpu_sec=elapsed,
                    error=msg,
                )
            if not bool(np.all(np.isfinite(h_cart))):
                msg = "nonfinite_hessian"
                self.n_failures += 1
                self.last_error = msg
                return HessianResult(
                    hessian_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    calls_consumed=self.hessian_call_weight,
                    hessian_calls_consumed=1,
                    gpu_sec=elapsed,
                    error=msg,
                )
            # GenerativeQC documents that raw Hessian matrices are never post-hoc symmetrized;
            # record max asymmetry before symmetrizing for eigendecomposition.
            asym = float(np.max(np.abs(h_cart - h_cart.T)))
            h_sym = 0.5 * (h_cart + h_cart.T)
            if self._cache is not None and cache_key is not None:
                self._cache.put(
                    cache_key,
                    {"method": method_label, "raw_asymmetry_max": asym},
                    {"hessian": h_sym},
                )
            return HessianResult(
                hessian_cart_eh_bohr2=h_sym,
                converged=True,
                method=method_label,
                calls_consumed=self.hessian_call_weight,
                hessian_calls_consumed=1,
                gpu_sec=elapsed,
                raw_asymmetry_max=asym,
                metadata={"capability_metadata": cap_meta},
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.hessian_gpu_sec += elapsed
            msg = f"{type(exc).__name__}: {exc}"
            self.n_failures += 1
            self.last_error = msg
            return HessianResult(
                hessian_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                calls_consumed=self.hessian_call_weight,
                hessian_calls_consumed=1,
                gpu_sec=elapsed,
                error=msg,
            )

    def compute_hvp_cart(
        self, molecule: MoleculeInput, direction_bohr: np.ndarray
    ) -> HVPResult:
        """Compute native analytic Cartesian Hessian-vector product ``(N, 3)`` in ``Eh / bohr^2``.

        ``direction_bohr`` must be finite real with shape ``(N, 3)`` in Bohr.
        Fails closed with ``calls_consumed=0`` when ``'hvp'`` is unsupported.
        """
        self.validate_molecule(molecule)
        sk = self._spin_key(int(molecule.uhf))
        method_label = f"analytic_hvp_generativeqc_{self._method_for_spin(sk)}"
        atoms, _, q_int, mult = _mol_to_gqc_inputs(molecule)
        dir_arr = np.asarray(direction_bohr, dtype=np.float64).reshape(molecule.n_atoms, 3)
        if not bool(np.all(np.isfinite(dir_arr))):
            raise ValueError("HVP direction_bohr must be finite real.")

        so_dev = self.second_order_device or self.device
        cache_key: str | None = None
        if self._cache is not None:
            cache_key = self._cache.make_key(
                "hvp", self._method_signature(sk, device=so_dev), molecule, extra_vec_bohr=dir_arr
            )
            hit = self._cache.get(cache_key)
            if hit is not None:
                meta, arrs = hit
                if "hvp" in arrs:
                    self.n_cache_hits += 1
                    return HVPResult(
                        hvp_cart_eh_bohr2=np.asarray(arrs["hvp"], dtype=np.float64).reshape(
                            molecule.n_atoms, 3
                        ),
                        converged=True,
                        method=str(meta.get("method", method_label)),
                        calls_consumed=0,
                        hvp_calls_consumed=0,
                        gpu_sec=0.0,
                        from_cache=True,
                        metadata={"cached": True, "device": so_dev},
                    )

        calc, cap_meta = self._get_calculator(sk, for_second_order=True)
        if "hvp" not in cap_meta.get("supported_second_order", ()) or not hasattr(
            calc, "hessian_vector_product"
        ):
            msg = (
                f"analytic_hvp_unsupported: {cap_meta['method']!r} "
                f"supported_second_order={cap_meta.get('supported_second_order')}"
            )
            self.last_error = msg
            return HVPResult(
                hvp_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                calls_consumed=0,
                hvp_calls_consumed=0,
                error=msg,
                metadata={"capability_metadata": cap_meta},
            )

        self._check_budget(self.hvp_call_weight, add_hvp=1)
        self.total_calls += self.hvp_call_weight
        self.n_hvp_calls += 1
        self.artifact_cache_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            extra_kw = _filter_second_order_kwargs(
                calc.hessian_vector_product,
                calc,
                {
                    "grid_budget_bytes": self.grid_budget_bytes,
                    "integral_budget_bytes": self.integral_budget_bytes,
                    "response_budget_bytes": self.response_budget_bytes,
                    "numeric_budget_bytes": self.numeric_budget_bytes,
                    "max_nonlocal_pairs": self.max_nonlocal_pairs,
                    "max_eri_primitives": self.max_eri_primitives,
                    "max_map_terms": self.max_map_terms,
                },
            )
            r_obj = calc.hessian_vector_product(
                atoms,
                dir_arr,
                charge=q_int,
                multiplicity=mult,
                cache=str(self.artifact_cache_dir),
                **extra_kw,
            )
            elapsed = time.perf_counter() - t0
            self.hvp_gpu_sec += elapsed
            if not bool(getattr(r_obj, "converged", True)):
                msg = str(getattr(r_obj, "status_message", "") or "hvp_not_converged")
                self.n_failures += 1
                self.last_error = msg
                return HVPResult(
                    hvp_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    calls_consumed=self.hvp_call_weight,
                    hvp_calls_consumed=1,
                    gpu_sec=elapsed,
                    error=msg,
                )
            raw = getattr(r_obj, "value", r_obj)
            val = _to_numpy_f64(raw).reshape(molecule.n_atoms, 3)
            if not bool(np.all(np.isfinite(val))):
                msg = "nonfinite_hvp"
                self.n_failures += 1
                self.last_error = msg
                return HVPResult(
                    hvp_cart_eh_bohr2=None,
                    converged=False,
                    method=method_label,
                    calls_consumed=self.hvp_call_weight,
                    hvp_calls_consumed=1,
                    gpu_sec=elapsed,
                    error=msg,
                )
            if self._cache is not None and cache_key is not None:
                self._cache.put(cache_key, {"method": method_label}, {"hvp": val})
            return HVPResult(
                hvp_cart_eh_bohr2=val,
                converged=True,
                method=method_label,
                calls_consumed=self.hvp_call_weight,
                hvp_calls_consumed=1,
                gpu_sec=elapsed,
                metadata={"capability_metadata": cap_meta},
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            self.hvp_gpu_sec += elapsed
            msg = f"{type(exc).__name__}: {exc}"
            self.n_failures += 1
            self.last_error = msg
            return HVPResult(
                hvp_cart_eh_bohr2=None,
                converged=False,
                method=method_label,
                calls_consumed=self.hvp_call_weight,
                hvp_calls_consumed=1,
                gpu_sec=elapsed,
                error=msg,
            )


__all__ = [
    "DEFAULT_GQC_BASIS",
    "DEFAULT_GQC_GRID_BUDGET_BYTES",
    "DEFAULT_GQC_INTEGRAL_BUDGET_BYTES",
    "DEFAULT_GQC_METHOD",
    "DEFAULT_GQC_NUMERIC_BUDGET_BYTES",
    "DEFAULT_GQC_OUTPUT_BUDGET_BYTES",
    "DEFAULT_GQC_RESPONSE_BUDGET_BYTES",
    "GenerativeQCOracle",
    "resolve_gqc_spin_methods",
]
