"""Torch-free single-engine ``geomeTRIC`` TRIC saddle and minimum optimization wrappers.

Centralizes lazy ``geometric`` imports (strictly fail-closed with zero silent fallback),
the single-oracle ``Engine`` adapter (Bohr/Angstrom conversion, cached step-0 reuse,
budget/SCF error handling), isolated temporary-directory logging restoration, and final
trajectory state selection for both transition-state optimization and local-minimum
relaxation.
"""
from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np

from rxnrlvr.geometry import (
    ANGSTROM_PER_BOHR,
    AU_TO_CM1,
    BOHR_PER_ANGSTROM,
    Z_TO_SYMBOL,
)
from rxnrlvr.oracles import (
    MoleculeInput,
    OracleBudgetExceededError,
    QuantumOracle,
)
from rxnrlvr.qct.dynamics import (
    PRFOResult,
    atomic_masses_au,
    project_tr_rot_basis,
)

HessianFn = Callable[
    [QuantumOracle, MoleculeInput],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int],
]

# Unified state tuple stored by the single-oracle geomeTRIC Engine:
# (coords_ang, energy_eh, forces_eh_bohr, s2_val, grad_rms_eh_bohr, grad_max_eh_bohr)
_GeomState = tuple[np.ndarray, float, np.ndarray, float, float, float]

_LOG_INI_TEMPLATE: str = (
    "[loggers]\nkeys=root\n"
    "[handlers]\nkeys=file_handler\n"
    "[formatters]\nkeys=formatter\n"
    "[logger_root]\nlevel=WARNING\nhandlers=file_handler\n"
    "[handler_file_handler]\nclass=logging.FileHandler\nlevel=WARNING\n"
    "formatter=formatter\nargs=(r'%(logfilename)s', 'w')\n"
    "[formatter_formatter]\nformat=%(message)s\n"
)


def _import_geometric(
    caller_label: str,
) -> tuple[type[Any], type[BaseException], tuple[type[BaseException], ...], type[Any], Callable[..., Any]]:
    """Lazily import ``geometric`` components or fail closed with :class:`RuntimeError`."""
    try:
        from geometric import errors as _geom_errors
        from geometric.engine import Engine as _GeometricEngine
        from geometric.errors import EngineError as _GeometricEngineError
        from geometric.errors import GeomOptNotConvergedError as _GeometricNotConvError
        from geometric.molecule import Molecule as _GeometricMolecule
        from geometric.optimize import run_optimizer as _geometric_run_optimizer
    except ImportError as exc:
        raise RuntimeError(
            f"{caller_label} requires the 'geometric' package "
            "(not installed in this environment; zero silent fallback)."
        ) from exc

    geom_base_err = getattr(_geom_errors, "Error", None)
    geom_exc_types: tuple[type[BaseException], ...] = (
        _GeometricNotConvError,
        _GeometricEngineError,
        RuntimeError,
        ValueError,
        OSError,
    ) + (
        (geom_base_err,)
        if isinstance(geom_base_err, type) and issubclass(geom_base_err, BaseException)
        else ()
    )
    return (
        _GeometricEngine,
        _GeometricEngineError,
        geom_exc_types,
        _GeometricMolecule,
        _geometric_run_optimizer,
    )


def _build_geometric_molecule(
    molecule_cls: type[Any],
    atomic_numbers: np.ndarray,
    pos0_ang: np.ndarray,
) -> Any:
    mol_g = molecule_cls()
    mol_g.elem = [Z_TO_SYMBOL.get(int(zi), "X") for zi in atomic_numbers]
    mol_g.xyzs = [pos0_ang.copy()]
    if hasattr(mol_g, "build_topology") and callable(mol_g.build_topology):
        mol_g.build_topology()
    return mol_g


def _create_single_oracle_engine(
    engine_cls: type[Any],
    engine_error_cls: type[BaseException],
    mol_g: Any,
    *,
    oracle: QuantumOracle,
    atomic_numbers: np.ndarray,
    charge: float,
    uhf: int,
    pos0_ang: np.ndarray,
    pos0_bohr: np.ndarray,
    e0: float,
    f0_arr: np.ndarray,
    s2_0: float,
    scf_error_msg: str,
) -> Any:
    """Create a ``geomeTRIC`` custom engine wrapping a single isolated :class:`QuantumOracle`."""
    n = int(len(atomic_numbers))
    z_arr = np.asarray(atomic_numbers, dtype=np.int32).reshape(-1)
    mol_check = MoleculeInput(z_arr, pos0_ang, charge=charge, uhf=uhf)
    q_val = mol_check.charge
    u_val = mol_check.uhf
    grms0 = float(np.sqrt(np.mean(f0_arr * f0_arr)))
    gmax0 = float(np.max(np.abs(f0_arr)))

    class _SingleOracleGeometricEngine(engine_cls):  # type: ignore[valid-type, misc]
        def __init__(self, molecule: Any) -> None:
            super().__init__(molecule)
            self.extra_calls: int = 0
            self.n_evals: int = 0
            self.used_initial: bool = False
            self.budget_exhausted: bool = False
            self.scf_failed: bool = False
            self.min_grad_rms: float = grms0
            init_state: _GeomState = (
                pos0_ang.copy(),
                float(e0),
                f0_arr.copy(),
                float(s2_0),
                grms0,
                gmax0,
            )
            self.last_state: _GeomState = init_state
            self.best_state: _GeomState = init_state
            self.states: list[_GeomState] = [init_state]

        def calc_new(self, coords: np.ndarray, dirname: str) -> dict[str, Any]:
            _ = dirname
            coords_b = np.asarray(coords, dtype=np.float64).reshape(n, 3)
            if (not self.used_initial) and float(np.max(np.abs(coords_b - pos0_bohr))) < 1.0e-10:
                self.used_initial = True
                self.n_evals += 1
                return {
                    "energy": float(e0),
                    "gradient": (-f0_arr).ravel().copy(),
                }
            coords_ang = coords_b * ANGSTROM_PER_BOHR
            mol_try = MoleculeInput(z_arr, coords_ang, charge=q_val, uhf=u_val)
            try:
                e_new, f_new, ok_new, s2_new = oracle.evaluate_one(mol_try, want_forces=True)
            except OracleBudgetExceededError:
                self.budget_exhausted = True
                raise
            self.extra_calls += 1
            self.n_evals += 1
            if (
                (not ok_new)
                or f_new is None
                or (not np.isfinite(e_new))
                or (not bool(np.all(np.isfinite(f_new))))
            ):
                self.scf_failed = True
                raise engine_error_cls(scf_error_msg)
            f_arr = np.asarray(f_new, dtype=np.float64).reshape(n, 3)
            rms_new = float(np.sqrt(np.mean(f_arr * f_arr)))
            max_new = float(np.max(np.abs(f_arr)))
            st: _GeomState = (
                coords_ang.copy(),
                float(e_new),
                f_arr.copy(),
                float(s2_new),
                rms_new,
                max_new,
            )
            self.last_state = st
            self.states.append(st)
            if rms_new < self.min_grad_rms:
                self.min_grad_rms = rms_new
                self.best_state = st
            return {
                "energy": float(e_new),
                "gradient": (-f_arr).ravel().copy(),
            }

    return _SingleOracleGeometricEngine(mol_g)


def _run_geometric_with_isolated_logging(
    run_optimizer: Callable[..., Any],
    *,
    engine: Any,
    geom_exc_types: tuple[type[BaseException], ...],
    tmp_prefix: str,
    opt_prefix: str,
    transition: bool,
    maxiter: int,
    trust: float,
    tmax: float,
    convergence_grms: float,
    convergence_gmax: float,
    convergence_energy: float,
    convergence_drms: float,
    convergence_dmax: float,
    init_hess_cart: np.ndarray | None = None,
) -> tuple[Any, bool]:
    """Run ``geometric.optimize.run_optimizer`` inside a clean tempdir and restore logging."""
    progress: Any = None
    geom_converged = False

    root_logger = logging.getLogger()
    prev_handlers = list(root_logger.handlers)
    prev_level = root_logger.level
    prev_disabled = {
        name: lg.disabled
        for name, lg in list(logging.Logger.manager.loggerDict.items())
        if isinstance(lg, logging.Logger)
    }

    with tempfile.TemporaryDirectory(prefix=tmp_prefix) as tmpdir:
        if init_hess_cart is not None:
            hess_path = os.path.join(tmpdir, "init_hess.txt")
            np.savetxt(hess_path, init_hess_cart, fmt="%.16e")
            hessian_arg = f"file:{hess_path}"
        else:
            hessian_arg = "never"

        log_ini_path = os.path.join(tmpdir, "log.ini")
        with open(log_ini_path, "w", encoding="utf-8") as fh:
            fh.write(_LOG_INI_TEMPLATE)

        try:
            progress = run_optimizer(
                customengine=engine,
                prefix=os.path.join(tmpdir, opt_prefix),
                logIni=log_ini_path,
                transition=bool(transition),
                coordsys="tric",
                hessian=hessian_arg,
                frequency=False,
                maxiter=int(maxiter),
                trust=float(trust),
                tmax=float(tmax),
                convergence_grms=float(convergence_grms),
                convergence_gmax=float(convergence_gmax),
                convergence_energy=float(convergence_energy),
                convergence_drms=float(convergence_drms),
                convergence_dmax=float(convergence_dmax),
                verbose=False,
            )
            geom_converged = True
        except OracleBudgetExceededError:
            engine.budget_exhausted = True
        except geom_exc_types:
            geom_converged = False
        finally:
            cur_handlers = list(root_logger.handlers)
            for hdl in cur_handlers:
                if hdl not in prev_handlers:
                    root_logger.removeHandler(hdl)
                    try:
                        hdl.close()
                    except Exception:
                        pass
            root_logger.handlers[:] = prev_handlers
            root_logger.setLevel(prev_level)
            for name, was_disabled in prev_disabled.items():
                lg = logging.Logger.manager.loggerDict.get(name)
                if isinstance(lg, logging.Logger):
                    lg.disabled = was_disabled

    return progress, geom_converged


def _match_progress_state(
    progress: Any,
    states: list[_GeomState],
    n_atoms: int,
    fallback: _GeomState,
) -> _GeomState:
    if progress is not None and hasattr(progress, "xyzs") and len(progress.xyzs) > 0:
        x_prog = np.asarray(progress.xyzs[-1], dtype=np.float64).reshape(n_atoms, 3)
        for st in reversed(states):
            if float(np.max(np.abs(st[0] - x_prog))) < 1.0e-7:
                return st
    return fallback


def geometric_tric_optimize_saddle(
    oracle: QuantumOracle,
    mol_init: MoleculeInput,
    *,
    hessian_method: str,
    hessian_fn: HessianFn | None = None,
    seed_hessian_mw: np.ndarray | None = None,
    seed_vecs_mw: np.ndarray | None = None,
    n_lanczos: int = 14,
    use_analytic_hvp: bool = True,
    grid_response: bool | None = None,
    max_steps: int = 80,
    grad_rms_tol: float = 1.0e-3,
    grad_max_tol: float = 2.5e-3,
    trust_bohr_init: float = 0.10,
    trust_max: float = 0.30,
    eps_bohr: float = 2.0e-3,
    ts_nu2_min_cm1: float = -20.0,
    final_hessian_on_fail: bool = False,
    convergence_energy: float = 1.0e-2,
    convergence_drms: float = 1.0e-1,
    convergence_dmax: float = 2.0e-1,
    compute_hessian_fn: Callable[..., Any] | None = None,
    classify_curvature_fn: Callable[..., Any] | None = None,
) -> tuple[PRFOResult, str]:
    """Single-engine TRIC transition-state optimization via ``geomeTRIC`` (lazy import).

    Fails closed with :class:`RuntimeError` if ``geometric`` is unavailable (zero silent
    fallback). Passes the initial pluggable single-engine Cartesian Hessian via
    ``hessian="file:<path>"`` (Eh/bohr^2) so ``geomeTRIC`` never invokes unbudgeted internal
    finite-difference Hessians. Re-verifies the final stationary geometry with the exact same
    single-engine ``compute_hessian_mw_for_oracle`` helper as P-RFO.
    """
    engine_cls, engine_err_cls, geom_exc_types, mol_cls, run_optimizer = _import_geometric(
        "optimizer='geometric_tric'"
    )

    if compute_hessian_fn is None or classify_curvature_fn is None:
        import rxnrlvr.crn.certify as _certify_mod

        if compute_hessian_fn is None:
            compute_hessian_fn = _certify_mod.compute_hessian_mw_for_oracle
        if classify_curvature_fn is None:
            classify_curvature_fn = _certify_mod._classify_saddle_curvature

    n = mol_init.n_atoms
    masses_au = atomic_masses_au(mol_init.atomic_numbers)
    sqrt_m3 = np.repeat(np.sqrt(masses_au), 3)
    pos0_ang = np.asarray(mol_init.coords_ang, dtype=np.float64).reshape(n, 3).copy()
    pos0_bohr = pos0_ang * BOHR_PER_ANGSTROM

    def _empty_result(
        *,
        coords_ang: np.ndarray,
        energy_eh: float,
        rms_f: float,
        max_f: float,
        calls_used: int,
        steps_used: int,
        s2_val: float,
        init_rms: float,
        min_rms: float,
        budget_hit: bool,
    ) -> PRFOResult:
        sc = float(s2_val - mol_init.exact_s2) if np.isfinite(s2_val) else float("nan")
        res_empty = PRFOResult(
            converged=False,
            is_index1_saddle=False,
            coords_ang=coords_ang,
            energy_eh=float(energy_eh),
            grad_rms_eh_bohr=float(rms_f),
            grad_max_eh_bohr=float(max_f),
            nu1_cm1=0.0,
            nu2_cm1=0.0,
            n_imag=0,
            freqs_cm1=np.zeros(0),
            evals_int=np.zeros(0),
            evecs_mw=np.zeros((3 * n, 0)),
            steps_done=int(steps_used),
            oracle_calls=int(calls_used),
            spin_contamination=max(0.0, sc) if np.isfinite(sc) else float("nan"),
            budget_exhausted=bool(budget_hit),
            init_grad_rms_eh_bohr=float(init_rms),
            min_grad_rms_eh_bohr=float(min_rms),
            final_grad_rms_eh_bohr=float(rms_f),
            optimizer="geometric_tric",
            curvature_unconfirmed=False,
        )
        return res_empty

    calls = 0
    try:
        e0, f0, ok0, s2_0 = oracle.evaluate_one(mol_init, want_forces=True)
        calls += 1
    except OracleBudgetExceededError:
        return (
            _empty_result(
                coords_ang=pos0_ang,
                energy_eh=float("nan"),
                rms_f=float("inf"),
                max_f=float("inf"),
                calls_used=calls,
                steps_used=0,
                s2_val=float("nan"),
                init_rms=float("nan"),
                min_rms=float("nan"),
                budget_hit=True,
            ),
            hessian_method,
        )
    if (not ok0) or f0 is None or (not np.isfinite(e0)) or (not bool(np.all(np.isfinite(f0)))):
        return (
            _empty_result(
                coords_ang=pos0_ang,
                energy_eh=float("nan"),
                rms_f=float("inf"),
                max_f=float("inf"),
                calls_used=calls,
                steps_used=0,
                s2_val=float("nan"),
                init_rms=float("nan"),
                min_rms=float("nan"),
                budget_hit=False,
            ),
            hessian_method,
        )

    f0_arr = np.asarray(f0, dtype=np.float64).reshape(n, 3)
    init_grad_rms = float(np.sqrt(np.mean(f0_arr * f0_arr)))
    init_grad_max = float(np.max(np.abs(f0_arr)))

    m_used = str(hessian_method)
    try:
        if seed_hessian_mw is not None and hessian_method == "lanczos":
            h_mw = np.asarray(seed_hessian_mw, dtype=np.float64).reshape(3 * n, 3 * n).copy()
            q_int0 = project_tr_rot_basis(pos0_bohr, masses_au)
            h_int0 = 0.5 * (q_int0.T @ h_mw @ q_int0 + (q_int0.T @ h_mw @ q_int0).T)
            evals, evecs_int0 = np.linalg.eigh(h_int0)
            evecs_mw = q_int0 @ evecs_int0
            freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * AU_TO_CM1
            h_ok = True
            m_used = "seed_hessian_for_prfo"
        else:
            h_mw, evals, evecs_mw, freqs_cm1, h_ok, h_calls, m_used, _ = compute_hessian_fn(
                oracle,
                mol_init,
                hessian_method=hessian_method,
                hessian_fn=hessian_fn,
                eps_bohr=eps_bohr,
                grid_response=grid_response,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=n_lanczos,
                use_analytic_hvp=use_analytic_hvp,
            )
            calls += int(h_calls)
    except OracleBudgetExceededError:
        return (
            _empty_result(
                coords_ang=pos0_ang,
                energy_eh=float(e0),
                rms_f=init_grad_rms,
                max_f=init_grad_max,
                calls_used=calls,
                steps_used=0,
                s2_val=float(s2_0),
                init_rms=init_grad_rms,
                min_rms=init_grad_rms,
                budget_hit=True,
            ),
            m_used,
        )

    if not h_ok:
        return (
            _empty_result(
                coords_ang=pos0_ang,
                energy_eh=float(e0),
                rms_f=init_grad_rms,
                max_f=init_grad_max,
                calls_used=calls,
                steps_used=0,
                s2_val=float(s2_0),
                init_rms=init_grad_rms,
                min_rms=init_grad_rms,
                budget_hit=False,
            ),
            m_used,
        )

    # Convert mass-weighted Hessian back to Cartesian Hessian in Eh/bohr^2 for geomeTRIC
    h_cart_raw = (h_mw * sqrt_m3[:, None]) * sqrt_m3[None, :]
    h_cart0 = 0.5 * (h_cart_raw + h_cart_raw.T)

    # Already stationary at step 0 or max_steps <= 0 -> skip optimizer loop
    if (init_grad_max <= grad_max_tol and init_grad_rms <= grad_rms_tol) or int(max_steps) <= 0:
        steps_done = 0
        pos_fin_ang, e_fin, f_fin, s2_fin = pos0_ang, float(e0), f0_arr, float(s2_0)
        min_grad_rms_seen = init_grad_rms
    else:
        mol_g = _build_geometric_molecule(mol_cls, mol_init.atomic_numbers, pos0_ang)
        eng = _create_single_oracle_engine(
            engine_cls,
            engine_err_cls,
            mol_g,
            oracle=oracle,
            atomic_numbers=mol_init.atomic_numbers,
            charge=mol_init.charge,
            uhf=mol_init.uhf,
            pos0_ang=pos0_ang,
            pos0_bohr=pos0_bohr,
            e0=float(e0),
            f0_arr=f0_arr,
            s2_0=float(s2_0),
            scf_error_msg="Single-engine SCF failed inside geometric_tric",
        )
        trust_init = float(trust_bohr_init)
        tmax_val = max(float(trust_max), trust_init)
        progress, geom_converged = _run_geometric_with_isolated_logging(
            run_optimizer,
            engine=eng,
            geom_exc_types=geom_exc_types,
            tmp_prefix="rxnrlvr_geom_",
            opt_prefix="opt",
            transition=True,
            maxiter=int(max_steps),
            trust=trust_init,
            tmax=tmax_val,
            convergence_grms=float(grad_rms_tol),
            convergence_gmax=float(grad_max_tol),
            convergence_energy=float(convergence_energy),
            convergence_drms=float(convergence_drms),
            convergence_dmax=float(convergence_dmax),
            init_hess_cart=h_cart0,
        )

        calls += int(eng.extra_calls)
        steps_done = max(0, int(eng.n_evals) - 1) if eng.n_evals > 0 else 0
        min_grad_rms_seen = float(eng.min_grad_rms)

        if eng.budget_exhausted:
            lc, le, _lf, ls2, l_rms, l_max = eng.last_state
            return (
                _empty_result(
                    coords_ang=lc,
                    energy_eh=le,
                    rms_f=l_rms,
                    max_f=l_max,
                    calls_used=calls,
                    steps_used=steps_done,
                    s2_val=ls2,
                    init_rms=init_grad_rms,
                    min_rms=min_grad_rms_seen,
                    budget_hit=True,
                ),
                m_used,
            )

        chosen = _match_progress_state(progress, eng.states, n, eng.last_state)
        if not geom_converged:
            b_state = eng.best_state
            b_rms, b_max = b_state[4], b_state[5]
            c_rms, c_max = chosen[4], chosen[5]
            if (b_rms <= grad_rms_tol and b_max <= grad_max_tol) and not (
                c_rms <= grad_rms_tol and c_max <= grad_max_tol
            ):
                chosen = b_state
            elif eng.scf_failed and b_rms < c_rms:
                chosen = b_state
        pos_fin_ang, e_fin, f_fin, s2_fin = chosen[0], chosen[1], chosen[2], chosen[3]

    rms_f = float(np.sqrt(np.mean(f_fin * f_fin)))
    max_f = float(np.max(np.abs(f_fin)))
    opt_conv = bool(max_f <= grad_max_tol and rms_f <= grad_rms_tol)

    final_mol = MoleculeInput(
        mol_init.atomic_numbers, pos_fin_ang, charge=mol_init.charge, uhf=mol_init.uhf
    )
    need_final_geom = steps_done > 0 or (seed_hessian_mw is not None and hessian_method == "lanczos")
    need_final = need_final_geom and (opt_conv or bool(final_hessian_on_fail))
    if need_final:
        try:
            _, evals, evecs_mw, freqs_cm1, h_ok_fin, h_calls_fin, m_used, _ = compute_hessian_fn(
                oracle,
                final_mol,
                hessian_method=hessian_method,
                hessian_fn=hessian_fn,
                eps_bohr=eps_bohr,
                grid_response=grid_response,
                seed_vecs_mw=seed_vecs_mw,
                n_lanczos=n_lanczos,
                use_analytic_hvp=use_analytic_hvp,
            )
            calls += int(h_calls_fin)
        except OracleBudgetExceededError:
            return (
                _empty_result(
                    coords_ang=pos_fin_ang,
                    energy_eh=e_fin,
                    rms_f=rms_f,
                    max_f=max_f,
                    calls_used=calls,
                    steps_used=steps_done,
                    s2_val=s2_fin,
                    init_rms=init_grad_rms,
                    min_rms=min_grad_rms_seen,
                    budget_hit=True,
                ),
                m_used,
            )
    elif not need_final_geom:
        h_ok_fin = True
    else:
        evals = np.zeros(0)
        evecs_mw = np.zeros((3 * n, 0))
        freqs_cm1 = np.zeros(0)
        h_ok_fin = False

    d_int_fin = int(project_tr_rot_basis(pos_fin_ang * BOHR_PER_ANGSTROM, masses_au).shape[1])
    nu1, nu2, n_imag, is_idx1, curv_unconfirmed = classify_curvature_fn(
        freqs_cm1,
        h_ok=h_ok_fin,
        d_int=d_int_fin,
        method_used=m_used,
        ts_nu2_min_cm1=ts_nu2_min_cm1,
    )

    sc_fin = float(s2_fin - mol_init.exact_s2) if np.isfinite(s2_fin) else float("nan")
    res = PRFOResult(
        converged=opt_conv,
        is_index1_saddle=is_idx1,
        coords_ang=final_mol.coords_ang,
        energy_eh=float(e_fin),
        grad_rms_eh_bohr=rms_f,
        grad_max_eh_bohr=max_f,
        nu1_cm1=nu1,
        nu2_cm1=nu2,
        n_imag=n_imag,
        freqs_cm1=freqs_cm1,
        evals_int=evals,
        evecs_mw=evecs_mw,
        steps_done=steps_done,
        oracle_calls=calls,
        spin_contamination=max(0.0, sc_fin) if np.isfinite(sc_fin) else float("nan"),
        budget_exhausted=False,
        init_grad_rms_eh_bohr=init_grad_rms,
        min_grad_rms_eh_bohr=min_grad_rms_seen,
        final_grad_rms_eh_bohr=rms_f,
        optimizer="geometric_tric",
        curvature_unconfirmed=bool(curv_unconfirmed),
    )
    return res, m_used


def relax_minimum_geometric_tric(
    oracle: QuantumOracle,
    z: np.ndarray,
    coords_ang: np.ndarray,
    charge: float,
    uhf: int,
    *,
    max_steps: int = 40,
    grad_rms_tol_eh_bohr: float = 4.5e-4,
    grad_max_tol_eh_bohr: float = 1.2e-3,
    trust: float = 0.10,
    tmax: float = 0.25,
) -> tuple[np.ndarray, float, float, float, bool, int, bool]:
    """Single-engine TRIC local-minimum relaxation via ``geomeTRIC`` (lazy import).

    Fails closed with :class:`RuntimeError` if ``geometric`` is unavailable (zero silent
    fallback). Uses ``transition=False``, ``coordsys="tric"``, ``hessian="never"`` (0 FD
    Hessian calls), and ``frequency=False``.

    Returns ``(best_coords_ang, best_energy_eh, final_grad_rms, final_grad_max,
    converged, n_evals, budget_exhausted)``.
    """
    engine_cls, engine_err_cls, geom_exc_types, mol_cls, run_optimizer = _import_geometric(
        "endpoint_optimizer='geometric_tric'"
    )

    z_arr = np.asarray(z, dtype=np.int32).reshape(-1)
    n = int(len(z_arr))
    pos0_ang = np.asarray(coords_ang, dtype=np.float64).reshape(n, 3).copy()
    pos0_bohr = pos0_ang * BOHR_PER_ANGSTROM

    mol0 = MoleculeInput(z_arr, pos0_ang, charge=charge, uhf=uhf)
    q_val = mol0.charge
    uhf_val = mol0.uhf
    n_evals = 0
    try:
        e0, f0, ok0, s2_0 = oracle.evaluate_one(mol0, want_forces=True)
        n_evals += 1
    except OracleBudgetExceededError:
        return pos0_ang, float("nan"), float("inf"), float("inf"), False, n_evals, True

    if (not ok0) or f0 is None or (not np.isfinite(e0)) or (not bool(np.all(np.isfinite(f0)))):
        return pos0_ang, float("nan"), float("inf"), float("inf"), False, n_evals, False

    f0_arr = np.asarray(f0, dtype=np.float64).reshape(n, 3)
    grms0 = float(np.sqrt(np.mean(f0_arr * f0_arr)))
    gmax0 = float(np.max(np.abs(f0_arr)))
    grms_tol = float(grad_rms_tol_eh_bohr)
    gmax_tol = float(grad_max_tol_eh_bohr)

    if grms0 <= grms_tol and gmax0 <= gmax_tol:
        return pos0_ang, float(e0), grms0, gmax0, True, n_evals, False
    if int(max_steps) <= 0:
        return pos0_ang, float(e0), grms0, gmax0, False, n_evals, False

    mol_g = _build_geometric_molecule(mol_cls, z_arr, pos0_ang)
    eng = _create_single_oracle_engine(
        engine_cls,
        engine_err_cls,
        mol_g,
        oracle=oracle,
        atomic_numbers=z_arr,
        charge=q_val,
        uhf=uhf_val,
        pos0_ang=pos0_ang,
        pos0_bohr=pos0_bohr,
        e0=float(e0),
        f0_arr=f0_arr,
        s2_0=float(s2_0),
        scf_error_msg="Single-engine SCF failed inside geometric_tric endpoint relaxation",
    )
    trust_init = float(trust)
    tmax_val = max(float(tmax), trust_init)
    progress, geom_converged = _run_geometric_with_isolated_logging(
        run_optimizer,
        engine=eng,
        geom_exc_types=geom_exc_types,
        tmp_prefix="rxnrlvr_geom_min_",
        opt_prefix="min",
        transition=False,
        maxiter=int(max_steps),
        trust=trust_init,
        tmax=tmax_val,
        convergence_grms=grms_tol,
        convergence_gmax=gmax_tol,
        convergence_energy=1.0e-2,
        convergence_drms=1.0e-1,
        convergence_dmax=2.0e-1,
        init_hess_cart=None,
    )

    n_evals += int(eng.extra_calls)
    chosen = _match_progress_state(progress, eng.states, n, eng.last_state)

    conv_states = [st for st in eng.states if st[4] <= grms_tol and st[5] <= gmax_tol]
    if geom_converged and chosen[4] <= grms_tol and chosen[5] <= gmax_tol:
        best = chosen
    elif conv_states:
        best = min(conv_states, key=lambda st: (st[1], st[4]))
    else:
        min_e = min(st[1] for st in eng.states)
        near_min = [st for st in eng.states if st[1] <= min_e + 5.0e-4]
        best = min(near_min, key=lambda st: (st[4], st[1]))

    best_coords_ang, best_e, _best_f, _best_s2, best_grms, best_gmax = best
    if eng.budget_exhausted:
        return best_coords_ang, float(best_e), float(best_grms), float(best_gmax), False, n_evals, True

    converged = bool(
        np.isfinite(best_e)
        and np.isfinite(best_grms)
        and np.isfinite(best_gmax)
        and best_grms <= grms_tol
        and best_gmax <= gmax_tol
    )
    return best_coords_ang, float(best_e), float(best_grms), float(best_gmax), converged, n_evals, False


# Backwards-compatible private aliases (re-exported by certify.py)
_geometric_tric_optimize_saddle = geometric_tric_optimize_saddle
_relax_minimum_geometric_tric = relax_minimum_geometric_tric

__all__ = [
    "_geometric_tric_optimize_saddle",
    "_relax_minimum_geometric_tric",
    "geometric_tric_optimize_saddle",
    "relax_minimum_geometric_tric",
]
