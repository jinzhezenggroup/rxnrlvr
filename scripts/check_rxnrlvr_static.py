#!/usr/bin/env python3
"""Zero-dependency static & contract guard for rxnrlvr (stdlib-only, Python 3.10+ safe).

Run locally before shipping jobs to n2 to catch:
1. [syntax] Python syntax errors across active src/, scripts/ (excluding scripts/archive/), tests/.
2. [forbidden-path] / [boundary] Hardcoded legacy paths (/home/jzzeng, /data/jzzeng) or xtbflow imports.
3. [qc-no-torch] Unguarded top-level imports of torch, rxnrlvr.models, or rxnrlvr.rlvr.trainer in
   src/rxnrlvr/ outside models/ and rlvr/trainer.py.
4. [omp-order] Active scripts importing numeric/package modules (other than pure-stdlib
   rxnrlvr.thread_env) must pin OMP_NUM_THREADS via os.environ or a shared thread_env helper first.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_OR_PKG_PREFIXES: tuple[str, ...] = ("numpy", "torch", "scipy", "tblite", "rxnrlvr")
STDLIB_ONLY_PKG_MODULES: frozenset[str] = frozenset({"rxnrlvr.thread_env"})
THREAD_HELPER_NAMES: frozenset[str] = frozenset({"pin_single_thread_blas", "pin_thread_env"})
TORCH_ALLOWED_SRC_PREFIXES: tuple[str, ...] = ("src/rxnrlvr/models/",)
TORCH_ALLOWED_SRC_FILES: frozenset[str] = frozenset({"src/rxnrlvr/rlvr/trainer.py"})
TORCH_MODULE_PREFIXES: tuple[str, ...] = ("torch", "rxnrlvr.models", "rxnrlvr.rlvr.trainer")
FORBIDDEN_LITERALS: tuple[str, ...] = (
    "/home/jzzeng",
    "/data/jzzeng",
)
EXCLUDED_REL_PREFIXES: tuple[tuple[str, ...], ...] = (("scripts", "archive"),)
_LEGACY_XTBFLOW_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+xtbflow\b", re.MULTILINE)


def _iter_py_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for sub in ("src", "scripts", "tests"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            rel_parts = p.relative_to(root).parts
            if "__pycache__" in rel_parts:
                continue
            if any(rel_parts[: len(pfx)] == pfx for pfx in EXCLUDED_REL_PREFIXES):
                continue
            out.append(p)
    return out


def _is_torch_allowed_src(rel_posix: str) -> bool:
    if rel_posix in TORCH_ALLOWED_SRC_FILES:
        return True
    return any(rel_posix.startswith(pfx) for pfx in TORCH_ALLOWED_SRC_PREFIXES)


def _is_torch_module_name(mod_name: str) -> bool:
    return any(mod_name == pfx or mod_name.startswith(pfx + ".") for pfx in TORCH_MODULE_PREFIXES)


def _resolve_import_from_module(rel_posix: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    mod_rel = rel_posix[4:] if rel_posix.startswith("src/") else rel_posix
    pkg_parts = Path(mod_rel).parent.parts
    drop = node.level - 1
    base_parts = pkg_parts[: len(pkg_parts) - drop] if drop < len(pkg_parts) else ()
    if node.module:
        return ".".join((*base_parts, node.module))
    return ".".join(base_parts)


def _has_unguarded_top_level_torch_import(
    tree: ast.Module,
    rel_posix: str = "",
) -> list[tuple[int, str]]:
    """Return (lineno, module_name) for unguarded top-level imports of torch or torch-bearing modules.

    Imports inside ``try/except``, ``if TYPE_CHECKING:``, or function bodies (e.g., PEP 562
    ``__getattr__``) are not direct top-level import nodes and remain allowed.
    """
    bad: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_torch_module_name(alias.name):
                    bad.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from_module(rel_posix, node)
            if resolved and _is_torch_module_name(resolved):
                bad.append((node.lineno, resolved))
                continue
            for alias in node.names:
                full = f"{resolved}.{alias.name}" if resolved else alias.name
                if _is_torch_module_name(full):
                    bad.append((node.lineno, full))
    return bad


def _is_numeric_or_pkg_import(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        return any(
            a.name.split(".")[0] in NUMERIC_OR_PKG_PREFIXES and a.name not in STDLIB_ONLY_PKG_MODULES
            for a in node.names
        )
    if isinstance(node, ast.ImportFrom) and node.module:
        if node.module in STDLIB_ONLY_PKG_MODULES:
            return False
        if node.module == "rxnrlvr" and node.names and all(a.name == "thread_env" for a in node.names):
            return False
        return node.module.split(".")[0] in NUMERIC_OR_PKG_PREFIXES
    return False


def _is_os_environ(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Name) and expr.id == "environ") or (
        isinstance(expr, ast.Attribute)
        and expr.attr == "environ"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "os"
    )


def _expr_has_omp_literal(expr: ast.expr) -> bool:
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return any(isinstance(e, ast.Constant) and e.value == "OMP_NUM_THREADS" for e in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(isinstance(k, ast.Constant) and k.value == "OMP_NUM_THREADS" for k in expr.keys)
    return False


def _stmt_sets_omp_environ(stmt: ast.stmt, loop_var: str | None = None) -> bool:
    def _matches(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant) and node.value == "OMP_NUM_THREADS":
            return True
        return loop_var is not None and isinstance(node, ast.Name) and node.id == loop_var

    if isinstance(stmt, ast.Assign):
        return any(
            isinstance(t, ast.Subscript) and _is_os_environ(t.value) and _matches(t.slice)
            for t in stmt.targets
        )
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        func = stmt.value.func
        if isinstance(func, ast.Attribute) and _is_os_environ(func.value):
            if func.attr == "setdefault" and stmt.value.args and _matches(stmt.value.args[0]):
                return True
            if func.attr == "update":
                return any(_expr_has_omp_literal(a) for a in stmt.value.args) or any(
                    kw.arg == "OMP_NUM_THREADS" for kw in stmt.value.keywords
                )
    return False


def _is_omp_environ_stmt(node: ast.stmt, omp_seq_vars: set[str]) -> bool:
    if _stmt_sets_omp_environ(node):
        return True
    if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
        iter_ok = _expr_has_omp_literal(node.iter) or (
            isinstance(node.iter, ast.Name) and node.iter.id in omp_seq_vars
        )
        if iter_ok:
            return any(_stmt_sets_omp_environ(sub, loop_var=node.target.id) for sub in node.body)
    return False


def _is_thread_helper_call(node: ast.stmt, helper_fns: set[str], helper_mods: set[str]) -> bool:
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
        return False
    fn = node.value.func
    if isinstance(fn, ast.Name) and fn.id in helper_fns:
        return True
    if isinstance(fn, ast.Attribute) and fn.attr in THREAD_HELPER_NAMES:
        if isinstance(fn.value, ast.Name) and fn.value.id in helper_mods:
            return True
        if (
            isinstance(fn.value, ast.Attribute)
            and fn.value.attr == "thread_env"
            and isinstance(fn.value.value, ast.Name)
            and fn.value.value.id == "rxnrlvr"
        ):
            return True
    return False


def _sets_omp_before_numeric(tree: ast.Module) -> bool:
    first_omp_line: int | None = None
    first_numeric_line: int | None = None
    omp_seq_vars: set[str] = set()
    helper_fns: set[str] = set(THREAD_HELPER_NAMES)
    helper_mods: set[str] = {"thread_env"}

    for node in tree.body:
        if first_numeric_line is None and _is_numeric_or_pkg_import(node):
            first_numeric_line = node.lineno

        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in STDLIB_ONLY_PKG_MODULES and a.asname:
                    helper_mods.add(a.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module in STDLIB_ONLY_PKG_MODULES:
                for a in node.names:
                    if a.name in THREAD_HELPER_NAMES:
                        helper_fns.add(a.asname or a.name)
            elif node.module == "rxnrlvr":
                for a in node.names:
                    if a.name == "thread_env":
                        helper_mods.add(a.asname or a.name)

        if isinstance(node, ast.Assign) and _expr_has_omp_literal(node.value):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    omp_seq_vars.add(tgt.id)

        if isinstance(node, ast.FunctionDef):
            if any(
                _is_omp_environ_stmt(sub, omp_seq_vars) or _is_thread_helper_call(sub, helper_fns, helper_mods)
                for sub in node.body
            ):
                helper_fns.add(node.name)
            continue

        if first_omp_line is None and (
            _is_omp_environ_stmt(node, omp_seq_vars)
            or _is_thread_helper_call(node, helper_fns, helper_mods)
        ):
            first_omp_line = node.lineno

    if first_numeric_line is None:
        return True
    return first_omp_line is not None and first_omp_line < first_numeric_line


def run_checks(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    for path in _iter_py_files(root):
        rel = path.relative_to(root)
        rel_posix = rel.as_posix()
        raw = path.read_text(encoding="utf-8")

        try:
            tree = ast.parse(raw, filename=rel_posix)
        except SyntaxError as exc:
            errors.append(f"[syntax] {rel_posix}:{exc.lineno}: {exc.msg}")
            continue

        # 1. Clean-room boundary & forbidden private paths
        if rel_posix != "scripts/check_rxnrlvr_static.py":
            for lit in FORBIDDEN_LITERALS:
                if lit in raw:
                    errors.append(f"[forbidden-path] {rel_posix}: contains {lit!r}")
            if _LEGACY_XTBFLOW_IMPORT_RE.search(raw):
                errors.append(f"[boundary] {rel_posix}: imports legacy xtbflow")

        # 2. Opt-out torch-free QC boundary for src/rxnrlvr/ (all except models/ and rlvr/trainer.py)
        if rel_posix.startswith("src/rxnrlvr/") and not _is_torch_allowed_src(rel_posix):
            for ln, mod_name in _has_unguarded_top_level_torch_import(tree, rel_posix):
                errors.append(
                    f"[qc-no-torch] {rel_posix}:{ln}: unguarded top-level import of {mod_name!r} "
                    f"breaks torch-free QC envs"
                )

        # 3. Active scripts importing numeric/package modules must pin threads before importing
        if rel.parts[0] == "scripts" and rel_posix != "scripts/check_rxnrlvr_static.py":
            if not _sets_omp_before_numeric(tree):
                errors.append(
                    f"[omp-order] {rel_posix}: OMP_NUM_THREADS must be set via os.environ or "
                    f"rxnrlvr.thread_env.pin_single_thread_blas() before importing "
                    f"numpy/torch/scipy/tblite/rxnrlvr"
                )

    return errors


def main() -> int:
    errs = run_checks()
    if errs:
        print(f"FAIL: {len(errs)} static contract violation(s):")
        for e in errs:
            print(f"  - {e}")
        return 1
    print(f"PASS: rxnrlvr static contract checks clean (Python {sys.version.split()[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
