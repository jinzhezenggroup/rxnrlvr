#!/usr/bin/env python3
"""Zero-dependency static & contract guard for rxnrlvr (stdlib-only, Python 3.10+ safe).

Run locally before shipping jobs to n2 so syntax errors, late OMP_NUM_THREADS setup,
hallucinated kwargs, verify_finite_difference key mismatches, torch-leaking QC imports,
or unguarded PRFO is_index1_saddle checks are caught without torch/numpy.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_OR_PKG_PREFIXES = ("numpy", "torch", "scipy", "tblite", "rxnrlvr")
QC_NO_TORCH_MODULES = (
    "src/rxnrlvr/__init__.py",
    "src/rxnrlvr/oracles.py",
    "src/rxnrlvr/generativeqc_oracle.py",
    "src/rxnrlvr/geometry.py",
    "src/rxnrlvr/data.py",
    "src/rxnrlvr/rlvr/__init__.py",
    "src/rxnrlvr/rlvr/metrics.py",
    "src/rxnrlvr/crn/__init__.py",
    "src/rxnrlvr/crn/certify.py",
)
FORBIDDEN_LITERALS = (
    "/home/jzzeng",
    "/data/jzzeng",
)


def _iter_py_files() -> list[Path]:
    out: list[Path] = []
    for sub in ("src", "scripts", "tests"):
        base = ROOT / sub
        if base.is_dir():
            out.extend(sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts))
    return out


def _collect_top_level_defs(trees: dict[Path, ast.Module]) -> dict[str, set[str] | None]:
    """Map imported function/class names under src/rxnrlvr to allowed keyword names (None if **kwargs)."""
    defs: dict[str, set[str] | None] = {}
    for path, tree in trees.items():
        if "src" not in path.relative_to(ROOT).parts:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.args.kwarg is not None:
                    defs[node.name] = None
                else:
                    names = {a.arg for a in (*node.args.args, *node.args.kwonlyargs)}
                    if node.name in defs:
                        prev = defs[node.name]
                        defs[node.name] = None if prev is None else (prev | names)
                    else:
                        defs[node.name] = names
    return defs


def _sets_omp_before_numeric(tree: ast.Module) -> bool:
    first_omp_line: int | None = None
    first_numeric_line: int | None = None
    for node in tree.body:
        if first_omp_line is None:
            src_seg = ast.dump(node)
            if "OMP_NUM_THREADS" in src_seg:
                first_omp_line = node.lineno
        if first_numeric_line is None:
            if isinstance(node, ast.Import):
                if any(a.name.split(".")[0] in NUMERIC_OR_PKG_PREFIXES for a in node.names):
                    first_numeric_line = node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in NUMERIC_OR_PKG_PREFIXES:
                    first_numeric_line = node.lineno
    if first_numeric_line is None:
        return True
    return first_omp_line is not None and first_omp_line < first_numeric_line


def _has_unguarded_top_level_torch_import(tree: ast.Module) -> list[int]:
    bad: list[int] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(a.name == "torch" or a.name.startswith("torch.") for a in node.names):
                bad.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "torch" or node.module.startswith("torch."):
                bad.append(node.lineno)
    return bad


def run_checks() -> list[str]:
    errors: list[str] = []
    files = _iter_py_files()
    trees: dict[Path, ast.Module] = {}

    for path in files:
        rel = path.relative_to(ROOT)
        raw = path.read_text(encoding="utf-8")
        try:
            trees[path] = ast.parse(raw, filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"[syntax] {rel}:{exc.lineno}: {exc.msg}")
            continue

        if rel.as_posix() != "scripts/check_rxnrlvr_static.py":
            for lit in FORBIDDEN_LITERALS:
                if lit in raw:
                    errors.append(f"[forbidden-path] {rel}: contains {lit!r}")
            if re.search(r"^\s*(?:from|import)\s+xtbflow\b", raw, re.MULTILINE):
                errors.append(f"[boundary] {rel}: imports legacy xtbflow")
            if re.search(r"^\s*(?:class|def)\s+Nexus\w*", raw, re.MULTILINE):
                errors.append(f"[naming] {rel}: defines legacy Nexus* symbol")

    # 1. OMP_NUM_THREADS set before numeric/package imports in scripts
    for path, tree in trees.items():
        rel = path.relative_to(ROOT)
        if rel.parts[0] != "scripts" or rel.name == "check_rxnrlvr_static.py":
            continue
        raw = path.read_text(encoding="utf-8")
        if "OMP_NUM_THREADS" in raw and not _sets_omp_before_numeric(tree):
            errors.append(f"[omp-order] {rel}: OMP_NUM_THREADS must be set before importing numpy/torch/scipy/tblite/rxnrlvr")

    # 2. xtbflow-qc modules must not unconditionally import torch at module top level
    for rel_str in QC_NO_TORCH_MODULES:
        p = ROOT / rel_str
        if p in trees:
            lines = _has_unguarded_top_level_torch_import(trees[p])
            for ln in lines:
                errors.append(f"[qc-no-torch] {rel_str}:{ln}: unguarded top-level torch import breaks xtbflow-qc")

    # 3. Keyword argument validation for directly imported src/rxnrlvr functions
    fn_defs = _collect_top_level_defs(trees)
    for path, tree in trees.items():
        rel = path.relative_to(ROOT)
        imported_from_pkg: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rxnrlvr"):
                for alias in node.names:
                    if alias.name in fn_defs:
                        imported_from_pkg[alias.asname or alias.name] = alias.name
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                orig = imported_from_pkg.get(node.func.id)
                if orig is None:
                    continue
                allowed = fn_defs[orig]
                if allowed is None:
                    continue
                for kw in node.keywords:
                    if kw.arg is not None and kw.arg not in allowed:
                        errors.append(
                            f"[kwarg] {rel}:{node.lineno}: {orig}() has no keyword argument {kw.arg!r} "
                            f"(allowed: {sorted(allowed)})"
                        )

    # 4. MoleculeInput calls must pass explicit charge & uhf
    for path, tree in trees.items():
        rel = path.relative_to(ROOT)
        if rel.parts[0] == "tests" and rel.name == "test_static_contracts.py":
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "MoleculeInput":
                has_q = len(node.args) >= 3 or any(k.arg == "charge" for k in node.keywords)
                has_u = len(node.args) >= 4 or any(k.arg == "uhf" for k in node.keywords)
                if not (has_q and has_u):
                    errors.append(f"[electronic-state] {rel}:{node.lineno}: MoleculeInput() must pass explicit charge and uhf")

    # 5. verify_finite_difference() returns 'n_calls', never 'calls_consumed'
    for path, tree in trees.items():
        rel = path.relative_to(ROOT)
        fd_vars: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "verify_finite_difference":
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            fd_vars.add(tgt.id)
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in fd_vars:
                if isinstance(node.slice, ast.Constant) and node.slice.value == "calls_consumed":
                    errors.append(
                        f"[fd-key] {rel}:{node.lineno}: verify_finite_difference() returns 'n_calls', not 'calls_consumed'"
                    )

    # 6. PRFO is_index1_saddle gates in flagship scripts, certify.py, & trainer.py must also require converged
    for rel_str in (
        "scripts/v2_4b_ambimodal_qct.py",
        "scripts/v2_4b_unimolecular_vri_qct.py",
        "scripts/v4_1_train_and_eval.py",
        "src/rxnrlvr/crn/certify.py",
        "src/rxnrlvr/rlvr/trainer.py",
    ):
        p = ROOT / rel_str
        if p not in trees:
            continue
        for node in ast.walk(trees[p]):
            if isinstance(node, ast.If):
                dump = ast.dump(node.test)
                if "'is_index1_saddle'" in dump and "'converged'" not in dump:
                    errors.append(
                        f"[prfo-gate] {rel_str}:{node.lineno}: if-condition checks is_index1_saddle without converged"
                    )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("any", "all")
                and len(node.args) == 1
                and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp))
            ):
                dump = ast.dump(node.args[0])
                if "'is_index1_saddle'" in dump and "'converged'" not in dump:
                    errors.append(
                        f"[prfo-gate] {rel_str}:{node.lineno}: {node.func.id}(...) checks is_index1_saddle without converged"
                    )
            elif isinstance(node, ast.comprehension):
                for if_clause in node.ifs:
                    dump = ast.dump(if_clause)
                    if "'is_index1_saddle'" in dump and "'converged'" not in dump:
                        errors.append(
                            f"[prfo-gate] {rel_str}:{if_clause.lineno}: comprehension filter checks is_index1_saddle without converged"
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
