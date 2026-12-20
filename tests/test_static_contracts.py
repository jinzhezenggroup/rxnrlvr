"""Stdlib-only static contract tests (runnable locally on Python 3.10 without torch/numpy)."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_static_guard() -> Any:
    script = ROOT / "scripts" / "check_rxnrlvr_static.py"
    spec = importlib.util.spec_from_file_location("check_rxnrlvr_static", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(base: Path, rel: str, content: str) -> Path:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


class TestStaticContracts(unittest.TestCase):
    def test_static_guard_passes_on_repo(self) -> None:
        mod = _load_static_guard()
        errors = mod.run_checks()
        self.assertEqual(errors, [], "\n".join(errors))

    def test_syntax_and_clean_room_boundary(self) -> None:
        mod = _load_static_guard()
        bad_path = "/home/" + "jzzeng/secret"
        bad_import = "import " + "xtbflow\n"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _write(tmp, "src/rxnrlvr/bad_syntax.py", "def broken(:\n    pass\n")
            _write(tmp, "src/rxnrlvr/bad_path.py", f"X = {bad_path!r}\n")
            _write(tmp, "src/rxnrlvr/bad_import.py", bad_import)
            _write(tmp, "src/rxnrlvr/clean.py", "X = 1\n")

            errs = mod.run_checks(tmp)
            self.assertTrue(any("[syntax]" in e and "bad_syntax.py" in e for e in errs), errs)
            self.assertTrue(any("[forbidden-path]" in e and "bad_path.py" in e for e in errs), errs)
            self.assertTrue(any("[boundary]" in e and "bad_import.py" in e for e in errs), errs)
            self.assertFalse(any("clean.py" in e for e in errs), errs)

    def test_qc_no_torch_blocks_direct_and_transitive_unguarded_imports(self) -> None:
        mod = _load_static_guard()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Allowed: models/* and rlvr/trainer.py
            _write(tmp, "src/rxnrlvr/models/flow.py", "import torch\n")
            _write(tmp, "src/rxnrlvr/rlvr/trainer.py", "from torch import nn\n")
            # Allowed: lazy function-scoped import or guarded try/except or PEP 562 __getattr__
            _write(tmp, "src/rxnrlvr/crn/explorer.py", "def lazy():\n    import torch\n    from rxnrlvr.models import flow\n    return torch, flow\n")
            _write(
                tmp,
                "src/rxnrlvr/rlvr/__init__.py",
                "try:\n    from rxnrlvr.rlvr.trainer import SingleEndedRLVRTrainer\nexcept ImportError:\n    SingleEndedRLVRTrainer = None\n",
            )
            _write(
                tmp,
                "src/rxnrlvr/__init__.py",
                "def __getattr__(name):\n    from rxnrlvr.models import flow\n    return getattr(flow, name)\n",
            )
            # Forbidden: direct torch AND unguarded transitive imports of models / rlvr.trainer (abs & rel)
            _write(tmp, "src/rxnrlvr/verifier/saddle.py", "import torch\n")
            _write(tmp, "src/rxnrlvr/new_qc_helper.py", "from torch.nn import Linear\n")
            _write(tmp, "src/rxnrlvr/bad_abs_models.py", "from rxnrlvr.models.flow import ConservedSaddleFlow\n")
            _write(tmp, "src/rxnrlvr/bad_from_models.py", "from rxnrlvr import models\n")
            _write(tmp, "src/rxnrlvr/bad_abs_trainer.py", "from rxnrlvr.rlvr.trainer import SingleEndedRLVRTrainer\n")
            _write(tmp, "src/rxnrlvr/rlvr/bad_rel_trainer.py", "from .trainer import load_checkpoint\n")
            _write(tmp, "src/rxnrlvr/crn/bad_rel_models.py", "from ..models import flow\n")

            errs = mod.run_checks(tmp)
            for ok in (
                "models/flow.py",
                "rlvr/trainer.py",
                "crn/explorer.py",
                "rlvr/__init__.py",
                "src/rxnrlvr/__init__.py",
            ):
                self.assertFalse(any(ok in e for e in errs), f"unexpected error for {ok}: {errs}")
            for bad in (
                "verifier/saddle.py",
                "new_qc_helper.py",
                "bad_abs_models.py",
                "bad_from_models.py",
                "bad_abs_trainer.py",
                "rlvr/bad_rel_trainer.py",
                "crn/bad_rel_models.py",
            ):
                self.assertTrue(
                    any("[qc-no-torch]" in e and bad in e for e in errs),
                    f"expected [qc-no-torch] for {bad}, got: {errs}",
                )

    def test_omp_order_supports_environ_and_thread_env_helpers_without_bypass(self) -> None:
        mod = _load_static_guard()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Good: direct assign, setdefault, loop assign, shared thread_env helper calls, local helper call, stdlib-only
            _write(tmp, "scripts/ok_assign.py", 'import os\nos.environ["OMP_NUM_THREADS"] = "1"\nimport numpy as np\n')
            _write(
                tmp,
                "scripts/ok_setdefault.py",
                'import os\nos.environ.setdefault("OMP_NUM_THREADS", "1")\nfrom rxnrlvr import data\n',
            )
            _write(
                tmp,
                "scripts/ok_loop.py",
                'import os\nfor v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):\n    os.environ[v] = "1"\nimport torch\n',
            )
            _write(
                tmp,
                "scripts/ok_helper_direct.py",
                "from rxnrlvr.thread_env import pin_single_thread_blas\npin_single_thread_blas()\nimport numpy as np\n",
            )
            _write(
                tmp,
                "scripts/ok_helper_alias.py",
                'from rxnrlvr.thread_env import pin_thread_env as pin\npin("4")\nfrom rxnrlvr import data\n',
            )
            _write(
                tmp,
                "scripts/ok_helper_mod.py",
                "import rxnrlvr.thread_env as te\nte.pin_single_thread_blas()\nimport scipy\n",
            )
            _write(
                tmp,
                "scripts/ok_helper_from_pkg.py",
                "from rxnrlvr import thread_env\nthread_env.pin_thread_env()\nimport numpy as np\n",
            )
            _write(
                tmp,
                "scripts/ok_local_helper_called.py",
                'import os\ndef init():\n    os.environ["OMP_NUM_THREADS"] = "1"\ninit()\nimport scipy\n',
            )
            _write(tmp, "scripts/ok_stdlib.py", "import json\nprint(json.dumps({}))\n")

            # Bad: docstring bypass, missing completely, defined-but-uncalled func, imported-but-uncalled helper, late helper call
            _write(
                tmp,
                "scripts/bad_docstring_bypass.py",
                '"""Always run with OMP_NUM_THREADS=1."""\nimport os\nimport numpy as np\nos.environ["OMP_NUM_THREADS"] = "1"\n',
            )
            _write(tmp, "scripts/bad_missing.py", "import numpy as np\n")
            _write(
                tmp,
                "scripts/bad_in_func_uncalled.py",
                'import os\ndef init():\n    os.environ["OMP_NUM_THREADS"] = "1"\nimport scipy\n',
            )
            _write(
                tmp,
                "scripts/bad_helper_not_called.py",
                "from rxnrlvr.thread_env import pin_single_thread_blas\nimport numpy as np\n",
            )
            _write(
                tmp,
                "scripts/bad_helper_late.py",
                "from rxnrlvr.thread_env import pin_single_thread_blas\nimport numpy as np\npin_single_thread_blas()\n",
            )
            _write(
                tmp,
                "scripts/bad_mixed_rxnrlvr_import.py",
                "from rxnrlvr import thread_env, data\nthread_env.pin_single_thread_blas()\n",
            )

            errs = mod.run_checks(tmp)
            for ok_name in (
                "ok_assign.py",
                "ok_setdefault.py",
                "ok_loop.py",
                "ok_helper_direct.py",
                "ok_helper_alias.py",
                "ok_helper_mod.py",
                "ok_helper_from_pkg.py",
                "ok_local_helper_called.py",
                "ok_stdlib.py",
            ):
                self.assertFalse(any(ok_name in e for e in errs), f"unexpected error for {ok_name}: {errs}")
            for bad_name in (
                "bad_docstring_bypass.py",
                "bad_missing.py",
                "bad_in_func_uncalled.py",
                "bad_helper_not_called.py",
                "bad_helper_late.py",
                "bad_mixed_rxnrlvr_import.py",
            ):
                self.assertTrue(
                    any("[omp-order]" in e and bad_name in e for e in errs),
                    f"expected [omp-order] for {bad_name}, got: {errs}",
                )

    def test_scripts_archive_excluded_while_active_paths_checked(self) -> None:
        mod = _load_static_guard()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Archived scripts are excluded from active script checks
            _write(tmp, "scripts/archive/v2/v2_legacy.py", "import numpy as np\n")
            _write(tmp, "scripts/archive/v3/v3_legacy.py", "def broken(:\n    pass\n")
            # Active src/, scripts/, tests/ must still be checked
            _write(tmp, "scripts/active_bad.py", "import numpy as np\n")
            _write(tmp, "src/rxnrlvr/active_bad_qc.py", "import torch\n")
            _write(tmp, "tests/test_active_bad.py", "def broken(:\n    pass\n")

            iter_rels = {p.relative_to(tmp).as_posix() for p in mod._iter_py_files(tmp)}
            self.assertNotIn("scripts/archive/v2/v2_legacy.py", iter_rels)
            self.assertNotIn("scripts/archive/v3/v3_legacy.py", iter_rels)
            self.assertIn("scripts/active_bad.py", iter_rels)
            self.assertIn("src/rxnrlvr/active_bad_qc.py", iter_rels)
            self.assertIn("tests/test_active_bad.py", iter_rels)

            errs = mod.run_checks(tmp)
            self.assertFalse(any("scripts/archive/" in e for e in errs), errs)
            self.assertTrue(any("[omp-order]" in e and "scripts/active_bad.py" in e for e in errs), errs)
            self.assertTrue(any("[qc-no-torch]" in e and "src/rxnrlvr/active_bad_qc.py" in e for e in errs), errs)
            self.assertTrue(any("[syntax]" in e and "tests/test_active_bad.py" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
