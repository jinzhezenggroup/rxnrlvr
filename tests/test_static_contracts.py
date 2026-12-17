"""Stdlib-only static contract tests (runnable locally on Python 3.10 without torch/numpy)."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestStaticContracts(unittest.TestCase):
    def test_static_guard_passes(self) -> None:
        script = ROOT / "scripts" / "check_rxnrlvr_static.py"
        spec = importlib.util.spec_from_file_location("check_rxnrlvr_static", script)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        errors = mod.run_checks()
        self.assertEqual(errors, [], "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
