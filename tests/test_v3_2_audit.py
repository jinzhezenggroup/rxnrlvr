"""Unit tests for Issue #12 (Gate V3-G2): blinded dual-track DFT audit & decode/verdict.

Strictly torch-free so tests execute in minimal offline QC environments.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.data import make_synthetic_dataset
from rxnrlvr.geometry import (
    BOHR_PER_ANGSTROM,
    approximate_be_from_graph,
    canonical_channel_key,
    covalent_adjacency,
)
from rxnrlvr.oracles import (
    CapabilityRoutedOracle,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleBudgetExceededError,
    OracleCapabilities,
)
from rxnrlvr.qct.dynamics import PRFOResult, atomic_masses_au, compute_exact_hessian_mw

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


audit_mod = _load_script_module("v3_2_blind_dft_audit_mod", "scripts/v3_2_blind_dft_audit.py")
decode_mod = _load_script_module("v3_2_decode_and_verdict_mod", "scripts/archive/v3/v3_2_decode_and_verdict.py")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_queue_candidate(
    uuid_str: str,
    *,
    seed: int = 0,
    reactant_id: str | None = None,
    k_min: int = 1,
    barrier: float = 12.0,
    include_v1: bool = True,
) -> tuple[Any, HarmonicSaddleMockOracle, dict[str, Any]]:
    rec = make_synthetic_dataset(1, seed=seed)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    ora = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    z = rec.atomic_numbers
    q = float(rec.charge)
    uhf = int(rec.uhf)
    adj_r = covalent_adjacency(z, rec.r_coords_ang)
    adj_p = covalent_adjacency(z, rec.p_coords_ang)
    b_r = approximate_be_from_graph(z, adj_r, charge=q, uhf=uhf)
    b_p = approximate_be_from_graph(z, adj_p, charge=q, uhf=uhf)
    chan_key, chan_disp = canonical_channel_key(z, adj_r, adj_p, charge=q, uhf=uhf)
    v1_list = None
    if include_v1:
        mol_ts = MoleculeInput(z, rec.ts_coords_ang, charge=q, uhf=uhf)
        _, _, evecs, _, ok_h, _ = compute_exact_hessian_mw(ora, mol_ts)
        if ok_h and evecs.shape[1] > 0:
            v1_list = evecs[:, 0].reshape(len(z), 3).tolist()
    cand = {
        "candidate_uuid": uuid_str,
        "reactant_id": reactant_id or f"rxn_{seed}",
        "atomic_numbers": [int(v) for v in z.tolist()],
        "n_atoms": int(len(z)),
        "charge": q,
        "uhf": uhf,
        "multiplicity": uhf + 1,
        "r_coords_ang": rec.r_coords_ang.tolist(),
        "ts_coords_ang": rec.ts_coords_ang.tolist(),
        "b_r": b_r.tolist(),
        "canonical_channel_key": chan_key,
        "channel_display": chan_disp,
        "b_p_discovered": b_p.tolist(),
        "delta_b_discovered": (b_p - b_r).tolist(),
        "v1_mw_unit": v1_list,
        "mode_metric": "mass_weighted",
        "gfn2_barrier_fwd_kcal": float(barrier),
        "k_min_first_seen": int(k_min),
    }
    return rec, ora, cand


class _TrackMockOracle:
    """Minimal single-track mock oracle with budget enforcement and accounting."""

    supports_open_shell = True
    is_non_circular_auditor = True

    def __init__(
        self,
        inner: HarmonicSaddleMockOracle,
        *,
        track: str = "gpu4pyscf",
        max_calls: int | None = None,
        sec_per_call: float = 0.25,
    ) -> None:
        self._inner = inner
        self.engine_track = track
        self.name = f"mock_{track}"
        self.max_calls = max_calls
        self._sec = float(sec_per_call)
        self.total_calls = 0
        self.n_hessian_calls = 0
        self.n_hvp_calls = 0
        self.n_cache_hits = 0
        self.n_failures = 0
        self.total_gpu_sec = 0.0
        self.backends_seen: list[str] = []
        self.capabilities = OracleCapabilities(
            name=self.name,
            supported_elements=frozenset({1, 6, 7, 8}),
            supports_open_shell=True,
            supports_charged=True,
            supports_electronic_features=False,
            variational_forces=True,
            is_non_circular_auditor=True,
            supports_analytic_hessian=True,
            supports_analytic_hvp=False,
            engine_track=track,
        )

    def _charge_call(self, n: int = 1) -> None:
        if self.max_calls is not None and self.total_calls + n > self.max_calls:
            raise OracleBudgetExceededError(f"budget {self.max_calls} exceeded")
        self.total_calls += n
        self.total_gpu_sec += n * self._sec
        if "cuda" not in self.backends_seen:
            self.backends_seen.append("cuda")

    def evaluate_batch(self, molecules: list[MoleculeInput], *, want_forces: bool = True) -> OracleBatchResult:
        self._charge_call(len(molecules))
        return self._inner.evaluate_batch(molecules, want_forces=want_forces)

    def evaluate_one(self, molecule: MoleculeInput, *, want_forces: bool = True):
        self._charge_call(1)
        return self._inner.evaluate_one(molecule, want_forces=want_forces)

    def compute_hessian_cart(self, molecule: MoleculeInput, *, grid_response: bool | None = None):
        from rxnrlvr.oracles import HessianResult

        self._charge_call(1)
        self.n_hessian_calls += 1
        # Use inner oracle without double-charging FD calls
        h_mw, _, _, _, ok, _ = compute_exact_hessian_mw(self._inner, molecule)
        masses = atomic_masses_au(molecule.atomic_numbers)
        sqrt_m3 = np.repeat(np.sqrt(masses), 3)
        h_cart = (h_mw * sqrt_m3[:, None]) * sqrt_m3[None, :]
        return HessianResult(
            hessian_cart_eh_bohr2=h_cart,
            converged=bool(ok),
            method="mock_analytic",
            calls_consumed=1,
            hessian_calls_consumed=1,
            gpu_sec=self._sec,
        )

    def get_accounting(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "n_hessian_calls": self.n_hessian_calls,
            "n_hvp_calls": self.n_hvp_calls,
            "hessian_gpu_sec": self.n_hessian_calls * self._sec,
            "hvp_gpu_sec": 0.0,
            "n_cache_hits": self.n_cache_hits,
            "n_failures": self.n_failures,
            "total_gpu_sec": self.total_gpu_sec,
            "cold_call_sec": 1.0 if self.engine_track == "gpu4pyscf" else 0.5,
            "warm_call_sec_mean": 0.8 if self.engine_track == "gpu4pyscf" else 0.2,
        }

    def get_provenance(self) -> dict[str, Any]:
        return {
            "engine_track": self.engine_track,
            "engine_name": self.name,
            "method": "wb97x/def2-svp" if self.engine_track == "gpu4pyscf" else "pbe0-d3(bj)/def2-svp",
            "executed_backends_seen": list(self.backends_seen),
        }


def _write_json_with_sha(path: Path, obj: dict[str, Any], *, with_sidecar: bool = True) -> str:
    sha = audit_mod.atomic_write_json(path, obj)
    if with_sidecar:
        audit_mod.write_sha256_sidecar(path, sha)
    return sha


def _make_verdict_row(
    uuid_str: str,
    rid: str,
    *,
    track: str,
    passed: bool,
    budget_exhausted: bool = False,
    ts_coords: list[list[float]] | None = None,
    nu1: float = -650.0,
    bar_fwd: float = 12.0,
    bar_rev: float = 18.0,
    d_rxn: float = -6.0,
    chan_key: str | None = None,
    gpu_sec: float = 100.0,
    calls_uncached: int = 40,
) -> dict[str, Any]:
    return {
        "candidate_uuid": uuid_str,
        "reactant_id": rid,
        "passed_full_certification": bool(passed),
        "failure_reason": None if passed else ("budget_exhausted" if budget_exhausted else "non_index1"),
        "budget_exhausted": bool(budget_exhausted),
        "ts_coords_ang": ts_coords if ts_coords is not None else [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "ts_nu1_cm1": float(nu1),
        "ts_nu2_cm1": 120.0 if passed else -10.0,
        "dft_barrier_fwd_kcal": float(bar_fwd),
        "dft_barrier_rev_kcal": float(bar_rev),
        "dft_reaction_energy_kcal": float(d_rxn),
        "dft_channel_key": chan_key or f"chan_{uuid_str}",
        "dft_calls_total": calls_uncached,
        "dft_calls_uncached": calls_uncached,
        "hessian_calls": 4 if track == "gpu4pyscf" else 0,
        "gpu_sec": float(gpu_sec),
        "engine_track": track,
        "finished_utc": "2026-12-18T00:00:00Z",
    }


def _make_anon_report(
    track: str,
    queue_sha: str,
    verdicts: list[dict[str, Any]],
    *,
    finished_utc: str = "2026-12-18T00:00:00Z",
    cold_sec: float = 10.0,
    warm_sec: float = 4.0,
    dry_run: bool = False,
    cross_fallback: bool = False,
) -> dict[str, Any]:
    return {
        "schema": audit_mod.ANON_VERDICTS_SCHEMA,
        "track": track,
        "method": "wb97x/def2-svp" if track == "gpu4pyscf" else "pbe0-d3(bj)/def2-svp",
        "basis": "def2-svp",
        "hessian_method": "analytic" if track == "gpu4pyscf" else "lanczos",
        "lanczos_m": 10,
        "queue_sha256": queue_sha,
        "cross_fallback_allowed": cross_fallback,
        "dry_run": dry_run,
        "budget_exhausted": any(v.get("budget_exhausted") for v in verdicts),
        "n_verdicts": len(verdicts),
        "accounting": {
            "total_calls": sum(v["dft_calls_uncached"] for v in verdicts),
            "total_gpu_sec": sum(v["gpu_sec"] for v in verdicts),
            "cold_call_sec": cold_sec,
            "warm_call_sec_mean": warm_sec,
        },
        "provenance": {"executed_backends_seen": ["cuda"]},
        "finished_utc": finished_utc,
        "verdicts": verdicts,
    }


# ---------------------------------------------------------------------------
# 1. Blind audit script tests
# ---------------------------------------------------------------------------


def test_scripts_are_torch_free() -> None:
    audit_src = (REPO_ROOT / "scripts" / "v3_2_blind_dft_audit.py").read_text(encoding="utf-8")
    assert "import torch" not in audit_src and "from torch" not in audit_src
    assert "import scipy" not in audit_src and "from scipy" not in audit_src


@pytest.mark.archive
def test_archived_decode_script_is_torch_free() -> None:
    decode_src = (REPO_ROOT / "scripts" / "archive" / "v3" / "v3_2_decode_and_verdict.py").read_text(encoding="utf-8")
    assert "import torch" not in decode_src and "from torch" not in decode_src


def test_audit_rejects_mapping_key_and_forbidden_fields(tmp_path: Path) -> None:
    _, _, c0 = _make_queue_candidate("00000000-0000-4000-8000-000000000001")

    # 1. Forbidden filename
    qs = "blind-quantum-audit-queue/v1"
    # 1. Forbidden filename (and symlink to forbidden filename)
    p_name = tmp_path / "v3_1_arm_mapping_key.json"
    p_name.write_text(json.dumps({"schema": qs, "candidates": [c0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping_key"):
        audit_mod.load_and_validate_blind_queue(p_name)
    p_sym = tmp_path / "safe_name.json"
    p_sym.symlink_to(p_name)
    with pytest.raises(ValueError, match="mapping_key"):
        audit_mod.load_and_validate_blind_queue(p_sym)

    # 1b. Non-queue schema rejected
    p_bad_sch = tmp_path / "world_c_arm.json"
    p_bad_sch.write_text(json.dumps({"schema": "rxnrlvr-v3-1-world-c-arm/v1", "candidates": [c0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        audit_mod.load_and_validate_blind_queue(p_bad_sch)

    # 2. Forbidden top-level key uuid_to_members
    p_top = tmp_path / "innocent_queue.json"
    p_top.write_text(json.dumps({"schema": qs, "candidates": [c0], "uuid_to_members": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="uuid_to_members"):
        audit_mod.load_and_validate_blind_queue(p_top)

    # 3. Forbidden candidate keys (arm, source_arm, arm_label, k_index, parent_rank, method, discovered_by)
    for bad_k in ("arm", "source_arm", "arm_label", "k_index", "parent_rank", "method", "discovered_by"):
        p_cand = tmp_path / f"bad_{bad_k}.json"
        p_cand.write_text(json.dumps({"schema": qs, "candidates": [dict(c0, **{bad_k: "x"})]}), encoding="utf-8")
        with pytest.raises(ValueError, match="forbidden"):
            audit_mod.load_and_validate_blind_queue(p_cand)

    # 4. Missing / invalid charge or uhf
    for bad_fields in ({"charge": None}, {"charge": "nan_str"}, {"uhf": None}, {"uhf": 1.5}, {"uhf": -1}, {"uhf": True}):
        c_inv = dict(c0, **bad_fields)
        p_inv = tmp_path / f"inv_{next(iter(bad_fields))}.json"
        p_inv.write_text(json.dumps({"schema": qs, "candidates": [c_inv]}), encoding="utf-8")
        with pytest.raises(ValueError, match="charge|uhf"):
            audit_mod.load_and_validate_blind_queue(p_inv)

    # 5. Duplicate candidate_uuid
    p_dup = tmp_path / "dup.json"
    p_dup.write_text(json.dumps({"schema": qs, "candidates": [c0, dict(c0)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        audit_mod.load_and_validate_blind_queue(p_dup)


def test_audit_track_a_and_b_defaults_sharding_merge_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, ora0, c_hi = _make_queue_candidate(
        "00000000-0000-4000-8000-000000000002", seed=0, k_min=3, barrier=5.0
    )
    _, _, c_lo = _make_queue_candidate(
        "00000000-0000-4000-8000-000000000001", seed=0, k_min=1, barrier=15.0
    )
    # Note: deliberately NO p_coords_ang — only b_p_discovered!
    assert "p_coords_ang" not in c_lo
    q_path = tmp_path / "v3_1_blind_dft_queue_anon.json"
    q_sha = _write_json_with_sha(q_path, {"schema": "blind-quantum-audit-queue/v1", "candidates": [c_hi, c_lo]}, with_sidecar=False)

    # Track A dry-run defaults
    assert audit_mod.run_audit(["--track", "gpu4pyscf", "--queue-json", str(q_path), "--dry-run"]) == 0
    plan_a = json.loads(capsys.readouterr().out)
    assert plan_a["dry_run"] is True and type(plan_a["dry_run"]) is bool
    assert plan_a["cross_fallback_allowed"] is False and type(plan_a["cross_fallback_allowed"]) is bool
    assert plan_a["method"] == "wb97x/def2-svp"
    assert plan_a["hessian_method"] == "analytic"
    assert plan_a["max_calls"] == 3200
    assert plan_a["max_gpu_hours"] == 18.0
    assert plan_a["thresholds"]["connectivity_steps"] == 48
    assert plan_a["thresholds"]["ts_nu2_min_cm1"] == 0.0
    assert plan_a["thresholds"]["min_imag_tol_cm1"] == 0.0
    # Priority order puts k_min=1 before k_min=3 regardless of input order
    assert plan_a["selected_candidate_uuids"] == [c_lo["candidate_uuid"], c_hi["candidate_uuid"]]

    # Track B dry-run defaults (Option A)
    assert audit_mod.run_audit(["--track", "generativeqc", "--queue-json", str(q_path), "--dry-run"]) == 0
    plan_b = json.loads(capsys.readouterr().out)
    assert plan_b["method"] == "pbe0-d3(bj)/def2-svp"
    assert plan_b["hessian_method"] == "lanczos"
    assert plan_b["lanczos_m"] == 10
    assert plan_b["max_calls"] == 7500
    assert plan_b["max_gpu_hours"] == 10.0

    # Sharded Track A run (2 shards) + merge
    s0_out = tmp_path / "shard0.json"
    s1_out = tmp_path / "shard1.json"
    m_out = tmp_path / "merged_a.json"
    mock0 = _TrackMockOracle(ora0, track="gpu4pyscf")
    mock1 = _TrackMockOracle(ora0, track="gpu4pyscf")
    audit_mod.run_audit(
        ["--track", "gpu4pyscf", "--queue-json", str(q_path), "--shard-idx", "0", "--num-shards", "2", "--out-json", str(s0_out)],
        oracle_override=mock0,
    )
    audit_mod.run_audit(
        ["--track", "gpu4pyscf", "--queue-json", str(q_path), "--shard-idx", "1", "--num-shards", "2", "--out-json", str(s1_out)],
        oracle_override=mock1,
    )
    capsys.readouterr()

    # Missing shard rejected without --allow-partial-shards
    with pytest.raises(ValueError, match="Missing shard"):
        audit_mod.merge_shard_files([s0_out], m_out)

    # Merge both shards
    audit_mod.run_audit(
        ["--merge-shards", str(s0_out), str(s1_out), "--queue-json", str(q_path), "--out-json", str(m_out)]
    )
    merged = json.loads(m_out.read_text(encoding="utf-8"))
    assert Path(f"{m_out}.sha256").is_file()
    assert merged["queue_sha256"] == q_sha
    assert merged["n_verdicts"] == 2
    assert merged["n_passed"] == 2
    assert [v["candidate_uuid"] for v in merged["verdicts"]] == [c_lo["candidate_uuid"], c_hi["candidate_uuid"]]
    for v in merged["verdicts"]:
        assert v["passed_full_certification"] is True and type(v["passed_full_certification"]) is bool
        assert v["budget_exhausted"] is False and type(v["budget_exhausted"]) is bool
        assert v["irc_connects_discovered_p"] is True
        assert v["expected_p_source"] == "b_p_discovered"
        assert v["ts_v1_mw_unit"] is not None

    # Resume shard 0 -> 0 new calls
    mock0_res = _TrackMockOracle(ora0, track="gpu4pyscf")
    audit_mod.run_audit(
        [
            "--track",
            "gpu4pyscf",
            "--queue-json",
            str(q_path),
            "--shard-idx",
            "0",
            "--num-shards",
            "2",
            "--out-json",
            str(s0_out),
            "--resume",
        ],
        oracle_override=mock0_res,
    )
    assert mock0_res.total_calls == 0

    # Resume with stale config (different connectivity_steps) MUST fail
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        audit_mod.run_audit(
            [
                "--track",
                "gpu4pyscf",
                "--queue-json",
                str(q_path),
                "--shard-idx",
                "0",
                "--num-shards",
                "2",
                "--connectivity-steps",
                "32",
                "--out-json",
                str(s0_out),
                "--resume",
            ],
            oracle_override=_TrackMockOracle(ora0, track="gpu4pyscf"),
        )


def test_audit_budget_libcudart_thresholds_seeds_and_no_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec, ora0, c0 = _make_queue_candidate("00000000-0000-4000-8000-000000000010", seed=0)
    q_path = tmp_path / "q.json"
    _write_json_with_sha(q_path, {"schema": "blind-quantum-audit-queue/v1", "candidates": [c0]}, with_sidecar=False)

    # 1. Above Option A call cap rejected
    with pytest.raises(SystemExit):
        audit_mod.run_audit(["--track", "gpu4pyscf", "--queue-json", str(q_path), "--max-calls", "3201", "--dry-run"])
    with pytest.raises(SystemExit):
        audit_mod.run_audit(["--track", "generativeqc", "--queue-json", str(q_path), "--max-calls", "7501", "--dry-run"])

    # 2. Hard max_calls=1 produces budget_exhausted=True, passed=False
    out_bud = tmp_path / "bud.json"
    tiny_ora = _TrackMockOracle(ora0, track="gpu4pyscf", max_calls=1)
    audit_mod.run_audit(
        ["--track", "gpu4pyscf", "--queue-json", str(q_path), "--max-calls", "1", "--out-json", str(out_bud)],
        oracle_override=tiny_ora,
    )
    rep_bud = json.loads(out_bud.read_text(encoding="utf-8"))
    assert rep_bud["budget_exhausted"] is True
    assert rep_bud["verdicts"][0]["budget_exhausted"] is True
    assert rep_bud["verdicts"][0]["passed_full_certification"] is False

    # 3. libcudart.so.12 fail-fast on Track B CUDA
    def _fail_cdll(name: str):
        raise OSError(f"cannot open {name}")

    monkeypatch.setattr(ctypes, "CDLL", _fail_cdll)
    with pytest.raises(RuntimeError, match="libcudart.so.12"):
        audit_mod.run_audit(
            ["--track", "generativeqc", "--queue-json", str(q_path), "--out-json", str(tmp_path / "b.json")],
            oracle_override=_TrackMockOracle(ora0, track="generativeqc"),
        )
    monkeypatch.setattr(ctypes, "CDLL", lambda name: None)

    # 4. Zero cross-fallback: CapabilityRoutedOracle & track mismatch rejected
    routed = CapabilityRoutedOracle(primary=ora0, fallback=ora0)
    with pytest.raises(ValueError, match="CapabilityRoutedOracle"):
        audit_mod.audit_single_candidate(
            routed, c0, expected_track="gpu4pyscf", priority_rank=0, shard_idx=0, hessian_method="analytic"
        )
    with pytest.raises(ValueError, match="track mismatch"):
        audit_mod.audit_single_candidate(
            _TrackMockOracle(ora0, track="generativeqc"),
            c0,
            expected_track="gpu4pyscf",
            priority_rank=0,
            shard_idx=0,
            hessian_method="analytic",
        )

    # 5. Strict ts_nu2_min_cm1 = 0.0 rejects nu2 = -1.0 cm^-1
    n_at = len(rec.atomic_numbers)
    fake_prfo = PRFOResult(
        converged=True,
        is_index1_saddle=True,
        coords_ang=rec.ts_coords_ang,
        energy_eh=-10.0,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=-500.0,
        nu2_cm1=-1.0,
        n_imag=1,
        freqs_cm1=np.array([-500.0, -1.0, 200.0]),
        evals_int=np.array([-1e-5, -1e-10, 1e-6]),
        evecs_mw=np.eye(3 * n_at, 3),
        steps_done=1,
        oracle_calls=2,
        spin_contamination=0.0,
    )
    seen_seeds: list[np.ndarray | None] = []

    def _spy_prfo(*a, **kw):
        seen_seeds.append(kw.get("seed_vecs_mw"))
        return fake_prfo, "lanczos_fd_hvp"

    monkeypatch.setattr(audit_mod, "_prfo_optimize_saddle_pluggable", _spy_prfo)
    # Also test v1_mw_unit + --seed-modes-npz forwarding (1 + 2 = 3 columns)
    extra_modes = np.random.default_rng(7).standard_normal((3 * n_at, 2))
    sm_path = tmp_path / "seeds.npz"
    np.savez(sm_path, **{c0["candidate_uuid"]: extra_modes})
    sm_map = audit_mod.load_seed_modes_npz(sm_path)
    v_nu2 = audit_mod.audit_single_candidate(
        _TrackMockOracle(ora0, track="generativeqc"),
        c0,
        expected_track="generativeqc",
        priority_rank=0,
        shard_idx=0,
        hessian_method="lanczos",
        lanczos_m=10,
        seed_modes_map=sm_map,
    )
    assert v_nu2["passed_full_certification"] is False
    assert v_nu2["failure_reason"] == "ts_nu2_not_positive"
    assert seen_seeds[-1] is not None and seen_seeds[-1].shape == (3 * n_at, 3)
    np.testing.assert_allclose(
        seen_seeds[-1][:, 0],
        np.asarray(c0["v1_mw_unit"], dtype=np.float64).reshape(-1),
        atol=1.0e-12,
    )

    # 6. Strict min_imag_tol_cm1 = 0.0 rejects endpoint r_min_nu1 = -0.5 cm^-1
    d_int = max(1, 3 * n_at - 6)
    ts_freqs = np.array([-500.0] + [120.0 + 50.0 * i for i in range(d_int - 1)], dtype=np.float64)
    ts_evals = np.array([-1e-5] + [1e-6 * (i + 1) for i in range(d_int - 1)], dtype=np.float64)
    good_prfo = PRFOResult(
        converged=True,
        is_index1_saddle=True,
        coords_ang=rec.ts_coords_ang,
        energy_eh=-10.0,
        grad_rms_eh_bohr=1.0e-4,
        grad_max_eh_bohr=2.0e-4,
        nu1_cm1=-500.0,
        nu2_cm1=120.0,
        n_imag=1,
        freqs_cm1=ts_freqs,
        evals_int=ts_evals,
        evecs_mw=np.eye(3 * n_at, d_int),
        steps_done=1,
        oracle_calls=2,
        spin_contamination=0.0,
    )
    monkeypatch.setattr(audit_mod, "_prfo_optimize_saddle_pluggable", lambda *a, **kw: (good_prfo, "mock"))
    mol_r = MoleculeInput(rec.atomic_numbers, rec.r_coords_ang, charge=float(rec.charge), uhf=int(rec.uhf))
    mol_p = MoleculeInput(rec.atomic_numbers, rec.p_coords_ang, charge=float(rec.charge), uhf=int(rec.uhf))
    monkeypatch.setattr(
        audit_mod,
        "bidirectional_endpoint_connectivity",
        lambda *a, **kw: ((mol_r, -10.02, 1.0e-4, 4), (mol_p, -10.03, 1.0e-4, 4)),
    )
    ep_freqs = np.array([-0.5] + [100.0 + 50.0 * i for i in range(d_int - 1)], dtype=np.float64)
    ep_evals = np.array([-1e-10] + [1e-6 * (i + 1) for i in range(d_int - 1)], dtype=np.float64)
    monkeypatch.setattr(
        audit_mod,
        "compute_hessian_mw_for_oracle",
        lambda *a, **kw: (None, ep_evals, np.eye(3 * n_at, d_int), ep_freqs, True, 1, "mock", 0.0),
    )
    v_ep = audit_mod.audit_single_candidate(
        _TrackMockOracle(ora0, track="gpu4pyscf"),
        c0,
        expected_track="gpu4pyscf",
        priority_rank=0,
        shard_idx=0,
        hessian_method="analytic",
    )
    assert v_ep["passed_full_certification"] is False
    assert v_ep["failure_reason"] == "endpoint_r_not_minimum"


# ---------------------------------------------------------------------------
# 2. Decode & verdict script tests
# ---------------------------------------------------------------------------


@pytest.mark.archive
def test_decode_dual_lock_before_opening_mapping_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    u1 = "00000000-0000-4000-8000-000000000101"
    u2 = "00000000-0000-4000-8000-000000000102"
    q_path = tmp_path / "queue.json"
    q_sha = _write_json_with_sha(
        q_path,
        {
            "schema": "blind-quantum-audit-queue/v1",
            "candidates": [
                {"candidate_uuid": u1, "reactant_id": "r1"},
                {"candidate_uuid": u2, "reactant_id": "r2"},
            ],
        },
        with_sidecar=False,
    )
    va_path = tmp_path / "va.json"
    vb_path = tmp_path / "vb.json"
    key_path = tmp_path / "v3_1_arm_mapping_key.json"
    _write_json_with_sha(
        key_path,
        {
            "schema": "rxnrlvr-v3-1-arm-mapping-key/v1",
            "anon_queue_sha256": q_sha,
            "uuid_to_members": {
                u1: [{"arm": "A", "k_index": 0, "k_1based": 1}],
                u2: [{"arm": "A", "k_index": 0, "k_1based": 1}],
            },
        },
        with_sidecar=False,
    )

    orig_read_bytes = Path.read_bytes
    key_opened: list[bool] = []

    def _spy_read_bytes(self: Path) -> bytes:
        if self.resolve() == key_path.resolve():
            key_opened.append(True)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _spy_read_bytes)

    rows_a = [_make_verdict_row(u1, "r1", track="gpu4pyscf", passed=True), _make_verdict_row(u2, "r2", track="gpu4pyscf", passed=False)]
    rows_b = [_make_verdict_row(u1, "r1", track="generativeqc", passed=True), _make_verdict_row(u2, "r2", track="generativeqc", passed=False)]
    _write_json_with_sha(va_path, _make_anon_report("gpu4pyscf", q_sha, rows_a))

    # 1. Missing Track B -> rejected BEFORE opening mapping key
    with pytest.raises(FileNotFoundError, match="generativeqc"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_path, verdicts_a_path=va_path, verdicts_b_path=vb_path, mapping_key_path=key_path
        )
    assert key_opened == []

    # 2. Tampered SHA-256 sidecar -> rejected BEFORE opening mapping key
    _write_json_with_sha(vb_path, _make_anon_report("generativeqc", q_sha, rows_b))
    Path(f"{vb_path}.sha256").write_text("0" * 64 + "  vb.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 tamper"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_path, verdicts_a_path=va_path, verdicts_b_path=vb_path, mapping_key_path=key_path
        )
    assert key_opened == []

    # 3. Mismatched queue_sha256 -> rejected BEFORE opening mapping key
    _write_json_with_sha(vb_path, _make_anon_report("generativeqc", "f" * 64, rows_b))
    with pytest.raises(ValueError, match="queue_sha256 mismatch"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_path, verdicts_a_path=va_path, verdicts_b_path=vb_path, mapping_key_path=key_path
        )
    assert key_opened == []

    # 4. Future finished_utc -> rejected BEFORE opening mapping key
    future_ts = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_json_with_sha(vb_path, _make_anon_report("generativeqc", q_sha, rows_b, finished_utc=future_ts))
    with pytest.raises(ValueError, match="strictly before"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_path, verdicts_a_path=va_path, verdicts_b_path=vb_path, mapping_key_path=key_path
        )
    assert key_opened == []

    # 5. Incomplete verdicts without --allow-partial-queue -> rejected BEFORE opening mapping key
    _write_json_with_sha(vb_path, _make_anon_report("generativeqc", q_sha, rows_b[:1]))
    with pytest.raises(ValueError, match="incomplete"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_path, verdicts_a_path=va_path, verdicts_b_path=vb_path, mapping_key_path=key_path
        )
    assert key_opened == []

    # 6. Mismatched mapping_key anon_queue_sha256 -> rejected AFTER opening key
    _write_json_with_sha(vb_path, _make_anon_report("generativeqc", q_sha, rows_b))
    _write_json_with_sha(
        key_path, {"anon_queue_sha256": "a" * 64, "uuid_to_members": {u1: [], u2: []}}, with_sidecar=False
    )
    with pytest.raises(ValueError, match="anon_queue_sha256"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_path, verdicts_a_path=va_path, verdicts_b_path=vb_path, mapping_key_path=key_path
        )
    assert len(key_opened) == 1


def _run_synthetic_verdict(
    hits_by_arm: dict[str, list[int]],
    *,
    delta_eq: float = 0.10,
    online_sig_arms: list[str] | None = None,
    c_train: dict[str, int] | None = None,
    ef_by_arm: dict[str, float] | None = None,
) -> dict[str, Any]:
    n_p = len(next(iter(hits_by_arm.values())))
    cands: list[dict[str, Any]] = []
    u2m: dict[str, list[dict[str, Any]]] = {}
    verdicts: list[dict[str, Any]] = []
    idx = 0
    for i in range(n_p):
        rid = f"P{i:02d}"
        for arm, vec in hits_by_arm.items():
            if vec[i]:
                idx += 1
                u = f"00000000-0000-4000-8000-{idx:012d}"
                cands.append({"candidate_uuid": u, "reactant_id": rid})
                u2m[u] = [{"arm": arm, "k_index": 0, "k_1based": 1, "search_cost_evals": 100}]
                verdicts.append(_make_verdict_row(u, rid, track="gpu4pyscf", passed=True))

    wc_arms: dict[str, Any] = {}
    for arm in hits_by_arm:
        ef = float((ef_by_arm or {}).get(arm, 4000.0))
        wc_arms[arm] = {
            "k_max": 4,
            "oracle_calls": ef,
            "metrics_by_k": {
                "K=4": {
                    "oracle_calls": ef,
                    "per_reactant": [{"reactant_id": f"P{i:02d}"} for i in range(n_p)],
                }
            },
        }
    paired_vs_a: dict[str, Any] = {}
    for a in online_sig_arms or []:
        paired_vs_a[a] = {
            "K=4": {"mcnemar_ge_1_channel": {"n_a_only": 0, "n_b_only": 15, "p_value": 1.0e-4}}
        }
    wc_summary = {"arms": wc_arms, "paired_vs_A": paired_vs_a}
    anon = _make_anon_report("gpu4pyscf", "0" * 64, verdicts)
    return decode_mod.decode_single_track(
        track="gpu4pyscf",
        anon_data=anon,
        cand_by_uuid={c["candidate_uuid"]: c for c in cands},
        mapping_key={"observed_arms": list(hits_by_arm.keys()), "uuid_to_members": u2m},
        world_c_summary=wc_summary,
        c_train=c_train if c_train is not None else {"A": 0, "D1": 45000, "B": 45000},
        dual_lock={"verified_before_opening_mapping_key": True},
        delta_eq=delta_eq,
        low_barrier_max_kcal=None,
        n_boot=2000,
        seed=123,
        repo_root=REPO_ROOT,
    )


@pytest.mark.archive
def test_decode_tost_vs_p_gt_005_and_all_six_verdicts() -> None:
    n = 40
    low = [1] * 8 + [0] * 32
    mid = [1] * 24 + [0] * 16
    mid_eq = [1] * 24 + [0] * 16
    high = [1] * 38 + [0] * 2

    # 1. GO_DISTILL_DOMINANT (D1 == E inside ±0.10, D1 > A and D1 > C)
    r1 = _run_synthetic_verdict(
        {"A": low, "B": low, "C": low, "D0": mid, "D1": mid, "E": mid_eq, "F0": mid, "F": mid}
    )
    assert r1["six_way_verdict"]["verdict"] == "GO_DISTILL_DOMINANT"
    assert r1["paired_comparisons"]["K=4"]["E_vs_D1"]["tost_equivalence_ge_1"]["equivalent"] is True
    # N* finite for D1 (same 4000 EF calls, 24 hits vs 8 hits -> c_sft=500, c_d1=166.67, denom=333.33 -> N*=135)
    assert r1["arms"]["D1"]["breakeven_n_star"]["n_star_parents"] == pytest.approx(45000.0 / (500.0 - 4000.0 / 24.0), rel=1e-2)
    # N* null for B (identical hit rate to A -> denom = 0)
    assert r1["arms"]["B"]["breakeven_n_star"]["n_star_parents"] is None
    assert r1["world_b_scaling_curve"]["available"] is False

    # 2. TOST vs p > 0.05: high-variance non-significant D1 vs E (10 only-D1, 10 only-E -> p=1.0, CI90 outside ±0.10)
    # MUST NOT be called GO_DISTILL_DOMINANT -> must be INCONCLUSIVE!
    d1_hv = [1] * 18 + [0] * 10 + [1] * 10 + [0] * 2
    e_hv = [1] * 28 + [0] * 12
    r_hv = _run_synthetic_verdict(
        {"A": low, "B": low, "C": low, "D1": d1_hv, "E": e_hv, "F0": low, "F": low}
    )
    cmp_de = r_hv["paired_comparisons"]["K=4"]["E_vs_D1"]
    assert cmp_de["mcnemar_ge_1"]["p_value"] > 0.05
    assert cmp_de["tost_equivalence_ge_1"]["equivalent"] is False
    assert r_hv["six_way_verdict"]["verdict"] == "INCONCLUSIVE"

    # 3. GO_COORD_RL_GAIN (E > D1 and E > A)
    r3 = _run_synthetic_verdict(
        {"A": low, "C": low, "D1": mid, "E": high, "F0": mid, "F": mid}
    )
    assert r3["six_way_verdict"]["verdict"] == "GO_COORD_RL_GAIN"

    # 4. GO_EVENT_RL_GAIN (F > D1, E, F0, A)
    r4 = _run_synthetic_verdict(
        {"A": low, "C": low, "D1": mid, "E": mid, "F0": mid, "F": high}
    )
    assert r4["six_way_verdict"]["verdict"] == "GO_EVENT_RL_GAIN"

    # 5. PIVOT_INIT (all B..F identical to A, hi95 = 0 <= 0.10, no online GFN2 sig gain)
    r5 = _run_synthetic_verdict(
        {"A": mid, "B": mid, "C": mid, "D1": mid, "E": mid, "F0": mid, "F": mid}
    )
    assert r5["six_way_verdict"]["verdict"] == "PIVOT_INIT"

    # 6. PIVOT_VERIFIER (online GFN2 sig gain, DFT has 0 gain)
    r6 = _run_synthetic_verdict(
        {"A": mid, "B": mid, "C": mid, "D1": mid, "E": mid, "F0": mid, "F": mid},
        online_sig_arms=["D1"],
    )
    assert r6["six_way_verdict"]["verdict"] == "PIVOT_VERIFIER"

    # Multi-checkpoint scaling curve + Classical_SE_GAD equal_budget block
    r_sc = _run_synthetic_verdict(
        {"A": low, "D1@15k": low, "D1@30k": mid, "D1@45k": high, "Classical_SE_GAD": low}
    )
    assert r_sc["world_b_scaling_curve"]["available"] is True
    assert r_sc["world_b_scaling_curve"]["stages_detected"] == ["15k", "30k", "45k"]
    assert "equal_budget" in r_sc["arms"]["Classical_SE_GAD"]["metrics_by_k"]


@pytest.mark.archive
def test_decode_end_to_end_and_cross_engine_concordance(tmp_path: Path) -> None:
    # 5 candidates: 2 both-pass, 1 A-only, 1 both-fail, 1 budget_exhausted on B (excluded from common_audited)
    uuids = [f"00000000-0000-4000-8000-{i:012d}" for i in range(1, 6)]
    q_path = tmp_path / "q.json"
    q_sha = _write_json_with_sha(
        q_path,
        {"schema": "blind-quantum-audit-queue/v1", "candidates": [{"candidate_uuid": u, "reactant_id": f"r{i}"} for i, u in enumerate(uuids)]},
        with_sidecar=False,
    )
    key_path = tmp_path / "key.json"
    _write_json_with_sha(
        key_path,
        {
            "schema": "rxnrlvr-v3-1-arm-mapping-key/v1",
            "anon_queue_sha256": q_sha,
            "observed_arms": ["A", "D1"],
            "uuid_to_members": {u: [{"arm": "A" if i < 2 else "D1", "k_index": 0, "k_1based": 1}] for i, u in enumerate(uuids)},
        },
        with_sidecar=False,
    )

    # Rotate + translate ts1 by exact 90 deg around z -> Kabsch RMSD must be ~0.0
    ts_base = np.array([[0.0, 0.0, 0.0], [1.2, 0.3, -0.1], [-0.4, 1.1, 0.2]], dtype=np.float64)
    rot_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ts_rot = (ts_base @ rot_z.T) + np.array([3.5, -2.0, 1.0])

    rows_a = [
        _make_verdict_row(uuids[0], "r0", track="gpu4pyscf", passed=True, ts_coords=ts_base.tolist(), nu1=-700.0, bar_fwd=10.0, bar_rev=16.0, d_rxn=-6.0, gpu_sec=400.0),
        _make_verdict_row(uuids[1], "r1", track="gpu4pyscf", passed=True, ts_coords=ts_base.tolist(), nu1=-600.0, bar_fwd=14.0, bar_rev=20.0, d_rxn=-6.0, gpu_sec=400.0),
        _make_verdict_row(uuids[2], "r2", track="gpu4pyscf", passed=True, gpu_sec=300.0),
        _make_verdict_row(uuids[3], "r3", track="gpu4pyscf", passed=False, gpu_sec=200.0),
        _make_verdict_row(uuids[4], "r4", track="gpu4pyscf", passed=True, gpu_sec=400.0),
    ]
    rows_b = [
        _make_verdict_row(uuids[0], "r0", track="generativeqc", passed=True, ts_coords=ts_rot.tolist(), nu1=-650.0, bar_fwd=8.0, bar_rev=15.0, d_rxn=-7.0, gpu_sec=200.0),
        _make_verdict_row(uuids[1], "r1", track="generativeqc", passed=True, ts_coords=ts_base.tolist(), nu1=-580.0, bar_fwd=10.0, bar_rev=17.0, d_rxn=-7.0, gpu_sec=200.0),
        _make_verdict_row(uuids[2], "r2", track="generativeqc", passed=False, gpu_sec=150.0),
        _make_verdict_row(uuids[3], "r3", track="generativeqc", passed=False, gpu_sec=100.0),
        _make_verdict_row(uuids[4], "r4", track="generativeqc", passed=False, budget_exhausted=True, gpu_sec=0.0),
    ]
    va_path = tmp_path / "anon_a.json"
    vb_path = tmp_path / "anon_b.json"
    _write_json_with_sha(va_path, _make_anon_report("gpu4pyscf", q_sha, rows_a, cold_sec=10.0, warm_sec=8.0))
    _write_json_with_sha(vb_path, _make_anon_report("generativeqc", q_sha, rows_b, cold_sec=5.0, warm_sec=4.0))

    out_dir = tmp_path / "out"
    rc = decode_mod.run_decode(
        [
            "--verdicts-gpu4pyscf",
            str(va_path),
            "--verdicts-generativeqc",
            str(vb_path),
            "--mapping-key",
            str(key_path),
            "--queue-json",
            str(q_path),
            "--delta-eq",
            "0.10",
            "--n-boot",
            "500",
            "--out-dir",
            str(out_dir),
            "--require-lockfiles",
        ]
    )
    assert rc == 0
    conc = json.loads((out_dir / "v3_2_cross_engine_concordance.json").read_text(encoding="utf-8"))
    assert conc["counts"]["n_common_all"] == 5
    assert conc["counts"]["n_common_audited"] == 4
    assert conc["counts"]["n_common_budget_exhausted_b"] == 1
    assert conc["confusion_matrix"] == {"both_pass": 2, "a_only_pass": 1, "b_only_pass": 0, "both_fail": 1}
    assert conc["raw_agreement_rate"] == pytest.approx(0.75)
    # p_o=0.75, p_e=(3*2 + 2*1)/16 = 0.5 -> kappa = 0.5
    assert conc["cohens_kappa"] == pytest.approx(0.5)
    assert conc["cohens_kappa_degenerate"] is False
    geom = conc["shared_pass_geometry_and_energetics"]
    assert geom["ts_kabsch_rmsd_ang"]["max"] < 1.0e-10
    assert geom["abs_d_nu1_cm1"]["mean"] == pytest.approx(35.0)
    assert geom["abs_d_barrier_fwd_kcal"]["mae"] == pytest.approx(3.0)
    assert geom["abs_d_barrier_rev_kcal"]["mae"] == pytest.approx(2.0)
    assert geom["abs_d_reaction_energy_kcal"]["mae"] == pytest.approx(1.0)
    assert conc["speedup_gpu_sec"]["warm_call_speedup_b_over_a"] == pytest.approx(2.0)
    assert conc["speedup_gpu_sec"]["cold_call_speedup_b_over_a"] == pytest.approx(2.0)

    # Degenerate 100% single-class agreement -> kappa=1.0, degenerate=True
    k_deg, is_deg, _ = decode_mod.compute_cohens_kappa(5, 0, 0, 0)
    assert k_deg == 1.0 and is_deg is True

    # Verdict divergence flag
    va_dec = json.loads((out_dir / "v3_2_verdict_gpu4pyscf.json").read_text(encoding="utf-8"))
    vb_dec = json.loads((out_dir / "v3_2_verdict_generativeqc.json").read_text(encoding="utf-8"))
    va_dec["six_way_verdict"]["verdict"] = "GO_DISTILL_DOMINANT"
    vb_dec["six_way_verdict"]["verdict"] = "INCONCLUSIVE"
    c_div = decode_mod.compute_cross_engine_concordance(
        data_a=json.loads(va_path.read_text(encoding="utf-8")),
        data_b=json.loads(vb_path.read_text(encoding="utf-8")),
        verdict_a=va_dec,
        verdict_b=vb_dec,
        dual_lock={},
        repo_root=REPO_ROOT,
    )
    assert c_div["verdict_comparison"]["verdicts_agree"] is False
    assert c_div["verdict_comparison"]["verdict_divergence_flagged"] is True
    assert c_div["verdict_comparison"]["divergence_note"] is not None

    # Tagged offline training summary (D1_offline) must not clobber online D1 C_train
    ev_path = tmp_path / "online_ev.json"
    ev_path.write_text(
        json.dumps(
            {
                "schema": "rxnrlvr-v3-1-six-arm-matrix-online/v1",
                "training_runs": {
                    "D1": {"arm": "D1", "oracle_calls_used": 44500},
                    "D1_offline": {"arm": "D1", "oracle_calls_used": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    _, ct = decode_mod.load_world_c_and_train_info(ev_path, None, None)
    assert ct["D1"] == 44500 and ct["D1_offline"] == 0


def test_review_130_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for all bugs caught in read-only review #130."""
    from rxnrlvr.geometry import canonicalize_mode_sign

    # #4: _canonicalize_mode_sign matches geometry.canonicalize_mode_sign (argmax(abs) >= 0)
    v = np.array([0.05, -0.99, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    got = np.asarray(audit_mod._canonicalize_mode_sign(v, 2), dtype=np.float64).ravel()
    ref = canonicalize_mode_sign((v / np.linalg.norm(v)).reshape(2, 3)).ravel()
    assert float(np.dot(got, ref)) == pytest.approx(1.0, abs=1e-12)

    # #1 & #5 & #8: JSONL resume truncation, 0-byte file, accounting preservation, max_candidates fingerprint
    rec, ora0, c1 = _make_queue_candidate("00000000-0000-4000-8000-000000000201", seed=0, k_min=1)
    _, _, c2 = _make_queue_candidate("00000000-0000-4000-8000-000000000202", seed=0, k_min=2)
    q_path = tmp_path / "q2.json"
    q_sha = _write_json_with_sha(
        q_path, {"schema": "blind-quantum-audit-queue/v1", "candidates": [c1, c2]}, with_sidecar=False
    )

    # 0-byte JSONL file on --resume writes meta header and succeeds on subsequent --resume
    out_z = tmp_path / "zero.json"
    jsonl_z = out_z.with_suffix(".jsonl")
    jsonl_z.write_bytes(b"")
    m_z1 = _TrackMockOracle(ora0, track="gpu4pyscf")
    audit_mod.run_audit(["--track", "gpu4pyscf", "--queue-json", str(q_path), "--out-json", str(out_z), "--resume"], oracle_override=m_z1)
    rep_z1 = json.loads(out_z.read_text(encoding="utf-8"))
    assert rep_z1["accounting"]["n_hessian_calls"] > 0
    assert jsonl_z.read_text(encoding="utf-8").splitlines()[0].startswith('{"_type": "meta"')

    # Second --resume preserves n_hessian_calls, n_cache_hits, and wall_sec with 0 new calls
    m_z2 = _TrackMockOracle(ora0, track="gpu4pyscf")
    audit_mod.run_audit(["--track", "gpu4pyscf", "--queue-json", str(q_path), "--out-json", str(out_z), "--resume"], oracle_override=m_z2)
    rep_z2 = json.loads(out_z.read_text(encoding="utf-8"))
    assert m_z2.total_calls == 0
    assert rep_z2["accounting"]["n_hessian_calls"] == rep_z1["accounting"]["n_hessian_calls"]
    assert rep_z2["wall_sec"] >= sum(float(v["wall_sec"]) for v in rep_z1["verdicts"])

    # Truncated trailing partial line (no \n) is truncated cleanly and next resume succeeds
    out_t = tmp_path / "trunc.json"
    jsonl_t = out_t.with_suffix(".jsonl")
    valid_lines = jsonl_z.read_text(encoding="utf-8").splitlines(keepends=True)
    # Keep meta + c1 only, then append garbage partial line without trailing newline
    jsonl_t.write_bytes(valid_lines[0].encode("utf-8") + valid_lines[1].encode("utf-8") + b'{"_type": "verdict", "broken')
    m_t1 = _TrackMockOracle(ora0, track="gpu4pyscf")
    audit_mod.run_audit(["--track", "gpu4pyscf", "--queue-json", str(q_path), "--out-json", str(out_t), "--resume"], oracle_override=m_t1)
    assert json.loads(out_t.read_text(encoding="utf-8"))["n_verdicts"] == 2
    # Must survive a SECOND --resume (no concatenated garbage line!)
    m_t2 = _TrackMockOracle(ora0, track="gpu4pyscf")
    audit_mod.run_audit(["--track", "gpu4pyscf", "--queue-json", str(q_path), "--out-json", str(out_t), "--resume"], oracle_override=m_t2)
    assert m_t2.total_calls == 0

    # #8: changing --max-candidates fails --resume fingerprint check
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        audit_mod.run_audit(
            ["--track", "gpu4pyscf", "--queue-json", str(q_path), "--max-candidates", "1", "--out-json", str(out_t), "--resume"],
            oracle_override=_TrackMockOracle(ora0, track="gpu4pyscf"),
        )

    # #2: merge_shard_files rejects dry_run=True, cross_fallback_allowed=True, and mismatched thresholds
    base_sh = json.loads(out_z.read_text(encoding="utf-8"))
    base_sh["sharding"] = {"merged": False, "shard_idx": 0, "num_shards": 2}
    base_sh["verdicts"] = [base_sh["verdicts"][0]]
    sh1 = json.loads(json.dumps(base_sh))
    sh1["sharding"] = {"merged": False, "shard_idx": 1, "num_shards": 2}
    sh1["verdicts"] = [json.loads(out_z.read_text(encoding="utf-8"))["verdicts"][1]]
    p_s0, p_s1 = tmp_path / "ms0.json", tmp_path / "ms1.json"
    p_s0.write_text(json.dumps(base_sh), encoding="utf-8")

    for bad_patch, match in (
        ({"dry_run": True}, "dry_run"),
        ({"cross_fallback_allowed": True}, "cross_fallback_allowed"),
        ({"thresholds": {"ts_nu2_min_cm1": -999.0}}, "thresholds"),
    ):
        bad_s = json.loads(json.dumps(sh1))
        bad_s.update(bad_patch)
        p_s1.write_text(json.dumps(bad_s), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            audit_mod.merge_shard_files([p_s0, p_s1], tmp_path / "m_bad.json")

    # Weighted warm_call_sec_mean across shards (10 calls @ 1.0s + 1 call @ 12.0s -> 2.0s, not 6.5s)
    w_s0 = json.loads(json.dumps(base_sh))
    w_s1 = json.loads(json.dumps(sh1))
    w_s0["accounting"].update({"uncached_calls": 11, "n_hessian_calls": 0, "n_hvp_calls": 0, "cold_call_sec": 5.0, "warm_call_sec_mean": 1.0})
    w_s1["accounting"].update({"uncached_calls": 2, "n_hessian_calls": 0, "n_hvp_calls": 0, "cold_call_sec": 5.0, "warm_call_sec_mean": 12.0})
    p_s0.write_text(json.dumps(w_s0), encoding="utf-8")
    p_s1.write_text(json.dumps(w_s1), encoding="utf-8")
    merged_w = audit_mod.merge_shard_files([p_s0, p_s1], tmp_path / "m_ok.json")
    assert merged_w["accounting"]["warm_call_sec_mean"] == pytest.approx(2.0)

    # #5: mid-PRFO budget error records dft_calls_optts_hess >= dft_calls_uncached
    tiny = _TrackMockOracle(ora0, track="gpu4pyscf", max_calls=1)
    v_bud = audit_mod.audit_single_candidate(
        tiny, c1, expected_track="gpu4pyscf", priority_rank=0, shard_idx=0, hessian_method="analytic"
    )
    assert v_bud["budget_exhausted"] is True and v_bud["dft_calls_optts_hess"] >= v_bud["dft_calls_uncached"] >= 1

    # Minor: device="cuda:0" triggers check_libcudart_available
    called_cuda: list[bool] = []
    monkeypatch.setattr(audit_mod, "check_libcudart_available", lambda: (_ for _ in ()).throw(RuntimeError("cuda0_guard")))
    with pytest.raises(RuntimeError, match="cuda0_guard"):
        audit_mod.run_audit(
            ["--track", "generativeqc", "--device", "cuda:0", "--queue-json", str(q_path), "--out-json", str(tmp_path / "c0.json")],
            oracle_override=_TrackMockOracle(ora0, track="generativeqc"),
        )
    assert not called_cuda


@pytest.mark.archive
def test_review_130_decode_regressions(tmp_path: Path) -> None:
    """Archived v3_2_decode_and_verdict.py regressions from review #130."""
    _, _, c1 = _make_queue_candidate("00000000-0000-4000-8000-000000000201", seed=0, k_min=1)

    # #6: bare --train-summary honors tag; missing --train-runs-dir raises FileNotFoundError
    ts_on = tmp_path / "arm_D1_summary.json"
    ts_off = tmp_path / "arm_D1_offline_summary.json"
    ts_on.write_text(json.dumps({"arm": "D1", "oracle_calls_used": 45000}), encoding="utf-8")
    ts_off.write_text(json.dumps({"arm": "D1", "tag": "offline", "oracle_calls_used": 0}), encoding="utf-8")
    _, ct_bare = decode_mod.load_world_c_and_train_info(None, [str(ts_on), str(ts_off)], None)
    assert ct_bare["D1"] == 45000 and ct_bare["D1_offline"] == 0
    with pytest.raises(FileNotFoundError, match="train-runs-dir"):
        decode_mod.load_world_c_and_train_info(None, None, tmp_path / "does_not_exist")

    # #7: PIVOT_VERIFIER requires ci95[1] <= delta_eq (wide CI with delta=+0.08 -> INCONCLUSIVE)
    a_noisy = [1] * 10 + [0] * 10 + [1] * 8 + [0] * 12
    d_noisy = [1] * 10 + [1] * 10 + [0] * 8 + [0] * 12
    r_pv = _run_synthetic_verdict(
        {"A": a_noisy, "D1": d_noisy, "E": d_noisy, "C": a_noisy},
        online_sig_arms=["D1"],
        delta_eq=0.10,
    )
    assert r_pv["six_way_verdict"]["verdict"] == "INCONCLUSIVE"
    assert "D_better_than_E" in r_pv["six_way_verdict"]["diagnostics"]

    # Minor: duplicate UUID in queue.json rejected by verify_dual_lock_and_load
    q_dup = tmp_path / "q_dup.json"
    _write_json_with_sha(q_dup, {"schema": "blind-quantum-audit-queue/v1", "candidates": [c1, dict(c1)]}, with_sidecar=False)
    with pytest.raises(ValueError, match="Duplicate"):
        decode_mod.verify_dual_lock_and_load(
            queue_path=q_dup,
            verdicts_a_path=tmp_path / "x.json",
            verdicts_b_path=tmp_path / "y.json",
            mapping_key_path=tmp_path / "k.json",
        )

    # Minor: online_sig_arms numeric K fallback (K=16 > K=2 > K=1)
    verdict_numk = decode_mod.compute_six_way_verdict(
        arm_blocks_primary=r_pv["arms"]["A"]["metrics_by_k"]["K=4"] and {a: r_pv["arms"][a]["metrics_by_k"]["K=4"] for a in r_pv["arms"]},
        paired_primary=r_pv["paired_comparisons"]["K=4"],
        world_c_summary={
            "paired_vs_A": {
                "D1": {
                    "K=1": {"mcnemar_ge_1_channel": {"n_a_only": 0, "n_b_only": 20, "p_value": 1e-6}},
                    "K=16": {"mcnemar_ge_1_channel": {"n_a_only": 0, "n_b_only": 0, "p_value": 1.0}},
                }
            }
        },
        delta_eq=0.10,
    )
    assert verdict_numk["diagnostics"]["online_gfn2_arms_sig_better_than_A"] == []
