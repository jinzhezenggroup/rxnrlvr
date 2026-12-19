"""Unit tests for V4.2 OpenCRNExplorer upgrades and CRN discovery/DFT helpers.

Strictly torch-free at top level so all non-model tests execute cleanly inside minimal
QC environments (``xtbflow-qc`` / ``rxnrlvr-gqc``) as well as ``xtbflow``; the single
model/mode-head/zero-spin-cond test uses ``pytest.importorskip("torch")``.
"""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rxnrlvr.crn.certify import ElementaryStep as CertifyElementaryStep
from rxnrlvr.crn.explorer import (
    CRNConfig,
    CRNResult,
    EYRING_RATE_MODEL,
    KB_OVER_H_S_PER_K,
    R_KCAL_MOL_K,
    ElementaryStep,
    OpenCRNExplorer,
    SpeciesNode,
    _extract_multistep_routes,
    assign_fragment_charges_and_spins,
    compute_eyring_branching,
    export_intermediates_records,
)
from rxnrlvr.data import load_records_npz, make_synthetic_dataset, save_records_npz
from rxnrlvr.geometry import (
    HARTREE_TO_KCAL_MOL,
    canonical_graph_key,
    compute_kekule_be_matrix,
    covalent_adjacency,
)
from rxnrlvr.oracles import (
    PERIODIC_TABLE_ELEMENTS,
    HarmonicSaddleMockOracle,
    MoleculeInput,
    OracleBatchResult,
    OracleCapabilities,
    QuantumOracle,
)
from rxnrlvr.verifier.saddle import VerificationResult

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Verified 3D molecular fixtures (covalent_scale=1.25; exact odd/even parity)
# ---------------------------------------------------------------------------
# C2H5O• (8 atoms, 3 heavy: C, C, O; sum(Z) = 25 odd -> neutral doublet q=0, uhf=1)
Z_C2H5O = np.array([6, 6, 8, 1, 1, 1, 1, 1], dtype=np.int32)
COORDS_A = np.array(  # ethoxy CH3-CH2-O•
    [
        [0.00, 0.00, 0.00],
        [1.52, 0.00, 0.00],
        [2.10, 1.30, 0.00],
        [-0.50, 0.85, 0.40],
        [-0.50, -0.85, 0.40],
        [-0.50, 0.00, -0.95],
        [1.90, -0.60, 0.80],
        [1.90, -0.60, -0.80],
    ],
    dtype=np.float64,
)
COORDS_B = COORDS_A.copy()  # 1-hydroxyethyl CH3-CH•-OH (H7 moved from C1 to O2)
COORDS_B[7] = [3.06, 1.30, 0.00]

COORDS_B_CONF2 = COORDS_B.copy()  # distinct conformer of B (same topology)
COORDS_B_CONF2[6] = [1.90, -0.55, 0.83]

COORDS_C = COORDS_A.copy()  # 2-hydroxyethyl •CH2-CH2-OH (H3 moved from C0 to O2)
COORDS_C[3] = [3.06, 1.30, 0.00]

# Two geometrically distinct TSs (heavy-atom Kabsch RMSD >> 0.15 A) and one near-duplicate (<< 0.15 A)
TS1_AB = COORDS_A.copy()
TS1_AB[7] = [2.45, 0.65, -0.45]

TS1_AB_NEAR = TS1_AB.copy()
TS1_AB_NEAR[2] = [2.13, 1.30, 0.00]  # heavy-atom RMSD ~ 0.012 A <= 0.15 A

TS2_AB = COORDS_A.copy()
TS2_AB[2] = [0.50, 2.40, 0.50]  # large heavy-atom displacement -> RMSD > 0.5 A
TS2_AB[7] = [1.20, 1.40, 0.30]

# C3H7O• (11 atoms, sum(Z) = 33 odd) -> C2H5• (7 atoms, sum(Z)=17 odd) + CH2O (4 atoms, sum(Z)=16 even)
Z_C3H7O = np.array([6, 6, 6, 8, 1, 1, 1, 1, 1, 1, 1], dtype=np.int32)
COORDS_PROPOXY = np.array(
    [
        [0.00, 0.00, 0.00],
        [1.52, 0.00, 0.00],
        [2.28, 1.31, 0.00],
        [3.70, 1.31, 0.00],
        [-0.45, 0.85, 0.45],
        [-0.45, -0.85, 0.45],
        [-0.45, 0.00, -0.98],
        [1.85, -0.58, 0.82],
        [1.85, -0.58, -0.82],
        [1.95, 1.88, 0.82],
        [1.95, 1.88, -0.82],
    ],
    dtype=np.float64,
)
COORDS_PROPOXY_DISSOC = COORDS_PROPOXY.copy()
COORDS_PROPOXY_DISSOC[[2, 3, 9, 10], 0] += 6.0  # break C1-C2 cleanly -> 2 components
TS_PROPOXY_DISSOC = COORDS_PROPOXY.copy()
TS_PROPOXY_DISSOC[[2, 3, 9, 10], 0] += 0.9

# Downstream dissociation of ethyl radical fragment C2H5• (7 atoms) -> C2H4 (6) + H• (1)
COORDS_ETHYL_DISSOC = COORDS_PROPOXY[[0, 1, 4, 5, 6, 7, 8]].copy()
COORDS_ETHYL_DISSOC[2] = [-5.00, 0.00, 0.00]
TS_ETHYL_DISSOC = COORDS_PROPOXY[[0, 1, 4, 5, 6, 7, 8]].copy()
TS_ETHYL_DISSOC[2] = [-1.40, 0.85, 0.45]


def _graph_key(z: np.ndarray, coords: np.ndarray, *, charge: float, uhf: int) -> str:
    adj = covalent_adjacency(z, coords, scale=1.25)
    key, _ = canonical_graph_key(z, adj, charge=charge, uhf=uhf)
    return key


class ZeroForceMockOracle(QuantumOracle):
    """Exact zero-force mock oracle so L-BFGS relaxes in 1 call and preserves exact geometries."""

    name = "zero_force_crn_mock"
    capabilities = OracleCapabilities(
        name="zero_force_crn_mock",
        supported_elements=PERIODIC_TABLE_ELEMENTS,
        supports_open_shell=True,
        supports_charged=True,
        supports_electronic_features=True,
        variational_forces=True,
        engine_track="mock",
    )

    def __init__(self, energy_fn: Any = None) -> None:
        self._energy_fn = energy_fn or (lambda _m: -100.0)
        self.total_calls = 0
        self.seen_states: list[tuple[int, float, int]] = []

    def evaluate_batch(
        self,
        molecules: list[MoleculeInput],
        *,
        want_forces: bool = True,
    ) -> OracleBatchResult:
        n_m = len(molecules)
        self.total_calls += n_m
        energies = np.empty(n_m, dtype=np.float64)
        s2 = np.empty(n_m, dtype=np.float64)
        forces: list[np.ndarray] = []
        q_at: list[np.ndarray] = []
        s_at: list[np.ndarray] = []
        w_at: list[np.ndarray] = []
        for i, mol in enumerate(molecules):
            self.seen_states.append((mol.n_atoms, float(mol.charge), int(mol.uhf)))
            energies[i] = float(self._energy_fn(mol))
            s2[i] = float(mol.exact_s2)
            forces.append(np.zeros((mol.n_atoms, 3), dtype=np.float64))
            q_at.append(np.zeros(mol.n_atoms, dtype=np.float64))
            s_at.append(np.full(mol.n_atoms, float(mol.uhf) / max(mol.n_atoms, 1), dtype=np.float64))
            w_at.append(np.ones(mol.n_atoms, dtype=np.float64))
        return OracleBatchResult(
            energies_eh=energies,
            forces_eh_bohr=forces if want_forces else None,
            converged=np.ones(n_m, dtype=bool),
            s2_expectation=s2,
            q_atomic=q_at,
            s_atomic=s_at,
            wiberg_val=w_at,
            calls_consumed=n_m,
        )


def _make_vr(
    *,
    e_ts: float,
    e_r: float,
    e_p: float,
    channel_key: str,
    x_p: np.ndarray,
    grad_rms: float = 1.0e-3,
    n_evals: int = 1,
    reward: float = 1.0,
) -> VerificationResult:
    return VerificationResult(
        status="verified_one_R",
        converged=True,
        energy_eh=float(e_ts),
        barrier_fwd_kcal=float((e_ts - e_r) * HARTREE_TO_KCAL_MOL),
        barrier_rev_kcal=float((e_ts - e_p) * HARTREE_TO_KCAL_MOL),
        grad_rms_eh_bohr=float(grad_rms),
        grad_max_eh_bohr=float(grad_rms * 2.0),
        min_dist_ang=0.95,
        nu1_cm1=-600.0,
        nu2_cm1=120.0,
        n_imag=1,
        is_index1_saddle=True,
        v1_cart_unit=None,
        irc_label="one_R",
        irc_connected=True,
        irc_score=1.0,
        channel_key=channel_key,
        channel_display=channel_key,
        x_p_irc_ang=np.asarray(x_p, dtype=np.float64).copy(),
        b_p_irc=None,
        spin_contamination=0.0,
        reward=float(reward),
        n_oracle_evals=int(n_evals),
    )


def _install_scripted_gad(
    monkeypatch: pytest.MonkeyPatch,
    explorer: OpenCRNExplorer,
    outcomes_by_source: dict[str, list[tuple[np.ndarray, VerificationResult]]],
    *,
    oracle: ZeroForceMockOracle | None = None,
) -> None:
    counters: dict[str, int] = {}

    def _fake_gad(
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        gad_steps: int = 16,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
        gad_finish_prfo_steps: int | None = None,
    ) -> tuple[MoleculeInput, VerificationResult]:
        _ = (b_r, b_pred, gad_steps, e_r_eh, seed_mode_mw, gad_finish_prfo_steps)
        src_key = _graph_key(mol_r.atomic_numbers, mol_r.coords_ang, charge=mol_r.charge, uhf=mol_r.uhf)
        idx = counters.get(src_key, 0)
        counters[src_key] = idx + 1
        seq = outcomes_by_source.get(src_key, [])
        if idx < len(seq):
            x_ref, vr = seq[idx]
            if oracle is not None:
                oracle.total_calls += int(vr.n_oracle_evals)
            return MoleculeInput(mol_r.atomic_numbers, x_ref.copy(), charge=mol_r.charge, uhf=mol_r.uhf), vr
        if oracle is not None:
            oracle.total_calls += 1
        return mol_ts, VerificationResult(
            status="non_index1",
            converged=True,
            energy_eh=-99.9,
            barrier_fwd_kcal=60.0,
            barrier_rev_kcal=float("nan"),
            grad_rms_eh_bohr=0.05,
            grad_max_eh_bohr=0.10,
            min_dist_ang=0.95,
            nu1_cm1=100.0,
            nu2_cm1=200.0,
            n_imag=0,
            is_index1_saddle=False,
            v1_cart_unit=None,
            irc_label="not_run",
            irc_connected=False,
            irc_score=0.0,
            channel_key=None,
            channel_display=None,
            x_p_irc_ang=None,
            b_p_irc=None,
            spin_contamination=0.0,
            reward=-0.1,
            n_oracle_evals=1,
        )

    monkeypatch.setattr(explorer.verifier, "search_and_verify_single_ended", _fake_gad)


def _dummy_species(key: str, energy_eh: float, *, generation: int = 0) -> SpeciesNode:
    return SpeciesNode(
        species_key=key,
        display_label=key,
        atomic_numbers=Z_C2H5O.copy(),
        coords_ang=COORDS_A.copy(),
        b_mat=np.zeros((len(Z_C2H5O), len(Z_C2H5O)), dtype=np.float32),
        charge=0.0,
        uhf=1,
        energy_eh=float(energy_eh),
        generation=int(generation),
        min_path_barrier_kcal=0.0,
    )


def _dummy_step(
    step_id: str,
    src: str,
    tgt: str,
    e_r: float,
    e_ts: float,
    e_p: float,
    *,
    gen: int = 1,
) -> ElementaryStep:
    return ElementaryStep(
        step_id=step_id,
        source_key=src,
        target_key=tgt,
        channel_key=f"ch_{src}_{tgt}",
        generation=gen,
        ts_coords_ang=TS1_AB.copy(),
        r_coords_ang=COORDS_A.copy(),
        p_coords_ang=COORDS_B.copy(),
        ts_energy_eh=float(e_ts),
        r_energy_eh=float(e_r),
        p_energy_eh=float(e_p),
        barrier_fwd_kcal=float((e_ts - e_r) * HARTREE_TO_KCAL_MOL),
        barrier_rev_kcal=float((e_ts - e_p) * HARTREE_TO_KCAL_MOL),
        nu1_cm1=-500.0,
        nu2_cm1=100.0,
        grad_rms_eh_bohr=1.0e-3,
        charge=0.0,
        uhf=1,
        atomic_numbers=Z_C2H5O.copy(),
    )


# ---------------------------------------------------------------------------
# (a) Competing parallel TSs preserved; near-duplicate merged to lowest E
# ---------------------------------------------------------------------------
def test_competing_parallel_ts_preserved_and_near_dup_merged(monkeypatch: pytest.MonkeyPatch) -> None:
    key_a = _graph_key(Z_C2H5O, COORDS_A, charge=0.0, uhf=1)
    key_b = _graph_key(Z_C2H5O, COORDS_B, charge=0.0, uhf=1)
    assert key_a != key_b

    def _efn(m: MoleculeInput) -> float:
        k = _graph_key(m.atomic_numbers, m.coords_ang, charge=m.charge, uhf=m.uhf)
        return -100.0 if k == key_a else -99.99

    oracle = ZeroForceMockOracle(_efn)
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=1,
        max_species_to_expand=1,
        samples_per_species=4,
        gad_steps=1,
        n_workers=1,
        ts_dedup_rmsd_ang=0.15,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)
    _install_scripted_gad(
        monkeypatch,
        explorer,
        {
            key_a: [
                # Same channel_key as #2, higher energy -> should merge into #2 (TS1_AB_NEAR)
                (TS1_AB, _make_vr(e_ts=-99.960, e_r=-100.0, e_p=-99.99, channel_key="chan_h", x_p=COORDS_B, grad_rms=2.0e-3)),
                (TS1_AB_NEAR, _make_vr(e_ts=-99.965, e_r=-100.0, e_p=-99.99, channel_key="chan_h", x_p=COORDS_B, grad_rms=1.0e-3)),
                # Same channel_key, distinct geometry (RMSD > 0.15 A) -> MUST be preserved!
                (TS2_AB, _make_vr(e_ts=-99.950, e_r=-100.0, e_p=-99.99, channel_key="chan_h", x_p=COORDS_B, grad_rms=1.0e-3)),
                # Different channel_key at same geometry -> MUST also be preserved!
                (TS1_AB_NEAR, _make_vr(e_ts=-99.940, e_r=-100.0, e_p=-99.99, channel_key="chan_alt", x_p=COORDS_B, grad_rms=1.0e-3)),
            ]
        },
        oracle=oracle,
    )
    crn = explorer.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    prefix = f"{key_a[:8]}_to_{key_b[:8]}_ts"
    assert sorted(crn.steps.keys()) == [f"{prefix}0", f"{prefix}1", f"{prefix}2"]
    assert crn.steps[f"{prefix}0"].ts_energy_eh == pytest.approx(-99.965)
    assert crn.steps[f"{prefix}1"].ts_energy_eh == pytest.approx(-99.950)
    assert crn.steps[f"{prefix}2"].channel_key == "chan_alt"
    assert isinstance(crn.steps[f"{prefix}0"], CertifyElementaryStep)
    # Round-trip JSON compatibility with base certify.ElementaryStep
    rt = CertifyElementaryStep.from_json_dict(crn.steps[f"{prefix}0"].to_json_dict())
    assert rt.step_id == f"{prefix}0"


# ---------------------------------------------------------------------------
# (b) Reverse-edge linking B -> A <-> A -> B
# ---------------------------------------------------------------------------
def test_reverse_edge_linking(monkeypatch: pytest.MonkeyPatch) -> None:
    key_a = _graph_key(Z_C2H5O, COORDS_A, charge=0.0, uhf=1)
    key_b = _graph_key(Z_C2H5O, COORDS_B, charge=0.0, uhf=1)

    def _efn(m: MoleculeInput) -> float:
        k = _graph_key(m.atomic_numbers, m.coords_ang, charge=m.charge, uhf=m.uhf)
        return -100.0 if k == key_a else -99.99

    # Proper 90-degree rotation around z + translation of TS1_AB (det(R) = +1)
    rot_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ts_ba = TS1_AB @ rot_z.T + np.array([1.2, -0.5, 0.3], dtype=np.float64)

    oracle = ZeroForceMockOracle(_efn)
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=2,
        max_species_to_expand=2,
        samples_per_species=1,
        gad_steps=1,
        n_workers=1,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)
    _install_scripted_gad(
        monkeypatch,
        explorer,
        {
            key_a: [(TS1_AB, _make_vr(e_ts=-99.960, e_r=-100.0, e_p=-99.99, channel_key="ch_ab", x_p=COORDS_B))],
            key_b: [(ts_ba, _make_vr(e_ts=-99.958, e_r=-99.99, e_p=-100.0, channel_key="ch_ba", x_p=COORDS_A))],
        },
        oracle=oracle,
    )
    crn = explorer.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    st_ab = next(s for s in crn.steps.values() if s.source_key == key_a and s.target_key == key_b)
    st_ba = next(s for s in crn.steps.values() if s.source_key == key_b and s.target_key == key_a)
    assert st_ab.reverse_step_id == st_ba.step_id
    assert st_ba.reverse_step_id == st_ab.step_id
    assert st_ab.barrier_consistency_kcal == pytest.approx(0.002 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)
    assert st_ba.barrier_consistency_kcal == pytest.approx(0.002 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)
    assert st_ab.rxn_energy_consistency_kcal == pytest.approx(0.0, abs=1.0e-4)


# ---------------------------------------------------------------------------
# (c) Lowest-energy conformer update + span tracking
# ---------------------------------------------------------------------------
def test_lowest_energy_conformer_update_and_span(monkeypatch: pytest.MonkeyPatch) -> None:
    key_a = _graph_key(Z_C2H5O, COORDS_A, charge=0.0, uhf=1)
    key_b = _graph_key(Z_C2H5O, COORDS_B, charge=0.0, uhf=1)
    assert _graph_key(Z_C2H5O, COORDS_B_CONF2, charge=0.0, uhf=1) == key_b

    def _efn(m: MoleculeInput) -> float:
        if np.allclose(m.coords_ang, COORDS_A, atol=1.0e-3):
            return -100.0
        if np.allclose(m.coords_ang, COORDS_B, atol=1.0e-3):
            return -99.985  # higher-energy conformer discovered first
        if np.allclose(m.coords_ang, COORDS_B_CONF2, atol=1.0e-3):
            return -99.990  # lower-energy conformer discovered second (-0.005 Eh)
        return -99.980

    oracle = ZeroForceMockOracle(_efn)
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=1,
        max_species_to_expand=1,
        samples_per_species=2,
        gad_steps=1,
        n_workers=1,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)
    _install_scripted_gad(
        monkeypatch,
        explorer,
        {
            key_a: [
                # Lower TS processed first -> visits COORDS_B (-99.985)
                (TS1_AB, _make_vr(e_ts=-99.970, e_r=-100.0, e_p=-99.985, channel_key="ch_b1", x_p=COORDS_B)),
                # Higher TS processed second -> visits COORDS_B_CONF2 (-99.990)
                (TS2_AB, _make_vr(e_ts=-99.950, e_r=-100.0, e_p=-99.990, channel_key="ch_b2", x_p=COORDS_B_CONF2)),
            ]
        },
        oracle=oracle,
    )
    crn = explorer.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    node_b = crn.species[key_b]
    assert node_b.energy_eh == pytest.approx(-99.990)
    assert node_b.best_conformer_idx == 1
    assert node_b.n_conformers_seen == 2
    assert node_b.conformer_energy_span_kcal == pytest.approx(0.005 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)
    assert np.allclose(node_b.coords_ang, COORDS_B_CONF2)
    assert node_b.min_path_barrier_kcal == pytest.approx(0.030 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)


# ---------------------------------------------------------------------------
# (d) Dissociation exact odd-electron parity, offset, and ambiguous fail-closed
# ---------------------------------------------------------------------------
def test_dissociation_exact_parity_and_cofragment_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    z_ethyl = Z_C3H7O[[0, 1, 4, 5, 6, 7, 8]]
    z_ch2o = Z_C3H7O[[2, 3, 9, 10]]
    key_r0 = _graph_key(Z_C3H7O, COORDS_PROPOXY, charge=0.0, uhf=1)
    key_ethyl = _graph_key(z_ethyl, COORDS_PROPOXY[[0, 1, 4, 5, 6, 7, 8]], charge=0.0, uhf=1)
    key_ch2o = _graph_key(z_ch2o, COORDS_PROPOXY[[2, 3, 9, 10]], charge=0.0, uhf=0)
    key_h = _graph_key(np.array([1], dtype=np.int32), np.zeros((1, 3)), charge=0.0, uhf=1)

    def _efn(m: MoleculeInput) -> float:
        if m.n_atoms == 11:
            return -100.00 if np.allclose(m.coords_ang, COORDS_PROPOXY, atol=1.0e-3) else -99.98
        if m.n_atoms == 7:
            return -60.00 if int(m.uhf) == 1 else -59.50
        if m.n_atoms == 4:
            return -39.97
        if m.n_atoms == 6:
            return -59.46
        if m.n_atoms == 1:
            return -0.50
        return 0.0

    oracle = ZeroForceMockOracle(_efn)
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=2,
        max_species_to_expand=4,
        samples_per_species=1,
        gad_steps=1,
        n_workers=1,
        expand_radical_fragments=True,
        min_fragment_atoms=5,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)
    _install_scripted_gad(
        monkeypatch,
        explorer,
        {
            key_r0: [
                (
                    TS_PROPOXY_DISSOC,
                    _make_vr(e_ts=-99.96, e_r=-100.00, e_p=-99.98, channel_key="beta_sciss", x_p=COORDS_PROPOXY_DISSOC),
                )
            ],
            key_ethyl: [
                (
                    TS_ETHYL_DISSOC,
                    _make_vr(e_ts=-59.95, e_r=-60.00, e_p=-59.96, channel_key="h_loss", x_p=COORDS_ETHYL_DISSOC),
                )
            ],
        },
        oracle=oracle,
    )
    crn = explorer.explore(Z_C3H7O, COORDS_PROPOXY, charge=0.0, uhf=1, root_name="propoxy")
    step1 = next(s for s in crn.steps.values() if s.source_key == key_r0)
    assert step1.is_dissociation is True
    assert step1.spin_assignment_status == "exact_parity"
    assert step1.fragment_formulas == ["C2H5", "CH2O"]
    assert step1.fragment_charges == [0.0, 0.0]
    assert step1.fragment_uhfs == [1, 0]
    assert step1.cofragment_energy_offset_eh == pytest.approx(-39.97, abs=1.0e-9)

    # Composite product node is NOT expanded when split into exact-parity fragments
    assert crn.species[step1.target_key].expanded is False
    # Ethyl radical (7 atoms >= 5, uhf=1) IS registered and expanded with exact offset
    ethyl_node = crn.species[key_ethyl]
    assert ethyl_node.is_fragment is True
    assert ethyl_node.parent_step_id == step1.step_id
    assert ethyl_node.n_atoms == 7
    assert ethyl_node.species_stoichiometry_key == ("C2H5", 0, 1)
    assert ethyl_node.cofragment_energy_offset_eh == pytest.approx(-39.97, abs=1.0e-9)
    assert ethyl_node.expanded is True

    # Formaldehyde co-fragment (uhf=0) is registered but NOT expanded
    ch2o_node = crn.species[key_ch2o]
    assert ch2o_node.is_fragment is True
    assert ch2o_node.uhf == 0
    assert ch2o_node.species_stoichiometry_key == ("CH2O", 0, 0)
    assert ch2o_node.expanded is False

    # Downstream H• fragment (1 atom < min_fragment_atoms=5) is NOT expanded
    assert key_h in crn.species
    assert crn.species[key_h].expanded is False

    # 2-step cascade route must use exact co-fragment offset: E(TS2) + E(CH2O) - E(R0) = +0.08 Eh
    two_step = [r for r in crn.multistep_routes if r["n_steps"] == 2]
    assert len(two_step) == 1
    assert two_step[0]["contains_dissociation"] is True
    assert two_step[0]["cofragment_keys"] == [key_ch2o]
    assert two_step[0]["peak_barrier_rel_r0_kcal"] == pytest.approx(0.08 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)
    # Net: E(C2H4+H supermol = -60.00) + E(CH2O = -39.97) - E(R0 = -100.00) = +0.03 Eh
    assert two_step[0]["net_reaction_energy_kcal"] == pytest.approx(0.03 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)


def test_dissociation_ambiguous_spin_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    comps_2 = [[0, 1, 4, 5, 6, 7, 8], [2, 3, 9, 10]]
    assert assign_fragment_charges_and_spins(Z_C3H7O, comps_2, parent_charge=1.0, parent_uhf=1) == ("ambiguous", [], [])
    assert assign_fragment_charges_and_spins(Z_C3H7O, comps_2, parent_charge=0.0, parent_uhf=2) == ("ambiguous", [], [])
    # 0 odd fragments (C2H4 + CH2O)
    z_even = np.array([6, 6, 1, 1, 1, 1, 6, 8, 1, 1], dtype=np.int32)
    assert assign_fragment_charges_and_spins(
        z_even, [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9]], parent_charge=0.0, parent_uhf=1
    ) == ("ambiguous", [], [])
    # 3 odd fragments (H + H + H)
    z_3h = np.array([1, 1, 1], dtype=np.int32)
    assert assign_fragment_charges_and_spins(z_3h, [[0], [1], [2]], parent_charge=0.0, parent_uhf=1) == (
        "ambiguous",
        [],
        [],
    )

    # End-to-end charged doublet (q=+1, uhf=1) keeps composite unsplit and expands it
    key_r0 = _graph_key(Z_C3H7O, COORDS_PROPOXY, charge=1.0, uhf=1)
    oracle = ZeroForceMockOracle(lambda _m: -100.0)
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=2,
        max_species_to_expand=3,
        samples_per_species=1,
        gad_steps=1,
        n_workers=1,
        expand_radical_fragments=True,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)
    _install_scripted_gad(
        monkeypatch,
        explorer,
        {
            key_r0: [
                (
                    TS_PROPOXY_DISSOC,
                    _make_vr(e_ts=-99.96, e_r=-100.0, e_p=-100.0, channel_key="ambig_dis", x_p=COORDS_PROPOXY_DISSOC),
                )
            ]
        },
        oracle=oracle,
    )
    crn = explorer.explore(Z_C3H7O, COORDS_PROPOXY, charge=1.0, uhf=1, root_name="cation")
    st = next(iter(crn.steps.values()))
    assert st.is_dissociation is True
    assert st.spin_assignment_status == "ambiguous"
    assert st.fragment_charges == []
    assert st.fragment_uhfs == []
    assert all(not sp.is_fragment for sp in crn.species.values())
    assert crn.species[st.target_key].expanded is True


# ---------------------------------------------------------------------------
# (e) General k-step (3-step and 4-step) cycle-free route extraction
# ---------------------------------------------------------------------------
def test_k_step_cycle_free_routes() -> None:
    species = {
        "A": _dummy_species("A", 0.00, generation=0),
        "B": _dummy_species("B", -0.01, generation=1),
        "C": _dummy_species("C", -0.02, generation=2),
        "D": _dummy_species("D", -0.03, generation=3),
        "E": _dummy_species("E", -0.04, generation=4),
    }
    steps = {
        "s_ab": _dummy_step("s_ab", "A", "B", 0.00, 0.020, -0.01, gen=1),
        "s_bc": _dummy_step("s_bc", "B", "C", -0.01, 0.010, -0.02, gen=2),
        "s_cd": _dummy_step("s_cd", "C", "D", -0.02, 0.030, -0.03, gen=3),
        "s_de": _dummy_step("s_de", "D", "E", -0.03, 0.025, -0.04, gen=4),
        # Low-barrier back-edges that must never create cyclic routes
        "s_ba": _dummy_step("s_ba", "B", "A", -0.01, 0.005, 0.00, gen=2),
        "s_ca": _dummy_step("s_ca", "C", "A", -0.02, 0.005, 0.00, gen=3),
        "s_db": _dummy_step("s_db", "D", "B", -0.03, 0.005, -0.01, gen=4),
        "s_ea": _dummy_step("s_ea", "E", "A", -0.04, 0.005, 0.00, gen=5),
    }
    routes = _extract_multistep_routes("A", species, steps, max_route_steps=5, max_routes=50)
    assert len(routes) == 4  # A->B, A->B->C, A->B->C->D, A->B->C->D->E
    for r in routes:
        assert len(r["species_keys"]) == len(set(r["species_keys"]))
    assert [(r["peak_barrier_rel_r0_kcal"], r["n_steps"]) for r in routes] == sorted(
        (r["peak_barrier_rel_r0_kcal"], r["n_steps"]) for r in routes
    )
    by_len = {r["n_steps"]: r for r in routes}
    assert "ts2_rel_root_kcal" in by_len[2]
    assert by_len[2]["max_barrier_kcal"] == pytest.approx(by_len[2]["peak_barrier_rel_r0_kcal"])
    assert by_len[3]["species_keys"] == ["A", "B", "C", "D"]
    assert by_len[3]["peak_barrier_rel_r0_kcal"] == pytest.approx(0.030 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)
    assert by_len[4]["species_keys"] == ["A", "B", "C", "D", "E"]
    assert by_len[4]["peak_barrier_rel_r0_kcal"] == pytest.approx(0.030 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)
    assert by_len[4]["net_reaction_energy_kcal"] == pytest.approx(-0.040 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)

    capped_steps = _extract_multistep_routes("A", species, steps, max_route_steps=3, max_routes=50)
    assert max(r["n_steps"] for r in capped_steps) == 3
    capped_n = _extract_multistep_routes("A", species, steps, max_route_steps=5, max_routes=2)
    assert len(capped_n) == 2


# ---------------------------------------------------------------------------
# (f) Strict per-candidate budget cap enforcement (no overshoot)
# ---------------------------------------------------------------------------
def test_strict_budget_cap_no_overshoot(monkeypatch: pytest.MonkeyPatch) -> None:
    oracle = ZeroForceMockOracle(lambda _m: -100.0)
    # sp=1 + hess=2*7=14 + irc=0 -> reserve = 15 calls/candidate
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=1,
        max_species_to_expand=1,
        samples_per_species=20,
        gad_steps=0,
        n_lanczos=7,
        check_irc=False,
        max_oracle_calls=50,
        n_workers=1,
        strict_hard_budget=True,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)

    def _fake_verify(
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
    ) -> VerificationResult:
        _ = (mol_ts, mol_r, b_r, b_pred, e_r_eh, seed_mode_mw)
        oracle.total_calls += 15
        return VerificationResult(
            status="non_index1",
            converged=True,
            energy_eh=-99.9,
            barrier_fwd_kcal=60.0,
            barrier_rev_kcal=float("nan"),
            grad_rms_eh_bohr=0.05,
            grad_max_eh_bohr=0.10,
            min_dist_ang=0.95,
            nu1_cm1=100.0,
            nu2_cm1=200.0,
            n_imag=0,
            is_index1_saddle=False,
            v1_cart_unit=None,
            irc_label="not_run",
            irc_connected=False,
            irc_score=0.0,
            channel_key=None,
            channel_display=None,
            x_p_irc_ang=None,
            b_p_irc=None,
            spin_contamination=0.0,
            reward=-0.1,
            n_oracle_evals=15,
        )

    monkeypatch.setattr(explorer.verifier, "verify_single_ended", _fake_verify)
    crn = explorer.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    # 1 (root relax) + 3 * 15 = 46 <= 50; remaining 17 candidates skipped as budget_exhausted
    assert crn.total_oracle_calls == 46
    assert oracle.total_calls == 46
    assert crn.budget_exhausted is True
    assert crn.status_counts["budget_exhausted"] == 17
    assert crn.status_counts["non_index1"] == 3

    # End-to-end check on real HarmonicSaddleMockOracle & real MatrixFreeSaddleVerifier
    rec = make_synthetic_dataset(1, seed=0)[0]
    assert rec.ts_coords_ang is not None and rec.p_coords_ang is not None
    harm = HarmonicSaddleMockOracle(rec.r_coords_ang, rec.ts_coords_ang, rec.p_coords_ang)
    exp_real = OpenCRNExplorer(
        None,
        harm,
        cfg=CRNConfig(
            proposal_mode="classical_se_gad",
            max_generations=1,
            max_species_to_expand=1,
            samples_per_species=12,
            gad_steps=6,
            n_lanczos=4,
            irc_steps=10,
            max_oracle_calls=80,
            n_workers=1,
            strict_hard_budget=True,
        ),
    )
    crn_real = exp_real.explore(rec.atomic_numbers, rec.r_coords_ang, charge=0.0, uhf=0, root_name="R0")
    assert crn_real.total_oracle_calls <= 80
    assert harm.total_calls <= 80


# ---------------------------------------------------------------------------
# (g) Eyring branching log-sum-exp numerical stability
# ---------------------------------------------------------------------------
def test_eyring_branching_numerical_stability() -> None:
    species = {"R": _dummy_species("R", 0.0)}
    steps = {
        "s1": _dummy_step("s1", "R", "P1", 0.0, 80.0 / HARTREE_TO_KCAL_MOL, 0.0),
        "s2": _dummy_step("s2", "R", "P2", 0.0, 80.0 / HARTREE_TO_KCAL_MOL, 0.0),
    }
    crn = CRNResult("R", species, steps, [], {}, 0, 0.0)
    res = compute_eyring_branching(crn, temperatures_k=(298.15, 600.0, 1000.0))
    assert res["rate_model"] == EYRING_RATE_MODEL
    assert res["is_rrkm"] is False
    for t_lbl in ("298.15", "600.00", "1000.00"):
        rs = res["root_summary"][t_lbl]
        assert rs["s1"] == pytest.approx(0.5, abs=1.0e-12)
        assert rs["s2"] == pytest.approx(0.5, abs=1.0e-12)

    # Severe float64 underflow regime (exp(-600 / RT) == 0.0 at 298.15 K)
    res_under = compute_eyring_branching(
        {
            "root_species_key": "R",
            "steps": [
                {"step_id": "u1", "source_key": "R", "target_key": "P1", "barrier_fwd_kcal": 600.0},
                {"step_id": "u2", "source_key": "R", "target_key": "P2", "barrier_fwd_kcal": 600.0},
            ],
        },
        temperatures_k=(298.15,),
    )
    ch_u = {c["step_id"]: c for c in res_under["by_temperature_k"]["298.15"]["root_branching"]}
    assert ch_u["u1"]["rate_s1"] == 0.0
    assert math.isfinite(ch_u["u1"]["log10_rate_s1"])
    assert ch_u["u1"]["branching_fraction"] == pytest.approx(0.5, abs=1.0e-12)
    assert ch_u["u2"]["branching_fraction"] == pytest.approx(0.5, abs=1.0e-12)

    # Exact 3:1 Boltzmann ratio and barrierless (E_a < 0) clamping
    delta = R_KCAL_MOL_K * 298.15 * math.log(3.0)
    res_ratio = compute_eyring_branching(
        {
            "root_species_key": "R",
            "steps": [
                {"step_id": "r1", "source_key": "R", "target_key": "P1", "barrier_fwd_kcal": 80.0},
                {"step_id": "r2", "source_key": "R", "target_key": "P2", "barrier_fwd_kcal": 80.0 + delta},
                {"step_id": "neg", "source_key": "X", "target_key": "Y", "barrier_fwd_kcal": -3.5},
            ],
        },
        temperatures_k=(298.15,),
    )
    assert res_ratio["root_summary"]["298.15"]["r1"] == pytest.approx(0.75, abs=1.0e-12)
    assert res_ratio["root_summary"]["298.15"]["r2"] == pytest.approx(0.25, abs=1.0e-12)
    neg_ch = res_ratio["by_temperature_k"]["298.15"]["by_source"]["X"]["channels"][0]
    assert neg_ch["effective_barrier_kcal"] == 0.0
    assert neg_ch["rate_s1"] == pytest.approx(KB_OVER_H_S_PER_K * 298.15, rel=1.0e-12)


# ---------------------------------------------------------------------------
# (h) Exportable intermediate pool single-ended stripping & NPZ round-trip
# ---------------------------------------------------------------------------
def test_export_intermediates_records_stripped(tmp_path: Path) -> None:
    def _node(z: np.ndarray, coords: np.ndarray, q: float, u: int, gen: int, is_frag: bool) -> SpeciesNode:
        adj = covalent_adjacency(z, coords, scale=1.25)
        k, d = canonical_graph_key(z, adj, charge=q, uhf=u)
        b, b_src = compute_kekule_be_matrix(z, coords_ang=coords, adj=adj, charge=q, uhf=u)
        return SpeciesNode(
            species_key=k,
            display_label=d,
            atomic_numbers=z.copy(),
            coords_ang=coords.copy(),
            b_mat=b,
            charge=q,
            uhf=u,
            energy_eh=-100.0,
            generation=gen,
            min_path_barrier_kcal=10.0 * gen,
            is_fragment=is_frag,
            parent_step_id="step_0" if is_frag else None,
            b_mat_source=b_src,
        )

    n_a = _node(Z_C2H5O, COORDS_A, 0.0, 1, 0, False)
    n_b = _node(Z_C2H5O, COORDS_B, 0.0, 1, 1, False)
    n_ethyl = _node(Z_C3H7O[[0, 1, 4, 5, 6, 7, 8]], COORDS_PROPOXY[[0, 1, 4, 5, 6, 7, 8]], 0.0, 1, 1, True)
    n_ch2o = _node(Z_C3H7O[[2, 3, 9, 10]], COORDS_PROPOXY[[2, 3, 9, 10]], 0.0, 0, 1, True)
    n_comp = _node(Z_C3H7O, COORDS_PROPOXY_DISSOC, 0.0, 1, 1, False)

    crn = CRNResult(
        root_species_key=n_a.species_key,
        species={n.species_key: n for n in (n_a, n_b, n_ethyl, n_ch2o, n_comp)},
        steps={},
        multistep_routes=[],
        status_counts={},
        total_oracle_calls=0,
        wall_sec=0.0,
    )
    recs = export_intermediates_records(crn, include_root=False, only_radicals=True)
    assert {r.reactant_graph_key for r in recs} == {n_b.species_key, n_ethyl.species_key}
    for r in recs:
        assert r.p_coords_ang is None
        assert r.ts_coords_ang is None
        assert r.b_p is None
        assert r.mid_coords_ang is None
        assert r.ref_barrier_fwd_kcal is None
        assert r.ref_barrier_rev_kcal is None
        assert r.p_elec_cond is None
        assert r.p_energy_eh is None
        assert r.uhf == 1

    out_npz = tmp_path / "intermediates.npz"
    save_records_npz(recs, out_npz, single_ended_only=True, require_unimolecular=True)
    loaded = load_records_npz(out_npz, require_single_ended=True)
    assert len(loaded) == 2

    all_recs = export_intermediates_records(crn, include_root=True, only_radicals=False)
    assert {r.reactant_graph_key for r in all_recs} == {
        n_a.species_key,
        n_b.species_key,
        n_ethyl.species_key,
        n_ch2o.species_key,
    }


# ---------------------------------------------------------------------------
# Priority queue decrease-key + verifier kwargs pass-through + torch-free check
# ---------------------------------------------------------------------------
def test_priority_queue_decrease_key_and_verifier_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    key_a = _graph_key(Z_C2H5O, COORDS_A, charge=0.0, uhf=1)
    key_b = _graph_key(Z_C2H5O, COORDS_B, charge=0.0, uhf=1)
    key_c = _graph_key(Z_C2H5O, COORDS_C, charge=0.0, uhf=1)
    assert len({key_a, key_b, key_c}) == 3

    oracle = ZeroForceMockOracle(lambda _m: -100.0)
    cfg = CRNConfig(
        proposal_mode="classical_se_gad",
        max_generations=3,
        max_species_to_expand=3,
        samples_per_species=2,
        gad_steps=1,
        n_workers=1,
        n_lanczos=12,
        irc_lbfgs_finish_steps=16,
        prefer_negative_curvature=True,
    )
    explorer = OpenCRNExplorer(None, oracle, cfg=cfg)
    assert explorer.verifier.n_lanczos == 12
    assert explorer.verifier.irc_lbfgs_finish_steps == 16
    assert explorer.verifier.prefer_negative_curvature is True

    expand_order: list[str] = []

    def _recording_gad(
        mol_ts: MoleculeInput,
        mol_r: MoleculeInput,
        *,
        b_r: np.ndarray | None = None,
        b_pred: np.ndarray | None = None,
        gad_steps: int = 16,
        e_r_eh: float | None = None,
        seed_mode_mw: np.ndarray | None = None,
        gad_finish_prfo_steps: int | None = None,
    ) -> tuple[MoleculeInput, VerificationResult]:
        _ = (b_r, b_pred, gad_steps, e_r_eh, seed_mode_mw, gad_finish_prfo_steps)
        sk = _graph_key(mol_r.atomic_numbers, mol_r.coords_ang, charge=mol_r.charge, uhf=mol_r.uhf)
        if not expand_order or expand_order[-1] != sk:
            expand_order.append(sk)
        if sk == key_a:
            if len([k for k in expand_order if k == key_a]) == 1 and not hasattr(_recording_gad, "a_cnt"):
                setattr(_recording_gad, "a_cnt", 1)
                # Higher-barrier path to B (0.04 Eh)
                return mol_ts, _make_vr(e_ts=-99.96, e_r=-100.0, e_p=-100.0, channel_key="a_to_b", x_p=COORDS_B)
            # Lower-barrier path to C (0.01 Eh)
            return mol_ts, _make_vr(e_ts=-99.99, e_r=-100.0, e_p=-100.0, channel_key="a_to_c", x_p=COORDS_C)
        if sk == key_c:
            # Lower-barrier 2-step route C -> B (0.015 Eh rel R0) triggers decrease-key on B!
            return mol_ts, _make_vr(e_ts=-99.985, e_r=-100.0, e_p=-100.0, channel_key="c_to_b", x_p=COORDS_B)
        return mol_ts, VerificationResult(
            status="non_index1",
            converged=True,
            energy_eh=-99.9,
            barrier_fwd_kcal=60.0,
            barrier_rev_kcal=float("nan"),
            grad_rms_eh_bohr=0.05,
            grad_max_eh_bohr=0.10,
            min_dist_ang=0.95,
            nu1_cm1=100.0,
            nu2_cm1=200.0,
            n_imag=0,
            is_index1_saddle=False,
            v1_cart_unit=None,
            irc_label="not_run",
            irc_connected=False,
            irc_score=0.0,
            channel_key=None,
            channel_display=None,
            x_p_irc_ang=None,
            b_p_irc=None,
            spin_contamination=0.0,
            reward=-0.1,
            n_oracle_evals=1,
        )

    monkeypatch.setattr(explorer.verifier, "search_and_verify_single_ended", _recording_gad)
    crn = explorer.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    assert expand_order == [key_a, key_c, key_b]
    assert crn.species[key_b].min_path_barrier_kcal == pytest.approx(0.015 * HARTREE_TO_KCAL_MOL, abs=1.0e-4)


def test_explorer_and_certify_script_have_no_top_level_torch() -> None:
    for rel in ("src/rxnrlvr/crn/explorer.py", "scripts/v4_2_certify_crn_dft.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), rel
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "torch" and not node.module.startswith("torch."), rel
                assert not node.module.startswith("rxnrlvr.models"), rel
                assert node.module != "rxnrlvr.rlvr.trainer", rel

    # Also verify v4_2_certify_crn_dft.py is directly importable without torch
    script = REPO_ROOT / "scripts" / "v4_2_certify_crn_dft.py"
    spec = importlib.util.spec_from_file_location("v4_2_certify_crn_dft", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "build_arg_parser")


# ---------------------------------------------------------------------------
# Torch-gated test: sample_ode_with_mode / fallback / zero_spin_cond
# ---------------------------------------------------------------------------
def test_model_mode_sampling_and_zero_spin_cond(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from rxnrlvr.models.flow import ConservedSaddleConfig, ConservedSaddleFlow

    torch.manual_seed(0)
    model_mode = ConservedSaddleFlow(
        ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=4, edge_dim=8, n_layers=1, predict_mode=True)
    )
    orig_with_mode = model_mode.sample_ode_with_mode
    calls_with_mode: list[tuple[float, float, float, float]] = []
    calls_plain: list[int] = []

    def _spy_with_mode(batch: Any, **kwargs: Any) -> Any:
        calls_with_mode.append(
            (
                float(batch.charge.abs().max().item()),
                float(batch.uhf.abs().max().item()),
                float(batch.r_elec[..., 1].abs().max().item()),
                float(batch.r_elec[..., 3].abs().max().item()),
            )
        )
        return orig_with_mode(batch, **kwargs)

    monkeypatch.setattr(model_mode, "sample_ode_with_mode", _spy_with_mode)
    monkeypatch.setattr(model_mode, "sample_ode", lambda *a, **kw: calls_plain.append(1))

    oracle = ZeroForceMockOracle(lambda _m: -100.0)
    explorer = OpenCRNExplorer(
        model_mode,
        oracle,
        cfg=CRNConfig(
            max_generations=1,
            max_species_to_expand=1,
            samples_per_species=2,
            ode_steps=2,
            gad_top_k=1,
            gad_steps=1,
            n_workers=1,
            zero_spin_cond=True,
        ),
        device="cpu",
    )
    seen_gad_seeds: list[np.ndarray | None] = []
    key_a = _graph_key(Z_C2H5O, COORDS_A, charge=0.0, uhf=1)

    def _fake_verify(mol_ts: MoleculeInput, mol_r: MoleculeInput, **kwargs: Any) -> VerificationResult:
        _ = (mol_ts, mol_r, kwargs)
        return _make_vr(e_ts=-99.96, e_r=-100.0, e_p=-99.99, channel_key="ch", x_p=COORDS_B)

    def _fake_gad(mol_ts: MoleculeInput, mol_r: MoleculeInput, **kwargs: Any) -> tuple[MoleculeInput, VerificationResult]:
        seen_gad_seeds.append(kwargs.get("seed_mode_mw"))
        assert float(mol_r.charge) == 0.0 and int(mol_r.uhf) == 1
        return mol_ts, _make_vr(e_ts=-99.96, e_r=-100.0, e_p=-99.99, channel_key="ch", x_p=COORDS_B)

    monkeypatch.setattr(explorer.verifier, "verify_single_ended", _fake_verify)
    monkeypatch.setattr(explorer.verifier, "search_and_verify_single_ended", _fake_gad)

    crn = explorer.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    assert len(calls_with_mode) == 1
    assert calls_plain == []
    # Model input had charge/uhf/s_r/q_glob strictly zeroed
    assert calls_with_mode[0] == (0.0, 0.0, 0.0, 0.0)
    # Oracle and registered species retained exact uhf=1
    assert all(u == 1 for (_n, _q, u) in oracle.seen_states)
    assert crn.species[key_a].uhf == 1
    # [v-] seed was forwarded to GAD
    assert len(seen_gad_seeds) == 1 and seen_gad_seeds[0] is not None
    assert seen_gad_seeds[0].shape == (len(Z_C2H5O), 3)

    # predict_mode=False must call sample_ode (not treat bound method .predict_mode as True!)
    model_nomode = ConservedSaddleFlow(
        ConservedSaddleConfig(mode="single_ended", hidden_dim=16, vec_dim=4, edge_dim=8, n_layers=1, predict_mode=False)
    )
    nomode_plain = 0
    nomode_with = 0

    def _spy_nomode_plain(batch: Any, **kwargs: Any) -> Any:
        nonlocal nomode_plain
        _ = kwargs
        nomode_plain += 1
        return batch.r_pos.clone(), batch.b_r.clone()

    def _spy_nomode_with(*args: Any, **kwargs: Any) -> Any:
        nonlocal nomode_with
        _ = (args, kwargs)
        nomode_with += 1
        raise AssertionError("sample_ode_with_mode must not be called when predict_mode=False")

    monkeypatch.setattr(model_nomode, "sample_ode", _spy_nomode_plain)
    monkeypatch.setattr(model_nomode, "sample_ode_with_mode", _spy_nomode_with)

    exp2 = OpenCRNExplorer(
        model_nomode,
        ZeroForceMockOracle(lambda _m: -100.0),
        cfg=CRNConfig(max_generations=1, max_species_to_expand=1, samples_per_species=1, gad_top_k=0, n_workers=1),
        device="cpu",
    )
    monkeypatch.setattr(exp2.verifier, "verify_single_ended", _fake_verify)
    exp2.explore(Z_C2H5O, COORDS_A, charge=0.0, uhf=1, root_name="A")
    assert nomode_plain == 1 and nomode_with == 0
