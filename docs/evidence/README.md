# Evidence & Manifest Index

Compact, immutable JSON evidence reports archived from `n2` runs live in `docs/evidence/`, and frozen dataset split / zero-overlap audit manifests live in `manifests/`.

- **Naming convention**: `v<major>_<minor>_<topic>.json` (v2 files retain their original `_YYYYMMDD` date suffix).
- **Script archival**: Superseded v2/v3 runners are archived under `scripts/archive/v2/` (17 scripts) and `scripts/archive/v3/` (8 scripts, including historical `rxnrlvr_review.py`); active `v4_*` runners, `scripts/v3_2_blind_dft_audit.py`, and `scripts/review_v4_results.py` remain in `scripts/`.
- **Active sprint status**: Tracked on GitHub Issues/Milestones rather than duplicated in docs.

---

## Frozen Dataset Manifests (`manifests/`)

| Manifest | Milestone | Frozen Path on `n2` | Key Splits & Counts |
|---|---|---|---|
| `v4_radical_splits_v1.json` | v4 | `/data/lhshen/rxnrlvr/frozen_v4/` | Kekulé-upgraded BE splits: `v4_radical_rl_pool` (`512` rec / `34` formulas), `v4_radical_blind_test` (`35` rec / `25` formulas), plus Kekulé-upgraded `dev_hypothesis_radicals` (`dev15`, `15` rec / `13` formulas), `v3_radical_rl_pool` (`47`), `v3_radical_blind_test` (`32`), `v3_bh9_04_external_ood` (`10`); World A (`t1x_elec_*`, `8,520` rec at `/data/lhshen/rxnrlvr/frozen/`); `CYCLO70` (`54`) strictly quarantined (`0` admitted) |
| `v3_radical_splits_v1.json` | v3 | `/data/lhshen/rxnrlvr/frozen_v3/` | `v3_radical_rl_pool` (`47` rec / `34` formulas), `v3_radical_blind_test` (`32` rec / `23` formulas), `dev_hypothesis_radicals` (`15` rec / `13` formulas), `quarantined_cyclo70_bimolecular` (`54`, quarantined) |
| `v3_bh9_04_external_ood_manifest.json` | v3 | `/data/lhshen/rxnrlvr/frozen_v3_bh904_ood/` | 3 splits: `v3_radical_blind_test` (`10` rec / `10` formulas — external OOD `BH9_04` HAT blind slice, re-keyed `v3_bh9_04_external_ood` in v4), `v3_radical_rl_pool` (`79` rec / `57` formulas), `dev_hypothesis_radicals` (`15` rec / `13` formulas) |
| `ood_splits_v1.json` | v2 | `/data/lhshen/xtbflow-v2/frozen/` | Legacy v2 `BH9` (`58` RL / `62` blind) & `CYCLO70` (`24` RL / `31` blind) |

---

## Archived Evidence JSONs (`docs/evidence/`)

### v4 (`v4.0`–`v4.2`: Kekulé BE, Expanded Pool, `geometric_tric`, DiffusionNFT, CRN)

| File | Scope |
|---|---|
| `v4_0_be_ablation_and_gad_sweep.json` | v4.0 Kekulé BE ablation (`A_binary` / `A_kekule` / `A_kekule_zs`) and GFN2-xTB GAD horizon / endpoint-relaxation sweep on `dev15` |
| `v4_1_seven_arm_online.json` | v4.1 7-arm online RLVR matrix (`A_kekule_zs`, `Classical_SE_GAD`, `B_v4`, `D1_v4`, `G_NFT`, `H_NFT_D1`, `H_NFT_D1_spin`) on 512-radical pool (~239k E/F/arm, 0 DFT) & paired stats |
| `v4_2_crn_dft_and_optts_replay.json` | v4.0d `geometric_tric` vs `prfo_v4` OptTS solver replay, v4.2b 5-arm CRN discovery, and v4.2c CRN DFT certification |
| `v4_2_decoded_v4blind_gpu4pyscf.json` | v4.2 SHA-256-locked decoded `v4_blind` GPU4PySCF (`ωB97X/def2-SVP`, analytic Hessian) verdicts (40/64 UUIDs, `39/40` OptTS converged, `19/40` strict pass) & paired comparisons |
| `v4_review_fde4b50.json` | Post-hoc independent audit of `fde4b50` (PR `#16`, reproduced by `scripts/review_v4_results.py`): 7-arm overlap, `v4_blind` audit-coverage gaps, `BH9_01_25TS` channel-merging check, and CRN root-reachability / reference-state Eyring sensitivity |

### v3 (`v3.0`–`v3.2`: Self-Improving Physical Search & Dual-Engine DFT Audit)

Superseded v3 scripts are archived in `scripts/archive/v3/` (`scripts/v3_2_blind_dft_audit.py` remains active in `scripts/`).

| File | Issue / Gate | Scope |
|---|---|---|
| `v3_0_tblite_s2_check.json` | `#10` (V3-G0) | `tblite 0.7.0` real `<S²>` verification (`H2O`, `OH•`, `CH3•`) |
| `v3_0_cost_pilot_gpu4pyscf.json` | `#10` (V3-G0) | Track A (`GPU4PySCF`, `ωB97X/def2-SVP`) qualification & cost pilot |
| `v3_0_cost_pilot_generativeqc.json` | `#10` (V3-G0) | Track B (`GenerativeQC`, `PBE0-D3(BJ)/def2-SVP`) qualification & cost pilot |
| `v3_0_cross_engine_concordance.json` | `#10` (V3-G0) | Pilot cross-engine concordance between Track A and Track B |
| `v3_0_gate_g0_ledger.json` | `#10` (V3-G0) | Gate V3-G0 master qualification ledger |
| `v3_1_six_arm_matrix_online.json` | `#11` (V3-G1) | 6-arm online training/evaluation matrix & oracle accounting (0 DFT calls) |
| `v3_1_export_summary.json` | `#11` (V3-G1) | Deduplicated blinded DFT queue export summary |
| `v3_2_verdict_gpu4pyscf.json` | `#12` (V3-G2) | Independent Track A decoded blind verdicts (`INCONCLUSIVE`) |
| `v3_2_verdict_generativeqc.json` | `#12` (V3-G2) | Independent Track B decoded blind verdicts (`PIVOT_INIT`) |
| `v3_2_cross_engine_concordance.json` | `#12` (V3-G2) | Dual-lock Track A vs Track B concordance & throughput (`κ = 0.160`) |
| `v3_2_gate_g2_ledger.json` | `#12` (V3-G2) | Gate V3-G2 master ledger & cumulative v3 budget (`#13` suspended) |
| `v3_2_review_8e33a8b.json` | PR `#15` (`#12` / `#14`) | Post-hoc independent audit of Gate V3-G2 at `8e33a8b` (historical script archived at `scripts/archive/v3/rxnrlvr_review.py`; reproduced `v3_2_review_8e33a8b.json` at commit `8e33a8b` — `graph_keys` and truncated-Lanczos `saddle` bugs are fixed & regression-tested on `HEAD`) |

### v2 (`v2.0`–`v2.4`: Archived Clean-Room Baseline, Closed at `d4b5de4`)

All 17 v2 experiment scripts are archived in `scripts/archive/v2/`.

| File | Gate | Scope |
|---|---|---|
| `v2_0_oracle_and_data_20261214.json` | G0 | Initial oracle FD qualification & dataset audit |
| `v2_0_rxnrlvr_gate_g0_verify.json` | G0 | Clean-room frozen split SHA-256 & zero-overlap verification |
| `v2_1a_invariants_20261214.json` | V2-1A | Core engine & 5 physical/math invariants verification |
| `v2_1b_gate_g1_20261214.json` | G1 | 3-seed SFT pretraining baseline |
| `v2_2_gate_g2_mvp_20261214.json` | G2 | RLVR MVP + black-box hybrid DFT audit |
| `v2_3a_gate_g3_20261214.json` | G3 | 5-arm ablation, TTS & classical SE-GAD evaluation |
| `v2_3b_blackbox_dft_audit_20261215.json` | G3b | Non-circular black-box hybrid DFT audit & 10-step refinement |
| `v2_4_flagship_a_crn_dft_20261217.json` | G4 | Flagship A: OOD open-shell multi-step CRN + DFT certification |
| `v2_4_flagship_b_qct_and_audit_20261217.json` | G4 | Flagship B: VRI discovery, relaxed-endpoint NVE QCT & DFT audit |
| `v2_4_gate_g4_master_ledger_20261217.json` | G4 | Final v2 archival & master resource ledger |
