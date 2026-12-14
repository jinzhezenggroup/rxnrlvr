# rxnrlvr

**Single-Ended Zero-Label Quantum-Verifiable Reinforcement Learning (RLVR), Multi-Channel Physics-Search Self-Play, and Non-Statistical Reaction Dynamics.**

`rxnrlvr` is a clean-room standalone codebase built from scratch to discover out-of-distribution transition states, multi-step reaction networks, and post-transition-state dynamical bifurcations from **reactant-only inputs** (zero target products `P`, zero OOD `TS` labels).

## Package Architecture

- `rxnrlvr.geometry`: Exact CODATA unit conversions, Kabsch alignment, Pyykkö covalent graphs, canonical channel keys `canon(G_P, delta_bonds)`, conserved BE approximations, BE-guided reaction-coordinate seeds, harmonic Laplacian priors, and mass-weighted internal vibrational bases.
- `rxnrlvr.oracles`: Capability-gated `QuantumOracle` adapters (`TbliteGFN2Oracle`, closed-shell-gated `AIMNet2Oracle`, non-circular black-box `PySCFDftOracle`, analytical `HarmonicSaddleMockOracle`, and env-var slots for `SC-Rxn-xTB-CC` / `GQC-Rxn-3c`).
- `rxnrlvr.data`: Explicit-state `ReactionRecord`, strict single-ended zero-leakage firewall, zero-overlap split auditing, `Transition1x` / `BH9` / `CYCLO70` loaders, and NPZ serialization.
- `rxnrlvr.models`: Size-consistent $O(3)$-equivariant electronic-state-conditioned conserved event-geometry flow (`ConservedSaddleFlow`) with exact clean-target ODE–SDE conversion.
- `rxnrlvr.verifier`: Product-free BE-seeded matrix-free Lanczos saddle verifier, short-range GAD search, conformation-invariant covalent-graph single-ended damped IRC (`one_R` / `both_R` / `no_R`), and submodular group channel-diversity reward shaping.
- `rxnrlvr.rlvr`: SFT + EMA pretraining, memory-efficient per-step Flow-GRPO + decoupled async BE-GAD multi-channel self-play trainer, and parent-grouped bootstrap / catalog / BE-validity metrics.
- `rxnrlvr.crn` & `rxnrlvr.qct`: Standalone OOD multi-step reaction network explorer and conservative NVE quasi-classical trajectory (QCT) modules (V2-4).

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```
