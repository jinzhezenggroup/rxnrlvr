"""Self-contained evaluation, conserved-BE decoding, and statistical testing metrics for rxnrlvr."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

from rxnrlvr.geometry import VALENCE_ELECTRONS, batched_kabsch_rmsd

CATALOG_DELTAS: tuple[float, ...] = tuple(round(0.1 * k, 1) for k in range(1, 11))


def bond_change_set(b_r: np.ndarray, b_p: np.ndarray) -> frozenset[tuple[int, int]]:
    changed = np.triu((np.asarray(b_r) > 0) != (np.asarray(b_p) > 0), k=1)
    return frozenset((int(i), int(j)) for i, j in np.argwhere(changed))


def be_to_rdkit_mol(z: np.ndarray, b_int: np.ndarray, *, sanitize: bool = True):
    """Convert an integer symmetric BE matrix to an RDKit Mol with explicit formal charges & radicals."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    order_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    mol = Chem.RWMol()
    n = len(z)
    b = np.asarray(b_int, dtype=np.int64)
    for i in range(n):
        zi = int(z[i])
        atom = Chem.Atom(zi)
        ve = VALENCE_ELECTRONS.get(zi, 4)
        atom.SetFormalCharge(int(ve - int(b[i].sum())))
        atom.SetNumRadicalElectrons(int(b[i, i]) % 2)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i in range(n):
        for j in range(i + 1, n):
            bo = int(b[i, j])
            if bo > 0:
                if bo not in order_map:
                    raise ValueError(f"Unsupported bond order {bo}")
                mol.AddBond(i, j, order_map[bo])
    out = mol.GetMol()
    if sanitize:
        Chem.SanitizeMol(out)
    else:
        out.UpdatePropertyCache(strict=False)
    return out


def decode_be_conserved(
    z: np.ndarray,
    b_pred: np.ndarray,
    *,
    charge: float,
    uhf: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Decode continuous symmetric BE prediction to an integer electron-conserving BE matrix.

    Returns ``(decoded_valid_or_None, fallback_int)``.
    """
    if isinstance(charge, (bool, np.bool_)) or not math.isfinite(float(charge)):
        raise ValueError(f"decode_be_conserved requires finite charge, got {charge!r}")
    if isinstance(uhf, (bool, np.bool_)) or int(uhf) < 0:
        raise ValueError(f"decode_be_conserved requires non-negative integer uhf, got {uhf!r}")
    uhf_i = int(uhf)

    z_arr = np.asarray(z, dtype=np.int32)
    n = len(z_arr)
    b_cont = np.asarray(b_pred[:n, :n], dtype=np.float64)
    if b_cont.shape != (n, n) or not bool(np.all(np.isfinite(b_cont))):
        return None, np.zeros((n, n), dtype=np.int64)
    b_cont = 0.5 * (b_cont + b_cont.T)

    off = np.clip(np.rint(b_cont), 0, 3).astype(np.int64)
    np.fill_diagonal(off, 0)
    diag_cont = np.diag(b_cont)
    if uhf_i == 0:
        diag = np.clip(2 * np.rint(diag_cont / 2.0), 0, 8).astype(np.int64)
        step = 2
    else:
        diag = np.clip(np.rint(diag_cont), 0, 8).astype(np.int64)
        step = 1

    fallback = off.copy()
    np.fill_diagonal(fallback, diag)

    target_e = sum(VALENCE_ELECTRONS.get(int(zi), 4) for zi in z_arr) - int(round(float(charge)))
    off_sum = int(off.sum())
    need_diag = target_e - off_sum
    if need_diag < 0:
        return None, fallback

    # Adjust diagonal electrons greedily in steps of 2 (closed-shell) or 1 (open-shell)
    # to satisfy exact valence electron conservation sum(B) == target_e.
    diag_adj = diag.copy()
    max_iters = 4 * n + 4
    it = 0
    while int(diag_adj.sum()) != need_diag and it < max_iters:
        it += 1
        diff = need_diag - int(diag_adj.sum())
        if diff > 0:
            # Prefer atoms whose continuous diagonal exceeds current integer diagonal
            cands = [
                i
                for i in range(n)
                if diag_adj[i] + step <= 8
                and not (int(z_arr[i]) == 1 and 2 * int(off[i].sum()) + int(diag_adj[i]) + step > 2)
            ]
            if not cands:
                break
            best_i = max(cands, key=lambda i: diag_cont[i] - float(diag_adj[i]))
            diag_adj[best_i] += step
        else:
            cands = [i for i in range(n) if diag_adj[i] - step >= 0]
            if not cands:
                break
            best_i = min(cands, key=lambda i: diag_cont[i] - float(diag_adj[i]))
            diag_adj[best_i] -= step

    if int(diag_adj.sum()) != need_diag:
        return None, fallback

    # Open-shell spin-multiplicity enforcement: total odd diagonal entries (unpaired radical
    # electrons) must match parity with uhf and not exceed uhf (prevents e.g. triradical quartet
    # being decoded for a uhf=1 doublet).
    if uhf_i > 0:
        pair_guard = 0
        while int(np.sum(diag_adj % 2)) > uhf_i and pair_guard < n:
            pair_guard += 1
            odd_idxs = [i for i in range(n) if int(diag_adj[i]) % 2 == 1]
            inc_cands = [
                i
                for i in odd_idxs
                if int(diag_adj[i]) + 1 <= 8
                and not (int(z_arr[i]) == 1 and 2 * int(off[i].sum()) + int(diag_adj[i]) + 1 > 2)
            ]
            dec_cands = [i for i in odd_idxs if int(diag_adj[i]) - 1 >= 0]
            best_pair: tuple[float, int, int] | None = None
            for i_up in inc_cands:
                for i_dn in dec_cands:
                    if i_up == i_dn:
                        continue
                    gain = (diag_cont[i_up] - float(diag_adj[i_up])) - (
                        diag_cont[i_dn] - float(diag_adj[i_dn])
                    )
                    if best_pair is None or gain > best_pair[0]:
                        best_pair = (gain, i_up, i_dn)
            if best_pair is None:
                break
            _, i_up, i_dn = best_pair
            diag_adj[i_up] += 1
            diag_adj[i_dn] -= 1

    n_odd = int(np.sum(diag_adj % 2))
    if n_odd > uhf_i or (n_odd % 2) != (uhf_i % 2):
        return None, fallback

    cand = off.copy()
    np.fill_diagonal(cand, diag_adj)
    try:
        be_to_rdkit_mol(z_arr, cand, sanitize=True)
    except Exception:
        return None, fallback
    return cand, cand


def is_valid_product_be(z: np.ndarray, b_r: np.ndarray, b_dec: np.ndarray | None) -> bool:
    if b_dec is None or len(bond_change_set(b_r, b_dec)) == 0:
        return False
    try:
        be_to_rdkit_mol(z, b_dec, sanitize=True)
    except Exception:
        return False
    return True


def reactant_automorphisms(
    z: np.ndarray, b_r: np.ndarray, *, max_matches: int = 10_000
) -> tuple[np.ndarray, bool]:
    """Return all reactant graph automorphisms ``perms[k][q] = pi(q)``."""
    try:
        mol = be_to_rdkit_mol(z, np.rint(b_r).astype(np.int64), sanitize=True)
        matches = mol.GetSubstructMatches(
            mol, uniquify=False, useChirality=False, maxMatches=max_matches
        )
    except Exception:
        matches = ()
    if not matches:
        return np.arange(len(z), dtype=np.int64)[None, :], False
    return np.asarray(matches, dtype=np.int64), len(matches) >= max_matches


def evaluate_catalog_query(
    z: np.ndarray,
    b_r: np.ndarray,
    x_r: np.ndarray,
    b_p_ref: np.ndarray,
    x_ts_ref: np.ndarray,
    cand_b_dec: list[np.ndarray | None],
    cand_x: np.ndarray,
    perms: np.ndarray,
) -> dict[str, Any]:
    """Exact automorphism-aware catalog evaluation for one query reaction and its S samples."""
    ref_pairs = bond_change_set(b_r, b_p_ref)
    ref_idx: dict[frozenset[tuple[int, int]], list[int]] = defaultdict(list)
    for k, pi in enumerate(perms):
        rel = frozenset(tuple(sorted((int(pi[i]), int(pi[j])))) for i, j in ref_pairs)
        ref_idx[rel].append(k)

    d_r = np.linalg.norm(x_r[:, None] - x_r[None], axis=-1)
    valid: list[bool] = []
    best_rmsd: list[float] = []
    consistency: list[float] = []
    events: set[frozenset[tuple[int, int]]] = set()

    geom_only_best = (
        float(min(float(batched_kabsch_rmsd(x[perms], x_ts_ref).min()) for x in cand_x))
        if len(cand_x) > 0
        else float("inf")
    )

    for b_dec, x in zip(cand_b_dec, cand_x, strict=True):
        ok = is_valid_product_be(z, b_r, b_dec)
        valid.append(ok)
        if not ok or b_dec is None:
            continue
        pairs = bond_change_set(b_r, b_dec)
        events.add(pairs)
        d_c = np.linalg.norm(x[:, None] - x[None], axis=-1)
        agree = [
            (d_c[i, j] < d_r[i, j]) if b_dec[i, j] > 0 else (d_c[i, j] > d_r[i, j])
            for i, j in pairs
        ]
        consistency.append(float(np.mean(agree)))
        ks = ref_idx.get(pairs)
        if ks:
            best_rmsd.append(float(batched_kabsch_rmsd(x[perms[ks]], x_ts_ref).min()))

    best = min(best_rmsd) if best_rmsd else float("inf")
    return {
        "valid_frac": float(np.mean(valid)) if valid else 0.0,
        "hit_event": bool(best_rmsd),
        "hit": {str(d): bool(best <= d) for d in CATALOG_DELTAS},
        "best_rmsd": float(best) if best_rmsd else None,
        "geom_only_best_rmsd": float(geom_only_best) if np.isfinite(geom_only_best) else None,
        "geom_only_hit": {str(d): bool(geom_only_best <= d) for d in CATALOG_DELTAS},
        "consistency": float(np.mean(consistency)) if consistency else None,
        "unique_valid_events": len(events),
    }


def parent_group_means(
    values_by_id: dict[str, float], parent_by_id: dict[str, str]
) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for k, val in values_by_id.items():
        groups[parent_by_id[k]].append(float(val))
    return {p: float(np.mean(vs)) for p, vs in groups.items()}


def parent_grouped_bootstrap(
    parent_means: dict[str, float],
    *,
    n_boot: int = 10_000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """10,000-resample percentile 95% CI over parent groups."""
    parents = sorted(parent_means)
    if not parents:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n_parents": 0}
    vals = np.array([parent_means[p] for p in parents], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot = vals[idx].mean(axis=1)
    return {
        "mean": float(vals.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_parents": len(vals),
    }


def paired_parent_bootstrap(
    a_parent: dict[str, float],
    b_parent: dict[str, float],
    *,
    n_boot: int = 10_000,
    seed: int = 20261214,
) -> dict[str, Any]:
    if set(a_parent) != set(b_parent):
        raise ValueError("Paired bootstrap requires identical parent sets")
    parents = sorted(a_parent)
    if not parents:
        return {
            "mean_a": 0.0,
            "mean_b": 0.0,
            "delta": 0.0,
            "ci95": [0.0, 0.0],
            "n_parents": 0,
        }
    va = np.array([a_parent[p] for p in parents], dtype=np.float64)
    vb = np.array([b_parent[p] for p in parents], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(parents), size=(n_boot, len(parents)))
    diffs = (vb[idx] - va[idx]).mean(axis=1)
    return {
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "delta": float((vb - va).mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "n_parents": len(parents),
    }


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def exact_mcnemar_pvalue(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test on paired binary outcomes."""
    if len(a_ok) != len(b_ok):
        raise ValueError("Paired lists must have equal length")
    n01 = sum(1 for a, b in zip(a_ok, b_ok, strict=True) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_ok, b_ok, strict=True) if a and (not b))
    n_disc = n01 + n10
    p_val = 1.0 if n_disc == 0 else float(binomtest(n01, n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"n_total": len(a_ok), "n_a_only": n10, "n_b_only": n01, "p_value": p_val}


def paired_wilcoxon_pvalue(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on continuous per-target metrics."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = b - a
    nz = diff[np.abs(diff) > 1.0e-12]
    if len(nz) == 0:
        return {"n_pairs": len(a), "median_delta": 0.0, "p_value": 1.0}
    res = wilcoxon(nz, alternative="two-sided")
    return {
        "n_pairs": len(a),
        "median_delta": float(np.median(diff)),
        "p_value": float(res.pvalue),
    }


__all__ = [
    "CATALOG_DELTAS",
    "be_to_rdkit_mol",
    "bond_change_set",
    "decode_be_conserved",
    "evaluate_catalog_query",
    "exact_mcnemar_pvalue",
    "is_valid_product_be",
    "paired_parent_bootstrap",
    "paired_wilcoxon_pvalue",
    "parent_group_means",
    "parent_grouped_bootstrap",
    "reactant_automorphisms",
    "wilson_ci",
]
