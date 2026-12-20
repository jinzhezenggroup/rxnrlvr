"""Geometric, vibrational, graph-canonical, and BE-guided seed utilities for rxnrlvr.

Unit conventions:
- Public coordinates default to Ångström unless explicitly suffixed with ``_bohr``.
- Internal mass-weighted vibrational bases operate in atomic units (bohr and electron
  masses) so Hessian eigenvalues convert directly to signed frequencies in cm^-1.
"""
from __future__ import annotations

import hashlib
from collections import deque
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

# Exact CODATA / atomic-unit conversion constants.
BOHR_PER_ANGSTROM: float = 1.8897261246257702
ANGSTROM_PER_BOHR: float = 1.0 / BOHR_PER_ANGSTROM
HARTREE_TO_KCAL_MOL: float = 627.5094740631
HARTREE_TO_EV: float = 27.211386245988
EV_TO_HARTREE: float = 1.0 / HARTREE_TO_EV
EV_TO_KCAL_MOL: float = HARTREE_TO_KCAL_MOL / HARTREE_TO_EV
EH_BOHR_TO_EV_ANG: float = HARTREE_TO_EV * BOHR_PER_ANGSTROM
EV_ANG_TO_EH_BOHR: float = 1.0 / EH_BOHR_TO_EV_ANG
AMU_TO_ELECTRON_MASS: float = 1822.888486209
AU_TO_CM1: float = 219474.6313705

Z_TO_SYMBOL: dict[int, str] = {
    1: "H", 2: "He",
    3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni",
    29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr",
    37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd",
    47: "Ag", 48: "Cd", 49: "In", 50: "Sn", 51: "Sb", 52: "Te", 53: "I", 54: "Xe",
    55: "Cs", 56: "Ba", 57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd",
    65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu",
    72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg",
    81: "Tl", 82: "Pb", 83: "Bi", 84: "Po", 85: "At", 86: "Rn",
}
SYMBOL_TO_Z: dict[str, int] = {sym: z for z, sym in Z_TO_SYMBOL.items()}

# Atomic masses in amu for Z=1..86 (single source of truth; IUPAC standard weights / stable isotopes).
ATOMIC_MASS_AMU: dict[int, float] = {
    1: 1.007825, 2: 4.002602,
    3: 6.94, 4: 9.012183, 5: 10.811, 6: 12.0, 7: 14.003074, 8: 15.994915, 9: 18.998403, 10: 20.1797,
    11: 22.989769, 12: 24.305, 13: 26.981538, 14: 27.976927, 15: 30.973762, 16: 31.972071, 17: 34.968853, 18: 39.948,
    19: 39.0983, 20: 40.078, 21: 44.955908, 22: 47.867, 23: 50.9415, 24: 51.9961, 25: 54.938044, 26: 55.845,
    27: 58.933, 28: 58.693, 29: 63.546, 30: 65.38, 31: 69.723, 32: 72.630, 33: 74.921595, 34: 78.971,
    35: 78.918338, 36: 83.798,
    37: 85.4678, 38: 87.62, 39: 88.90584, 40: 91.224, 41: 92.90637, 42: 95.95, 43: 98.0, 44: 101.07,
    45: 102.9055, 46: 106.42, 47: 107.8682, 48: 112.414, 49: 114.818, 50: 118.710, 51: 121.760, 52: 127.60,
    53: 126.90447, 54: 131.293,
    55: 132.905452, 56: 137.327, 57: 138.90547, 58: 140.116, 59: 140.90766, 60: 144.242, 61: 145.0, 62: 150.36,
    63: 151.964, 64: 157.25, 65: 158.92535, 66: 162.500, 67: 164.93033, 68: 167.259, 69: 168.93422, 70: 173.045,
    71: 174.9668, 72: 178.49, 73: 180.94788, 74: 183.84, 75: 186.207, 76: 190.23, 77: 192.217, 78: 195.084,
    79: 196.966569, 80: 200.592, 81: 204.38, 82: 207.2, 83: 208.98040, 84: 209.0, 85: 210.0, 86: 222.0,
}

# Pyykkö & Atsumi (2009) single-bond covalent radii (Ångström) for Z=1..86.
COVALENT_RADII_ANG: dict[int, float] = {
    1: 0.32, 2: 0.46,
    3: 1.33, 4: 1.02, 5: 0.85, 6: 0.75, 7: 0.71, 8: 0.63, 9: 0.64, 10: 0.67,
    11: 1.55, 12: 1.39, 13: 1.26, 14: 1.16, 15: 1.11, 16: 1.03, 17: 0.99, 18: 0.96,
    19: 1.96, 20: 1.71, 21: 1.48, 22: 1.36, 23: 1.34, 24: 1.22, 25: 1.19, 26: 1.16,
    27: 1.11, 28: 1.10, 29: 1.12, 30: 1.18, 31: 1.24, 32: 1.21, 33: 1.21, 34: 1.16,
    35: 1.14, 36: 1.17,
    37: 2.10, 38: 1.85, 39: 1.63, 40: 1.54, 41: 1.47, 42: 1.38, 43: 1.28, 44: 1.25,
    45: 1.25, 46: 1.20, 47: 1.28, 48: 1.36, 49: 1.42, 50: 1.40, 51: 1.40, 52: 1.36,
    53: 1.33, 54: 1.31,
    55: 2.32, 56: 1.96, 57: 1.80, 58: 1.63, 59: 1.76, 60: 1.74, 61: 1.73, 62: 1.72,
    63: 1.68, 64: 1.69, 65: 1.68, 66: 1.67, 67: 1.66, 68: 1.65, 69: 1.64, 70: 1.70,
    71: 1.62, 72: 1.52, 73: 1.46, 74: 1.37, 75: 1.31, 76: 1.29, 77: 1.22, 78: 1.23,
    79: 1.24, 80: 1.33, 81: 1.44, 82: 1.44, 83: 1.51, 84: 1.45, 85: 1.47, 86: 1.42,
}

# Neutral valence electron counts for Z=1..86 (outside closed noble-gas / d10 / f14 cores;
# preserves exact electron-spin parity VALENCE_ELECTRONS[z] % 2 == z % 2).
VALENCE_ELECTRONS: dict[int, int] = {
    1: 1, 2: 2,
    3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7, 18: 8,
    19: 1, 20: 2, 21: 3, 22: 4, 23: 5, 24: 6, 25: 7, 26: 8,
    27: 9, 28: 10, 29: 11, 30: 12, 31: 3, 32: 4, 33: 5, 34: 6,
    35: 7, 36: 8,
    37: 1, 38: 2, 39: 3, 40: 4, 41: 5, 42: 6, 43: 7, 44: 8,
    45: 9, 46: 10, 47: 11, 48: 12, 49: 3, 50: 4, 51: 5, 52: 6,
    53: 7, 54: 8,
    55: 1, 56: 2, 57: 3, 58: 4, 59: 5, 60: 6, 61: 7, 62: 8,
    63: 9, 64: 10, 65: 11, 66: 12, 67: 13, 68: 14, 69: 15, 70: 16,
    71: 3, 72: 4, 73: 5, 74: 6, 75: 7, 76: 8, 77: 9, 78: 10,
    79: 11, 80: 12, 81: 3, 82: 4, 83: 5, 84: 6, 85: 7, 86: 8,
}


def atomic_masses_au(atomic_numbers: np.ndarray) -> np.ndarray:
    """Return atomic masses in electron masses (atomic units)."""
    return np.array(
        [
            ATOMIC_MASS_AMU.get(int(z), float(z) * 2.0) * AMU_TO_ELECTRON_MASS
            for z in atomic_numbers
        ],
        dtype=np.float64,
    )


def center_coords(coords: np.ndarray) -> np.ndarray:
    """Translate coordinates so the geometric centroid sits at the origin."""
    arr = np.asarray(coords, dtype=np.float64)
    return arr - np.mean(arr, axis=-2, keepdims=True)


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Properly rotate and translate ``mobile`` onto ``target`` (det(R) = +1)."""
    p = np.asarray(mobile, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    p_mean = np.mean(p, axis=0, keepdims=True)
    q_mean = np.mean(q, axis=0, keepdims=True)
    p_c = p - p_mean
    q_c = q - q_mean
    cov = p_c.T @ q_c
    u, _s, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    sign_mat = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    rot = vt.T @ sign_mat @ u.T
    return (p_c @ rot.T) + q_mean


def kabsch_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Minimal proper-rotation Kabsch RMSD between two ``(N, 3)`` geometries."""
    aligned = kabsch_align(coords_a, coords_b)
    diff = aligned - np.asarray(coords_b, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def batched_kabsch_rmsd(mobile: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Vectorized proper-rotation RMSD for ``mobile [K, N, 3]`` against ``ref [N, 3]``."""
    m = np.asarray(mobile, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    m = m - m.mean(axis=1, keepdims=True)
    r = r - r.mean(axis=0, keepdims=True)
    h = np.einsum("kni,nj->kij", m, r)
    u, s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    d = np.where(d == 0.0, 1.0, d)
    trace = s[:, 0] + s[:, 1] + d * s[:, 2]
    msd = ((m * m).sum(axis=(1, 2)) + (r * r).sum() - 2.0 * trace) / float(r.shape[0])
    return np.sqrt(np.clip(msd, 0.0, None))


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    """Symmetric ``(N, N)`` Euclidean distance matrix."""
    c = np.asarray(coords, dtype=np.float64)
    diff = c[:, None, :] - c[None, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))


def min_interatomic_distance(coords_ang: np.ndarray) -> float:
    """Minimum off-diagonal interatomic distance in Ångström."""
    dmat = pairwise_distances(coords_ang)
    n_at = dmat.shape[0]
    if n_at < 2:
        return float("inf")
    np.fill_diagonal(dmat, np.inf)
    return float(np.min(dmat))


def distance_matrix_mae(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Mean absolute error over all upper-triangular interatomic distances."""
    da = pairwise_distances(coords_a)
    db = pairwise_distances(coords_b)
    n_at = da.shape[0]
    if n_at < 2:
        return 0.0
    iu = np.triu_indices(n_at, k=1)
    return float(np.mean(np.abs(da[iu] - db[iu])))


def covalent_adjacency(
    atomic_numbers: np.ndarray,
    coords_ang: np.ndarray,
    *,
    scale: float = 1.25,
) -> np.ndarray:
    """Boolean ``(N, N)`` covalent bond adjacency matrix from Pyykkö radii."""
    z = np.asarray(atomic_numbers, dtype=np.int32)
    radii = np.array([COVALENT_RADII_ANG.get(int(zi), 1.20) for zi in z], dtype=np.float64)
    cutoff = scale * (radii[:, None] + radii[None, :])
    dmat = pairwise_distances(coords_ang)
    adj = (dmat > 1.0e-6) & (dmat <= cutoff)
    np.fill_diagonal(adj, False)
    return adj


def bond_graph_f1(adj_a: np.ndarray, adj_b: np.ndarray) -> float:
    """F1 overlap in ``[0, 1]`` between two symmetric boolean adjacency matrices."""
    n_at = adj_a.shape[0]
    iu = np.triu_indices(n_at, k=1)
    ea = np.asarray(adj_a, dtype=bool)[iu]
    eb = np.asarray(adj_b, dtype=bool)[iu]
    tp = int(np.sum(ea & eb))
    na = int(np.sum(ea))
    nb = int(np.sum(eb))
    if na == 0 and nb == 0:
        return 1.0
    if na + nb == 0:
        return 0.0
    return float(2.0 * tp / (na + nb))


def _wl3_graph_display(z_arr: np.ndarray, a: np.ndarray) -> str:
    """Deterministic pure-NumPy 3-round Weisfeiler-Lehman display string."""
    n = len(z_arr)
    colors = [f"{int(z_arr[i])}:{int(a[i].sum())}" for i in range(n)]
    for _ in range(3):
        next_colors = []
        for i in range(n):
            nbrs = sorted(colors[j] for j in range(n) if a[i, j] > 0)
            h = hashlib.sha256(f"{colors[i]}|{','.join(nbrs)}".encode("utf-8")).hexdigest()[:12]
            next_colors.append(h)
        colors = next_colors
    return "WL3:" + ",".join(sorted(colors))


def _rdkit_graph_display(z_arr: np.ndarray, a: np.ndarray) -> str:
    """Canonical RDKit single-bond SMILES display string."""
    from rdkit import Chem

    mol = Chem.RWMol()
    for zi in z_arr:
        atom = Chem.Atom(int(zi))
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    n = len(z_arr)
    for i in range(n):
        for j in range(i + 1, n):
            if a[i, j] > 0:
                mol.AddBond(i, j, Chem.BondType.SINGLE)
    return str(Chem.MolToSmiles(mol.GetMol(), canonical=True))


def canonical_graph_key(
    z: np.ndarray,
    adj: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
    backend: str = "auto",
) -> tuple[str, str]:
    """Permutation-invariant canonical key and display string for a connectivity graph.

    Parameters
    ----------
    backend:
        ``"auto"`` (default): use RDKit canonical SMILES when available, falling back to WL3.
        ``"wl"``: always use deterministic RDKit-free WL3 hashing.
        ``"rdkit"``: require RDKit canonical SMILES (fail-closed if unavailable).
    """
    mode = str(backend).strip().lower()
    if mode not in ("auto", "wl", "rdkit"):
        raise ValueError(f"Unsupported canonical_graph_key backend {backend!r}; expected 'auto', 'wl', or 'rdkit'.")
    z_arr = np.asarray(z, dtype=np.int32)
    a = (np.asarray(adj) > 0).astype(np.int8)
    np.fill_diagonal(a, 0)

    if mode == "wl":
        display = _wl3_graph_display(z_arr, a)
    elif mode == "rdkit":
        display = _rdkit_graph_display(z_arr, a)
    else:
        try:
            display = _rdkit_graph_display(z_arr, a)
        except Exception:
            display = _wl3_graph_display(z_arr, a)

    raw = f"{display}|q={int(round(charge))}|uhf={int(uhf)}|n={len(z_arr)}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"graph_{digest}", display


def graph_is_same_topology(
    z: np.ndarray,
    adj_a: np.ndarray,
    adj_b: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
) -> bool:
    """Check topology equality up to atom relabeling using canonical graph keys."""
    if np.array_equal(np.asarray(adj_a, dtype=bool), np.asarray(adj_b, dtype=bool)):
        return True
    key_a, _ = canonical_graph_key(z, adj_a, charge=charge, uhf=uhf)
    key_b, _ = canonical_graph_key(z, adj_b, charge=charge, uhf=uhf)
    return key_a == key_b


def _canonical_edge_colored_component_code(
    z_sub: list[int],
    edge_sub: np.ndarray,
    *,
    max_nodes: int = 4096,
) -> str:
    """Exact canonical certificate for one connected component of an edge-colored graph.

    Uses color refinement (edge-typed 1-WL to stabilization) plus twin-aware McKay
    individualization-refinement so two atom-mapped reaction graphs have the same code
    if and only if they are isomorphic (preserving atomic numbers and all edge colors
    ``1=unchanged, 2=broken, 3=formed``). Falls back deterministically to the strictly
    permutation-invariant stabilized WL + shortest-path signature only if ``max_nodes``
    is exceeded on a pathological regular graph.
    """
    m = len(z_sub)
    if m == 0:
        return "[]"
    if m == 1:
        return f"Z{z_sub[0]}|E()"

    nbrs: list[list[tuple[int, int]]] = [
        [(j, int(edge_sub[i, j])) for j in range(m) if edge_sub[i, j] != 0]
        for i in range(m)
    ]

    def _compress(sigs: list[Any]) -> tuple[list[int], int]:
        uniq = sorted(set(sigs))
        rank = {val: idx for idx, val in enumerate(uniq)}
        return [rank[s] for s in sigs], len(uniq)

    def _refine(init_colors: list[int]) -> tuple[list[int], int]:
        colors, n_cls = _compress(init_colors)
        while n_cls < m:
            sigs = [
                (colors[i], tuple(sorted((ec, colors[j]) for j, ec in nbrs[i])))
                for i in range(m)
            ]
            new_colors, new_cls = _compress(sigs)
            if new_cls <= n_cls:
                return new_colors, new_cls
            colors, n_cls = new_colors, new_cls
        return colors, n_cls

    init_sigs = []
    for i in range(m):
        du = sum(1 for _, ec in nbrs[i] if ec == 1)
        db = sum(1 for _, ec in nbrs[i] if ec == 2)
        df = sum(1 for _, ec in nbrs[i] if ec == 3)
        init_sigs.append((z_sub[i], du, db, df))
    base_colors, base_cls = _refine(init_sigs)

    nodes_left = [int(max_nodes)]
    budget_hit = [False]

    def _search(colors: list[int], n_cls: int) -> tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]] | None:
        if budget_hit[0]:
            return None
        cells: list[list[int]] = [[] for _ in range(n_cls)]
        for v, c in enumerate(colors):
            cells[c].append(v)

        if n_cls == m:
            order = [cells[c][0] for c in range(m)]
            z_ord = tuple(z_sub[u] for u in order)
            e_ord = tuple(
                (a_pos, b_pos, int(edge_sub[order[a_pos], order[b_pos]]))
                for a_pos in range(m)
                for b_pos in range(a_pos + 1, m)
                if edge_sub[order[a_pos], order[b_pos]] != 0
            )
            return z_ord, e_ord

        # Canonically select the first smallest non-singleton color cell.
        target_col = min((len(cell), col) for col, cell in enumerate(cells) if len(cell) > 1)[1]
        cell = cells[target_col]
        cell_set = set(cell)

        # Exact structural-twin shortcut (eliminates exponential branching on symmetric H/F groups).
        ext0 = tuple(sorted((j, ec) for j, ec in nbrs[cell[0]] if j not in cell_set))
        int_ec = int(edge_sub[cell[0], cell[1]])
        is_twin_cell = all(
            tuple(sorted((j, ec) for j, ec in nbrs[u] if j not in cell_set)) == ext0
            for u in cell[1:]
        ) and all(
            int(edge_sub[cell[ia], cell[ib]]) == int_ec
            for ia in range(len(cell))
            for ib in range(ia + 1, len(cell))
        )
        branch_verts = [cell[0]] if is_twin_cell else cell

        best: tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]] | None = None
        for u in branch_verts:
            if nodes_left[0] <= 0:
                budget_hit[0] = True
                return None
            nodes_left[0] -= 1
            split_colors = [
                (2 * c if c != target_col else (2 * target_col if v == u else 2 * target_col + 1))
                for v, c in enumerate(colors)
            ]
            ref_colors, ref_cls = _refine(split_colors)
            cand = _search(ref_colors, ref_cls)
            if budget_hit[0] or cand is None:
                return None
            if best is None or cand < best:
                best = cand
        return best

    exact = _search(base_colors, base_cls)
    if exact is not None and not budget_hit[0]:
        z_ord, e_ord = exact
        return f"EXACT:{z_ord}|{e_ord}"

    # Strictly permutation-invariant stabilized WL + active-edge fallback if budget was exceeded.
    wl_nodes = sorted((base_colors[i], z_sub[i]) for i in range(m))
    wl_edges = sorted(
        (
            int(edge_sub[i, j]),
            min(base_colors[i], base_colors[j]),
            max(base_colors[i], base_colors[j]),
        )
        for i in range(m)
        for j in range(i + 1, m)
        if edge_sub[i, j] != 0
    )
    return f"WL:{wl_nodes}|{wl_edges}"


def _canonical_joint_reaction_certificate(
    z_arr: np.ndarray,
    ar: np.ndarray,
    ap: np.ndarray,
) -> str:
    """Canonical isomorphism certificate of the atom-mapped joint reaction graph ``(Z, A_R, A_P)``.

    Two atom-mapped reactions ``(Z, A_R, A_P)`` and ``(Z', A_R', A_P')`` produce the same
    certificate if and only if there is a single global atom permutation mapping
    ``(Z, A_R, A_P)`` to ``(Z', A_R', A_P')`` (which for fixed ``A_R`` is equivalence
    modulo reactant graph automorphism ``Aut(Z, A_R)``).
    """
    n = int(len(z_arr))
    if n == 0:
        return "EMPTY"
    ar_sym = ar | ar.T
    ap_sym = ap | ap.T
    np.fill_diagonal(ar_sym, False)
    np.fill_diagonal(ap_sym, False)

    # Edge color matrix: 0=none, 1=unchanged, 2=broken (R only), 3=formed (P only).
    edge_code = np.zeros((n, n), dtype=np.int8)
    edge_code[ar_sym & ap_sym] = 1
    edge_code[ar_sym & (~ap_sym)] = 2
    edge_code[(~ar_sym) & ap_sym] = 3

    # Decompose by connected components of G_R U G_P for fast independent canonicalization.
    union_adj = edge_code != 0
    visited = [False] * n
    comp_codes: list[str] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(union_adj[u]).tolist():
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        z_sub = [int(z_arr[u]) for u in comp]
        edge_sub = edge_code[np.ix_(comp, comp)]
        comp_codes.append(_canonical_edge_colored_component_code(z_sub, edge_sub))
    comp_codes.sort()
    return ";".join(comp_codes)


def canonical_channel_key(
    z: np.ndarray,
    adj_r: np.ndarray,
    adj_p: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
) -> tuple[str, str]:
    """Canonical channel key hashing atom-mapped ``(G_R, G_P)`` site context modulo ``Aut(G_R)``.

    Two channels with identical product graph ``G_P`` and identical element-pair bond edits
    receive **distinct** keys whenever they break/form non-equivalent reactant sites (e.g.
    terminal ``(1,2)`` vs internal ``(2,2)`` C-C cleavage in n-pentane), while channels
    related by a reactant graph automorphism (e.g. ``(1,2)`` vs ``(4,5)`` in n-pentane) or
    any global atom permutation receive the **exact same** key.
    """
    z_arr = np.asarray(z, dtype=np.int32)
    ar = np.asarray(adj_r, dtype=bool).copy()
    ap = np.asarray(adj_p, dtype=bool).copy()
    ar = ar | ar.T
    ap = ap | ap.T
    np.fill_diagonal(ar, False)
    np.fill_diagonal(ap, False)
    _g_key, g_disp = canonical_graph_key(z_arr, ap, charge=charge, uhf=uhf)

    broken: list[tuple[int, int]] = []
    formed: list[tuple[int, int]] = []
    n = len(z_arr)
    for i in range(n):
        for j in range(i + 1, n):
            if ar[i, j] and not ap[i, j]:
                broken.append((int(min(z_arr[i], z_arr[j])), int(max(z_arr[i], z_arr[j]))))
            elif (not ar[i, j]) and ap[i, j]:
                formed.append((int(min(z_arr[i], z_arr[j])), int(max(z_arr[i], z_arr[j]))))
    broken.sort()
    formed.sort()
    delta_sig = f"B={broken}|F={formed}"
    joint_cert = _canonical_joint_reaction_certificate(z_arr, ar, ap)
    raw = f"joint={joint_cert}|q={int(round(charge))}|uhf={int(uhf)}|n={n}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"chan_{digest}", f"{g_disp} [{delta_sig}]"


_PAULING_ENEG: dict[int, float] = {
    1: 2.20, 3: 0.98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    11: 0.93, 12: 1.31, 13: 1.61, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16,
    33: 2.18, 34: 2.55, 35: 2.96, 53: 2.66,
}

_KEKULE_SCALE_PROBES: tuple[float, ...] = (1.20, 1.30, 1.15, 1.35, 1.10, 1.40)


def valence_electrons(atomic_number: int) -> int:
    """Return neutral valence-electron count used in Dugundji-Ugi BE accounting."""
    return int(VALENCE_ELECTRONS.get(int(atomic_number), 4))


def is_valid_integer_be_matrix(
    z: np.ndarray,
    b_mat: np.ndarray | None,
    *,
    charge: float = 0.0,
    tol: float = 1.0e-5,
    max_diag: int = 8,
) -> bool:
    """Check whether ``b_mat`` is a symmetric integer Dugundji-Ugi BE matrix with exact electron sum.

    Off-diagonal entries must lie in ``{0, 1, 2, 3}`` and diagonal entries in ``[0, max_diag]``.
    """
    if b_mat is None:
        return False
    z_arr = np.asarray(z, dtype=np.int32).ravel()
    n = int(len(z_arr))
    b = np.asarray(b_mat, dtype=np.float64)
    if b.shape != (n, n):
        return False
    if n == 0:
        return abs(float(charge)) <= tol
    if not bool(np.all(np.isfinite(b))):
        return False
    if float(np.max(np.abs(b - b.T))) > tol:
        return False
    b_int = np.rint(b).astype(np.int64)
    if float(np.max(np.abs(b - b_int))) > tol:
        return False
    diag = np.diag(b_int)
    if bool(np.any(diag < 0)) or bool(np.any(diag > int(max_diag))):
        return False
    off = b_int.copy()
    np.fill_diagonal(off, 0)
    if bool(np.any(off < 0)) or bool(np.any(off > 3)):
        return False
    target_e = sum(float(valence_electrons(int(zi))) for zi in z_arr) - float(charge)
    return abs(float(b_int.sum()) - target_e) <= max(tol, 1.0e-4)


def _target_valence_for_charge(zi: int, fc: int, deg: int, has_term_chalcogen: bool) -> int:
    """Preferred covalent bond-order sum for atomic number ``zi`` at formal charge ``fc``."""
    ve = valence_electrons(zi)
    eff_ve = ve - int(fc)
    if eff_ve <= 0:
        return 0
    if zi == 1:
        return 1 if eff_ve == 1 else 0
    if zi in (3, 11):
        return 1 if eff_ve == 1 else 0
    if zi in (4, 12):
        return min(eff_ve, 2)
    if zi in (5, 13):
        return min(eff_ve, 4)
    if zi in (6, 7, 8, 9):
        return max(0, min(eff_ve, 8 - eff_ve))
    if zi in (15, 33) and fc == 0 and (deg >= 4 or (deg == 3 and has_term_chalcogen)):
        return 5
    if zi in (16, 34) and fc == 0:
        if deg >= 4:
            return 6
        if deg == 3 and has_term_chalcogen:
            return 4
        if deg == 2 and has_term_chalcogen:
            return 4
    if zi in (17, 35, 53) and fc == 0 and deg > 1:
        if deg == 2:
            return 3
        if deg == 3:
            return 5
        if deg >= 4:
            return 7
    return max(0, min(eff_ve, 8 - eff_ve)) if eff_ve <= 8 else max(0, eff_ve - 8)


def _solve_deficit_promotions(
    n: int,
    edges: list[tuple[int, int]],
    w1: list[float],
    w2: list[float],
    deficits: list[int],
    max_promo: int,
    *,
    node_budget: int = 4096,
) -> tuple[list[int], int, float]:
    """Choose integer increments ``inc[e] in {0, 1, 2}`` maximizing count then weight."""
    m = len(edges)
    if m == 0 or max_promo <= 0:
        return [0] * m, 0, 0.0

    # Fast leaf-first greedy seed (exact on trees/chains/simple cycles).
    def _greedy_seed() -> tuple[list[int], int, float]:
        rem = list(deficits)
        inc = [0] * m
        cnt = 0
        wt = 0.0
        while cnt < max_promo:
            act_deg = [0] * n
            for e_idx, (u, v) in enumerate(edges):
                if inc[e_idx] < 2 and rem[u] > 0 and rem[v] > 0:
                    act_deg[u] += 1
                    act_deg[v] += 1
            best_e = -1
            best_key: tuple[int, float, int] | None = None
            for e_idx, (u, v) in enumerate(edges):
                if inc[e_idx] >= 2 or rem[u] <= 0 or rem[v] <= 0:
                    continue
                step_w = w1[e_idx] if inc[e_idx] == 0 else w2[e_idx]
                min_d = min(act_deg[u], act_deg[v])
                is_leaf = 0 if min_d == 1 else 1
                key = (is_leaf, -step_w, e_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_e = e_idx
            if best_e < 0:
                break
            u, v = edges[best_e]
            wt += w1[best_e] if inc[best_e] == 0 else w2[best_e]
            inc[best_e] += 1
            rem[u] -= 1
            rem[v] -= 1
            cnt += 1
        return inc, cnt, wt

    best_inc, best_cnt, best_wt = _greedy_seed()

    # Exact branch-and-bound with bounded budget over active edges (also checks higher-weight ties).
    max_step_w = max((max(a, b) for a, b in zip(w1, w2, strict=True)), default=0.0)
    adj_edges: list[list[int]] = [[] for _ in range(n)]
    for e_idx, (u, v) in enumerate(edges):
        adj_edges[u].append(e_idx)
        adj_edges[v].append(e_idx)

    rem = list(deficits)
    cur_inc = [0] * m
    decided = [False] * m
    nodes_left = [int(node_budget)]

    def _dfs(cur_cnt: int, cur_wt: float, rem_sum: int) -> None:
        nonlocal best_inc, best_cnt, best_wt
        if nodes_left[0] <= 0:
            return
        nodes_left[0] -= 1

        rem_cap = min(max_promo - cur_cnt, rem_sum // 2)
        if cur_cnt + rem_cap < best_cnt:
            return
        if cur_cnt + rem_cap == best_cnt and cur_wt + rem_cap * max_step_w <= best_wt + 1.0e-12:
            return

        if cur_cnt > best_cnt or (cur_cnt == best_cnt and cur_wt > best_wt + 1.0e-12):
            best_cnt = cur_cnt
            best_wt = cur_wt
            best_inc = cur_inc.copy()

        if rem_cap <= 0:
            return

        # MRV heuristic: pick active vertex with fewest undecided usable incident edges.
        chosen_e = -1
        chosen_key: tuple[int, float, int] | None = None
        for u in range(n):
            if rem[u] <= 0:
                continue
            usable = [e for e in adj_edges[u] if (not decided[e]) and rem[edges[e][0]] > 0 and rem[edges[e][1]] > 0]
            if not usable:
                continue
            top_e = max(usable, key=lambda e: (w1[e], -e))
            key = (len(usable), -w1[top_e], top_e)
            if chosen_key is None or key < chosen_key:
                chosen_key = key
                chosen_e = top_e
                if len(usable) == 1 and rem[u] == 1:
                    break

        if chosen_e < 0:
            return

        u, v = edges[chosen_e]
        decided[chosen_e] = True
        k_max = min(2, rem[u], rem[v], max_promo - cur_cnt)
        for k in range(k_max, -1, -1):
            cur_inc[chosen_e] = k
            rem[u] -= k
            rem[v] -= k
            dw = 0.0 if k == 0 else (w1[chosen_e] if k == 1 else (w1[chosen_e] + w2[chosen_e]))
            _dfs(cur_cnt + k, cur_wt + dw, rem_sum - 2 * k)
            rem[u] += k
            rem[v] += k
        cur_inc[chosen_e] = 0
        decided[chosen_e] = False

    _dfs(0, 0.0, int(sum(deficits)))
    return best_inc, best_cnt, best_wt


def _infer_kekule_be_from_graph(
    z_arr: np.ndarray,
    adj_bool: np.ndarray,
    coords_ang: np.ndarray | None,
    charge: int,
    uhf: int,
) -> np.ndarray:
    """Deterministic integer Kekulé + open-shell Dugundji-Ugi BE inference without RDKit."""
    n = int(len(z_arr))
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    z_list = [int(zi) for zi in z_arr.tolist()]
    ve_list = [valence_electrons(zi) for zi in z_list]
    target_e = int(sum(ve_list) - int(charge))

    if n == 1:
        diag0 = max(0, target_e)
        return np.array([[float(diag0)]], dtype=np.float64)

    a = (np.asarray(adj_bool) > 0).copy()
    a = a | a.T
    np.fill_diagonal(a, False)
    nbrs: list[list[int]] = [np.flatnonzero(a[i]).tolist() for i in range(n)]
    deg = [len(nbrs[i]) for i in range(n)]
    all_edges: list[tuple[int, int]] = [(i, j) for i in range(n) for j in nbrs[i] if i < j]
    has_term_chalc = [
        any(z_list[j] in (8, 16) and deg[j] == 1 for j in nbrs[i]) for i in range(n)
    ]

    dmat: np.ndarray | None = None
    if coords_ang is not None:
        pos = np.asarray(coords_ang, dtype=np.float64).reshape(n, 3)
        if bool(np.all(np.isfinite(pos))):
            dmat = pairwise_distances(pos)

    def _edge_ratio(i: int, j: int) -> float:
        if dmat is None:
            return 1.0
        r_sum = COVALENT_RADII_ANG.get(z_list[i], 1.0) + COVALENT_RADII_ANG.get(z_list[j], 1.0)
        return float(dmat[i, j] / max(r_sum, 0.2))

    def _edge_weights(i: int, j: int) -> tuple[float, float]:
        tie = -float(i * n + j) * 1.0e-7
        if dmat is not None:
            ratio = _edge_ratio(i, j)
            w1_val = max(0.05, 4.0 * (1.15 - ratio)) + tie
            w2_val = max(0.01, 4.0 * (1.15 - ratio) - 0.10) + tie
            return w1_val, w2_val
        eneg_bonus = 0.08 * (
            (1.0 if z_list[i] == 8 else (0.5 if z_list[i] in (7, 16) else 0.0))
            + (1.0 if z_list[j] == 8 else (0.5 if z_list[j] in (7, 16) else 0.0))
        )
        return 1.0 + eneg_bonus + tie, 0.90 + eneg_bonus + tie

    parity_possible = (target_e >= 0) and ((target_e % 2) == (int(uhf) % 2))
    if parity_possible:
        target_uhf = int(max(0, uhf))
    else:
        target_uhf = 0 if (target_e % 2 == 0) else 1

    # 1. Base mandatory formal charges from single-bond degree + neutral nitro groups.
    base_fc = [0] * n
    for i in range(n):
        zi = z_list[i]
        di = deg[i]
        if zi == 7 and di == 4:
            base_fc[i] = 1
        elif zi == 8 and di == 3:
            base_fc[i] = 1
        elif zi == 5 and di == 4:
            base_fc[i] = -1
        elif zi == 15 and di == 4 and not has_term_chalc[i]:
            base_fc[i] = 1
        elif zi == 16 and di == 3 and not has_term_chalc[i]:
            base_fc[i] = 1

    for i in range(n):
        if z_list[i] == 7 and deg[i] == 3 and base_fc[i] == 0:
            term_os = [j for j in nbrs[i] if z_list[j] == 8 and deg[j] == 1 and base_fc[j] == 0]
            if len(term_os) >= 2:
                # Longer N-O receives -1 so shorter N-O becomes N+=O.
                term_os.sort(key=lambda j: (-_edge_ratio(i, j), j))
                base_fc[i] = 1
                base_fc[term_os[0]] = -1

    def _expand_charge(fc_init: list[int], delta: int, beam: int = 8) -> list[list[int]]:
        if delta == 0:
            return [fc_init]
        step = 1 if delta > 0 else -1
        states: dict[tuple[int, ...], list[int]] = {tuple(fc_init): list(fc_init)}
        for _ in range(abs(delta)):
            scored_next: list[tuple[tuple[Any, ...], tuple[int, ...]]] = []
            for fc_t in states:
                fc_cur = list(fc_t)
                for i in range(n):
                    new_fc = fc_cur[i] + step
                    if abs(new_fc) > 2:
                        continue
                    zi = z_list[i]
                    eff_ve = ve_list[i] - new_fc
                    if eff_ve - deg[i] < 0 or eff_ve - deg[i] > 8:
                        continue
                    tv_new = _target_valence_for_charge(zi, new_fc, deg[i], has_term_chalc[i])
                    if deg[i] > tv_new and abs(new_fc) > abs(fc_cur[i]):
                        # Avoid creating invalid over-valent atoms unless no other option exists.
                        over_pen = 1
                    else:
                        over_pen = 0
                    exact_deg_bonus = 0 if deg[i] == tv_new else 1
                    eneg = _PAULING_ENEG.get(zi, 2.2)
                    eneg_rank = -eneg if step < 0 else eneg
                    if nbrs[i]:
                        avg_ratio = sum(_edge_ratio(i, j) for j in nbrs[i]) / float(len(nbrs[i]))
                    else:
                        avg_ratio = 1.0
                    # For -1 prefer longer bond (leaves shorter bond as double); for +1 prefer shorter.
                    len_rank = -avg_ratio if step < 0 else avg_ratio
                    # Prefer placing charges on heavy atoms unless H0/Li/Na/K.
                    heavy_pen = 0 if (zi > 1 or deg[i] == 0) else 1
                    nxt = list(fc_cur)
                    nxt[i] = new_fc
                    nxt_t = tuple(nxt)
                    rank = (over_pen, heavy_pen, exact_deg_bonus, round(eneg_rank, 4), round(len_rank, 4), i)
                    scored_next.append((rank, nxt_t))
            if not scored_next:
                break
            scored_next.sort(key=lambda item: item[0])
            new_states: dict[tuple[int, ...], list[int]] = {}
            for _rk, nxt_t in scored_next:
                if nxt_t not in new_states:
                    new_states[nxt_t] = list(nxt_t)
                    if len(new_states) >= beam:
                        break
            states = new_states
        return list(states.values())

    rem_chg = int(charge) - int(sum(base_fc))
    fc_candidates = _expand_charge(base_fc, rem_chg, beam=8)

    # 2. Evaluate a formal-charge candidate by promoting bond orders across deficits.
    eval_cache: dict[tuple[int, ...], tuple[tuple[Any, ...], np.ndarray, list[int], list[int]]] = {}

    def _eval_fc(fc: list[int]) -> tuple[tuple[Any, ...], np.ndarray, list[int], list[int]]:
        fc_t = tuple(fc)
        if fc_t in eval_cache:
            return eval_cache[fc_t]

        tv = [_target_valence_for_charge(z_list[i], fc[i], deg[i], has_term_chalc[i]) for i in range(n)]
        deficits = [max(0, tv[i] - deg[i]) for i in range(n)]
        sum_def = int(sum(deficits))
        max_promo = max(0, (sum_def - target_uhf) // 2)

        act_edges: list[tuple[int, int]] = []
        act_w1: list[float] = []
        act_w2: list[float] = []
        for i, j in all_edges:
            if deficits[i] > 0 and deficits[j] > 0:
                act_edges.append((i, j))
                w1_v, w2_v = _edge_weights(i, j)
                act_w1.append(w1_v)
                act_w2.append(w2_v)

        # Solve connected components of active-deficit subgraph independently when max_promo is non-binding.
        inc_all = [0] * len(act_edges)
        total_wt = 0.0
        if act_edges and max_promo > 0:
            if target_uhf <= 1:
                comp_visited = [False] * n
                act_adj: list[list[int]] = [[] for _ in range(n)]
                for e_idx, (u, v) in enumerate(act_edges):
                    act_adj[u].append(e_idx)
                    act_adj[v].append(e_idx)
                for start in range(n):
                    if comp_visited[start] or not act_adj[start]:
                        continue
                    stack = [start]
                    comp_visited[start] = True
                    comp_nodes: list[int] = []
                    comp_e_set: set[int] = set()
                    while stack:
                        u = stack.pop()
                        comp_nodes.append(u)
                        for e_idx in act_adj[u]:
                            comp_e_set.add(e_idx)
                            a_u, a_v = act_edges[e_idx]
                            nxt = a_v if a_u == u else a_u
                            if not comp_visited[nxt]:
                                comp_visited[nxt] = True
                                stack.append(nxt)
                    comp_nodes.sort()
                    comp_edges_idx = sorted(comp_e_set)
                    loc_map = {g_u: l_u for l_u, g_u in enumerate(comp_nodes)}
                    loc_edges = [(loc_map[act_edges[e][0]], loc_map[act_edges[e][1]]) for e in comp_edges_idx]
                    loc_w1 = [act_w1[e] for e in comp_edges_idx]
                    loc_w2 = [act_w2[e] for e in comp_edges_idx]
                    loc_def = [deficits[g_u] for g_u in comp_nodes]
                    loc_max = sum(loc_def) // 2
                    c_inc, _c_cnt, c_wt = _solve_deficit_promotions(
                        len(comp_nodes), loc_edges, loc_w1, loc_w2, loc_def, loc_max
                    )
                    for e_glob, iv in zip(comp_edges_idx, c_inc, strict=True):
                        inc_all[e_glob] = iv
                    total_wt += c_wt
            else:
                inc_all, _cnt, total_wt = _solve_deficit_promotions(
                    n, act_edges, act_w1, act_w2, deficits, max_promo
                )

        b_int = np.zeros((n, n), dtype=np.int64)
        for i, j in all_edges:
            b_int[i, j] = 1
            b_int[j, i] = 1
        for (i, j), iv in zip(act_edges, inc_all, strict=True):
            if iv > 0:
                b_int[i, j] += iv
                b_int[j, i] += iv

        bo_sum = b_int.sum(axis=1).tolist()
        rem_def = [max(0, tv[i] - bo_sum[i]) for i in range(n)]
        raw_diag = [ve_list[i] - bo_sum[i] - fc[i] for i in range(n)]
        n_neg_raw = sum(1 for d in raw_diag if d < 0)
        n_over_raw = sum(1 for d in raw_diag if d > 8)

        diag = [max(0, d) for d in raw_diag]
        off_sum = int(b_int.sum())
        diff = target_e - (off_sum + sum(diag))
        if diff != 0:
            guard = 0
            while diff != 0 and guard < 8 * n + 8:
                guard += 1
                if diff > 0:
                    cands = [i for i in range(n) if diag[i] < 8 and not (z_list[i] == 1 and bo_sum[i] + diag[i] >= 2)]
                    if not cands:
                        cands = [i for i in range(n) if diag[i] < 8]
                    if not cands:
                        break
                    best_i = max(cands, key=lambda i: (1 if z_list[i] > 1 else 0, _PAULING_ENEG.get(z_list[i], 2.2), -diag[i], -i))
                    diag[best_i] += 1
                    diff -= 1
                else:
                    cands = [i for i in range(n) if diag[i] > 0]
                    if not cands:
                        break
                    best_i = max(cands, key=lambda i: (-_PAULING_ENEG.get(z_list[i], 2.2), diag[i], -i))
                    diag[best_i] -= 1
                    diff += 1

        np.fill_diagonal(b_int, diag)
        exact_e_ok = int(b_int.sum()) == target_e
        n_odd = sum(d % 2 for d in diag)
        n_octet_viol = 0
        for i in range(n):
            zi = z_list[i]
            shell = 2 * bo_sum[i] + diag[i]
            if zi == 1 and shell != 2:
                n_octet_viol += 1
            elif zi in (6, 7, 8, 9) and shell != 8:
                n_octet_viol += 1

        sum_abs_fc = sum(abs(c) for c in fc)
        eneg_pen = round(sum(float(fc[i]) * (_PAULING_ENEG.get(z_list[i], 2.5) - 2.5) for i in range(n)), 6)
        sum_rem_def = int(sum(rem_def))
        score = (
            0 if exact_e_ok else 1,
            n_neg_raw,
            n_over_raw,
            abs(n_odd - target_uhf),
            sum_rem_def,
            n_octet_viol,
            sum_abs_fc,
            eneg_pen,
            round(-total_wt, 9),
            fc_t,
        )
        res = (score, b_int.astype(np.float64), rem_def, list(fc))
        eval_cache[fc_t] = res
        return res

    best = min((_eval_fc(fc) for fc in fc_candidates), key=lambda item: item[0])

    # 3. If residual deficit or octet violations exceed target_uhf, test adjacent zwitterionic shifts
    #    (handles CO, O3, N2O, azides R-N3, isonitriles R-NC, diazo, amine oxides, etc.).
    for _round in range(2):
        best_score, _best_b, best_rem_def, best_fc = best
        if best_score[4] <= target_uhf and best_score[5] <= target_uhf:
            break
        zw_pairs: list[tuple[int, int]] = []
        for u in range(n):
            if best_fc[u] != 0 or z_list[u] not in (7, 8, 15, 16, 17, 35, 53):
                continue
            tv0 = _target_valence_for_charge(z_list[u], 0, deg[u], has_term_chalc[u])
            tv_p = _target_valence_for_charge(z_list[u], 1, deg[u], has_term_chalc[u])
            if tv_p <= tv0:
                continue
            for v in nbrs[u]:
                if best_fc[v] != 0 or z_list[v] not in (5, 6, 7, 8, 16):
                    continue
                if best_rem_def[v] > 0 or z_list[v] in (7, 8):
                    zw_pairs.append((u, v))
        improved = False
        for u, v in zw_pairs[:24]:
            cand_fc = list(best_fc)
            cand_fc[u] += 1
            cand_fc[v] -= 1
            cand = _eval_fc(cand_fc)
            if cand[0] < best[0]:
                best = cand
                improved = True
        if not improved:
            break

    return best[1]


def _rdkit_ensure_explicit_hs(mol: Any, *, allow_add: bool = True) -> Any:
    from rdkit import Chem

    mol.UpdatePropertyCache(strict=False)
    n_pending = sum(int(a.GetNumImplicitHs()) + int(a.GetNumExplicitHs()) for a in mol.GetAtoms())
    if n_pending > 0:
        if not allow_add:
            raise ValueError(f"RDKit molecule has {n_pending} non-explicit hydrogen(s)")
        return Chem.AddHs(mol)
    return mol


def _rdkit_kekulize_copy(mol: Any) -> Any:
    from rdkit import Chem

    work = Chem.Mol(mol)
    if any(b.GetIsAromatic() or b.GetBondType() == Chem.BondType.AROMATIC for b in work.GetBonds()):
        Chem.GetSymmSSSR(work)
        Chem.Kekulize(work, clearAromaticFlags=True)
    return work


def be_matrix_from_rdkit_mol(
    mol: Any,
    charge: int,
    uhf: int,
    atom_order: Any = None,
    *,
    strict_parity: bool = False,
    require_exact_radicals: bool = False,
) -> np.ndarray:
    """Convert an RDKit ``Mol`` to a Kekulé integer Dugundji-Ugi BE matrix (``float32``).

    Follows the exact Transition1x / FlowER convention:
    - Off-diagonal entries are strictly integer Kekulé bond orders ``{0, 1, 2, 3}`` (never ``1.5``).
    - Diagonal entries are non-bonding valence electrons
      ``B[i, i] = valence_electrons(Z_i) - sum_{j != i} B[i, j] - formal_charge_i``
      (lone pairs plus unpaired radical electrons, so radicals carry odd diagonals).
    - ``atom_order[i_rd]`` (if provided) specifies the target output index for RDKit atom ``i_rd``,
      matching the convention returned by ``target_mol.GetSubstructMatch(rd_mol)``.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if mol is None:
        raise ValueError("mol must not be None")
    chg_f = float(charge)
    chg_i = int(round(chg_f))
    if abs(chg_f - chg_i) > 1.0e-6:
        raise ValueError(f"charge must be an integer, got {charge!r}")
    uhf_i = int(uhf)
    if uhf_i < 0:
        raise ValueError(f"uhf must be >= 0, got {uhf_i}")

    work = Chem.Mol(mol)
    work = _rdkit_ensure_explicit_hs(work, allow_add=(atom_order is None))
    work = _rdkit_kekulize_copy(work)

    n = int(work.GetNumAtoms())
    if n == 0:
        if chg_i != 0:
            raise ValueError(f"Empty molecule cannot carry charge={chg_i}")
        return np.zeros((0, 0), dtype=np.float32)

    bo_map = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
    }
    b_rd = np.zeros((n, n), dtype=np.int64)
    for bond in work.GetBonds():
        bt = bond.GetBondType()
        if bt not in bo_map:
            raise ValueError(f"Unsupported non-Kekulé bond type {bt!r}")
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        bo = bo_map[bt]
        b_rd[u, v] = bo
        b_rd[v, u] = bo

    total_fc = 0
    total_ve = 0
    for i, atom in enumerate(work.GetAtoms()):
        zi = int(atom.GetAtomicNum())
        ve = valence_electrons(zi)
        fc = int(atom.GetFormalCharge())
        bo_sum = int(b_rd[i].sum())
        diag_i = ve - bo_sum - fc
        if diag_i < 0 or diag_i > 8:
            raise ValueError(
                f"Invalid BE diagonal {diag_i} on atom {i} (Z={zi}, ve={ve}, bo_sum={bo_sum}, fc={fc})"
            )
        b_rd[i, i] = diag_i
        total_fc += fc
        total_ve += ve

    if total_fc != chg_i:
        raise ValueError(f"RDKit formal charge sum {total_fc} != expected charge {chg_i}")
    target_e = total_ve - chg_i
    if int(b_rd.sum()) != target_e:
        raise ValueError(f"BE electron sum {int(b_rd.sum())} != target {target_e}")
    n_odd = int(np.sum(np.diag(b_rd) % 2))
    if strict_parity and (n_odd % 2 != uhf_i % 2):
        raise ValueError(f"Odd-diagonal parity {n_odd} conflicts with uhf={uhf_i}")
    if require_exact_radicals:
        n_rad_rd = sum(int(a.GetNumRadicalElectrons()) for a in work.GetAtoms())
        if n_rad_rd != uhf_i:
            raise ValueError(
                f"RDKit NumRadicalElectrons sum {n_rad_rd} != expected uhf={uhf_i}"
            )

    if atom_order is not None:
        order = [int(x) for x in atom_order]
        if len(order) != n or len(set(order)) != n or min(order) != 0 or max(order) != n - 1:
            raise ValueError(f"atom_order must be a permutation of 0..{n - 1}, got {order!r}")
        inv = np.argsort(np.asarray(order, dtype=np.int64))
        b_rd = b_rd[np.ix_(inv, inv)]

    return b_rd.astype(np.float32)


def _bond_length_consistency_score(
    z_arr: np.ndarray,
    b_mat: np.ndarray,
    dmat: np.ndarray | None,
) -> float:
    """Higher score indicates multiple bonds (order >= 2) sit on shorter 3D covalent bonds."""
    if dmat is None:
        return 0.0
    n = int(len(z_arr))
    b_int = np.rint(b_mat).astype(np.int64)
    score = 0.0
    for i in range(n):
        ri = COVALENT_RADII_ANG.get(int(z_arr[i]), 1.0)
        for j in range(i + 1, n):
            bo = int(b_int[i, j])
            if bo >= 2:
                rj = COVALENT_RADII_ANG.get(int(z_arr[j]), 1.0)
                ratio = float(dmat[i, j] / max(ri + rj, 0.2))
                score += float(bo - 1) * (1.15 - ratio)
    return score


def _map_rdkit_mol_to_target(
    rd_mol: Any,
    b_rd_int: np.ndarray,
    z_arr: np.ndarray,
    adj_candidates: list[np.ndarray],
    dmat: np.ndarray | None,
) -> list[int] | None:
    """Find a verified atom-index isomorphism ``order[i_rd] = i_target`` via explicit-H graph matching."""
    from rdkit import Chem

    n = int(len(z_arr))
    if int(rd_mol.GetNumAtoms()) != n:
        return None
    z_rd = [int(a.GetAtomicNum()) for a in rd_mol.GetAtoms()]
    z_t = [int(v) for v in z_arr.tolist()]
    if sorted(z_rd) != sorted(z_t):
        return None

    adj_rd = np.zeros((n, n), dtype=bool)
    for bond in rd_mol.GetBonds():
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        adj_rd[u, v] = True
        adj_rd[v, u] = True
    n_bonds_rd = int(np.sum(np.triu(adj_rd, k=1)))
    deg_sig_rd = sorted((z_rd[i], int(adj_rd[i].sum())) for i in range(n))
    multi_edges_rd = [
        (i, j, int(b_rd_int[i, j]))
        for i in range(n)
        for j in range(i + 1, n)
        if int(b_rd_int[i, j]) >= 2
    ]

    def _score_order(order: list[int]) -> tuple[float, tuple[int, ...]]:
        if dmat is None or not multi_edges_rd:
            return (0.0, tuple(order))
        sc = 0.0
        for i, j, bo in multi_edges_rd:
            ti, tj = order[i], order[j]
            r_sum = COVALENT_RADII_ANG.get(z_t[ti], 1.0) + COVALENT_RADII_ANG.get(z_t[tj], 1.0)
            sc += float(bo - 1) * (1.15 - float(dmat[ti, tj] / max(r_sum, 0.2)))
        return (-round(sc, 9), tuple(order))

    def _verify_order(order: list[int], a_t: np.ndarray) -> bool:
        if len(order) != n or len(set(order)) != n:
            return False
        for i in range(n):
            if z_rd[i] != z_t[order[i]]:
                return False
        idx = np.asarray(order, dtype=np.int64)
        return bool(np.array_equal(adj_rd, a_t[np.ix_(idx, idx)]))

    def _build_plain_skel(zs: list[int], adj_m: np.ndarray, isotopes: list[int] | None = None) -> Any:
        rw = Chem.RWMol()
        for k, zk in enumerate(zs):
            at = Chem.Atom(int(zk))
            at.SetNoImplicit(True)
            if isotopes is not None:
                at.SetIsotope(int(isotopes[k]))
            rw.AddAtom(at)
        nn = len(zs)
        for i in range(nn):
            for j in range(i + 1, nn):
                if bool(adj_m[i, j]):
                    rw.AddBond(i, j, Chem.BondType.SINGLE)
        out = rw.GetMol()
        out.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(out)
        return out

    heavy_rd = [i for i in range(n) if z_rd[i] != 1]
    heavy_t = [i for i in range(n) if z_t[i] != 1]
    h_nbrs_rd = {i: sorted(j for j in range(n) if bool(adj_rd[i, j]) and z_rd[j] == 1) for i in heavy_rd}
    h_clean_rd = (len(heavy_rd) > 0) and (
        sum(len(v) for v in h_nbrs_rd.values()) == n - len(heavy_rd)
    ) and all(int(adj_rd[i].sum()) == 1 for i in range(n) if z_rd[i] == 1)

    for adj_t in adj_candidates:
        a_t = (np.asarray(adj_t) > 0).copy()
        a_t = a_t | a_t.T
        np.fill_diagonal(a_t, False)
        if int(np.sum(np.triu(a_t, k=1))) != n_bonds_rd:
            continue
        if n_bonds_rd == 0:
            order_z = [0] * n
            buckets: dict[int, list[int]] = {}
            for ti, zval in enumerate(z_t):
                buckets.setdefault(zval, []).append(ti)
            for ri, zval in enumerate(z_rd):
                order_z[ri] = buckets[zval].pop(0)
            if _verify_order(order_z, a_t):
                return order_z
            continue

        deg_sig_t = sorted((z_t[i], int(a_t[i].sum())) for i in range(n))
        if deg_sig_rd != deg_sig_t:
            continue

        # Fast path: match heavy-atom skeleton with H-count isotope tags to avoid H-permutation blowup.
        valid_orders: list[list[int]] = []
        h_nbrs_t = {i: sorted(j for j in range(n) if bool(a_t[i, j]) and z_t[j] == 1) for i in heavy_t}
        h_clean_t = h_clean_rd and (
            sum(len(v) for v in h_nbrs_t.values()) == n - len(heavy_t)
        ) and all(int(a_t[i].sum()) == 1 for i in range(n) if z_t[i] == 1)
        if h_clean_t and len(heavy_rd) == len(heavy_t):
            hrd_idx = np.asarray(heavy_rd, dtype=np.int64)
            ht_idx = np.asarray(heavy_t, dtype=np.int64)
            q_h = _build_plain_skel(
                [z_rd[i] for i in heavy_rd],
                adj_rd[np.ix_(hrd_idx, hrd_idx)],
                isotopes=[100 + len(h_nbrs_rd[i]) for i in heavy_rd],
            )
            t_h = _build_plain_skel(
                [z_t[i] for i in heavy_t],
                a_t[np.ix_(ht_idx, ht_idx)],
                isotopes=[100 + len(h_nbrs_t[i]) for i in heavy_t],
            )
            matches_h = t_h.GetSubstructMatches(q_h, uniquify=False, useChirality=False, maxMatches=256)
            for mh in matches_h:
                if len(mh) != len(heavy_rd):
                    continue
                order = [-1] * n
                ok_expand = True
                for k_rd, k_t in enumerate(mh):
                    i_rd = heavy_rd[k_rd]
                    i_t = heavy_t[k_t]
                    if len(h_nbrs_rd[i_rd]) != len(h_nbrs_t[i_t]):
                        ok_expand = False
                        break
                    order[i_rd] = i_t
                    for hr, ht in zip(h_nbrs_rd[i_rd], h_nbrs_t[i_t], strict=True):
                        order[hr] = ht
                if ok_expand and _verify_order(order, a_t):
                    valid_orders.append(order)

        # Fallback: full-atom isomorphism (handles H2, bridging/hypervalent H, or isolated atoms).
        if not valid_orders:
            q_skel = _build_plain_skel(z_rd, adj_rd)
            t_skel = _build_plain_skel(z_t, a_t)
            matches = t_skel.GetSubstructMatches(q_skel, uniquify=False, useChirality=False, maxMatches=64)
            for m in matches:
                cand = [int(x) for x in m]
                if _verify_order(cand, a_t):
                    valid_orders.append(cand)

        if valid_orders:
            return min(valid_orders, key=_score_order)
    return None


def compute_kekule_be_matrix(
    z: np.ndarray,
    coords_ang: np.ndarray | None = None,
    adj: np.ndarray | None = None,
    charge: int | float = 0,
    uhf: int = 0,
    smiles: str | None = None,
    inchi: str | None = None,
    *,
    covalent_scale: float = 1.25,
) -> tuple[np.ndarray, str]:
    """Compute an exact Kekulé + open-shell Dugundji-Ugi BE matrix and its provenance tag.

    Returns ``(B_float32, source_tag)`` where ``source_tag`` is one of:
    ``"rdkit_inchi"``, ``"rdkit_smiles"``, ``"rdkit_determine_bonds"``,
    ``"graph_valence_fallback"``, ``"single_atom"``, ``"empty"``, or ``"legacy_fractional_charge"``.
    Never assumes SMILES/InChI atom ordering matches XYZ ordering: always maps via verified
    explicit-H graph isomorphism (``GetSubstructMatches``) and prefers shorter 3D bonds for
    higher bond orders when symmetric automorphisms exist.
    """
    z_arr = np.asarray(z, dtype=np.int32).ravel()
    n = int(len(z_arr))
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), "empty"

    chg_f = float(charge)
    chg_i = int(round(chg_f))
    uhf_i = max(0, int(uhf))

    pos: np.ndarray | None = None
    dmat: np.ndarray | None = None
    if coords_ang is not None:
        pos = np.asarray(coords_ang, dtype=np.float64).reshape(n, 3)
        if bool(np.all(np.isfinite(pos))):
            dmat = pairwise_distances(pos)

    if adj is not None:
        adj_base = (np.asarray(adj) > 0).copy()
        if adj_base.shape != (n, n):
            raise ValueError(f"adj shape {adj_base.shape} does not match len(z)={n}")
        adj_base = adj_base | adj_base.T
        np.fill_diagonal(adj_base, False)
        adj_candidates = [adj_base]
        adj_explicit = True
    elif pos is not None:
        adj_base = covalent_adjacency(z_arr, pos, scale=covalent_scale)
        adj_candidates = [adj_base] + [
            covalent_adjacency(z_arr, pos, scale=sc)
            for sc in _KEKULE_SCALE_PROBES
            if abs(sc - float(covalent_scale)) > 1.0e-6
        ]
        adj_explicit = False
    elif n == 1:
        adj_base = np.zeros((1, 1), dtype=bool)
        adj_candidates = [adj_base]
        adj_explicit = False
    else:
        raise ValueError("Either coords_ang or adj must be provided to compute_kekule_be_matrix")

    if abs(chg_f - chg_i) > 1.0e-6:
        b_leg = approximate_be_from_graph(
            z_arr, adj_base, charge=chg_f, uhf=uhf_i, allow_legacy_binary=True
        )
        return b_leg.astype(np.float32), "legacy_fractional_charge"

    if n == 1:
        diag0 = valence_electrons(int(z_arr[0])) - chg_i
        if 0 <= diag0 <= 8:
            return np.array([[float(diag0)]], dtype=np.float32), "single_atom"
        b_fb = _infer_kekule_be_from_graph(z_arr, adj_base, pos, chg_i, uhf_i)
        return b_fb.astype(np.float32), "graph_valence_fallback"

    target_e = sum(valence_electrons(int(zi)) for zi in z_arr.tolist()) - chg_i
    parity_possible = (target_e >= 0) and ((target_e % 2) == (uhf_i % 2))
    best_fallback: tuple[tuple[int, float, int], np.ndarray, str] | None = None

    def _consider(b_cand: np.ndarray, tag: str, priority: int) -> bool:
        nonlocal best_fallback
        if not is_valid_integer_be_matrix(z_arr, b_cand, charge=chg_i):
            return False
        diag = np.rint(np.diag(b_cand)).astype(np.int64)
        n_odd = int(np.sum(diag % 2))
        if parity_possible and (n_odd % 2 != uhf_i % 2):
            return False
        odd_gap = abs(n_odd - uhf_i) if parity_possible else 0
        bl_sc = _bond_length_consistency_score(z_arr, b_cand, dmat)
        rank = (odd_gap, -round(bl_sc, 9), priority)
        if best_fallback is None or rank < best_fallback[0]:
            best_fallback = (rank, b_cand.astype(np.float32, copy=True), tag)
        return odd_gap == 0

    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        has_rdkit = True
    except Exception:
        Chem = None  # type: ignore[assignment]
        has_rdkit = False

    if has_rdkit and Chem is not None:
        # Strategies 1 & 2: Explicit InChI / SMILES parsed with explicit Hs and verified isomorphism.
        # When both are provided and valid with exact odd-diagonal count, bond-length consistency
        # breaks resonance-form ties (with InChI preferred on exact tie).
        rdkit_string_specs: list[tuple[str, str, int]] = []
        if inchi and str(inchi).strip():
            rdkit_string_specs.append(("inchi", str(inchi).strip(), 0))
        if smiles and str(smiles).strip():
            rdkit_string_specs.append(("smiles", str(smiles).strip(), 1))

        got_exact_from_str = False
        for kind, raw_str, prio in rdkit_string_specs:
            try:
                mol = None
                if kind == "inchi":
                    try:
                        mol = Chem.MolFromInchi(raw_str, sanitize=True, removeHs=False)
                    except TypeError:
                        mol = Chem.MolFromInchi(raw_str)
                    tag = "rdkit_inchi"
                else:
                    params = Chem.SmilesParserParams()
                    params.removeHs = False
                    params.sanitize = True
                    mol = Chem.MolFromSmiles(raw_str, params)
                    tag = "rdkit_smiles"
                if mol is None:
                    continue
                mol = _rdkit_ensure_explicit_hs(mol, allow_add=True)
                mol = _rdkit_kekulize_copy(mol)
                if int(mol.GetNumAtoms()) != n:
                    continue
                b_rd = be_matrix_from_rdkit_mol(
                    mol,
                    chg_i,
                    uhf_i,
                    strict_parity=parity_possible,
                    require_exact_radicals=parity_possible,
                )
                b_rd_int = np.rint(b_rd).astype(np.int64)
                order = _map_rdkit_mol_to_target(mol, b_rd_int, z_arr, adj_candidates, dmat)
                if order is None:
                    continue
                inv = np.argsort(np.asarray(order, dtype=np.int64))
                b_mapped = b_rd[np.ix_(inv, inv)]
                if _consider(b_mapped, tag, prio):
                    got_exact_from_str = True
            except (ValueError, RuntimeError, TypeError):
                continue

        if got_exact_from_str and best_fallback is not None:
            return best_fallback[1], best_fallback[2]

        # Strategy 3: rdDetermineBonds from 3D XYZ coordinates (preserves exact XYZ atom order).
        if pos is not None and parity_possible:
            try:
                from rdkit.Chem import rdDetermineBonds
            except Exception:
                rdDetermineBonds = None  # type: ignore[assignment]

            if rdDetermineBonds is not None and all(int(zi) in Z_TO_SYMBOL for zi in z_arr.tolist()):
                xyz_lines = [str(n), ""] + [
                    f"{Z_TO_SYMBOL[int(zi)]} {float(pos[i, 0]):.8f} {float(pos[i, 1]):.8f} {float(pos[i, 2]):.8f}"
                    for i, zi in enumerate(z_arr.tolist())
                ]
                xyz_block = "\n".join(xyz_lines) + "\n"

                def _same_adj(m_chk: Any) -> bool:
                    a_m = np.zeros((n, n), dtype=bool)
                    for bd in m_chk.GetBonds():
                        u_i, v_i = int(bd.GetBeginAtomIdx()), int(bd.GetEndAtomIdx())
                        a_m[u_i, v_i] = True
                        a_m[v_i, u_i] = True
                    return bool(np.array_equal(a_m, adj_base))

                def _try_db_mol(m_in: Any, *, mode: str, allow_charged: bool) -> bool:
                    if m_in is None:
                        return False
                    if mode == "bonds":
                        try:
                            rdDetermineBonds.DetermineBonds(
                                m_in, charge=chg_i, allowChargedFragments=allow_charged
                            )
                        except TypeError:
                            if not allow_charged:
                                return False
                            rdDetermineBonds.DetermineBonds(m_in, charge=chg_i)
                    else:
                        rw = Chem.RWMol(m_in)
                        for i in range(n):
                            for j in range(i + 1, n):
                                if bool(adj_base[i, j]):
                                    rw.AddBond(i, j, Chem.BondType.SINGLE)
                        m_in = rw.GetMol()
                        m_in.UpdatePropertyCache(strict=False)
                        try:
                            rdDetermineBonds.DetermineBondOrders(
                                m_in, charge=chg_i, allowChargedFragments=allow_charged
                            )
                        except TypeError:
                            if not allow_charged:
                                return False
                            rdDetermineBonds.DetermineBondOrders(m_in, charge=chg_i)
                    if adj_explicit and not _same_adj(m_in):
                        return False
                    b_db = be_matrix_from_rdkit_mol(m_in, chg_i, uhf_i, strict_parity=True)
                    return _consider(b_db, "rdkit_determine_bonds", 2)

                if target_e % 2 == 1:
                    db_attempts = [("orders", False), ("bonds", False)]
                elif uhf_i > 0:
                    db_attempts = [("orders", False), ("bonds", False), ("orders", True), ("bonds", True)]
                else:
                    db_attempts = [("orders", True), ("bonds", True), ("orders", False), ("bonds", False)]
                for mode, allow_chg in db_attempts:
                    try:
                        m_xyz = Chem.MolFromXYZBlock(xyz_block)
                        if _try_db_mol(m_xyz, mode=mode, allow_charged=allow_chg):
                            assert best_fallback is not None
                            return best_fallback[1], best_fallback[2]
                    except (ValueError, RuntimeError, TypeError):
                        continue

    # Strategy 4: Deterministic pure-NumPy/Python bond-order promotion + radical/charge placement.
    b_graph = _infer_kekule_be_from_graph(z_arr, adj_base, pos, chg_i, uhf_i)
    _consider(b_graph, "graph_valence_fallback", 3)
    if best_fallback is not None:
        return best_fallback[1], best_fallback[2]

    # Ultimate fallback (only reached if e.g. severely clashing graph makes sum(off) > target_e).
    return b_graph.astype(np.float32), "graph_valence_fallback"


def approximate_be_from_graph(
    z: np.ndarray,
    adj: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
    coords_ang: np.ndarray | None = None,
    allow_legacy_binary: bool = False,
) -> np.ndarray:
    """Symmetric conserved BE matrix from covalent adjacency with exact valence-electron sum.

    By default (``allow_legacy_binary=False``), performs deterministic integer Kekulé bond-order
    promotion and formal-charge/radical placement (no fractional ``-q/n_heavy`` diagonal smearing
    and no fake odd diagonals from dropped π-bonds). Set ``allow_legacy_binary=True`` to reproduce
    the legacy binary ``{0, 1}`` approximation (used only for non-integer charges or regression tests).
    """
    z_arr = np.asarray(z, dtype=np.int32)
    n = len(z_arr)
    chg_f = float(charge)
    chg_i = int(round(chg_f))
    if (not allow_legacy_binary) and abs(chg_f - chg_i) <= 1.0e-6:
        b_int = _infer_kekule_be_from_graph(
            z_arr, np.asarray(adj) > 0, coords_ang, chg_i, max(0, int(uhf))
        )
        return b_int.astype(np.float64)

    a = (np.asarray(adj) > 0).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    b_mat = 0.5 * (a + a.T)
    diag = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ve = float(VALENCE_ELECTRONS.get(int(z_arr[i]), 4))
        diag[i] = max(0.0, ve - float(b_mat[i].sum()))
    target_e = sum(float(VALENCE_ELECTRONS.get(int(zi), 4)) for zi in z_arr) - chg_f
    delta_e = target_e - float(b_mat.sum() + diag.sum())
    if abs(delta_e) > 1.0e-9 and n > 0:
        heavy = np.where(z_arr > 1)[0]
        targets = heavy if len(heavy) > 0 else np.arange(n)
        diag[targets] += delta_e / float(len(targets))
    np.fill_diagonal(b_mat, diag)
    _ = uhf
    return b_mat


def be_change_reaction_seed(
    coords_ang: np.ndarray,
    delta_be: np.ndarray,
    *,
    fallback_disp: np.ndarray | None = None,
    min_pair_weight: float = 0.05,
) -> np.ndarray | None:
    """Product-free Cartesian reaction-coordinate seed constructed from predicted ``delta_BE``."""
    pos = np.asarray(coords_ang, dtype=np.float64).reshape(-1, 3)
    db = np.asarray(delta_be, dtype=np.float64)
    n = pos.shape[0]
    if db.shape != (n, n):
        raise ValueError(f"delta_be shape {db.shape} does not match n_atoms={n}")
    db_sym = 0.5 * (db + db.T)
    np.fill_diagonal(db_sym, 0.0)

    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 1.0e-12))
    unit = diff / (dist[:, :, None] + 1.0e-8)
    mask = np.abs(db_sym) >= min_pair_weight
    if np.any(mask):
        weights = np.where(mask, -db_sym, 0.0)
        seed = np.sum(weights[:, :, None] * unit, axis=1)
        seed = seed - np.mean(seed, axis=0, keepdims=True)
        norm = float(np.linalg.norm(seed))
        if norm > 1.0e-8:
            return seed / norm

    if fallback_disp is not None:
        fb = np.asarray(fallback_disp, dtype=np.float64).reshape(n, 3)
        fb = fb - np.mean(fb, axis=0, keepdims=True)
        fn = float(np.linalg.norm(fb))
        if fn > 1.0e-8:
            return fb / fn
    return None


def shortest_path_distances(adj: np.ndarray, max_dist: int = 8) -> np.ndarray:
    """All-pairs shortest path length on covalent adjacency clipped to ``max_dist``."""
    n = int(adj.shape[0])
    dist = np.full((n, n), max_dist + 1, dtype=np.int64)
    neighbors = [np.flatnonzero(adj[i] > 0).tolist() for i in range(n)]
    for src in range(n):
        dist[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            du = int(dist[src, u])
            if du >= max_dist:
                continue
            for v in neighbors[u]:
                if dist[src, v] > du + 1:
                    dist[src, v] = du + 1
                    q.append(v)
    return dist


def harmonic_laplacian_factor(
    adj: np.ndarray,
    *,
    r_bond: float = 1.5,
    r_pair: float = 20.0,
) -> np.ndarray:
    """Symmetric ``(N, N)`` harmonic spring prior square-root factor ``L_R^{-1/2}``."""
    n = int(adj.shape[0])
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    a = (np.asarray(adj) > 0).astype(np.float64)
    a = 0.5 * (a + a.T)
    np.fill_diagonal(a, 0.0)
    k_bond = 3.0 / max(r_bond * r_bond, 1.0e-6)
    k_pair = 3.0 / max(r_pair * r_pair, 1.0e-6)
    w = np.where(a > 0.5, k_bond, k_pair)
    np.fill_diagonal(w, 0.0)
    lap = np.diag(w.sum(axis=1)) - w
    evals, evecs = np.linalg.eigh(lap)
    inv_sqrt = np.where(evals > 1.0e-6, 1.0 / np.sqrt(np.maximum(evals, 1.0e-6)), 0.0)
    factor = (evecs * inv_sqrt[None, :]) @ evecs.T
    tr = float(np.trace(factor @ factor.T))
    scale = np.sqrt(max(float(n - 1), 1.0) / max(tr, 1.0e-12))
    return factor * scale


def map_endpoints_wl(
    z_a: np.ndarray,
    coords_a: np.ndarray,
    z_b: np.ndarray,
    coords_b: np.ndarray,
    *,
    n_refine: int = 6,
) -> tuple[np.ndarray, float] | None:
    """Endpoint-only atom mapping ``perm`` such that ``coords_b[perm]`` aligns with ``coords_a``."""
    za = np.asarray(z_a, dtype=np.int32)
    zb = np.asarray(z_b, dtype=np.int32)
    if len(za) != len(zb) or sorted(za.tolist()) != sorted(zb.tolist()):
        return None

    ca_c = center_coords(coords_a)
    cb_c = center_coords(coords_b)
    adj_ab = covalent_adjacency(za, ca_c)
    adj_bb = covalent_adjacency(zb, cb_c)
    adj_a = adj_ab.astype(np.float64)
    adj_b = adj_bb.astype(np.float64)
    n = len(za)

    def _wl_feats(z: np.ndarray, adj: np.ndarray) -> np.ndarray:
        f0 = z.astype(np.float64)
        deg = adj.sum(axis=1)
        f1 = adj @ f0
        f2 = adj @ f1
        f3 = adj @ f2
        return np.column_stack([f0, deg, f1 / 10.0, f2 / 50.0, f3 / 250.0])

    fa = _wl_feats(za, adj_a)
    fb = _wl_feats(zb, adj_b)
    heavy_idx = np.where(za > 1)[0]

    def _refine(perm_init: np.ndarray) -> tuple[np.ndarray, float, float]:
        perm = perm_init.copy()
        for step in range(int(n_refine)):
            p_mat = np.zeros((n, n), dtype=np.float64)
            p_mat[np.arange(n), perm] = 1.0
            sim = adj_a @ p_mat @ adj_b.T
            if len(heavy_idx) >= 3:
                cb_al = kabsch_align(cb_c[perm], ca_c)
                inv_p = np.argsort(perm)
                cb_orig_al = cb_al[inv_p]
                d3 = np.linalg.norm(ca_c[:, None, :] - cb_orig_al[None, :, :], axis=-1)
            else:
                d3 = np.zeros((n, n), dtype=np.float64)
            new_perm = perm.copy()
            elems = [e for e in np.unique(za) if (step < 2 and e > 1) or (step >= 2)]
            for elem in elems:
                ia = np.where(za == elem)[0]
                ib = np.where(zb == elem)[0]
                wl_dist = np.linalg.norm(fa[ia, None, :] - fb[None, ib, :], axis=-1)
                w_3d = 0.08 if elem > 1 else 0.15
                cost = -sim[np.ix_(ia, ib)] + 0.04 * wl_dist + w_3d * d3[np.ix_(ia, ib)]
                ri, ci = linear_sum_assignment(cost)
                for r_k, c_k in zip(ri, ci, strict=True):
                    new_perm[ia[r_k]] = ib[c_k]
            perm = new_perm

        if len(heavy_idx) >= 3:
            cb_al_all = kabsch_align(cb_c[perm], ca_c)
            inv_p = np.argsort(perm)
            cb_orig_al = cb_al_all[inv_p]
            for h_par_a in heavy_idx:
                hs_a = [int(j) for j in np.where(adj_ab[h_par_a])[0] if za[j] == 1]
                if len(hs_a) <= 1:
                    continue
                par_b = int(perm[h_par_a])
                hs_b = [int(j) for j in np.where(adj_bb[par_b])[0] if zb[j] == 1]
                if len(hs_b) == len(hs_a) and set(perm[hs_a].tolist()) == set(hs_b):
                    d_sub = np.linalg.norm(
                        ca_c[hs_a, None, :] - cb_orig_al[None, hs_b, :], axis=-1
                    )
                    ri, ci = linear_sum_assignment(d_sub)
                    for r_k, c_k in zip(ri, ci, strict=True):
                        perm[hs_a[r_k]] = hs_b[c_k]

        f1 = bond_graph_f1(adj_ab, adj_bb[np.ix_(perm, perm)])
        rmsd = kabsch_rmsd(ca_c, cb_c[perm])
        return perm, f1, rmsd

    p_wl = np.full(n, -1, dtype=np.int64)
    for elem in np.unique(za):
        ia = np.where(za == elem)[0]
        ib = np.where(zb == elem)[0]
        cost = np.linalg.norm(fa[ia, None, :] - fb[None, ib, :], axis=-1)
        ri, ci = linear_sum_assignment(cost)
        for r_k, c_k in zip(ri, ci, strict=True):
            p_wl[ia[r_k]] = ib[c_k]
    candidates = [_refine(p_wl)]

    if za.tolist() == zb.tolist():
        p_id = np.arange(n, dtype=np.int64)
        candidates.append((p_id, bond_graph_f1(adj_ab, adj_bb), kabsch_rmsd(ca_c, cb_c)))
        candidates.append(_refine(p_id))

    best_f1 = max(c[1] for c in candidates)
    near_best = [c for c in candidates if c[1] >= best_f1 - 0.02]
    best_perm, best_f1_sel, _ = min(near_best, key=lambda c: c[2])
    return best_perm, best_f1_sel


def idpp_midpoint(
    r_coords_ang: np.ndarray,
    p_coords_ang: np.ndarray,
    *,
    n_steps: int = 60,
) -> np.ndarray:
    """Clash-free Image-Dependent Pair Potential (IDPP) midpoint anchor for double-ended ablation."""
    r_c = center_coords(r_coords_ang)
    p_c = center_coords(kabsch_align(p_coords_ang, r_c))
    n_at = r_c.shape[0]
    if n_at < 2:
        return r_c.copy()

    d_r = pairwise_distances(r_c)
    d_p = pairwise_distances(p_c)
    d_target = 0.5 * (d_r + d_p)
    iu = np.triu_indices(n_at, k=1)
    i_idx, j_idx = iu
    dt_pair = d_target[iu]
    w_pair = 1.0 / np.maximum(dt_pair, 0.50) ** 4

    x0 = center_coords(0.5 * (r_c + p_c))
    if min_interatomic_distance(x0) < 0.25:
        rng = np.random.default_rng(0)
        x0 = center_coords(x0 + rng.normal(0.0, 0.05, size=x0.shape))

    def _obj_and_grad(flat: np.ndarray) -> tuple[float, np.ndarray]:
        x = flat.reshape(n_at, 3)
        diff = x[i_idx] - x[j_idx]
        dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 1.0e-12))
        err = dist - dt_pair
        val = 0.5 * float(np.sum(w_pair * err * err))
        coeff = (w_pair * err / dist)[:, None] * diff
        grad = np.zeros_like(x)
        np.add.at(grad, i_idx, coeff)
        np.add.at(grad, j_idx, -coeff)
        return val, grad.ravel()

    res = minimize(
        _obj_and_grad,
        x0.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(n_steps)},
    )
    x_opt = res.x.reshape(n_at, 3)
    return center_coords(kabsch_align(x_opt, x0))


def internal_mw_basis(coords_bohr: np.ndarray, masses_au: np.ndarray) -> np.ndarray:
    """Orthonormal basis ``Q`` of shape ``(3N, d_int)`` orthogonal to rigid translations/rotations."""
    n_at = len(masses_au)
    sqrt_m = np.sqrt(masses_au)
    com = np.sum(masses_au[:, None] * coords_bohr, axis=0) / np.sum(masses_au)
    rc = coords_bohr - com[None, :]

    tr_rot_vecs: list[np.ndarray] = []
    for ax in range(3):
        vec = np.zeros((n_at, 3), dtype=np.float64)
        vec[:, ax] = sqrt_m
        tr_rot_vecs.append(vec.ravel())
    for ax in range(3):
        axis = np.zeros(3, dtype=np.float64)
        axis[ax] = 1.0
        vec = np.cross(rc, axis[None, :]) * sqrt_m[:, None]
        tr_rot_vecs.append(vec.ravel())

    tr_mat = np.column_stack(tr_rot_vecs)
    u_svd, s_svd, _ = np.linalg.svd(tr_mat, full_matrices=True)
    tol = 1.0e-8 * max(float(s_svd[0]), 1.0)
    n_tr = int(np.sum(s_svd > tol))
    return u_svd[:, n_tr:]


def signed_eigenvalues_to_cm1(evals_au: np.ndarray) -> np.ndarray:
    """Convert mass-weighted Hessian eigenvalues (a.u.) to signed frequencies in cm^-1."""
    arr = np.asarray(evals_au, dtype=np.float64)
    return np.sign(arr) * np.sqrt(np.abs(arr)) * AU_TO_CM1


# ---------------------------------------------------------------------------
# Unified [v-] unstable tangent representation (RP^(3N-7)) & M^(±1/2) metric
# ---------------------------------------------------------------------------
# Canonical [v-] is stored and predicted as a unit-norm vector u_mw of shape (N, 3)
# in the Eckart mass-weighted internal subspace:
#   sum_i sqrt(m_i) u_mw[i] = 0
#   sum_i sqrt(m_i) (r_i - r_com) x u_mw[i] = 0
#   ||u_mw||_2 = 1  (sign-equivalent class [u_mw] in RP^(d_int - 1))
# Converting between mass-weighted (Lanczos / Hessian / P-RFO) and Cartesian
# (IRC / Cartesian GAD) requires exact M^(-1/2) and M^(+1/2) scaling plus TR
# projection (e.g. in H-transfer, M^(-1/2) amplifies H displacement by ~3.5x
# relative to C).
MODE_CANONICAL_METRIC: str = "mass_weighted"
_TR_INERTIA_REL_TOL_NP: float = 1.0e-12
_TR_INERTIA_REL_TOL_TORCH: float = 1.0e-10
_ATOMIC_MASS_TABLE_MAX_Z: int = 118


def canonicalize_mode_sign(mode: np.ndarray) -> np.ndarray:
    """Return a copy of ``mode`` with a deterministic sign (largest-magnitude entry >= 0).

    Strictly invariant to ``mode -> -mode`` (bit-exact in IEEE 754 for ``argmax(abs)``).
    """
    arr = np.asarray(mode, dtype=np.float64).copy()
    if arr.size == 0:
        return arr
    flat = arr.ravel()
    idx = int(np.argmax(np.abs(flat)))
    if flat[idx] < 0.0:
        arr = -arr
    return arr


def _project_tr_weighted_np(
    vec: np.ndarray,
    coords: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Orthogonally project ``vec (N, 3)`` out of weighted rigid TR modes.

    Enforces ``sum_i sqrt(w_i) u_i = 0`` and ``sum_i sqrt(w_i) (r_i - r_w) x u_i = 0``
    via the exact 3x3 inertia-tensor pseudoinverse (handles linear molecules and is
    invariant to uniform positive scaling of ``coords`` or ``weights``).
    """
    n_at = int(coords.shape[0])
    if n_at <= 1:
        return np.zeros((n_at, 3), dtype=np.float64)
    w_tot = float(np.sum(weights))
    w_rel = weights / w_tot
    sqrt_w = np.sqrt(w_rel)
    r_com = np.sum(w_rel[:, None] * coords, axis=0, keepdims=True)
    r = coords - r_com
    r2 = np.sum(r * r, axis=-1)
    inertia = (
        float(np.sum(w_rel * r2)) * np.eye(3, dtype=np.float64)
        - np.einsum("n,ni,nj->ij", w_rel, r, r)
    )
    inertia = 0.5 * (inertia + inertia.T)
    evals, evecs = np.linalg.eigh(inertia)
    eig_max = float(evals[-1])
    if eig_max > 1.0e-24:
        tol = _TR_INERTIA_REL_TOL_NP * eig_max
        inv_evals = np.where(evals > tol, 1.0 / np.maximum(evals, 1.0e-30), 0.0)
        inv_i = (evecs * inv_evals[None, :]) @ evecs.T
    else:
        inv_i = None

    u = vec.astype(np.float64, copy=True)
    # Two-pass classical Gram-Schmidt projection removes cancellation when ||u_tr|| >> ||u_int||.
    for _ in range(2):
        t_coeff = np.sum(sqrt_w[:, None] * u, axis=0, keepdims=True)
        u = u - sqrt_w[:, None] * t_coeff
        if inv_i is not None:
            ang_mom = np.sum(sqrt_w[:, None] * np.cross(r, u), axis=0)
            omega = inv_i @ ang_mom
            u = u - sqrt_w[:, None] * np.cross(omega[None, :], r)
    return u


def _validate_mode_inputs_np(
    mode: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    pos = np.asarray(coords_ang, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"coords_ang must have shape (N, 3), got {pos.shape}")
    n_at = int(pos.shape[0])
    arr = np.asarray(mode, dtype=np.float64)
    if arr.shape != (n_at, 3):
        if arr.size == 3 * n_at:
            arr = arr.reshape(n_at, 3)
        else:
            raise ValueError(f"mode shape {arr.shape} is incompatible with n_atoms={n_at}")
    if masses_au is None:
        return arr, pos, None
    m = np.asarray(masses_au, dtype=np.float64).ravel()
    if m.shape != (n_at,):
        raise ValueError(f"masses_au length {m.shape[0]} does not match n_atoms={n_at}")
    if (not np.all(np.isfinite(m))) or np.any(m <= 0.0):
        raise ValueError("masses_au must be finite and strictly positive")
    return arr, pos, m


def _finalize_mode_np(
    vec: np.ndarray,
    *,
    normalize: bool,
    canonicalize_sign: bool,
    eps: float,
) -> np.ndarray:
    if normalize:
        norm = float(np.linalg.norm(vec))
        if (not np.isfinite(norm)) or norm <= eps:
            return np.zeros_like(vec, dtype=np.float64)
        vec = vec / norm
    if canonicalize_sign:
        vec = canonicalize_mode_sign(vec)
    return vec


def project_mode_mw(
    mode_mw: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray,
    *,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    """Project a mode onto the Eckart mass-weighted internal subspace (shape ``(N, 3)``).

    Satisfies ``sum_i sqrt(m_i) u_i = 0`` and ``sum_i sqrt(m_i) (r_i - r_com) x u_i = 0``.
    Leave ``canonicalize_sign=False`` for strict ``+O(3)`` equivariance (including reflections).
    Returns zeros when ``normalize=True`` and the projected norm is ``<= eps`` (e.g. pure TR
    or ``N <= 1``).
    """
    arr, pos, m = _validate_mode_inputs_np(mode_mw, coords_ang, masses_au)
    assert m is not None
    proj = _project_tr_weighted_np(arr, pos, m)
    return _finalize_mode_np(proj, normalize=normalize, canonicalize_sign=canonicalize_sign, eps=eps)


def project_mode_cart(
    mode_cart: np.ndarray,
    coords_ang: np.ndarray,
    *,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    """Project a mode onto the unweighted Cartesian internal subspace (shape ``(N, 3)``).

    Satisfies ``sum_i v_i = 0`` and ``sum_i (r_i - r_mean) x v_i = 0``, matching the subspace
    used by unweighted Cartesian GAD.
    """
    arr, pos, _ = _validate_mode_inputs_np(mode_cart, coords_ang, None)
    unit_w = np.ones(pos.shape[0], dtype=np.float64)
    proj = _project_tr_weighted_np(arr, pos, unit_w)
    return _finalize_mode_np(proj, normalize=normalize, canonicalize_sign=canonicalize_sign, eps=eps)


def mw_mode_to_cart(
    mode_mw: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray,
    *,
    project_cart_tr: bool = True,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    """Convert a mass-weighted mode ``u_mw`` to a Cartesian displacement via ``M^(-1/2)``.

    First projects ``mode_mw`` onto the Eckart MW internal subspace so rigid TR contamination
    cannot leak through ``M^(-1/2)``.
    - ``project_cart_tr=True`` (default): additionally projects out unweighted Cartesian TR
      modes (``P_cart M^(-1/2) u_mw``), matching Cartesian GAD's internal subspace.
    - ``project_cart_tr=False``: retains the Eckart Cartesian displacement
      (``sum_i m_i v_i = 0``, ``sum_i m_i (r_i - r_com) x v_i = 0``), matching normal-mode
      IRC displacements and ``VerificationResult.v1_cart_unit``.
    """
    arr, pos, m = _validate_mode_inputs_np(mode_mw, coords_ang, masses_au)
    assert m is not None
    u_mw = _project_tr_weighted_np(arr, pos, m)
    v_cart = u_mw / np.sqrt(m)[:, None]
    if project_cart_tr:
        v_cart = _project_tr_weighted_np(v_cart, pos, np.ones(pos.shape[0], dtype=np.float64))
    return _finalize_mode_np(v_cart, normalize=normalize, canonicalize_sign=canonicalize_sign, eps=eps)


def cart_mode_to_mw(
    mode_cart: np.ndarray,
    coords_ang: np.ndarray,
    masses_au: np.ndarray,
    *,
    normalize: bool = True,
    canonicalize_sign: bool = False,
    eps: float = 1.0e-12,
) -> np.ndarray:
    """Convert a Cartesian displacement ``v_cart`` to a mass-weighted mode via ``P_mw M^(+1/2)``.

    Exact inverse (up to normalization) of :func:`mw_mode_to_cart` for both
    ``project_cart_tr=True`` and ``project_cart_tr=False``, because ``M^(+1/2)`` maps every
    rigid Cartesian TR mode into the kernel of the Eckart MW projector ``P_mw``.
    """
    arr, pos, m = _validate_mode_inputs_np(mode_cart, coords_ang, masses_au)
    assert m is not None
    u_mw = _project_tr_weighted_np(arr * np.sqrt(m)[:, None], pos, m)
    return _finalize_mode_np(u_mw, normalize=normalize, canonicalize_sign=canonicalize_sign, eps=eps)


def mode_alignment_loss(
    u_pred: np.ndarray,
    u_target: np.ndarray,
    *,
    normalize: bool = True,
    eps: float = 1.0e-12,
) -> float:
    """Sign-invariant projective tangent loss ``L_mode = 1 - <u_pred, u_target>^2`` in ``[0, 1]``.

    Invariant to ``u_pred -> -u_pred``, ``u_target -> -u_target``, and shared ``O(3)``
    rotations/reflections. Returns ``1.0`` when either input has norm ``<= eps``.
    """
    p = np.asarray(u_pred, dtype=np.float64).ravel()
    t = np.asarray(u_target, dtype=np.float64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"u_pred shape {p.shape} does not match u_target shape {t.shape}")
    if p.size == 0:
        return 1.0
    if normalize:
        pn = float(np.linalg.norm(p))
        tn = float(np.linalg.norm(t))
        if (not np.isfinite(pn)) or (not np.isfinite(tn)) or pn <= eps or tn <= eps:
            return 1.0
        cos = float(np.dot(p, t) / (pn * tn))
    else:
        cos = float(np.dot(p, t))
        if not np.isfinite(cos):
            return 1.0
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(max(0.0, 1.0 - cos * cos))


def atomic_masses_au_torch(
    atomic_numbers: Any,
    *,
    mask: Any | None = None,
    dtype: Any | None = None,
) -> Any:
    """Look up atomic masses in electron masses (a.u.) for a Torch tensor of atomic numbers.

    Lazily imports ``torch`` so ``geometry.py`` remains usable in torch-free ``xtbflow-qc``.
    Padded/masked positions (``Z <= 0`` or ``mask == False``) are set to ``1.0`` to prevent
    division-by-zero / ``NaN`` gradients.
    """
    import torch

    out_dtype = dtype if dtype is not None else torch.float32
    table_vals = [1.0] + [
        ATOMIC_MASS_AMU.get(z, float(z) * 2.0) * AMU_TO_ELECTRON_MASS
        for z in range(1, _ATOMIC_MASS_TABLE_MAX_Z + 1)
    ]
    table = torch.tensor(table_vals, device=atomic_numbers.device, dtype=out_dtype)
    z_idx = atomic_numbers.to(torch.long).clamp(0, _ATOMIC_MASS_TABLE_MAX_Z)
    masses = table[z_idx]
    if mask is not None:
        masses = torch.where(mask.to(torch.bool), masses, torch.ones_like(masses))
    return masses


def project_mode_tr_torch(
    mode: Any,
    coords: Any,
    *,
    masses: Any | None = None,
    mask: Any | None = None,
    normalize: bool = True,
    detach_frame: bool = True,
    eps: float = 1.0e-12,
) -> Any:
    """Batched differentiable TR projection for ``mode, coords`` of shape ``(..., N, 3)``.

    - When ``masses`` (shape ``(..., N)``) is provided, applies Eckart mass-weighted TR
      projection (``sum_i sqrt(m_i) u_i = 0``, ``sum_i sqrt(m_i) (r_i - r_com) x u_i = 0``).
    - When ``masses is None``, applies unweighted Cartesian TR projection.
    - When ``detach_frame=True`` (default), the 3x3 inertia-tensor pseudoinverse is built in
      ``float64`` inside ``torch.no_grad()`` so degenerate inertia tensors (linear molecules,
      spherical tops) never produce ``NaN`` gradients.
    - Strictly ``+O(3)``-equivariant (including reflections) and translation-invariant.
    """
    import torch

    dtype = mode.dtype
    device = mode.device
    m_bool = (
        mask.to(dtype=torch.bool, device=device)
        if mask is not None
        else torch.ones(mode.shape[:-1], dtype=torch.bool, device=device)
    )
    m_bool_3 = m_bool[..., None]

    pos_src = coords.detach() if detach_frame else coords
    if masses is None:
        w_src = m_bool.to(torch.float64)
    else:
        w_raw = masses.detach() if detach_frame else masses
        w_src = torch.where(m_bool, w_raw.to(torch.float64).clamp_min(1.0e-30), torch.zeros_like(w_raw, dtype=torch.float64))

    def _build_frame(
        pos_in: Any, w_in: Any
    ) -> tuple[Any, Any, Any]:
        pos64 = torch.where(m_bool_3, pos_in.to(torch.float64), torch.zeros_like(pos_in, dtype=torch.float64))
        w_tot = w_in.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)
        w_rel = torch.where(m_bool, w_in / w_tot, torch.zeros_like(w_in))
        sqrt_w = torch.where(
            m_bool,
            torch.sqrt(w_rel.clamp_min(1.0e-30)),
            torch.zeros_like(w_rel),
        )
        r_com = (w_rel[..., None] * pos64).sum(dim=-2, keepdim=True)
        r_rel = torch.where(m_bool_3, pos64 - r_com, torch.zeros_like(pos64))
        r2 = (r_rel * r_rel).sum(dim=-1)
        eye3 = torch.eye(3, device=device, dtype=torch.float64)
        trace_part = (w_rel * r2).sum(dim=-1)[..., None, None] * eye3
        outer_part = torch.einsum("...n,...ni,...nj->...ij", w_rel, r_rel, r_rel)
        inertia = 0.5 * ((trace_part - outer_part) + (trace_part - outer_part).transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(inertia)
        eig_max = evals[..., -1:]
        tol = _TR_INERTIA_REL_TOL_TORCH * eig_max
        keep = (evals > tol) & (eig_max > 1.0e-24)
        inv_evals = torch.where(keep, 1.0 / evals.clamp_min(1.0e-30), torch.zeros_like(evals))
        inv_i = torch.einsum("...ij,...j,...kj->...ik", evecs, inv_evals, evecs)
        return sqrt_w.to(dtype)[..., None], r_rel.to(dtype), inv_i.to(dtype)

    if detach_frame:
        with torch.no_grad():
            sqrt_w, r_rel, inv_i = _build_frame(pos_src, w_src)
    else:
        sqrt_w, r_rel, inv_i = _build_frame(pos_src, w_src)

    zeros_u = torch.zeros_like(mode)
    u = torch.where(m_bool_3, mode, zeros_u)
    for _ in range(2):
        t_coeff = (sqrt_w * u).sum(dim=-2, keepdim=True)
        u = torch.where(m_bool_3, u - sqrt_w * t_coeff, zeros_u)
        ang_mom = (sqrt_w * torch.cross(r_rel, u, dim=-1)).sum(dim=-2)
        omega = torch.einsum("...ij,...j->...i", inv_i, ang_mom)
        omega_exp = omega.unsqueeze(-2).expand_as(r_rel)
        u = torch.where(m_bool_3, u - sqrt_w * torch.cross(omega_exp, r_rel, dim=-1), zeros_u)

    if normalize:
        sq = (u * u).sum(dim=(-2, -1), keepdim=True)
        eps2 = float(eps) * float(eps)
        norm = torch.sqrt(sq + eps2)
        u = torch.where(sq > eps2, u / norm, zeros_u)
    return torch.where(m_bool_3, u, zeros_u)


def mw_mode_to_cart_torch(
    mode_mw: Any,
    coords: Any,
    masses: Any,
    *,
    mask: Any | None = None,
    project_cart_tr: bool = True,
    normalize: bool = True,
    detach_frame: bool = True,
    eps: float = 1.0e-12,
) -> Any:
    """Batched Torch counterpart of :func:`mw_mode_to_cart` for ``(..., N, 3)`` tensors."""
    import torch

    u_mw = project_mode_tr_torch(
        mode_mw, coords, masses=masses, mask=mask, normalize=False, detach_frame=detach_frame, eps=eps
    )
    m_bool = (
        mask.to(dtype=torch.bool, device=mode_mw.device)
        if mask is not None
        else torch.ones(mode_mw.shape[:-1], dtype=torch.bool, device=mode_mw.device)
    )
    m_safe = torch.where(m_bool, masses.to(mode_mw.dtype).clamp_min(1.0e-30), torch.ones_like(masses, dtype=mode_mw.dtype))
    v_cart = u_mw / torch.sqrt(m_safe)[..., None]
    if project_cart_tr:
        return project_mode_tr_torch(
            v_cart, coords, masses=None, mask=mask, normalize=normalize, detach_frame=detach_frame, eps=eps
        )
    m_bool_3 = m_bool[..., None]
    zeros_v = torch.zeros_like(v_cart)
    v_cart = torch.where(m_bool_3, v_cart, zeros_v)
    if normalize:
        sq = (v_cart * v_cart).sum(dim=(-2, -1), keepdim=True)
        eps2 = float(eps) * float(eps)
        norm = torch.sqrt(sq + eps2)
        v_cart = torch.where(sq > eps2, v_cart / norm, zeros_v)
    return torch.where(m_bool_3, v_cart, zeros_v)


def cart_mode_to_mw_torch(
    mode_cart: Any,
    coords: Any,
    masses: Any,
    *,
    mask: Any | None = None,
    normalize: bool = True,
    detach_frame: bool = True,
    eps: float = 1.0e-12,
) -> Any:
    """Batched Torch counterpart of :func:`cart_mode_to_mw` for ``(..., N, 3)`` tensors."""
    import torch

    m_bool = (
        mask.to(dtype=torch.bool, device=mode_cart.device)
        if mask is not None
        else torch.ones(mode_cart.shape[:-1], dtype=torch.bool, device=mode_cart.device)
    )
    m_safe = torch.where(m_bool, masses.to(mode_cart.dtype).clamp_min(1.0e-30), torch.ones_like(masses, dtype=mode_cart.dtype))
    mc_safe = torch.where(m_bool[..., None], mode_cart, torch.zeros_like(mode_cart))
    u_mw = mc_safe * torch.sqrt(m_safe)[..., None]
    return project_mode_tr_torch(
        u_mw, coords, masses=masses, mask=mask, normalize=normalize, detach_frame=detach_frame, eps=eps
    )


def mode_alignment_loss_torch(
    u_pred: Any,
    u_target: Any,
    mask: Any | None = None,
    *,
    valid_mask: Any | None = None,
    normalize: bool = True,
    reduction: str = "mean",
    eps: float = 1.0e-12,
) -> Any:
    """Batched sign-invariant projective loss ``1 - <u_pred, u_target>^2`` (``NaN``-free).

    ``u_pred`` and ``u_target`` have shape ``(..., N, 3)`` in the same metric (canonical:
    ``mass_weighted``). Optional ``mask`` has shape ``(..., N)``; optional ``valid_mask`` has
    shape ``(...)`` marking samples that carry a valid tangent target.
    ``reduction`` is ``"mean"`` or ``"none"``.
    """
    import torch

    if reduction not in {"mean", "none"}:
        raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean' or 'none'")
    dtype = u_pred.dtype
    p = u_pred
    t = u_target.to(device=u_pred.device, dtype=dtype)
    if mask is not None:
        m_bool_3 = mask.to(device=u_pred.device, dtype=torch.bool)[..., None]
        p = torch.where(m_bool_3, p, torch.zeros_like(p))
        t = torch.where(m_bool_3, t, torch.zeros_like(t))
    vm_bool: Any | None = None
    if valid_mask is not None:
        vm_bool = valid_mask.to(device=u_pred.device, dtype=torch.bool)
        vm_3 = vm_bool[..., None, None]
        p = torch.where(vm_3, p, torch.zeros_like(p))
        t = torch.where(vm_3, t, torch.zeros_like(t))
    dot = (p * t).sum(dim=(-2, -1))
    if normalize:
        eps2 = float(eps) * float(eps)
        p_sq = (p * p).sum(dim=(-2, -1))
        t_sq = (t * t).sum(dim=(-2, -1))
        denom = torch.sqrt(p_sq + eps2) * torch.sqrt(t_sq + eps2)
        both_pos = (p_sq > eps2) & (t_sq > eps2)
        cos = torch.where(both_pos, dot / denom, torch.zeros_like(dot))
    else:
        cos = dot
    cos = cos.clamp(-1.0, 1.0)
    per_item = (1.0 - cos * cos).clamp(0.0, 1.0)

    if vm_bool is not None:
        per_item = torch.where(vm_bool, per_item, torch.zeros_like(per_item))
        if reduction == "none":
            return per_item
        denom_v = vm_bool.to(dtype).sum()
        return per_item.sum() / denom_v.clamp_min(1.0)

    if reduction == "none":
        return per_item
    return per_item.mean()
