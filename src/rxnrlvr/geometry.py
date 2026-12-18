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
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 22: "Ti", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni",
    29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr",
    42: "Mo", 44: "Ru", 45: "Rh", 46: "Pd", 53: "I", 77: "Ir", 78: "Pt", 79: "Au",
}
SYMBOL_TO_Z: dict[str, int] = {sym: z for z, sym in Z_TO_SYMBOL.items()}

ATOMIC_MASS_AMU: dict[int, float] = {
    1: 1.007825, 2: 4.002602, 5: 10.811, 6: 12.0, 7: 14.003074, 8: 15.994915, 9: 18.998403,
    11: 22.989769, 12: 24.305, 13: 26.981538, 14: 27.976927, 15: 30.973762, 16: 31.972071,
    17: 34.968853, 26: 55.845, 27: 58.933, 28: 58.693, 29: 63.546, 30: 65.38,
    33: 74.921595, 34: 78.971, 35: 78.918338, 44: 101.07, 45: 102.9055, 46: 106.42,
    53: 126.90447, 77: 192.217, 78: 195.084,
}

# Pyykkö single-bond covalent radii (Ångström).
COVALENT_RADII_ANG: dict[int, float] = {
    1: 0.32, 3: 1.33, 4: 1.02, 5: 0.85, 6: 0.75, 7: 0.71, 8: 0.63, 9: 0.64,
    11: 1.55, 12: 1.39, 13: 1.26, 14: 1.16, 15: 1.11, 16: 1.03, 17: 0.99,
    26: 1.16, 27: 1.11, 28: 1.10, 29: 1.12, 30: 1.18, 33: 1.21, 34: 1.16,
    35: 1.14, 44: 1.25, 45: 1.25, 46: 1.20, 53: 1.33, 77: 1.22, 78: 1.23,
}

VALENCE_ELECTRONS: dict[int, int] = {
    1: 1, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7,
    33: 5, 34: 6, 35: 7, 53: 7,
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


def canonical_graph_key(
    z: np.ndarray,
    adj: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
) -> tuple[str, str]:
    """Permutation-invariant canonical key and display string for a connectivity graph."""
    z_arr = np.asarray(z, dtype=np.int32)
    a = (np.asarray(adj) > 0).astype(np.int8)
    np.fill_diagonal(a, 0)
    display = ""
    try:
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
        display = Chem.MolToSmiles(mol.GetMol(), canonical=True)
    except Exception:
        n = len(z_arr)
        colors = [f"{int(z_arr[i])}:{int(a[i].sum())}" for i in range(n)]
        for _ in range(3):
            next_colors = []
            for i in range(n):
                nbrs = sorted(colors[j] for j in range(n) if a[i, j] > 0)
                h = hashlib.sha256(f"{colors[i]}|{','.join(nbrs)}".encode("utf-8")).hexdigest()[:12]
                next_colors.append(h)
            colors = next_colors
        display = "WL3:" + ",".join(sorted(colors))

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


def canonical_channel_key(
    z: np.ndarray,
    adj_r: np.ndarray,
    adj_p: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
) -> tuple[str, str]:
    """Canonical channel key ``canon(G_P, delta_bonds)`` for single-ended deduplication."""
    z_arr = np.asarray(z, dtype=np.int32)
    ar = np.asarray(adj_r, dtype=bool)
    ap = np.asarray(adj_p, dtype=bool)
    g_key, g_disp = canonical_graph_key(z_arr, ap, charge=charge, uhf=uhf)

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
    digest = hashlib.sha256(f"{g_key}|{delta_sig}".encode("utf-8")).hexdigest()[:16]
    return f"chan_{digest}", f"{g_disp} [{delta_sig}]"


def approximate_be_from_graph(
    z: np.ndarray,
    adj: np.ndarray,
    *,
    charge: float = 0.0,
    uhf: int = 0,
) -> np.ndarray:
    """Symmetric conserved BE matrix from covalent adjacency with exact valence-electron sum."""
    z_arr = np.asarray(z, dtype=np.int32)
    n = len(z_arr)
    a = (np.asarray(adj) > 0).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    b_mat = 0.5 * (a + a.T)
    diag = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ve = float(VALENCE_ELECTRONS.get(int(z_arr[i]), 4))
        diag[i] = max(0.0, ve - float(b_mat[i].sum()))
    target_e = sum(float(VALENCE_ELECTRONS.get(int(zi), 4)) for zi in z_arr) - float(charge)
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
