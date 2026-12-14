"""Geometric, vibrational, graph-canonical, and BE-guided seed utilities for rxnrlvr.

Unit conventions:
- Public coordinates default to Ångström unless explicitly suffixed with ``_bohr``.
- Internal mass-weighted vibrational bases operate in atomic units (bohr and electron
  masses) so Hessian eigenvalues convert directly to signed frequencies in cm^-1.
"""
from __future__ import annotations

import hashlib
from collections import deque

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
