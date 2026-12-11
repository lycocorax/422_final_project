"""Spectral operators and shape features for triangle meshes.

Conventions (see PLAN.md, section 4):
- Laplacians are returned as a stiffness matrix C (sparse, PSD) and lumped
  vertex areas M (n,). The generalized eigenproblem is C phi = lam M phi and
  eigenvectors satisfy phi^T diag(M) phi = I.
- Intrinsic features (eigenvalues, heat trace, HKS) assume the mesh was scaled
  to unit total area, so lam_k ~ 4 pi k (Weyl's law) for every shape. The fixed
  heat times and energy bands below rely on that scale.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.sparse.csgraph import connected_components


def mesh_area(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()


def scale_to_unit_area(V, F):
    return V / np.sqrt(mesh_area(V, F))


def cotan_laplacian(V, F):
    """Cotangent stiffness matrix C and lumped (barycentric) vertex areas M."""
    n = len(V)
    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    v0, v1, v2 = V[i0], V[i1], V[i2]

    def cot(a, b, c):  # cotangent of the angle at a
        u, w = b - a, c - a
        return (u * w).sum(1) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-12)

    c0, c1, c2 = cot(v0, v1, v2), cot(v1, v2, v0), cot(v2, v0, v1)
    # The angle at vertex 0 weights the opposite edge (1, 2), and so on.
    I = np.concatenate([i1, i2, i2, i0, i0, i1])
    J = np.concatenate([i2, i1, i0, i2, i1, i0])
    W = 0.5 * np.concatenate([c0, c0, c1, c1, c2, c2])
    Wm = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    C = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    M = np.bincount(F.ravel(), weights=np.repeat(area / 3, 3), minlength=n)
    return C.tocsc(), M


def robust_laplacian(V, F):
    """Sharp and Crane (2020) intrinsic-Delaunay Laplacian; tolerates nonmanifold meshes."""
    import robust_laplacian as rl

    C, M = rl.mesh_laplacian(np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int64))
    return sp.csc_matrix(C), np.asarray(M.diagonal()).ravel()


def graph_laplacian(n, F):
    """Connectivity-only Laplacian L = D - A with unit vertex weights."""
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    src, dst = edges.T
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[src, dst], np.r_[dst, src])), shape=(n, n)).tocsr()
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc(), np.ones(n)


def components(n, F):
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    graph = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)


def eigenpairs(C, M, count, rng=None):
    """Smallest `count` generalized eigenpairs, sorted, M-orthonormal."""
    n = C.shape[0]
    if n <= max(256, 2 * count):
        # Dense path for small meshes. Solve the symmetric problem M^-1/2 C M^-1/2.
        s = 1 / np.sqrt(M)
        vals, vecs = np.linalg.eigh(s[:, None] * C.toarray() * s[None, :])
        vals, vecs = vals[:count], s[:, None] * vecs[:, :count]
    else:
        v0 = None if rng is None else rng.standard_normal(n)
        # Shift slightly below zero so the factorization of C - sigma M is nonsingular.
        sigma = -1e-6 * (C.diagonal().mean() / M.mean())
        vals, vecs = sla.eigsh(C, k=count, M=sp.diags(M).tocsc(), sigma=sigma, which="LM", v0=v0)
        o = np.argsort(vals)
        vals, vecs = vals[o], vecs[:, o]
    return np.maximum(vals, 0.0), vecs


def canonical_signs(phi, M):
    """Flip each pattern so its area-weighted skewness is positive (unstable on symmetric shapes)."""
    s = np.sign((M[:, None] * phi**3).sum(0))
    s[s == 0] = 1
    return phi * s


def spectral_coeffs(X, M, phi):
    """Karni-Gotsman coefficients phi^T M X, shape (modes, 3)."""
    return phi.T @ (M[:, None] * X)


def weyl_times(k, n_times=16):
    """Fixed log-spaced heat times for unit-area meshes truncated at k modes.

    Uses lam_j ~ 4 pi j. The smallest time keeps exp(-lam_k t) <= 1e-4 so the
    truncation error stays small; the largest reaches the first modes."""
    lo = 4 * np.log(10) / (4 * np.pi * k)
    hi = 4 * np.log(10) / (4 * np.pi)
    return np.geomspace(lo, hi, n_times)


def weyl_band_edges(k, n_bands=16):
    """Fixed eigenvalue band edges for unit-area meshes, spaced by approximate mode index."""
    return 4 * np.pi * np.geomspace(1.5, k, n_bands - 1)


def hks(lam, phi, times):
    """Heat kernel signature, (n_vertices, n_times). Include the zero modes in lam/phi."""
    return (phi**2) @ np.exp(-np.outer(lam, times))


def heat_trace(lam, times):
    return np.exp(-np.outer(times, lam)).sum(1)


def band_energy(lam, coeffs, edges):
    """Coefficient energy summed within eigenvalue bands, normalized to sum 1."""
    E = (coeffs**2).sum(1)
    out = np.bincount(np.digitize(lam, edges), weights=E, minlength=len(edges) + 1)
    return out / max(out.sum(), 1e-30)


def invariant_features(lam_all, phi_all, M, coeffs, ncomp, k, n_times=16, n_bands=16):
    """Rotation- and sign-invariant shape vectors for a unit-area mesh.

    lam_all/phi_all include the ncomp zero modes; coeffs are for the positive modes.
    Returns a dict of fixed-length float vectors (zero-padded where modes are missing)."""
    lam = lam_all[ncomp:]
    times = weyl_times(k, n_times)
    dna = np.zeros(k)
    dna[:len(lam)] = np.log(np.maximum(lam[:k], 1e-12))
    h = np.log(np.maximum(hks(lam_all, phi_all, times), 1e-30))
    w = M / M.sum()
    mean = w @ h
    std = np.sqrt(np.maximum(w @ (h - mean) ** 2, 0))
    return {
        "shape_dna": dna,
        "heat_trace": np.log(heat_trace(lam_all, times)),
        "hks": np.concatenate([mean, std, h.max(0)]),
        "band_energy": band_energy(lam[:len(coeffs)], coeffs, weyl_band_edges(k, n_bands)),
    }


def point_cloud_laplacian(P):
    """Sharp and Crane robust Laplacian of a point cloud (local Delaunay triangulations)."""
    import robust_laplacian as rl

    C, M = rl.point_cloud_laplacian(np.ascontiguousarray(P, dtype=np.float64))
    return sp.csc_matrix(C), np.asarray(M.diagonal()).ravel()


def point_sweep_features(points, mode_counts, groups, rng, solve_budget):
    """Build the weighted mode-sweep inputs from one fixed-budget eigensolve."""
    stiffness, mass = point_cloud_laplacian(points)
    mass = mass / mass.sum()
    ncomp, labels = connected_components(stiffness != 0, directed=False)
    values, vectors = eigenpairs(stiffness, mass, solve_budget + ncomp, rng)
    features = {"eigenvalues": values[ncomp:].astype(np.float32)}
    if "coeff" in groups:
        area = np.bincount(labels, weights=mass)
        offsets = np.stack([np.bincount(labels, weights=mass * col) for col in points.T], axis=1)
        centered = points - (offsets / area[:, None])[labels]
        coeff = spectral_coeffs(centered, mass, vectors[:, ncomp:])
        pivot = np.argmax(np.abs(coeff), axis=1)
        signs = np.where(coeff[np.arange(len(coeff)), pivot] < 0, -1, 1)
        features["coeff"] = (coeff * signs[:, None] / np.sqrt(mass.sum())).astype(np.float32)
    by_mode = {}
    for k in mode_counts:
        lam = values[:k + ncomp]
        sample = {name: field[:k] for name, field in features.items()}
        if "dna" in groups:
            sample["shape_dna"] = np.log(np.maximum(lam[ncomp:], 1e-12)).astype(np.float32)
        if "heat" in groups or "hks" in groups:
            times = weyl_times(k)
            if "heat" in groups:
                sample["heat_trace"] = np.log(heat_trace(lam, times)).astype(np.float32)
            if "hks" in groups:
                h = np.log(np.maximum(hks(lam, vectors[:, :k + ncomp], times), 1e-30))
                mean = mass @ h
                std = np.sqrt(np.maximum(mass @ (h * h) - mean**2, 0))
                sample["hks"] = np.concatenate((mean, std, h.max(0))).astype(np.float32)
        by_mode[k] = sample
    return by_mode


def unweighted_like(C):
    """Connectivity-only Laplacian D - A with the off-diagonal sparsity pattern of C."""
    A = C.tocoo()
    keep = A.row != A.col
    A = sp.coo_matrix((np.ones(keep.sum()), (A.row[keep], A.col[keep])), shape=C.shape).tocsr()
    A = ((A + A.T) > 0).astype(float)
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()
