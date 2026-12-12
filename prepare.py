"""Build a paired cache from a ModelNet-style OFF directory.

Every cached object holds the raw surface samples and spectral inputs derived from
the same object. Two Laplacian sources are available:

- points (default for ModelNet40): the Sharp-Crane robust Laplacian of the sampled
  points themselves (``points``), or the unweighted graph Laplacian with the same
  neighbors (``points-graph``). Raw, coefficient and reconstruction inputs then
  describe exactly the same point set.
- mesh: ``graph`` (L = D - A), ``cotan`` or ``robust`` on the mesh vertices. Use it
  for clean manifold meshes; most ModelNet40 meshes are triangle soups with hundreds
  of disconnected pieces.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

import cache
import spectral

POINT_LAPLACIANS = ("points", "points-graph")
GEOMETRIC = ("cotan", "robust", "points")  # unit-area eigenvalues: invariant features are meaningful


def read_mesh(path):
    mesh = trimesh.load_mesh(path, process=False)
    xyz, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if not len(faces) or not np.isfinite(xyz).all():
        raise ValueError("mesh has no faces or has nonfinite vertices")
    if faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("face references a nonexistent vertex")

    # Weld exactly equal vertices, drop zero-area faces, and discard unused vertices.
    xyz, inverse = np.unique(xyz, axis=0, return_inverse=True)
    faces = inverse.ravel()[faces]
    triangles = xyz[faces]
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    faces = faces[area > 0]
    used, indices = np.unique(faces, return_inverse=True)
    if not len(used):
        raise ValueError("mesh has no nondegenerate triangles")
    xyz = xyz[used]
    faces = indices.reshape(-1, 3)
    xyz = xyz - (xyz.max(axis=0) + xyz.min(axis=0)) / 2
    xyz = xyz / np.linalg.norm(xyz, axis=1).max()
    return xyz, faces


def surface_samples(xyz, faces, count, rng):
    """Area-uniform samples: the selected faces (count, 3) and barycentric weights (count, 3)."""
    triangles = xyz[faces]
    weights = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    chosen = rng.choice(len(faces), count, p=weights / weights.sum())
    s, t = rng.random((2, count))
    s = np.sqrt(s)
    weights = np.stack([1 - s, s * (1 - t), s * t], axis=1)
    return faces[chosen], weights


def face_normals(xyz, selected):
    n = np.cross(xyz[selected[:, 1]] - xyz[selected[:, 0]], xyz[selected[:, 2]] - xyz[selected[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def spectrum(X, C, M, k, rng, features):
    """Eigenpairs of C phi = lam M phi and the coefficients of X (rows = vertices or points).

    Returns stored coefficients (k, 3, RMS units), unscaled projections, the basis,
    per-component offsets, positive eigenvalues (k,), the component count and the
    invariant feature dict (or None)."""
    ncomp, labels = connected_components(C != 0, directed=False)
    # Each connected component has a constant mode. Its M-weighted mean carries
    # the component's position, so keep it as an offset.
    mass = np.bincount(labels, weights=M)
    means = np.stack([np.bincount(labels, weights=M * X[:, j]) for j in range(3)], axis=1)
    offsets = (means / mass[:, None])[labels]
    coeff, lam = np.zeros((k, 3)), np.zeros(k)
    basis, projection, extra = np.zeros((len(X), 0)), np.zeros((0, 3)), None
    modes = min(k, len(X) - ncomp)
    if modes > 0:
        values, vectors = spectral.eigenpairs(C, M, modes + ncomp, rng)
        basis = vectors[:, ncomp:]
        projection = spectral.spectral_coeffs(X - offsets, M, basis)
        # Resolve individual sign ambiguity via the largest coordinate projection.
        pivot = np.argmax(np.abs(projection), axis=1)
        sign = np.where(projection[np.arange(modes), pivot] < 0, -1.0, 1.0)
        basis *= sign
        projection *= sign[:, None]
        coeff[:modes] = projection
        lam[:modes] = values[ncomp:]
        if features:
            extra = spectral.invariant_features(values, vectors, M, projection, ncomp, k)
    # Divide by sqrt(sum M) so coefficients have RMS rather than total-energy units
    # (sqrt(count) for unweighted Laplacians, 1 for unit-area geometric ones).
    return coeff / np.sqrt(M.sum()), projection, basis, offsets, lam, ncomp, extra


def perturbation(spec):
    """Parse independent sampling perturbations or a paired rotation seed."""
    kind, _, value = spec.partition(":")
    if kind not in ("none", "rotate", "paired-rotate", "noise", "holes") or (kind in ("paired-rotate", "noise", "holes")) != bool(value):
        raise ValueError(f"unknown perturbation {spec!r}; use none, rotate, noise:<sigma> or holes:<radius>")
    return kind, float(value) if value else 0.0


def process(task):
    index, path, relative, split, label, args = task
    seed = int.from_bytes(hashlib.sha256(relative.encode()).digest()[:8], "little")
    rng = np.random.default_rng([args.seed, seed])
    kind, amount = perturbation(args.perturb)
    try:
        start = time.perf_counter()
        xyz, faces = read_mesh(path)
        load_seconds = time.perf_counter() - start
        start = time.perf_counter()
        if kind == "rotate":
            xyz = xyz @ Rotation.random(random_state=rng.integers(2**32)).as_matrix().T
        # Holes: oversample, then drop every sample within `amount` of a random sample.
        count = args.points * (4 if kind == "holes" else 1)
        selected, weights = surface_samples(xyz, faces, count, rng)
        if kind == "holes":
            raw = np.einsum("pi,pij->pj", weights, xyz[selected])
            keep = np.linalg.norm(raw - raw[rng.integers(count)], axis=1) > amount
            if keep.sum() < args.points:
                raise ValueError("hole removed too much of the surface")
            keep = np.flatnonzero(keep)[:args.points]
            selected, weights = selected[keep], weights[keep]
        raw = np.einsum("pi,pij->pj", weights, xyz[selected])
        if kind == "noise":
            raw = raw + amount * rng.standard_normal(raw.shape)
        samples = {"raw": raw, "normal": face_normals(xyz, selected)}
        if kind == "paired-rotate":
            rotation_seed = np.random.default_rng([int(amount), seed])
            matrix = Rotation.random(random_state=rotation_seed).as_matrix()
            samples = {name: array @ matrix.T for name, array in samples.items()}
            raw = samples["raw"]
        sample_seconds = time.perf_counter() - start

        start = time.perf_counter()
        k = max(args.k)
        if args.laplacian in POINT_LAPLACIANS:
            X = raw
            C, M = spectral.point_cloud_laplacian(raw)
        else:
            X = xyz
            if args.laplacian == "graph":
                C, M = spectral.graph_laplacian(len(xyz), faces)
            else:
                build = spectral.cotan_laplacian if args.laplacian == "cotan" else spectral.robust_laplacian
                C, M = build(xyz, faces)
        if args.laplacian == "points-graph":
            C, M = spectral.unweighted_like(C), np.ones(len(X))
        elif args.laplacian != "graph":
            # Stiffness is scale-free in 2D; dividing the areas by the total area gives the
            # spectrum of the unit-area surface.
            M = M / M.sum()
        coeff, projection, basis, offsets, lam, ncomp, extra = spectrum(
            X, C, M, k, rng, args.laplacian in GEOMETRIC or args.laplacian == "points-graph",
        )
        samples.update(coeff=coeff, eigenvalues=lam, **(extra or {}))
        errors = {}
        for kk in args.k:
            recon = offsets + basis[:, :kk] @ projection[:kk]
            if args.laplacian not in POINT_LAPLACIANS:
                recon = np.einsum("pi,pij->pj", weights, recon[selected])
            samples[f"recon_{kk}"] = recon
            errors[str(kk)] = float(np.sqrt(np.mean(np.sum((raw - recon) ** 2, axis=1))))
        spectral_seconds = time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001 - one bad mesh must not stop a 12k-mesh run
        return index, None, {"mesh": relative, "error": f"{type(exc).__name__}: {exc}"}, None
    samples = {name: a.astype(np.float32) for name, a in samples.items()}
    return index, {
        "mesh": relative, "split": split, "label": label,
        "vertices": len(xyz), "faces": len(faces), "components": int(ncomp),
        "available_modes": basis.shape[1], "load_seconds": load_seconds,
        "sample_seconds": sample_seconds, "spectral_seconds": spectral_seconds,
        "reconstruction_rmse": errors,
    }, None, samples


def prepare(args):
    if min(args.points, *args.k) < 1 or len(set(args.k)) != len(args.k):
        raise ValueError("use positive point counts and distinct positive k values")
    if args.limit_per_class is not None and args.limit_per_class < 1:
        raise ValueError("limit per class must be positive")
    perturbation(args.perturb)
    if args.out.exists():
        raise FileExistsError(f"choose a new cache directory: {args.out}")
    classes = sorted(p.name for p in args.root.iterdir() if (p / "train").is_dir())
    if len(classes) < 2:
        raise ValueError("expected <root>/<class>/{train,test}/*.off for at least two classes")
    tasks = []
    for label, category in enumerate(classes):
        for split in args.splits:
            # Skip macOS AppleDouble files (._name.off) on external drives.
            files = sorted(p for p in (args.root / category / split).glob("*.off") if not p.name.startswith("._"))
            if args.limit_per_class:
                files = files[:args.limit_per_class]
            for path in files:
                tasks.append((len(tasks), path, path.relative_to(args.root).as_posix(), split, label, args))
    args.out.mkdir(parents=True)
    start = time.perf_counter()
    records, arrays, failures = [None] * len(tasks), [None] * len(tasks), []
    with Pool(args.workers) as pool:
        for done, (index, record, failure, samples) in enumerate(pool.imap_unordered(process, tasks, chunksize=4), 1):
            records[index], arrays[index] = record, samples
            if failure:
                failures.append(failure)
                print(f"Skipping {failure['mesh']}: {failure['error']}", flush=True)
            if done % 500 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} processed, {time.perf_counter() - start:.0f}s", flush=True)
    kept = [i for i, r in enumerate(records) if r is not None]
    for row, i in enumerate(kept):
        records[i]["index"] = row
    if kept:
        cache.save_stacked(args.out / "arrays", [arrays[i] for i in kept])
    manifest = {
        "classes": classes, "points": args.points, "k": sorted(args.k), "seed": args.seed,
        "limit_per_class": args.limit_per_class, "laplacian": args.laplacian,
        "perturb": args.perturb, "splits": args.splits, "workers": args.workers,
        "records": [records[i] for i in kept], "failures": failures,
        "wall_seconds": time.perf_counter() - start,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Cached {len(manifest['records'])} meshes with {len(failures)} failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--k", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int)
    parser.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--laplacian", choices=["points", "points-graph", "graph", "cotan", "robust"], default="points",
        help="points: robust Laplacian of the samples; points-graph: same neighbors, unit weights; "
        "graph/cotan/robust: built on the mesh vertices",
    )
    parser.add_argument(
        "--perturb", default="none",
        help="robustness test sets: none, rotate, noise:<sigma>, holes:<radius> (unit-sphere units)",
    )
    prepare(parser.parse_args())
