"""Build a paired cache from a ModelNet-style OFF directory."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def read_mesh(path):
    mesh = trimesh.load_mesh(path, process=False)
    xyz, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if not len(faces) or not np.isfinite(xyz).all():
        raise ValueError("mesh has no faces or has nonfinite vertices")
    if faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("face references a nonexistent vertex")

    # Weld exactly equal vertices, drop zero-area faces, and discard unused vertices.
    xyz, inverse = np.unique(xyz, axis=0, return_inverse=True)
    faces = inverse[faces]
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
    triangles = xyz[faces]
    weights = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    selected = faces[rng.choice(len(faces), count, p=weights / weights.sum())]
    s, t = rng.random((2, count))
    s = np.sqrt(s)
    weights = np.stack([1 - s, s * (1 - t), s * t], axis=1)
    return selected, weights


def spectrum(xyz, faces, k, rng):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    src, dst = edges.T
    graph = coo_matrix(
        (np.ones(2 * len(edges)), (np.r_[src, dst], np.r_[dst, src])),
        shape=(len(xyz), len(xyz)),
    ).tocsr()
    components, labels = connected_components(graph, directed=False)
    # Keep every component. Its constant mode carries its position in the mesh.
    constants = np.zeros((components, 3))
    np.add.at(constants, labels, xyz)
    sizes = np.bincount(labels)
    offsets = constants[labels] / sizes[labels, None]
    coeff = np.zeros((k, 3))
    basis = np.zeros((len(xyz), 0))
    modes = min(k, len(xyz) - components)
    if modes:
        laplacian = diags(graph.sum(axis=1).A1) - graph
        if len(xyz) <= max(256, 2 * (modes + components)):
            values, vectors = np.linalg.eigh(laplacian.toarray())
        else:
            # A slight diagonal shift avoids singular factorization at zero.
            values, vectors = eigsh(
                laplacian + 1e-6 * eye(len(xyz), format="csr"),
                k=modes + components, sigma=0, which="LM",
                v0=rng.standard_normal(len(xyz)),
            )
        order = np.argsort(values)
        basis = vectors[:, order[components:components + modes]]
        projection = basis.T @ (xyz - offsets)
        # Resolve individual sign ambiguity via the largest coordinate projection.
        pivot = np.argmax(np.abs(projection), axis=1)
        sign = np.where(projection[np.arange(modes), pivot] < 0, -1.0, 1.0)
        basis *= sign
        coeff[:modes] = projection * sign[:, None]
    # Scale with mesh size so coefficients have RMS rather than total-energy units.
    return coeff / np.sqrt(len(xyz)), basis, offsets, components


def prepare(args):
    if min(args.points, *args.k) < 1 or len(set(args.k)) != len(args.k):
        raise ValueError("use positive point counts and distinct positive k values")
    if args.limit_per_class is not None and args.limit_per_class < 1:
        raise ValueError("limit per class must be positive")
    if args.out.exists():
        raise FileExistsError(f"choose a new cache directory: {args.out}")
    classes = sorted(p.name for p in args.root.iterdir() if (p / "train").is_dir())
    if len(classes) < 2:
        raise ValueError("expected <root>/<class>/{train,test}/*.off for at least two classes")
    records, failures = [], []
    args.out.mkdir(parents=True)
    start = time.perf_counter()
    for label, category in enumerate(classes):
        for split in ("train", "test"):
            files = sorted((args.root / category / split).glob("*.off"))
            if args.limit_per_class:
                files = files[:args.limit_per_class]
            for path in files:
                relative = path.relative_to(args.root).as_posix()
                seed = int.from_bytes(hashlib.sha256(relative.encode()).digest()[:8], "little")
                rng = np.random.default_rng([args.seed, seed])
                try:
                    raw_start = time.perf_counter()
                    xyz, faces = read_mesh(path)
                    selected, weights = surface_samples(xyz, faces, args.points, rng)
                    samples = {"raw": np.einsum("pi,pij->pj", weights, xyz[selected])}
                    raw_seconds = time.perf_counter() - raw_start
                    spectral_start = time.perf_counter()
                    coeff, basis, offsets, components = spectrum(xyz, faces, max(args.k), rng)
                    samples["coeff"] = coeff
                    projection = coeff[:basis.shape[1]] * np.sqrt(len(xyz))
                    errors = {}
                    for k in args.k:
                        reconstructed = offsets + basis[:, :k] @ projection[:k]
                        samples[f"recon_{k}"] = np.einsum("pi,pij->pj", weights, reconstructed[selected])
                        errors[str(k)] = float(np.sqrt(np.mean(np.sum(
                            (samples["raw"] - samples[f"recon_{k}"]) ** 2, axis=1
                        ))))
                    spectral_seconds = time.perf_counter() - spectral_start
                except (ValueError, IndexError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
                    failures.append({"mesh": relative, "error": f"{type(exc).__name__}: {exc}"})
                    print(f"Skipping {relative}: {exc}", flush=True)
                    continue
                filename = f"{len(records):06d}.npz"
                np.savez(args.out / filename, **{name: a.astype(np.float32) for name, a in samples.items()})
                records.append({
                    "mesh": relative, "split": split, "label": label, "file": filename,
                    "vertices": len(xyz), "components": components, "available_modes": basis.shape[1],
                    "raw_seconds": raw_seconds, "spectral_seconds": spectral_seconds,
                    "reconstruction_rmse": errors,
                })
            print(f"{category}/{split}: {len(records)} cached so far", flush=True)
    manifest = {
        "classes": classes, "points": args.points, "k": sorted(args.k), "seed": args.seed,
        "limit_per_class": args.limit_per_class,
        "records": records, "failures": failures, "wall_seconds": time.perf_counter() - start,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Cached {len(records)} meshes with {len(failures)} failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--k", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int)
    prepare(parser.parse_args())
