"""Export point-cloud Laplacian eigenvectors to an offline HTML viewer.

Each cached object's raw samples get the same point-cloud Laplacian, eigensolver and
sign convention that prepare.py uses, so mode j here is the basis vector behind the
j-th cached coefficient row of a ``points`` or ``points-graph`` cache. The viewer
colors every point by an eigenvector value, one canvas per (object, mode).

Caches built on mesh Laplacians do not store their vertex eigenvectors. For those,
the viewer shows the robust point-cloud Laplacian of the raw samples instead.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import cache
import prepare
import spectral


def select_rows(manifest, classes, per_class, split, ids):
    records = manifest["records"]
    if ids:
        by_id = {r["mesh"]: r for r in records}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"Objects not in cache: {missing}")
        return [by_id[i] for i in ids]
    names = manifest["classes"]
    wanted = classes or names
    unknown = sorted(set(wanted) - set(names))
    if unknown:
        raise ValueError(f"Unknown classes: {unknown}")
    rows = []
    for name in wanted:
        label = names.index(name)
        candidates = [r for r in records if r["label"] == label and split in ("all", r["split"])]
        rows.extend(candidates[:per_class])
    if not rows:
        raise ValueError("No objects match the selection")
    return rows


def object_modes(points, laplacian, modes):
    """Eigenvalues (modes,) and eigenvectors (n, modes) of the raw samples, prepare.py signs.

    Missing modes (too few points for a component) come back as NaN columns."""
    C, M = spectral.point_cloud_laplacian(points)
    if laplacian == "points-graph":
        C, M = spectral.unweighted_like(C), np.ones(len(points))
    else:
        M = M / M.sum()
    _, _, basis, _, lam, ncomp, _ = prepare.spectrum(points, C, M, modes, np.random.default_rng(0), False)
    vectors = np.full((len(points), modes), np.nan)
    vectors[:, :basis.shape[1]] = basis
    lam = np.where(np.arange(modes) < basis.shape[1], lam, np.nan)
    return lam, vectors, ncomp


def build_payload(args):
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    laplacian = args.laplacian or (manifest["laplacian"] if manifest["laplacian"] in prepare.POINT_LAPLACIANS
                                   else "points")
    raw = cache.open_cache(args.cache)["raw"]
    objects = []
    rows = select_rows(manifest, args.classes, args.per_class, args.split, args.ids)
    for done, row in enumerate(rows, 1):
        points = np.asarray(raw[row["index"]], dtype=np.float64)
        lam, vectors, ncomp = object_modes(points, laplacian, args.modes)
        keep = np.linspace(0, len(points) - 1, min(args.points, len(points)), dtype=int)
        # Scale each mode to [-1, 1] by its largest magnitude over all points, so color
        # shows the pattern and sign rather than the mass-dependent amplitude.
        scale = np.nanmax(np.abs(vectors), axis=0)
        scaled = vectors[keep] / np.where(scale > 0, scale, 1)
        objects.append({
            "id": row["mesh"], "label": row["label"], "split": row["split"], "components": int(ncomp),
            "points": np.round(points[keep], 4).tolist(),
            "eigenvalues": [None if np.isnan(v) else round(float(v), 4) for v in lam],
            "modes": [None if np.isnan(col).any() else np.round(col, 3).tolist() for col in scaled.T],
        })
        if done % 10 == 0 or done == len(rows):
            print(f"{done}/{len(rows)} objects", flush=True)
    return {"classes": manifest["classes"], "cache": args.cache.name, "laplacian": laplacian,
            "cache_laplacian": manifest["laplacian"], "modes": args.modes,
            "point_count": int(raw.shape[1]), "objects": objects}


def main(args):
    payload = build_payload(args)
    template = Path(__file__).with_name("eigen_viewer.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", chr(92) + "u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.replace("/*__EIGEN_DATA__*/null", encoded), encoding="utf-8")
    print(f"Saved {len(payload['objects'])} objects x {args.modes} modes to {args.out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=Path("data/shrec11-ablation-k8"))
    parser.add_argument("--out", type=Path, default=Path("results/eigenvectors.html"))
    parser.add_argument("--modes", type=int, default=8, help="positive modes per object (first nonconstant = 1)")
    parser.add_argument("--classes", nargs="+", help="class names to include (default: all)")
    parser.add_argument("--per-class", type=int, default=2, help="objects per class")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--ids", nargs="+", help="explicit mesh ids from the manifest; overrides class selection")
    parser.add_argument("--laplacian", choices=prepare.POINT_LAPLACIANS,
                        help="default: the cache's point Laplacian, else points")
    parser.add_argument("--points", type=int, default=1024, help="display points per object")
    args = parser.parse_args()
    if min(args.modes, args.per_class, args.points) < 1:
        parser.error("modes, per-class and points must be positive")
    main(args)
