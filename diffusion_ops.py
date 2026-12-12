"""Precompute DiffusionNet operators for every object of a prepared cache.

Uses the reference implementation's compute_operators on the cached raw points
(point-cloud mode: robust point-cloud Laplacian, 30-neighbor tangent gradients).
Writes stacked arrays to <cache>/diffusion_ops/: input points, mass, eigenpairs
(float16 eigenvectors) and the two gradient matrices in padded COO form.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import cache
import models


def point_operators(x, k):
    dn = models.import_diffusion_net()
    _, mass, _, evals, evecs, gradX, gradY = dn.geometry.compute_operators(
        torch.from_numpy(x), torch.zeros((0, 3), dtype=torch.long), k,
    )
    gradX, gradY = gradX.coalesce(), gradY.coalesce()
    if not torch.equal(gradX.indices(), gradY.indices()):
        raise ValueError("gradient matrices have different sparsity")
    return {"mass": mass.numpy(), "evals": evals.numpy(), "evecs": evecs.numpy(),
            "grad_index": gradX.indices().numpy(), "gradX": gradX.values().numpy(), "gradY": gradY.values().numpy()}


def compute(task):
    index, x, k = task
    torch.set_num_threads(1)
    try:
        start = time.perf_counter()
        ops = point_operators(x, k)
        return index, ops, time.perf_counter() - start, None
    except Exception as exc:  # noqa: BLE001
        return index, None, 0.0, f"{type(exc).__name__}: {exc}"


def main(args):
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    raw = cache.open_cache(args.cache)["raw"]
    n_obj, n_pts = raw.shape[:2]
    nnz = n_pts * args.max_neighbors  # gradient rows hold the point and its neighbors; pad the rest
    out = args.cache / "diffusion_ops"
    out.mkdir(exist_ok=True)
    mm = lambda name, shape, dtype: np.lib.format.open_memmap(out / f"{name}.npy", "w+", dtype, shape)  # noqa: E731
    arrays = {
        "x": mm("x", (n_obj, n_pts, 3), np.float32), "mass": mm("mass", (n_obj, n_pts), np.float32),
        "evals": mm("evals", (n_obj, args.k), np.float32), "evecs": mm("evecs", (n_obj, n_pts, args.k), np.float16),
        "grad_index": mm("grad_index", (n_obj, 2, nnz), np.int16),
        "gradX": mm("gradX", (n_obj, nnz), np.float32), "gradY": mm("gradY", (n_obj, nnz), np.float32),
    }
    arrays["x"][:] = raw
    tasks = ((row["index"], np.asarray(raw[row["index"]], dtype=np.float32), args.k) for row in manifest["records"])
    start, seconds, failures = time.perf_counter(), {}, {}
    with Pool(args.workers) as pool:
        for done, (index, ops, t, error) in enumerate(pool.imap_unordered(compute, tasks, chunksize=4), 1):
            seconds[index] = t
            if error is None and ops["gradX"].size > nnz:
                error = f"{ops['gradX'].size} gradient entries exceed the padding of {nnz}"
            if error:
                failures[index] = error
                print(f"object {index}: {error}", flush=True)
            else:
                m = ops["gradX"].size
                for name in ("mass", "evals", "evecs"):
                    arrays[name][index] = ops[name]
                arrays["grad_index"][index, :, :m] = ops["grad_index"]
                arrays["gradX"][index, :m] = ops["gradX"]
                arrays["gradY"][index, :m] = ops["gradY"]
            if done % 500 == 0 or done == n_obj:
                print(f"{done}/{n_obj} done, {time.perf_counter() - start:.0f}s", flush=True)
    for a in arrays.values():
        a.flush()
    (out / "timing.json").write_text(json.dumps({
        "k": args.k, "workers": args.workers, "wall_seconds": time.perf_counter() - start,
        "median_seconds": float(np.median(list(seconds.values()))), "failures": failures,
    }), encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)} objects failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--max-neighbors", type=int, default=32, help="gradient entries per point to reserve")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    main(parser.parse_args())
