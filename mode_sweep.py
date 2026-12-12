"""Build and time the weighted spectral mode-sweep caches."""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import shutil
from time import perf_counter

import numpy as np

import spectral
from train import ABLATION_FEATURES


FEATURES = tuple(name for name in ABLATION_FEATURES if "energy" not in name.split("-"))


def prepare(dataset, ks, workers, *, base, out):
    original = json.loads((base / "manifest.json").read_text())
    points = np.load(base / "arrays/raw.npy", mmap_mode="r")
    caches = {k: out / f"cache-k{k}" for k in ks}
    pending = {k: cache for k, cache in caches.items() if not (cache / "manifest.json").exists()}
    if not pending:
        return
    buffers = {
        k: {name: np.empty((len(points), *shape), dtype=np.float32) for name, shape in {
            "coeff": (k, 3), "eigenvalues": (k,), "shape_dna": (k,),
            "heat_trace": (16,), "hks": (48,),
        }.items()}
        for k in pending
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((i, x, tuple(pending)) for i, x in enumerate(points))
        for i, result in enumerate(pool.map(measure_shape, jobs, chunksize=16)):
            for k, fields in result.items():
                for name, values in fields.items():
                    buffers[k][name][i] = values
            if (i + 1) % 1000 == 0 or i + 1 == len(points):
                print(f"{dataset}: {i + 1}/{len(points)} objects", flush=True)
    for k, cache in pending.items():
        arrays = cache / "arrays"
        arrays.mkdir(parents=True, exist_ok=True)
        for name, values in buffers[k].items():
            np.save(arrays / f"{name}.npy", values)
        if not (arrays / "raw.npy").exists():
            try:
                os.link(base / "arrays/raw.npy", arrays / "raw.npy")
            except OSError:  # filesystems such as exFAT have no hard links
                shutil.copyfile(base / "arrays/raw.npy", arrays / "raw.npy")
        # This derived cache has its own separately measured preparation cost.
        manifest = {**original, "k": [k], "wall_seconds": None, "solve_budget": 64}
        (cache / "manifest.json").write_text(json.dumps(manifest))


def measure_shape(job):
    index, points, ks = job
    return spectral.point_sweep_features(
        points, ks, ("coeff", "dna", "heat", "hks"), np.random.default_rng(index), 64,
    )


def measure_preprocessing(dataset, ks, workers, *, base, out):
    points = np.load(base / "arrays/raw.npy", mmap_mode="r")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((i, shape, ks) for i, shape in enumerate(points))
        for i, _ in enumerate(pool.map(measure_shape, jobs, chunksize=16), start=1):
            if i % 1000 == 0 or i == len(points):
                print(f"{dataset}: timed preprocessing for {i}/{len(points)} shapes", flush=True)
    wall = perf_counter() - start
    result = {
        "wall_seconds": wall, "workers": workers, "objects": len(points), "k": ks,
        "solve_budget": 64, "shared_across_configurations": True,
        "input_boundary": "existing sampled XYZ; includes eigensolve and descriptor generation; excludes disk writes",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{dataset}: shared spectral preprocessing {wall:.2f} s", flush=True)
