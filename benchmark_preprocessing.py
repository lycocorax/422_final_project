"""Measure isolated mesh-to-training-input preprocessing without writing feature caches."""

import argparse
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import connected_components
import torch

import prepare
import spectral
import train
from diffusion_ops import point_operators
from utonia_features import embed_objects


K = 8


def mlp_input(points, name, rng):
    groups = train.ABLATION_FEATURES[name]
    stiffness, mass = spectral.point_cloud_laplacian(points)
    mass = mass / mass.sum()
    ncomp, labels = connected_components(stiffness != 0, directed=False)
    modes = min(K, len(points) - ncomp)
    values, basis = spectral.eigenpairs(stiffness, mass, modes + ncomp, rng)
    positive = values[ncomp:]
    eigenvalues = np.zeros(K)
    eigenvalues[:modes] = positive
    sample = {"eigenvalues": eigenvalues}

    if "coeff" in groups or "energy" in groups:
        component_mass = np.bincount(labels, weights=mass)
        means = np.stack([np.bincount(labels, weights=mass * points[:, j]) for j in range(3)], axis=1)
        centered = points - (means / component_mass[:, None])[labels]
        projection = spectral.spectral_coeffs(centered, mass, basis[:, ncomp:])
        if "coeff" in groups:
            pivot = np.argmax(np.abs(projection), axis=1)
            signs = np.where(projection[np.arange(modes), pivot] < 0, -1, 1)
            coeff = np.zeros((K, 3))
            coeff[:modes] = projection * signs[:, None] / np.sqrt(mass.sum())
            sample["coeff"] = coeff
        if "energy" in groups:
            sample["band_energy"] = spectral.band_energy(positive, projection, spectral.weyl_band_edges(K))

    if "dna" in groups:
        dna = np.zeros(K)
        dna[:modes] = np.log(np.maximum(positive, 1e-12))
        sample["shape_dna"] = dna
    if "heat" in groups or "hks" in groups:
        times = spectral.weyl_times(K)
        if "heat" in groups:
            sample["heat_trace"] = np.log(spectral.heat_trace(values, times))
        if "hks" in groups:
            hks = np.log(np.maximum(spectral.hks(values, basis, times), 1e-30))
            mean = mass @ hks
            std = np.sqrt(np.maximum(mass @ (hks ** 2) - mean ** 2, 0))
            sample["hks"] = np.concatenate([mean, std, hks.max(0)])
    return train.read_input(sample, name, K, len(points)).astype(np.float32)


def process(task):
    root, mesh, model, features = task
    start = perf_counter()
    xyz, faces = prepare.read_mesh(root / mesh)
    loaded = perf_counter()
    seed = int.from_bytes(hashlib.sha256(mesh.encode()).digest()[:8], "little")
    rng = np.random.default_rng([42, seed])
    selected, weights = prepare.surface_samples(xyz, faces, 1024, rng)
    points = np.einsum("pi,pij->pj", weights, xyz[selected])
    xyz32 = points.astype(np.float32)
    normals = prepare.face_normals(xyz, selected).astype(np.float32) if model == "linear" else None
    sampled = perf_counter()

    if model == "mlp":
        mlp_input(points, features, rng)
    elif model == "diffusionnet":
        operators = point_operators(xyz32, 128)
        operators["evecs"].astype(np.float16)
    extra = (xyz32, normals) if model == "linear" else None
    return (loaded - start, sampled - loaded, perf_counter() - sampled), extra


def sample_meshes(manifest, count):
    rng = np.random.default_rng(42)
    meshes = []
    for split in ("train", "test"):
        pool = [row["mesh"] for row in manifest["records"] if row["split"] == split]
        ids = rng.choice(len(pool), size=count // 2, replace=False)
        meshes.extend(pool[i] for i in ids)
    return meshes


def measure(pool, root, meshes, model, features, encoder, device, metadata):
    tasks = [(root, mesh, model, features) for mesh in meshes]
    start = perf_counter()
    outputs = list(pool.imap(process, tasks, chunksize=4))
    cpu_wall = perf_counter() - start
    encoder_wall = 0.0
    if model == "linear":
        start_encoder = perf_counter()
        for i in range(0, len(outputs), 32):
            coords, normals = zip(*(item for _, item in outputs[i:i + 32]))
            embed_objects(encoder, list(coords), list(normals), metadata["scale"], metadata["grid_size"])
        train.synchronize(device)
        encoder_wall = perf_counter() - start_encoder

    costs = np.array([values for values, _ in outputs])
    return {
        "cpu_wall_s": cpu_wall,
        "encoder_wall_s": encoder_wall,
        "total_wall_s": cpu_wall + encoder_wall,
        "wall_ms_per_mesh": 1000 * (cpu_wall + encoder_wall) / len(meshes),
        "mesh_load_clean_normalize_worker_p50_ms": float(1000 * np.median(costs[:, 0])),
        "sampling_worker_p50_ms": float(1000 * np.median(costs[:, 1])),
        "spectral_or_operator_worker_p50_ms": float(1000 * np.median(costs[:, 2])),
    }


def main(args):
    if args.meshes <= 0 or args.meshes % 2:
        raise ValueError("Use a positive even mesh count")
    import point_transformer_v3 as ptv3

    torch.set_num_threads(1)
    device = train.pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [("pointnet", "raw"), ("linear", "utonia"), ("diffusionnet", "diffusion")]
    jobs.extend(("mlp", name) for name in train.ABLATION_FEATURES if "energy" not in name.split("-"))
    records = []
    samples = {}
    with get_context("spawn").Pool(args.workers) as pool:
        for dataset, mesh_root, cache_root in args.dataset:
            root, cache = Path(mesh_root), Path(cache_root)
            manifest = json.loads((cache / "manifest.json").read_text())
            if manifest["k"] != [K] or manifest["points"] != 1024 or manifest["failures"]:
                raise ValueError(f"Unexpected cache settings in {cache}")
            meshes = sample_meshes(manifest, args.meshes)
            samples[dataset] = meshes
            metadata_path = cache / "arrays" / "utonia_utonia.json"
            metadata = json.loads(metadata_path.read_text())
            revision = metadata.get("weights", {}).get("backbone", {}).get("revision")
            encoder = ptv3.load(metadata["preset"], device=device, revision=revision)
            # Warm worker imports and file cache uniformly, without retaining features.
            list(pool.imap(process, [(root, mesh, "pointnet", "raw") for mesh in meshes], chunksize=4))
            for i in np.random.default_rng(42).permutation(len(jobs)):
                model, features = jobs[i]
                result = measure(pool, root, meshes, model, features, encoder, device, metadata)
                records.append({
                    "dataset": dataset, "configuration": f"{model}-{features}", "meshes": len(meshes),
                    "cpu_workers": args.workers, "utonia_device": str(device) if model == "linear" else "",
                    **result,
                })
                print(f"{dataset:12} {model}-{features:30} {result['total_wall_s']:.3f} s", flush=True)

    with (args.out / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: (row["dataset"], row["configuration"])))
    (args.out / "sampled-meshes.json").write_text(json.dumps(samples, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/preprocessing-benchmark"))
    parser.add_argument("--dataset", nargs=3, action="append", required=True,
                        metavar=("NAME", "MESH_ROOT", "CACHE"), help="repeat for each dataset")
    parser.add_argument("--meshes", type=int, default=120, help="meshes per dataset, evenly split between train and test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="Utonia encoder device")
    main(parser.parse_args())
