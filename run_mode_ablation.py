"""Extend the weighted DNA/heat/HKS mode sweep to the full non-energy MLP grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import connected_components

import spectral
from run_modelnet_ablation import read_json, run
from train import ABLATION_FEATURES, pick_device
from visualize_shrec import checkpoint_predictions


DATASETS = {"shrec11": "shrec11-ablation-k8", "modelnet40": "mn40-ablation-k8"}
SOURCE = Path("runs/dna-heat-hks-quick-mode-sweep")
TARGET = Path("runs/mlp-e200-mode-ablation")
SWEEP = Path("runs/dna-heat-hks-e200-mode-sweep")
FEATURES = tuple(name for name in ABLATION_FEATURES if "energy" not in name.split("-"))


def projection(job):
    index, points, budget = job
    stiffness, mass = spectral.point_cloud_laplacian(points)
    mass = mass / mass.sum()
    ncomp, labels = connected_components(stiffness != 0, directed=False)
    values, basis = spectral.eigenpairs(stiffness, mass, budget + ncomp, np.random.default_rng(index))
    area = np.bincount(labels, weights=mass)
    offsets = np.stack([np.bincount(labels, weights=mass * col) for col in points.T], axis=1)
    centered = points - (offsets / area[:, None])[labels]
    coeff = spectral.spectral_coeffs(centered, mass, basis[:, ncomp:])
    pivot = np.argmax(np.abs(coeff), axis=1)
    signs = np.where(coeff[np.arange(len(coeff)), pivot] < 0, -1, 1)
    return (coeff * signs[:, None] / np.sqrt(mass.sum())).astype(np.float32), values[ncomp:]


def prepare(dataset, ks, workers):
    base = Path("data") / DATASETS[dataset]
    original = read_json(base / "manifest.json")
    points = np.load(base / "arrays/raw.npy", mmap_mode="r")
    caches = {k: TARGET / dataset / f"cache-k{k}" for k in ks}
    budget = max(64, *ks)
    pending = {k: cache for k, cache in caches.items() if not (cache / "manifest.json").exists()}
    if not pending:
        return
    source_dna = {
        k: np.load(SOURCE / dataset / f"cache-k{k}/arrays/shape_dna.npy", mmap_mode="r")
        for k in pending
    }
    coeffs = np.empty((len(points), budget, 3), dtype=np.float32)
    eigenvalues = np.empty((len(points), budget), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = ((i, x, budget) for i, x in enumerate(points))
        for i, (coeff, values) in enumerate(pool.map(projection, jobs, chunksize=16)):
            coeffs[i] = coeff
            eigenvalues[i] = values
            for k, dna in source_dna.items():
                actual = np.log(np.maximum(values[:k], 1e-12)).astype(np.float32)
                if not np.allclose(actual, dna[i], atol=1e-6, rtol=1e-6):
                    raise ValueError(f"Original sweep spectrum mismatch at {dataset}, k={k}, row {i}")
            if (i + 1) % 1000 == 0 or i + 1 == len(points):
                print(f"{dataset}: {i + 1}/{len(points)} objects", flush=True)
    for k, cache in pending.items():
        arrays = cache / "arrays"
        arrays.mkdir(parents=True, exist_ok=True)
        np.save(arrays / "coeff.npy", coeffs[:, :k])
        np.save(arrays / "eigenvalues.npy", eigenvalues[:, :k])
        for name in ("shape_dna", "heat_trace", "hks"):
            target = arrays / f"{name}.npy"
            source = SOURCE / dataset / f"cache-k{k}/arrays/{name}.npy"
            if not target.exists():
                os.link(source, target)
        if not (arrays / "raw.npy").exists():
            os.link(base / "arrays/raw.npy", arrays / "raw.npy")
        # This is a derived cache. The original mesh-cache duration does not time this build.
        manifest = {**original, "k": [k], "wall_seconds": None, "solve_budget": budget}
        (cache / "manifest.json").write_text(json.dumps(manifest))


def train_grid(dataset, ks, features=FEATURES):
    pick_device("cuda")
    for feature in features:
        for k in ks:
            cache = TARGET / dataset / f"cache-k{k}"
            output = TARGET / dataset / "checkpoints" / f"mlp-{feature}-k{k}-s42"
            if (output / "metrics.json").is_file():
                continue
            run("train.py", "--cache", cache, "--out", output, "--model", "mlp", "--input", feature,
                "--k", k, "--epochs", 200, "--seed", 42, "--split-seed", 42, "--no-augment",
                "--device", "cuda", "--test")


def measure_shape(job):
    index, points, ks = job
    return spectral.point_sweep_features(
        points, ks, ("coeff", "dna", "heat", "hks"), np.random.default_rng(index), 64,
    )


def measure_preprocessing(dataset, ks, workers):
    root = TARGET / dataset
    base = Path("data") / DATASETS[dataset]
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
    (root / "prep-benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{dataset}: shared spectral preprocessing {wall:.2f} s", flush=True)


def benchmark_inference(dataset, ks):
    root = TARGET / dataset
    for k in ks:
        paths = [root / "checkpoints" / f"mlp-{feature}-k{k}-s42" for feature in FEATURES]
        pending = [p for p in paths if not (p / "eval-mode-sweep-cpu-timing.json").exists()]
        if pending:
            run("evaluate.py", "--run", *pending, "--cache", root / f"cache-k{k}",
                "--split", "validation", "--device", "cpu", "--cpu-threads", 1,
                "--end-to-end", "--inference-samples", 30, "--name", "mode-sweep-cpu-timing")


def previous_preparation(old_root):
    reported = {}
    for suffix in ("-ablation", "-graph-ablation"):
        path = Path("runs") / f"{old_root}-e200{suffix}" / "results.csv"
        if not path.exists():
            continue
        with path.open() as file:
            for row in csv.DictReader(file):
                if row["cache_prep_s"]:
                    reported[row["run"]] = (float(row["cache_prep_s"]), float(row["cache_prep_plus_fit_s"]))
    return reported


def update_viewers(dataset, ks):
    viewer_paths = {
        "shrec11": ("shrec-test-viewer.html",),
        "modelnet40": ("modelnet40-test-viewer.html",),
    }
    baseline_names = {"linear": "Utonia", "pointnet": "PointNet", "diffusionnet": "DiffusionNet"}
    old_root = "shrec" if dataset == "shrec11" else "mn40"
    previous = previous_preparation(old_root)
    template = Path("shrec_viewer.html").read_text()
    checkpoints = TARGET / dataset / "checkpoints"
    for filename in viewer_paths[dataset]:
        path = Path("results") / filename
        payload, _ = json.JSONDecoder().raw_decode(path.read_text().split("const DATA = ", 1)[1])
        split = payload["split"]
        expected_ids = [row["id"] for row in payload["objects"]]
        runs = {
            (r["model"], r["input"], r["laplacian"], r["k"]): r
            for r in payload["runs"]
            if r["model"] != "mlp" or r["input"] in FEATURES
        }
        for run_info in runs.values():
            if "float_inputs" not in run_info:
                suffix = "-graph-ablation" if run_info["laplacian"] == "points-graph" else "-ablation"
                name = run_info["name"]
                if run_info["model"] in baseline_names:
                    name = f"{run_info['model']}-{run_info['input']}-k8-s42"
                source = Path("runs") / f"{old_root}-e200{suffix}" / name
                source = Path(run_info.get("checkpoint", source))
                run_info["float_inputs"] = read_json(source / "metrics.json").get("float_inputs")
            if run_info["model"] in baseline_names:
                run_info["name"] = baseline_names[run_info["model"]]
                run_info["k"] = None
        for k in ks:
            for feature in FEATURES:
                path_run = checkpoints / f"mlp-{feature}-k{k}-s42"
                if feature == "dna-heat-hks" and not (path_run / "metrics.json").exists():
                    saved = SWEEP / dataset / f"k{k}"
                    if (saved / "metrics.json").exists():
                        path_run = saved
                if not (path_run / "metrics.json").exists():
                    continue
                metrics = read_json(path_run / "metrics.json")
                config = metrics["config"]
                key = ("mlp", feature, "points", k)
                if runs.get(key, {}).get("checkpoint") == str(path_run):
                    continue
                if (config["input"], config["k"], config["epochs"], config["split_seed"]) != (feature, k, 200, 42):
                    raise ValueError(f"Unexpected configuration at {path_run}")
                if metrics["classes"] != payload["classes"]:
                    raise ValueError(f"Class order mismatch at {path_run}")
                scores = metrics[split]
                matrix = np.asarray(scores["confusion_matrix"])
                support = np.bincount([r["label"] for r in payload["objects"]], minlength=len(payload["classes"]))
                if not np.array_equal(matrix.sum(axis=1), support):
                    raise ValueError(f"Object support mismatch at {path_run}")
                predictions = None
                if dataset == "shrec11":
                    rows, predictions = checkpoint_predictions(path_run, Path(config["cache"]), split, "cpu", 1)
                    if [row["mesh"] for row in rows] != expected_ids:
                        raise ValueError(f"Prediction order mismatch at {path_run}")
                    observed = np.zeros_like(matrix)
                    np.add.at(observed, ([r["label"] for r in rows], predictions), 1)
                    if not np.array_equal(matrix, observed):
                        raise ValueError(f"Predictions disagree with saved metrics at {path_run}")
                runs[key] = {
                    "name": f"mlp-{feature}-k{k}-s42", "model": "mlp", "input": feature,
                    "checkpoint": str(path_run), "seed": config["seed"], "k": k, "laplacian": "points",
                    "matrix": matrix.tolist(), "predictions": predictions,
                    "parameters": metrics["parameters"], "fit_seconds": metrics["fit_wall_seconds"],
                    "float_inputs": metrics.get("float_inputs"),
                    "training_seconds": metrics["training_seconds"],
                    "validation_accuracy": metrics["validation"]["accuracy"],
                    "test_accuracy": metrics["test"]["accuracy"], "accuracy": scores["accuracy"],
                    "reported_timing": None,
                }
        prep_file = TARGET / dataset / "prep-benchmark.json"
        prep = read_json(prep_file) if prep_file.exists() else None
        for run_info in runs.values():
            checkpoint = run_info.get("checkpoint")
            if not checkpoint or Path(checkpoint).parent != checkpoints:
                name = run_info["name"]
                if run_info["model"] in baseline_names:
                    name = f"{run_info['model']}-{run_info['input']}-k8-s42"
                if name in previous:
                    prep_seconds, total_seconds = previous[name]
                    if abs(total_seconds - prep_seconds - run_info["fit_seconds"]) <= .005:
                        run_info["reported_timing"] = {
                            **(run_info.get("reported_timing") or {}),
                            "prep_seconds": prep_seconds, "total_seconds": total_seconds,
                        }
                continue
            timing_path = Path(checkpoint) / "eval-mode-sweep-cpu-timing.json"
            timing = dict(run_info.get("reported_timing") or {})
            if timing_path.exists():
                latency = read_json(timing_path)["end_to_end_latency"]
                timing.update({
                    "cpu_prep_ms": latency["preprocessing"]["median_seconds"] * 1000,
                    "cpu_predict_ms": latency["without_preprocessing"]["median_seconds"] * 1000,
                    "cpu_p50_ms": latency["median_seconds"] * 1000,
                    "cpu_p95_ms": latency["p95_seconds"] * 1000,
                })
            if prep is not None and run_info["k"] in prep["k"]:
                timing.update({
                    "prep_seconds": prep["wall_seconds"],
                    "total_seconds": prep["wall_seconds"] + run_info["fit_seconds"],
                    "prep_scope": prep["input_boundary"],
                })
            run_info["reported_timing"] = timing or None
        payload["runs"] = list(runs.values())
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
        path.write_text(template.replace("/*__SHREC_DATA__*/null", encoded))
        print(f"{filename}: {len(runs)} runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "time-prep", "time-inference", "export"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--k", type=int, nargs="+", choices=(8, 16, 32, 64), required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--feature", choices=FEATURES, nargs="+", default=FEATURES)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.dataset, args.k, args.workers)
    elif args.stage == "train":
        train_grid(args.dataset, args.k, args.feature)
    elif args.stage == "time-prep":
        measure_preprocessing(args.dataset, args.k, args.workers)
    elif args.stage == "time-inference":
        benchmark_inference(args.dataset, args.k)
    else:
        update_viewers(args.dataset, args.k)
