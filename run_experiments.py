"""Build fresh caches, run E0–E3, and export self-contained results."""
import argparse
import csv
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

import mode_sweep as sweep
from train import pick_device
import visualize_shrec as viewer

DATASETS = {"shrec11": "SHREC11", "modelnet40": "ModelNet40"}
MOMENTS = (8, 16, 32, 64)
PANEL = {"pointnet": "raw", "linear": "utonia", "diffusionnet": "diffusion", "mlp": "dna-heat-hks"}


def read_json(path):
    return json.loads(path.read_text())


def run(*arguments):
    command = [sys.executable, *map(str, arguments)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_cache(args, meshes, path, operator="points", rotated=False):
    perturb = f"paired-rotate:{args.rotation_seed}" if rotated else "none"
    splits = ["test"] if rotated else ["train", "test"]
    if not (path / "manifest.json").exists():
        limit = ["--limit-per-class", args.limit_per_class] if args.limit_per_class else []
        run("prepare.py", "--root", meshes, "--out", path, "--points", 1024, "--k", 8,
            "--workers", args.workers, "--laplacian", operator, "--splits", *splits,
            "--perturb", perturb, *limit)
    manifest = read_json(path / "manifest.json")
    expected = dict(k=[8], points=1024, laplacian=operator, seed=42, perturb=perturb, splits=splits,
                    limit_per_class=args.limit_per_class)
    if manifest["failures"] or any(manifest[k] != v for k, v in expected.items()):
        raise ValueError(f"Failed or incompatible cache at {path}; use a new output directory")
    return manifest


def prepare_baselines(args, cache):
    if "linear" in args.models and not (cache / "arrays/utonia_utonia.json").exists():
        run("utonia_features.py", "--cache", cache, "--device", args.device, "--revision", args.utonia_revision)
    if "linear" in args.models:
        metadata = read_json(cache / "arrays/utonia_utonia.json")
        revision = metadata.get("weights", {}).get("backbone", {}).get("revision")
        if revision != args.utonia_revision:
            raise ValueError(f"Utonia weight revision changed at {cache}")
    if "diffusionnet" in args.models:
        timing = cache / "diffusion_ops/timing.json"
        if not timing.exists():
            run("diffusion_ops.py", "--cache", cache, "--k", 128, "--workers", args.workers)
        info = read_json(timing)
        if info["k"] != 128 or info["failures"]:
            raise ValueError(f"Failed or incompatible DiffusionNet cache at {cache}")


def fit(args, path, cache, model, feature, k, prep=None):
    metrics = path / "metrics.json"
    if metrics.exists():
        expected = dict(cache=str(cache), epochs=args.epochs, model=model, input=feature, k=k,
                        seed=42, split_seed=42, no_augment=True, test=True, device=args.device)
        config = read_json(metrics)["config"]
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Run settings changed at {path}; choose a new output directory")
    else:
        run("train.py", "--cache", cache, "--out", path, "--model", model, "--input", feature,
            "--k", k, "--epochs", args.epochs, "--device", args.device, "--no-augment", "--test")
    if prep is not None:
        (path / "training-prep.json").write_text(json.dumps(prep) + "\n")
    if not args.skip_timing and not (path / "eval-validation-cpu-timing.json").exists():
        run("evaluate.py", "--run", path, "--cache", cache, "--split", "validation", "--device", "cpu",
            "--cpu-threads", 1, "--end-to-end", "--inference-samples", 30, "--name", "validation-cpu-timing")
    return path


def paired_rotation(args, root, meshes, base_manifest, panel):
    rotated = root / "caches/paired-rotation"
    manifest = make_cache(args, meshes, rotated, rotated=True)
    original = [(r["mesh"], r["label"]) for r in base_manifest["records"] if r["split"] == "test"]
    if original != [(r["mesh"], r["label"]) for r in manifest["records"]]:
        raise ValueError("Original and rotated test objects differ")
    prepare_baselines(args, rotated)
    rows = []
    for model, path in panel.items():
        output = path / "eval-paired-rotation.json"
        if not output.exists():
            run("evaluate.py", "--run", path, "--cache", rotated, "--split", "test", "--device", args.device,
                "--name", "paired-rotation")
        rows.append(dict(configuration=model, checkpoint=str(path), shapes=len(original), seed=args.rotation_seed, split="test",
                         original_accuracy=read_json(path / "metrics.json")["test"]["accuracy"],
                         rotated_accuracy=read_json(output)["test"]["accuracy"]))
    return rows


def summary_rows(dataset, payload):
    for row in payload["runs"]:
        timing = row["reported_timing"] or {}
        yield dict(dataset=dataset, model=row["model"], input=row["input"], laplacian=row["laplacian"], k=row["k"],
                   input_scalars=row["float_inputs"], parameters=row["parameters"],
                   validation_accuracy=row["validation_accuracy"], test_accuracy=row["test_accuracy"],
                   training_seconds=row["training_seconds"], fit_seconds=row["fit_seconds"],
                   prep_seconds=timing.get("prep_seconds"), prep_scope=timing.get("prep_scope"),
                   prep_plus_fit_seconds=timing.get("total_seconds"), cpu_prep_ms=timing.get("cpu_prep_ms"),
                   cpu_predict_ms=timing.get("cpu_predict_ms"), cpu_inference_p50_ms=timing.get("cpu_p50_ms"),
                   cpu_inference_p95_ms=timing.get("cpu_p95_ms"))


def experiment(args, dataset):
    root = args.out / dataset
    meshes = args.shrec_root if dataset == "shrec11" else args.modelnet_root
    base = root / "caches/weighted-k8"
    manifest = make_cache(args, meshes, base)
    native_prep = dict(wall_seconds=manifest["wall_seconds"], input_boundary="shared mesh-to-weighted-cache build")
    panel, checkpoints, rotation, comparisons = {}, [], [], []

    if "E0" in args.experiments or "E1" in args.experiments:
        prepare_baselines(args, base)
        for model in args.models:
            feature = PANEL[model]
            prep = native_prep.copy() if model != "pointnet" else None
            if model == "linear":
                prep["wall_seconds"] += read_json(base / "arrays/utonia_utonia.json")["seconds"]
                prep["input_boundary"] += " plus frozen Utonia features"
            if model == "diffusionnet":
                prep["wall_seconds"] += read_json(base / "diffusion_ops/timing.json")["wall_seconds"]
                prep["input_boundary"] += " plus DiffusionNet operators"
            panel[model] = fit(args, root / "E0" / f"{model}-{feature}", base, model, feature, 8, prep)
        checkpoints.extend(panel.values())

    if "E1" in args.experiments:
        rotation = paired_rotation(args, root, meshes, manifest, panel)

    if "E2" in args.experiments:
        graph = root / "caches/graph-k8"
        graph_manifest = make_cache(args, meshes, graph, "points-graph")
        if any(a["mesh"] != b["mesh"] for a, b in zip(manifest["records"], graph_manifest["records"], strict=True)):
            raise ValueError("Weighted and graph cache order differs")
        if not np.array_equal(np.load(base / "arrays/raw.npy", mmap_mode="r"),
                              np.load(graph / "arrays/raw.npy", mmap_mode="r")):
            raise ValueError("Weighted and graph caches do not contain identical sampled points")
        graph_prep = dict(wall_seconds=graph_manifest["wall_seconds"], input_boundary="shared mesh-to-graph-cache build")
        for feature in args.features:
            weighted = panel.get("mlp") if feature == PANEL["mlp"] else None
            if weighted is None:
                weighted = fit(args, root / "E2/weighted" / f"mlp-{feature}-k8",
                               base, "mlp", feature, 8, native_prep)
            unweighted = fit(args, root / "E2/graph" / f"mlp-{feature}-k8",
                             graph, "mlp", feature, 8, graph_prep)
            w, u = (read_json(p / "metrics.json")["test"]["accuracy"] for p in (weighted, unweighted))
            comparisons.append(dict(dataset=DATASETS[dataset], input=feature, weighted_test_accuracy=w,
                                    unweighted_test_accuracy=u, delta_pp=(u-w)*100))
            checkpoints.append(unweighted)
            if weighted not in checkpoints:
                checkpoints.append(weighted)

    if "E3" in args.experiments:
        derived = root / "caches/mode-sweep"
        prep_path = derived / "preparation.json"
        if not prep_path.exists():
            sweep.measure_preprocessing(dataset, MOMENTS, args.workers, base=base, out=derived)
        sweep.prepare(dataset, MOMENTS, args.workers, base=base, out=derived)
        prep = read_json(prep_path)
        # The main viewer uses E3 for weighted k=8. E2 retains both native-k=8 runs and their comparison CSV.
        checkpoints = [p for p in checkpoints if read_json(p / "metrics.json")["config"]["model"] != "mlp"
                       or p.parent.name == "graph"]
        for k in MOMENTS:
            for feature in args.features:
                checkpoints.append(fit(args, root / "E3" / f"mlp-{feature}-k{k}",
                                       derived / f"cache-k{k}", "mlp", feature, k, prep))

    options = argparse.Namespace(cache=base, metrics_paths=[p / "metrics.json" for p in checkpoints],
                                 timing_table=None, split="test", predict=args.predict,
                                 device=args.device, cpu_threads=1, points=768,
                                 out=args.out / f"{dataset}-test-viewer.html")
    payload = viewer.build_payload(options)
    viewer.write_viewer(payload, options.out)
    return list(summary_rows(DATASETS[dataset], payload)), rotation, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", choices=("E0", "E1", "E2", "E3"), nargs="+", default=("E0", "E1", "E2", "E3"))
    parser.add_argument("--datasets", choices=DATASETS, nargs="+", default=tuple(DATASETS))
    parser.add_argument("--shrec-root", type=Path, default=Path("data/shrec11"))
    parser.add_argument("--modelnet-root", type=Path, default=Path("data/ModelNet40"))
    parser.add_argument("--out", type=Path, default=Path("runs/reproduction"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--rotation-seed", type=int, default=2026)
    parser.add_argument("--utonia-revision", default="9457f025e36c7001ee962a542f0d27a5b600e1e7")
    parser.add_argument("--limit-per-class", type=int, help="small smoke test, applied per source split")
    parser.add_argument("--models", choices=PANEL, nargs="+", default=tuple(PANEL), help="optional E0/E1 subset")
    parser.add_argument("--features", choices=sweep.FEATURES, nargs="+", default=sweep.FEATURES,
                        help="optional E2/E3 subset")
    parser.add_argument("--skip-timing", action="store_true", help="skip batch-one CPU inference timing")
    parser.add_argument("--predict", action="store_true", help="include per-object predictions in the galleries")
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1 or (args.limit_per_class is not None and args.limit_per_class < 2):
        parser.error("epochs and workers must be positive; limit per class must be at least two")
    if args.rotation_seed < 0:
        parser.error("rotation seed must be nonnegative")
    if args.out.resolve().is_relative_to(Path("results").resolve()):
        parser.error("Choose a rerun directory outside the published results folder")
    pick_device(args.device)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, comparisons = [], []
    for dataset in args.datasets:
        scores, rotations, control = experiment(args, dataset)
        summaries.extend(scores)
        comparisons.extend(control)
        if rotations:
            write_csv(args.out / f"paired-rotation-{dataset}.csv", rotations)
    write_csv(args.out / "test-run-summary.csv", summaries)
    if comparisons:
        write_csv(args.out / "laplacian-ablation-comparison.csv", comparisons)


if __name__ == "__main__":
    main()
