"""Run the SHREC spectral feature grid on ModelNet40 with reused reference models."""

import argparse
import csv
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from train import ABLATION_FEATURES, pick_device


ORIGINAL_CACHE = Path("data/mn40-points")
SHREC_RUNS = Path("runs/shrec-e200-ablation")
REFERENCES = {
    "pointnet-raw": Path("runs/e200-pointnet-s42"),
    "linear-utonia": Path("runs/e200-utonia-s42"),
    "diffusionnet-diffusion": Path("runs/e200-diffusionnet-s42"),
}


def read_json(path):
    return json.loads(path.read_text())


def stage_references(cache, out):
    old = read_json(ORIGINAL_CACHE / "manifest.json")
    new = read_json(cache / "manifest.json")
    if new["k"] != [8] or new["failures"] or old["failures"]:
        raise ValueError("Expected complete ModelNet40 caches and an eight-mode ablation cache")
    for key in ("classes", "points", "laplacian", "seed", "splits", "perturb"):
        if old[key] != new[key]:
            raise ValueError(f"ModelNet40 cache settings differ for {key}")
    row_keys = ("index", "mesh", "split", "label")
    def identities(manifest):
        return [tuple(row[key] for key in row_keys) for row in manifest["records"]]

    if identities(old) != identities(new):
        raise ValueError("ModelNet40 cache rows differ. Rebuild the reference inputs before reuse.")
    for name in ("raw", "normal"):
        old_array = np.load(ORIGINAL_CACHE / "arrays" / f"{name}.npy", mmap_mode="r")
        new_array = np.load(cache / "arrays" / f"{name}.npy", mmap_mode="r")
        if not np.array_equal(old_array, new_array):
            raise ValueError(f"ModelNet40 sampled {name} arrays differ. Rebuild the reference inputs.")
    diffusion_timing = read_json(ORIGINAL_CACHE / "diffusion_ops" / "timing.json")
    if diffusion_timing["k"] != 128 or diffusion_timing["failures"]:
        raise ValueError("Expected a complete 128-mode reference DiffusionNet cache")

    provenance = {}
    for name, source in REFERENCES.items():
        reference = read_json(source / "metrics.json")
        shrec = read_json(SHREC_RUNS / f"{name}-k8-s42" / "metrics.json")
        for key, value in shrec["config"].items():
            if key in {"cache", "out", "k", "no_augment"}:
                continue
            if reference["config"][key] != value:
                raise ValueError(f"{source} differs from SHREC for {key}")
        # Only raw/reconstructed inputs are eligible for augmentation in train.py.
        if name == "pointnet-raw" and not reference["config"]["no_augment"]:
            raise ValueError("The reference PointNet must have no augmentation")
        destination = out / f"{name}-k8-s42"
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ("metrics.json", "best.pt", "eval-mn40-points-validation.json"):
            original = source / filename
            target = destination / filename
            if not target.exists():
                shutil.copy2(original, target)
        provenance[destination.name] = {
            "source_run": str(source),
            "evaluation_cache": str(ORIGINAL_CACHE),
            "effective_augmentation": False,
            "diffusion_modes": 128 if name.startswith("diffusionnet") else None,
        }
    (out / "reference-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def run(*parts):
    command = [sys.executable, *map(str, parts)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def write_results(out, runs, ablation_cache):
    shared = read_json(ablation_cache / "manifest.json")["wall_seconds"]
    original = read_json(ORIGINAL_CACHE / "manifest.json")["wall_seconds"]
    rows = []
    for output in runs:
        metrics = read_json(output / "metrics.json")
        model = metrics["config"]["model"]
        features = metrics["config"]["input"]
        if model == "mlp" and "energy" in features.split("-"):
            continue
        test = read_json(output / "eval-held-out-test.json")["test"]
        latency = read_json(output / "eval-validation-cpu-timing.json")["end_to_end_latency"]
        prep = shared if model == "mlp" else original
        if model == "linear":
            prep += read_json(ORIGINAL_CACHE / "arrays" / "utonia_utonia.json")["seconds"]
        elif model == "diffusionnet":
            prep += read_json(ORIGINAL_CACHE / "diffusion_ops" / "timing.json")["wall_seconds"]
        fit = metrics["fit_wall_seconds"]
        rows.append({
            "run": output.name,
            "reused_reference": model != "mlp",
            "validation_accuracy": metrics["validation"]["accuracy"],
            "test_accuracy": test["accuracy"],
            "test_mean_class_accuracy": test["mean_class_accuracy"],
            "train_loops_s": metrics["training_seconds"],
            "fit_wall_s": fit,
            "shared_cache_build_s": shared if model == "mlp" else original,
            "cache_prep_s": None if model == "pointnet" else prep,
            "cache_prep_plus_fit_s": None if model == "pointnet" else prep + fit,
            "cpu_inference_prep_p50_ms": 1000 * latency["preprocessing"]["median_seconds"],
            "cpu_inference_prepared_predict_p50_ms": 1000 * latency["without_preprocessing"]["median_seconds"],
            "cpu_inference_total_p50_ms": 1000 * latency["median_seconds"],
            "cpu_inference_total_p95_ms": 1000 * latency["p95_seconds"],
        })
    with (out / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: -row["test_accuracy"]))


def main(args):
    stage_references(args.cache, args.out)
    if args.stage_only:
        return
    pick_device("cuda")

    mlp_runs = []
    for features in ABLATION_FEATURES:
        output = args.out / f"mlp-{features}-k8-s42"
        metrics = output / "metrics.json"
        expected = dict(cache=str(args.cache), model="mlp", input=features, k=8, points=1024,
                        epochs=200, seed=42, split_seed=42, no_augment=True, device="cuda")
        if metrics.exists():
            saved = read_json(metrics)["config"]
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Existing run configuration differs: {output}")
        else:
            run("train.py", "--cache", args.cache, "--out", output, "--model", "mlp",
                "--input", features, "--k", 8, "--epochs", 200, "--seed", 42,
                "--split-seed", 42, "--no-augment", "--device", "cuda")
        mlp_runs.append(output)

    references = [args.out / f"{name}-k8-s42" for name in REFERENCES]
    for runs, cache in ((references, ORIGINAL_CACHE), (mlp_runs, args.cache)):
        for output in runs:
            if not (output / "eval-held-out-test.json").exists():
                run("evaluate.py", "--run", output, "--cache", cache, "--split", "test",
                    "--name", "held-out-test", "--device", "cuda")
            if not (output / "eval-validation-cpu-timing.json").exists():
                run("evaluate.py", "--run", output, "--cache", cache, "--split", "validation",
                    "--name", "validation-cpu-timing", "--device", "cpu", "--cpu-threads", 1,
                    "--latency", "--end-to-end", "--inference-samples", 30)
    write_results(args.out, references + mlp_runs, args.cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/mn40-ablation-k8"))
    parser.add_argument("--out", type=Path, default=Path("runs/mn40-e200-ablation"))
    parser.add_argument("--stage-only", action="store_true", help="verify caches and copy the reference runs")
    main(parser.parse_args())
