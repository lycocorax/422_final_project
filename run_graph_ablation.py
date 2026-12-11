"""Run the SHREC and ModelNet40 feature grids using the unweighted point graph."""

import argparse
from pathlib import Path

import numpy as np

from run_modelnet_ablation import read_json, run, write_results
from train import ABLATION_FEATURES, pick_device


DATASETS = {
    "shrec11": ("shrec11-ablation-k8", "shrec11-graph-k8", "shrec-e200-graph-ablation"),
    "modelnet40": ("mn40-ablation-k8", "mn40-graph-k8", "mn40-e200-graph-ablation"),
}


def verify_cache(base, graph):
    original = read_json(base / "manifest.json")
    control = read_json(graph / "manifest.json")
    if original["laplacian"] != "points" or control["laplacian"] != "points-graph":
        raise ValueError("Expected robust weighted and unweighted point-cloud caches")
    if original["failures"] or control["failures"] or control["k"] != [8]:
        raise ValueError("Expected complete eight-mode caches")
    for key in ("classes", "seed", "points", "splits", "perturb", "k"):
        if original[key] != control[key]:
            raise ValueError(f"Paired cache settings differ in {key}")
    keys = ("index", "mesh", "split", "label")
    for old, new in zip(original["records"], control["records"], strict=True):
        if any(old[key] != new[key] for key in keys):
            raise ValueError(f"Paired cache rows differ for {old['mesh']}")
    old_points = np.load(base / "arrays" / "raw.npy", mmap_mode="r")
    new_points = np.load(graph / "arrays" / "raw.npy", mmap_mode="r")
    if not np.array_equal(old_points, new_points):
        raise ValueError("Paired caches contain different sampled points")


def train_and_evaluate(name):
    base, graph, out = DATASETS[name]
    base, graph = Path("data") / base, Path("data") / graph
    out = Path("runs") / out
    verify_cache(base, graph)

    runs = []
    for feature in ABLATION_FEATURES:
        output = out / f"mlp-{feature}-graph-k8-s42"
        expected = dict(cache=str(graph), model="mlp", input=feature, k=8, points=1024,
                        epochs=200, seed=42, split_seed=42, no_augment=True, device="cuda")
        metrics = output / "metrics.json"
        if metrics.exists():
            saved = read_json(metrics)["config"]
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Existing run configuration differs: {output}")
        else:
            run("train.py", "--cache", graph, "--out", output, "--model", "mlp", "--input", feature,
                "--k", 8, "--epochs", 200, "--seed", 42, "--split-seed", 42, "--no-augment", "--device", "cuda")
        runs.append(output)

    for output in runs:
        if not (output / "eval-held-out-test.json").exists():
            run("evaluate.py", "--run", output, "--cache", graph, "--split", "test",
                "--name", "held-out-test", "--device", "cuda")
        if not (output / "eval-validation-cpu-timing.json").exists():
            run("evaluate.py", "--run", output, "--cache", graph, "--split", "validation",
                "--name", "validation-cpu-timing", "--device", "cpu", "--cpu-threads", 1,
                "--latency", "--end-to-end", "--inference-samples", 30)
    write_results(out, runs, graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="+", choices=list(DATASETS))
    args = parser.parse_args()
    pick_device("cuda")
    for name in args.dataset:
        train_and_evaluate(name)
