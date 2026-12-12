"""Paired rotation diagnostic for PointNet and weighted mode-sweep checkpoints."""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from evaluate import load_run
from spectral import point_sweep_features
from train import ABLATION_FEATURES, read_input


def descriptors(task):
    index, xyz, rotated, ks = task
    return [point_sweep_features(x, ks, ("coeff", "dna", "heat", "hks"),
                                 np.random.default_rng(index), 64) for x in (xyz, rotated)]


def main(args):
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    runs = []
    for path in args.run:
        config = json.loads((path / "metrics.json").read_text())["config"]
        loaded, _, manifest, rows, _, model = load_run(path, Path(config["cache"]), cpu, args.split)
        if loaded.model != "pointnet" and (
            loaded.model != "mlp" or manifest.get("solve_budget") != 64
            or loaded.input not in ABLATION_FEATURES or "energy" in loaded.input.split("-")
        ):
            raise ValueError(f"{path} is neither PointNet nor a weighted 64-solve MLP checkpoint")
        runs.append((path, loaded, rows, model))
    _, first, rows, _ = runs[0]
    ids = [(row["mesh"], row["label"], row["index"]) for row in rows]
    if any([(r["mesh"], r["label"], r["index"]) for r in other] != ids for _, _, other, _ in runs):
        raise ValueError("Checkpoints do not share the evaluation split")
    rng = np.random.default_rng(args.seed)
    subset = np.sort(rng.choice(len(rows), min(args.count, len(rows)), replace=False))
    selected = [rows[i] for i in subset]
    indices = [row["index"] for row in selected]
    labels = [row["label"] for row in selected]
    raw = np.load(first.cache / "arrays/raw.npy", mmap_mode="r")[indices]
    rotation = Rotation.random(len(selected), random_state=rng).as_matrix()
    rotated = np.einsum("nij,nkj->nki", rotation, raw).astype(np.float32)
    ks = sorted({cfg.k for _, cfg, _, _ in runs if cfg.model == "mlp"})
    if ks:
        with Pool(args.workers) as pool:
            samples = pool.map(descriptors, ((i, a, b, ks) for i, a, b in zip(indices, raw, rotated)), chunksize=8)

    results = []
    with torch.inference_mode():
        for path, cfg, _, model in runs:
            if cfg.model == "pointnet":
                label, pair = "PointNet", (raw, rotated)
            else:
                names = {"coeff": "Coefficients", "dna": "DNA", "heat": "heat", "hks": "HKS"}
                label = " + ".join(names[g] for g in cfg.input.split("-")) + f" (k = {cfg.k})"
                pair = [np.stack([read_input(sample[side][cfg.k], cfg.input, cfg.k, cfg.points)
                                  for sample in samples]) for side in (0, 1)]
            predicted = [model(torch.from_numpy(values)).argmax(1).numpy() for values in pair]
            results.append(dict(configuration=label, checkpoint=str(path), shapes=len(selected), seed=args.seed,
                                original_accuracy=np.mean(predicted[0] == labels),
                                rotated_accuracy=np.mean(predicted[1] == labels),
                                prediction_agreement=np.mean(predicted[0] == predicted[1])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.count, args.workers) < 1:
        parser.error("count and workers must be positive")
    main(args)
