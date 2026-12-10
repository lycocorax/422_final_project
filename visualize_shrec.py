"""Export SHREC confusion matrices and sampled shapes to an offline HTML viewer.

Use --predict to attach checkpoint predictions to individual cached shapes.
Without it, galleries show class examples and do not identify individual errors.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def validation_rows(manifest, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for label in range(len(manifest["classes"])):
        candidates = [r for r in manifest["records"] if r["label"] == label and r["split"] == "train"]
        if len(candidates) < 2:
            raise ValueError("Each class needs at least two training objects")
        order = rng.permutation(len(candidates))
        count = min(len(candidates) - 1, max(1, round(0.1 * len(candidates))))
        rows.extend(candidates[i] for i in order[:count])
    return rows


def checkpoint_predictions(run, cache, split, device, cpu_threads):
    import torch
    import evaluate
    import train

    torch.set_num_threads(cpu_threads)
    args, _, _, rows, data, model = evaluate.load_run(run, cache, train.pick_device(device), split)
    args.workers = 0
    loader = train.make_loader(data, args, train.pick_device(device))
    predictions = []
    with torch.inference_mode():
        for inputs, _ in loader:
            predictions.extend(model(train.to_device(inputs, train.pick_device(device))).argmax(1).cpu().tolist())
    return rows, predictions


def build_payload(args):
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["failures"]:
        raise ValueError("Review cache failures before visualizing a partial dataset")
    candidates = sorted(args.runs.rglob("metrics.json"))
    if not candidates:
        raise ValueError(f"No completed runs found under {args.runs}")
    models, common_rows, common_seed = [], None, None
    for path in candidates:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["classes"] != manifest["classes"]:
            raise ValueError(f"Class names/order differ in {path}")
        config = metrics["config"]
        if args.split == "validation":
            seed = config.get("split_seed", 42)
            if common_seed is not None and common_seed != seed:
                raise ValueError("Compare validation runs with the same split seed")
            common_seed = seed
            rows = validation_rows(manifest, seed)
            scores = metrics["validation"]
        else:
            rows = [r for r in manifest["records"] if r["split"] == "test"]
            evaluation = path.parent / f"eval-{args.cache.name}.json"
            if evaluation.exists():
                scores = json.loads(evaluation.read_text(encoding="utf-8"))["test"]
            elif "test" in metrics:
                scores = metrics["test"]
            elif args.predict:
                scores = None
            else:
                raise ValueError(f"No test results in {path.parent}. Use --predict after configuration selection.")
        ids = [r["mesh"] for r in rows]
        if common_rows is not None and ids != [r["mesh"] for r in common_rows]:
            raise ValueError("Runs have different evaluation objects")
        common_rows = rows
        predictions = None
        if args.predict:
            print(f"Predicting {path.parent.name} on {args.device}...", flush=True)
            predicted_rows, predictions = checkpoint_predictions(path.parent, args.cache, args.split,
                                                                  args.device, args.cpu_threads)
            if [r["mesh"] for r in predicted_rows] != ids:
                raise ValueError("Prediction order differs from gallery order")
            matrix = np.zeros((len(manifest["classes"]),) * 2, dtype=int)
            np.add.at(matrix, ([r["label"] for r in rows], predictions), 1)
            if scores is not None and not np.array_equal(matrix, scores["confusion_matrix"]):
                raise ValueError(f"Checkpoint predictions differ from recorded results in {path.parent}")
        else:
            matrix = np.asarray(scores["confusion_matrix"])
        if matrix.shape != (len(manifest["classes"]),) * 2 or np.any(matrix < 0):
            raise ValueError(f"Invalid confusion matrix in {path}")
        support = np.bincount([r["label"] for r in rows], minlength=len(manifest["classes"]))
        if not np.array_equal(matrix.sum(1), support):
            raise ValueError(f"Confusion support differs from cache split in {path}")
        models.append({
            "name": path.parent.name, "model": config["model"], "input": config["input"],
            "seed": config["seed"], "k": config.get("k"), "matrix": matrix.tolist(),
            "predictions": predictions, "parameters": metrics.get("parameters"),
            "fit_seconds": metrics.get("fit_wall_seconds"),
            "accuracy": float(matrix.trace() / matrix.sum()),
        })
    raw = np.load(args.cache / "arrays" / "raw.npy", mmap_mode="r")
    objects = []
    for row in common_rows:
        points = np.asarray(raw[row["index"]])
        indices = np.linspace(0, len(points) - 1, min(args.points, len(points)), dtype=int)
        objects.append({"id": row["mesh"], "label": row["label"],
                        "points": np.round(points[indices], 4).tolist()})
    return {"classes": manifest["classes"], "split": args.split, "split_seed": common_seed,
            "cache": args.cache.name, "runs": models, "objects": objects,
            "point_count": raw.shape[1]}


def main(args):
    payload = build_payload(args)
    template = Path(__file__).with_name("shrec_viewer.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", chr(92) + "u003c")
    output = template.replace("/*__SHREC_DATA__*/null", encoded)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    print(f"Saved {len(payload['runs'])} runs and {len(payload['objects'])} shapes to {args.out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/shrec11-ablation-k8"))
    parser.add_argument("--runs", type=Path, default=Path("runs/shrec-e200-ablation"))
    parser.add_argument("--out", type=Path, default=Path("results/shrec-viewer.html"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--predict", action="store_true", help="attach per-object checkpoint predictions")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--points", type=int, default=512, help="display points per object")
    args = parser.parse_args()
    if args.points < 1 or args.cpu_threads < 1:
        parser.error("point count and CPU thread count must be positive")
    main(args)
