"""Export shape classification runs and sampled shapes to an offline HTML viewer.

Use --predict to attach checkpoint predictions to individual cached shapes.
Without it, galleries show class examples and do not identify individual errors.
"""

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np


def pack_preview(points):
    """Pack coordinates at the viewer's existing four-decimal display precision."""
    quantized = np.rint(np.asarray(points, dtype=np.float64) * 10000)
    if np.any(np.abs(quantized) > np.iinfo(np.int16).max):
        return {"points": np.round(points, 4).tolist()}
    return {"points_i16": base64.b64encode(quantized.astype("<i2").tobytes()).decode("ascii")}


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


def reported_timings(path):
    """Read timing values from the published ablation table, when supplied."""
    if path is None:
        return {}
    timings = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = line.removesuffix(chr(92) * 2).split("&")
        name = cells[0].strip()
        if len(cells) != 12 or not re.fullmatch(r"[a-z0-9-]+", name):
            continue
        fit, prep, total, cpu_prep, cpu_predict, cpu_p50, cpu_p95 = map(float, cells[5:])
        timings[name] = {
            "fit_seconds": fit, "prep_seconds": prep, "total_seconds": total,
            "cpu_prep_ms": cpu_prep, "cpu_predict_ms": cpu_predict,
            "cpu_p50_ms": cpu_p50, "cpu_p95_ms": cpu_p95,
        }
    if not timings:
        raise ValueError(f"No timing rows found in {path}")
    return timings


def build_payload(args):
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["failures"]:
        raise ValueError("Review cache failures before visualizing a partial dataset")
    additional = getattr(args, "additional_runs", [])
    explicit_paths = getattr(args, "metrics_paths", None)
    use_run_cache = bool(additional or explicit_paths or getattr(args, "use_run_cache", False))
    candidates = explicit_paths
    if candidates is None:
        candidates = sorted(args.runs.rglob("metrics.json"))
        for root in additional:
            candidates.extend(sorted(root.rglob("metrics.json")))
    if not candidates:
        raise ValueError(f"No completed runs found under {args.runs}")
    timings = reported_timings(args.timing_table)
    models, common_rows, common_seed = [], None, None
    manifests = {args.cache.resolve(): manifest}
    for path in candidates:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["classes"] != manifest["classes"]:
            raise ValueError(f"Class names/order differ in {path}")
        config = metrics["config"]
        if config["model"] == "mlp" and (
            "energy" in config["input"].split("-") or config["input"] in {"all", "invariant"}
        ):
            continue
        run_cache = Path(config["cache"]) if use_run_cache else args.cache
        cache_key = run_cache.resolve()
        if cache_key not in manifests:
            run_manifest = json.loads((run_cache / "manifest.json").read_text(encoding="utf-8"))
            keys = ("index", "mesh", "split", "label")
            for a, b in zip(manifest["records"], run_manifest["records"], strict=True):
                if any(a[key] != b[key] for key in keys):
                    raise ValueError(f"Cache rows differ for {path}")
            manifests[cache_key] = run_manifest
        run_manifest = manifests[cache_key]
        evaluation = path.parent / f"eval-{run_cache.name}.json"
        test_scores = metrics.get("test")
        if evaluation.exists():
            test_scores = json.loads(evaluation.read_text(encoding="utf-8"))["test"]
        heldout = path.parent / "eval-held-out-test.json"
        if heldout.exists():
            saved = json.loads(heldout.read_text(encoding="utf-8"))
            if Path(saved["cache"]).resolve() == run_cache.resolve():
                test_scores = saved["test"]
        if args.split == "validation":
            seed = config.get("split_seed", 42)
            if common_seed is not None and common_seed != seed:
                raise ValueError("Compare validation runs with the same split seed")
            common_seed = seed
            rows = validation_rows(manifest, seed)
            scores = metrics["validation"]
        else:
            rows = [r for r in manifest["records"] if r["split"] == "test"]
            scores = test_scores
            if scores is None and not args.predict:
                raise ValueError(f"No test results in {path.parent}. Use --predict after configuration selection.")
        ids = [r["mesh"] for r in rows]
        if common_rows is not None and ids != [r["mesh"] for r in common_rows]:
            raise ValueError("Runs have different evaluation objects")
        common_rows = rows
        predictions = None
        if args.predict:
            print(f"Predicting {path.parent.name} on {args.device}...", flush=True)
            predicted_rows, predictions = checkpoint_predictions(path.parent, run_cache, args.split,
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
        accuracy = float(matrix.trace() / matrix.sum())
        fit_seconds = metrics.get("fit_wall_seconds")
        reported = None
        if run_manifest["laplacian"] != "points-graph":
            reported = timings.get(f"{config['model']}-{config['input']}")
        if reported is not None and (fit_seconds is None or abs(reported["fit_seconds"] - fit_seconds) > .005):
            reported = None
        latency_path = path.parent / "eval-validation-cpu-timing.json"
        if reported is None and latency_path.exists():
            latency = json.loads(latency_path.read_text(encoding="utf-8"))["end_to_end_latency"]
            reported = {
                "cpu_prep_ms": latency["preprocessing"]["median_seconds"] * 1000,
                "cpu_predict_ms": latency["without_preprocessing"]["median_seconds"] * 1000,
                "cpu_p50_ms": latency["median_seconds"] * 1000,
                "cpu_p95_ms": latency["p95_seconds"] * 1000,
            }
        prep_path = path.parent / "training-prep.json"
        if prep_path.exists():
            prep = json.loads(prep_path.read_text(encoding="utf-8"))
            reported = {**(reported or {}), "prep_seconds": prep["wall_seconds"],
                        "total_seconds": prep["wall_seconds"] + fit_seconds,
                        "prep_scope": prep["input_boundary"]}
        if reported is not None and config["model"] == "pointnet":
            reported = {key: value for key, value in reported.items()
                        if key not in {"prep_seconds", "total_seconds"}}
        models.append({
            "name": path.parent.name, "model": config["model"], "input": config["input"],
            "seed": config["seed"], "k": config.get("k") if config["model"] == "mlp" else None,
            "matrix": matrix.tolist(),
            "predictions": predictions, "parameters": metrics.get("parameters"),
            "float_inputs": metrics.get("float_inputs"),
            "fit_seconds": fit_seconds, "training_seconds": metrics.get("training_seconds"),
            "validation_accuracy": metrics["validation"]["accuracy"],
            "test_accuracy": accuracy if args.split == "test" else (test_scores or {}).get("accuracy"),
            "reported_timing": reported, "accuracy": accuracy,
            "laplacian": run_manifest["laplacian"] if config["model"] == "mlp" else None,
        })
    if not models:
        raise ValueError("No configurations remain for visualization")
    raw = np.load(args.cache / "arrays" / "raw.npy", mmap_mode="r")
    objects = []
    for row in common_rows:
        points = np.asarray(raw[row["index"]])
        indices = np.linspace(0, len(points) - 1, min(args.points, len(points)), dtype=int)
        objects.append({"id": row["mesh"], "label": row["label"], **pack_preview(points[indices])})
    return {"classes": manifest["classes"], "split": args.split, "split_seed": common_seed,
            "cache": args.cache.name, "runs": models, "objects": objects,
            "point_count": raw.shape[1]}


def main(args):
    write_viewer(build_payload(args), args.out)


def write_viewer(payload, out):
    template = (Path(__file__).parent / "templates/shrec_viewer.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", chr(92) + "u003c")
    output = template.replace("/*__SHREC_DATA__*/null", encoded)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(output, encoding="utf-8")
    print(f"Saved {len(payload['runs'])} runs and {len(payload['objects'])} shapes to {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--additional-runs", type=Path, nargs="+", default=[],
                        help="add runs evaluated on their own matched caches")
    parser.add_argument("--use-run-cache", action="store_true",
                        help="use each checkpoint's recorded input cache and --cache for the gallery")
    parser.add_argument("--out", type=Path, default=Path("runs/test-viewer.html"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--timing-table", type=Path, help="include published timing from the SHREC ablation LaTeX table")
    parser.add_argument("--predict", action="store_true", help="attach per-object checkpoint predictions")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--points", type=int, default=768, help="display points per object")
    args = parser.parse_args()
    if args.points < 1 or args.cpu_threads < 1:
        parser.error("point count and CPU thread count must be positive")
    main(args)
