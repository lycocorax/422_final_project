"""Evaluate trained runs on another cache's test split (robustness, E6) and time inference (E8).

The cache may be a perturbed copy made with prepare.py --perturb ... --splits test, or a
different point count. Results go to <run>/eval-<cache name>.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import models
import train


def load_run(run, cache, device):
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(**metrics["config"])
    args.cache, args.out = Path(cache), Path(run)
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["classes"] != metrics["classes"]:
        raise ValueError("cache classes differ from the run's classes")
    if args.input == "raw" or args.input == "recon":
        args.points = manifest["points"]  # evaluate every cached point (point-count robustness)
    rows = [row for row in manifest["records"] if row["split"] == "test"]
    data = train.load_inputs(args.cache, rows, args)
    example = data.tensors[0] if isinstance(data, TensorDataset) else None
    model = models.build(args.model, len(metrics["classes"]), example).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.eval()
    return args, metrics, manifest, rows, data, model


@torch.inference_mode()
def latency(model, data, device, batch_size, repeats=20):
    """Median forward seconds per object at a batch size (inputs already on the device)."""
    loader = DataLoader(data, batch_size=batch_size)
    inputs = train.to_device(next(iter(loader))[0], device)
    n = len(inputs["x"]) if isinstance(inputs, dict) else len(inputs)
    for _ in range(3):
        model(inputs)
    times = []
    for _ in range(repeats):
        train.synchronize(device)
        start = time.perf_counter()
        model(inputs)
        train.synchronize(device)
        times.append(time.perf_counter() - start)
    return float(np.median(times) / n)


def main(cli):
    device = train.pick_device(cli.device)
    for run in cli.run:
        args, metrics, manifest, rows, data, model = load_run(run, cli.cache, device)
        args.workers = 4
        loader = train.make_loader(data, args, device)
        result = {"cache": str(cli.cache), "perturb": manifest.get("perturb", "none"),
                  "points": manifest["points"], "test": train.evaluate(model, loader, device, len(metrics["classes"]))}
        if cli.latency:
            prep = {key: float(np.median([r[key] for r in manifest["records"]]))
                    for key in ("load_seconds", "sample_seconds", "spectral_seconds")}
            result["latency"] = {
                "forward_seconds_batch1": latency(model, data, device, 1),
                "forward_seconds_batch32": latency(model, data, device, 32),
                "median_preprocess_seconds": prep,
            }
        name = cli.name or Path(cli.cache).name
        (run / f"eval-{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"{run.name:40s} {name:24s} accuracy {result['test']['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--name", help="result name (default: the cache directory name)")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    main(parser.parse_args())
