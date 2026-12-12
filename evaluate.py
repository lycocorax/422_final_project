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

import cache as storage
import models
import train


def load_run(run, cache, device, split="test"):
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(**metrics["config"])
    args.cache, args.out = Path(cache), Path(run)
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["classes"] != metrics["classes"]:
        raise ValueError("cache classes differ from the run's classes")
    if args.input == "raw" or args.input == "recon":
        args.points = manifest["points"]  # evaluate every cached point (point-count robustness)
    if split == "validation":
        _, rows, _ = train.get_splits(manifest["records"], metrics["classes"], args.split_seed)
    else:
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


@torch.inference_mode()
def end_to_end_latency(model, args, manifest, rows, device, count):
    """Time batch-one predictions from sampled points already in host memory."""
    arrays = storage.open_cache(args.cache)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(rows), size=min(count, len(rows)), replace=False)
    rows = [rows[i] for i in indices]
    points = [np.array(arrays["raw"][row["index"]][:args.points], dtype=np.float32) for row in rows]
    normals = [None] * len(rows)

    if args.input == "raw":
        def prepare_input(x, normal):
            return torch.from_numpy(x).unsqueeze(0)
    elif args.input == "utonia":
        import point_transformer_v3 as ptv3
        from utonia_features import embed_objects

        metadata = json.loads((args.cache / "arrays" / f"utonia_{args.utonia}.json").read_text(encoding="utf-8"))
        revision = metadata.get("weights", {}).get("backbone", {}).get("revision")
        encoder = ptv3.load(metadata["preset"], device=device, revision=revision)
        normals = [np.array(arrays["normal"][row["index"]], dtype=np.float32) for row in rows]

        def prepare_input(x, normal):
            feature, = embed_objects(encoder, [x], [normal], metadata["scale"], metadata["grid_size"])
            return torch.from_numpy(feature).unsqueeze(0)
    elif args.input == "diffusion":
        from diffusion_ops import point_operators

        metadata = json.loads((args.cache / "diffusion_ops" / "timing.json").read_text(encoding="utf-8"))

        def prepare_input(x, normal):
            ops = point_operators(x, metadata["k"])
            ops["evecs"] = ops["evecs"].astype(np.float16)
            return {name: value.unsqueeze(0) for name, value in train.diffusion_input({"x": x, **ops}).items()}
    elif "solve_budget" in manifest and args.input in train.ABLATION_FEATURES:
        from spectral import point_sweep_features

        def prepare_input(x, normal):
            sample = point_sweep_features(
                x, (args.k,), train.ABLATION_FEATURES[args.input], rng, manifest["solve_budget"],
            )[args.k]
            return torch.from_numpy(train.read_input(sample, args.input, args.k, len(x))).unsqueeze(0)
    elif args.input in ({"coeff", "coeff-dna", "coeff-dna-hks-energy", "invariant", "all"}
                       | set(train.ABLATION_FEATURES)) and manifest["laplacian"] in {"points", "points-graph"}:
        import spectral
        from prepare import spectrum

        def prepare_input(x, normal):
            stiffness, mass = spectral.point_cloud_laplacian(x)
            if manifest["laplacian"] == "points-graph":
                stiffness, mass = spectral.unweighted_like(stiffness), np.ones(len(x))
            else:
                mass = mass / mass.sum()
            needs_summaries = (args.input in {"coeff-dna-hks-energy", "invariant", "all"}
                               or any(group in {"heat", "hks", "energy"}
                                      for group in train.ABLATION_FEATURES.get(args.input, ())))
            modes = max(manifest["k"]) if needs_summaries else args.k
            coeff, _, _, _, eigenvalues, _, extra = spectrum(x, stiffness, mass, modes, rng, needs_summaries)
            sample = {"coeff": coeff, "eigenvalues": eigenvalues, **(extra or {})}
            if args.input == "dna" and "shape_dna" not in sample:
                dna = np.zeros_like(eigenvalues)
                np.log(np.maximum(eigenvalues, 1e-12), out=dna, where=eigenvalues > 0)
                sample["shape_dna"] = dna
            features = train.read_input(sample, args.input, args.k, len(x))
            return torch.from_numpy(features.astype(np.float32)).unsqueeze(0)
    else:
        raise ValueError(f"end-to-end timing is unavailable for input {args.input!r} and this operator")

    def predict(x, normal):
        inputs = train.to_device(prepare_input(x, normal), device)
        return model(inputs).argmax(dim=1).item()

    for x, normal in zip(points[:3], normals[:3]):
        predict(x, normal)
    times, preprocessing_times, transfer_times, prepared_times = [], [], [], []
    for x, normal in zip(points, normals):
        train.synchronize(device)
        start = time.perf_counter()
        prepared = prepare_input(x, normal)
        train.synchronize(device)
        prepared_at = time.perf_counter()
        inputs = train.to_device(prepared, device)
        train.synchronize(device)
        transferred_at = time.perf_counter()
        model(inputs).argmax(dim=1).item()
        train.synchronize(device)
        finished_at = time.perf_counter()
        preprocessing_times.append(prepared_at - start)
        transfer_times.append(transferred_at - prepared_at)
        prepared_times.append(finished_at - transferred_at)
        times.append(finished_at - start)
    return {
        "samples": len(times), "batch_size": 1,
        "input_boundary": "host XYZ and precomputed normals for Utonia" if args.input == "utonia" else "host XYZ",
        "median_seconds": float(np.median(times)), "p95_seconds": float(np.percentile(times, 95)),
        "without_preprocessing": {
            "input_boundary": "prepared inputs on device; forward pass and class prediction",
            "median_seconds": float(np.median(prepared_times)),
            "p95_seconds": float(np.percentile(prepared_times, 95)),
        },
        "preprocessing": {
            "median_seconds": float(np.median(preprocessing_times)),
            "p95_seconds": float(np.percentile(preprocessing_times, 95)),
        },
        "transfer": {
            "median_seconds": float(np.median(transfer_times)),
            "p95_seconds": float(np.percentile(transfer_times, 95)),
        },
    }


def main(cli):
    device = train.pick_device(cli.device)
    if cli.cpu_threads is not None:
        torch.set_num_threads(cli.cpu_threads)
    for run in cli.run:
        args, metrics, manifest, rows, data, model = load_run(run, cli.cache, device, cli.split)
        args.workers = 4
        loader = train.make_loader(data, args, device)
        result = {"cache": str(cli.cache), "perturb": manifest.get("perturb", "none"),
                  "points": manifest["points"], "device": str(device),
                  "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  "cpu_threads": torch.get_num_threads(),
                  cli.split: train.evaluate(model, loader, device, len(metrics["classes"]))}
        if cli.latency or cli.end_to_end:
            result["latency"] = {
                "forward_seconds_batch1": latency(model, data, device, 1),
                "forward_seconds_batch32": latency(model, data, device, 32),
            }
            if "solve_budget" not in manifest:
                result["latency"]["median_preprocess_seconds"] = {
                    key: float(np.median([r[key] for r in manifest["records"]]))
                    for key in ("load_seconds", "sample_seconds", "spectral_seconds")
                }
        if cli.end_to_end:
            result["end_to_end_latency"] = end_to_end_latency(model, args, manifest, rows, device, cli.inference_samples)
            timing = result["end_to_end_latency"]
            print(f"{run.name}: inference median "
                  f"{timing['without_preprocessing']['median_seconds'] * 1000:.3f} ms prepared, "
                  f"{timing['median_seconds'] * 1000:.3f} ms including preprocessing and transfer",
                  flush=True)
        name = cli.name or Path(cli.cache).name + ("-validation" if cli.split == "validation" else "")
        (run / f"eval-{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"{run.name:40s} {name:24s} accuracy {result[cli.split]['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--name", help="result name (default: the cache directory name)")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--end-to-end", action="store_true", help="time batch-one prediction including online preprocessing")
    parser.add_argument("--inference-samples", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--cpu-threads", type=int, help="set PyTorch's CPU thread count")
    cli = parser.parse_args()
    if cli.inference_samples < 1:
        parser.error("--inference-samples must be positive")
    main(cli)
