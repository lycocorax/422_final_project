"""Run SHREC references and the full coefficient-by-summary MLP ablation."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from train import ABLATION_FEATURES


def main(args):
    def run(command):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)

    if args.prepare:
        if (args.cache / "manifest.json").exists():
            manifest = json.loads((args.cache / "manifest.json").read_text())
            if manifest["laplacian"] != "points" or manifest["points"] != 1024 or manifest["k"] != [args.k]:
                raise ValueError("Preparation cache differs from the requested single-budget experiment")
            if manifest["failures"]:
                raise ValueError("Inspect cache preparation failures before continuing")
        else:
            run([sys.executable, "prepare.py", "--root", str(args.root), "--out", str(args.cache),
                 "--points", "1024", "--k", str(args.k), "--workers", str(args.workers)])
        # These commands rebuild their own artifacts. Use --prepare once per experiment.
        run([sys.executable, "utonia_features.py", "--cache", str(args.cache), "--device", "cuda"])
        run([sys.executable, "diffusion_ops.py", "--cache", str(args.cache),
             "--k", str(args.diffusion_k), "--workers", str(args.workers)])

    jobs = [("pointnet", "raw"), ("linear", "utonia"), ("diffusionnet", "diffusion")]
    jobs += [("mlp", name) for name in ABLATION_FEATURES]
    print(f"{len(jobs)} configurations per seed, {len(jobs) * len(args.seeds)} total runs", flush=True)
    for seed in args.seeds:
        for model, features in jobs:
            output = args.out / f"{model}-{features}-k{args.k}-s{seed}"
            config = dict(cache=str(args.cache), model=model, input=features, k=args.k,
                          epochs=args.epochs, seed=seed, split_seed=args.split_seed, no_augment=True)
            metrics = output / "metrics.json"
            if metrics.exists():
                saved = json.loads(metrics.read_text())["config"]
                if any(saved.get(key) != value for key, value in config.items()):
                    raise ValueError(f"Existing run configuration differs: {output}")
                print(f"Completed, skipping training: {output}", flush=True)
            else:
                if output.exists():
                    raise FileExistsError(f"Incomplete run at {output}. Choose a new --out root or inspect it.")
                command = [sys.executable, "train.py", "--out", str(output), "--device", "cuda", "--no-augment"]
                for key, value in config.items():
                    if key != "no_augment":
                        command += ["--" + key.replace("_", "-"), str(value)]
                run(command)
            if args.evaluate:
                run([sys.executable, "evaluate.py", "--run", str(output), "--cache", str(args.cache),
                     "--split", "validation", "--latency", "--end-to-end",
                     "--inference-samples", str(args.inference_samples), "--device", "cuda"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/shrec11"))
    parser.add_argument("--cache", type=Path, default=Path("data/shrec11-ablation-k8"))
    parser.add_argument("--out", type=Path, default=Path("runs/shrec-e200-ablation"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--diffusion-k", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="validation accuracy and both inference timers")
    parser.add_argument("--inference-samples", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    main(parser.parse_args())
