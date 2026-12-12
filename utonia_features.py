"""Extract frozen Utonia features (mean- and max-pooled per object) for a prepared cache.

Uses the point-transformer-v3 package (pure PyTorch, runs on CUDA, MPS or CPU),
which loads the Pointcept/Utonia weights from Hugging Face (CC BY-NC 4.0).
Input per object: the cached raw points, mesh face normals at those points
(unoriented) and zero color, as the Utonia README suggests for missing color.
Writes <cache>/arrays/utonia_<preset>[_s<scale>].npy in record order.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import cache
import train


def embed_objects(model, coords, normals, scale, grid_size):
    colors = [np.zeros_like(c) for c in coords]
    out = model.embed(coords, colors, normals, scale=scale, grid_size=grid_size)
    return [torch.cat([f.mean(0), f.amax(0)]).cpu().numpy().astype(np.float32) for f in out]


def main(args):
    import point_transformer_v3 as ptv3

    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    device = train.pick_device(args.device)
    model = ptv3.load(args.preset, device=device, revision=args.revision)
    rows = manifest["records"]
    arrays = cache.open_cache(args.cache)
    feats, start = [None] * len(rows), time.perf_counter()
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        coords, normals = [], []
        for row in batch:
            coords.append(np.array(arrays["raw"][row["index"]], dtype=np.float32))
            normals.append(np.array(arrays["normal"][row["index"]], dtype=np.float32))
        out = embed_objects(model, coords, normals, args.scale, args.grid_size)
        for row, f in zip(batch, out, strict=True):
            feats[row["index"]] = f
        if (i // args.batch_size) % 20 == 0:
            print(f"{i + len(batch)}/{len(rows)}  {time.perf_counter() - start:.0f}s", flush=True)
    seconds = time.perf_counter() - start
    name = args.preset if args.scale is None else f"{args.preset}_s{args.scale:g}"
    np.save(args.cache / "arrays" / f"utonia_{name}.npy", np.stack(feats))
    (args.cache / "arrays" / f"utonia_{name}.json").write_text(json.dumps({
        "preset": args.preset, "scale": args.scale, "grid_size": args.grid_size, "device": str(device),
        "seconds": seconds, "objects": len(rows), "dims": int(feats[0].shape[0]),
        "weights": getattr(model, "weights_info", {}),
    }, indent=2, default=str), encoding="utf-8")
    print(f"wrote {len(feats)} features in {seconds:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--preset", default="utonia", choices=["utonia", "utonia_small", "utonia_tiny"])
    parser.add_argument("--revision", help="Hugging Face weight revision")
    parser.add_argument("--scale", type=float, help="coordinate scale before grid sampling (preset default: 0.5)")
    parser.add_argument("--grid-size", type=float, help="grid size after scaling (preset default: 0.01)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    main(parser.parse_args())
