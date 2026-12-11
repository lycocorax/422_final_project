"""Train one classifier on a prepared cache and evaluate the validation-selected weights.

--model picks the network and --input the representation (PLAN.md, sections 6-7):

  point models  pointnet, pointnet2, dgcnn, transformer, ptv3   inputs: raw, recon
  vector models mlp, linear                                     inputs: coeff, coeff-dna, dna, heat, hks,
                                                                energy, invariant, all, utonia
  tokens        spectral token transformer                      input: tokens
  diffusionnet  DiffusionNet on the sampled points              input: diffusion
"""

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

import cache
import models

POINT_INPUTS = {"raw", "recon"}
# Invariant shape vectors cached by prepare.py with a geometric Laplacian.
VECTOR_FEATURES = {
    "dna": ["shape_dna"], "heat": ["heat_trace"], "hks": ["hks"], "energy": ["band_energy"],
    "invariant": ["shape_dna", "heat_trace", "hks", "band_energy"],
}
# All nonempty subsets of four summaries, with coefficients independently included.
ABLATION_FEATURES = {"coeff": ("coeff",)}
for size in range(1, 5):
    for groups in combinations(("dna", "heat", "hks", "energy"), size):
        ABLATION_FEATURES["-".join(groups)] = groups
        ABLATION_FEATURES["coeff-" + "-".join(groups)] = ("coeff", *groups)
VECTOR_INPUTS = {"coeff", "coeff-dna", "coeff-dna-hks-energy", "all", "utonia",
                 *VECTOR_FEATURES, *ABLATION_FEATURES}
COMPATIBLE = {
    **{name: POINT_INPUTS for name in models.POINT_MODELS},
    "mlp": VECTOR_INPUTS, "linear": VECTOR_INPUTS, "tokens": {"tokens"}, "diffusionnet": {"diffusion"},
}


def get_splits(records, classes, seed, train_fraction=1.0):
    """Stratified validation split (10% of train) and an optional stratified training subset."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    test = [row for row in records if row["split"] == "test"]
    for label, category in enumerate(classes):
        rows = [row for row in records if row["label"] == label and row["split"] == "train"]
        if len(rows) < 2:
            raise ValueError(f"{category} needs at least two cached train meshes")
        order = rng.permutation(len(rows))
        nval = min(len(rows) - 1, max(1, round(0.1 * len(rows))))
        val.extend(rows[i] for i in order[:nval])
        keep = order[nval:]
        # The subset is a prefix of a fixed permutation, so smaller fractions are nested.
        keep = keep[:max(1, round(train_fraction * len(keep)))]
        train.extend(rows[i] for i in keep)
    return train, val, test


def read_input(sample, name, k, points):
    if name == "raw":
        return sample["raw"][:points]
    if name == "recon":
        return sample[f"recon_{k}"][:points]
    if name == "coeff":
        return sample["coeff"][:k]
    if name == "coeff-dna":
        eigenvalues = sample["eigenvalues"][:k]
        log_eigenvalues = np.zeros_like(eigenvalues)
        np.log(np.maximum(eigenvalues, 1e-12), out=log_eigenvalues, where=eigenvalues > 0)
        return np.concatenate([sample["coeff"][:k].ravel(), log_eigenvalues])
    if name == "coeff-dna-hks-energy":
        return np.concatenate([read_input(sample, "coeff-dna", k, points), sample["hks"], sample["band_energy"]])
    if name in ABLATION_FEATURES and len(ABLATION_FEATURES[name]) > 1:
        return np.concatenate([read_input(sample, group, k, points).ravel()
                               for group in ABLATION_FEATURES[name]])
    if name == "all":
        return np.concatenate([sample["coeff"][:k].ravel(), read_input(sample, "invariant", k, points)])
    if name == "tokens":
        coeff = sample["coeff"][:k]
        energy = (coeff**2).sum(1)
        lam = torch.from_numpy(sample["eigenvalues"][:k].astype(np.float32))
        return np.concatenate([
            models.log_lambda(lam).numpy()[:, None], coeff, (energy / max(energy.sum(), 1e-12))[:, None],
        ], axis=1)
    # Only shape DNA is truncated to the first k eigenvalues; other vectors have fixed length.
    return np.concatenate([sample[f][:k] if f == "shape_dna" else sample[f] for f in VECTOR_FEATURES[name]])


class DiffusionDataset(Dataset):
    """DiffusionNet operators from diffusion_ops.py (memory-mapped; gradients densified per object)."""

    def __init__(self, ops_dir, records):
        self.ops_dir, self.records = Path(ops_dir), records
        self.arrays = None  # opened in each loader worker

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        if self.arrays is None:
            self.arrays = cache.Arrays(self.ops_dir)
        a, row = self.arrays, self.records[i]
        j = row["index"]
        return diffusion_input(cache.ObjectView(a, j)), row["label"]


def diffusion_input(sample):
    out = {name: torch.from_numpy(np.array(sample[name], dtype=np.float32))
           for name in ("x", "mass", "evals", "evecs")}
    n = len(out["mass"])
    idx = torch.from_numpy(np.array(sample["grad_index"], dtype=np.int64))
    for name in ("gradX", "gradY"):
        g = torch.zeros(n * n)
        # Padded entries have zero weight, so accumulated writes are harmless.
        g.index_put_((idx[0] * n + idx[1],), torch.from_numpy(np.array(sample[name], dtype=np.float32)), accumulate=True)
        out[name] = g.view(n, n)
    return out


def load_inputs(cache_dir, records, args):
    if args.input == "diffusion":
        return DiffusionDataset(cache_dir / "diffusion_ops", records)
    arrays = cache.open_cache(cache_dir)
    if args.input == "utonia":
        x = np.asarray(arrays[f"utonia_{args.utonia}"])[[row["index"] for row in records]]
    else:
        x = np.stack([read_input(cache.ObjectView(arrays, row["index"]), args.input, args.k, args.points)
                      for row in records])
    return TensorDataset(torch.from_numpy(x.astype(np.float32)), torch.tensor([row["label"] for row in records]))


class DeviceLoader:
    """Batches of an in-memory TensorDataset held on the device (no per-sample Python overhead)."""

    def __init__(self, dataset, batch_size, device, shuffle=False, seed=0, drop_last=False):
        self.x, self.y = (t.to(device) for t in dataset.tensors)
        self.batch_size, self.shuffle, self.drop_last = batch_size, shuffle, drop_last
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        n = len(self.y)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        order = order.to(self.y.device)
        for i in range(len(self)):
            j = order[i * self.batch_size:(i + 1) * self.batch_size]
            yield self.x[j], self.y[j]


def make_loader(dataset, args, device, shuffle=False):
    if isinstance(dataset, TensorDataset):
        return DeviceLoader(dataset, args.batch_size, device, shuffle, args.seed,
                            drop_last=shuffle and len(dataset) > args.batch_size)
    workers = args.workers
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(args.seed),
                      drop_last=shuffle and len(dataset) > args.batch_size, persistent_workers=shuffle and workers > 0)


def to_device(inputs, device):
    if isinstance(inputs, dict):
        return {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
    return inputs.to(device, non_blocking=True)


def augment(points, generator):
    """Random anisotropic scaling in [2/3, 3/2] and translation in [-0.2, 0.2] (DGCNN recipe)."""
    B = points.shape[0]
    scale = torch.empty(B, 1, 3).uniform_(2 / 3, 3 / 2, generator=generator)
    shift = torch.empty(B, 1, 3).uniform_(-0.2, 0.2, generator=generator)
    return points * scale.to(points.device) + shift.to(points.device)


@torch.inference_mode()
def evaluate(model, loader, device, nclasses):
    model.eval()
    matrix = np.zeros((nclasses, nclasses), dtype=np.int64)
    for inputs, labels in loader:
        predicted = model(to_device(inputs, device)).argmax(dim=1).cpu().numpy()
        np.add.at(matrix, (labels.cpu().numpy(), predicted), 1)
    correct, support = matrix.diagonal(), matrix.sum(axis=1)
    present = support > 0
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "mean_class_accuracy": float((correct[present] / support[present]).mean()),
        "per_class_accuracy": np.where(present, correct / np.maximum(support, 1), np.nan).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def synchronize(device):
    # GPU work is asynchronous; wait for it so the training timer is accurate.
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this PyTorch environment")
    return device


def check_args(args, manifest):
    if args.input not in COMPATIBLE[args.model]:
        raise ValueError(f"--model {args.model} takes --input from {sorted(COMPATIBLE[args.model])}")
    spectral_input = args.input not in {"raw", "utonia", "diffusion"}
    if spectral_input:
        prefix_inputs = {"coeff", "coeff-dna", "coeff-dna-hks-energy", "dna", "invariant", "all", "tokens",
                         *ABLATION_FEATURES}
        if args.input in prefix_inputs:
            if not 1 <= args.k <= max(manifest["k"]):
                raise ValueError(f"choose --k between 1 and {max(manifest['k'])}")
        elif args.k not in manifest["k"]:
            raise ValueError(f"choose --k from cache values {manifest['k']}")
    needs_features = (args.input in VECTOR_FEATURES or args.input in {"all", "coeff-dna-hks-energy"}
                      or any(group != "coeff" for group in ABLATION_FEATURES.get(args.input, ())))
    if needs_features and manifest.get("laplacian", "graph") not in ("cotan", "robust", "points", "points-graph"):
        raise ValueError("invariant features need a geometric or unweighted point-cloud Laplacian cache")
    if args.points is None:
        args.points = manifest["points"]
    if not 1 <= args.points <= manifest["points"]:
        raise ValueError(f"choose a point count between 1 and {manifest['points']}")
    if args.input == "utonia":
        features = args.cache / "arrays" / f"utonia_{args.utonia}.npy"
        if not features.is_file():
            raise FileNotFoundError(
                f"Missing frozen features at {features}. Run utonia_features.py on this cache "
                "with the matching --preset and --scale before training."
            )
    if args.input == "diffusion":
        operator_dir = args.cache / "diffusion_ops"
        required = ("x", "mass", "evals", "evecs", "grad_index", "gradX", "gradY")
        missing = [name for name in required if not (operator_dir / f"{name}.npy").is_file()]
        timing = operator_dir / "timing.json"
        if missing or not timing.is_file():
            raise FileNotFoundError(
                f"Incomplete DiffusionNet operators at {operator_dir}. "
                f"Run diffusion_ops.py --cache {args.cache} before training."
            )
        if json.loads(timing.read_text(encoding="utf-8"))["failures"]:
            raise ValueError(f"DiffusionNet operator preparation has failures. Inspect {timing} and rebuild.")


def train(args):
    fit_start = time.perf_counter()
    if min(args.epochs, args.batch_size) < 1 or not 0 < args.train_fraction <= 1:
        raise ValueError("epochs and batch size must be positive; train fraction in (0, 1]")
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["failures"] and not args.allow_skipped:
        raise ValueError("review manifest failures before running with --allow-skipped")
    check_args(args, manifest)
    classes = manifest["classes"]
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    train_rows, val_rows, test_rows = get_splits(manifest["records"], classes, args.split_seed, args.train_fraction)
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Loading {args.input} inputs for {len(train_rows)} training and {len(val_rows)} validation objects "
          f"on {device}...", flush=True)
    load_start = time.perf_counter()
    train_set = load_inputs(args.cache, train_rows, args)
    val_set = load_inputs(args.cache, val_rows, args)
    load_seconds = time.perf_counter() - load_start
    print(f"Inputs loaded in {load_seconds:.1f}s. Building {args.model} and preparing batches...", flush=True)
    train_loader = make_loader(train_set, args, device, shuffle=True)
    val_loader = make_loader(val_set, args, device)
    nclasses = len(classes)
    example = train_set.tensors[0] if isinstance(train_set, TensorDataset) else None
    model = models.build(args.model, nclasses, example).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warmup = min(args.warmup_epochs * len(train_loader), steps // 2)
    def lr_factor(step):  # linear warmup, then cosine decay to zero
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + np.cos(np.pi * min(1.0, (step - warmup) / max(steps - warmup, 1))))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    augment_points = args.input in POINT_INPUTS and not args.no_augment
    aug_generator = torch.Generator().manual_seed(args.seed + 1)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float16,
                              enabled=args.amp and device.type != "cpu")
    history, best_accuracy, best_epoch = [], -1.0, 0
    checkpoint = args.out / "best.pt"
    for epoch in range(1, args.epochs + 1):
        print(f"Training epoch {epoch}/{args.epochs} ({len(train_loader)} batches)...", flush=True)
        model.train()
        loss_sum = torch.zeros((), device=device)
        synchronize(device)
        start = time.perf_counter()
        last_progress = start
        for batch_index, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = to_device(inputs, device), labels.to(device)
            if augment_points:
                inputs = augment(inputs, aug_generator)
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                loss = criterion(model(inputs).float(), labels)
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += loss.detach() * len(labels)
            now = time.perf_counter()
            if now - last_progress >= 10:
                print(f"  epoch {epoch}/{args.epochs}  batch {batch_index}/{len(train_loader)}  "
                      f"elapsed {now - start:.1f}s", flush=True)
                last_progress = now
        synchronize(device)
        seconds = time.perf_counter() - start
        print(f"Validating epoch {epoch}/{args.epochs}...", flush=True)
        val = evaluate(model, val_loader, device, nclasses)
        accuracy = val["mean_class_accuracy"]
        history.append({
            "epoch": epoch, "train_loss": loss_sum.item() / len(train_set),
            "train_seconds": seconds, "val_accuracy": val["accuracy"],
            "val_mean_class_accuracy": accuracy,
        })
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch {epoch:03d}  loss {history[-1]['train_loss']:.3f}  val macro accuracy {accuracy:.3f}  "
              f"train {seconds:.1f}s", flush=True)
    print(f"Evaluating selected checkpoint from epoch {best_epoch}...", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    result = {
        "config": vars(args) | {"cache": str(args.cache), "out": str(args.out)},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "classes": classes,
        "split_sizes": [len(train_rows), len(val_rows), len(test_rows)],
        "float_inputs": int(example[0].numel()) if example is not None else None,
        "parameters": models.count_parameters(model),
        "best_epoch": best_epoch,
        "load_seconds": load_seconds,
        "training_seconds": sum(row["train_seconds"] for row in history),
        "history": history,
        "validation": evaluate(model, val_loader, device, nclasses),
    }
    synchronize(device)
    result["fit_wall_seconds"] = time.perf_counter() - fit_start
    if args.test:
        print("Loading and evaluating the test split...", flush=True)
        test_loader = make_loader(load_inputs(args.cache, test_rows, args), args, device)
        result["test"] = evaluate(model, test_loader, device, nclasses)
        print(f"test accuracy {result['test']['accuracy']:.4f}  "
              f"mean class accuracy {result['test']['mean_class_accuracy']:.4f}")
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved checkpoint and metrics to {args.out}. Fit wall time {result['fit_wall_seconds']:.1f}s.", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=sorted(COMPATIBLE), required=True)
    p.add_argument("--input", required=True,
                   choices=sorted(POINT_INPUTS | VECTOR_INPUTS | {"tokens", "diffusion"}))
    p.add_argument("--k", type=int, default=32, help="spectral modes for coeff/recon/tokens/dna/all")
    p.add_argument("--points", type=int, help="points per object for point inputs (default: all cached)")
    p.add_argument("--utonia", default="utonia", help="feature file utonia_<name>.npz for --input utonia")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--train-fraction", type=float, default=1.0, help="stratified subset of the training split")
    p.add_argument("--no-augment", action="store_true", help="disable point scale/shift augmentation")
    p.add_argument("--amp", action="store_true", help="fp16 (MPS) or bf16 (CUDA) autocast")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4, help="loader workers for --input diffusion")
    p.add_argument("--allow-skipped", action="store_true")
    p.add_argument("--test", action="store_true", help="evaluate the official held-out split")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
