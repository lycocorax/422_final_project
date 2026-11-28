"""Train one classifier and evaluate the validation-selected weights."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class PointClassifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, classes))

    def forward(self, points):
        return self.head(self.encoder(points).amax(dim=1))


def get_splits(records, classes, seed):
    rng = np.random.default_rng(seed)
    train, val = [], []
    test = [row for row in records if row["split"] == "test"]
    for label, category in enumerate(classes):
        rows = [row for row in records if row["label"] == label and row["split"] == "train"]
        if len(rows) < 2 or not any(row["label"] == label for row in test):
            raise ValueError(f"{category} needs at least two cached train meshes and one test mesh")
        order = rng.permutation(len(rows))
        nval = min(len(rows) - 1, max(1, round(0.1 * len(rows))))
        val.extend(rows[i] for i in order[:nval])
        train.extend(rows[i] for i in order[nval:])
    return train, val, test


def load_split(cache, records, feature, count):
    inputs = []
    for row in records:
        with np.load(cache / row["file"]) as sample:
            inputs.append(sample[feature][:count])
    return TensorDataset(
        torch.from_numpy(np.stack(inputs)),
        torch.tensor([row["label"] for row in records]),
    )


@torch.inference_mode()
def evaluate(model, loader, device, nclasses):
    model.eval()
    matrix = np.zeros((nclasses, nclasses), dtype=np.int64)
    for inputs, labels in loader:
        predicted = model(inputs.to(device)).argmax(dim=1).cpu().numpy()
        np.add.at(matrix, (labels.numpy(), predicted), 1)
    correct = matrix.diagonal()
    return {
        "accuracy": float(correct.sum() / matrix.sum()),
        "mean_class_accuracy": float((correct / matrix.sum(axis=1)).mean()),
        "per_class_accuracy": (correct / matrix.sum(axis=1)).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def train(args):
    if min(args.epochs, args.batch_size) < 1:
        raise ValueError("epochs and batch size must be positive")
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["failures"] and not args.allow_skipped:
        raise ValueError("review manifest failures before running with --allow-skipped")
    if args.model == "coeff" and args.points is not None:
        raise ValueError("use --k to set coefficient input size")
    classes = manifest["classes"]
    if args.model in {"coeff", "recon"} and args.k not in manifest["k"]:
        raise ValueError(f"choose --k from cache values {manifest['k']}")
    feature = f"recon_{args.k}" if args.model == "recon" else args.model
    count = manifest["points"] if args.points is None else args.points
    if args.model == "coeff":
        count = args.k
    if args.model != "coeff" and not 1 <= count <= manifest["points"]:
        raise ValueError(f"choose a point count between 1 and {manifest['points']}")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device != "auto":
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    train_rows, val_rows, test_rows = get_splits(manifest["records"], classes, args.split_seed)
    args.out.mkdir(parents=True, exist_ok=False)
    train_loader = DataLoader(
        load_split(args.cache, train_rows, feature, count), batch_size=args.batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(load_split(args.cache, val_rows, feature, count), batch_size=args.batch_size)
    nclasses = len(classes)
    if args.model == "coeff":
        model = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * count, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, nclasses),
        )
    else:
        model = PointClassifier(nclasses)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_accuracy = -1.0
    checkpoint = args.out / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for inputs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(labels)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        val = evaluate(model, val_loader, device, nclasses)
        accuracy = val["mean_class_accuracy"]
        history.append({
            "epoch": epoch, "train_loss": loss_sum.item() / len(train_rows),
            "train_seconds": seconds, "val_accuracy": val["accuracy"],
            "val_mean_class_accuracy": accuracy,
        })
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch {epoch:02d}  val macro accuracy {accuracy:.3f}  train {seconds:.2f}s", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    validation = evaluate(model, val_loader, device, nclasses)
    result = {
        "config": vars(args) | {"cache": str(args.cache), "out": str(args.out)},
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "classes": classes,
        "split_sizes": [len(train_rows), len(val_rows), len(test_rows)],
        "float_inputs": 3 * count,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "training_seconds": sum(row["train_seconds"] for row in history),
        "history": history,
        "validation": validation,
    }
    if args.test:
        test_loader = DataLoader(
            load_split(args.cache, test_rows, feature, count), batch_size=args.batch_size,
        )
        result["test"] = evaluate(model, test_loader, device, nclasses)
        print(f"test accuracy {result['test']['accuracy']:.3f}")
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=["raw", "coeff", "recon"], required=True)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--points", type=int)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--allow-skipped", action="store_true")
    parser.add_argument("--test", action="store_true", help="evaluate the official held-out split")
    train(parser.parse_args())
