"""Copy original SHREC11 OFF meshes into a reproducible 10/10 class split."""

import argparse
import json
import random
import shutil
from pathlib import Path


def organize(args):
    lines = [line.strip() for line in args.categories.read_text().splitlines() if line.strip()]
    if lines[:2] != ["PSB 1", "30 600"]:
        raise ValueError("Expected the original SHREC11 categories.txt with 30 classes and 600 shapes")
    meshes = {}
    for path in args.raw.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".off" and not path.name.startswith("._"):
            key = path.stem.lower()
            if key in meshes:
                raise ValueError(f"Duplicate mesh ID: {path}")
            meshes[key] = path
    rng = random.Random(args.seed)
    assignments, seen, position = [], set(), 2
    for _ in range(30):
        category, _, count = lines[position].split()
        if Path(category).name != category or category in {".", ".."}:
            raise ValueError("Invalid category name")
        if int(count) != 20:
            raise ValueError(f"Expected 20 shapes in {category}")
        ids = lines[position + 1:position + 21]
        position += 21
        rng.shuffle(ids)
        for index, mesh_id in enumerate(ids):
            key = f"t{int(mesh_id)}"
            if key in seen or key not in meshes:
                raise ValueError(f"Duplicate or missing mesh: {key}")
            seen.add(key)
            split = "train" if index < 10 else "test"
            assignments.append((meshes[key], Path(category) / split / f"T{int(mesh_id)}.off"))
    if position != len(lines) or len(assignments) != 600:
        raise ValueError("Unexpected category file contents")
    args.out.mkdir(parents=True, exist_ok=False)
    for source, relative in assignments:
        target = args.out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (args.out / "split.json").write_text(json.dumps({
        "seed": args.seed, "train_per_class": 10, "test_per_class": 10,
        "files": [relative.as_posix() for _, relative in assignments],
    }, indent=2), encoding="utf-8")
    print(f"Copied 600 meshes to {args.out}: 300 train, 300 test. Split seed {args.seed}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/shrec11"))
    parser.add_argument("--seed", type=int, default=0)
    organize(parser.parse_args())
