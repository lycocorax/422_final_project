"""Packed cache storage: one stacked .npy per array, read through memory maps.

A cache directory holds manifest.json (one record per object, with its row "index")
and arrays/<name>.npy with shape (objects, ...). One file per array keeps caches
small on filesystems with large allocation blocks (exFAT: 1 MB per file).
"""

from pathlib import Path

import numpy as np


class Arrays:
    """Lazily opened, memory-mapped arrays of a cache directory."""

    def __init__(self, root):
        self.root = Path(root)
        self._open = {}

    def __getitem__(self, name):
        if name not in self._open:
            path = self.root / f"{name}.npy"
            if not path.exists():
                raise KeyError(f"{path} not found")
            self._open[name] = np.load(path, mmap_mode="r")
        return self._open[name]

    def names(self):
        return sorted(p.stem for p in self.root.glob("*.npy"))


class ObjectView:
    """One object's arrays, indexed like the old per-object npz files: view["raw"]."""

    def __init__(self, arrays, index):
        self.arrays, self.index = arrays, index

    def __getitem__(self, name):
        return np.asarray(self.arrays[name][self.index])


def open_cache(cache):
    return Arrays(Path(cache) / "arrays")


def save_stacked(directory, samples):
    """samples: list of dicts with equal keys and shapes, in record order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in samples[0]:
        np.save(directory / f"{name}.npy", np.stack([s[name] for s in samples]).astype(np.float32))
