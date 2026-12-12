"""The creature's network as plain numpy: tanh layers, two orders a leg slot (post 19)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class WalkNet:
    def __init__(self, layers, log_std=None):
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]
        self.log_std = None if log_std is None else np.asarray(log_std, np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, np.float32)
        for w, b in self.layers[:-1]:
            h = np.tanh(h @ w + b)
        w, b = self.layers[-1]
        return h @ w + b


def save(net: WalkNet, path: Path) -> None:
    arrs = {}
    for i, (w, b) in enumerate(net.layers):
        arrs[f"w{i}"], arrs[f"b{i}"] = w, b
    if net.log_std is not None:
        arrs["log_std"] = net.log_std
    np.savez(path, **arrs)


def load(path: Path) -> WalkNet:
    z = np.load(path)
    n = sum(k.startswith("w") for k in z.files)
    return WalkNet([(z[f"w{i}"], z[f"b{i}"]) for i in range(n)],
                   z["log_std"] if "log_std" in z.files else None)  # fmt: skip
