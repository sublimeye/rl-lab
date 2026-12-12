"""Site files for post 19: the networks, and the fixture that ties the browser's copy to this one.

uv run experiments/019-walk/export.py --parity            (numpy only)
uv run experiments/019-walk/export.py --nets many1:many plain1:plain
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import gait  # noqa: E402
import walk_env as we  # noqa: E402
from walk_net import WalkNet, load  # noqa: E402

SITE = HERE.parents[1] / "site"
DATA = SITE / "public" / "data" / "019-walk"


def pack(net: WalkNet) -> bytes:
    """How many sizes, the sizes, then each layer's weights and offsets, all 32-bit."""
    sizes = [net.layers[0][0].shape[0]] + [w.shape[1] for w, _ in net.layers]
    out = struct.pack(f"<{len(sizes) + 1}I", len(sizes), *sizes)
    for w, b in net.layers:
        out += w.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    return out


def wide(net: WalkNet, x: np.ndarray) -> np.ndarray:
    """The network in 64-bit, as the browser runs it."""
    h = x.astype(float)
    for w, b in net.layers[:-1]:
        h = np.tanh(h @ w.astype(float) + b.astype(float))
    w, b = net.layers[-1]
    return h @ w.astype(float) + b.astype(float)


def state(h: we.Herd) -> list[float]:
    k = int(h.body.on[0].sum())
    return [float(v) for v in (h.x[0], h.z[0], h.th[0], h.vx[0], h.vz[0], h.w[0], *h.tt[0, :k],
                               *h.ts[0, :k], *h.wt[0, :k], *h.ws[0, :k])]  # fmt: skip


def parity(netfile: Path | None) -> None:
    """Six creatures under random orders, and limp; then one walked by a small network."""
    bodies = [we.Body(), we.Body(3, 0.7, 4.0), we.Body(4, 1.05, 1.5, 0.8), we.Body(2, 0.6, 5, 0.75)]
    cases = []
    r = np.random.default_rng(19)
    for i, b in enumerate([*bodies, *bodies[1:3]]):
        h = we.Herd(1, b.legs)
        gait.build(h, [b])
        hip = r.uniform(0.0, 0.6, (1, b.legs))
        knee = r.uniform(-0.9, -0.3, (1, b.legs))
        h.place(np.arange(1), hip, knee, 0.05)
        limp = i >= len(bodies)
        h.gain[:] = 0.0 if limp else 1.0
        case = {"body": vars(b), "hip": hip[0].tolist(), "knee": knee[0].tolist(), "pitch": 0.05,
                "limp": limp, "orders": [], "states": [state(h)], "seen": [], "down": [],
                "energy": []}  # fmt: skip
        for _ in range(45):
            o = np.clip(r.normal(0, 0.7, (1, we.N_ACT)), -2, 2)
            we.aim(h, o)
            for _ in range(h.ph.hold):
                h.step()
            case["orders"].append(o[0].tolist())
            case["states"].append(state(h))
            case["seen"].append([round(float(v), 6) for v in we.look(h, np.array([1.5]))[0]])
            case["energy"].append(float(h.energy[0]))
        case["fallen"] = bool(h.fallen[0])
        cases.append(case)
    out = {"cases": cases}
    if netfile:
        net, b = load(netfile), we.Body(3, 0.9, 3.0)
        h = we.Herd(1, 3)
        gait.build(h, [b])
        h.place(np.arange(1), we.STAND_HIP + np.array([[0.15, -0.15, -0.15]]),
                np.full((1, 3), we.STAND_KNEE))  # fmt: skip
        xs, first = [], None
        for _ in range(300):
            o = wide(net, look64(h, 1.5))
            first = o[0].tolist() if first is None else first
            we.aim(h, o)
            for _ in range(h.ph.hold):
                h.step()
            xs.append(float(h.x[0]))
        out["walk"] = {"body": vars(b), "ask": 1.5, "first": first, "x": xs}
        # footfalls of creatures on two and four legs, and what gait.py calls them
        asks = [0.5, 1.0, 1.5, 2.0, 3.0]
        out["gaits"] = []
        for legs in (2, 4):
            r = gait.walk(gait.netbrain(net), [we.Body(legs)] * 5, asks, seed=3)
            names = gait.names2(r) if legs == 2 else map(gait.name4, r["air"], r["phase"])
            for i, w in enumerate(names):
                down = ["".join(str(int(v)) for v in r["down"][:, i, j]) for j in range(legs)]
                out["gaits"].append({"down": down, "air": float(r["air"][i]),
                                     "again": float(r["again"][i]), "word": w})  # fmt: skip
    (SITE / "test" / "walk-parity.json").write_text(json.dumps(out))


def look64(h: we.Herd, ask: float) -> np.ndarray:
    return we.look(h, np.array([ask]), dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--nets", nargs="*", default=[], help="run-or-file:name on the site")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    for spec in args.nets:
        src, name = spec.split(":")
        f = HERE / src if src.endswith(".npz") else HERE / "runs" / src / "last.npz"
        (DATA / f"{name}.bin").write_bytes(pack(load(f)))
        print(name, (DATA / f"{name}.bin").stat().st_size, "bytes")
    if args.parity:
        f = HERE / "nets" / "many.npz"
        parity(f if f.exists() else None)


if __name__ == "__main__":
    main()
