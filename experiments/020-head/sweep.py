"""Units switched off, on dev courses (post 20). Each setting is flown in the same fleet layout
as an intact reference, so both see the same sensor noise: a flight changes only if switching
the units off changed one of its moves.

--units: each of the 1,280 units alone, on 1,000 dev courses (81000 up). runs/units.json.
--confirm K: the K that cost the most, again on 1,000 other dev courses (82000 up).
--random: a random share switched off (5 draws each), and half of each layer.
--bisect: the draw of 10% that cost the most, halved again and again (keeping each time the
  halves that still cost 50 or more), down to the units that do it.

uv run experiments/020-head/sweep.py --units --confirm 20 --random
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import head  # noqa: E402
from look import DEV, DEV2, RUNS  # noqa: E402

PER_JOB = 8


def paired(pool, seeds, keeps, kind="gauntlet") -> dict:
    """Landings per setting, and against the intact pilot with the same noise: flights lost
    and gained."""
    ref = pool.reference(seeds, kind, per_job=PER_JOB)
    got = pool.landed(seeds, keeps, kind, per_job=PER_JOB)
    r = ref[np.arange(len(got)) % PER_JOB]
    return {
        "reference": ref.sum(1).tolist(),
        "landed": got.sum(1).tolist(),
        "lost": (r & ~got).sum(1).tolist(),
        "gained": (~r & got).sum(1).tolist(),
    }


def units(pool) -> dict:
    keeps = 1 - np.eye(head.N_UNITS, dtype=np.float32)
    t = time.time()
    res = paired(pool, range(DEV, DEV + 1000), keeps)
    print(f"units: {time.time() - t:.0f} s", flush=True)
    res["courses"] = [DEV, 1000]
    return res


def confirm(pool, res: dict, k: int) -> dict:
    cost = np.array(res["lost"]) - np.array(res["gained"])
    worst = np.argsort(-cost, kind="stable")[:k]
    keeps = np.ones((k, head.N_UNITS), np.float32)
    keeps[np.arange(k), worst] = 0
    again = paired(pool, range(DEV2, DEV2 + 1000), keeps)
    again["units"] = worst.tolist()
    again["cost_first"] = cost[worst].tolist()
    again["courses"] = [DEV2, 1000]
    return again


def random_shares(pool) -> dict:
    rng = np.random.default_rng(20)
    rows, names = [], []
    for share in (0.05, 0.1, 0.25, 0.5):
        for d in range(5):
            rows.append(rng.random(head.N_UNITS) >= share)
            names.append(f"{int(share * 100)}% at random, draw {d + 1}")
    for k in range(3):
        for d in range(3):
            keep = np.ones(head.N_UNITS, bool)
            a, b = head.EDGES[k], head.EDGES[k + 1]
            keep[a:b] = rng.random(b - a) >= 0.5
            rows.append(keep)
            names.append(f"half of layer {k + 1}, draw {d + 1}")
    res = paired(pool, range(DEV, DEV + 1000), np.array(rows, np.float32))
    res["names"] = names
    return res


def bisect(pool, res: dict) -> dict:
    """Halve the worst random tenth while a half still costs 50 landings or more."""
    rng = np.random.default_rng(20)
    rows = []
    for share in (0.05, 0.1, 0.25, 0.5):
        for _ in range(5):
            rows.append(rng.random(head.N_UNITS) >= share)
    names = res["names"]
    tenths = [i for i, n in enumerate(names) if n.startswith("10%")]
    worst = min(tenths, key=lambda i: res["landed"][i])
    units = np.nonzero(~rows[worst])[0]
    steps = [{"units": units.tolist(), "landed": res["landed"][worst]}]
    seeds = range(DEV, DEV + 1000)
    while len(units) > 1:
        halves = [units[: len(units) // 2], units[len(units) // 2 :]]
        keeps = np.ones((2, head.N_UNITS), np.float32)
        for k, h in enumerate(halves):
            keeps[k, h] = 0
        r = paired(pool, seeds, keeps)
        cost = [lo - ga for lo, ga in zip(r["lost"], r["gained"], strict=True)]
        print(f"{len(units)} units: halves cost {cost}", flush=True)
        steps.append({"halves": [h.tolist() for h in halves], "cost": cost, "landed": r["landed"]})
        if max(cost) < 50:
            break
        units = halves[int(np.argmax(cost))]
    return {"draw": names[worst], "steps": steps, "left": units.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", action="store_true")
    ap.add_argument("--confirm", type=int, default=0)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--bisect", action="store_true")
    args = ap.parse_args()
    path = RUNS / "units.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    with head.Pool() as pool:
        if args.units:
            out["units"] = units(pool)
            path.write_text(json.dumps(out))
        if args.confirm:
            out["confirm"] = confirm(pool, out["units"], args.confirm)
            path.write_text(json.dumps(out))
            c = out["confirm"]
            for u, a, lo, ga in zip(c["units"], c["cost_first"], c["lost"], c["gained"],
                                    strict=True):  # fmt: skip
                print(f"unit {u:4d} (layer {head.layer_of(u) + 1}): cost {a:3d}, again "
                      f"{lo - ga:3d} (lost {lo}, gained {ga})")  # fmt: skip
        if args.random:
            out["random"] = random_shares(pool)
            path.write_text(json.dumps(out))
            r = out["random"]
            for n, la in zip(r["names"], r["landed"], strict=True):
                print(f"{n:28s} {la}")
            print("reference", r["reference"])
        if args.bisect:
            out["bisect"] = bisect(pool, out["random"])
            path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
