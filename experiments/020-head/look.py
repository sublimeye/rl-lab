"""The look flights and the noise floor (post 20). Nothing is switched off here.

--record N: the intact pilot flies look courses 80000 up and keeps, per decision, its inputs,
  its 1,280 hidden outputs and what was going on: runs/look.npz.
--floor K: the intact pilot on the dev courses (81000 up, 1,000 of each kind) with K draws of
  sensor noise: how much landings move by chance. runs/floor.json.

uv run experiments/020-head/look.py --record 400 --floor 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import head  # noqa: E402

LOOK, DEV, DEV2, FINAL = 80_000, 81_000, 82_000, 90_000
RUNS = HERE / "runs"


def record(n: int) -> None:
    net = head.pilot()
    out, f, log = head.fly(net, range(LOOK, LOOK + n), record=True)
    log["outcome"] = np.array(out)
    log["seconds"] = f.ticks * f.ph.dt
    np.savez_compressed(RUNS / "look.npz", **log)
    print(f"look: {n} flights, {len(log['x'])} decisions, landed {out.count('landed')}")


def floor(k: int, n: int = 1000) -> None:
    res = {}
    with head.Pool() as pool:
        for kind in [*head.KINDS, "duel"]:
            got = [int(pool.landed(range(DEV, DEV + n), kind=kind, noise=s).sum())
                   for s in [7, *range(1, k)]]  # fmt: skip
            res[kind] = got
            print(f"{kind:15s} {got}  mean {np.mean(got):.1f} sd {np.std(got, ddof=1):.1f}",
                  flush=True)  # fmt: skip
    (RUNS / "floor.json").write_text(json.dumps({"courses": n, "first": DEV, "landed": res}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--floor", type=int, default=0)
    args = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    if args.record:
        record(args.record)
    if args.floor:
        floor(args.floor)


if __name__ == "__main__":
    main()
