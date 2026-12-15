"""Groups of units switched off together, on single kinds of course (post 20).

The groups come from analyse.py (look flights): 64 units each that fire most for a situation,
change the most moves in it, or change most when only that thing is hidden. Each is matched by
random groups with as many units from each layer. Every setting flies the dev courses of each
kind (81000 up), paired with the intact pilot under the same sensor noise.

--dev N: N dev courses of each kind. runs/groups-dev.json.
--final N: the chosen groups once, on N final courses of each kind (90000 up).
  runs/groups-final.json.

uv run experiments/020-head/groups.py --dev 1000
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
from look import DEV, FINAL, RUNS  # noqa: E402
from sweep import paired  # noqa: E402

DRAWS = 2


def settings(groups: dict, draws: int = DRAWS, seed: int = 20) -> tuple[list, np.ndarray]:
    rng = np.random.default_rng(seed)
    names, rows = [], []
    for name, units in groups.items():
        keep = np.ones(head.N_UNITS, np.float32)
        keep[units] = 0
        names.append(name)
        rows.append(keep)
        per_layer = np.bincount(head.layer_of(np.array(units)), minlength=3)
        for d in range(draws):
            keep = np.ones(head.N_UNITS, np.float32)
            for k, c in enumerate(per_layer):
                keep[rng.choice(np.arange(head.EDGES[k], head.EDGES[k + 1]), c, replace=False)] = 0
            names.append(f"random like {name}, draw {d + 1}")
            rows.append(keep)
    return names, np.array(rows)


def fly(groups: dict, first: int, n: int, draws: int = DRAWS) -> dict:
    names, rows = settings(groups, draws)
    out = {"names": names, "courses": [first, n], "kinds": {}}
    with head.Pool() as pool:
        for kind in [*head.KINDS, "duel"]:
            r = paired(pool, range(first, first + n), rows, kind)
            out["kinds"][kind] = r
            ref = np.mean(r["reference"])
            print(f"{kind}: intact {ref:.1f}", flush=True)
            for nm, la, lo, ga in zip(names, r["landed"], r["lost"], r["gained"], strict=True):
                if not nm.startswith("random"):
                    rnd = [la2 for nm2, la2 in zip(names, r["landed"], strict=True)
                           if nm2.startswith(f"random like {nm},")]  # fmt: skip
                    print(f"   {nm:26s} {la:4d} (lost {lo:3d}, gained {ga:3d}); random like it "
                          f"{rnd}", flush=True)  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--final", type=int, default=0)
    ap.add_argument("--groups", nargs="*", help="names of the groups to fly (default: all)")
    args = ap.parse_args()
    groups = json.loads((RUNS / "groups.json").read_text())
    if args.groups:
        groups = {k: groups[k] for k in args.groups}
    if args.dev:
        res = fly(groups, DEV, args.dev)
        (RUNS / "groups-dev.json").write_text(json.dumps(res))
    if args.final:
        res = fly(groups, FINAL, args.final)
        (RUNS / "groups-final.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
