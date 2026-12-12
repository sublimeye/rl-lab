"""Was an attack possible to survive (post 18)? Post 16's fair planner flies the same duels.

Twice: `homing`, where its copies of the simulator take every threat in the air to home as the
courses' own do (what a pilot could expect), and `knows`, where the copies carry the attacker's
own brain, so it foresees every turn and every launch. If even the second can't land, the
attack is counted as impossible rather than clever.

uv run experiments/018-versus/fly_planner.py --attack search-any --n 45
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import scripts as sc  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import FLYING, OUTCOMES, make_course  # noqa: E402


class VersusPlanner(ve.se.fp.FairPlanner):
    """The fair planner; unless it `knows`, its copies forget the attacker: what is in the air
    homes, and nothing more is launched."""

    def __init__(self, n: int, knows: bool, **kw):
        super().__init__(n, **kw)
        self.knows = knows

    def assumed(self, f):
        g = super().assumed(f)
        if not self.knows:
            g.brain = None
            g.p_cmd[:] = np.nan
        return g


def brain_of(name: str):
    """A named script, a search's best (runs/<name>.json), or a trained attacker
    (runs/<name>/last.npz)."""
    if name in sc.NAMED:
        return sc.NAMED[name]
    p = HERE / "runs" / f"{name}.json"
    if p.exists():
        return sc.Script(json.loads(p.read_text())["script"])
    return ve.NetBrain(load(HERE / "runs" / name / "last.npz"))


def fly(brain, seeds, knows: bool):
    f = ve.VersusFleet(len(seeds), ve.se.PH45, ve.se.FEAT, 1.0, brain)
    for i, s in enumerate(seeds):
        f.set_course(i, make_course(int(s), ve.se.ROUGH, ve.se.FEAT, f.ph))
    pl = VersusPlanner(f.n, knows)
    t = 0
    while (f.outcome == FLYING).any() and t < 1300:
        f.step(pl.act(f))
        t += 1
    return [OUTCOMES[o] for o in f.outcome]


def _job(job):
    brain, seeds, knows = job
    os.environ["OMP_NUM_THREADS"] = "1"
    return fly(brain, seeds, knows)


def main() -> None:
    from multiprocessing import Pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", nargs="+", required=True)
    ap.add_argument("--pilot", default=str(sc.PILOT), help="who it is compared with")
    ap.add_argument("--first", type=int, default=61_000)
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--modes", nargs="+", default=["homing", "knows"])
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = list(range(args.first, args.first + args.n))
    res = {}
    with Pool(args.workers) as pool:
        for name in args.attack:
            brain = brain_of(name)
            p = sc.duels(brain, args.first, args.n, pool, args.pilot)
            res[name] = {"pilot": dict(p)}
            print(f"{name}: the pilot lands {p['landed']}/{args.n} {dict(p)}", flush=True)
            for mode in args.modes:
                t0 = time.monotonic()
                jobs = [(brain, seeds[i : i + 5], mode == "knows") for i in range(0, args.n, 5)]
                out = sum(pool.map(_job, jobs, chunksize=1), [])
                c = Counter(out)
                res[name][mode] = {**c, "flights": out}
                print(f"{name}: the planner ({mode}) lands {c['landed']}/{args.n} {dict(c)} "
                      f"({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip
    if args.out:
        (HERE / "runs" / f"{args.out}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
