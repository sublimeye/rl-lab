"""Scripted attackers (post 18), and the search for what beats the pilot before any training.

A script is three shots, each (D, weapon, height, guide, value):
- D: launched once the pad is this near the drone (m), or as soon as the budget allows after;
- weapon: 0 a bird, 1 a missile; height: 0-5, an index into LAUNCH_Y;
- guide 0, home: it homes by itself;
- guide 1, offset: it aims `value` m above (+) or below (-) the drone until 12 m away (a bird:
  until it commits), then homes: to meet a dodge, or close one side;
- guide 2, wait at the pad: it circles `value` m above the pad's landing height until the drone
  is within 14 m of it, then homes.

uv run experiments/018-versus/scripts.py --scout 24000         # random scripts, what wins
uv run experiments/018-versus/scripts.py --table --first 61000 # the named ones, 1000 courses
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import versus_env as ve  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import BIRD_TURN, MISSILE_TURN, P_KIND, make_course  # noqa: E402

PILOT = HERE.parent / "017-solo" / "pilot" / "solo.npz"
RUNS = HERE / "runs"
TURNING = np.where(P_KIND == 1, MISSILE_TURN, BIRD_TURN)
NEVER = -1.0  # a D the drone never reaches: no shot


class Script:
    """table: (m, 3, 5) scripts. Each flight follows the row its course's number picks, or,
    with `ids` (the courses' numbers, in order), the row with its course's."""

    def __init__(self, table, ids=None):
        self.table = np.asarray(table, float).reshape(-1, 3, 5)
        self.ids = None
        if ids is not None:
            self.sort = np.argsort(ids)
            self.ids = np.asarray(ids)[self.sort]

    def rows(self, f, idx) -> np.ndarray:
        c = f.course_id[idx]
        if self.ids is None:
            return c % len(self.table)
        return self.sort[np.searchsorted(self.ids, c)]

    def __call__(self, f, idx) -> np.ndarray:
        plan = self.table[self.rows(f, idx)]  # (k, 3, 5)
        r = np.arange(len(idx))
        out = np.zeros(len(idx), np.int64)
        gx, gy = f.goal()
        gx, gy = gx[idx], gy[idx]
        x, y, d = f.x[idx], f.y[idx], f.dir[idx]
        # the newest threat, guided
        k = f.steered(idx)
        st = k >= 0
        shot = plan[r, np.maximum(f.p_num[idx, k] - 1, 0)]
        px, py, psi = f.p_x[idx, k], f.p_y[idx, k], f.p_psi[idx, k]
        far = np.hypot(px - x, py - y)
        off = st & (shot[:, 3] == 1) & (far > 12.0)
        wait = st & (shot[:, 3] == 2) & (np.hypot(gx - x, gy - y) > 14.0)
        ax = np.where(wait, gx, x)
        ay = np.where(wait, gy, y) + shot[:, 4]
        ay = np.clip(ay, 0.8, 12.5)
        need = np.arctan2(ay - py, ax - px) - psi
        need = np.mod(need + np.pi, 2 * np.pi) - np.pi
        share = np.clip(need / (TURNING[k] * 0.2), -1, 1) * d
        turn = ve.TURN0 + np.abs(share[:, None] - np.array(ve.TURNS)[None]).argmin(1)
        out = np.where(off | wait, turn, out)
        # the next shot
        left = f.shots[idx]
        nxt = plan[r, np.clip(ve.SHOTS - left, 0, 2)]
        go = f.can_launch(idx) & (np.abs(gx - x) <= nxt[:, 0])
        base = np.where(nxt[:, 1] > 0, ve.MISSILE0, ve.BIRD0)
        return np.where(go, base + nxt[:, 2].astype(int), out).astype(np.int64)


def random_table(rng, m: int) -> np.ndarray:
    """Random scripts. Half the time the shots are bunched (as fast as the budget allows)."""
    t = np.zeros((m, 3, 5))
    first = rng.uniform(14, 110, m)
    gaps = np.where(rng.random(m)[:, None] < 0.5, 0.0, rng.uniform(0, 45, (m, 2)))
    t[:, 0, 0] = first
    t[:, 1, 0] = first - gaps[:, 0]
    t[:, 2, 0] = first - gaps[:, 0] - gaps[:, 1]
    t[..., 1] = rng.random((m, 3)) < 0.5
    t[..., 2] = rng.integers(0, ve.N_Y, (m, 3))
    t[..., 3] = rng.choice(3, (m, 3), p=(0.4, 0.35, 0.25))
    t[..., 4] = np.where(t[..., 3] == 2, rng.uniform(0.0, 5.0, (m, 3)),
                         rng.uniform(-3.0, 3.0, (m, 3)))  # fmt: skip
    return t


def ids_of(seeds) -> np.ndarray:
    return np.array([
        int(make_course(int(s), ve.se.ROUGH, ve.se.FEAT, ve.se.PH45)["length"] * 1e6) % 2**31
        for s in seeds
    ])  # fmt: skip


def spread(n: int = 64, seed: int = 1) -> np.ndarray:
    """What the courses do: shots spread along the route, any weapon, any height, homing."""
    rng = np.random.default_rng(seed)
    t = np.zeros((n, 3, 5))
    d = np.sort(rng.uniform(14, 100, (n, 3)), 1)[:, ::-1]
    t[..., 0], t[..., 1] = d, rng.random((n, 3)) < 0.5
    t[..., 2] = rng.integers(0, ve.N_Y, (n, 3))
    return t


def _scout_job(job):
    first, n, seed, pilot = job
    os.environ["OMP_NUM_THREADS"] = "1"
    seeds = list(range(first, first + n))
    table = random_table(np.random.default_rng(seed), n)
    out, f = ve.duel(load(pilot), seeds, Script(table, ids_of(seeds)))
    return table, out, f.shots.tolist()


def _duel_job(job):
    brain, seeds, pilot = job
    os.environ["OMP_NUM_THREADS"] = "1"
    out, f = ve.duel(load(pilot), list(seeds), brain)
    return out, (f.ticks * f.ph.dt).tolist()


def duels(brain, first: int, n: int, pool, pilot=PILOT, chunk: int = 50) -> Counter:
    """n duels on fixed courses, split over the pool: the outcomes."""
    jobs = [(brain, range(a, min(a + chunk, first + n)), pilot)
            for a in range(first, first + n, chunk)]  # fmt: skip
    parts = pool.map(_duel_job, jobs)
    return Counter(sum((p[0] for p in parts), []))


def main() -> None:
    from multiprocessing import Pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--scout", type=int, default=0, help="this many random scripts, one duel each")
    ap.add_argument("--table", action="store_true", help="the named scripts")
    ap.add_argument("--first", type=int, default=60_000)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--pilot", default=str(PILOT))
    ap.add_argument("--out", default="scout")
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    with Pool(args.workers) as pool:
        if args.scout:
            c = 250
            jobs = [(100_000 + a, c, a, args.pilot) for a in range(0, args.scout, c)]
            parts = pool.map(_scout_job, jobs, chunksize=1)
            table = np.concatenate([p[0] for p in parts])
            out = np.array(sum((p[1] for p in parts), []))
            left = np.array(sum((p[2] for p in parts), []))
            np.savez(RUNS / f"{args.out}.npz", table=table, out=out, left=left)
            print(Counter(out.tolist()))
        if args.table:
            res = {}
            for name, brain in NAMED.items():
                r = duels(brain, args.first, args.n, pool, args.pilot)
                res[name] = dict(r)
                print(f"{name:22s} landed {r['landed']}/{args.n}  {dict(r)}", flush=True)
            (RUNS / f"{args.out}-table.json").write_text(json.dumps(res))


NAMED = {"nobody": None, "as the courses do": Script(spread())}

if __name__ == "__main__":
    main()
