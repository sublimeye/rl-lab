"""What an attacker does to a pilot (post 18): shots used, when and where, which one hits, how
wide it aims, and how the same duels go with parts of it taken away.

uv run experiments/018-versus/watch.py --attack atk1 search-any --first 62000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import fly_planner  # noqa: E402
import scripts as sc  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import FLYING, OUTCOMES, P_KIND  # noqa: E402


class Limited:
    """A brain with something taken away: `home`, its shots home (no steering); `shots`, at
    most this many; `kind`, only birds (0) or missiles (1) (the same height)."""

    def __init__(self, brain, home=False, shots=ve.SHOTS, kind=None):
        self.brain, self.home, self.shots, self.kind = brain, home, shots, kind

    def __call__(self, f, idx):
        a = self.brain(f, idx)
        if self.home:
            a = np.where((a >= ve.TURN0) & (a < ve.BIRD0), ve.HOME, a)
        if self.kind is not None:
            base = ve.MISSILE0 if self.kind else ve.BIRD0
            a = np.where(a >= ve.BIRD0, base + (a - ve.BIRD0) % ve.N_Y, a)
        used = ve.SHOTS - f.shots[idx]
        return np.where((a >= ve.BIRD0) & (used >= self.shots), ve.HOME, a)


def watch(pilot, brain, seeds) -> dict:
    env = ve.VersusEnv(len(seeds), brain, 1.0, seed=7)
    x = env.start(seeds)
    f = env.fleet
    n = len(seeds)
    togo, kinds, wide = [], [], [[] for _ in range(4)]
    had = f.shots.copy()
    opening, air = [""] * n, np.zeros(n, int)
    while (f.outcome == FLYING).any() and f.ticks.max() < 3900:
        k = f.steered()
        st = np.nonzero((k >= 0) & (f.outcome == FLYING))[0]
        if len(st):  # where the steered threat would pass if neither turned, by its distance
            kk = k[st]
            dx, dy = f.p_x[st, kk] - f.x[st], f.p_y[st, kk] - f.y[st]
            rvx = f.p_spd[st, kk] * np.cos(f.p_psi[st, kk]) - f.vx[st]
            rvy = f.p_spd[st, kk] * np.sin(f.p_psi[st, kk]) - f.vy[st]
            t = np.maximum(-(dx * rvx + dy * rvy) / np.maximum(rvx**2 + rvy**2, 1e-6), 0)
            miss, r = np.hypot(dx + rvx * t, dy + rvy * t), np.hypot(dx, dy)
            for b, (lo, hi) in enumerate(((20, 30), (12, 20), (6, 12), (0, 6))):
                wide[b].extend(miss[(r >= lo) & (r < hi)].tolist())
        live = f.outcome == FLYING
        air[live] = f.p_on.sum(1)[live]
        x = env.step(pilot.act(x, env.mask()))[0]
        new = np.nonzero(f.shots < had)[0]
        for i in new:
            slot = f.p_num[i].argmax()
            kinds.append(int(P_KIND[slot]))
            opening[i] += "BM"[P_KIND[slot]]
            togo.append(float(np.abs(f.goal()[0][i] - f.x[i])))
        had = f.shots.copy()
    out = np.array([OUTCOMES[o] for o in f.outcome])
    hit = np.isin(out, ("bird", "missile"))
    d = np.where(f.p_on, np.hypot(f.p_x - f.x[:, None], f.p_y - f.y[:, None]), 99.0)
    which = f.p_num[np.arange(n), d.argmin(1)][hit]
    return {
        "outcomes": dict(Counter(out.tolist())),
        "stopped": int((out != "landed").sum()),
        "n": n,
        "shots_used": np.bincount(ve.SHOTS - f.shots, minlength=4).tolist(),
        "order": dict(Counter(opening).most_common()),  # B a bird, M a missile
        "in_air_at_hit": np.bincount(air[hit], minlength=5).tolist(),  # threats, the hitter too
        "missiles": int(sum(kinds)),
        "birds": int(len(kinds) - sum(kinds)),
        "launched_togo": np.percentile(togo, [10, 50, 90]).round(1).tolist() if togo else None,
        "hit_by_shot": np.bincount(which, minlength=4)[1:].tolist(),
        "togo_at_hit": np.percentile(np.abs(f.goal()[0] - f.x)[hit], [10, 50, 90]).round(1).tolist()
        if hit.any()
        else None,
        "predicted_miss_at_20_12_6_0": [round(float(np.median(w)), 2) if w else None for w in wide],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", nargs="+", required=True)
    ap.add_argument("--pilot", default=str(sc.PILOT))
    ap.add_argument("--first", type=int, default=62_000)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="watch")
    args = ap.parse_args()
    pilot = load(args.pilot)
    seeds = list(range(args.first, args.first + args.n))
    res = {}
    for name in args.attack:
        b = fly_planner.brain_of(name)
        res[name] = {}
        for tag, brain in {
            "as it is": b,
            "no steering": Limited(b, home=True),
            "one shot": Limited(b, shots=1),
            "two shots": Limited(b, shots=2),
            "birds only": Limited(b, kind=0),
            "missiles only": Limited(b, kind=1),
        }.items():
            r = res[name][tag] = watch(pilot, brain, seeds)
            print(f"{name}, {tag}: stopped {r['stopped']}/{args.n}", json.dumps(r), flush=True)
    (HERE / "runs" / f"{args.out}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
