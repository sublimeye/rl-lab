"""What the pilot reacts to (post 20). At each decision of a flight, the drone is copied twice,
with the same sensor noise from there on, and both copies fly on for 1 s: one as it is, one with
the birds, the missiles or the frogs hidden from the pilot for that second. Where the two end up
apart, it was reacting to the thing hidden.

Kept per copy: how far apart the two ended (m), whether either was hit, and at the decision how
far away the nearest such thing was and the miss its sensor predicted (if neither turned).

--look N: N look courses (80000 up), the gauntlet as post 17 flies it.
--duels N: N duels (80000 up) against post 18's trained attacker, by post 17's pilot and by
  post 18's hardened pilot.

uv run experiments/020-head/react.py --look 200 --duels 200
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
sys.path.insert(0, str(HERE.parent / "018-versus"))

import head  # noqa: E402
import solo_env as se  # noqa: E402
import versus_env as ve  # noqa: E402
from look import LOOK, RUNS  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import FLYING, P_KIND, SIGHT  # noqa: E402

SECOND = 5  # decisions in the copies' second
VERSUS = HERE.parent / "018-versus" / "nets"


def nearest(f, x, thing: str):
    """(distance to the nearest such thing in sight (m), the miss its sensor predicts (m), how
    far above the drone it is (m))."""
    if thing == "frogs":
        fx = f.frog_p[..., 0] - f.x[:, None]
        on = f.frog_on & ~f.frog_past
        d = np.where(on, np.abs(fx), np.inf)
        k = d.argmin(1)
        above = f.frog_p[np.arange(len(d)), k, 1] - f.y
        return d.min(1), np.full(len(d), np.nan), above
    px, py, _, _, on = f.pursuers()
    kind = P_KIND == (1 if thing == "missiles" else 0)
    r = np.hypot(px - f.x[:, None], py - f.y[:, None])
    d = np.where(on & kind & (r < SIGHT), r, np.inf)
    above = py[np.arange(len(d)), d.argmin(1)] - f.y
    d = d.min(1)
    slots = x[:, head.P0 : head.P0 + 40].reshape(len(x), 4, head.SLOT)
    col = 6 if thing == "missiles" else 5
    have = (slots[..., 4] > 0.5) & (slots[..., col] > 0.5)
    sl = slots[np.arange(len(x)), have.argmax(1)]
    miss = np.where(have.any(1), np.hypot(sl[:, 8], sl[:, 9]) * 5, np.nan)
    return d, miss, above


def second(env, rows, x, net, thing, seed):
    """Two copies of drones `rows`, one second on: (metres apart, metres higher as is than
    hidden, hit as is, hit when hidden)."""
    a, b = env._copy(rows, seed), env._copy(rows, seed)
    xa = xb = x[rows]
    for _ in range(SECOND):
        ma = head.top(head.forward(net, xa)[0], a.mask())
        mb = head.top(head.forward(net, head.hide(xb, {thing}))[0], b.mask())
        xa, xb = a.step(ma)[0], b.step(mb)[0]
    fa, fb = a.fleet, b.fleet
    apart = np.hypot(fa.x - fb.x, fa.y - fb.y)
    bad = ("bird", "missile", "frog", "crashed", "water", "lost")
    hit = [np.isin([se.OUTCOMES[o] for o in g.outcome], bad) for g in (fa, fb)]
    return apart, fa.y - fb.y, hit[0], hit[1]


def flights(net, seeds, things, brain=None) -> dict:
    n = len(seeds)
    if brain is None:
        env = se.SoloEnv(n, se.FEAT, hold=head.HOLD, physics=se.PH45, seed=7)
    else:
        env = ve.VersusEnv(n, brain, 1.0, se.FEAT, seed=7, hold=head.HOLD)
        env.fleet.budget = ve.SHOTS
    x = env.start(list(seeds))
    f = env.fleet
    log = {t: {k: [] for k in ("apart", "higher", "hit", "hit_hidden", "distance", "miss",
                                "above", "t", "who")}
           for t in things}  # fmt: skip
    step = 0
    while (f.outcome == FLYING).any() and step * head.HOLD < 1300:
        seen = head.sees(x)
        for thing in things:
            rows = np.nonzero((f.outcome == FLYING) & seen[thing])[0]
            if len(rows):
                d, miss, above = nearest(f, x, thing)
                apart, higher, h0, h1 = second(env, rows, x, net, thing, 1000 + step)
                L = log[thing]
                for k, v in (("apart", apart), ("higher", higher), ("hit", h0),
                             ("hit_hidden", h1), ("distance", d[rows]), ("miss", miss[rows]),
                             ("above", above[rows]),
                             ("t", f.ticks[rows] * f.ph.dt), ("who", rows)):  # fmt: skip
                    L[k].append(v)
        x = env.step(head.top(head.forward(net, x)[0], env.mask()))[0]
        step += 1
    out = {"landed": int(sum(se.OUTCOMES[o] == "landed" for o in f.outcome)), "flights": n}
    for thing in things:
        out[thing] = {k: np.concatenate(v).tolist() if v else [] for k, v in log[thing].items()}
    return out


def summary(r: dict, thing: str) -> list:
    """Share of decisions where hiding it moves the drone 1 m or more within 1 s, by distance."""
    a = np.array(r[thing]["apart"])
    d = np.array(r[thing]["distance"])
    miss = np.array(r[thing]["miss"])
    rows = []
    for lo, hi in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40)):
        for name, m in (("any", np.ones(len(a), bool)), ("set to pass within 2 m", miss < 2),
                        ("set to miss by 2 m or more", miss >= 2)):  # fmt: skip
            k = (d >= lo) & (d < hi) & m
            if k.sum() >= 20:
                rows.append({"from": lo, "to": hi, "which": name, "decisions": int(k.sum()),
                             "moved_1m": float((a[k] >= 1).mean()),
                             "median_m": float(np.median(a[k]))})  # fmt: skip
    return rows


def show(name, r, things):
    print(f"{name}: landed {r['landed']} of {r['flights']}")
    for thing in things:
        for row in summary(r, thing):
            if row["which"] == "any" or thing != "frogs":
                print(f"  {thing:8s} {row['from']:2d}-{row['to']:2d} m {row['which']:27s} "
                      f"moved 1 m+: {row['moved_1m']:.2f}  median {row['median_m']:.2f} m "
                      f"({row['decisions']})", flush=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", type=int, default=0)
    ap.add_argument("--duels", type=int, default=0)
    args = ap.parse_args()
    path = RUNS / "react.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    net = head.pilot()
    if args.look:
        t = time.time()
        out["look"] = flights(net, range(LOOK, LOOK + args.look), head.THINGS)
        print(f"{time.time() - t:.0f} s")
        show("look", out["look"], head.THINGS)
        path.write_text(json.dumps(out))
    if args.duels:
        brain = ve.NetBrain(load(VERSUS / "attacker.npz"))
        hard = load(VERSUS / "hardened.npz")
        seeds = range(LOOK, LOOK + args.duels)
        for name, pilot in (("duels", net), ("duels, hardened pilot", hard)):
            out[name] = flights(pilot, seeds, ("birds", "missiles"), brain)
            show(name, out[name], ("birds", "missiles"))
            path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
