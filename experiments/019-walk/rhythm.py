"""The thing to beat: a walk written by hand, its numbers tuned by a search (post 19).

Both legs follow the same beat, half a cycle apart: the hip swings like a pendulum, the knee folds
once a stride. Two extra numbers let the hips lean against the body's tilt, and one lets the feet
reach further when it goes faster than asked. Same motors, same 30 orders a second as the network.

uv run experiments/019-walk/rhythm.py --near nets/rhythm-first.json

rhythm-first.json came from a search that wasn't charged for effort; nets/rhythm.json is the result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import walk_env as we  # noqa: E402

# beats a second, hip swing, hip middle, knee fold, knee rest, when the knee folds, its share of the
# stride, push against tilt, push against turning, reach when fast
LO = np.array([0.5, 0.1, -0.5, 0.0, -1.6, -3.2, -0.9, 0.0, 0.0, -0.8])
HI = np.array([3.5, 1.0, 0.6, 2.0, 0.0, 3.2, 0.9, 2.5, 0.6, 0.8])


def orders(h: we.Herd, p: np.ndarray, t: np.ndarray, ask: np.ndarray) -> np.ndarray:
    """The rhythm's orders for creatures h, at time t since each started."""
    phase = np.array([0.0, np.pi, np.pi, 0.0])[: h.k]
    a = 2 * np.pi * p[:, [0]] * t[:, None] + phase
    lean = p[:, [7]] * h.th[:, None] + p[:, [8]] * h.w[:, None]
    reach = p[:, [9]] * (h.vx - ask)[:, None]
    planted = h.down > 0
    hip = p[:, [2]] + p[:, [1]] * np.sin(a) + np.where(planted, -lean, reach)
    fold = np.maximum(np.sin(a + p[:, [5]]) + p[:, [6]], 0.0)
    knee = p[:, [4]] - p[:, [3]] * fold
    out = np.zeros((h.n, we.N_ACT))
    out[:, 0 : 2 * h.k : 2] = (hip - we.STAND_HIP) / we.REACH_HIP
    out[:, 1 : 2 * h.k : 2] = (knee - we.STAND_KNEE) / we.REACH_KNEE
    return out


def trial(p: np.ndarray, ask: np.ndarray, seed: int, body: we.Body = we.PLAIN, secs: float = 10.0,
          price: float = we.Task().effort):  # fmt: skip
    """Each row of p walks once: seconds upright, metres covered, pay a second, energy."""
    n = len(p)
    v = we.WalkVec(n, seed, k=body.legs)
    h, i = v.herd, np.arange(n)
    h.body.put(i, body.legs, body.leg, body.head, body.short)
    v.stand(i, v.rng)
    up, pay, dist, used = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    task, weight = we.Task(), h.body.mass * we.G
    live = np.ones(n, bool)
    for s in range(int(secs * 30)):
        we.aim(h, orders(h, p, np.full(n, s / 30), ask))
        gone, e0, was = np.zeros(n), h.energy.copy(), live.copy()
        for _ in range(h.ph.hold):
            h.step()
            gone += h.com_vx() * h.ph.dt
        live &= ~h.fallen & (np.abs(h.z) < 5)
        up += live / 30
        # the networks' own pay (walk_env.Task), so that effort counts for the rhythm too
        good = (ask - np.abs(gone * 30 - ask)) / 30
        pay += np.where(live, good - price * (h.energy - e0) / weight, -task.fall * was)
        dist, used = np.where(live, h.x, dist), np.where(live, h.energy, used)
        if not live.any():
            break
    return up, dist, pay / secs, used / weight


def _job(a):
    p, ask, seed, price = a
    m = 4  # each candidate starts four times
    pay = trial(np.repeat(p, m, 0), np.full(len(p) * m, ask), seed, price=price)[2]
    return pay.reshape(-1, m).mean(1)


def search(ask: float, pool, rounds: int, n: int, seed: int, near=()) -> tuple:
    """Keep the best twentieth, draw around them, repeat. `near`: rhythms to start near, too.
    Effort is free at first and reaches its full price two thirds of the way. Charged in full from
    the start, rhythms cost more than they earn, and the search settles on standing still."""
    r = np.random.default_rng(seed)
    p = r.uniform(LO, HI, (n * 4, len(LO)))
    for k, q in enumerate(near):
        at = slice(k * n, (k + 1) * n)
        p[at] = np.clip(r.normal(q, 0.1 * (HI - LO), (n, len(LO))), LO, HI)
    for k in range(rounds):
        parts, price = np.array_split(p, 8), min(1.0, 1.5 * k / (rounds - 1))
        s = np.concatenate(
            pool.map(_job, [(q, ask, 1000 * k + i, price) for i, q in enumerate(parts)])
        )
        top = p[np.argsort(-s)[: max(n // 20, 10)]]
        print(f"  ask {ask}: round {k} pay {s.max():.2f}/s, top twentieth "
              f"{np.sort(s)[-len(top):].mean():.2f}", flush=True)  # fmt: skip
        wide = top.std(0) * 1.2 + 0.01 * (HI - LO)
        p = np.clip(r.normal(top[r.integers(0, len(top), n)], wide * 0.7), LO, HI)
        p = np.concatenate([top, p])
    s = np.concatenate(pool.map(_job, [(q, ask, 99_000 + i, 1.0) for i, q in
                                       enumerate(np.array_split(top, 8))]))  # fmt: skip
    return top[s.argmax()], float(s.max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asks", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--rounds", type=int, default=14)
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--near", default=None, help="an earlier rhythm.json to start near")
    args = ap.parse_args()
    early = json.loads((HERE / args.near).read_text()) if args.near else {}
    out, t0, p = {}, time.time(), None
    with get_context("spawn").Pool(8) as pool:
        for ask in args.asks:
            near = [q for q in (p, early.get(str(ask), {}).get("p")) if q is not None]
            p, _ = search(ask, pool, args.rounds, args.n, 0, near)
            up, dist, pay, used = trial(np.repeat(p[None], 1000, 0), np.full(1000, ask), 777)
            ok = up > 9.9
            walked = ok.any()
            out[ask] = {
                "p": p.round(4).tolist(),
                "upright": int(ok.sum()),
                "speed": round(float((dist / up)[ok].mean()), 3) if walked else None,
                "effort": round(float((used / dist)[ok].mean()), 3) if walked else None,
                "pay": round(float(pay.mean()), 3),
                "seconds_up": round(float(up.mean()), 2),
            }
            print(ask, out[ask], f"{time.time() - t0:.0f} s", flush=True)
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "rhythm.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
