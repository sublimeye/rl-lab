"""Walks a brain and says how it walks: falls, speed, effort and gait (post 19).

A brain is a function of a herd and the speeds asked for, giving orders. Footfalls are read every
1/150 s from second 4 to second 10. A foot is down when it carries 5% of the creature's weight, and
one that leaves the ground for under 0.03 s hasn't left it.

  air      share of the time with nothing on the ground
  duty     share of the time each foot is down
  beat     strides a second of the first foot
  phase    when the other feet land within the first foot's stride (0 to 1), and how steadily
  again    share of landings by the foot that landed last: 0 in a run (left, right, left, right),
           half in a skip (left, left, right, right), 1 on one leg
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import walk_env as we  # noqa: E402

READ = 4  # physics steps between readings
WARM = 4.0
CARRY = 0.05  # a foot is down when it carries this share of the weight: a scuff isn't a step


def netbrain(net, told: bool = True):
    return lambda h, ask, t: net(we.look(h, ask, told))


def build(h: we.Herd, bodies: list[we.Body]) -> None:
    h.body.put(np.arange(h.n), *(np.array([getattr(b, k) for b in bodies], float)
                                 for k in ("legs", "leg", "head", "short")))  # fmt: skip


def walk(brain, bodies: list[we.Body], ask, seed: int = 0, secs: float = 10.0, snaps=None,
         shove: float = 0.0, ph: we.Physics = we.PHYSICS):  # fmt: skip
    """Creatures of these builds, one each, asked for these speeds. Returns a dict of arrays."""
    n, k = len(bodies), max(b.legs for b in bodies)
    ask = np.broadcast_to(np.asarray(ask, float), (n,)).copy()
    v = we.WalkVec(n, seed, k=k, ph=ph)
    h = v.herd
    build(h, bodies)
    v.stand(np.arange(n), v.rng)
    up, live = np.zeros(n), np.ones(n, bool)
    down, off, marks = [], [], {}
    far, used = np.zeros(n), np.zeros(n)
    for s in range(round(secs * 30)):
        if snaps is not None:
            snaps(s, h)
        if shove and s == round(WARM * 30):
            h.vx += shove  # the whole creature
        if s == round(WARM * 30):
            marks = {"x": h.x.copy(), "e": h.energy.copy(), "slid": h.slid.copy()}
        we.aim(h, brain(h, ask, s / 30))
        x0 = h.x.copy()
        for j in range(h.ph.hold):
            h.step()
            if s >= WARM * 30 and j % READ == READ - 1:
                held = np.concatenate([h.down, h.knee_down.max(1)[:, None]], 1)
                down.append(held > (CARRY * we.G * h.body.mass)[:, None])
        live &= ~h.fallen & (np.abs(h.z) < 9)
        up += live / 30
        off.append((h.x - x0) * 30)
        far, used = np.where(live, h.x, far), np.where(live, h.energy, used)
    out = {"up": up, "ok": live, "ask": ask, "far": far}
    if secs > WARM:
        t, gone = secs - WARM, h.x - marks["x"]
        speed = np.array(off)[round(WARM * 30) :]  # (decisions, n)
        m = len(speed) // 30 * 30
        second = speed[:m].reshape(-1, 30, n).mean(1)  # averaged over each second
        out |= {
            "speed": gone / t,
            "miss": np.abs(second - ask).mean(0),
            "effort": (h.energy - marks["e"]) / (h.body.mass * we.G * np.maximum(gone, 0.1)),
            "slid": (h.slid - marks["slid"]) / np.maximum(gone, 0.1),
        }
        out |= footfalls(np.array(down), h.body.on > 0, READ * h.ph.dt)
        out["down"] = np.array(down)[:, :, :-1]
    return out


def footfalls(down: np.ndarray, on: np.ndarray, dt: float) -> dict:
    """down: (readings, n, k + 1), the last column any knee."""
    t, n, k = down.shape[0], down.shape[1], down.shape[2] - 1
    feet = down[:, :, :k].copy()
    gap = round(0.03 / dt)
    for i in range(1, t - gap):  # fill short gaps
        lifted = feet[i - 1] & ~feet[i]
        back = feet[i + 1 : i + gap].any(0)
        feet[i] |= lifted & back
    out = {
        "air": (~(feet.any(2) | down[:, :, k])).mean(0),
        "knees": down[:, :, k].mean(0),
        "duty": np.where(on, feet.mean(0), np.nan),
        "beat": np.zeros(n),
        "again": np.zeros(n),
        "phase": np.full((n, k), np.nan),
        "steady": np.full((n, k), np.nan),
    }
    lands = feet[1:] & ~feet[:-1]
    for i in range(n):
        who = np.nonzero(lands[:, i])[1]  # in order of time
        out["again"][i] = (who[1:] == who[:-1]).mean() if len(who) > 1 else np.nan
        first = np.flatnonzero(lands[:, i, 0])
        if len(first) < 3:
            continue
        out["beat"][i] = (len(first) - 1) / ((first[-1] - first[0]) * dt)
        out["phase"][i, 0], out["steady"][i, 0] = 0.0, 1.0
        for j in range(1, k):
            if not on[i, j]:
                continue
            at = np.flatnonzero(lands[:, i, j])
            at = at[(at >= first[0]) & (at < first[-1])]
            if len(at):
                s = np.searchsorted(first, at, "right") - 1
                z = np.exp(2j * np.pi * (at - first[s]) / (first[s + 1] - first[s])).mean()
                out["phase"][i, j] = np.angle(z) / (2 * np.pi) % 1.0
                out["steady"][i, j] = abs(z)
    return out


def name2(air: float, again: float, phase: float) -> str:
    """A two-legged gait in a word."""
    apart = min(phase, 1 - phase)  # 0: together, 0.5: evenly alternating
    if np.isnan(again) or np.isnan(phase) or again > 0.75:
        return "stand" if air < 0.03 else "one leg"
    if again > 0.25:
        return "skip" if air >= 0.03 else "shuffle"
    if air < 0.03:
        return "walk"
    return "run" if apart > 0.35 else "gallop" if apart > 0.12 else "hop"


def names2(r: dict) -> list[str]:
    ph = r["phase"].reshape(-1, r["phase"].shape[-1])[:, 1]
    return [name2(*v) for v in zip(r["air"].ravel(), r["again"].ravel(), ph, strict=True)]


def apart(phase: np.ndarray, i: int, j: int) -> np.ndarray:
    """How far apart feet i and j land, in strides: 0 together, 0.5 evenly alternating."""
    d = (phase[..., i] - phase[..., j]) % 1.0
    return np.minimum(d, 1 - d)


def name4(air: float, phase: np.ndarray) -> str:
    """A four-legged gait in a word. Feet: back near, back far, front near, front far."""

    def near(i, j, most):
        return apart(phase, i, j) < most

    if (near(0, 3, 0.15) and near(1, 2, 0.15)) or (near(0, 2, 0.15) and near(1, 3, 0.15)):
        return "bound" if near(0, 1, 0.15) else "trot"  # a back foot with a front foot
    if near(0, 1, 0.3) and near(2, 3, 0.3) and air >= 0.03:
        return "gallop"  # both back feet, then both front feet
    return "walk" if air < 0.03 else "run"


def tell(r: dict, i: slice | np.ndarray = slice(None)) -> str:
    ok = r["ok"][i]
    q = {k: r[k][i][ok] for k in ("speed", "miss", "effort", "air", "slid", "knees", "beat")}
    if not ok.any():
        return f"upright 0/{len(ok)}, {r['up'][i].mean():.1f} s up"
    m = {k: np.median(v) for k, v in q.items()}
    names = names2({k: r[k][i][ok] for k in ("air", "again", "phase")})
    top = max(set(names), key=names.count)
    return (
        f"upright {ok.sum()}/{len(ok)}  speed {m['speed']:.2f} (miss {m['miss']:.2f})  "
        f"effort {m['effort']:.2f}  air {m['air']:.2f}  beat {m['beat']:.2f}/s  "
        f"slid {m['slid']:.2f}  knees {m['knees']:.2f}  {top} {names.count(top) / len(names):.0%}"
    )
