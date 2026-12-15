"""Inside post 17's pilot (post 20): its network with switches, things hidden from it, and its
flights with either. Nothing here trains.

- `forward` runs the network and returns its 1,280 hidden outputs too. `keep` multiplies each
  unit's output (0 switches it off: held at zero, a ReLU unit's resting state).
- `hide` rewrites the inputs as they would read if the birds, the missiles or the frogs weren't
  there: no bird or missile in sight, no frog seen and no strike remembered. Absent is common in
  practice, so the inputs stay in range.
- `fly` flies fixed courses as post 17 did (its top move, every 0.2 s), each drone with switches
  of its own, and can keep what it saw, its hidden outputs and what was going on at each decision.

Plain numpy: CI imports it without torch.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
for _p in ("017-solo", "014-gauntlet", "018-versus"):
    sys.path.insert(0, str(HERE.parent / _p))

import solo_env as se  # noqa: E402
from solo_net import SoloNet, load  # noqa: E402

from gauntlet_env import (  # noqa: E402
    CLEAR,
    ENCOUNTERS,
    FLYING,
    K_FROGS,
    K_SEE,
    LEG,
    N_BASE,
    OUTCOMES,
    P_KIND,
    SIGHT,
)

PILOT = HERE.parent / "017-solo" / "pilot" / "solo.npz"
SIZES = (512, 512, 256)
EDGES = np.cumsum([0, *SIZES])  # unit u is in layer k when EDGES[k] <= u < EDGES[k + 1]
N_UNITS = int(EDGES[-1])
HOLD = 4  # updates a move is held (0.2 s), as post 17 flies it

# where things are in the 341 inputs
SLOT = 10  # a bird or missile: ahead, up, its speed along, its climb, present, bird, missile,
#            seconds to the closest approach, and the miss then, along and up
FROG = 8  # a frog now: ahead, up, speed along, climb, seen, (unused), perch ahead, perch up
FRAME = N_BASE + K_SEE * SLOT + K_FROGS * FROG  # 74
FRAMES = 3
P0 = N_BASE  # the first bird or missile in a frame
F0 = N_BASE + K_SEE * SLOT  # the first frog in a frame
WARN = 16  # "a missile is in the air", in each frame
HIST0 = FRAMES * FRAME  # 222: 3 s of each frog's offset from its perch
MEM0 = HIST0 + 96  # 318: when each frog could strike next, 8 numbers a frog
PREV0 = MEM0 + K_FROGS * 8  # 334: its last move
FAR = SIGHT / 10
NO_SLOT = np.array([FAR, 0, 0, 0, 0, 0, 0, 2.0, 2.0, 0], np.float32)
NO_FROG = np.array([FAR, 0, 0, 0, 0, 0, FAR, 0], np.float32)
NO_MEM = np.array([0, 5.0, 2, 2, 2, 2, 0, 0], np.float32)
THINGS = ("birds", "missiles", "frogs")

# single kinds of course (post 17's solo_eval), on any seeds
KINDS = {
    "gauntlet": se.FEAT,
    "clear": replace(CLEAR, predict=True),
    **{
        ENCOUNTERS[k]: replace(
            se.FEAT, mix=tuple(float(i == k) for i in range(len(ENCOUNTERS))), route_frog=0.0,
            guard=0.0,
        )
        for k in range(1, len(ENCOUNTERS))
    },
    "frogs": replace(CLEAR, predict=True, route_frog=1.0, guard=1.0),
}  # fmt: skip


def pilot() -> SoloNet:
    return load(PILOT)


def layer_of(u) -> np.ndarray:
    return np.searchsorted(EDGES, u, side="right") - 1


def forward(net: SoloNet, x: np.ndarray, keep=None):
    """(scores (n, 59 + extra), hidden outputs (n, 1280)). keep: (1280,) or (n, 1280)."""
    h = ((x - net.mean) / net.std).astype(np.float32)
    hs = []
    for k, (w, b) in enumerate(net.layers[:-1]):
        h = np.maximum(h @ w + b, 0.0)
        if keep is not None:
            h = h * np.asarray(keep, np.float32)[..., EDGES[k] : EDGES[k + 1]]
        hs.append(h)
    w, b = net.layers[-1]
    return h @ w + b, np.concatenate(hs, -1)


def top(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, scores[:, : mask.shape[1]], -np.inf).argmax(1)


def moves_without_each(net: SoloNet, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(decisions, 1280): the top move with that unit alone switched off. The same as forward
    with keep one-hot off, done from the layer after the unit (a unit's outputs reach the
    next layer through one row of its weights)."""
    h = ((x - net.mean) / net.std).astype(np.float32)
    pre, act = [], []
    for w, b in net.layers[:-1]:
        pre.append(h @ w + b)
        h = np.maximum(pre[-1], 0.0)
        act.append(h)
    w, b = net.layers[-1]
    nxt = [*pre[1:], h @ w + b]  # what each layer's units feed: the next layer, or the scores
    out = np.zeros((len(x), N_UNITS), np.int64)
    for k in range(len(SIZES)):
        w_next = net.layers[k + 1][0]
        for j in range(SIZES[k]):
            s = nxt[k] - np.outer(act[k][:, j], w_next[j])
            if k + 1 < len(SIZES):
                s = np.maximum(s, 0.0)
                for w, b in net.layers[k + 2 :]:
                    s = s @ w + b if w is net.layers[-1][0] else np.maximum(s @ w + b, 0.0)
            out[:, EDGES[k] + j] = top(s, mask)
    return out


def hide(x: np.ndarray, things) -> np.ndarray:
    """The inputs as they would read without `things` (some of THINGS). Birds and missiles are
    taken out of their slots and the rest move up, keeping their order (most urgent first), as
    the sensors would list them."""
    x = np.array(x, np.float32, copy=True)
    n = len(x)
    things = set(things)
    for fr in range(FRAMES):
        if things & {"birds", "missiles"}:
            s = fr * FRAME + P0
            slots = x[:, s : s + K_SEE * SLOT].reshape(n, K_SEE, SLOT)
            gone = (slots[..., 4] > 0.5) & (
                ((slots[..., 5] > 0.5) & ("birds" in things))
                | ((slots[..., 6] > 0.5) & ("missiles" in things))
            )
            order = np.argsort(gone, axis=1, kind="stable")
            slots = np.take_along_axis(slots, order[..., None], 1)
            empty = np.arange(K_SEE)[None] >= (K_SEE - gone.sum(1))[:, None]
            slots[empty] = NO_SLOT
            x[:, s : s + K_SEE * SLOT] = slots.reshape(n, -1)
            if "missiles" in things:
                x[:, fr * FRAME + WARN] = 0.0
        if "frogs" in things:
            s = fr * FRAME + F0
            x[:, s : s + K_FROGS * FROG] = np.tile(NO_FROG, K_FROGS)
    if "frogs" in things:
        x[:, HIST0:MEM0] = 0.0
        x[:, MEM0:PREV0] = np.tile(NO_MEM, K_FROGS)
    return x


def sees(x: np.ndarray) -> dict:
    """(n,) bools: what is in its inputs now (the latest frame)."""
    slots = x[:, P0 : P0 + K_SEE * SLOT].reshape(len(x), K_SEE, SLOT)
    on = slots[..., 4] > 0.5
    return {
        "birds": (on & (slots[..., 5] > 0.5)).any(1),
        "missiles": (on & (slots[..., 6] > 0.5)).any(1),
        "frogs": (x[:, F0 + 4 : F0 + K_FROGS * FROG : FROG] > 0.5).any(1)
        | (x[:, MEM0:PREV0:8] > 0.5).any(1),
    }


def situation(f) -> dict:
    """(n,) what is going on around each drone (the truth, not its inputs)."""
    px, py, pvx, pvy, on = f.pursuers()
    dx, dy = px - f.x[:, None], py - f.y[:, None]
    rvx, rvy = pvx - f.vx[:, None], pvy - f.vy[:, None]
    tc = -(dx * rvx + dy * rvy) / np.maximum(rvx**2 + rvy**2, 1e-6)
    miss = np.hypot(dx + rvx * np.maximum(tc, 0), dy + rvy * np.maximum(tc, 0))
    seen = on & (np.hypot(dx, dy) < SIGHT)
    near = seen & (tc > 0) & (tc < 2) & (miss < 2)
    missile = P_KIND == 1
    gx, gy = f.goal()
    return {
        "a bird about to pass": (near & ~missile).any(1),
        "a missile about to pass": (near & missile).any(1),
        "a bird or missile in sight": seen.any(1),
        "a frog within 10 m": (
            f.frog_on & ~f.frog_past & (np.abs(f.frog_p[..., 0] - f.x[:, None]) < 10)
        ).any(1),
        "the pad within 25 m": np.abs(gx - f.x) < se.PAD_NEAR,
        "the first 2 s": f.ticks * f.ph.dt < 2.0,
        "touching down": (np.abs(gx - f.x) < 2.0) & (f.y - gy < 1.5),
        "height": f.y - LEG - f.surface(f.x),
    }


def attacker():
    """Post 18's trained attacker (it practised against post 17's pilot), as a duel's brain."""
    import versus_env as ve

    return ve.NetBrain(load(HERE.parent / "018-versus" / "nets" / "attacker.npz"))


def make_env(n: int, kind: str, noise: int = 7):
    """Courses of a kind (KINDS), or "duel": post 18's courses with its attacker."""
    if kind != "duel":
        return se.SoloEnv(n, KINDS[kind], hold=HOLD, physics=se.PH45, seed=noise)
    import versus_env as ve

    brain = attacker()
    env = ve.VersusEnv(n, brain, 1.0, se.FEAT, seed=noise, hold=HOLD)
    env.fleet.budget = ve.SHOTS
    return env


def fly(net: SoloNet, seeds, kind: str = "gauntlet", noise: int = 7, keep=None,
        record: bool = False, cap: int = 1300, hidden=()):  # fmt: skip
    """Flies each course once: (outcomes, fleet, log). keep: None, (1280,) or one row per
    course; hidden: things hidden from it all flight. With record, log holds per decision of
    each drone still flying: who, when (s), its inputs, its 1,280 hidden outputs (float16), the
    moves on offer, its move and the situation. `noise` seeds the sensors' noise (post 17 flew
    with 7)."""
    env = make_env(len(seeds), kind, noise)
    x = env.start(list(seeds))
    f = env.fleet
    log: dict[str, list] = {}
    t = 0
    while (f.outcome == FLYING).any() and t < cap:
        mask = env.mask()
        scores, hs = forward(net, hide(x, hidden) if hidden else x, keep)
        m = top(scores, mask)
        if record:
            fl = np.nonzero(f.outcome == FLYING)[0]
            s = situation(f)
            for k, v in (("who", fl), ("t", f.ticks[fl] * f.ph.dt), ("x", x[fl]),
                         ("h", hs[fl].astype(np.float16)), ("mask", mask[fl]), ("move", m[fl]),
                         *((k2, v2[fl]) for k2, v2 in s.items())):  # fmt: skip
                log.setdefault(k, []).append(v)
        x = env.step(m)[0]
        t += HOLD
    out = [OUTCOMES[o] for o in f.outcome]
    if record:
        log = {k: np.concatenate(v) for k, v in log.items()}
    return out, f, log


def _job(job):
    seeds, keeps, kind, noise = job
    net = pilot()
    n = len(seeds)
    rows = None if keeps is None else np.repeat(keeps, n, 0)
    out, _, _ = fly(net, list(seeds) * (1 if keeps is None else len(keeps)), kind, noise, rows)
    return np.array([o == "landed" for o in out]).reshape(-1, n)


class Pool:
    """Worker processes, each with one BLAS thread, for flying many switch settings at once."""

    def __init__(self, workers: int = 8):
        import multiprocessing as mp

        old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        os.environ.update({k: "1" for k in old})
        self.pool = mp.get_context("spawn").Pool(workers)
        for k, v in old.items():  # this process keeps its threads
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v

    def landed(self, seeds, keeps=None, kind: str = "gauntlet", noise: int = 7,
               chunk: int = 100, per_job: int = 8) -> np.ndarray:  # fmt: skip
        """(settings, courses) bools: landed or not, for each row of keeps (None: intact, in
        fleets of `chunk`). Settings are flown per_job at a time in one fleet, and a drone's
        sensor noise depends only on its place in the fleet, so row i shares every draw of
        noise with row i + per_job, and with row i % per_job of `reference`."""
        seeds = list(seeds)
        if keeps is None:
            k = [None]
        else:
            keeps = np.asarray(keeps, np.float32)
            pad = -len(keeps) % per_job  # every fleet the same shape, so the noise matches
            keeps = np.concatenate([keeps, np.ones((pad, keeps.shape[1]), np.float32)])
            k = [keeps[i : i + per_job] for i in range(0, len(keeps), per_job)]
        jobs = [(seeds[i : i + chunk], ks, kind, noise)
                for ks in k for i in range(0, len(seeds), chunk)]  # fmt: skip
        parts = self.pool.map(_job, jobs)
        nc = len(range(0, len(seeds), chunk))
        out = np.concatenate(
            [np.concatenate(parts[j * nc : (j + 1) * nc], 1) for j in range(len(k))], 0
        )
        return out if keeps is None else out[: len(out) - pad]

    def reference(self, seeds, kind: str = "gauntlet", noise: int = 7, per_job: int = 8):
        """The intact pilot in each of a fleet's per_job places: (per_job, courses)."""
        return self.landed(seeds, np.ones((per_job, N_UNITS)), kind, noise, per_job=per_job)

    def close(self):
        self.pool.close()
        self.pool.join()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


__all__ = ["EDGES", "HOLD", "KINDS", "N_UNITS", "PILOT", "SIZES", "THINGS", "Pool", "attacker",
           "fly", "forward", "hide", "layer_of", "make_env", "moves_without_each", "pilot", "sees",
           "situation", "top"]  # fmt: skip
