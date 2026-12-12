"""The walking creature's physics and task (post 19). Numpy only: CI runs it without torch."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import walk_env as we  # noqa: E402

LIMP = replace(we.PHYSICS, stop_k=0.0, stop_c=0.0, joint_c=0.0)


def herd(n=6, k=4, ph=we.PHYSICS, seed=0, high=0.0):
    """Creatures of mixed builds, limp, in random poses and motion."""
    r = np.random.default_rng(seed)
    h = we.Herd(n, k, ph)
    i = np.arange(n)
    h.body.put(i, r.integers(2, k + 1, n), r.uniform(0.5, 1.1, n), r.uniform(1, 6, n),
               r.uniform(0.6, 1, n))  # fmt: skip
    h.place(i, r.uniform(-0.5, 0.7, (n, k)), r.uniform(-1.5, -0.3, (n, k)), r.uniform(-0.3, 0.3, n))
    h.z += high
    h.vx, h.vz, h.w = r.uniform(-1, 2, n), r.uniform(-1, 1, n), r.uniform(-1, 1, n)
    h.wt, h.ws = r.uniform(-2, 2, (n, k)) * h.body.on, r.uniform(-2, 2, (n, k)) * h.body.on
    h.gain[:] = 0.0
    return h


def stored(h):
    """Energy held by the springs of the ground and the joint stops."""
    ph, b, p = h.ph, h.body, h.points()
    e = np.zeros(h.n)
    for k, r in (("foot", ph.foot_r), ("knee", ph.knee_r)):
        e += (0.5 * ph.ground_k * np.maximum(r - p[k][1], 0) ** 2 * b.on).sum(1)
    for k, r in (("head", ph.head_r), ("tail", ph.tail_r)):
        e += 0.5 * ph.ground_k * np.maximum(r - p[k][1], 0) ** 2
    for q, lo, hi in ((h.tt - h.th[:, None], ph.hip_lo, ph.hip_hi),
                      (h.ts - h.tt, ph.knee_lo, ph.knee_hi)):  # fmt: skip
        past = np.maximum(q - hi, 0) + np.maximum(lo - q, 0)
        e += (0.5 * ph.stop_k * past**2 * b.on).sum(1)
    return e


def masses(h, q):
    """World positions and masses of creature 0's parts, straight from the angles."""
    b, k = h.body, h.k
    x, z, th, tt, ts = q[0], q[1], q[2], q[3 : 3 + k], q[3 + k :]
    out = [(b.m0[0], x, z)]
    for j in range(k):
        hx = x + np.cos(th) * b.hx[0, j] - np.sin(th) * b.hz[0, j]
        hz = z + np.sin(th) * b.hx[0, j] + np.cos(th) * b.hz[0, j]
        out.append((b.mt[0, j], hx + b.ca[0, j] * np.sin(tt[j]), hz - b.ca[0, j] * np.cos(tt[j])))
        kx, kz = hx + b.a[0, j] * np.sin(tt[j]), hz - b.a[0, j] * np.cos(tt[j])
        out.append((b.ms[0, j], kx + b.cb[0, j] * np.sin(ts[j]), kz - b.cb[0, j] * np.cos(ts[j])))
    return np.array(out)


def test_accelerations_match_the_textbook():
    """The leg-by-leg solution against the general one, built from positions alone."""
    for seed in range(4):
        h = herd(1, 4, LIMP, seed=seed, high=3.0)
        h.body.put(np.arange(1), 4, 0.9, 3.0, 0.8)
        q = np.concatenate([h.x, h.z, h.th, h.tt[0], h.ts[0]])
        v = np.concatenate([h.vx, h.vz, h.w, h.wt[0], h.ws[0]])
        e, nq = 1e-5, len(q)
        m = np.repeat(masses(h, q)[:, 0], 2)

        def pos(q, h=h):
            return masses(h, q)[:, 1:].ravel()

        jac = np.stack([(pos(q + e * d) - pos(q - e * d)) / (2 * e) for d in np.eye(nq)], 1)
        bend = (pos(q + 1e-4 * v) - 2 * pos(q) + pos(q - 1e-4 * v)) / 1e-8
        b = h.body
        spin = np.concatenate([[0, 0, b.i0[0]], b.mt[0] * b.a[0] ** 2 / 12,
                               b.ms[0] * b.b[0] ** 2 / 12])  # fmt: skip
        g = np.tile([0.0, -we.G], len(m) // 2)
        want = np.linalg.solve(jac.T @ (m[:, None] * jac) + np.diag(spin), jac.T @ (m * (g - bend)))
        h.step()
        now = np.concatenate([h.vx, h.vz, h.w, h.wt[0], h.ws[0]])
        assert np.allclose((now - v) / LIMP.dt, want, atol=2e-4 * (1 + np.abs(want).max()))


def test_in_the_air_nothing_is_gained_or_lost():
    h = herd(32, 4, LIMP, high=60.0)
    e0, v0 = h.mechanical(), h.com_vx()
    for _ in range(1200):
        h.step()
    assert np.allclose(h.com_vx(), v0, atol=1e-2)  # nothing pushes sideways
    swing = (h.mechanical() - e0) / (h.body.mass * we.G)
    plain = -we.G * h.ph.dt * 2.0 / 2  # what stepping costs any falling stone in 2 s
    assert np.abs(swing - plain).max() < 1e-3  # metres of height


def test_a_limp_creature_collapses_and_comes_to_rest():
    h = herd(32, 4)
    e0 = low = h.mechanical() + stored(h)
    for _ in range(5700):
        h.step()
        now = h.mechanical() + stored(h)
        assert (now < low + 0.05 * e0).all()
        low = np.minimum(low, now)
    p = h.points()
    assert (h.z < 0.8 * h.body.desc[:, 1]).all()  # lying, or kneeling on folded legs
    assert np.abs(h.vx).max() < 0.05 and np.abs(h.vz).max() < 0.05 and np.abs(h.w).max() < 0.1
    assert p["foot"][1][h.body.on > 0].min() > 0.0 and p["head"][1].min() > 0.1
    q = h.ts - h.tt
    assert (q[h.body.on > 0] > we.PHYSICS.knee_lo - 0.1).all() and (q < 0.1).all()


def test_no_free_energy():
    """Under wild orders, energy beyond what the motors put in stays a small share of it."""
    v = we.WalkVec(128, 1, bodies=we.Range((2, 3, 4), (0.5, 1.1), (1, 5), (0.7, 1), 0.3))
    v._start(np.arange(128))
    h, r = v.herd, np.random.default_rng(0)
    free, put = np.zeros(128), np.zeros(128)
    for _ in range(60):
        we.aim(h, r.normal(0, 1, (128, 8)))
        for _ in range(h.ph.hold):
            e = h.mechanical() + stored(h)
            h.step()
            hip, knee = h.mh * (h.wt - h.w[:, None]), h.mk * (h.ws - h.wt)
            put += h.ph.dt * (np.maximum(hip, 0) + np.maximum(knee, 0)).sum(1)
            free += np.maximum(h.mechanical() + stored(h) - e - h.ph.dt * (hip + knee).sum(1), 0)
    assert np.median(free / put) < 0.005 and (free / put).max() < 0.03


def test_weight_is_carried_by_the_feet():
    """Four stiff legs stand still; the ground pushes back with exactly the creature's weight."""
    h = we.Herd(1, 4)
    h.body.put(np.arange(1), 4, 0.8, 2.0, 1.0)
    h.place(np.arange(1), np.full((1, 4), 0.3), np.full((1, 4), -0.6))
    for _ in range(1800):
        h.step()
    assert not h.fallen[0] and abs(h.vx[0]) < 0.02
    assert h.down.sum() == pytest.approx(h.body.mass[0] * we.G, rel=0.01)


def test_friction_holds_or_slides():
    """A shove sideways: grippy ground stops the feet, ice lets them go."""
    gone = []
    for mu in (0.9, 0.02):
        h = we.Herd(1, 4, replace(we.PHYSICS, friction=mu))
        h.body.put(np.arange(1), 4, 0.8, 2.0, 1.0)
        h.place(np.arange(1), np.full((1, 4), 0.3), np.full((1, 4), -0.6))
        for i in range(1200):
            if i == 600:
                h.vx += 0.8  # the whole creature, feet too: some skid is right
                h.slid[:] = 0
            h.step()
        gone.append(h.slid[0] / 4)
    assert gone[0] < 0.1 < 0.5 < gone[1]


def test_a_smaller_step_changes_little():
    """Half the step, the same order sequence: nearly the same second."""
    ends = []
    for f in (1, 2):
        v = we.WalkVec(64, 3, ph=replace(we.PHYSICS, dt=1 / 600 / f, hold=20 * f))
        v._start(np.arange(64))
        r = np.random.default_rng(1)
        for _ in range(15):
            we.aim(v.herd, np.repeat(r.uniform(-0.5, 0.5, (1, 8)), 64, 0))
            for _ in range(v.ph.hold):
                v.herd.step()
        ends.append(np.stack([v.herd.x, v.herd.z, v.herd.th]))
    assert np.median(np.abs(ends[0] - ends[1])) < 0.02


def test_missing_legs_do_nothing():
    """Two legs in a four-leg array move exactly as two legs in a two-leg array."""
    r = np.random.default_rng(5)
    out = []
    for k in (2, 4):
        v = we.WalkVec(16, 9, k=k)
        v.herd.body.put(np.arange(16), 2, 0.8, 2.0, 1.0)
        v.herd.place(np.arange(16), np.tile([0.4, 0.1, 0, 0][:k], (16, 1)), np.full((16, k), -0.6))
        r = np.random.default_rng(5)
        for _ in range(30):
            we.aim(v.herd, r.uniform(-1, 1, (16, 8)))
            for _ in range(v.ph.hold):
                v.herd.step()
        out.append(np.stack([v.herd.x, v.herd.z, v.herd.th, v.herd.energy]))
    assert np.allclose(out[0], out[1], atol=1e-9)


def test_practice_runs_and_pays():
    v = we.WalkVec(64, 0, bodies=we.Range((2, 3, 4), (0.6, 1.0), (1, 4), (0.7, 1.0), 0.5))
    x = v.reset()
    r = np.random.default_rng(0)
    ended = 0
    for _ in range(120):
        x, pay, fell, late = v.step(r.normal(0, 0.5, (64, we.N_ACT)))
        assert x.shape == (64, we.N_IN) and np.isfinite(x).all() and np.isfinite(pay).all()
        assert (pay[fell] == -v.task.fall).all()
        ended += int((fell | late).sum())
    assert ended > 30


def test_gymnasium_env():
    env = we.WalkEnv(we.Body(legs=3))
    x, _ = env.reset(seed=1)
    assert env.observation_space.contains(x)
    for _ in range(400):
        x, r, fell, late, _ = env.step(np.zeros(we.N_ACT))
        if fell or late:
            break
    assert fell or late
