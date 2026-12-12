"""The attacker's side of the gauntlet (post 18). Numpy only: CI runs it without torch.

versus_env is imported inside the tests: it adds post 16's moves to expert's table, which post
15's tests (collected in the same run) must not see.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


class Scripted:
    """solo_env.scripted as a pilot with act()."""

    def act(self, x, mask):
        import versus_env as ve

        return ve.se.scripted(x, mask)


class RandomBrain:
    """Random orders on offer, the same for the same course and moment."""

    def __call__(self, f, idx):
        mask = f.order_mask(idx)
        u = np.mod((f.course_id[idx] + 7 * f.ticks[idx])[:, None] * 0.6180339887 +
                   np.arange(mask.shape[1]) * 0.754877, 1.0)  # fmt: skip
        return np.where(mask, u, -1).argmax(1)


def cruise(f):
    """A plain cruise's sticks for every drone of f."""
    import versus_env as ve

    ex = ve.se.expert
    return ex.control(ve.se.fp.nominal(f), np.full(f.n, ex.CANON))


def test_with_nobody_attacking_unarmed_courses_are_post_17s():
    import versus_env as ve

    seeds = list(range(60_000, 60_008))
    out0, f0 = ve.se.fly(ve.se.scripted, seeds, hold=4)
    env = ve.VersusEnv(8, None, 0.0, seed=7)
    x = env.start(seeds)
    f = env.fleet
    for _ in range(330):
        if not (f.outcome == 0).any():
            break
        x = env.step(ve.se.scripted(x, env.mask()))[0]
    assert [ve.OUTCOMES[o] for o in f.outcome] == out0
    assert np.array_equal(f.x, f0.x) and np.array_equal(f.ticks, f0.ticks)


def test_the_budget_holds_whatever_is_ordered():
    import versus_env as ve

    n = 64
    env = ve.AttackEnv(n, Scripted(), seed=3)
    x, mask = env.reset()
    f = env.env.fleet
    rng = np.random.default_rng(0)
    assert x.shape == (n, ve.N_IN) and (f.n_enc == 0).all()
    launched, ended = 0, 0
    for _ in range(250):
        shots, last, ticks = f.shots.copy(), f.shot_t.copy(), f.ticks.copy()
        togo = np.abs(f.goal()[0] - f.x)
        orders = rng.integers(0, ve.N_ACT, n)  # on offer or not
        x, mask, r, done = env.step(orders)
        fired = (f.shots < shots) & ~done
        launched += int(fired.sum())
        ended += int(done.sum())
        assert (f.shots >= 0).all() and (f.shots >= shots - 1)[~done].all()
        now = ticks * f.ph.dt
        assert (now - last >= ve.GAP - 1e-6)[fired].all() and (togo > ve.LAST)[fired].all()
        assert (np.abs(r[done]) == 1).all() and (r[~done] == 0).all()
        assert np.isfinite(x).all()
    assert launched > 100 and ended > 50


def test_homing_is_post_14s_and_turning_stays_within_the_body():
    import versus_env as ve

    from gauntlet_env import BIRD_TURN, MISSILE_TURN, Fleet, make_course

    for seed in range(60_000, 60_006):
        c = make_course(seed, ve.se.ROUGH, ve.se.FEAT, ve.se.PH45)
        a, b = ve.VersusFleet(1), Fleet(1, ve.se.PH45, ve.se.FEAT)
        a.set_course(0, c)
        b.set_course(0, dict(c, encounters=[]))
        for _ in range(50):
            sticks = cruise(a)
            a.step(sticks)
            b.step(sticks)
        assert a.can_launch()[0]
        for kind, act in ((0, ve.BIRD0 + 2), (1, ve.MISSILE0 + 4)):
            a.shot_t[0] = -1e3
            a.order(np.array([0]), np.array([act]))
            assert a.p_on.any()
            k = b._slot(0, kind)
            b._spawn(0, k, a.p_x[0, k], a.p_y[0, k], a.p_psi[0, k], a.p_spd[0, k], True, True,
                     a.p_end[0, k], 1)  # fmt: skip
        for _ in range(40):
            sticks = cruise(a)
            a.step(sticks)
            b.step(sticks)
            assert np.array_equal(a.p_x, b.p_x) and np.array_equal(a.p_steer, b.p_steer)
            assert a.outcome[0] == b.outcome[0]
    # turned as hard as it goes, a threat turns no faster than the pilot's own opponents did
    a = ve.VersusFleet(1)
    a.set_course(0, make_course(60_001, ve.se.ROUGH, ve.se.FEAT, ve.se.PH45))
    a.progress = lambda idx=slice(None): np.full(1, 20.0)[idx]
    for kind, act, lim in ((0, ve.BIRD0, BIRD_TURN), (1, ve.MISSILE0, MISSILE_TURN)):
        a.shot_t[0] = -1e3
        a.order(np.array([0]), np.array([act]))
        k = int(a.steered()[0])
        assert ve.P_KIND[k] == kind
        psi = a.p_psi[0, k]
        a.order(np.array([0]), np.array([ve.TURN0]))
        a.step(np.array([[-1.0, 0.0]]))
        assert abs(abs(a.p_psi[0, k] - psi) - lim * 0.05) < 1e-9


def test_copies_carry_the_attacker():
    """The planner's look-ahead copies the fleet: a copy must live the same future."""
    import versus_env as ve

    seeds = list(range(60_020, 60_028))
    env = ve.VersusEnv(8, RandomBrain(), 1.0, seed=7)
    x = env.start(seeds)
    f = env.fleet
    for _ in range(20):
        x = env.step(ve.se.scripted(x, env.mask()))[0]
    g = f.take(np.arange(8))
    sticks = np.random.default_rng(1).uniform(-0.2, 0.8, (60, 8, 2))
    for a in sticks:
        f.step(a)
        g.step(a)
    assert isinstance(g, ve.VersusFleet) and (f.shots < ve.SHOTS).any()
    assert np.array_equal(f.p_x, g.p_x) and np.array_equal(f.outcome, g.outcome)


def test_attack_inputs_do_not_care_which_way_the_route_runs():
    import versus_env as ve

    from gauntlet_env import make_course

    c = make_course(60_003, ve.se.ROUGH, ve.se.FEAT, ve.se.PH45)
    c = dict(c, wind=0.0, gust=0.0, encounters=[])
    w = c["world"][1]
    m = dict(c, dir=-c["dir"])
    for k in ("start", "target"):
        a, b, top = c[k]
        m[k] = (w - b, w - a, top)
    m["frogs"] = [None if q is None else (w - q[0], *q[1:]) for q in c["frogs"]]
    f = ve.VersusFleet(2)
    f.set_course(0, c)
    f.set_course(1, m)
    both = np.arange(2)
    orders = {50: ve.BIRD0 + 1, 54: ve.TURN0, 70: ve.MISSILE0 + 5, 74: ve.TURN0 + 3}
    for u in range(90):
        if u in orders:
            f.order(both, np.full(2, orders[u]))
        f.step(cruise(f))
        x = ve.attack_inputs(f, both)
        assert np.abs(x[0] - x[1]).max() < 1e-4
    assert f.shots[0] == 1


def test_a_one_shot_budget_gives_one_shot():
    import versus_env as ve

    brain = RandomBrain()
    for budget in (1, 3):
        brain.budget = budget
        _, f = ve.duel(Scripted(), list(range(60_000, 60_006)), brain)
        assert f.budget == budget
        assert (f.p_num <= ve.SHOTS).all()
        assert (budget - f.shots).max() == budget
        assert (f.shots >= 0).all()
    env = ve.AttackEnv(4, Scripted(), budget=1)
    env.reset()
    assert (env.env.fleet.shots == 1).all()
