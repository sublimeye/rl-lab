"""You versus the pilot (post 18): post 14's gauntlet where an opponent plays the threats.

The course is the gauntlet's, with its own encounters taken out. In their place an attacker has
a budget of shots: birds and missiles with the bodies the pilot trained against (same speed,
turning, fuel, and a bird still commits to a straight line about a second from contact), but
launched and steered by somebody: a person on the site, a script, or a network. Frogs keep
their own beat.

An attacker picks one of 18 orders, every 0.2 s:
- 0: let the newest threat home by itself (or, with nothing in the air, wait);
- 1-5: turn the newest threat hard up, up, straight on, down, hard down (for one flying back
  along the route at the drone, whichever way the route runs);
- 6-11: launch a bird at one of six heights; 12-17: a missile.
Earlier threats home by themselves once a newer one is launched.

VersusFleet is post 14's Fleet with this in it, so the planner's copies of it (Fleet.take) can
carry the attacker's brain too. Plain numpy: CI imports it without torch.
site/src/lib/versus-sim.js repeats it for one drone.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "017-solo"))

import solo_env as se  # noqa: E402  (puts posts 14 to 16 on the path)

from gauntlet_env import (  # noqa: E402
    BIRD1,
    BIRD_LIFE,
    BIRD_N,
    BIRD_TURN,
    FLYING,
    GONE_R,
    K_PURSUERS,
    LANDED,
    MISSILE1,
    MISSILE_FUEL,
    MISSILE_N,
    MISSILE_TURN,
    OUTCOMES,
    P_KIND,
    Fleet,
    Reward,
)

SHOTS = 3
GAP = 1.0  # s between launches
AHEAD = 34.0  # m ahead of the drone
FIRST, LAST = 8.0, 12.0  # no launch before this far along, or this near the pad (m)
BIRD_SPEED = 7.0
LAUNCH_Y = (1.5, 3.5, 5.5, 7.5, 9.5, 11.5)
TURNS = (-1.0, -0.5, 0.0, 0.5, 1.0)
HOME = 0
N_TURN, N_Y = len(TURNS), len(LAUNCH_Y)
TURN0, BIRD0 = 1, 1 + N_TURN
MISSILE0 = BIRD0 + N_Y
N_ACT = MISSILE0 + N_Y  # 18
EVERY = 4  # updates between an attacker's decisions (0.2 s)
K_SHOW = 3  # threats an attacker's inputs describe, newest first
N_IN = 14 + K_SHOW * 13 + 2 * 7

BIRDS = P_KIND == 0


class VersusFleet(Fleet):
    """`arm`: the share of courses flown against the attacker (the rest keep their own
    encounters). `brain(fleet, idx) -> orders` is asked every EVERY updates of each flight."""

    arm = 1.0
    brain = None
    budget = SHOTS  # shots a flight

    def __init__(self, n: int, ph=None, feat=se.FEAT, arm: float = 1.0, brain=None, seed=0):
        super().__init__(n, ph or se.PH45, feat)
        self.arm, self.brain = arm, brain
        self.arm_rng = np.random.default_rng(seed)
        self.armed = np.zeros(n, bool)
        self.shots = np.zeros(n, np.int64)  # left
        self.shot_t = np.full(n, -1e3)  # the last launch
        self.p_cmd = np.full((n, K_PURSUERS), np.nan)  # the share of its turning; nan: homing
        self.p_num = np.zeros((n, K_PURSUERS), np.int64)  # 1, 2, 3: which shot this is
        self.course_id = np.zeros(n, np.int64)  # for scripts that draw their plan per flight

    def take(self, rows) -> VersusFleet:
        new = super().take(rows)
        new.__class__ = VersusFleet
        new.arm, new.brain, new.arm_rng = self.arm, self.brain, self.arm_rng
        return new

    def set_course(self, i: int, c: dict) -> None:
        armed = self.arm >= 1.0 or self.arm_rng.random() < self.arm
        super().set_course(i, dict(c, encounters=[]) if armed else c)
        self.armed[i] = armed
        self.shots[i] = self.budget if armed else 0
        self.shot_t[i] = -1e3
        self.p_cmd[i] = np.nan
        self.p_num[i] = 0
        # a number of the course's own, the same wherever it is flown
        self.course_id[i] = int(c["length"] * 1e6) % (2**31)

    # --- the attacker's side ---------------------------------------------------------------
    def can_launch(self, idx=slice(None)) -> np.ndarray:
        t = self.ticks[idx] * self.ph.dt
        togo = np.abs((self.t_x0[idx] + self.t_x1[idx]) / 2 - self.x[idx])
        return (
            self.armed[idx]
            & (self.outcome[idx] == FLYING)
            & (self.shots[idx] > 0)
            & (t - self.shot_t[idx] >= GAP - 1e-9)
            & (self.progress(idx) >= FIRST)
            & (togo > LAST)
        )

    def steered(self, idx=slice(None)) -> np.ndarray:
        """The slot of the threat the attacker steers (its newest, unless that one is done or
        has committed), or -1."""
        num = self.p_num[idx]
        k = num.argmax(1)
        r = np.arange(len(num))
        live = self.p_on[idx] & ~self.p_done[idx] & self.p_steer[idx] & (num > 0)
        return np.where(live[r, k], k, -1)

    def order_mask(self, idx=slice(None)) -> np.ndarray:
        go, st = self.can_launch(idx), self.steered(idx) >= 0
        out = np.zeros((len(go), N_ACT), bool)
        out[:, HOME] = True
        out[:, TURN0:BIRD0] = st[:, None]
        out[:, BIRD0:] = go[:, None]
        return out

    def order(self, idx: np.ndarray, acts: np.ndarray) -> None:
        """Orders for drones idx (one that isn't on offer counts as HOME)."""
        acts = np.asarray(acts)
        ok = self.order_mask(idx)[np.arange(len(idx)), acts]
        acts = np.where(ok, acts, HOME)
        k = self.steered(idx)
        st = k >= 0
        turn = np.full(len(idx), np.nan)
        is_turn = (acts >= TURN0) & (acts < BIRD0)
        turn[is_turn] = np.array(TURNS)[acts[is_turn] - TURN0] * self.dir[idx[is_turn]]
        self.p_cmd[idx[st], k[st]] = turn[st]
        for i, a in zip(idx[acts >= BIRD0], acts[acts >= BIRD0], strict=True):
            self.launch(int(i), int(a >= MISSILE0), LAUNCH_Y[(a - BIRD0) % N_Y])

    def launch(self, i: int, kind: int, y: float) -> None:
        """Shot at height y, AHEAD m ahead of drone i, on a collision course with it as it
        flies now (as the courses' own threats set out)."""
        t = self.ticks[i] * self.ph.dt
        x = self.x[i] + self.dir[i] * AHEAD
        speed = self.m_speed[i] if kind else BIRD_SPEED
        slot = self._slot(i, kind)
        psi = self._aim(i, x, y, speed)
        end = t + (MISSILE_FUEL if kind else BIRD_LIFE)
        self._spawn(i, slot, x, y, psi, speed, True, True, end, MISSILE1 if kind else BIRD1)
        self.p_cmd[i] = np.nan  # the earlier ones home from here
        self.p_num[i, slot] = SHOTS - self.shots[i] + 1
        self.shots[i] -= 1
        self.shot_t[i] = t

    def step(self, actions: np.ndarray) -> None:
        if self.brain is not None:
            u = self.ticks // self.ph.substeps
            idx = np.nonzero(self.armed & (self.outcome == FLYING) & (u % EVERY == 0))[0]
            if len(idx):
                self.order(idx, self.brain(self, idx))
        super().step(actions)

    def _pursuers_move(self, idx) -> None:
        """Post 14's, where a threat with an order turns as told instead of homing."""
        on = self.p_on[idx]
        if not on.any():
            return
        dt = self.ph.dt
        t = (self.ticks[idx] * dt)[:, None]
        px, py, psi, sp = self.p_x[idx], self.p_y[idx], self.p_psi[idx], self.p_spd[idx]
        rx, ry = self.x[idx][:, None] - px, self.y[idx][:, None] - py
        rvx = self.vx[idx][:, None] - sp * np.cos(psi)
        rvy = self.vy[idx][:, None] - sp * np.sin(psi)
        r2 = np.maximum(rx * rx + ry * ry, 1e-6)
        r = np.sqrt(r2)
        ldot = (rx * rvy - ry * rvx) / r2
        closing = -(rx * rvx + ry * rvy) / r
        steer = self.p_steer[idx]
        commit = on & steer & BIRDS & (closing > 0) & (r < self.lock[idx][:, None] * closing)
        steer = steer & ~commit
        gain = np.where(BIRDS, BIRD_N, MISSILE_N)
        turn = np.where(BIRDS, BIRD_TURN, MISSILE_TURN)
        cmd = self.p_cmd[idx]
        rate = np.where(np.isnan(cmd), np.clip(gain * ldot, -turn, turn), cmd * turn)
        psi = psi + np.where(steer & on, rate * dt, 0.0)
        px = np.where(on, px + sp * np.cos(psi) * dt, px)
        py = np.where(on, py + sp * np.sin(psi) * dt, py)
        self.p_steer[idx], self.p_psi[idx], self.p_x[idx], self.p_y[idx] = steer, psi, px, py
        passed = on & (closing < 0) & (r < 6.0) & (~steer | ~BIRDS)
        leaves = on & ((t >= self.p_end[idx]) | (py < -0.5) | (py > self.ph.ceiling + 4.0)
                       | (r > GONE_R))  # fmt: skip
        count = (passed | leaves) & ~self.p_done[idx]
        if count.any():
            rows, ks = np.nonzero(count)
            j = idx[rows]
            self.p_done[j, ks] = True
            np.add.at(self.beaten, (j, P_KIND[ks]), 1)
        if leaves.any():
            rows, ks = np.nonzero(leaves)
            self.p_on[idx[rows], ks] = False


def attack_inputs(f: VersusFleet, idx: np.ndarray) -> np.ndarray:
    """(len(idx), N_IN): what an attacker's network reads. The true state, with the route
    running to the right: the drone and the pad, the budget, its threats (newest first, with
    where each would pass if neither turned) and the frogs, whose next strike it knows."""
    s = f.dir[idx]
    x, y, vx, vy = f.x[idx], f.y[idx], f.vx[idx], f.vy[idx]
    gx, gy = f.goal()
    gx, gy = gx[idx], gy[idx]
    t = f.ticks[idx] * f.ph.dt
    n = len(idx)
    r = np.arange(n)
    head = np.stack(
        [
            s * (gx - x) / 20, (gy - y) / 10, y / 10, s * vx / 5, vy / 5, s * f.th[idx],
            f.motor[idx] * 2 - 1, f.progress(idx) / 20, (f.t_x1[idx] - f.t_x0[idx]) / 2,
            f.shots[idx] / SHOTS, f.can_launch(idx), np.clip((t - f.shot_t[idx]) / 4, 0, 1),
            f.steered(idx) >= 0, f.grounded[idx],
        ],
        1,
    )  # fmt: skip
    px, py, pvx, pvy, on = f.pursuers(idx)
    live = on & ~f.p_done[idx] & (f.p_num[idx] > 0)
    order = np.argsort(np.where(live, -f.p_num[idx], 99), axis=1, kind="stable")[:, :K_SHOW]
    rows = r[:, None]
    have = live[rows, order]
    dx, dy = px - x[:, None], py - y[:, None]
    rvx, rvy = pvx - vx[:, None], pvy - vy[:, None]
    tc = np.clip(-(dx * rvx + dy * rvy) / np.maximum(rvx**2 + rvy**2, 1e-6), 0.0, 6.0)
    mx, my = dx + rvx * tc, dy + rvy * tc
    sc = s[:, None]
    cols = (
        np.ones_like(dx), np.broadcast_to(P_KIND == 1, dx.shape), sc * dx / 20, dy / 10,
        sc * pvx / 5, pvy / 5, f.p_steer[idx], np.isnan(f.p_cmd[idx]),
        np.clip((f.p_end[idx] - t[:, None]) / 4, 0, 3.5), tc / 3,
        np.clip(sc * mx / 5, -2, 2), np.clip(my / 5, -2, 2), np.hypot(dx, dy) / 20,
    )  # fmt: skip
    th = np.stack([np.where(have, np.asarray(c, float)[rows, order], 0.0) for c in cols], 2)
    fx, fy, _, _ = f.frog_pos(idx)
    hx, hy = f.perch(idx)
    fon = f.frog_on[idx] & ~f.frog_past[idx]
    cols = (
        np.ones_like(fx), sc * (fx - x[:, None]) / 10, (fy - y[:, None]) / 10,
        sc * (hx - x[:, None]) / 10, (hy - y[:, None]) / 10,
        np.clip((t[:, None] - f.frog_s[idx]) / 3, 0, 2), np.clip(f.next_strike(idx) / 3, 0, 2),
    )  # fmt: skip
    fr = np.stack([np.where(fon, c, 0.0) for c in cols], 2)
    out = np.concatenate([head, th.reshape(n, -1), fr.reshape(n, -1)], 1)
    return np.clip(out, -5.0, 5.0).astype(np.float32)


class NetBrain:
    """A trained attacker (a solo_net.SoloNet with N_ACT scores): its top order on offer, or,
    given an rng, one drawn from its probabilities (what a pilot practises against)."""

    def __init__(self, net, rng=None, budget: int = SHOTS):
        self.net, self.rng, self.budget = net, rng, budget

    def __call__(self, f: VersusFleet, idx: np.ndarray) -> np.ndarray:
        x, mask = attack_inputs(f, idx), f.order_mask(idx)
        return self.net.act(x, mask) if self.rng is None else self.net.sample(x, mask, self.rng)


class MixBrain:
    """Several attackers; each flight meets one of them, drawn by its course's number."""

    def __init__(self, brains, weights=None):
        self.brains = list(brains)
        w = np.ones(len(self.brains)) if weights is None else np.asarray(weights, float)
        self.cum = np.cumsum(w / w.sum())

    def which(self, f: VersusFleet, idx) -> np.ndarray:
        u = np.mod(f.course_id[idx] * 0.6180339887498949, 1.0)
        return np.minimum(np.searchsorted(self.cum, u, side="right"), len(self.brains) - 1)

    def __call__(self, f: VersusFleet, idx: np.ndarray) -> np.ndarray:
        who = self.which(f, idx)
        out = np.zeros(len(idx), np.int64)
        for k, b in enumerate(self.brains):
            mine = who == k
            if mine.any():
                out[mine] = b(f, idx[mine])
        return out


class VersusEnv(se.SoloEnv):
    """Post 17's SoloEnv (the pilot's side) with an attacker on a share `arm` of the courses."""

    def __init__(self, n: int, brain=None, arm: float = 1.0, features=se.FEAT, seed: int = 0,
                 hold: int = EVERY, reward: Reward = se.REWARD, timeout: float = 0.0,
                 mix=None):  # fmt: skip
        super().__init__(n, features, mix, seed, hold, reward=reward, timeout=timeout)
        self.env.fleet = VersusFleet(n, self.env.config.physics, features, arm, brain, seed + 11)


class AttackEnv:
    """The attacker's side: n duels against one pilot. step(orders) -> (inputs, mask, reward,
    done): +1 when the pilot fails to land, however the flight ends, -1 when it lands."""

    def __init__(self, n: int, pilot, seed: int = 0, features=se.FEAT, budget: int = SHOTS):
        pay = Reward(progress=0.0, landed=-1.0, failed=1.0, time=0.0)
        self.env = VersusEnv(n, None, 1.0, features, seed, EVERY, pay, timeout=1.0)
        self.env.fleet.budget = budget
        self.n, self.pilot = n, pilot
        self.idx = np.arange(n)

    def _see(self):
        f = self.env.fleet
        return attack_inputs(f, self.idx), f.order_mask(self.idx)

    def reset(self):
        self.x = self.env.reset()
        return self._see()

    def step(self, orders: np.ndarray):
        moves = self.pilot.act(self.x, self.env.mask())
        self.env.fleet.order(self.idx, orders)
        self.x, r, done, _ = self.env.step(moves)
        x, mask = self._see()
        return x, mask, r, done


def duel(pilot, seeds, brain, hold: int = EVERY, cap: int = 1300, features=se.FEAT):
    """Fixed courses, flown once each against `brain` (None: nobody attacks): the outcomes and
    the fleet."""
    env = VersusEnv(len(seeds), brain, 1.0, features, seed=7, hold=hold)
    f = env.fleet
    f.budget = getattr(brain, "budget", SHOTS)
    x = env.start(seeds)
    t = 0
    while (f.outcome == FLYING).any() and t < cap:
        x, _, _, _ = env.step(pilot.act(x, env.mask()))
        t += hold
    return [OUTCOMES[o] for o in f.outcome], f


OPEN_PAD = replace(se.FEAT, guard=0.0)

__all__ = ["AttackEnv", "LANDED", "MixBrain", "NetBrain", "VersusEnv", "VersusFleet",
           "attack_inputs", "duel"]  # fmt: skip
