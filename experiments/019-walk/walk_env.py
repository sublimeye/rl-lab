"""A side-view creature that has to learn to walk (post 19). Many at once, in plain numpy.

The creature is a rigid body (with a tail, a neck and a head) on 2 to 4 legs, each a thigh and a
shin ending in a round foot. Its position is (x, z) of the body's centre of mass and one angle per
piece, measured in the world: the body's from level (nose up is positive), each limb's from
straight down (foot forward is positive).

Physics. With world angles the equations of motion are short, and a leg touches the rest only
through the body. So each leg's two unknown accelerations are eliminated by hand, the body's three
are solved, and the legs' follow. Ground and joint stops are stiff springs with dampers, taken at
the *next* moment's speed (implicit), which is the same as adding a little mass where they push;
that keeps them from blowing up. Friction is a drag: stiff enough to hold a foot still, and weaker
once the foot would pass friction's limit and slide. Every step is solved twice, the second time
with the first answer's pushes: feet that pulled let go, and the drag fits the push.

site/src/lib/walk-sim.js repeats this for one creature; site/test/walk-sim.test.mjs checks it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

G = 9.81
SLOTS = 4  # leg slots in the network's inputs and orders; a body fills the first 2 to 4


@dataclass(frozen=True)
class Physics:
    dt: float = 1 / 600
    hold: int = 20  # steps per decision: 30 decisions a second
    friction: float = 0.9
    ground_k: float = 2e4  # N/m
    ground_c: float = 600.0  # N s/m, up and down
    stick_c: float = 1e4  # N s/m, sideways while a foot sticks
    foot_r: float = 0.05
    knee_r: float = 0.045
    head_r: float = 0.13
    tail_r: float = 0.04
    hip_kp: float = 160.0  # motors: N m per rad of error
    hip_kd: float = 6.0
    knee_kp: float = 160.0
    knee_kd: float = 6.0
    torque: float = 80.0  # the most any motor gives
    stop_k: float = 600.0  # joint stops
    stop_c: float = 10.0
    joint_c: float = 0.5  # N m s: joints drag a little, even limp ones
    hip_lo: float = -1.2
    hip_hi: float = 1.4
    knee_lo: float = -2.3  # knees bend one way: the shin swings back
    knee_hi: float = -0.05
    heat: float = 0.006  # W per (N m)^2: holding a joint stiff costs something too


PHYSICS = Physics()

# The plain body, in metres and kilograms.
TORSO_M, TORSO_LEN = 10.0, 0.8
HEAD_M = 2.0
HEAD_AT = (0.62, 0.22)  # from the middle of the body
TAIL_M = 1.6
TAIL_AT = (-0.78, 0.04)
THIGH_M, SHIN_M = 1.6, 0.9
LEG = 0.8
HIP_Z = -0.08
SPREAD = 0.32  # how far the front and back hips sit from the middle, with 3 or 4 legs


@dataclass
class Body:
    """One creature's build."""

    legs: int = 2
    leg: float = LEG  # hip to foot
    head: float = HEAD_M  # kg
    short: float = 1.0  # the first leg's length as a share of the others'

    def hips(self) -> list[float]:
        if self.legs == 2:
            return [0.0, 0.0]
        return [-SPREAD, -SPREAD, SPREAD, SPREAD][: self.legs]


PLAIN = Body()


class Bodies:
    """Constants of n creatures, as arrays (n,) and (n, k)."""

    def __init__(self, n: int, k: int):
        self.n, self.k = n, k
        self.desc = np.zeros((n, 4))  # legs, leg length, head weight, short leg's share
        one = [
            "m0 i0 head_x head_z tail_x tail_z mass".split(),
            "on hx hz a b ca cb mt ms ja jb s1 s2 ml share".split(),
        ]
        for name in one[0]:
            setattr(self, name, np.zeros(n))
        for name in one[1]:
            setattr(self, name, np.zeros((n, k)))

    def put(self, idx: np.ndarray, legs, leg, head, short) -> None:
        """Set the builds of creatures idx; each argument an array (or number) over idx."""
        m = len(idx)
        legs, leg, head, short = (np.broadcast_to(np.asarray(v, float), (m,))
                                  for v in (legs, leg, head, short))  # fmt: skip
        self.desc[idx] = np.stack([legs, leg, head, short], 1)
        # body + tail + head, about their common centre of mass
        m0 = TORSO_M + TAIL_M + head
        cx = (TAIL_M * TAIL_AT[0] + head * HEAD_AT[0]) / m0
        cz = (TAIL_M * TAIL_AT[1] + head * HEAD_AT[1]) / m0
        i0 = TORSO_M * (TORSO_LEN**2 + 0.25**2) / 12 + TORSO_M * (cx**2 + cz**2)
        i0 = i0 + TAIL_M * ((TAIL_AT[0] - cx) ** 2 + (TAIL_AT[1] - cz) ** 2)
        i0 = i0 + head * ((HEAD_AT[0] - cx) ** 2 + (HEAD_AT[1] - cz) ** 2 + 0.4 * 0.13**2)
        self.m0[idx], self.i0[idx] = m0, i0
        self.head_x[idx], self.head_z[idx] = HEAD_AT[0] - cx, HEAD_AT[1] - cz
        self.tail_x[idx], self.tail_z[idx] = TAIL_AT[0] - cx, TAIL_AT[1] - cz
        for j in range(self.k):
            on = (j < legs).astype(float)
            share = short if j == 0 else np.ones(m)
            hip = np.where(legs < 3, 0.0, SPREAD if j >= 2 else -SPREAD)
            a = b = 0.5 * leg * share
            # longer limbs weigh more, in proportion
            mt, ms = THIGH_M * a / (LEG / 2) * on, SHIN_M * b / (LEG / 2) * on
            ca, cb = 0.45 * a, 0.45 * b
            self.on[idx, j], self.share[idx, j] = on, share * on
            self.hx[idx, j], self.hz[idx, j] = (hip - cx) * on, (HIP_Z - cz) * on
            self.a[idx, j], self.b[idx, j], self.ca[idx, j], self.cb[idx, j] = a, b, ca, cb
            self.mt[idx, j], self.ms[idx, j] = mt, ms
            # a missing leg gets a harmless 1 here: its equations read "1 x acceleration = 0"
            self.ja[idx, j] = mt * a * a / 12 + mt * ca * ca + ms * a * a + (1 - on)
            self.jb[idx, j] = ms * b * b / 12 + ms * cb * cb + (1 - on)
            self.s1[idx, j], self.s2[idx, j] = mt * ca + ms * a, ms * cb
            self.ml[idx, j] = mt + ms
        self.mass[idx] = m0 + self.ml[idx].sum(1)


class Herd:
    """n creatures and their motion. step() moves them one physics step."""

    def __init__(self, n: int, k: int = SLOTS, ph: Physics = PHYSICS):
        self.n, self.k, self.ph = n, k, ph
        self.body = Bodies(n, k)
        self.x, self.z, self.th = np.zeros(n), np.zeros(n), np.zeros(n)
        self.vx, self.vz, self.w = np.zeros(n), np.zeros(n), np.zeros(n)
        self.tt, self.ts = np.zeros((n, k)), np.zeros((n, k))  # thigh and shin angles
        self.wt, self.ws = np.zeros((n, k)), np.zeros((n, k))
        self.qh, self.qk = np.zeros((n, k)), np.zeros((n, k))  # the angles the motors aim for
        self.gain = np.ones(n)  # 0 = limp
        self.down = np.zeros((n, k))  # push of the ground on each foot, N
        self.knee_down = np.zeros((n, k))
        self.mh, self.mk = np.zeros((n, k)), np.zeros((n, k))  # motor torques
        self.fallen = np.zeros(n, bool)
        self.energy = np.zeros(n)  # J spent so far
        self.slid = np.zeros(n)  # metres slid by feet on the ground

    # ---------------------------------------------------------------- poses

    def place(self, idx: np.ndarray, hip: np.ndarray, knee: np.ndarray, pitch=0.0) -> None:
        """Put creatures idx at rest with these joint angles, the lowest foot on the ground."""
        b = self.body
        self.th[idx] = pitch
        self.tt[idx] = self.th[idx][:, None] + hip
        self.ts[idx] = self.tt[idx] + knee
        self.qh[idx], self.qk[idx] = hip, knee
        for v in (self.x, self.vx, self.vz, self.w, self.wt, self.ws, self.down, self.knee_down,
                  self.energy, self.slid):  # fmt: skip
            v[idx] = 0.0
        self.fallen[idx] = False
        s, c = np.sin(self.th[idx])[:, None], np.cos(self.th[idx])[:, None]
        foot = (s * b.hx[idx] + c * b.hz[idx] - b.a[idx] * np.cos(self.tt[idx])
                - b.b[idx] * np.cos(self.ts[idx]))  # fmt: skip
        self.z[idx] = self.ph.foot_r - np.where(b.on[idx] > 0, foot, 9.0).min(1)

    def points(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """World positions of the joints, the feet, the head and the tail."""
        b = self.body
        s, c = np.sin(self.th), np.cos(self.th)
        hx = self.x[:, None] + c[:, None] * b.hx - s[:, None] * b.hz
        hz = self.z[:, None] + s[:, None] * b.hx + c[:, None] * b.hz
        kx, kz = hx + b.a * np.sin(self.tt), hz - b.a * np.cos(self.tt)
        fx, fz = kx + b.b * np.sin(self.ts), kz - b.b * np.cos(self.ts)
        return {
            "hip": (hx, hz),
            "knee": (kx, kz),
            "foot": (fx, fz),
            "head": (self.x + c * b.head_x - s * b.head_z, self.z + s * b.head_x + c * b.head_z),
            "tail": (self.x + c * b.tail_x - s * b.tail_z, self.z + s * b.tail_x + c * b.tail_z),
        }

    def com_vx(self) -> np.ndarray:
        """Forward speed of the whole creature's centre of mass."""
        b = self.body
        px = -(np.sin(self.th)[:, None] * b.hx + np.cos(self.th)[:, None] * b.hz)
        leg = (b.ml * (self.vx[:, None] + self.w[:, None] * px)
               + b.s1 * self.wt * np.cos(self.tt) + b.s2 * self.ws * np.cos(self.ts))  # fmt: skip
        return (b.m0 * self.vx + leg.sum(1)) / b.mass

    def mechanical(self) -> np.ndarray:
        """Kinetic plus potential energy (the springs' own energy left out)."""
        b = self.body
        s, c = np.sin(self.th)[:, None], np.cos(self.th)[:, None]
        hx, hz = c * b.hx - s * b.hz, s * b.hx + c * b.hz
        ux, uz = self.vx[:, None] - self.w[:, None] * hz, self.vz[:, None] + self.w[:, None] * hx
        ct, st, cs, ss = np.cos(self.tt), np.sin(self.tt), np.cos(self.ts), np.sin(self.ts)
        tx, tz = ux + b.ca * self.wt * ct, uz + b.ca * self.wt * st
        sx = ux + b.a * self.wt * ct + b.cb * self.ws * cs
        sz = uz + b.a * self.wt * st + b.cb * self.ws * ss
        it, ish = b.mt * b.a**2 / 12, b.ms * b.b**2 / 12
        kin = 0.5 * (b.mt * (tx**2 + tz**2) + b.ms * (sx**2 + sz**2)
                     + it * self.wt**2 + ish * self.ws**2)  # fmt: skip
        zt = self.z[:, None] + hz - b.ca * ct
        zs = self.z[:, None] + hz - b.a * ct - b.cb * cs
        pot = G * (b.mt * zt + b.ms * zs)
        torso = 0.5 * b.m0 * (self.vx**2 + self.vz**2) + 0.5 * b.i0 * self.w**2
        return torso + b.m0 * G * self.z + (kin + pot).sum(1)

    # ---------------------------------------------------------------- one step

    def step(self) -> None:
        ph, b, dt = self.ph, self.body, self.ph.dt
        s0, c0 = np.sin(self.th), np.cos(self.th)
        w0, vx, vz = self.w[:, None], self.vx[:, None], self.vz[:, None]
        sc, cc = s0[:, None], c0[:, None]
        hx, hz = cc * b.hx - sc * b.hz, sc * b.hx + cc * b.hz  # body centre to hip
        px, pz = -hz, hx  # how the hip moves as the body turns
        st, ct, ss, cs = np.sin(self.tt), np.cos(self.tt), np.sin(self.ts), np.cos(self.ts)
        wt, ws = self.wt, self.ws
        atx, atz, bsx, bsz = b.a * ct, b.a * st, b.b * cs, b.b * ss  # ... as each limb turns

        # motors and joint stops: torque now, and how much it drops per unit of joint speed
        bend = self.tt - self.th[:, None]
        hip = ph.hip_kp, ph.hip_kd, ph.hip_lo, ph.hip_hi
        th, dh, mh, lh = self._joint(bend, wt - w0, self.qh, *hip)
        kne = ph.knee_kp, ph.knee_kd, ph.knee_lo, ph.knee_hi
        tk, dk, mk, lk = self._joint(self.ts - self.tt, ws - wt, self.qk, *kne)
        eh, ek = dt * dh, dt * dk

        # each limb's own turning (the centrifugal terms) and weight
        w02, wt2, ws2 = w0 * w0, wt * wt, ws * ws
        gx, gz = -w02 * hx, -w02 * hz  # acceleration of the hip if nothing else changed
        kx, kz = gx - b.a * wt2 * st, gz + b.a * wt2 * ct  # ... of the knee
        ftx, ftz = b.mt * (-gx + b.ca * wt2 * st), b.mt * (-G - gz - b.ca * wt2 * ct)
        fsx, fsz = b.ms * (-kx + b.cb * ws2 * ss), b.ms * (-G - kz - b.cb * ws2 * cs)
        rt = ct * (b.ca * ftx + b.a * fsx) + st * (b.ca * ftz + b.a * fsz) + th - tk
        rs = b.cb * (cs * fsx + ss * fsz) + tk
        rx, rz = ftx + fsx, ftz + fsz
        r0 = px * rx + pz * rz - th

        # the mass matrix: leg by leg (m11 m12 m22), leg to body (t., s.), body (x z 0)
        m11, m22 = b.ja + eh + ek, b.jb + ek
        m12 = b.ms * b.a * b.cb * (ct * cs + st * ss) - ek
        tx, tz, sx, sz = b.s1 * ct, b.s1 * st, b.s2 * cs, b.s2 * ss
        t0, s00 = tx * px + tz * pz - eh, sx * px + sz * pz
        cx0, cz0 = b.ml * px, b.ml * pz
        c00 = b.ml * (px * px + pz * pz) + eh

        # what touches the ground: feet and knees, then head and tail
        hipvx, hipvz = vx + w0 * px, vz + w0 * pz
        kvx, kvz = hipvx + wt * atx, hipvz + wt * atz
        kneez = self.z[:, None] + hz - b.a * ct
        footz = kneez - b.b * cs
        fvx, fvz = kvx + ws * bsx, kvz + ws * bsz
        fgx, fgz = kx - b.b * ws2 * ss, kz + b.b * ws2 * cs
        foot = self._ground(ph.foot_r - footz, fvx, fvz, fgx, fgz, b.on)
        knee = self._ground(ph.knee_r - kneez, kvx, kvz, kx, kz, b.on)
        ends = []
        for ox, oz, r in ((b.head_x, b.head_z, ph.head_r), (b.tail_x, b.tail_z, ph.tail_r)):
            ex, ez = c0 * ox - s0 * oz, s0 * ox + c0 * oz
            pen = r - (self.z + ez)
            if (pen > 0).any():
                self.fallen |= pen > 0
                w = self.w
                c = self._ground(pen, self.vx - w * ez, self.vz + w * ex, -w * w * ex, -w * w * ez,
                                 1.0)  # fmt: skip
                ends.append((c, -ez, ex))

        def solve():
            (ex, ez, fx, fz), (jx, jz, nx, nz) = foot[:4], knee[:4]
            e11 = (ex + jx) * atx * atx + (ez + jz) * atz * atz
            e12 = ex * atx * bsx + ez * atz * bsz
            e22 = ex * bsx * bsx + ez * bsz * bsz
            a11, a12, a22 = m11 + e11, m12 + e12, m22 + e22
            qx, qz = (ex + jx) * atx, (ez + jz) * atz
            bx, bz, b0 = tx + qx, tz + qz, t0 + qx * px + qz * pz
            ox, oz = ex * bsx, ez * bsz
            dx, dz, d0 = sx + ox, sz + oz, s00 + ox * px + oz * pz
            f1 = rt + atx * (fx + nx) + atz * (fz + nz)
            f2 = rs + bsx * fx + bsz * fz
            # leave only the body's unknowns
            inv = 1.0 / (a11 * a22 - a12 * a12)
            ux, uz, u0 = (a22 * bx - a12 * dx) * inv, (a22 * bz - a12 * dz) * inv, (
                a22 * b0 - a12 * d0) * inv  # fmt: skip
            yx, yz, y0 = (a11 * dx - a12 * bx) * inv, (a11 * dz - a12 * bz) * inv, (
                a11 * d0 - a12 * b0) * inv  # fmt: skip
            exj, ezj = ex + jx, ez + jz
            gfx, gfz = fx + nx, fz + nz
            xx = b.mass + (exj - bx * ux - dx * yx).sum(1)
            zz = b.mass + (ezj - bz * uz - dz * yz).sum(1)
            xz = (-bx * uz - dx * yz).sum(1)
            x0 = (cx0 + exj * px - bx * u0 - dx * y0).sum(1)
            z0 = (cz0 + ezj * pz - bz * u0 - dz * y0).sum(1)
            oo = b.i0 + (c00 + exj * px * px + ezj * pz * pz - b0 * u0 - d0 * y0).sum(1)
            vx_ = (rx + gfx - ux * f1 - yx * f2).sum(1)
            vz_ = -b.m0 * G + (rz + gfz - uz * f1 - yz * f2).sum(1)
            v0_ = (r0 + gfx * px + gfz * pz - u0 * f1 - y0 * f2).sum(1)
            for (hex_, hez, hfx, hfz, *_), ppx, ppz in ends:
                xx, zz = xx + hex_, zz + hez
                x0, z0 = x0 + hex_ * ppx, z0 + hez * ppz
                oo = oo + hex_ * ppx * ppx + hez * ppz * ppz
                vx_, vz_ = vx_ + hfx, vz_ + hfz
                v0_ = v0_ + hfx * ppx + hfz * ppz
            # the body's 3 x 3, by cofactors
            k11, k12, k13 = zz * oo - z0 * z0, x0 * z0 - xz * oo, xz * z0 - zz * x0
            k22, k23, k33 = xx * oo - x0 * x0, xz * x0 - xx * z0, xx * zz - xz * xz
            det = 1.0 / (xx * k11 + xz * k12 + x0 * k13)
            ax = (k11 * vx_ + k12 * vz_ + k13 * v0_) * det
            az = (k12 * vx_ + k22 * vz_ + k23 * v0_) * det
            a0 = (k13 * vx_ + k23 * vz_ + k33 * v0_) * det
            X, Z, W = ax[:, None], az[:, None], a0[:, None]
            at = (a22 * f1 - a12 * f2) * inv - ux * X - uz * Z - u0 * W
            as_ = (a11 * f2 - a12 * f1) * inv - yx * X - yz * Z - y0 * W
            return ax, az, a0, at, as_

        ax, az, a0, at, as_ = solve()
        X, Z, W = ax[:, None], az[:, None], a0[:, None]
        ux, uz = X + W * px + at * atx, Z + W * pz + at * atz
        foot = self._correct(foot, ux + as_ * bsx, uz + as_ * bsz)
        knee = self._correct(knee, ux, uz)
        ends = [(self._correct(c, ax + a0 * qx, az + a0 * qz), qx, qz) for c, qx, qz in ends]
        ax, az, a0, at, as_ = solve()

        X, Z, W = ax[:, None], az[:, None], a0[:, None]
        uz = Z + W * pz + at * atz
        self.down = foot[3] - foot[1] * (uz + as_ * bsz)
        self.knee_down = knee[3] - knee[1] * uz
        # effort: push given out by the motors, plus heat for holding on
        ah, ak = dt * (at - W), dt * (as_ - at)  # change of joint speed
        mh, mk = mh - lh * ah, mk - lk * ak  # what the motors really gave
        work = np.maximum(mh * (wt - w0 + ah), 0.0) + np.maximum(mk * (ws - wt + ak), 0.0)
        self.energy += dt * (work + ph.heat * (mh * mh + mk * mk)).sum(1)
        self.mh, self.mk = mh, mk
        self.slid += dt * (np.abs(fvx) * (self.down > 0)).sum(1)

        self.vx = self.vx + dt * ax
        self.vz = self.vz + dt * az
        self.w = self.w + dt * a0
        self.wt = wt + dt * at
        self.ws = ws + dt * as_
        self.x = self.x + dt * self.vx
        self.z = self.z + dt * self.vz
        self.th = self.th + dt * self.w
        self.tt = self.tt + dt * self.wt
        self.ts = self.ts + dt * self.ws

    def _joint(self, q, w, aim, kp, kd, lo, hi):
        """A joint's torque now and its drop per unit of joint speed (taken implicitly), then the
        same two for the motor alone."""
        ph, on = self.ph, self.body.on * self.gain[:, None]
        d = kd + kp * ph.dt
        t = kp * (aim - q) - d * w
        motor = np.clip(t, -ph.torque, ph.torque) * on
        soft = np.where(np.abs(t) < ph.torque, d, 0.0) * on
        past = np.where(q > hi, q - hi, np.where(q < lo, q - lo, 0.0))
        ds = np.where(past != 0.0, ph.stop_c + ph.stop_k * ph.dt, 0.0) + ph.joint_c
        ds = ds * self.body.on
        return motor - ph.stop_k * past * self.body.on - ds * w, soft + ds, motor, soft

    def _ground(self, pen, vx, vz, gx, gz, on):
        """A point pushing `pen` into the ground: the mass to add (sideways, up) and the push
        (sideways, up) before the point's new acceleration is counted, then its sideways motion."""
        ph = self.ph
        hit = (pen > 0) * on
        ez = hit * ph.dt * (ph.ground_c + ph.ground_k * ph.dt)
        fz = hit * (ph.ground_k * pen) - ez / ph.dt * vz - ez * gz
        drag = self._drag(hit * np.maximum(ph.ground_k * pen - ph.ground_c * vz, 0.0), vx)
        return ph.dt * drag, ez, -drag * (vx + ph.dt * gx), fz, vx, gx

    def _correct(self, c, ax, az):
        """After the first solve: let go of points that pull, and set the drag by the new push and
        the new sideways speed."""
        ph = self.ph
        ez, fz, vx, gx = c[1], c[3], c[4], c[5]
        up = fz - ez * az
        on = up > 0
        drag = self._drag(np.maximum(up, 0.0), vx + ph.dt * (gx + ax))
        return ph.dt * drag, ez * on, -drag * (vx + ph.dt * gx), fz * on, vx, gx

    def _drag(self, push, v):
        """Friction as a drag, N per m/s: very stiff (the foot sticks) until it would pass
        friction's limit. A drag only ever takes energy out."""
        ph = self.ph
        return np.minimum(ph.stick_c, ph.friction * push / np.maximum(np.abs(v), 1e-9)) * (push > 0)


# -------------------------------------------------------------------- the task

N_IN = 9 + 8 * SLOTS
N_ACT = 2 * SLOTS
STAND_HIP, STAND_KNEE = 0.3, -0.6  # what an order of 0 aims for
REACH_HIP, REACH_KNEE = 0.9, 0.9  # ... and how far an order of 1 moves it


@dataclass(frozen=True)
class Task:
    """What the creature is paid for, per second, and how episodes run."""

    # "distance": metres covered. "near": 1 a second at the speed asked for, next to nothing far
    # from it. "share": the share of the speed asked for that it holds, 0 for standing still.
    # "speed": a point a metre up to the speed asked for; every metre beyond it costs one.
    pay: str = "speed"
    effort: float = 1.0  # price of energy, in points per (weight x metre)
    fall: float = 1.0  # fine for falling
    width: float = 0.4  # "near": m/s off that costs most of the pay
    t_max: float = 10.0
    lo: float = 0.5  # speeds asked for
    hi: float = 3.0
    change: float = 0.25  # chance a second that the speed asked for changes
    moving: float = 0.5  # share of episodes that start mid-stride
    slow: float = 0.0  # share of asks drawn from 0.3 to 0.8 m/s instead


@dataclass(frozen=True)
class Range:
    """Bodies to practise on."""

    legs: tuple[int, ...] = (2,)
    leg: tuple[float, float] = (LEG, LEG)
    head: tuple[float, float] = (HEAD_M, HEAD_M)
    short: tuple[float, float] = (1.0, 1.0)
    short_p: float = 0.0  # share of bodies with a short leg


ONE = Range()


class WalkVec:
    """n creatures practising: step(orders) returns inputs, pay, ended, timed out."""

    def __init__(self, n: int, seed: int, task: Task = Task(), bodies: Range = ONE,
                 ph: Physics = PHYSICS, k: int | None = None):  # fmt: skip
        self.n, self.task, self.range, self.ph = n, task, bodies, ph
        self.k = k or max(bodies.legs)
        self.herd = Herd(n, self.k, ph)
        self.rng = np.random.default_rng(seed)
        self.ticks = np.zeros(n, int)
        self.ask = np.ones(n)
        self.told = True  # False: the network isn't told its body
        self.final: np.ndarray | None = None

    def reset(self) -> np.ndarray:
        self._start(np.arange(self.n))
        # don't all end at once
        self.ticks = self.rng.integers(0, int(self.task.t_max * 30), self.n)
        return self.look()

    def _start(self, idx: np.ndarray) -> None:
        r, b, m = self.rng, self.range, len(idx)
        if not m:
            return
        short = np.where(r.random(m) < b.short_p, r.uniform(*b.short, m), 1.0)
        self.herd.body.put(idx, r.choice(b.legs, m), r.uniform(*b.leg, m), r.uniform(*b.head, m),
                           short)  # fmt: skip
        self.ask[idx] = self._asks(m)
        self.stand(idx, r)
        # half of them start mid-stride: legs anywhere, already moving
        go = idx[r.random(m) < self.task.moving]
        q = (len(go), self.k)
        self.herd.place(go, r.uniform(-0.4, 0.9, q), r.uniform(-1.4, -0.2, q),
                        r.uniform(-0.15, 0.15, len(go)))  # fmt: skip
        self.herd.vx[go] = self.ask[go] * r.uniform(0, 1, len(go))
        self.ticks[idx] = 0

    def _asks(self, m: int) -> np.ndarray:
        r, t = self.rng, self.task
        return np.where(r.random(m) < t.slow, r.uniform(0.3, 0.8, m), r.uniform(t.lo, t.hi, m))

    def stand(self, idx: np.ndarray, rng) -> None:
        """Start standing, legs a little apart (either one in front), with some jitter."""
        m = len(idx)
        apart = np.array([0.15, -0.15, -0.15, 0.15])[: self.k]
        apart = apart * rng.choice([-1.0, 1.0], (m, 1))
        hip = STAND_HIP + apart + rng.uniform(-0.1, 0.1, (m, self.k))
        knee = STAND_KNEE + rng.uniform(-0.1, 0.1, (m, self.k))
        self.herd.place(idx, hip, knee, rng.uniform(-0.05, 0.05, m))

    def look(self) -> np.ndarray:
        """What the network sees: its body's motion, each leg's joints, its build, the speed
        asked for."""
        return look(self.herd, self.ask, self.told)

    def step(self, orders: np.ndarray):
        h, task = self.herd, self.task
        aim(h, orders)
        e0, dist, dec = h.energy.copy(), np.zeros(self.n), self.ph.hold * self.ph.dt
        for _ in range(self.ph.hold):
            h.step()
            dist += h.com_vx() * self.ph.dt
        self.ticks += 1
        v = dist / dec
        spent = (h.energy - e0) / (h.body.mass * G)  # in metres of its own height lifted
        if task.pay == "distance":
            r = dist - task.effort * spent
        elif task.pay == "near":
            r = dec * np.exp(-(((v - self.ask) / task.width) ** 2)) - task.effort * spent
        elif task.pay == "share":
            r = dec * (1 - np.abs(v - self.ask) / self.ask) - task.effort * spent
        else:
            r = dec * (self.ask - np.abs(v - self.ask)) - task.effort * spent
        bad = ~np.isfinite(h.x + h.z + h.th + h.w) | (np.abs(h.z) > 50)
        fell = h.fallen | bad
        r = np.where(fell, -task.fall, r)
        late = ~fell & (self.ticks >= task.t_max * 30)
        done = fell | late
        flip = self.rng.random(self.n) < task.change * dec
        if flip.any():
            self.ask[flip] = self._asks(int(flip.sum()))
        x = self.look()
        if done.any():
            self.final = x  # what the ended ones saw last
            self._start(np.flatnonzero(done))
            x = self.look()
        return x, r, fell, late


def look(h: Herd, ask: np.ndarray, told: bool = True, dtype=np.float32) -> np.ndarray:
    b, k = h.body, h.k
    x = np.zeros((h.n, N_IN), dtype)
    x[:, 0] = (h.z - 0.9) * 2
    x[:, 1], x[:, 2] = np.sin(h.th), np.cos(h.th)
    x[:, 3], x[:, 4], x[:, 5] = h.vx * 0.5, h.vz * 0.5, h.w * 0.25
    x[:, 6] = ask * 0.5
    if told:
        x[:, 7], x[:, 8] = (b.desc[:, 1] - LEG) * 3, (b.desc[:, 2] - HEAD_M) * 0.3
    legs = x[:, 9:].reshape(h.n, SLOTS, 8)
    on = b.on
    legs[:, :k, 0] = on
    if told:
        legs[:, :k, 1], legs[:, :k, 2] = b.hx * 2, (b.share - 1) * 4 * on
    legs[:, :k, 3] = (h.tt - h.th[:, None] - STAND_HIP) * on
    legs[:, :k, 4] = (h.ts - h.tt - STAND_KNEE) * on
    legs[:, :k, 5] = (h.wt - h.w[:, None]) * 0.1 * on
    legs[:, :k, 6] = (h.ws - h.wt) * 0.1 * on
    legs[:, :k, 7] = h.down > 0
    return x


def aim(h: Herd, orders: np.ndarray) -> None:
    """Orders (n, 8), hip and knee for each leg slot, to the angles the motors aim for."""
    o = np.asarray(orders, float).reshape(h.n, SLOTS, 2)[:, : h.k]
    ph = h.ph
    h.qh = np.clip(STAND_HIP + REACH_HIP * o[..., 0], ph.hip_lo, ph.hip_hi)
    h.qk = np.clip(STAND_KNEE + REACH_KNEE * o[..., 1], ph.knee_lo, ph.knee_hi)


class WalkEnv(gym.Env):
    """One creature as a plain Gymnasium environment."""

    metadata = {"render_modes": []}

    def __init__(self, body: Body = PLAIN, task: Task = Task()):
        r = Range((body.legs,), (body.leg,) * 2, (body.head,) * 2, (body.short,) * 2, 1.0)
        self.vec = WalkVec(1, 0, task, r)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N_IN,), np.float32)
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (N_ACT,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.vec.rng = np.random.default_rng(seed)
        self.vec._start(np.arange(1))
        return self.vec.look()[0], {}

    def step(self, action):
        x, r, fell, late = self.vec.step(np.asarray(action)[None])
        done = bool(fell[0] or late[0])
        return (self.vec.final if done else x)[0], float(r[0]), bool(fell[0]), bool(late[0]), {}


def froude(v, leg):
    """Speed squared over (gravity x leg length): animals break into a run near 0.5."""
    return np.asarray(v) ** 2 / (G * np.asarray(leg))


def switch_speed(leg: float, at: float = 0.5) -> float:
    return math.sqrt(at * G * leg)
