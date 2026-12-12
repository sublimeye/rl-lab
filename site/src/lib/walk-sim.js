/**
 * Browser port of experiments/019-walk/walk_env.py for one creature: its build, the physics, what
 * the network sees, and the network. The comments there explain the equations; the names match.
 * Checked against Python by test/walk-sim.test.mjs.
 */

export const G = 9.81;
export const SLOTS = 4;
export const HZ = 30; // decisions a second
export const PHYSICS = {
  dt: 1 / 600,
  hold: 20,
  friction: 0.9,
  ground_k: 2e4,
  ground_c: 600,
  stick_c: 1e4,
  foot_r: 0.05,
  knee_r: 0.045,
  head_r: 0.13,
  tail_r: 0.04,
  hip_kp: 160,
  hip_kd: 6,
  knee_kp: 160,
  knee_kd: 6,
  torque: 80,
  stop_k: 600,
  stop_c: 10,
  joint_c: 0.5,
  hip_lo: -1.2,
  hip_hi: 1.4,
  knee_lo: -2.3,
  knee_hi: -0.05,
  heat: 0.006,
};

const [TORSO_M, TORSO_LEN] = [10, 0.8];
const HEAD_AT = [0.62, 0.22];
const TAIL_M = 1.6;
const TAIL_AT = [-0.78, 0.04];
const [THIGH_M, SHIN_M] = [1.6, 0.9];
export const LEG = 0.8;
export const HEAD_M = 2;
const HIP_Z = -0.08;
const SPREAD = 0.32;
export const [STAND_HIP, STAND_KNEE] = [0.3, -0.6];
const [REACH_HIP, REACH_KNEE] = [0.9, 0.9];
export const N_IN = 9 + 8 * SLOTS;

/** A creature's constants from its build: {legs, leg, head, short}. */
export function build({ legs = 2, leg = LEG, head = HEAD_M, short = 1 } = {}) {
  const m0 = TORSO_M + TAIL_M + head;
  const cx = (TAIL_M * TAIL_AT[0] + head * HEAD_AT[0]) / m0;
  const cz = (TAIL_M * TAIL_AT[1] + head * HEAD_AT[1]) / m0;
  let i0 = (TORSO_M * (TORSO_LEN ** 2 + 0.25 ** 2)) / 12 + TORSO_M * (cx ** 2 + cz ** 2);
  i0 += TAIL_M * ((TAIL_AT[0] - cx) ** 2 + (TAIL_AT[1] - cz) ** 2);
  i0 += head * ((HEAD_AT[0] - cx) ** 2 + (HEAD_AT[1] - cz) ** 2 + 0.4 * 0.13 ** 2);
  const b = {
    legs,
    leg,
    head,
    short,
    m0,
    i0,
    cx,
    cz,
    head_x: HEAD_AT[0] - cx,
    head_z: HEAD_AT[1] - cz,
    tail_x: TAIL_AT[0] - cx,
    tail_z: TAIL_AT[1] - cz,
    mass: m0,
    limb: [],
  };
  for (let j = 0; j < legs; j++) {
    const share = j === 0 ? short : 1;
    const hip = legs < 3 ? 0 : j >= 2 ? SPREAD : -SPREAD;
    const a = 0.5 * leg * share;
    const mt = (THIGH_M * a) / (LEG / 2);
    const ms = (SHIN_M * a) / (LEG / 2);
    const c = 0.45 * a;
    b.limb.push({
      share,
      hx: hip - cx,
      hz: HIP_Z - cz,
      a,
      b: a,
      ca: c,
      cb: c,
      mt,
      ms,
      ja: (mt * a * a) / 12 + mt * c * c + ms * a * a,
      jb: (ms * a * a) / 12 + ms * c * c,
      s1: mt * c + ms * a,
      s2: ms * c,
      ml: mt + ms,
    });
    b.mass += mt + ms;
  }
  return b;
}

/** A creature standing with these joint angles, its lowest foot on the ground. */
export function creature(body, { hip, knee, pitch = 0 } = {}) {
  const k = body.legs;
  const apart = [0.15, -0.15, -0.15, 0.15];
  hip ??= apart.slice(0, k).map((v) => STAND_HIP + v);
  knee ??= Array(k).fill(STAND_KNEE);
  const c = {
    body,
    x: 0,
    z: 0,
    th: pitch,
    vx: 0,
    vz: 0,
    w: 0,
    tt: hip.map((v) => pitch + v),
    ts: hip.map((v, j) => pitch + v + knee[j]),
    wt: Array(k).fill(0),
    ws: Array(k).fill(0),
    qh: [...hip],
    qk: [...knee],
    gain: 1,
    down: Array(k).fill(0),
    kneeDown: Array(k).fill(0),
    fallen: false,
    energy: 0,
  };
  c.z = PHYSICS.foot_r - Math.min(...points(c).foot.map((p) => p[1]));
  return c;
}

/** World positions of the joints, the feet, the head and the tail's tip. */
export function points(c) {
  const b = c.body;
  const [s, k] = [Math.sin(c.th), Math.cos(c.th)];
  const at = (x, z) => [c.x + k * x - s * z, c.z + s * x + k * z];
  const hip = b.limb.map((l) => at(l.hx, l.hz));
  const knee = b.limb.map((l, j) => [hip[j][0] + l.a * Math.sin(c.tt[j]), hip[j][1] - l.a * Math.cos(c.tt[j])]);
  const foot = b.limb.map((l, j) => [knee[j][0] + l.b * Math.sin(c.ts[j]), knee[j][1] - l.b * Math.cos(c.ts[j])]);
  return { hip, knee, foot, head: at(b.head_x, b.head_z), tail: at(b.tail_x, b.tail_z) };
}

const clip = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function joint(c, q, w, aim, kp, kd, lo, hi) {
  const ph = PHYSICS;
  const d = kd + kp * ph.dt;
  const t = kp * (aim - q) - d * w;
  const motor = clip(t, -ph.torque, ph.torque) * c.gain;
  const soft = (Math.abs(t) < ph.torque ? d : 0) * c.gain;
  const past = q > hi ? q - hi : q < lo ? q - lo : 0;
  const ds = (past !== 0 ? ph.stop_c + ph.stop_k * ph.dt : 0) + ph.joint_c;
  return [motor - ph.stop_k * past - ds * w, soft + ds, motor, soft];
}

function drag(push, v) {
  const ph = PHYSICS;
  return push > 0 ? Math.min(ph.stick_c, (ph.friction * push) / Math.max(Math.abs(v), 1e-9)) : 0;
}

/** A point on the ground: mass to add (sideways, up), push (sideways, up). */
function ground(pen, vx, vz, gx, gz) {
  const ph = PHYSICS;
  if (!(pen > 0)) return { ex: 0, ez: 0, fx: 0, fz: 0, vx, gx };
  const ez = ph.dt * (ph.ground_c + ph.ground_k * ph.dt);
  const fz = ph.ground_k * pen - (ez / ph.dt) * vz - ez * gz;
  const d = drag(Math.max(ph.ground_k * pen - ph.ground_c * vz, 0), vx);
  return { ex: ph.dt * d, ez, fx: -d * (vx + ph.dt * gx), fz, vx, gx };
}

function correct(c, ax, az) {
  const ph = PHYSICS;
  const up = c.fz - c.ez * az;
  const on = up > 0;
  const d = drag(Math.max(up, 0), c.vx + ph.dt * (c.gx + ax));
  return { ex: ph.dt * d, ez: on ? c.ez : 0, fx: -d * (c.vx + ph.dt * c.gx), fz: on ? c.fz : 0, vx: c.vx, gx: c.gx };
}

/** One physics step. */
export function step(c) {
  const ph = PHYSICS;
  const b = c.body;
  const dt = ph.dt;
  const k = b.legs;
  const [s0, c0, w0] = [Math.sin(c.th), Math.cos(c.th), c.w];
  const L = [];
  for (let j = 0; j < k; j++) {
    const l = b.limb[j];
    const hx = c0 * l.hx - s0 * l.hz;
    const hz = s0 * l.hx + c0 * l.hz;
    const [px, pz] = [-hz, hx];
    const [st, ct, ss, cs] = [Math.sin(c.tt[j]), Math.cos(c.tt[j]), Math.sin(c.ts[j]), Math.cos(c.ts[j])];
    const [wt, ws] = [c.wt[j], c.ws[j]];
    const [atx, atz, bsx, bsz] = [l.a * ct, l.a * st, l.b * cs, l.b * ss];
    const [th, dh, mh, lh] = joint(c, c.tt[j] - c.th, wt - w0, c.qh[j], ph.hip_kp, ph.hip_kd, ph.hip_lo, ph.hip_hi);
    const [tk, dk, mk, lk] = joint(c, c.ts[j] - c.tt[j], ws - wt, c.qk[j], ph.knee_kp, ph.knee_kd, ph.knee_lo, ph.knee_hi);
    const [eh, ek] = [dt * dh, dt * dk];

    const [w02, wt2, ws2] = [w0 * w0, wt * wt, ws * ws];
    const [gx, gz] = [-w02 * hx, -w02 * hz];
    const [kx, kz] = [gx - l.a * wt2 * st, gz + l.a * wt2 * ct];
    const ftx = l.mt * (-gx + l.ca * wt2 * st);
    const ftz = l.mt * (-G - gz - l.ca * wt2 * ct);
    const fsx = l.ms * (-kx + l.cb * ws2 * ss);
    const fsz = l.ms * (-G - kz - l.cb * ws2 * cs);
    const rt = ct * (l.ca * ftx + l.a * fsx) + st * (l.ca * ftz + l.a * fsz) + th - tk;
    const rs = l.cb * (cs * fsx + ss * fsz) + tk;
    const [rx, rz] = [ftx + fsx, ftz + fsz];
    const r0 = px * rx + pz * rz - th;

    const m11 = l.ja + eh + ek;
    const m22 = l.jb + ek;
    const m12 = l.ms * l.a * l.cb * (ct * cs + st * ss) - ek;
    const [tx, tz, sx, sz] = [l.s1 * ct, l.s1 * st, l.s2 * cs, l.s2 * ss];
    const t0 = tx * px + tz * pz - eh;
    const s00 = sx * px + sz * pz;
    const c00 = l.ml * (px * px + pz * pz) + eh;

    const [kvx, kvz] = [c.vx + w0 * px + wt * atx, c.vz + w0 * pz + wt * atz];
    const kneez = c.z + hz - l.a * ct;
    const footz = kneez - l.b * cs;
    const [fvx, fvz] = [kvx + ws * bsx, kvz + ws * bsz];
    const foot = ground(ph.foot_r - footz, fvx, fvz, kx - l.b * ws2 * ss, kz + l.b * ws2 * cs);
    const knee = ground(ph.knee_r - kneez, kvx, kvz, kx, kz);
    L.push({ l, px, pz, atx, atz, bsx, bsz, wt, ws, mh, lh, mk, lk, rt, rs, rx, rz, r0, m11, m22, m12, tx, tz, sx, sz, t0, s00, c00, foot, knee });
  }
  let ends = [];
  for (const [ox, oz, r] of [
    [b.head_x, b.head_z, ph.head_r],
    [b.tail_x, b.tail_z, ph.tail_r],
  ]) {
    const [ex, ez] = [c0 * ox - s0 * oz, s0 * ox + c0 * oz];
    const pen = r - (c.z + ez);
    if (pen > 0) {
      c.fallen = true;
      ends.push({ c: ground(pen, c.vx - w0 * ez, c.vz + w0 * ex, -w0 * w0 * ex, -w0 * w0 * ez), px: -ez, pz: ex });
    }
  }

  const solve = () => {
    let [xx, zz, xz, x0, z0, oo, vx, vz, v0] = [b.mass, b.mass, 0, 0, 0, b.i0, 0, -b.m0 * G, 0];
    for (const q of L) {
      const { l, px, pz, atx, atz, bsx, bsz, foot: f, knee: n } = q;
      const [exj, ezj, gfx, gfz] = [f.ex + n.ex, f.ez + n.ez, f.fx + n.fx, f.fz + n.fz];
      const a11 = q.m11 + exj * atx * atx + ezj * atz * atz;
      const a12 = q.m12 + f.ex * atx * bsx + f.ez * atz * bsz;
      const a22 = q.m22 + f.ex * bsx * bsx + f.ez * bsz * bsz;
      const [qx, qz] = [exj * atx, ezj * atz];
      const [bx, bz, b0] = [q.tx + qx, q.tz + qz, q.t0 + qx * px + qz * pz];
      const [ox, oz] = [f.ex * bsx, f.ez * bsz];
      const [dx, dz, d0] = [q.sx + ox, q.sz + oz, q.s00 + ox * px + oz * pz];
      const f1 = q.rt + atx * gfx + atz * gfz;
      const f2 = q.rs + bsx * f.fx + bsz * f.fz;
      const inv = 1 / (a11 * a22 - a12 * a12);
      const [ux, uz, u0] = [(a22 * bx - a12 * dx) * inv, (a22 * bz - a12 * dz) * inv, (a22 * b0 - a12 * d0) * inv];
      const [yx, yz, y0] = [(a11 * dx - a12 * bx) * inv, (a11 * dz - a12 * bz) * inv, (a11 * d0 - a12 * b0) * inv];
      xx += exj - bx * ux - dx * yx;
      zz += ezj - bz * uz - dz * yz;
      xz += -bx * uz - dx * yz;
      x0 += l.ml * px + exj * px - bx * u0 - dx * y0;
      z0 += l.ml * pz + ezj * pz - bz * u0 - dz * y0;
      oo += q.c00 + exj * px * px + ezj * pz * pz - b0 * u0 - d0 * y0;
      vx += q.rx + gfx - ux * f1 - yx * f2;
      vz += q.rz + gfz - uz * f1 - yz * f2;
      v0 += q.r0 + gfx * px + gfz * pz - u0 * f1 - y0 * f2;
      Object.assign(q, { ux, uz, u0, yx, yz, y0, ft: (a22 * f1 - a12 * f2) * inv, fs: (a11 * f2 - a12 * f1) * inv });
    }
    for (const { c: h, px, pz } of ends) {
      xx += h.ex;
      zz += h.ez;
      x0 += h.ex * px;
      z0 += h.ez * pz;
      oo += h.ex * px * px + h.ez * pz * pz;
      vx += h.fx;
      vz += h.fz;
      v0 += h.fx * px + h.fz * pz;
    }
    const [k11, k12, k13] = [zz * oo - z0 * z0, x0 * z0 - xz * oo, xz * z0 - zz * x0];
    const [k22, k23, k33] = [xx * oo - x0 * x0, xz * x0 - xx * z0, xx * zz - xz * xz];
    const det = 1 / (xx * k11 + xz * k12 + x0 * k13);
    const ax = (k11 * vx + k12 * vz + k13 * v0) * det;
    const az = (k12 * vx + k22 * vz + k23 * v0) * det;
    const a0 = (k13 * vx + k23 * vz + k33 * v0) * det;
    for (const q of L) {
      q.at = q.ft - q.ux * ax - q.uz * az - q.u0 * a0;
      q.as = q.fs - q.yx * ax - q.yz * az - q.y0 * a0;
    }
    return [ax, az, a0];
  };

  let [ax, az, a0] = solve();
  for (const q of L) {
    const [ux, uz] = [ax + a0 * q.px + q.at * q.atx, az + a0 * q.pz + q.at * q.atz];
    q.foot = correct(q.foot, ux + q.as * q.bsx, uz + q.as * q.bsz);
    q.knee = correct(q.knee, ux, uz);
  }
  ends = ends.map((e) => ({ ...e, c: correct(e.c, ax + a0 * e.px, az + a0 * e.pz) }));
  [ax, az, a0] = solve();

  L.forEach((q, j) => {
    const uz = az + a0 * q.pz + q.at * q.atz;
    c.down[j] = q.foot.fz - q.foot.ez * (uz + q.as * q.bsz);
    c.kneeDown[j] = q.knee.fz - q.knee.ez * uz;
    const [ah, ak] = [dt * (q.at - a0), dt * (q.as - q.at)];
    const [mh, mk] = [q.mh - q.lh * ah, q.mk - q.lk * ak];
    const work = Math.max(mh * (q.wt - w0 + ah), 0) + Math.max(mk * (q.ws - q.wt + ak), 0);
    c.energy += dt * (work + ph.heat * (mh * mh + mk * mk));
    c.wt[j] = q.wt + dt * q.at;
    c.ws[j] = q.ws + dt * q.as;
  });
  c.vx += dt * ax;
  c.vz += dt * az;
  c.w += dt * a0;
  c.x += dt * c.vx;
  c.z += dt * c.vz;
  c.th += dt * c.w;
  for (let j = 0; j < k; j++) {
    c.tt[j] += dt * c.wt[j];
    c.ts[j] += dt * c.ws[j];
  }
}

/** What the network sees. */
export function look(c, ask) {
  const b = c.body;
  const x = new Float64Array(N_IN);
  x[0] = (c.z - 0.9) * 2;
  x[1] = Math.sin(c.th);
  x[2] = Math.cos(c.th);
  x[3] = c.vx * 0.5;
  x[4] = c.vz * 0.5;
  x[5] = c.w * 0.25;
  x[6] = ask * 0.5;
  x[7] = (b.leg - LEG) * 3;
  x[8] = (b.head - HEAD_M) * 0.3;
  b.limb.forEach((l, j) => {
    const o = 9 + 8 * j;
    x[o] = 1;
    x[o + 1] = l.hx * 2;
    x[o + 2] = (l.share - 1) * 4;
    x[o + 3] = c.tt[j] - c.th - STAND_HIP;
    x[o + 4] = c.ts[j] - c.tt[j] - STAND_KNEE;
    x[o + 5] = (c.wt[j] - c.w) * 0.1;
    x[o + 6] = (c.ws[j] - c.wt[j]) * 0.1;
    x[o + 7] = c.down[j] > 0 ? 1 : 0;
  });
  return x;
}

/** The network's orders, as angles for the motors to aim for. */
export function aim(c, orders) {
  const ph = PHYSICS;
  for (let j = 0; j < c.body.legs; j++) {
    c.qh[j] = clip(STAND_HIP + REACH_HIP * orders[2 * j], ph.hip_lo, ph.hip_hi);
    c.qk[j] = clip(STAND_KNEE + REACH_KNEE * orders[2 * j + 1], ph.knee_lo, ph.knee_hi);
  }
}

/**
 * A network from its file: little-endian 32-bit numbers, first how many sizes, the sizes, then each
 * layer's weights (inputs x outputs) and offsets.
 */
export function unpackNet(buffer) {
  const v = new DataView(buffer);
  const n = v.getUint32(0, true);
  const sizes = Array.from({ length: n }, (_, i) => v.getUint32(4 + 4 * i, true));
  const all = new Float32Array(buffer, 4 + 4 * n);
  let at = 0;
  const layers = [];
  for (let i = 0; i + 1 < n; i++) {
    const [a, b] = [sizes[i], sizes[i + 1]];
    layers.push({ a, b, w: all.subarray(at, at + a * b), o: all.subarray(at + a * b, at + a * b + b) });
    at += a * b + b;
  }
  return layers;
}

/** tanh layers, plain at the end. */
export function think(net, x) {
  let h = x;
  net.forEach(({ a, b, w, o }, i) => {
    const y = new Float64Array(b);
    for (let p = 0; p < a; p++) {
      const v = h[p];
      if (v === 0) continue;
      for (let q = 0; q < b; q++) y[q] += v * w[p * b + q];
    }
    for (let q = 0; q < b; q++) {
      y[q] += o[q];
      if (i < net.length - 1) y[q] = Math.tanh(y[q]);
    }
    h = y;
  });
  return h;
}

/** Speed at which animals this tall break into a run: v²/(g x leg) = 0.5. */
export const switchSpeed = (leg) => Math.sqrt(0.5 * G * leg);

/** A foot is down when it carries this share of the weight (gait.py's CARRY): a scuff isn't a step. */
export const CARRY = 0.05;
export const feetDown = (c) => c.down.map((v) => v > CARRY * G * c.body.mass);

/**
 * The gait in a word, as gait.py names it, from readings [time, feet down] every `dt` seconds.
 * Two legs: the order of landings tells a run (left, right, left) from a skip (left, left, right).
 */
export function gait(log, legs, dt) {
  const gap = Math.round(0.03 / dt);
  const n = log.length;
  const lands = [];
  const held = new Array(n).fill(false); // anything down, short gaps filled
  for (let j = 0; j < legs; j++) {
    let left = null; // when it last left the ground
    for (let i = 0; i < n; i++) {
      if (!log[i][1][j]) {
        if (i && log[i - 1][1][j]) left = i;
        continue;
      }
      held[i] = true;
      if (!i || log[i - 1][1][j]) continue;
      if (left !== null && i - left < gap) held.fill(true, left, i);
      else lands.push([i, j]);
    }
  }
  lands.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const air = held.filter((v) => !v).length / n;
  let again = 0;
  for (let i = 1; i < lands.length; i++) if (lands[i][1] === lands[i - 1][1]) again++;
  again = lands.length > 1 ? again / (lands.length - 1) : NaN;
  const out = { air, again, word: air < 0.03 ? 'walk' : 'run' };
  // where each foot lands within the first one's stride
  const first = lands.filter((l) => l[1] === 0).map((l) => l[0]);
  const phase = Array.from({ length: legs }, (_, leg) => {
    let [cos, sin, m] = [0, 0, 0];
    for (const [i, j] of lands) {
      const s = first.findIndex((f, k) => i >= f && i < first[k + 1]);
      if (j !== leg || s < 0) continue;
      const a = (2 * Math.PI * (i - first[s])) / (first[s + 1] - first[s]);
      [cos, sin, m] = [cos + Math.cos(a), sin + Math.sin(a), m + 1];
    }
    return m ? (Math.atan2(sin, cos) / (2 * Math.PI) + 1) % 1 : NaN;
  });
  if (legs === 4) out.word = name4(air, phase);
  if (legs > 2) return out;
  const apart = Math.min(phase[1], 1 - phase[1]);
  if (Number.isNaN(again) || again > 0.75) out.word = air < 0.03 ? 'stand' : 'one leg';
  else if (again > 0.25) out.word = air >= 0.03 ? 'skip' : 'shuffle';
  else if (air >= 0.03 && !Number.isNaN(apart)) out.word = apart > 0.35 ? 'run' : apart > 0.12 ? 'gallop' : 'hop';
  return out;
}

/** A four-legged gait in a word (gait.py's name4). Feet: back near, back far, front near, front far. */
function name4(air, phase) {
  const near = (i, j, most) => {
    const d = (phase[i] - phase[j] + 1) % 1;
    return Math.min(d, 1 - d) < most;
  };
  const pairs = (near(0, 3, 0.15) && near(1, 2, 0.15)) || (near(0, 2, 0.15) && near(1, 3, 0.15));
  if (pairs) return near(0, 1, 0.15) ? 'bound' : 'trot'; // a back foot with a front foot
  if (near(0, 1, 0.3) && near(2, 3, 0.3) && air >= 0.03) return 'gallop'; // both back, then both front
  return air < 0.03 ? 'walk' : 'run';
}
