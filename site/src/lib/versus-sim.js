// Browser port of post 17's pilot and post 18's duel, on top of gauntlet-sim.js (one drone):
// - the 59 moves and the controller that flies them (experiments/015-teacher/expert.py with
//   016-flawless/fair_planner.py's extra moves and gentler touchdown), assuming still air and
//   the average mass;
// - the pilot's frog-strike memory and last-move inputs (017-solo/solo_env.py): 341 in all;
// - the attacker's side (018-versus/versus_env.py): its budget, launches and steering, the
//   scripts and the trained attacker's inputs;
// - the networks, stored as 8-bit numbers (export.py writes them).
// test/versus-sim.test.mjs checks all of it against flights exported from Python.
import {
  BIRD_LIFE,
  FROG_JITTER,
  FROG_REACH,
  FULL,
  G,
  K_FROGS,
  K_PURSUERS,
  LEAP,
  LEG,
  MISSILE_FUEL,
  MISSILE_TURN,
  BIRD_TURN,
  PHYSICS,
  P_KIND,
  SIGHT,
  WEATHER,
  aimAt,
  frogs,
  goal,
  launchThreat,
  look,
  makeCourse,
  newDrone,
  newEyes,
  nextStrike,
  perch,
  progress,
  push,
  step,
  thrustScale,
} from "./gauntlet-sim.js";

const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

/** The drone of posts 16 to 18: it leans to 45 degrees. */
export const PH45 = { ...PHYSICS, tiltMax: (45 * Math.PI) / 180 };
/** What the pilot is fed and flown on (solo_env.FEAT). */
export const FEAT = { ...FULL, predict: true };

// --- the moves -------------------------------------------------------------------------------
const [CRUISE, JINK, LAND, WAIT, LEVEL] = [0, 1, 2, 3, 4];
const HEIGHTS = [1.5, 3.0, 5.0, 7.0, 9.0, 11.0];

/** expert.MOVES with fair_planner's: [kind, a, b] x 59. */
export const MOVES = (() => {
  const m = [];
  for (const h of HEIGHTS) for (const v of [-3, 0, 4, 7, 10]) m.push([CRUISE, h, v]);
  for (const thr of [1, -1]) for (const tilt of [-1, 0, 1]) m.push([JINK, thr, tilt]);
  for (const s of [2.5, 3.5, 5]) m.push([LAND, s, 0]);
  for (const off of [3.2, 5]) for (const b of [0.1, 0.45]) m.push([WAIT, off, b]);
  for (const v of [4, 7, 10]) m.push([LEVEL, 0, v]);
  for (const off of [3.2, 5]) for (const b of [0.1, 0.45]) m.push([WAIT, -off, b]);
  for (const s of [1, -1])
    for (const off of [3.2, 5]) for (const b of [1.2, 2.5]) m.push([WAIT, s * off, b]);
  m.push([LAND, 7, 0]);
  return m;
})();
export const NM = MOVES.length;
export const DEFAULT = MOVES.findIndex(([k, a, b]) => k === CRUISE && a === 7 && b === 7);
const PAD_NEAR = 25.0;
export const PILOT_EVERY = 4; // updates a move is held (0.2 s)
const MASS0 = 1.0 + 0.5 * WEATHER.rough.heavy;

/** In a few words, what a move is. */
export function moveName(m) {
  const [k, a, b] = MOVES[m];
  if (k === CRUISE) return b === 0 ? `hold at ${a} m` : b < 0 ? `back off at ${a} m` : `cruise at ${a} m, ${b} m/s`;
  if (k === JINK) return `jink ${a > 0 ? "up" : "down"}${b > 0 ? ", forward" : b < 0 ? ", back" : ""}`;
  if (k === LAND) return `land (${a} m/s)`;
  if (k === WAIT) return `wait ${a < 0 ? "beyond" : "beside"} the pad`;
  return `keep level at ${b} m/s`;
}

/** Which moves are on offer: landing and waiting only near the pad. */
export function moveMask(d) {
  const near = Math.abs(goal(d)[0] - d.x) < PAD_NEAR;
  return MOVES.map(([k]) => near || (k !== LAND && k !== WAIT));
}

/** expert.control (with fair_planner's gentler touchdown) in still air at the average mass:
 * the sticks for move m, as the float32 numbers the drone is flown with. */
export function control(d, m) {
  const ph = d.ph;
  const [kind, a, b] = MOVES[m];
  const [gx, gy] = goal(d);
  const top = d.course.target[2];
  const half = (d.course.target[1] - d.course.target[0]) / 2;
  const dir = d.course.dir;
  const dx = gx - d.x;
  let wantVx = dir * b;
  let wantY = a;
  let vyLim = 3.0;
  let tiltLim = 1.0;
  const isLand = kind === LAND;
  if (isLand) {
    const over = Math.abs(dx) < half - 0.15 && Math.abs(d.vx) < 1.2;
    const near = Math.abs(dx) < half + 1.0;
    const low = d.y - LEG < top + 0.1 && Math.abs(dx) > half + 0.2 && Math.abs(dx) < half + 4.0;
    wantVx = low ? 0.0 : clip(2.0 * dx, -a, a);
    wantY = over ? gy - 0.6 : near ? gy + 0.35 : gy + 0.5;
    if (over) vyLim = 1.1;
    if (near) tiltLim = 0.6;
  } else if (kind === WAIT) {
    wantVx = clip(1.2 * (gx - dir * a - d.x), -4.0, 4.0);
    wantY = gy + b;
  }
  let vy = clip(1.5 * (wantY - d.y), -vyLim, vyLim);
  if (kind === LEVEL) vy = d.grounded === 1 ? 1.0 : 0.0;
  let tilt = clip(0.35 * (wantVx - d.vx), -tiltLim, tiltLim);
  const hover = MASS0 / (ph.thrustMax * thrustScale(d.charge) * Math.cos(d.th));
  let thr = clip(2.0 * hover - 1.0 + 0.6 * (vy - d.vy), -1.0, 1.0);
  if (kind === JINK) {
    thr = a;
    tilt = dir * b;
  }
  if (isLand && Math.abs(dx) < half + 0.3 && d.y - LEG - top < 0.6) {
    const cap = (0.8 * ph.landTilt) / ph.tiltMax;
    tilt = clip(tilt, -cap, cap);
  }
  return [Math.fround(thr), Math.fround(tilt)];
}

// --- the pilot's frog memory (solo_env.FrogMemory) --------------------------------------------
const SENSE = 0.05;
const ZONE = FROG_REACH + 0.6 + 0.2;
const LEAPING = LEAP + SENSE;

const newMemory = () => ({
  seenN: [0, 0],
  count: [0, 0],
  first: [0, 0],
  last: [0, 0],
  firstSeen: [NaN, NaN],
});

export function remember(mem, d) {
  const t = d.ticks * d.ph.dt;
  for (let k = 0; k < K_FROGS; k++) {
    const [px, py] = perch(d, k);
    const sight = d.frogOn[k] && Math.hypot(px - d.x, py - d.y) < SIGHT;
    if (d.frogN[k] !== mem.seenN[k] && sight) {
      mem.count[k] += 1;
      if (mem.count[k] === 1) mem.first[k] = d.frogS[k];
      mem.last[k] = d.frogS[k];
    }
    mem.seenN[k] = d.frogN[k];
    if (sight && Number.isNaN(mem.firstSeen[k])) mem.firstSeen[k] = t;
  }
}

function frogMemoryInputs(mem, d) {
  const now = d.ticks * d.ph.dt;
  const [pLo, pHi] = d.feat.frogPeriod;
  const jit = 2 * FROG_JITTER;
  const out = [];
  for (let k = 0; k < K_FROGS; k++) {
    const c = mem.count[k];
    let bLo = pLo;
    let bHi = pHi;
    if (c >= 2) {
      const est = (mem.last[k] - mem.first[k]) / (c - 1);
      const w = (2 * FROG_JITTER + 2 * SENSE) / (c - 1);
      const b1 = Math.max(pLo, est - w);
      const b2 = Math.min(pHi, est + w);
      bLo = Math.min(b1, b2);
      bHi = Math.max(b1, b2);
    }
    let lo = mem.last[k] - SENSE + bLo - jit;
    let hi = mem.last[k] + SENSE + bHi + jit;
    if (c === 0) {
      const start = Number.isNaN(mem.firstSeen[k]) ? now : mem.firstSeen[k];
      lo = now;
      hi = Math.max(now, start) + pHi + jit;
    }
    lo = Math.max(lo, now);
    hi = Math.max(hi, lo);
    const dx = d.frogP[k][0] - d.x;
    const on = d.frogOn[k] && !d.frogPast[k] && !Number.isNaN(mem.firstSeen[k]);
    out.push(on ? 1 : 0, on ? clip(dx / 10, -5, 5) : 5.0);
    for (const v of [lo, hi + LEAPING, lo + bLo - jit, hi + bHi + jit + LEAPING])
      out.push(on ? clip((v - now) / 3, 0, 2) : 2.0);
    out.push(on ? Math.min(c, 5) / 5 : 0.0, on && Math.abs(dx) < ZONE ? 1 : 0);
  }
  return out;
}

// --- networks ---------------------------------------------------------------------------------
/** A network file (export.py): a little-endian u32 header length, a JSON header ({label, sizes,
 * ...}), then the inputs' mean and spread (float32), and per layer each output's scale and bias
 * (float32) and its weights (int8, output by output). Returns flat Float32Arrays. */
export function unpackNet8(buffer) {
  const n = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
  let at = 4 + n;
  const floats = (k) => {
    const out = new Float32Array(buffer.slice(at, at + 4 * k));
    at += 4 * k;
    return out;
  };
  const sizes = header.sizes;
  const mean = floats(sizes[0]);
  const std = floats(sizes[0]);
  const layers = [];
  for (let i = 0; i + 1 < sizes.length; i++) {
    const [cols, rows] = [sizes[i], sizes[i + 1]];
    const scale = floats(rows);
    const bias = floats(rows);
    const q = new Int8Array(buffer, at, rows * cols);
    at += rows * cols;
    const w = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) w[r * cols + c] = q[r * cols + c] * scale[r];
    layers.push({ rows, cols, w, bias });
  }
  return { ...header, mean, std, layers };
}

/** The scores: inputs scaled, ReLU layers, a linear last one. */
export function scores(net, x) {
  let h = Float32Array.from(x, (v, i) => (v - net.mean[i]) / net.std[i]);
  net.layers.forEach((L, i) => {
    const out = new Float32Array(L.rows);
    for (let r = 0; r < L.rows; r++) {
      let z = L.bias[r];
      const base = r * L.cols;
      for (let c = 0; c < L.cols; c++) z += L.w[base + c] * h[c];
      out[r] = i < net.layers.length - 1 ? Math.max(z, 0) : z;
    }
    h = out;
  });
  return h;
}

export function top(sc, mask) {
  let best = -1;
  for (let i = 0; i < mask.length; i++) if (mask[i] && (best < 0 || sc[i] > sc[best])) best = i;
  return best;
}

// --- the pilot --------------------------------------------------------------------------------
/** Post 17's pilot in the cockpit of drone d. noise: its sensors' noise scale (0 for none). */
export function newPilot(net, d, noise = 0) {
  const p = { net, d, eyes: newEyes(d, noise), mem: newMemory(), move: DEFAULT, u: 0 };
  p.obs = look(d, p.eyes);
  remember(p.mem, d);
  return p;
}

export function pilotInputs(p) {
  const [k, a, b] = MOVES[p.move];
  const last = [0, 0, 0, 0, 0, a / 10, b / 10];
  last[k] = 1;
  return [...p.obs, ...frogMemoryInputs(p.mem, p.d), ...last];
}

/** Every 0.2 s: its top move among those on offer. */
export function decide(p) {
  p.move = top(scores(p.net, pilotInputs(p)), moveMask(p.d));
  return p.move;
}

/** One 0.05 s update of the flight: the pilot picks a move when one is due, the controller
 * works the sticks, the world moves on, the pilot looks. */
export function flyUpdate(p) {
  if (p.u % PILOT_EVERY === 0) decide(p);
  const [thr, tilt] = control(p.d, p.move);
  step(p.d, thr, tilt);
  p.obs = push(p.d, p.eyes);
  remember(p.mem, p.d);
  p.u += 1;
}

// --- the attacker (versus_env.VersusFleet) -----------------------------------------------------
export const SHOTS = 3;
export const GAP = 1.0;
export const AHEAD = 34.0;
const FIRST = 8.0;
const LAST = 12.0;
export const BIRD_SPEED = 7.0;
export const LAUNCH_Y = [1.5, 3.5, 5.5, 7.5, 9.5, 11.5];
const TURNS = [-1, -0.5, 0, 0.5, 1];
export const HOME = 0;
const TURN0 = 1;
const BIRD0 = TURN0 + TURNS.length;
const MISSILE0 = BIRD0 + LAUNCH_Y.length;
const N_ACT = MISSILE0 + LAUNCH_Y.length;
const K_SHOW = 3;

/** A duel: the course without its own encounters, and a full budget of shots. */
export function newDuel(seed) {
  const course = { ...makeCourse(seed, WEATHER.rough, FEAT, PH45), encounters: [] };
  const d = newDrone(course, FEAT, PH45);
  d.shots = SHOTS;
  d.shotT = -1e3;
  d.pCmd = Array(K_PURSUERS).fill(null); // the share of its turning it is told; null: homing
  d.pNum = Array(K_PURSUERS).fill(0); // which shot it is
  return d;
}

const togo = (d) => Math.abs(goal(d)[0] - d.x);

/** Why a shot can't be launched now ("" if it can): "shots", "gap", "early", "late", "over". */
export function holdFire(d) {
  if (d.outcome !== 0) return "over";
  if (d.shots <= 0) return "shots";
  if (togo(d) <= LAST) return "late";
  if (progress(d) < FIRST) return "early";
  if (d.ticks * d.ph.dt - d.shotT < GAP - 1e-9) return "gap";
  return "";
}

/** The slot of the threat the attacker steers: its newest, unless done or committed (-1). */
export function steered(d) {
  let k = 0;
  for (let i = 1; i < K_PURSUERS; i++) if (d.pNum[i] > d.pNum[k]) k = i;
  return d.pNum[k] > 0 && d.pOn[k] && !d.pDone[k] && d.pSteer[k] ? k : -1;
}

/** A bird (0) or a missile (1) at height y, AHEAD m ahead of the drone. */
export function launch(d, kind, y) {
  if (holdFire(d)) return false;
  const speed = kind ? d.course.mSpeed : BIRD_SPEED;
  const t = d.ticks * d.ph.dt;
  const x = d.x + d.course.dir * AHEAD;
  const psi = aimAt(d, x, y, speed);
  const slot = launchThreat(d, kind, x, y, psi, speed, t + (kind ? MISSILE_FUEL : BIRD_LIFE));
  d.pCmd.fill(null); // the earlier ones home from here
  d.pNum[slot] = SHOTS - d.shots + 1;
  d.shots -= 1;
  d.shotT = t;
  return true;
}

/** Tells the steered threat how hard to turn: a share of its limit (counter-clockwise +), or
 * null to home. */
export function steer(d, share) {
  const k = steered(d);
  if (k >= 0) d.pCmd[k] = share === null ? null : clip(share, -1, 1);
}

/** The turning that points the steered threat at (x, y) as fast as its body allows. */
export function steerTowards(d, x, y) {
  const k = steered(d);
  if (k < 0) return;
  const limit = P_KIND[k] ? MISSILE_TURN : BIRD_TURN;
  let need = Math.atan2(y - d.pY[k], x - d.pX[k]) - d.pPsi[k];
  need = Math.atan2(Math.sin(need), Math.cos(need));
  d.pCmd[k] = clip(need / (limit * 0.05), -1, 1);
}

export function orderMask(d) {
  const go = !holdFire(d);
  const st = steered(d) >= 0;
  return Array.from({ length: N_ACT }, (_, a) => a === HOME || (a < BIRD0 ? st : go));
}

/** One of the attacker's 18 orders (versus_env). */
export function order(d, a) {
  if (!orderMask(d)[a]) a = HOME;
  if (a < BIRD0) steer(d, a === HOME ? null : TURNS[a - TURN0] * d.course.dir);
  else {
    steer(d, null);
    launch(d, a >= MISSILE0 ? 1 : 0, LAUNCH_Y[(a - BIRD0) % LAUNCH_Y.length]);
  }
}

/** versus_env.attack_inputs. */
export function attackInputs(d) {
  const s = d.course.dir;
  const [gx, gy] = goal(d);
  const t = d.ticks * d.ph.dt;
  const out = [
    (s * (gx - d.x)) / 20,
    (gy - d.y) / 10,
    d.y / 10,
    (s * d.vx) / 5,
    d.vy / 5,
    s * d.th,
    d.motor * 2 - 1,
    progress(d) / 20,
    (d.course.target[1] - d.course.target[0]) / 2,
    d.shots / SHOTS,
    holdFire(d) ? 0 : 1,
    clip((t - d.shotT) / 4, 0, 1),
    steered(d) >= 0 ? 1 : 0,
    d.grounded,
  ];
  const mine = [...Array(K_PURSUERS).keys()]
    .filter((k) => d.pOn[k] && !d.pDone[k] && d.pNum[k] > 0)
    .sort((a, b) => d.pNum[b] - d.pNum[a]);
  for (let q = 0; q < K_SHOW; q++) {
    const k = mine[q];
    if (k === undefined) {
      out.push(...Array(13).fill(0));
      continue;
    }
    const vx = d.pSpd[k] * Math.cos(d.pPsi[k]);
    const vy = d.pSpd[k] * Math.sin(d.pPsi[k]);
    const dx = d.pX[k] - d.x;
    const dy = d.pY[k] - d.y;
    const rvx = vx - d.vx;
    const rvy = vy - d.vy;
    const tc = clip(-(dx * rvx + dy * rvy) / Math.max(rvx * rvx + rvy * rvy, 1e-6), 0, 6);
    out.push(
      1,
      P_KIND[k],
      (s * dx) / 20,
      dy / 10,
      (s * vx) / 5,
      vy / 5,
      d.pSteer[k] ? 1 : 0,
      d.pCmd[k] === null ? 1 : 0,
      clip((d.pEnd[k] - t) / 4, 0, 3.5),
      tc / 3,
      clip((s * (dx + rvx * tc)) / 5, -2, 2),
      clip((dy + rvy * tc) / 5, -2, 2),
      Math.hypot(dx, dy) / 20,
    );
  }
  const next = nextStrike(d);
  frogs(d).forEach((f, k) => {
    if (!d.frogOn[k] || d.frogPast[k]) return out.push(...Array(7).fill(0));
    out.push(
      1,
      (s * (f.x - d.x)) / 10,
      (f.y - d.y) / 10,
      (s * (f.perchX - d.x)) / 10,
      (f.perchY - d.y) / 10,
      clip((t - d.frogS[k]) / 3, 0, 2),
      clip(next[k] / 3, 0, 2),
    );
  });
  return out.map((v) => clip(v, -5, 5));
}

/** A trained attacker: its top order on offer. */
export const netBrain = (net) => (d) => top(scores(net, attackInputs(d)), orderMask(d));

/** A script (scripts.py): three shots, each [D, weapon, height, guide, value]. */
export function scriptBrain(plan) {
  return (d) => {
    const [gx, gy] = goal(d);
    if (!holdFire(d)) {
      const [at, weapon, height] = plan[SHOTS - d.shots];
      if (togo(d) <= at) return (weapon ? MISSILE0 : BIRD0) + height;
    }
    const k = steered(d);
    if (k < 0) return HOME;
    const [, , , guide, value] = plan[d.pNum[k] - 1];
    const off = guide === 1 && Math.hypot(d.pX[k] - d.x, d.pY[k] - d.y) > 12;
    const wait = guide === 2 && Math.hypot(gx - d.x, gy - d.y) > 14;
    if (!off && !wait) return HOME;
    const ax = wait ? gx : d.x;
    const ay = clip((wait ? gy : d.y) + value, 0.8, 12.5);
    const turn = 2 * Math.PI;
    let need = Math.atan2(ay - d.pY[k], ax - d.pX[k]) - d.pPsi[k] + Math.PI;
    need = need - Math.floor(need / turn) * turn - Math.PI;
    const limit = P_KIND[k] ? MISSILE_TURN : BIRD_TURN;
    const share = clip(need / (limit * 0.2), -1, 1) * d.course.dir;
    let best = 0;
    TURNS.forEach((v, i) => {
      if (Math.abs(share - v) < Math.abs(share - TURNS[best])) best = i;
    });
    return TURN0 + best;
  };
}

/** One 0.05 s update of a duel: the attacker's order (brain, every 0.2 s; none for a person,
 * who calls launch and steerTowards), then the pilot's. */
export function duelUpdate(p, brain = null) {
  if (brain && p.u % PILOT_EVERY === 0 && p.d.outcome === 0) order(p.d, brain(p.d));
  flyUpdate(p);
}
