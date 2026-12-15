// Post 20: inside post 17's pilot. Its network with units switched off and things hidden from it
// (experiments/020-head/head.py), flying post 17's courses or post 18's duels through
// versus-sim.js. test/head-sim.test.mjs checks it against flights exported from Python.
import { K_FROGS, K_SEE, N_BASE, SIGHT, WEATHER, makeCourse, newDrone, push, step } from "./gauntlet-sim.js";
import { FEAT, PH45, PILOT_EVERY, control, moveMask, newDuel, order, pilotInputs, remember, top } from "./versus-sim.js";

export const SIZES = [512, 512, 256];
export const EDGES = [0, 512, 1024, 1280];
export const N_UNITS = 1280;
export const THINGS = ["birds", "missiles", "frogs"];

// where things are in the 341 inputs (head.py)
const SLOT = 10;
const FROG = 8;
const FRAME = N_BASE + K_SEE * SLOT + K_FROGS * FROG; // 74
const FRAMES = 3;
const P0 = N_BASE;
const F0 = N_BASE + K_SEE * SLOT;
const WARN = 16;
const HIST0 = FRAMES * FRAME;
const MEM0 = HIST0 + 96;
const PREV0 = MEM0 + K_FROGS * 8;
const FAR = SIGHT / 10;
const NO_SLOT = [FAR, 0, 0, 0, 0, 0, 0, 2.0, 2.0, 0];
const NO_FROG = [FAR, 0, 0, 0, 0, 0, FAR, 0];
const NO_MEM = [0, 5.0, 2, 2, 2, 2, 0, 0];

/** The scores and the 1,280 hidden outputs. keep: null, or 1,280 numbers multiplying each
 * unit's output (0 switches it off). */
export function forward(net, x, keep = null) {
  let h = Float32Array.from(x, (v, i) => (v - net.mean[i]) / net.std[i]);
  const hs = new Float32Array(N_UNITS);
  net.layers.forEach((L, k) => {
    const out = new Float32Array(L.rows);
    const last = k === net.layers.length - 1;
    for (let r = 0; r < L.rows; r++) {
      let z = L.bias[r];
      const base = r * L.cols;
      for (let c = 0; c < L.cols; c++) z += L.w[base + c] * h[c];
      if (!last) {
        z = Math.max(z, 0);
        if (keep) z *= keep[EDGES[k] + r];
        hs[EDGES[k] + r] = z;
      }
      out[r] = z;
    }
    h = out;
  });
  return { scores: h, h: hs };
}

/** The inputs as they would read without `things` (a Set of THINGS): birds and missiles taken
 * out of their slots, the rest moved up in order; no frog seen and no strike remembered. */
export function hide(x, things) {
  const y = Float32Array.from(x);
  const birds = things.has("birds");
  const missiles = things.has("missiles");
  for (let fr = 0; fr < FRAMES; fr++) {
    if (birds || missiles) {
      const s = fr * FRAME + P0;
      const kept = [];
      for (let k = 0; k < K_SEE; k++) {
        const v = Array.from(y.subarray(s + k * SLOT, s + (k + 1) * SLOT));
        const gone = v[4] > 0.5 && ((v[5] > 0.5 && birds) || (v[6] > 0.5 && missiles));
        if (!gone) kept.push(v);
      }
      while (kept.length < K_SEE) kept.push(NO_SLOT);
      kept.forEach((v, k) => y.set(v, s + k * SLOT));
      if (missiles) y[fr * FRAME + WARN] = 0;
    }
    if (things.has("frogs")) for (let k = 0; k < K_FROGS; k++) y.set(NO_FROG, fr * FRAME + F0 + k * FROG);
  }
  if (things.has("frogs")) {
    y.fill(0, HIST0, MEM0);
    for (let k = 0; k < K_FROGS; k++) y.set(NO_MEM, MEM0 + k * 8);
  }
  return y;
}

/** What is in its inputs now: { birds, missiles, frogs } as booleans. */
export function sees(x) {
  const out = { birds: false, missiles: false, frogs: false };
  for (let k = 0; k < K_SEE; k++) {
    const s = P0 + k * SLOT;
    if (x[s + 4] > 0.5 && x[s + 5] > 0.5) out.birds = true;
    if (x[s + 4] > 0.5 && x[s + 6] > 0.5) out.missiles = true;
  }
  for (let k = 0; k < K_FROGS; k++) if (x[F0 + k * FROG + 4] > 0.5 || x[MEM0 + k * 8] > 0.5) out.frogs = true;
  return out;
}

/** A flight: one of post 17's courses (with its own birds, missiles and frogs), or a duel
 * (post 18's: the course's own encounters taken out, an attacker's in their place). */
export function newFlight(seed, duel = false) {
  return duel ? newDuel(seed) : newDrone(makeCourse(seed, WEATHER.rough, FEAT, PH45), FEAT, PH45);
}

/** The pilot's decision with units switched off (keep) and things hidden (a Set): its move,
 * and on the pilot its scores (p.scores), its hidden outputs (p.h) and what it saw (p.sees). */
export function think(p, keep = null, hidden = null) {
  const x = pilotInputs(p);
  p.sees = sees(x);
  const { scores, h } = forward(p.net, hidden && hidden.size ? hide(x, hidden) : x, keep);
  p.scores = scores;
  p.h = h;
  p.move = top(scores, moveMask(p.d));
  return p.move;
}

/** One 0.05 s update: the attacker's order (in a duel), the pilot's decision when one is due,
 * the controller, the world, what the pilot senses. As versus-sim's duelUpdate. */
export function headUpdate(p, { keep = null, hidden = null, brain = null } = {}) {
  if (brain && p.u % PILOT_EVERY === 0 && p.d.outcome === 0) order(p.d, brain(p.d));
  if (p.u % PILOT_EVERY === 0) think(p, keep, hidden);
  const [thr, tilt] = control(p.d, p.move);
  step(p.d, thr, tilt);
  p.obs = push(p.d, p.eyes);
  remember(p.mem, p.d);
  p.u += 1;
}

