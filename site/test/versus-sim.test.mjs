// Post 18's duel in the browser port (the pilot's 59 moves, its controller, frog memory and 8-bit
// network; the attacker's launches, steering, scripts and inputs) against flights flown in Python
// (experiments/018-versus/export.py --parity writes test/versus-parity.json).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { K_PURSUERS, OUTCOMES } from "../src/lib/gauntlet-sim.js";
import {
  MOVES,
  PILOT_EVERY,
  attackInputs,
  control,
  duelUpdate,
  flyUpdate,
  launch,
  netBrain,
  newDuel,
  newPilot,
  pilotInputs,
  scores,
  scriptBrain,
  steerTowards,
  steered,
  unpackNet8,
} from "../src/lib/versus-sim.js";

const fx = JSON.parse(readFileSync(new URL("./versus-parity.json", import.meta.url), "utf8"));
const data = new URL("../public/data/018-versus/", import.meta.url);
const read = (name) => {
  const b = readFileSync(new URL(name, data));
  return unpackNet8(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const nets = Object.fromEntries(
  ["pilot", "attacker", "hardened", "attacker-hardened"].map((n) => [n, read(`${n}.bin`)]),
);
const worst = {};
const close = (a, b, tol, what, tag) => {
  assert.equal(a.length, b.length, `${what}: length`);
  a.forEach((v, i) => {
    const err = Math.abs(v - b[i]) / Math.max(1, Math.abs(b[i]));
    worst[tag] = Math.max(worst[tag] ?? 0, err);
    assert.ok(err <= tol, `${what}[${i}]: ${v} vs ${b[i]}`);
  });
};

test("the 59 moves are Python's", () => assert.deepEqual(MOVES, fx.moves));

for (const f of fx.flights) {
  const by = f.brain === null ? "nobody" : f.brain in nets ? `the trained ${f.brain}` : "a script";
  test(`duel ${f.seed}, ${f.pilot} against ${by} flies as in Python`, () => {
    const pilot = nets[f.pilot];
    const d = newDuel(f.seed);
    const p = newPilot(pilot, d, 0);
    const brain = f.brain === null ? null : f.brain in nets ? netBrain(nets[f.brain]) : scriptBrain(f.brain);
    const looks = new Map(f.looks.map((l) => [l.u, l]));
    f.states.forEach((s, u) => {
      const want = looks.get(u);
      if (want) {
        const x = pilotInputs(p);
        close(x, want.x, 1e-6, `update ${u} pilot inputs`, "pilot inputs");
        close([...scores(pilot, x)], want.scores, 1e-4, `update ${u} scores`, "scores");
        if (want.attack) close(attackInputs(d), want.attack, 1e-6, `update ${u} attacker inputs`, "attacker inputs");
      }
      duelUpdate(p, brain);
      if (u % PILOT_EVERY === 0) assert.equal(p.move, s[6], `update ${u} move`);
      const K = K_PURSUERS;
      close(
        [d.x, d.y, d.vx, d.vy, d.th, d.motor, ...d.pX, ...d.pY],
        [...s.slice(0, 6), ...s.slice(8, 8 + 2 * K)],
        1e-9,
        `update ${u} state`,
        "states",
      );
      assert.deepEqual([...d.pOn.map(Number), d.shots], s.slice(8 + 2 * K), `update ${u} threats, shots left`);
    });
    assert.equal(OUTCOMES[d.outcome], f.outcome);
  });
}

test("the fixture has launches of both kinds and orders to turn", () => {
  const orders = fx.flights.flatMap((f) => f.states.map((s) => s[7]));
  assert.ok(orders.some((a) => a >= 1 && a < 6) && orders.some((a) => a >= 6 && a < 12) && orders.some((a) => a >= 12));
});

test("a person's threat turns toward the pointer, and the budget holds", () => {
  const d = newDuel(60_101);
  const p = newPilot(nets.pilot, d, 0);
  assert.equal(launch(d, 0, 6), false, "too early");
  for (let u = 0; u < 60; u++) flyUpdate(p);
  assert.equal(launch(d, 0, 6), true);
  assert.equal(launch(d, 0, 6), false, "too soon after the last");
  const k = steered(d);
  const gap = (psi, x, y) => Math.abs(Math.atan2(Math.sin(psi), Math.cos(psi)) - Math.atan2(y - d.pY[k], x - d.pX[k]));
  const at = [d.pX[k], d.pY[k] + 8];
  const before = gap(d.pPsi[k], ...at);
  for (let u = 0; u < 5; u++) {
    steerTowards(d, ...at);
    flyUpdate(p);
  }
  assert.ok(gap(d.pPsi[k], ...at) < before);
  assert.equal(control(d, p.move).length, 2);
});

test.after(() => console.log("duel parity, max relative error:", JSON.stringify(worst)));
