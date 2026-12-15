// Post 20's pilot with units switched off and things hidden from it (site/src/lib/head-sim.js),
// against flights flown in Python by the same 8-bit network (experiments/020-head/export.py
// --parity writes test/head-parity.json).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { OUTCOMES } from "../src/lib/gauntlet-sim.js";
import { N_UNITS, forward, headUpdate, hide, newFlight, sees } from "../src/lib/head-sim.js";
import { PILOT_EVERY, netBrain, newPilot, pilotInputs, scores, unpackNet8 } from "../src/lib/versus-sim.js";

const fx = JSON.parse(readFileSync(new URL("./head-parity.json", import.meta.url), "utf8"));
const data = new URL("../public/data/018-versus/", import.meta.url);
const read = (name) => {
  const b = readFileSync(new URL(name, data));
  return unpackNet8(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const pilot = read("pilot.bin");
const attacker = netBrain(read("attacker.bin"));
const close = (a, b, tol, what) => {
  assert.equal(a.length, b.length, `${what}: length`);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) / Math.max(1, Math.abs(b[i])) <= tol, `${what}[${i}]: ${v} vs ${b[i]}`));
};

test("intact, forward gives the pilot's own scores", () => {
  const x = fx.flights[0].looks[1].x;
  close([...forward(pilot, x).scores], [...scores(pilot, x)], 1e-6, "scores");
});

for (const f of fx.flights) {
  const what = `${f.duel ? "duel" : "course"} ${f.seed}, ${f.off.length} units off, hidden: ${f.hide.join(" and ") || "nothing"}`;
  test(`${what}: flies as in Python`, () => {
    const keep = new Float32Array(N_UNITS).fill(1);
    for (const u of f.off) keep[u] = 0;
    const hidden = new Set(f.hide);
    const d = newFlight(f.seed, f.duel);
    const p = newPilot(pilot, d, 0);
    const looks = new Map(f.looks.map((l) => [l.u, l]));
    f.states.forEach((s, u) => {
      const want = looks.get(u);
      if (want) {
        const x = pilotInputs(p);
        close(x, want.x, 1e-6, `update ${u} inputs`);
        const y = hidden.size ? hide(x, hidden) : x;
        close([...y], want.hidden, 1e-6, `update ${u} inputs, hidden`);
        const out = forward(pilot, y, f.off.length ? keep : null);
        close([...out.scores], want.scores, 1e-4, `update ${u} scores`);
        close(fx.shown.map((k) => out.h[k]), want.h, 1e-4, `update ${u} hidden outputs`);
        for (const thing of hidden) assert.equal(sees(y)[thing], false, `update ${u}: ${thing} still seen`);
      }
      headUpdate(p, { keep: f.off.length ? keep : null, hidden, brain: f.duel ? attacker : null });
      if (u % PILOT_EVERY === 0) assert.equal(p.move, s[6], `update ${u} move`);
      close([d.x, d.y, d.vx, d.vy, d.th, d.motor], s.slice(0, 6), 1e-9, `update ${u} state`);
    });
    assert.equal(OUTCOMES[d.outcome], f.outcome);
  });
}

test("the fixture has courses and duels, units off and things hidden", () => {
  assert.ok(fx.flights.some((f) => f.duel) && fx.flights.some((f) => !f.duel));
  assert.ok(fx.flights.some((f) => f.off.length) && fx.flights.some((f) => f.hide.includes("frogs")));
  assert.ok(new Set(fx.flights.map((f) => f.outcome)).size >= 3);
});
