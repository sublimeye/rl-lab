// The walking creature's browser copy against experiments/019-walk/walk_env.py (post 19).
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { HZ, PHYSICS, aim, build, creature, gait, look, step, think, unpackNet } from '../src/lib/walk-sim.js';

const { cases, walk, gaits } = JSON.parse(readFileSync(new URL('./walk-parity.json', import.meta.url)));
const state = (c) => [c.x, c.z, c.th, c.vx, c.vz, c.w, ...c.tt, ...c.ts, ...c.wt, ...c.ws];
const set = (c, s) => {
  const k = c.body.legs;
  [c.x, c.z, c.th, c.vx, c.vz, c.w] = s;
  ['tt', 'ts', 'wt', 'ws'].forEach((n, i) => (c[n] = s.slice(6 + i * k, 6 + (i + 1) * k)));
};
const close = (a, b, tol, what) =>
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= tol, `${what} [${i}]: ${v} against ${b[i]}`));

test('every decision moves the creature as Python does', () => {
  for (const [n, t] of cases.entries()) {
    const c = creature(build(t.body), t);
    c.gain = t.limp ? 0 : 1;
    close(state(c), t.states[0], 1e-12, `case ${n} start`);
    t.orders.forEach((o, i) => {
      set(c, t.states[i]);
      aim(c, o);
      for (let s = 0; s < PHYSICS.hold; s++) step(c);
      close(state(c), t.states[i + 1], 1e-8, `case ${n} decision ${i}`);
      close([...look(c, 1.5)], t.seen[i], 2e-6, `case ${n} what it sees ${i}`);
    });
    assert.equal(c.fallen, t.fallen);
    assert.ok(Math.abs(c.energy - t.energy.at(-1)) < 1e-5 * (1 + c.energy), `case ${n} energy`);
  }
});

const file = new URL('../public/data/019-walk/many.bin', import.meta.url);
test('the network walks it the same way', { skip: !walk || !existsSync(file) }, () => {
  const buf = readFileSync(file);
  const net = unpackNet(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const c = creature(build(walk.body));
  close([...think(net, look(c, walk.ask))], walk.first, 1e-9, 'first orders');
  walk.x.forEach((x, i) => {
    aim(c, think(net, look(c, walk.ask)));
    for (let s = 0; s < PHYSICS.hold; s++) step(c);
    // small differences grow with every footfall: tight for 3 s, loose to the end
    assert.ok(Math.abs(c.x - x) < (i < 3 * HZ ? 1e-6 : 0.05), `decision ${i}: ${c.x} against ${x}`);
  });
  assert.equal(c.fallen, false);
});

test('footfalls get the same name', { skip: !gaits }, () => {
  for (const g of gaits) {
    const log = [...g.down[0]].map((_, i) => [i / 150, g.down.map((leg) => leg[i] === '1')]);
    const r = gait(log, g.down.length, 1 / 150);
    close([r.air, r.again], [g.air, g.again], 1e-9, g.word);
    assert.equal(r.word, g.word);
  }
});
