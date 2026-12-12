// How well simple pointer play does in post 18's game: a made-up person who launches as soon as
// allowed at the drone's height, points `off` m below the drone until the threat is `at` m away,
// then points at it, always `lag` updates late (0.05 s each; at half speed that feels like
// 0.1 s). It flies the browser port against a pilot's 8-bit network, sensor noise on.
//
// node experiments/018-versus/pointer.mjs [pilot.bin] [duels]
import { readFileSync, writeFileSync } from "node:fs";
import {
  duelUpdate,
  holdFire,
  launch,
  newDuel,
  newPilot,
  steerTowards,
  steered,
  unpackNet8,
} from "../../site/src/lib/versus-sim.js";

const name = process.argv[2] ?? "pilot.bin";
const n = Number(process.argv[3] ?? 400);
const b = readFileSync(new URL(`../../site/public/data/018-versus/${name}`, import.meta.url));
const net = unpackNet8(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));

function play(seed, { off, at, lag, kind }) {
  const d = newDuel(seed);
  const p = newPilot(net, d, 1);
  const aims = [];
  while (d.outcome === 0) {
    if (!holdFire(d) && steered(d) < 0) launch(d, kind, Math.max(1.5, Math.min(11.5, d.y)));
    const k = steered(d);
    if (k < 0) aims.length = 0;
    else {
      const r = Math.hypot(d.pX[k] - d.x, d.pY[k] - d.y);
      aims.push([d.x, d.y - (r > at ? off : 0)]);
      steerTowards(d, ...aims[Math.max(0, aims.length - 1 - lag)]);
    }
    duelUpdate(p);
  }
  return d.outcome !== 1;
}

const ways = {
  "missile, pointed at the drone": { off: 0, at: 0, lag: 4, kind: 1 },
  "missile, feint with quick hands": { off: 3, at: 12, lag: 0, kind: 1 },
  "missile, feint 0.2 s late": { off: 5, at: 18, lag: 4, kind: 1 },
  "bird, pointed at the drone": { off: 0, at: 0, lag: 4, kind: 0 },
  "bird, feint 0.2 s late": { off: 5, at: 22, lag: 4, kind: 0 },
};
const out = {};
for (const [k, way] of Object.entries(ways)) {
  let won = 0;
  for (let i = 0; i < n; i++) won += play(63_000 + i, way);
  out[k] = { stopped: won, n };
  console.log(`${name}: ${k}: stopped ${won} of ${n}`);
}
writeFileSync(new URL(`./runs/pointer-${name.replace(".bin", "")}.json`, import.meta.url), JSON.stringify(out));
