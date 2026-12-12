/**
 * Draws post 19's creature (a small dinosaur) and its footfall strip. Feet on the near side wear
 * one colour and feet on the far side the other, the same as their rows in the strip.
 */
import { points } from './walk-sim.js';

const TOKENS = ['paper', 'ink', 'muted', 'rule', 'floor', 'grid', 'sky', 'leaf', 'flag', 'lava', 'shade'];

export function readColors(el) {
  const cs = getComputedStyle(el);
  return Object.fromEntries(TOKENS.map((t) => [t, cs.getPropertyValue(`--${t}`).trim()]));
}

/** Near or far side of leg j. */
export const near = (j) => j % 2 === 0;
export const footColor = (j, c) => (near(j) ? c.flag : c.lava);
export const legName = (j, legs) =>
  legs === 2 ? (near(j) ? 'near' : 'far') : `${j < 2 ? 'back' : 'front'}, ${near(j) ? 'near' : 'far'}`;

function shade(color, to, share) {
  return `color-mix(in srgb, ${color} ${Math.round(100 - share * 100)}%, ${to})`;
}

/** Ground, with a mark every metre. cam: {x: metres at the left edge, scale, ground: pixels} */
export function drawGround(ctx, size, cam, c) {
  ctx.fillStyle = c.sky;
  ctx.fillRect(0, 0, size.w, size.h);
  ctx.fillStyle = c.floor;
  ctx.fillRect(0, cam.ground, size.w, size.h - cam.ground);
  ctx.strokeStyle = c.muted;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(0, cam.ground);
  ctx.lineTo(size.w, cam.ground);
  ctx.stroke();
  ctx.fillStyle = c.muted;
  ctx.font = '600 11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const last = Math.ceil(cam.x + size.w / cam.scale);
  for (let m = Math.floor(cam.x); m <= last; m++) {
    const x = (m - cam.x) * cam.scale;
    ctx.globalAlpha = m % 5 ? 0.45 : 0.9;
    ctx.fillRect(x - 0.5, cam.ground, 1, m % 5 ? 5 : 9);
    if (m % 5 === 0) ctx.fillText(`${m} m`, x, cam.ground + 12);
  }
  ctx.globalAlpha = 1;
}

/** Tapered limb from a to b (pixels). */
function limb(ctx, a, b, ra, rb) {
  const t = Math.atan2(b[1] - a[1], b[0] - a[0]);
  ctx.beginPath();
  ctx.arc(a[0], a[1], ra, t + Math.PI / 2, t - Math.PI / 2);
  ctx.arc(b[0], b[1], rb, t - Math.PI / 2, t + Math.PI / 2);
  ctx.closePath();
  ctx.fill();
}

export function drawCreature(ctx, cam, creature, c) {
  const p = points(creature);
  const b = creature.body;
  const k = cam.scale;
  const px = ([x, z]) => [(x - cam.x) * k, cam.ground - z * k];
  const skin = c.leaf;
  const back = shade(skin, c.shade, 0.35);
  const leg = (j) => {
    const [h, n, f] = [px(p.hip[j]), px(p.knee[j]), px(p.foot[j])];
    ctx.fillStyle = near(j) ? skin : back;
    limb(ctx, h, n, 0.085 * k, 0.058 * k);
    limb(ctx, n, f, 0.056 * k, 0.034 * k);
    ctx.fillStyle = footColor(j, c);
    const t = creature.ts[j];
    ctx.save();
    ctx.translate(f[0], f[1]);
    ctx.rotate(-t * 0.5);
    ctx.beginPath();
    ctx.ellipse(0.025 * k, 0.005 * k, 0.085 * k, 0.047 * k, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };
  for (let j = 0; j < b.legs; j++) if (!near(j)) leg(j);

  // the body in its own frame: x forward, y down, from the middle of the trunk
  ctx.save();
  const [ox, oz] = px([creature.x, creature.z]);
  ctx.translate(ox, oz);
  ctx.rotate(-creature.th);
  ctx.translate(-b.cx * k, b.cz * k);
  ctx.scale(k, k);
  const r = 0.125 * Math.cbrt(b.head / 2);
  ctx.fillStyle = skin;
  ctx.beginPath();
  ctx.moveTo(-0.82, -0.05);
  ctx.bezierCurveTo(-0.6, -0.04, -0.45, -0.15, -0.2, -0.18);
  ctx.bezierCurveTo(0.05, -0.21, 0.25, -0.16, 0.36, -0.2);
  ctx.bezierCurveTo(0.45, -0.23, 0.5, -0.28, 0.6, -0.3);
  ctx.lineTo(0.66, -0.12);
  ctx.bezierCurveTo(0.52, -0.08, 0.5, 0.02, 0.36, 0.08);
  ctx.bezierCurveTo(0.2, 0.15, -0.1, 0.17, -0.28, 0.1);
  ctx.bezierCurveTo(-0.45, 0.04, -0.6, 0.0, -0.82, -0.02);
  ctx.closePath();
  ctx.fill();
  // head and snout
  ctx.beginPath();
  ctx.ellipse(0.62, -0.22, r, r * 0.92, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(0.62 + r * 0.95, -0.22 + r * 0.22, r * 0.75, r * 0.55, 0.08, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#f6f8f8'; // the eye, the same in both themes
  ctx.beginPath();
  ctx.arc(0.62 + r * 0.35, -0.22 - r * 0.3, r * 0.27, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#14181b';
  ctx.beginPath();
  ctx.arc(0.62 + r * 0.43, -0.22 - r * 0.28, r * 0.14, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = back;
  ctx.lineWidth = 0.014;
  ctx.beginPath();
  ctx.moveTo(0.62 + r * 0.9, -0.22 + r * 0.42);
  ctx.lineTo(0.62 + r * 1.6, -0.22 + r * 0.36);
  ctx.stroke();
  ctx.restore();

  for (let j = 0; j < b.legs; j++) if (near(j)) leg(j);
}

/**
 * The footfall strip: a row a leg, a bar while the foot is down. `log` holds [time, down flags]
 * readings, oldest first; `span` seconds fit the width, `now` at the right edge.
 */
export function drawSteps(ctx, size, log, legs, now, span, c) {
  ctx.fillStyle = c.floor;
  ctx.fillRect(0, 0, size.w, size.h);
  const pad = 5;
  const row = (size.h - 2 * pad) / legs;
  const X = (t) => size.w - ((now - t) / span) * size.w;
  for (let j = 0; j < legs; j++) {
    const y = pad + row * j + row * 0.18;
    const h = row * 0.64;
    ctx.fillStyle = c.grid;
    ctx.fillRect(0, y, size.w, h);
    ctx.fillStyle = footColor(j, c);
    let from = null;
    for (let i = 0; i < log.length; i++) {
      const on = log[i][1][j];
      if (on && from === null) from = log[i][0];
      if ((!on || i === log.length - 1) && from !== null) {
        ctx.fillRect(X(from), y, Math.max(1, X(log[i][0]) - X(from)), h);
        from = null;
      }
    }
  }
}
