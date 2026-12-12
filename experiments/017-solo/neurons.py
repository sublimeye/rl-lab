"""Which of the pilot's neurons fire, and when (post 17's final network; nothing is trained).

The network has three hidden layers of 512, 512 and 256 units; a unit "fires" at a decision when
its output is above zero (they are ReLUs). The pilot flies courses used for nothing else
(50000 up) as it is flown in the post: its top move, held 0.2 s. Counted here:
- at one decision, how many units fire;
- in one flight, how many fire at least once, and how alike two flights' sets are;
- over all flights, how often each unit fires (never, sometimes, always), and what it fires
  for: a bird or missile in sight, a frog within 10 m, the pad within 25 m.
Writes runs/neurons-<name>.json (per unit and per flight, and one typical flight decision by
decision, for a heat map).

uv run experiments/017-solo/neurons.py --net runs/k3a/last.npz --name k3a --flights 100
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import solo_env as se  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import FLYING, OUTCOMES, SIGHT  # noqa: E402

DIAG = 50_000


def hidden(net, x: np.ndarray) -> list[np.ndarray]:
    """Each hidden layer's outputs, and last the scores for the moves."""
    h = ((x - net.mean) / net.std).astype(np.float32)
    out = []
    for w, b in net.layers[:-1]:
        h = np.maximum(h @ w + b, 0.0)
        out.append(h)
    w, b = net.layers[-1]
    return [*out, h @ w + b]


def fly_without(net, off: np.ndarray, seeds, hold: int) -> int:
    """Courses landed with the units in `off` (a mask over all hidden units) held at zero."""
    sizes = [len(b) for _, b in net.layers[:-1]]
    keep = np.split((~off).astype(np.float32), np.cumsum(sizes)[:-1])
    env = se.SoloEnv(len(seeds), hold=hold, seed=7)
    x = env.start(seeds)
    f = env.fleet
    t = 0
    while (f.outcome == FLYING).any() and t < 1300:
        h = ((x - net.mean) / net.std).astype(np.float32)
        for (w, b), k in zip(net.layers[:-1], keep, strict=True):
            h = np.maximum(h @ w + b, 0.0) * k
        w, b = net.layers[-1]
        x = env.step(np.where(env.mask(), (h @ w + b)[:, : se.NM], -np.inf).argmax(1))[0]
        t += hold
    return int(sum(OUTCOMES[o] == "landed" for o in f.outcome))


def checks(net, A, who, freq, edges, n: int, hold: int) -> dict:
    """Is a pattern in the heat map the network's or the chart's, and does the network have
    more units than it uses? Three measurements that sort nothing."""
    on = A > 0
    out = {}
    # 1. does a unit that fires now fire at the next decision? (against how often it fires at
    #    all, which is what any order of the same decisions would give)
    first, second = [], []
    for i in range(n):
        idx = np.nonzero(who == i)[0]
        first.append(idx[:-1])
        second.append(idx[1:])
    first, second = np.concatenate(first), np.concatenate(second)
    out["persistence"] = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        now, nxt = on[first, a:b], on[second, a:b]
        stay = float((now & nxt).sum() / max(now.sum(), 1))
        out["persistence"].append({
            "fires_at_all": float(on[:, a:b].mean()),
            "fires_again_next_decision": stay,
            "mean_run_decisions": float(1 / max(1 - stay, 1e-9)),
        })  # fmt: skip
    # 2. how many directions the layer's outputs really vary in
    out["dimensions"] = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        var = np.linalg.svd(A[:, a:b] - A[:, a:b].mean(0), compute_uv=False) ** 2
        share = np.cumsum(var) / var.sum()
        out["dimensions"].append({
            "units": int(b - a),
            "for_90_percent": int(np.searchsorted(share, 0.90) + 1),
            "for_99_percent": int(np.searchsorted(share, 0.99) + 1),
            "participation": float(var.sum() ** 2 / (var**2).sum()),
        })  # fmt: skip
    # 3. fly with units switched off (held at zero, nothing retrained), 200 other courses
    seeds = list(range(DIAG + 1000, DIAG + 1200))
    rng = np.random.default_rng(0)
    none = np.zeros(len(freq), bool)
    out["switched_off"] = {"courses": len(seeds), "none": fly_without(net, none, seeds, hold)}
    for share in (0.1, 0.25, 0.5, 0.75):
        out["switched_off"][f"random {int(share * 100)}%"] = [
            fly_without(net, rng.random(len(freq)) < share, seeds, hold) for _ in range(3)
        ]
    rare, busy = freq < 0.10, freq >= 0.50
    out["switched_off"]["fire at under 10% of decisions"] = [
        int(rare.sum()), fly_without(net, rare, seeds, hold)]  # fmt: skip
    out["switched_off"]["fire at 50% or more"] = [
        int(busy.sum()), fly_without(net, busy, seeds, hold)]  # fmt: skip
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        layer = np.zeros(len(freq), bool)
        layer[a:b] = rng.random(b - a) < 0.5
        out["switched_off"][f"half of layer {k + 1} only"] = fly_without(net, layer, seeds, hold)
    return out


BASE = ("pad: metres ahead", "pad: metres up", "speed along the route", "climb", "tilt", "spin",
        "motor", "pad's width", "start: metres ahead", "start: metres up", "height",
        "clearance below", "throttle stick", "tilt stick", "pad in sight", "battery",
        "missile in the air", "direction")  # fmt: skip
SLOT = ("ahead", "above", "its speed along", "its climb", "present", "is a bird", "is a missile",
        "seconds to closest approach", "miss distance along", "miss distance up")  # fmt: skip
LINEAGE = {"the safe-move copy, before any practice": "runs/solo-sr.npz",
           "paid to hurry, a move every 0.05 s (b1)": "runs/b1/last.npz",
           "paid to land, a move every 0.05 s (c1)": "runs/c1/last.npz",
           "a move every 0.2 s, 20 minutes (k1)": "runs/k1/last.npz",
           "a move every 0.2 s, 80 minutes (k2)": "runs/k2/last.npz"}  # fmt: skip


def input_name(i: int) -> tuple[str, str]:
    """(group, name) of input i of the 341."""
    if i < 222:
        frame, j = divmod(i, 74)
        ago = ("", ", one update ago", ", two updates ago")[frame]
        if j < 18:
            return "the drone, the pad and the start", BASE[j] + ago
        if j < 58:
            k, q = divmod(j - 18, 10)
            return "birds and missiles", f"pursuer {k + 1}: {SLOT[q]}{ago}"
        return "the frogs now", f"frog {(j - 58) // 8 + 1}, number {(j - 58) % 8 + 1}{ago}"
    if i < 318:
        return "the frogs' last 3 s", f"frog history {i - 222}"
    if i < 334:
        return "when each frog strikes next", f"strike memory {i - 318}"
    return "its own last move", f"last move {i - 334}"


def more(net, X, A, ctx, calm, freq, edges, hold: int) -> dict:
    """What the first layer reads, where the second layer's sparseness came from, what the
    rarely firing units fire for, and one busy unit of layer 2 looked at closely."""
    on = A > 0
    out = {}
    # the first layer: each unit's incoming weight (squared) by the kind of input it sits on
    w = net.layers[0][0] ** 2  # (inputs, units), on inputs already scaled to unit spread
    names = [input_name(i)[0] for i in range(w.shape[0])]
    groups = list(dict.fromkeys(names))
    share = np.stack([w[[g == q for q in names]].sum(0) for g in groups]) / w.sum(0)
    lead = share.argmax(0)
    out["layer_1_reads"] = {
        g: {"inputs": names.count(g), "share_of_inputs": names.count(g) / len(names),
            "share_of_weight": float(share[k].mean()), "units_led_by_it": int((lead == k).sum())}
        for k, g in enumerate(groups)
    }  # fmt: skip
    # the same 10,000 moments shown to earlier networks of the line, and to random weights
    rng = np.random.default_rng(0)
    sizes = [X.shape[1], *np.diff(edges)]
    rand = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        w0 = rng.standard_normal((a, b)).astype(np.float32) * np.sqrt(2 / a)
        rand.append((w0, np.zeros(b, np.float32)))
    nets = {"random weights, untrained": type(net)([*rand, net.layers[-1]], net.mean, net.std)}
    nets.update({k: load(HERE / v) for k, v in LINEAGE.items() if (HERE / v).exists()})
    nets["the final pilot (k3a)"] = net
    out["lineage"] = {}
    for name, other in nets.items():
        f2 = (np.concatenate(hidden(other, X)[:-1], 1) > 0).mean(0)
        out["lineage"][name] = [
            {"firing": float(f2[a:b].mean()), "under_10_percent": int((f2[a:b] < 0.1).sum()),
             "under_1_percent": int((f2[a:b] < 0.01).sum()),
             "same_units_as_final": float(np.corrcoef(f2[a:b], freq[a:b])[0, 1])}
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]  # fmt: skip
    # what a unit fires for: how much likelier it is to fire in a situation than overall
    situ = {"a bird or missile about to pass (within 2 s and 2 m)": ctx[:, 3],
            "a bird or missile in sight": ctx[:, 0], "a frog within 10 m": ctx[:, 1],
            "the pad within 25 m": ctx[:, 2], "open air": calm,
            "the first 2 s after take-off": ctx[:, 4], "touching down": ctx[:, 5]}  # fmt: skip
    lift = np.stack([on[m].mean(0) / np.maximum(freq, 1e-9) for m in situ.values()])
    best, top = lift.argmax(0), lift.max(0)
    out["situations"] = {k: int(m.sum()) for k, m in situ.items()}
    out["fires_for"] = []
    for li, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        rare = np.zeros(len(freq), bool)
        rare[a:b] = freq[a:b] < 0.1
        row = {"layer": li + 1, "rare_units": int(rare.sum()), "by_situation": {}}
        for k, name in enumerate(situ):
            mine = rare & (best == k) & (top >= 2)
            if mine.any():
                row["by_situation"][name] = [int(mine.sum()), float(np.median(top[mine]))]
        row["no_situation_doubles_it"] = int((rare & (top < 2)).sum())
        out["fires_for"].append(row)
    # one busy unit of layer 2
    u = int(edges[1] + 306)
    z = A[:, u]
    r = np.array([np.corrcoef(z, X[:, i])[0, 1] if X[:, i].std() > 0 else 0.0
                  for i in range(X.shape[1])])  # fmt: skip
    seeds = list(range(DIAG + 1000, DIAG + 1200))
    off = np.zeros(len(freq), bool)
    off[u] = True
    busiest = np.zeros(len(freq), bool)
    busiest[edges[1] + np.argsort(-freq[edges[1] : edges[2]])[:10]] = True
    out["layer_2_unit_306"] = {
        "fires": float(freq[u]),
        "likelier_in": {k: float(lift[q, u]) for q, k in enumerate(situ)},
        "inputs_it_follows": [
            [input_name(int(i))[1], float(r[i])] for i in np.argsort(-np.abs(r))[:4]
        ],
        "landed_without_it": fly_without(net, off, seeds, hold),
        "landed_without_the_10_busiest_of_layer_2": fly_without(net, busiest, seeds, hold),
        "courses": len(seeds),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--flights", type=int, default=100)
    ap.add_argument("--hold", type=int, default=4)
    args = ap.parse_args()
    net = load(HERE / args.net)
    n = args.flights
    seeds = list(range(DIAG, DIAG + n))
    env = se.SoloEnv(n, hold=args.hold, seed=7)
    x = env.start(seeds)
    f = env.fleet
    acts, who, ctx, xs, t = [], [], [], [], 0
    while (f.outcome == FLYING).any() and t < 1300:
        mask = env.mask()
        *hs, scores = hidden(net, x)
        fl = np.nonzero(f.outcome == FLYING)[0]
        px, py, pvx, pvy, on = f.pursuers()
        threat = (on & (np.hypot(px - f.x[:, None], py - f.y[:, None]) < SIGHT)).any(1)
        frog = (f.frog_on & ~f.frog_past & (np.abs(f.frog_p[..., 0] - f.x[:, None]) < 10)).any(1)
        pad = np.abs(f.goal()[0] - f.x) < se.PAD_NEAR
        dx, dy = px - f.x[:, None], py - f.y[:, None]
        rvx, rvy = pvx - f.vx[:, None], pvy - f.vy[:, None]
        tc = -(dx * rvx + dy * rvy) / np.maximum(rvx**2 + rvy**2, 1e-6)
        miss = np.hypot(dx + rvx * np.maximum(tc, 0), dy + rvy * np.maximum(tc, 0))
        urgent = (on & (np.hypot(dx, dy) < SIGHT) & (tc > 0) & (tc < 2) & (miss < 2)).any(1)
        gx, gy = f.goal()
        takeoff = f.ticks * f.ph.dt < 2.0
        touch = (np.abs(gx - f.x) < 2.0) & (f.y - gy < 1.5)
        xs.append(x[fl])
        acts.append(np.concatenate(hs, 1)[fl])
        who.append(fl)
        ctx.append(np.stack([threat, frog, pad, urgent, takeoff, touch], 1)[fl])
        x = env.step(np.where(mask, scores[:, : se.NM], -np.inf).argmax(1))[0]
        t += args.hold
    A, who, ctx = np.concatenate(acts), np.concatenate(who), np.concatenate(ctx)
    X = np.concatenate(xs)
    sizes = [len(b) for _, b in net.layers[:-1]]
    edges = np.cumsum([0, *sizes])
    on = A > 0
    freq = on.mean(0)  # share of decisions each unit fires at
    per_flight = np.stack([on[who == i].any(0) for i in range(n)])  # (flights, units)
    counts = per_flight.sum(1)
    inter = per_flight.astype(np.int32) @ per_flight.T.astype(np.int32)
    union = counts[:, None] + counts[None] - inter
    jac = (inter / union)[np.triu_indices(n, 1)]
    # what each unit fires for: its mean output in a situation over its mean output overall
    calm = ~ctx[:, :3].any(1)
    situ = {"open air": calm, "bird or missile in sight": ctx[:, 0], "frog within 10 m": ctx[:, 1],
            "pad within 25 m": ctx[:, 2]}  # fmt: skip
    mean = A.mean(0)
    lift = {k: (A[m].mean(0) / np.maximum(mean, 1e-9)) for k, m in situ.items()}
    typical = int(np.argsort(counts)[n // 2])
    rows = who == typical
    flight = A[rows]
    top = np.percentile(A, 99.5, 0) + 1e-9  # each unit's own scale
    res = {
        "net": args.net,
        "flights": n,
        "decisions": int(len(A)),
        "outcomes": {
            o: int(sum(OUTCOMES[q] == o for q in f.outcome))
            for o in set(OUTCOMES[q] for q in f.outcome)
        },
        "layers": sizes,
        "at_one_decision": {
            "all": [
                float(on.sum(1).mean()),
                float(on.sum(1).std()),
                int(on.sum(1).min()),
                int(on.sum(1).max()),
            ],
            "by_layer": [
                float(on[:, a:b].sum(1).mean()) for a, b in zip(edges[:-1], edges[1:], strict=True)
            ],
        },
        "in_one_flight": {
            "mean": float(counts.mean()),
            "sd": float(counts.std()),
            "min": int(counts.min()),
            "max": int(counts.max()),
            "by_layer": [
                float(per_flight[:, a:b].sum(1).mean())
                for a, b in zip(edges[:-1], edges[1:], strict=True)
            ],
            "first_12": [int(c) for c in counts[:12]],
            "overlap_mean": float(jac.mean()),
            "overlap_min": float(jac.min()),
        },
        "ever": {
            "in_12_flights": int(per_flight[:12].any(0).sum()),
            "in_all_flights": int(per_flight.any(0).sum()),
            "in_every_flight": int(per_flight.all(0).sum()),
            "never": [
                int((freq[a:b] == 0).sum()) for a, b in zip(edges[:-1], edges[1:], strict=True)
            ],
            "always": [
                int((freq[a:b] == 1).sum()) for a, b in zip(edges[:-1], edges[1:], strict=True)
            ],
        },
        "how_often": {
            label: [
                int(((freq[a:b] > lo) & (freq[a:b] <= hi)).sum())
                for a, b in zip(edges[:-1], edges[1:], strict=True)
            ]
            for label, lo, hi in (
                ("never", -1, 0),
                ("under 1%", 0, 0.01),
                ("1-10%", 0.01, 0.1),
                ("10-50%", 0.1, 0.5),
                ("50-90%", 0.5, 0.9),
                ("90% up, not always", 0.9, 0.999999),
                ("always", 0.999999, 1),
            )
        },
        "situations": {
            k: {
                "decisions": int(m.sum()),
                "units_firing": float(on[m].sum(1).mean()),
                "units_twice_as_strong": int((lift[k] > 2).sum()),
            }
            for k, m in situ.items()
        },
        "freq": np.round(freq, 4).tolist(),
        "mean": np.round(mean, 4).tolist(),
        "lift": {k: np.round(np.minimum(v, 9.99), 2).tolist() for k, v in lift.items()},
        "typical": {
            "seed": seeds[typical],
            "outcome": OUTCOMES[f.outcome[typical]],
            "decisions": int(rows.sum()),
            "units_fired": int(counts[typical]),
            "context": ctx[rows][:, :3].astype(int).tolist(),
            # decisions x units, each unit on its own 0..255 scale (its 99.5th percentile)
            "heat": base64.b64encode(
                np.clip(flight / top * 255, 0, 255).astype(np.uint8).tobytes()
            ).decode(),
        },
    }
    res["checks"] = checks(net, A, who, freq, edges, n, args.hold)
    res["more"] = more(net, X, A, ctx, calm, freq, edges, args.hold)
    (HERE / "runs" / f"neurons-{args.name}.json").write_text(json.dumps(res))
    show = {k: v for k, v in res.items() if k not in ("freq", "mean", "lift", "typical")}
    print(json.dumps(show, indent=1))
    print(
        "typical flight:", {k: v for k, v in res["typical"].items() if k not in ("heat", "context")}
    )


if __name__ == "__main__":
    main()
