"""What the look flights say, with nothing flown (post 20): runs/look.npz in, runs/analysis.json
and runs/groups.json out.

- what fires: units on at one decision, in one flight, ever;
- what each unit fires for: how much stronger it is in a situation than outside it, in its own
  spread (a standardised difference);
- what each unit is used for: at decisions in a situation, how often switching it off alone
  changes the top move;
- what it reacts to: at each decision, does hiding the birds, the missiles or the frogs change
  its move, and how long before the closest approach does that start.
The groups (64 units each, by firing and by use) are chosen here, on look flights only.

uv run experiments/020-head/analyse.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import head  # noqa: E402
from look import LOOK, RUNS  # noqa: E402

GROUP = 64
SITUATIONS = ("a bird about to pass", "a missile about to pass", "a frog within 10 m",
              "touching down", "the first 2 s")  # fmt: skip
SHORT = {"a bird about to pass": "bird", "a missile about to pass": "missile",
         "a frog within 10 m": "frog", "touching down": "landing",
         "the first 2 s": "take-off"}  # fmt: skip


def load() -> dict:
    z = np.load(RUNS / "look.npz")
    return {k: z[k] for k in z.files}


def fires(L: dict) -> dict:
    on = L["h"] > 0
    who = L["who"]
    flights = np.unique(who)
    per = np.stack([on[who == i].any(0) for i in flights])
    e = head.EDGES
    k = on.sum(1)
    return {
        "decisions": int(len(on)),
        "flights": int(len(flights)),
        "landed": int((L["outcome"] == "landed").sum()),
        "at_one_decision": [float(k.mean()), int(np.percentile(k, 5)), int(np.percentile(k, 95))],
        "by_layer": [float(on[:, e[i] : e[i + 1]].sum(1).mean()) for i in range(3)],
        "in_one_flight": [float(per.sum(1).mean()), int(per.sum(1).min()), int(per.sum(1).max())],
        "ever": int(per.any(0).sum()),
        "share_of_decisions": np.round(on.mean(0), 4).tolist(),
    }


def selectivity(L: dict) -> dict:
    """(situations, 1280): (mean in it - mean outside) / the unit's spread."""
    h = L["h"].astype(np.float32)
    sd = h.std(0) + 1e-6
    out = {}
    for s in SITUATIONS:
        m = L[s]
        out[s] = (h[m].mean(0) - h[~m].mean(0)) / sd
    return out


def use(L: dict, net, per: int = 2000, seed: int = 0) -> dict:
    """(situations, 1280): share of decisions in a situation whose top move changes with the unit
    switched off. Also, for a baseline, decisions in open air (none of the situations)."""
    rng = np.random.default_rng(seed)
    pick = {}
    calm = ~np.any([L[s] for s in SITUATIONS], 0) & ~L["a bird or missile in sight"]
    for s, m in [*((s, L[s]) for s in SITUATIONS), ("open air", calm)]:
        idx = np.nonzero(m)[0]
        pick[s] = rng.choice(idx, min(per, len(idx)), replace=False)
    rows = np.concatenate(list(pick.values()))
    x, mask = L["x"][rows], L["mask"][rows]
    scores, _ = head.forward(net, x)
    m0 = head.top(scores, mask)
    changed = head.moves_without_each(net, x, mask) != m0[:, None]
    out, at = {}, 0
    for s, idx in pick.items():
        out[s] = changed[at : at + len(idx)].mean(0)
        at += len(idx)
    out["_n"] = {s: len(v) for s, v in pick.items()}
    return out


def reacts(L: dict, net) -> dict:
    """Does hiding a thing change the move? By thing, at decisions where it is in the inputs, and
    for birds and missiles by the seconds to the closest approach its sensor predicts (if
    neither turned) and the miss predicted then."""
    x, mask = L["x"], L["mask"]
    m0 = head.top(head.forward(net, x)[0], mask)
    seen = head.sees(x)
    out = {}
    slots = x[:, head.P0 : head.P0 + 40].reshape(len(x), 4, head.SLOT)
    for thing in head.THINGS:
        rows = np.nonzero(seen[thing])[0]
        m1 = head.top(head.forward(net, head.hide(x[rows], {thing}))[0], mask[rows])
        ch = m1 != m0[rows]
        res = {"decisions": int(len(rows)), "changed": float(ch.mean())}
        if thing != "frogs":
            col = 5 if thing == "birds" else 6
            on = (slots[rows, :, 4] > 0.5) & (slots[rows, :, col] > 0.5)
            first = on.argmax(1)  # the most urgent of that kind
            sl = slots[rows, first]
            tc = sl[:, 7] * 3
            miss = np.hypot(sl[:, 8], sl[:, 9]) * 5
            closing = tc > 0.05
            bins = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
            res["by_seconds"] = []
            for lo, hi in zip(bins[:-1], bins[1:], strict=True):
                for name, near in (("within 2 m", miss < 2), ("2 m or more", miss >= 2)):
                    m = closing & (tc >= lo) & (tc < hi) & near
                    share = float(ch[m].mean()) if m.any() else None
                    row = {"from": lo, "to": hi, "miss": name, "decisions": int(m.sum())}
                    res["by_seconds"].append({**row, "changed": share})
        out[thing] = res
    return out


def carries(L: dict, net, per: int = 4000, seed: int = 0) -> dict:
    """(things, 1280): how much each unit's output changes when only that thing is hidden, at
    decisions where it is in the inputs, in the unit's own spread."""
    rng = np.random.default_rng(seed)
    x = L["x"]
    sd = L["h"].astype(np.float32).std(0) + 1e-6
    seen = head.sees(x)
    out = {}
    for thing in head.THINGS:
        rows = rng.choice(np.nonzero(seen[thing])[0], per, replace=False)
        _, h0 = head.forward(net, x[rows])
        _, h1 = head.forward(net, head.hide(x[rows], {thing}))
        out[thing] = np.abs(h0 - h1).mean(0) / sd
    return out


CARRY = {"bird": "birds", "missile": "missiles", "frog": "frogs"}


def attacker_group(net, sd: np.ndarray, n: int = 200) -> list:
    """The 64 units that change most when the missile is hidden, in duels against post 18's
    attacker (look courses, 80000 up) with the missile 8 to 20 m away: where the pilot moves
    toward it (react.py)."""
    _, _, L = head.fly(net, range(LOOK, LOOK + n), "duel", record=True)
    x = L["x"]
    slots = x[:, head.P0 : head.P0 + 40].reshape(len(x), 4, head.SLOT)
    on = (slots[..., 4] > 0.5) & (slots[..., 6] > 0.5)
    sl = slots[np.arange(len(x)), on.argmax(1)]
    dist = np.hypot(sl[:, 0], sl[:, 1]) * 10
    rows = np.nonzero(on.any(1) & (dist > 8) & (dist < 20))[0]
    _, h0 = head.forward(net, x[rows])
    _, h1 = head.forward(net, head.hide(x[rows], {"missiles"}))
    return np.argsort(-np.abs(h0 - h1).mean(0) / sd)[:GROUP].tolist()


def groups(sel: dict, used: dict, car: dict) -> dict:
    """64 units per situation: those that fire most for it, those whose switching off changes
    the most moves in it (ties to the stronger firing), and those that change most when only
    that thing is hidden."""
    out = {}
    for s in SITUATIONS:
        name = SHORT[s]
        out[f"fires for: {name}"] = np.argsort(-sel[s], kind="stable")[:GROUP].tolist()
        out[f"changes moves: {name}"] = np.lexsort((-sel[s], -used[s]))[:GROUP].tolist()
        if name in CARRY:
            out[f"carries: {name}"] = np.argsort(-car[CARRY[name]], kind="stable")[:GROUP].tolist()
    return out


def main() -> None:
    L = load()
    net = head.pilot()
    res = {"fires": fires(L)}
    f = res["fires"]
    print(f"{f['decisions']} decisions, {f['flights']} flights ({f['landed']} landed); on at "
          f"one decision {f['at_one_decision']}, by layer {np.round(f['by_layer'])}; in one "
          f"flight {f['in_one_flight']}; ever {f['ever']}")  # fmt: skip
    sel = selectivity(L)
    used = use(L, net)
    res["use_n"] = used.pop("_n")
    res["selectivity"] = {s: np.round(v, 3).tolist() for s, v in sel.items()}
    res["use"] = {s: np.round(v, 4).tolist() for s, v in used.items()}
    for s in SITUATIONS:
        u = used[s]
        print(f"{s:28s} strongest firing d={sel[s].max():.2f}; units that change >1% of moves: "
              f"{(u > 0.01).sum():4d}, >5%: {(u > 0.05).sum():3d}; top unit {u.argmax()} "
              f"({u.max():.3f}); open air top {used['open air'].max():.3f}")  # fmt: skip
    res["reacts"] = reacts(L, net)
    for thing, r in res["reacts"].items():
        print(f"hide {thing}: changes {r['changed']:.3f} of {r['decisions']} decisions")
        for b in r.get("by_seconds", []):
            if b["decisions"] >= 30:
                print(f"   {b['from']:.1f}-{b['to']:.1f} s, miss {b['miss']:12s} "
                      f"{b['changed']:.3f} ({b['decisions']})")  # fmt: skip
    car = carries(L, net)
    res["carries"] = {t: np.round(v, 3).tolist() for t, v in car.items()}
    g = groups(sel, used, car)
    g["carries: attacker's missile"] = attacker_group(net, L["h"].astype(np.float32).std(0) + 1e-6)
    for a in g:
        for b in g:
            if a < b and len(set(g[a]) & set(g[b])) > 8:
                print(f"overlap {a} / {b}: {len(set(g[a]) & set(g[b]))}")
    (RUNS / "groups.json").write_text(json.dumps(g))
    (RUNS / "analysis.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
