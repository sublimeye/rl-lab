"""Post 20's site data and the fixture that checks the browser port (site/src/lib/head-sim.js).

--parity: flights with no sensor noise, flown by the 8-bit copy of post 17's pilot that the site
  runs (site/public/data/018-versus/pilot.bin), with units switched off and things hidden: post
  17's courses and duels against post 18's attacker. site/test/head-parity.json.
--site: site/public/data/020-head/head.json: each unit's scale for drawing, the order the units
  are drawn in, the page's groups, and the numbers the post's charts show.

uv run experiments/020-head/export.py --parity --site
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "018-versus"))

import head  # noqa: E402
import solo_env as se  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import FLYING, OUTCOMES  # noqa: E402

SITE = HERE.parent.parent / "site"
FIXTURE = SITE / "test" / "head-parity.json"
DATA = SITE / "public" / "data" / "020-head"
SHOWN = np.arange(0, head.N_UNITS, 37)  # hidden outputs the fixture keeps (all would be 7 MB)

# post 18's exporter (its file has this one's name): the site's 8-bit numbers come from it
_spec = importlib.util.spec_from_file_location(
    "versus_export", HERE.parent / "018-versus" / "export.py"
)
_versus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_versus)
rounded = _versus.rounded


def _flight(pilot, seed: int, duel: bool, keep, hidden) -> dict:
    """One flight update by update with no sensor noise: the state after each, and every 2 s
    what it read (as is and hidden), its scores and some hidden outputs."""
    feat = replace(se.FEAT, noise=0.0)
    if duel:
        env = ve.VersusEnv(1, rounded_attacker(), 1.0, feat, seed=7, hold=1)
        env.fleet.budget = ve.SHOTS
    else:
        env = se.SoloEnv(1, feat, hold=1, physics=se.PH45, seed=7)
    x = env.start([seed])
    f = env.fleet
    states, looks = [], []
    move, u = se.expert.DEFAULT, 0
    while (f.outcome == FLYING).any() and u < 1300:
        if u % head.HOLD == 0:
            xi = head.hide(x, hidden) if hidden else x
            scores, hs = head.forward(pilot, xi, keep)
            move = int(head.top(scores, env.mask())[0])
            if u % 40 == 0:
                looks.append({"u": u, "x": x[0].tolist(), "hidden": xi[0].tolist(),
                              "scores": scores[0].tolist(),
                              "h": hs[0, SHOWN].tolist()})  # fmt: skip
        x = env.step(np.array([move]))[0]
        states.append([float(v[0]) for v in (f.x, f.y, f.vx, f.vy, f.th, f.motor)]
                      + [move if u % head.HOLD == 0 else -1])  # fmt: skip
        u += 1
    return {"seed": seed, "duel": duel, "outcome": OUTCOMES[f.outcome[0]], "states": states,
            "looks": looks}  # fmt: skip


_ATK = None


def rounded_attacker():
    global _ATK
    if _ATK is None:
        _ATK = ve.NetBrain(rounded(load(HERE.parent / "018-versus" / "nets" / "attacker.npz"))[0])
    return _ATK


def parity() -> None:
    pilot = rounded(head.pilot())[0]
    rng = np.random.default_rng(3)
    off = np.ones(head.N_UNITS, np.float32)
    off[rng.choice(head.N_UNITS, 128, replace=False)] = 0
    cases = [(80_500, False, None, ()), (80_501, False, off, ()),
             (80_502, False, None, ("frogs",)), (80_503, False, off, ("birds",)),
             (80_504, True, None, ()), (80_505, True, None, ("missiles",)),
             (80_506, True, off, ("birds", "missiles"))]  # fmt: skip
    flights = []
    for seed, duel, keep, hidden in cases:
        fl = _flight(pilot, seed, duel, keep, set(hidden))
        fl["off"] = [] if keep is None else np.nonzero(keep == 0)[0].tolist()
        fl["hide"] = list(hidden)
        flights.append(fl)
        print(seed, "duel" if duel else "course", hidden, len(fl["off"]), fl["outcome"])
    FIXTURE.write_text(json.dumps({"shown": SHOWN.tolist(), "flights": flights}))
    print(Counter(f["outcome"] for f in flights), f"{FIXTURE.stat().st_size / 1e3:.0f} kB")


# what each unit fires most for, in the page's words (analyse.SITUATIONS order)
FOR = ("fires most when a bird is about to pass", "fires most when a missile is about to pass",
       "fires most near a frog", "fires most while touching down",
       "fires most at take-off")  # fmt: skip
QUIET = "fires about as much anywhere"
STRONG = 0.3  # a standardised difference below this counts as no preference


def units(look, analysis) -> dict:
    """Each unit's drawing scale (its 99.5th percentile on the look flights), a few words on what
    it fires for, and the order it is drawn in: grouped by that, strongest first."""
    import analyse

    h = look["h"].astype(np.float32)
    scale = np.maximum(np.percentile(h, 99.5, 0), 1e-3)
    sel = np.stack([np.array(analysis["selectivity"][s]) for s in analyse.SITUATIONS])
    best, top = sel.argmax(0), sel.max(0)
    pref = np.where(top >= STRONG, best, len(FOR))
    label = [FOR[k] if k < len(FOR) else QUIET for k in pref]
    order = []
    for k in range(3):
        u = np.arange(head.EDGES[k], head.EDGES[k + 1])
        order.append(u[np.lexsort((-top[u], pref[u]))].tolist())
    return {"scale": np.round(scale, 4).tolist(), "label": label, "order": order,
            "preferring": {(FOR[k] if k < len(FOR) else QUIET): int((pref == k).sum())
                           for k in range(len(FOR) + 1)}}  # fmt: skip


BINS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40))


def hit_chart(r: dict) -> dict:
    """WalkChart's shape: by the missile's distance (bin middles), the share of 1 s copies hit,
    seeing it and with it hidden."""
    m = r["missiles"]
    d = np.array(m["distance"], float)
    hit, hid = np.array(m["hit"]), np.array(m["hit_hidden"])
    x, see, blind = [], [], []
    for lo, hi in BINS:
        k = (d >= lo) & (d < hi)
        if k.sum() >= 20:
            x.append((lo + hi) / 2)
            see.append(round(float(hit[k].mean()), 4))
            blind.append(round(float(hid[k].mean()), 4))
    return {"x": x, "series": {"seeing": [see], "hidden": [blind]}}


def site(groups: list) -> None:
    look = dict(np.load(head.HERE / "runs" / "look.npz"))
    analysis = json.loads((head.HERE / "runs" / "analysis.json").read_text())
    out = units(look, analysis)
    out["groups"] = groups
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "head.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out["charts"] = old.get("charts", {})
    final = head.HERE / "runs" / "final.json"
    if final.exists():
        r = json.loads(final.read_text())["react"]
        out["charts"] = {"attacker": hit_chart(r["duels, post 17's pilot"]),
                         "courses": hit_chart(r["look"]),
                         "hardened": hit_chart(r["duels, the hardened pilot"])}  # fmt: skip
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB; {out['preferring']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--site", action="store_true")
    args = ap.parse_args()
    if args.parity:
        parity()
    if args.site:
        g = json.loads((head.HERE / "runs" / "groups.json").read_text())
        names = {"fires for: missile": "Missile units", "fires for: bird": "Bird units",
                 "fires for: frog": "Frog units",
                 "fires for: landing": "Landing units"}  # fmt: skip
        site([{"label": v, "units": g[k]} for k, v in names.items()])


if __name__ == "__main__":
    main()
