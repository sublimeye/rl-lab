"""Post 20's final measurements, flown once on courses used for nothing else (90000 up), and
the numbers the post quotes.

--measure: 1,000 duels (90000 up) against post 18's attacker by post 17's pilot and the hardened
  pilot, seeing everything and with the missiles hidden all flight; the 1 s copies (react.py) on
  200 courses and 200 duels; the groups chosen on dev courses, on every kind (groups.py).
  runs/final.json and runs/groups-final.json.
--check8: the site's 8-bit copy beside the original on 1,000 dev courses and 1,000 dev duels,
  intact, with each of the page's groups off, and with the missiles hidden. runs/check8.json.
--aim: where post 18's attacker's missile is, and where it is set to pass, by distance, in 200
  duels on the look courses (80000 up) and the final ones, for both pilots. runs/aim.json.
(no argument): prints the post's numbers from the runs/ files.

uv run experiments/020-head/publish.py --measure --groups "carries: missile" ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import groups as gr  # noqa: E402
import head  # noqa: E402
import react  # noqa: E402
from look import FINAL, RUNS  # noqa: E402
from solo_net import load  # noqa: E402

PILOTS = {"post 17's pilot": head.PILOT, "the hardened pilot": react.VERSUS / "hardened.npz"}


def _duels(job):
    path, seeds, hidden = job
    out, _, _ = head.fly(load(path), seeds, "duel", hidden=hidden)
    return out


def blind(pool, n: int = 1000) -> dict:
    """Duels seeing everything, and with the missiles hidden all flight."""
    res = {}
    for name, path in PILOTS.items():
        for hidden in ((), ("missiles",)):
            jobs = [(path, list(range(FINAL + i, FINAL + i + 100)), hidden)
                    for i in range(0, n, 100)]  # fmt: skip
            out = sum(pool.pool.map(_duels, jobs), [])
            key = f"{name}, {'missiles hidden' if hidden else 'seeing'}"
            res[key] = {o: out.count(o) for o in sorted(set(out))}
            print(f"{key}: {res[key]}", flush=True)
    return res


def measure(names: list) -> None:
    out = {"courses": FINAL}
    with head.Pool() as pool:
        out["duels"] = blind(pool)
    net = head.pilot()
    seeds = range(FINAL, FINAL + 200)
    out["react"] = {"look": react.flights(net, seeds, head.THINGS)}
    brain = head.attacker()
    for name, path in PILOTS.items():
        r = react.flights(load(path), seeds, ("birds", "missiles"), brain)
        out["react"][f"duels, {name}"] = r
    for k, r in out["react"].items():
        react.show(k, r, ("missiles",))
    (RUNS / "final.json").write_text(json.dumps(out))
    if names:
        groups = json.loads((RUNS / "groups.json").read_text())
        res = gr.fly({k: groups[k] for k in names}, FINAL, 1000, draws=3)
        (RUNS / "groups-final.json").write_text(json.dumps(res))


def _check(job):
    eight, seeds, kind, off, hidden = job
    net = head.pilot()
    if eight:
        import export

        net = export.rounded(net)[0]
    keep = None
    if off:
        keep = np.ones(head.N_UNITS, np.float32)
        keep[off] = 0
    out, _, _ = head.fly(net, seeds, kind, keep=keep, hidden=hidden)
    return out.count("landed")


def check8() -> None:
    from look import DEV

    page = json.loads((head.HERE.parent.parent / "site/public/data/020-head/head.json").read_text())
    cases = [("intact", [], ())] + [(g["label"], g["units"], ()) for g in page["groups"]]
    cases.append(("missiles hidden", [], ("missiles",)))
    res = {}
    with head.Pool() as pool:
        for kind in ("gauntlet", "duel"):
            for name, off, hidden in cases:
                row = []
                for eight in (False, True):
                    jobs = [(eight, list(range(DEV + i, DEV + i + 100)), kind, off, hidden)
                            for i in range(0, 1000, 100)]  # fmt: skip
                    row.append(sum(pool.pool.map(_check, jobs)))
                res[f"{kind}: {name}"] = row
                print(f"{kind:8s} {name:20s} 32-bit {row[0]:4d}  8-bit {row[1]:4d}", flush=True)
    (RUNS / "check8.json").write_text(json.dumps(res))


BINS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40))


def _react_table(name: str, r: dict, thing: str) -> None:
    m = {k: np.array(v, float) for k, v in r[thing].items()}
    print(
        f"  {name}, {thing} (landed {r['landed']} of {r['flights']}): by distance, share of seconds"
    )
    print("     metres   decisions  moved 1 m+  hit seeing  hit hidden  lower 0.5 m+  it's above")
    for lo, hi in BINS:
        k = (m["distance"] >= lo) & (m["distance"] < hi)
        if k.sum() < 20:
            continue
        print(f"     {lo:2d}-{hi:2d}   {k.sum():9d}  {(m['apart'][k] >= 1).mean():10.2f}  "
              f"{m['hit'][k].mean():10.2f}  {m['hit_hidden'][k].mean():10.2f}  "
              f"{(m['higher'][k] < -0.5).mean():12.2f}  "
              f"{np.median(m['above'][k]):+8.1f} m")  # fmt: skip


def report() -> None:
    """The post's numbers, from the runs/ files."""

    def get(name):
        path = RUNS / name
        return json.loads(path.read_text()) if path.exists() else None

    floor = get("floor.json")
    if floor:
        print("NOISE FLOOR (dev, 1,000 courses, 10 draws of sensor noise)")
        for kind, v in floor["landed"].items():
            if isinstance(v, list):
                print(f"  {kind:15s} {min(v)} to {max(v)}, mean {np.mean(v):.1f}")
    units = get("units.json")
    if units and "units" in units:
        u = units["units"]
        cost = np.array(u["lost"]) - np.array(u["gained"])
        print("\nEACH UNIT ALONE (dev, 1,000 courses)")
        print(f"  intact {min(u['reference'])} to {max(u['reference'])}; with one unit off "
              f"{min(u['landed'])} to {max(u['landed'])}")  # fmt: skip
        print(f"  cost: mean {cost.mean():.2f}, spread {cost.std():.2f}, worst {cost.max()}, "
              f"costing 10+: {(cost >= 10).sum()}, gaining 10+: {(cost <= -10).sum()}")  # fmt: skip
        for k in range(3):
            c = cost[head.EDGES[k] : head.EDGES[k + 1]]
            print(f"  layer {k + 1}: mean cost {c.mean():.2f}")
    if units and "random" in units:
        r = units["random"]
        print("\nAT RANDOM (dev, 1,000 courses)")
        for n, la in zip(r["names"], r["landed"], strict=True):
            print(f"  {n:28s} {la}")
    if units and "bisect" in units:
        b = units["bisect"]
        print(f"\nHALVING {b['draw']} (landed {b['steps'][0]['landed']})")
        for st in b["steps"][1:]:
            print(
                f"  {len(st['halves'][0]) + len(st['halves'][1])} units: halves cost {st['cost']}"
            )
        print(f"  left: {b['left']}")
    check = get("check8.json")
    if check:
        print("\nTHE PAGE'S 8-BIT COPY (dev, 1,000 courses): 32-bit, 8-bit")
        for k, v in check.items():
            print(f"  {k:32s} {v[0]:4d} {v[1]:4d}")
    final = get("final.json")
    if final:
        print("\nFINAL DUELS (90000 up, 1,000), against post 18's attacker")
        for k, v in final["duels"].items():
            print(f"  {k:40s} {v}")
        print("\nFINAL: WHAT IT REACTS TO (1 s copies, 200 courses / duels, 90000 up)")
        for name, r in final["react"].items():
            for thing in ("birds", "missiles"):
                if thing in r and r[thing]["distance"]:
                    _react_table(name, r, thing)
    a = get("aim.json")
    if a:
        print(
            "\nWHERE THE ATTACKER'S MISSILE IS, AND IS SET TO PASS (200 duels; + above the drone)"
        )
        for k, v in a.items():
            print(f"  {k} (landed {v['landed']})")
            for r in v["rows"]:
                span = f"{r['from']:2d}-{r['to']:2d} m"
                print(f"     {span}: now {r['above_now']:+.1f} m, set to pass "
                      f"{r['pass_above']:+.2f} m, below in "
                      f"{r['pass_below_share']:.2f}")  # fmt: skip
    for name in ("groups-dev.json", "groups-final.json"):
        g = get(name)
        if not g:
            continue
        print(f"\nGROUPS ({name}, {g['courses'][1]} courses of each kind from {g['courses'][0]})")
        kinds = list(g["kinds"])
        print("  " + " " * 30 + "".join(f"{k[:9]:>10s}" for k in kinds))
        intact = [np.mean(g["kinds"][k]["reference"]) for k in kinds]
        print(f"  {'intact':30s}" + "".join(f"{v:10.0f}" for v in intact))
        for i, n in enumerate(g["names"]):
            label = n if not n.startswith("random") else "   " + n.split(", ")[-1]
            print(
                f"  {label[:30]:30s}" + "".join(f"{g['kinds'][k]['landed'][i]:10d}" for k in kinds)
            )


def aim() -> None:
    from look import LOOK

    res = {}
    for first in (LOOK, FINAL):
        for name, path in PILOTS.items():
            out, _, L = head.fly(load(path), range(first, first + 200), "duel", record=True)
            x = L["x"]
            slots = x[:, head.P0 : head.P0 + 40].reshape(len(x), 4, head.SLOT)
            on = (slots[..., 4] > 0.5) & (slots[..., 6] > 0.5)
            sl = slots[np.arange(len(x)), on.argmax(1)]
            d = np.hypot(sl[:, 0], sl[:, 1]) * 10
            rows = []
            for lo, hi in BINS[1:6]:
                k = on.any(1) & (d >= lo) & (d < hi)
                rows.append({"from": lo, "to": hi, "decisions": int(k.sum()),
                             "above_now": float(np.median(sl[k, 1] * 10)),
                             "pass_above": float(np.median(sl[k, 9] * 5)),
                             "pass_below_share": float((sl[k, 9] < 0).mean())})  # fmt: skip
            res[f"{first}, {name}"] = {"landed": out.count("landed"), "rows": rows}
    (RUNS / "aim.json").write_text(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--check8", action="store_true")
    ap.add_argument("--aim", action="store_true")
    args = ap.parse_args()
    if args.check8:
        check8()
    if args.measure:
        measure(args.groups)
    if args.aim:
        aim()
    if not (args.check8 or args.measure or args.aim):
        report()


if __name__ == "__main__":
    main()
