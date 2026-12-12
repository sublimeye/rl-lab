"""Every number and chart of post 19, measured once the runs are done.

uv run experiments/019-walk/publish.py --measure      flies everything, writes runs/post.json
uv run experiments/019-walk/publish.py --checks       adds the rhythm, and the plain networks on
                                                      other bodies, told it's the plain one
uv run experiments/019-walk/publish.py                site data from runs/post.json, and a summary
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import gait  # noqa: E402
import walk_env as we  # noqa: E402

import evaluate as ev  # noqa: E402

PLAIN = ["p1", "p2", "p3"]
MANY = ["m1", "m2", "m3"]
FAST = np.round(np.arange(0.5, 3.01, 0.125), 3)
LONG = (0.6, 0.7, 0.8, 0.9, 1.0)
SEED = 900_000  # starts used for nothing else


def by_speed(run: str, body: we.Body = we.PLAIN, asks=FAST, n: int = 40) -> dict:
    """One build at many speeds: medians over those that stay up, and the commonest gait."""
    r = ev.across(gait.netbrain(ev.net(run)), [body], asks, n, SEED)
    out = {"asks": [float(a) for a in asks], "manages": r["manages"][0].mean(1).tolist(),
           "up": r["ok"][0].mean(1).tolist()}  # fmt: skip
    for k in ("air", "speed", "effort", "beat"):
        out[k] = [float(np.median(v[o])) if o.any() else None
                  for v, o in zip(r[k][0], r["ok"][0], strict=True)]  # fmt: skip
    out["gait"] = []
    for i in range(len(asks)):
        o = r["ok"][0, i]
        if body.legs == 2:
            names = gait.names2({k: r[k][0, i][o] for k in ("air", "again", "phase")})
        elif body.legs == 4:
            names = [gait.name4(a, p) for a, p in
                     zip(r["air"][0, i][o], r["phase"][0, i][o], strict=True)]  # fmt: skip
        else:
            names = ["walk" if a < 0.03 else "run" for a in r["air"][0, i][o]]
        out["gait"].append({w: names.count(w) / len(names) for w in sorted(set(names))})
    with np.errstate(all="ignore"):
        out["duty"] = np.nanmedian(r["duty"][0], 1).round(3).tolist()
        out["apart"] = {}
        for i, j in itertools.combinations(range(body.legs), 2):
            gap = np.nanmedian(gait.apart(r["phase"][0], i, j), 1)
            out["apart"][f"{i}{j}"] = gap.round(3).tolist()
    return out


def builds(run: str, legs: int, name: str, told: bool = True) -> list[float]:
    r = ev.across(gait.netbrain(ev.net(run), told), ev.sliders(legs)[name], n=40, seed=SEED)
    return r["manages"].mean((1, 2)).tolist()


def fresh(run: str, n: int = 2000) -> dict:
    """Builds drawn at random inside the practised range, by number of legs, any speed."""
    r, out = np.random.default_rng(SEED), {}
    for legs in (2, 3, 4):
        bodies = [we.Body(legs, r.uniform(0.6, 1.0), r.uniform(1, 5),
                          r.uniform(0.75, 1) if r.random() < 0.35 else 1.0)
                  for _ in range(n)]  # fmt: skip
        w = gait.walk(gait.netbrain(ev.net(run)), bodies, r.uniform(0.5, 3, n), SEED)
        out[str(legs)] = {"manages": float(ev.manages(w).mean()), "up": float(w["ok"].mean())}
    return out


def shoved(run: str, push: float) -> float:
    """Share still up 6 s after a shove that changes the whole creature's speed by `push`."""
    asks = np.repeat(ev.ASKS, 100)
    w = gait.walk(gait.netbrain(ev.net(run)), [we.PLAIN] * len(asks), asks, SEED, shove=push)
    return float(w["ok"].mean())


def job(a):
    kind, key, fn = a
    return kind, key, fn()


def measure() -> None:
    jobs = []
    for run in [*PLAIN, *MANY, "free", "distance"]:
        jobs.append(("speed", run, partial(by_speed, run)))
    for run in MANY:
        for leg in LONG:
            jobs.append(("long", f"{run}/{leg}", partial(by_speed, run, we.Body(leg=leg))))
        for legs in (3, 4):
            jobs.append(("legs", f"{run}/{legs}", partial(by_speed, run, we.Body(legs))))
        for short in (0.9, 0.8, 0.75):
            jobs.append(("short", f"{run}/{short}", partial(by_speed, run, we.Body(short=short),
                                                           ev.ASKS)))  # fmt: skip
        jobs.append(("fresh", run, partial(fresh, run)))
    for run in [*PLAIN, *MANY]:
        for legs in (2, 3, 4):
            for name in ("leg", "head", "short"):
                jobs.append(("builds", f"{run}/{legs}/{name}", partial(builds, run, legs, name)))
        for push in (-1.0, -0.5, 0.5, 1.0, 1.5, 2.0):
            jobs.append(("shove", f"{run}/{push}", partial(shoved, run, push)))
    out: dict = {}
    with get_context("spawn").Pool(8) as pool:
        for i, (kind, key, v) in enumerate(pool.imap_unordered(job, jobs)):
            out.setdefault(kind, {})[key] = v
            print(i + 1, "of", len(jobs), kind, key, flush=True)
    (HERE / "runs" / "post.json").write_text(json.dumps(out))
    checks()


def checks() -> None:
    """The plain networks' inputs about the body never changed in practice, so a new value may upset
    them by itself. Here they are told it's the plain body, whatever it is."""
    out = json.loads((HERE / "runs" / "post.json").read_text())
    jobs = [("untold", f"{run}/2/{name}", partial(builds, run, 2, name, False))
            for run in PLAIN for name in ("leg", "head", "short")]  # fmt: skip
    out["untold"] = {}
    with get_context("spawn").Pool(8) as pool:
        for _, key, v in pool.imap_unordered(job, jobs):
            out["untold"][key] = v
            print(key, " ".join(f"{x:.2f}" for x in v), flush=True)
    out["rhythm"] = ev.baseline()
    (HERE / "runs" / "post.json").write_text(json.dumps(out))


def takeoff(r: dict) -> float:
    """The speed it really goes when it starts leaving the ground for over 5% of the time."""
    air = np.array([np.nan if a is None else a for a in r["air"]])
    return ev.switch(air, np.array([np.nan if v is None else v for v in r["speed"]]))


def site(d: dict) -> None:
    charts = {
        "legs": {"x": list(ev.LEGS), "series": {}},
        "head": {"x": list(ev.HEADS), "series": {}},
        "short": {"x": [1 - v for v in ev.SHORTS], "series": {}},
        "air": {"x": d["speed"]["p1"]["asks"], "series": {}},
        "price": {"x": d["speed"]["p1"]["asks"], "series": {}},
    }
    for key, name in (("legs", "leg"), ("head", "head"), ("short", "short")):
        for kind, runs in (("plain", PLAIN), ("many", MANY)):
            charts[key]["series"][kind] = [d["builds"][f"{r}/2/{name}"] for r in runs]
    for leg in (0.6, 0.8, 1.0):
        charts["air"]["series"][str(leg)] = [d["long"][f"{r}/{leg}"]["air"] for r in MANY]
    charts["price"]["series"] = {"free": [d["speed"]["free"]["air"]],
                                 "priced": [d["speed"][r]["air"] for r in PLAIN]}  # fmt: skip
    f = HERE.parents[1] / "site" / "public" / "data" / "019-walk" / "eval.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"charts": charts}, separators=(",", ":")))
    print(f.stat().st_size, "bytes")


def summary(d: dict) -> None:
    def row(r: dict, asks=ev.ASKS) -> str:
        i = [r["asks"].index(a) for a in asks]
        top = [max(r["gait"][k], key=r["gait"][k].get) if r.get("gait") and r["gait"][k] else "-"
               for k in i]  # fmt: skip
        return "  ".join(f"{a:.1f}: {r['speed'][k]:.2f} e{r['effort'][k]:.2f} a{r['air'][k]:.2f} "
                         f"{t} {r['manages'][k]:.0%}" for a, k, t in zip(asks, i, top, strict=True)
                         if r["speed"][k] is not None)  # fmt: skip

    print("== the plain body, by speed asked: speed, effort, share in the air, gait, managed")
    for k, r in sorted(d["speed"].items()):
        print(f"{k:9s} {np.mean(r['manages']):.3f}  {row(r)}")
    print("rhythm   ", {k: {a: round(b, 3) for a, b in v.items()} for k, v in d["rhythm"].items()})
    print("== where it takes off, by leg length (m/s, and v2/gL)")
    for run in MANY:
        t = {leg: takeoff(d["long"][f"{run}/{leg}"]) for leg in LONG}
        print(run, {k: (round(v, 2), round(float(we.froude(v, k)), 2)) for k, v in t.items()})
    for run in PLAIN:
        t = takeoff(d["speed"][run])
        print(run, round(t, 2), round(float(we.froude(t, 0.8)), 2))
    print("== builds (share managed over six speeds)")
    for k, v in sorted(d["builds"].items()):
        print(f"{k:16s}", " ".join(f"{x:.2f}" for x in v))
    print("   leg", ev.LEGS, "\n   head", ev.HEADS, "\n   short", ev.SHORTS)
    print("== fresh builds inside the range")
    for k, v in sorted(d["fresh"].items()):
        print(k, {a: {b: round(c, 4) for b, c in w.items()} for a, w in v.items()})
    print("== up after a shove (m/s)")
    for k, v in sorted(d["shove"].items()):
        print(k, round(v, 3))
    print("== three and four legs")
    for k, r in sorted(d["legs"].items()):
        print(k, f"{np.mean(r['manages']):.3f}", row(r))
        for a in (0.5, 1.0, 2.0, 3.0):
            i = r["asks"].index(a)
            print(
                "    ask",
                a,
                "apart",
                {p: v[i] for p, v in r["apart"].items()},
                "duty",
                r["duty"][i],
            )
    print("== one short leg")
    for k, r in sorted(d["short"].items()):
        print(k, row(r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--checks", action="store_true")
    args = ap.parse_args()
    if args.measure:
        measure()
    elif args.checks:
        checks()
    d = json.loads((HERE / "runs" / "post.json").read_text())
    site(d)
    summary(d)


if __name__ == "__main__":
    main()
