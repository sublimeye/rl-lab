"""Post 19's measurements. A creature "manages" a speed if it stays up for 10 s and its average
speed over the last 6 is within 15% of the one asked for.

uv run experiments/019-walk/evaluate.py builds plain1 many1      one slider at a time
uv run experiments/019-walk/evaluate.py gaits many1              when walking turns into running
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import gait  # noqa: E402
import rhythm  # noqa: E402
import walk_env as we  # noqa: E402
from walk_net import load  # noqa: E402

RUNS = HERE / "runs"
ASKS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
LEGS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4)
HEADS = (0.5, 1, 2, 3, 4, 5, 6, 8, 10)
SHORTS = (1.0, 0.9, 0.8, 0.75, 0.7, 0.6, 0.5)


def net(run: str, file: str = "last"):
    return load(Path(run) if run.endswith(".npz") else RUNS / run / f"{file}.npz")


def manages(r: dict) -> np.ndarray:
    return r["ok"] & (np.abs(r["speed"] - r["ask"]) <= 0.15 * r["ask"])


def across(brain, builds: list[we.Body], asks=ASKS, n: int = 20, seed: int = 50_000) -> dict:
    """Every build at every speed, n starts each. Arrays shaped (builds, asks, n)."""
    bodies = [b for b in builds for _ in asks for _ in range(n)]
    ask = np.tile(np.repeat(asks, n), len(builds))
    r = gait.walk(brain, bodies, ask, seed)
    r["manages"] = manages(r)
    keep = ("ok", "up", "speed", "miss", "effort", "air", "beat", "again", "manages")
    out = {k: r[k].reshape(len(builds), len(asks), n) for k in keep}
    out |= {k: r[k].reshape(len(builds), len(asks), n, -1) for k in ("phase", "duty", "steady")}
    return out


def sliders(legs: int = 2) -> dict[str, list[we.Body]]:
    return {
        "leg": [we.Body(legs, leg=v) for v in LEGS],
        "head": [we.Body(legs, head=v) for v in HEADS],
        "short": [we.Body(legs, short=v) for v in SHORTS],
    }


def builds(runs: list[str]) -> dict:
    out = {}
    for run in runs:
        brain = gait.netbrain(net(run))
        out[run] = {}
        for legs in (2, 3, 4):
            for name, bodies in sliders(legs).items():
                r = across(brain, bodies)
                out[run][f"{legs}-{name}"] = r["manages"].mean((1, 2)).round(3).tolist()
                print(run, legs, name, " ".join(f"{v:.2f}" for v in out[run][f"{legs}-{name}"]),
                      flush=True)  # fmt: skip
    return out


def switch(air: np.ndarray, asks: np.ndarray, at: float = 0.05) -> float:
    """The speed above which it leaves the ground for over 5% of the time, between two checks."""
    for i in range(len(asks)):
        if air[i:].min() > at:
            if i == 0:
                return float(asks[0])
            a, b = air[i - 1], air[i]
            return float(asks[i - 1] + (at - a) / max(b - a, 1e-9) * (asks[i] - asks[i - 1]))
    return float("nan")


def gaits(runs: list[str], legs: int = 2) -> dict:
    asks, out = np.arange(0.5, 3.01, 0.125), {}
    for run in runs:
        brain = gait.netbrain(net(run))
        out[run] = {}
        for leg in (0.6, 0.7, 0.8, 0.9, 1.0):
            r = across(brain, [we.Body(legs, leg=leg)], asks, 10)
            air = np.array([np.median(a[k]) if k.any() else np.nan for a, k in
                            zip(r["air"][0], r["ok"][0], strict=True)])  # fmt: skip
            s = switch(air, asks)
            fr = float(we.froude(s, leg))
            out[run][str(leg)] = {"asks": asks.tolist(), "air": air.round(3).tolist(),
                                  "switch": round(s, 3), "froude": round(fr, 3),
                                  "manages": round(float(r["manages"].mean()), 3)}  # fmt: skip
            print(f"{run} legs {leg:.1f} m: takes off at {s:.2f} m/s, v2/gL {fr:.2f} "
                  f"(0.5 would be {we.switch_speed(leg):.2f})  manages {r['manages'].mean():.2f}  "
                  f"air {air.round(2)}", flush=True)  # fmt: skip
    return out


def baseline() -> dict:
    """The hand-written rhythm, each speed with its own tuned numbers."""
    tuned = json.loads((RUNS / "rhythm.json").read_text())
    out = {}
    for ask, row in tuned.items():
        p = np.array(row["p"])

        def brain(h, a, t, p=p):
            return rhythm.orders(h, np.repeat(p[None], h.n, 0), np.full(h.n, t), a)

        r = across(brain, [we.PLAIN], (float(ask),), 200)
        out[ask] = {"manages": float(r["manages"].mean()), "ok": float(r["ok"].mean()),
                    "speed": float(np.median(r["speed"])), "effort": float(np.median(r["effort"])),
                    "air": float(np.median(r["air"]))}  # fmt: skip
        print("rhythm", ask, {k: round(v, 3) for k, v in out[ask].items()}, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["builds", "gaits", "baseline"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--legs", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.what == "baseline":
        out = baseline()
    elif args.what == "builds":
        out = builds(args.runs)
    else:
        out = gaits(args.runs, args.legs)
    if args.out:
        (RUNS / args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
