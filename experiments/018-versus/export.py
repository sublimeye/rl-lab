"""Post 18's site data: the networks as 8-bit numbers, and the fixture that checks the browser
port (site/src/lib/versus-sim.js) against Python.

A network is stored with one scale per output of each layer and its weights as int8: 585 kB for
post 17's pilot instead of 2.3 MB. `--check` flies the rounded network beside the original.

uv run experiments/018-versus/export.py --net ../017-solo/pilot/solo.npz --as pilot --label "Post 17's pilot"
uv run experiments/018-versus/export.py --check ../017-solo/pilot/solo.npz
uv run experiments/018-versus/export.py --parity <pilot> <its attacker> <hardened pilot> <its attacker>
"""  # noqa: E501

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import scripts as sc  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import SoloNet, load  # noqa: E402

from gauntlet_env import FLYING, OUTCOMES  # noqa: E402

DATA = HERE.parent.parent / "site" / "public" / "data" / "018-versus"
FIXTURE = HERE.parent.parent / "site" / "test" / "versus-parity.json"


def rounded(net: SoloNet):
    """(the network as the site runs it, its layers' scales and int8 weights)."""
    layers, stored = [], []
    for w, b in net.layers:
        scale = np.maximum(np.abs(w).max(0), 1e-12).astype(np.float32) / np.float32(127)
        q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        layers.append((q.astype(np.float32) * scale, b))
        stored.append((scale, b, q))
    return SoloNet(layers, net.mean, net.std), stored


def write_net(net: SoloNet, path: Path, **header) -> None:
    sizes = [len(net.mean), *(len(b) for _, b in net.layers)]
    head = json.dumps({**header, "sizes": sizes}).encode()
    head += b" " * (-(len(head) + 4) % 4)
    parts = [struct.pack("<I", len(head)), head]
    parts += [net.mean.astype("<f4").tobytes(), net.std.astype("<f4").tobytes()]
    for scale, b, q in rounded(net)[1]:
        parts += [scale.astype("<f4").tobytes(), b.astype("<f4").tobytes(), q.T.tobytes()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))
    print(f"{path.name}: {path.stat().st_size / 1e3:.0f} kB, {sizes}")


def check(path: Path, first: int, n: int) -> dict:
    """The original and the rounded network on the same courses (post 17's, unarmed)."""
    from multiprocessing import Pool

    import solo_eval

    net = load(path)
    res = {}
    with Pool(9) as pool:
        for name, pilot in (("float32", net), ("int8", rounded(net)[0])):
            r = solo_eval.run(pilot, first, hold=4, pool=pool, n=n)
            res[name] = {k: r[k] for k in ("landed", "n", "outcomes")}
            print(name, res[name], flush=True)
    return res


def _flight(pilot, seed: int, brain) -> dict:
    """One duel update by update, with no sensor noise: the state after each, and at each
    decision what both sides read and chose."""
    env = ve.VersusEnv(1, None, 1.0, replace(ve.se.FEAT, noise=0.0), seed=7, hold=1)
    x = env.start([seed])
    f = env.fleet
    states, looks = [], []
    move = ve.se.expert.DEFAULT
    one = np.array([0])
    u = 0
    while (f.outcome == FLYING).any() and u < 1300:
        if u % ve.EVERY == 0:
            mask = env.mask()
            lg = pilot(x)
            order = -1
            if brain is not None:
                seen = ve.attack_inputs(f, one)
                order = int(brain(f, one)[0])
                f.order(one, np.array([order]))
            move = int(np.where(mask, lg, -np.inf).argmax(1)[0])
            if u % 40 == 0:
                look = {"u": u, "x": x[0].tolist(), "scores": lg[0].tolist()}
                looks.append({**look, "attack": seen[0].tolist() if brain is not None else None})
        x = env.step(np.array([move]))[0]
        states.append([float(v[0]) for v in (f.x, f.y, f.vx, f.vy, f.th, f.motor)]
                      + [move if u % ve.EVERY == 0 else -1, order if u % ve.EVERY == 0 else -1]
                      + f.p_x[0].tolist() + f.p_y[0].tolist() + [int(v) for v in f.p_on[0]]
                      + [int(f.shots[0])])  # fmt: skip
        u += 1
    return {"seed": seed, "outcome": OUTCOMES[f.outcome[0]], "states": states, "looks": looks}


def parity(pilot_path: Path, attacker: Path, hardened: Path, attacker2: Path) -> None:
    pilot, net2 = rounded(load(pilot_path))[0], rounded(load(hardened))[0]
    plans = [p.tolist() for p in sc.random_table(np.random.default_rng(5), 3)]
    # three missiles in quick succession: the third takes the first one's place
    plans.append([[30, 1, 2, 2, 1], [42, 1, 4, 1, 3], [54, 1, 1, 0, 0]])
    flights = [{**_flight(pilot, 60_100, None), "brain": None, "pilot": "pilot"}]
    for k, plan in enumerate(plans):
        f = _flight(pilot, 60_101 + k, sc.Script(np.array(plan, float)))
        flights.append({**f, "brain": plan, "pilot": "pilot"})
    for p, name, path, against in ((pilot, "pilot", attacker, "attacker"),
                                   (net2, "hardened", attacker2, "attacker-hardened")):  # fmt: skip
        brain = ve.NetBrain(rounded(load(path))[0])
        for k in range(2):
            flights.append({**_flight(p, 60_110 + k, brain), "brain": against, "pilot": name})
    FIXTURE.write_text(json.dumps({"moves": ve.se.expert.MOVES.tolist(), "flights": flights}))
    print(Counter(f["outcome"] for f in flights), f"{FIXTURE.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net")
    ap.add_argument("--as", dest="name")
    ap.add_argument("--label", default="")
    ap.add_argument("--check")
    ap.add_argument("--first", type=int, default=40_000)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--parity", nargs=4, metavar=("PILOT", "ATTACKER", "HARDENED", "ITS_ATTACKER"),
                    help="the four networks (.npz) on the site")  # fmt: skip
    args = ap.parse_args()
    if args.net:
        write_net(load(HERE / args.net), DATA / f"{args.name}.bin", label=args.label)
    if args.check:
        res = check(HERE / args.check, args.first, args.n)
        (HERE / "runs").mkdir(exist_ok=True)
        (HERE / "runs" / f"int8-{Path(args.check).stem}.json").write_text(json.dumps(res))
    if args.parity:
        parity(*(HERE / p for p in args.parity))


if __name__ == "__main__":
    main()
