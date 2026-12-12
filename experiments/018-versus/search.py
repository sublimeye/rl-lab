"""Search for the script that beats the pilot most often (post 18; nothing is trained).

Cross-entropy search over a script's 15 numbers: each round flies `--pop` scripts on `--duels`
courses each (150000 up, different ones every round), keeps the best tenth, and draws the next
round round them. The 20 best then fly 400 other courses (350000 up) and the top one is kept, so
its own figure flatters it a little: final.py flies it again.

uv run experiments/018-versus/search.py --rounds 8 --only MMM
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import scripts as sc  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import load  # noqa: E402


def _job(job):
    tables, seeds, pilot = job
    os.environ["OMP_NUM_THREADS"] = "1"
    per = len(seeds) // len(tables)
    rows = np.repeat(np.arange(len(tables)), per)
    out, _ = ve.duel(load(pilot), seeds, sc.Script(tables[rows], sc.ids_of(seeds)))
    win = np.array([o != "landed" for o in out]).reshape(len(tables), per)
    return win.mean(1)


def score(tables, first: int, per: int, pool, pilot) -> np.ndarray:
    jobs, at = [], first
    for a in range(0, len(tables), 5):
        part = tables[a : a + 5]
        jobs.append((part, list(range(at, at + per * len(part))), pilot))
        at += per * len(part)
    return np.concatenate(pool.map(_job, jobs, chunksize=1))


def main() -> None:
    from multiprocessing import Pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--pop", type=int, default=270)
    ap.add_argument("--duels", type=int, default=40)
    ap.add_argument("--only", default=None, help="weapons fixed, e.g. MMB")
    ap.add_argument("--pilot", default=str(sc.PILOT))
    ap.add_argument("--name", default="search")
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    t0 = time.monotonic()
    log = []
    with Pool(args.workers) as pool:
        t = sc.random_table(rng, args.pop)
        for rnd in range(args.rounds):
            if args.only:
                t[..., 1] = [c == "M" for c in args.only]
            s = score(t, 150_000 + rnd * 20_000, args.duels, pool, args.pilot)
            best = np.argsort(-s)[: args.pop // 10]
            elite = t[best]
            log.append({"mean": float(s.mean()), "elite": float(s[best].mean())})
            print(f"round {rnd}: mean {s.mean():.3f}, best tenth {s[best].mean():.3f} "
                  f"({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip
            # children: each number from one of the elite, the continuous ones nudged
            pick = rng.integers(len(elite), size=(args.pop, 3))
            kids = np.stack([elite[pick[:, j], j] for j in range(3)], 1)
            kids[..., 0] += rng.normal(0, 5.0, kids.shape[:2])
            kids[..., 4] += rng.normal(0, 0.4, kids.shape[:2])
            flip = rng.random(kids.shape[:2]) < 0.15
            kids[..., 2] = np.where(flip, rng.integers(0, ve.N_Y, flip.shape), kids[..., 2])
            kids[: len(elite)] = elite
            t = kids
        top = elite[:20]
        s2 = score(top, 350_000, 400, pool, args.pilot)
    b = int(s2.argmax())
    print(f"best on 400 other courses: {s2[b]:.3f} (top 20: {np.round(s2, 2).tolist()})")
    print(np.round(top[b], 2))
    ve_res = {"rounds": log, "best": float(s2[b]), "script": top[b].tolist(),
              "top": top.tolist(), "scores": s2.tolist()}  # fmt: skip
    (HERE / "runs" / f"{args.name}.json").write_text(json.dumps(ve_res))


if __name__ == "__main__":
    main()
