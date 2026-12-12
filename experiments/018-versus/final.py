"""Post 18's numbers and site data.

--duels: every pilot against every attacker on 1,000 courses (70000 up) flown for nothing else,
once. --old: the pilots on post 17's test and fresh courses, once. --export: the site's
results.json and eval.json from this folder's runs/.

uv run experiments/018-versus/final.py --pilots p3 --attackers a0 a1 a3 --duels --old --export
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import scripts as sc  # noqa: E402
import solo_eval  # noqa: E402  (017-solo)
import train_pilot as tp  # noqa: E402
from solo_net import load  # noqa: E402

from gauntlet_env import ENCOUNTERS  # noqa: E402

RUNS = HERE / "runs"
DATA = HERE.parent.parent / "site" / "public" / "data" / "018-versus"
FINAL = 70_000


def pilot_path(name: str) -> Path:
    return sc.PILOT if name == "post17" else RUNS / name / "last.npz"


def read(name: str):
    p = RUNS / name
    return json.loads(p.read_text()) if p.exists() else None


def curve(run: str) -> list[dict]:
    """An attacker's practice: flights stopped at each check (as DroneChart reads them)."""
    return [{"steps": h["decisions"], "seconds": h["minutes"] * 60,
             "landed": 900 - h["dev"].get("landed", 0), "n": 900}
            for h in read(f"{run}/train.json") if "dev" in h]  # fmt: skip


def last_lines(run: str) -> dict:
    """An attacker's own closing check: 2,000 duels from 64000 up, for its last and best nets."""
    out = {}
    for line in (RUNS / run / "log.txt").read_text().splitlines():
        m = re.match(r"(last|best): stops (\d+) of (\d+) other duels (\{.*\})", line)
        if m:
            out[m[1]] = {"stopped": int(m[2]), "n": int(m[3]), "how": ast.literal_eval(m[4])}
    return out


def main() -> None:
    from multiprocessing import Pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--pilots", nargs="+", default=[], help="besides post 17's")
    ap.add_argument("--attackers", nargs="+", default=[], help="besides nobody and the scripts")
    ap.add_argument("--duels", action="store_true")
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--curves", nargs="+", default=[], help="chart lines: label=run,run,...")
    args = ap.parse_args()
    pilots = ["post17", *args.pilots]
    with Pool(9) as pool:
        if args.duels:
            res = {}
            names = ["nobody", "spread", "search-any", *args.attackers]
            for p in pilots:
                res[p] = tp.duels(load(pilot_path(p)), names, FINAL, 1000, pool)
                print(p, {a: c.get("landed", 0) for a, c in res[p].items()}, flush=True)
            (RUNS / "final-duels.json").write_text(json.dumps(res))
        if args.old:
            res = {}
            for p in pilots:
                net, r = load(pilot_path(p)), {}
                for tag, first in (("test", solo_eval.TEST), ("fresh", solo_eval.FRESH)):
                    r[tag] = solo_eval.run(net, first, hold=4, pool=pool)
                for kind, feat in solo_eval.KINDS.items():
                    r[kind] = solo_eval.run(net, solo_eval.TEST, feat, 4, pool=pool)
                    k = ENCOUNTERS.index(kind) if kind in ENCOUNTERS else 0
                    r[kind]["met_kind"] = r[kind]["met"][k] if k else None
                res[p] = {t: {k: v for k, v in q.items() if k != "flights"} for t, q in r.items()}
                print(p, {t: q["landed"] for t, q in res[p].items()}, flush=True)
            (RUNS / "final-old.json").write_text(json.dumps(res))
    if args.export:
        out = {k: read(f"{k}.json") for k in
               ("final-duels", "final-old", "int8-solo", "int8-hardened", "search-any",
                "search-MMM", "search-BBB", "scout-table", "pointer-pilot",
                "pointer-hardened")}  # fmt: skip
        out["planner"] = {p.stem: json.loads(p.read_text()) for p in sorted(RUNS.glob("planner-*"))}
        out["watches"] = {p.stem: json.loads(p.read_text()) for p in sorted(RUNS.glob("watch-*"))}
        z = np.load(RUNS / "scout.npz")
        out["scout"] = {"flown": len(z["out"]), "landed": int((z["out"] == "landed").sum())}
        out["trainings"] = {}
        for p in sorted(RUNS.glob("*/train.json")):
            cfg = json.loads((p.parent / "config.json").read_text())
            cfg.pop("pilot", None)  # (a path on this laptop)
            hist = [h for h in json.loads(p.read_text()) if "dev" in h]
            run = p.parent.name
            out["trainings"][run] = {"config": cfg, "checks": hist, "final": last_lines(run)}
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "results.json").write_text(json.dumps(out, indent=1))
        groups = dict(c.split("=") for c in args.curves)
        curves = {k: {r: curve(r) for r in runs.split(",")} for k, runs in groups.items()}
        (DATA / "eval.json").write_text(json.dumps({"curves": curves, "table": {}}))
        for f in sorted(DATA.iterdir()):
            print(f"{f.name}: {f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
