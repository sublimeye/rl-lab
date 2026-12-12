"""Practise post 17's pilot against attackers (post 18).

Post 17's practice (the same PPO, pay and courses: train.py in 017-solo), except that a share
`--arm` of the courses is flown as duels against a mix of attackers: scripts and trained ones.
Each check flies post 17's dev courses (has it got worse there?) and duels from 60000 up against
each attacker.

uv run experiments/018-versus/train_pilot.py --name p1 --minutes 45 --against spread feints atk1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import fly_planner  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import SoloNet, load, save  # noqa: E402

# 017-solo/train.py: several experiments have a train.py, so it is loaded by its path
_spec = importlib.util.spec_from_file_location("solo_train", HERE.parent / "017-solo" / "train.py")
solo = sys.modules["solo_train"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solo)

RUNS = HERE / "runs"
NAMES = ("course", "duel")


def worker(conn, names, total, lo, n, seed, hold, mix, reward, replay, timeout, again) -> None:
    """017-solo's worker with an attacker on a share of the courses (set in the environment)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    shms, (X, A, R, D, NEAR) = solo._shared(names, total)
    me = slice(lo, lo + n)
    against = json.loads(os.environ["VERSUS_AGAINST"])
    brains = [fly_planner.brain_of(a) for a in against]
    for b in brains:
        if isinstance(b, ve.NetBrain):  # trained ones draw their orders, so as not to be learned
            b.rng = np.random.default_rng(seed + 5)  # by heart
    brain = ve.MixBrain(brains)
    env = ve.VersusEnv(n, brain, float(os.environ["VERSUS_ARM"]), ve.se.FEAT, seed, hold,
                       reward, timeout, solo.MIXES[mix])  # fmt: skip
    f = env.fleet

    def near():
        return np.abs(f.goal()[0] - f.x) < ve.se.PAD_NEAR

    X[me], NEAR[me] = env.reset(), near()
    conn.send([])
    while conn.recv() is not None:
        duel = f.armed.copy()
        x, r, d, _ = env.step(A[me].copy())
        X[me], R[me], D[me], NEAR[me] = x, r, d, near()
        conn.send([(bool(r[i] > 10), int(duel[i])) for i in np.nonzero(d)[0]])
    for m in shms:
        m.close()


def _duel_job(job):
    name, seeds, net = job
    os.environ["OMP_NUM_THREADS"] = "1"
    return name, ve.duel(net, seeds, fly_planner.brain_of(name))[0]


def duels(net, names, first: int, n: int, pool) -> dict:
    """Duels landed against each attacker."""
    jobs = [(a, list(range(first + i, first + i + 50)), net) for a in names
            for i in range(0, n, 50)]  # fmt: skip
    out = {a: Counter() for a in names}
    for name, o in pool.map(_duel_job, jobs, chunksize=1):
        out[name].update(o)
    return {a: dict(c) for a, c in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--against", nargs="+", required=True)
    ap.add_argument("--arm", type=float, default=0.5, help="share of practice flown as duels")
    ap.add_argument("--minutes", type=float, default=45.0)
    ap.add_argument("--init", default="../017-solo/pilot/solo.npz")
    ap.add_argument("--critic", default="../017-solo/pilot/solo-critic.npz")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=3e-5)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--ent-end", type=float, default=0.001)
    ap.add_argument("--warm", type=int, default=3, help="rounds in which only the critic learns")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--gamma", type=float, default=0.9998, help="per update (0.05 s)")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import torch as th

    th.manual_seed(args.seed)
    dev = "mps" if th.backends.mps.is_available() else "cpu"
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args)))
    logf = open(out / "log.txt", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    os.environ["VERSUS_AGAINST"], os.environ["VERSUS_ARM"] = json.dumps(args.against), str(args.arm)
    solo.worker = worker
    reward = replace(ve.se.REWARD, landed=20.0, failed=-50.0, time=0.004)
    fleet = solo.Fleet(args.workers, args.envs, args.seed, ve.EVERY, "wide", reward, 0.0, -50.0)
    pool = solo.MP.Pool(args.workers)
    N, T = fleet.total, args.steps
    gamma = args.gamma**ve.EVERY
    pad = th.from_numpy(ve.se.PAD_MOVES).to(dev)

    def module(net: SoloNet):
        mods = []
        for w, b in net.layers:
            lin = th.nn.Linear(*w.shape)
            with th.no_grad():
                lin.weight.copy_(th.from_numpy(w.T))
                lin.bias.copy_(th.from_numpy(b))
            mods += [lin, th.nn.ReLU()]
        return th.nn.Sequential(*mods[:-1]).to(dev)

    src = load(HERE / args.init)
    actor, critic = module(src), module(load(HERE / args.critic))
    mean, std = th.from_numpy(src.mean).to(dev), th.from_numpy(src.std).to(dev)
    params = [*actor.parameters(), *critic.parameters()]
    opt = th.optim.Adam(params, lr=args.lr, eps=1e-5)

    def numpy_net(model) -> SoloNet:
        lin = [m for m in model if hasattr(m, "weight")]
        return SoloNet([(m.weight.detach().cpu().numpy().T.copy(),
                         m.bias.detach().cpu().numpy().copy()) for m in lin],
                       src.mean, src.std)  # fmt: skip

    def logits(x, near):
        return actor((x - mean) / std).masked_fill(pad[None] & ~near[:, None], -1e9)

    def check(tag: str, mins: float, extra: str = "") -> dict:
        net = numpy_net(actor)
        save(net, out / "last.npz")
        save(numpy_net(critic), out / "critic.npz")
        c = solo.fly_alone(net, solo.DEV, ve.EVERY, pool, 1000)
        d = duels(net, args.against, 60_000, 400, pool)
        log(f"{tag} {mins:5.1f} min {extra} | dev courses {c['landed']}/1000 | of 400 duels: "
            + ", ".join(f"{a} {v.get('landed', 0)}" for a, v in d.items()))  # fmt: skip
        return {"dev": dict(c), "duels": d}

    X = th.zeros((T, N, ve.se.DIM), device=dev)
    NEAR = th.zeros((T, N), dtype=th.bool, device=dev)
    A = th.zeros((T, N), dtype=th.long, device=dev)
    LP, R, DN = (th.zeros((T, N), device=dev) for _ in range(3))
    V = th.zeros((T + 1, N), device=dev)
    recent = {k: deque(maxlen=4000) for k in range(2)}
    hist = [{"round": 0, "minutes": 0.0, "decisions": 0, **check("   0", 0.0)}]
    t0, it = time.monotonic(), 0
    while time.monotonic() - t0 < args.minutes * 60:
        it += 1
        left = 1.0 - (time.monotonic() - t0) / (args.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = args.lr_end + (args.lr - args.lr_end) * left
        ent_w = args.ent_end + (args.ent - args.ent_end) * left
        with th.no_grad():
            for t in range(T):
                X[t] = th.from_numpy(fleet.x).to(dev)
                NEAR[t] = th.from_numpy(fleet.near).to(dev)
                lg = logits(X[t], NEAR[t])
                u = th.rand_like(lg).clamp_(1e-9, 1 - 1e-9)
                A[t] = (lg - th.log(-th.log(u))).argmax(1)
                LP[t] = th.log_softmax(lg, 1).gather(1, A[t][:, None])[:, 0]
                V[t] = critic((X[t] - mean) / std)[:, 0]
                r, d, ended = fleet.step(A[t].cpu().numpy())
                R[t] = th.from_numpy(r).to(dev) * 0.1
                DN[t] = th.from_numpy(d).to(dev).float()
                for landed, duel in ended:
                    recent[duel].append(landed)
            V[T] = critic((th.from_numpy(fleet.x).to(dev) - mean) / std)[:, 0]
            adv, last = th.zeros((T, N), device=dev), th.zeros(N, device=dev)
            for t in reversed(range(T)):
                live = 1.0 - DN[t]
                last = R[t] + gamma * V[t + 1] * live - V[t] + gamma * args.lam * live * last
                adv[t] = last
            ret = adv + V[:T]
        fx, fn, fa = X.reshape(-1, ve.se.DIM), NEAR.reshape(-1), A.reshape(-1)
        flp, fadv, fret = LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        for _ in range(args.epochs):
            perm = th.randperm(T * N, device=dev)
            for s in range(0, T * N, args.batch):
                i = perm[s : s + args.batch]
                vl = 0.5 * (critic((fx[i] - mean) / std)[:, 0] - fret[i]).pow(2).mean()
                loss = vl
                if it > args.warm:
                    lsm = th.log_softmax(logits(fx[i], fn[i]), 1)
                    lp = lsm.gather(1, fa[i][:, None])[:, 0]
                    ent = -(lsm.exp() * lsm.clamp(min=-50)).sum(1).mean()
                    ad = (fadv[i] - fadv[i].mean()) / (fadv[i].std() + 1e-8)
                    ratio = (lp - flp[i]).exp()
                    pg = -th.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                    loss = pg - ent_w * ent + vl
                opt.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
        mins = (time.monotonic() - t0) / 60
        share = {NAMES[k]: round(float(np.mean(v)), 3) if v else None for k, v in recent.items()}
        row = {"round": it, "minutes": round(mins, 2), "decisions": it * T * N, "practice": share}
        if it % args.eval_every == 0:
            row.update(check(f"{it:4d}", mins, f"{it * T * N / 1e6:6.1f}M  practice {share}"))
        hist.append(row)
        (out / "train.json").write_text(json.dumps(hist))
    hist.append({"round": it, "minutes": round((time.monotonic() - t0) / 60, 2),
                 "decisions": it * T * N, **check("last", args.minutes)})  # fmt: skip
    (out / "train.json").write_text(json.dumps(hist))
    fleet.close()


if __name__ == "__main__":
    main()
