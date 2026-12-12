"""Practice (post 19): PPO for the walking creature.

Eight processes each step 1,024 creatures (walk_env.WalkVec); the network learns on the CPU while
they wait. Checked on fresh creatures at fixed speeds, with no randomness in the orders.

uv run experiments/019-walk/train.py --name plain1 --minutes 10
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import gait  # noqa: E402
import walk_env as we  # noqa: E402
from walk_net import WalkNet, load, save  # noqa: E402

RUNS = HERE / "runs"
MP = get_context("spawn")
KINDS = {
    "plain": we.Range(),
    # every build the sliders offer inside the range kept for practice
    "many": we.Range((2, 3, 4), (0.6, 1.0), (1.0, 5.0), (0.75, 1.0), 0.35),
}


def worker(conn, n: int, seed: int, task: we.Task, bodies: we.Range, told: bool) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    env = we.WalkVec(n, seed, task, bodies)
    env.told = told
    conn.send(env.reset())
    while (a := conn.recv()) is not None:
        x, r, fell, late = env.step(a)
        conn.send((x, r.astype(np.float32), fell, late, env.final[late] if late.any() else None))


def check(net: WalkNet, kind: str, told: bool, n: int = 60, lo: float = 0.5, hi: float = 3.0):
    """Fresh creatures, n at each of six speeds."""
    asks = np.repeat(np.linspace(lo, hi, 6), n)
    if kind == "plain":
        bodies = [we.PLAIN] * len(asks)
    else:
        r, b = np.random.default_rng(5), KINDS[kind]
        bodies = [we.Body(int(r.choice(b.legs)), r.uniform(*b.leg), r.uniform(*b.head),
                          r.uniform(*b.short) if r.random() < b.short_p else 1.0)
                  for _ in asks]  # fmt: skip
    return gait.walk(gait.netbrain(net, told), bodies, asks, seed=12345)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="plain", choices=KINDS)
    ap.add_argument("--pay", default="speed", choices=["speed", "share", "near", "distance"])
    ap.add_argument("--effort", type=float, default=1.0)
    ap.add_argument("--fall", type=float, default=1.0)
    ap.add_argument("--blind", action="store_true", help="don't tell the network its body")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--width", type=int, nargs="+", default=[128, 128])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kl", type=float, default=0.01, help="the learning rate follows this")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=24576)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--init", default=None, help="carry on from this run")
    ap.add_argument("--slow", type=float, default=0.3, help="share of asks from 0.3 to 0.8 m/s")
    ap.add_argument("--keep", type=float, nargs="*", default=[0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20],
                    help="minutes at which to keep the network")  # fmt: skip
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import torch as th

    th.manual_seed(args.seed)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    task = we.Task(pay=args.pay, effort=args.effort, fall=args.fall, slow=args.slow)
    (out / "config.json").write_text(json.dumps(vars(args) | {"task": asdict(task)}))
    logf = open(out / "log.txt", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    conns = []
    for w in range(args.workers):
        a, b = MP.Pipe()
        job = (b, args.envs, args.seed * 1000 + w, task, KINDS[args.kind], not args.blind)
        MP.Process(target=worker, args=job, daemon=True).start()
        conns.append(a)
    x = np.concatenate([c.recv() for c in conns])
    N, T, E = len(x), args.steps, args.envs

    def mlp(sizes, gain):
        mods = []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            lin = th.nn.Linear(a, b)
            th.nn.init.orthogonal_(lin.weight, gain if b == sizes[-1] else 2**0.5)
            th.nn.init.zeros_(lin.bias)
            mods += [lin, th.nn.Tanh()]
        return th.nn.Sequential(*mods[:-1])

    actor = mlp([we.N_IN, *args.width, we.N_ACT], 0.01)
    critic = mlp([we.N_IN, *args.width, 1], 1.0)
    log_std = th.nn.Parameter(th.full((we.N_ACT,), -0.7))
    if args.init:
        for model, file in ((actor, "last.npz"), (critic, "critic.npz")):
            net = load(RUNS / args.init / file)
            lin = [m for m in model if hasattr(m, "weight")]
            with th.no_grad():
                for m, (w, b) in zip(lin, net.layers, strict=True):
                    m.weight.copy_(th.from_numpy(w.T))
                    m.bias.copy_(th.from_numpy(b))
                if net.log_std is not None:
                    log_std.copy_(th.from_numpy(net.log_std))
    params = [*actor.parameters(), *critic.parameters(), log_std]
    opt = th.optim.Adam(params, lr=args.lr, eps=1e-5)

    def numpy_net(model, std=None) -> WalkNet:
        lin = [m for m in model if hasattr(m, "weight")]
        layers = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in lin]
        return WalkNet(layers, None if std is None else std.detach().numpy().copy())

    # orders for legs a body doesn't have go nowhere: leave them out of the learning
    used = th.zeros((T, N, we.N_ACT))
    X, A = th.zeros((T, N, we.N_IN)), th.zeros((T, N, we.N_ACT))
    LP, R, DN = th.zeros((T, N)), th.zeros((T, N)), th.zeros((T, N))
    V = th.zeros((T + 1, N))

    def logp(mu, a, on):
        z = (a - mu) / log_std.exp()
        return ((-0.5 * z * z - log_std) * on).sum(-1)

    keep, hist = sorted(args.keep), []
    t0, it, lr, next_check = time.monotonic(), 0, args.lr, 0.0
    while True:
        mins = (time.monotonic() - t0) / 60
        while keep and mins >= keep[0]:
            save(numpy_net(actor, log_std), out / f"at-{keep.pop(0):g}.npz")
        if mins >= args.minutes:
            break
        it += 1
        # the least randomness in its orders: from 0.2 to 0.08 over the first 60% of practice, then
        # to 0.02 by 90%, so that it learns not to rely on the tremor
        part = mins / args.minutes
        floor = float(np.interp(part, [0, 0.6, 0.9], [-1.6, -2.5, -4.0]))
        pay, falls = 0.0, 0
        with th.no_grad():
            for t in range(T):
                X[t] = th.from_numpy(x)
                used[t] = X[t][:, 9::8].repeat_interleave(2, 1)
                mu = actor(X[t])
                A[t] = mu + log_std.exp() * th.randn_like(mu)
                LP[t] = logp(mu, A[t], used[t])
                V[t] = critic(X[t])[:, 0]
                acts = A[t].numpy()
                for w, c in enumerate(conns):
                    c.send(acts[w * E : (w + 1) * E])
                parts = [c.recv() for c in conns]
                x = np.concatenate([p[0] for p in parts])
                r, fell, late = (np.concatenate([p[k] for p in parts]) for k in (1, 2, 3))
                pay, falls = pay + r.mean(), falls + int(fell.sum())
                R[t], DN[t] = th.from_numpy(r), th.from_numpy(fell | late).float()
                if late.any():  # time ran out, not its fault: count what would have come
                    last = np.concatenate([p[4] for p in parts if p[4] is not None])
                    R[t][th.from_numpy(late)] += args.gamma * critic(th.from_numpy(last))[:, 0]
            V[T] = critic(th.from_numpy(x))[:, 0]
            adv, last = th.zeros((T, N)), th.zeros(N)
            for t in reversed(range(T)):
                live = 1.0 - DN[t]
                last = R[t] + args.gamma * V[t + 1] * live - V[t] + (
                    args.gamma * args.lam * live * last)  # fmt: skip
                adv[t] = last
            ret = adv + V[:T]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        fx, fa, fu = X.reshape(-1, we.N_IN), A.reshape(-1, we.N_ACT), used.reshape(-1, we.N_ACT)
        flp, fadv, fret = LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        kls = []
        for _ in range(args.epochs):
            perm = th.randperm(T * N)
            for s in range(0, T * N, args.batch):
                i = perm[s : s + args.batch]
                lp = logp(actor(fx[i]), fa[i], fu[i])
                d = lp - flp[i]
                ratio = d.exp()
                pg = -th.min(ratio * fadv[i], ratio.clamp(0.8, 1.2) * fadv[i]).mean()
                vl = (critic(fx[i])[:, 0] - fret[i]).pow(2).mean()
                opt.zero_grad()
                (pg + vl - args.ent * log_std.sum()).backward()
                th.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                with th.no_grad():
                    log_std.clamp_(floor, floor + 0.2 if part > 0.6 else 0.5)
                    kls.append(((ratio - 1) - d).mean().item())
            kl = float(np.mean(kls[-(T * N // args.batch) :]))
            lr = min(lr * 1.2, 2e-3) if kl < args.kl / 2 else max(lr / 1.5, 2e-5) if (
                kl > args.kl * 2) else lr  # fmt: skip
            for g in opt.param_groups:
                g["lr"] = lr
        mins = (time.monotonic() - t0) / 60
        row = {"it": it, "min": round(mins, 2), "decisions": it * T * N,
               "pay": round(float(pay / T * 30), 4), "falls": round(falls / (T * N / 30), 4),
               "std": round(float(log_std.detach()[:4].exp().mean()), 3), "lr": lr}  # fmt: skip
        if mins >= next_check:
            next_check = mins + max(0.5, args.minutes / 20)
            net = numpy_net(actor, log_std)
            save(net, out / "last.npz")
            save(numpy_net(critic), out / "critic.npz")
            c = check(net, args.kind, not args.blind, 20)
            row |= {"upright": float(c["ok"].mean())}
            row |= {k: float(np.median(c[k])) for k in ("miss", "effort", "speed")}
            log(
                f"{it:5d} {mins:5.1f} min {row['decisions'] / 1e6:6.1f}M  pay {row['pay']:.3f}/s  "
                f"falls {row['falls']:.3f}/s  std {row['std']}  lr {lr:.1e} | {gait.tell(c)}"
            )
        hist.append(row)
        (out / "train.json").write_text(json.dumps(hist))
    net = numpy_net(actor, log_std)
    save(net, out / "last.npz")
    save(numpy_net(critic), out / "critic.npz")
    c = check(net, args.kind, not args.blind, 100)
    for j, v in enumerate(np.linspace(0.5, 3.0, 6)):
        log(f"ask {v:.1f}: {gait.tell(c, slice(j * 100, j * 100 + 100))}")
    for c in conns:
        c.send(None)


if __name__ == "__main__":
    main()
