"""Train an attacker by practice against a frozen pilot (post 18): PPO over the 18 orders.

Paid +1 when the pilot doesn't land, however the flight ends, and -1 when it does: nothing for
near misses. Eight processes each fly 1024 duels (versus_env.AttackEnv, the pilot's network
inside); the attacker's small network learns on the CPU while they wait. Checked on courses
60000 up, by its top order.

uv run experiments/018-versus/train_attacker.py --name atk1 --minutes 25
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import scripts as sc  # noqa: E402
import versus_env as ve  # noqa: E402
from solo_net import SoloNet, load, save  # noqa: E402

RUNS = HERE / "runs"
MP = get_context("spawn")


def worker(conn, pilot: str, n: int, seed: int, shots: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    env = ve.AttackEnv(n, load(pilot), seed, budget=shots)
    conn.send(env.reset())
    while (a := conn.recv()) is not None:
        conn.send(env.step(a))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pilot", default=str(sc.PILOT))
    ap.add_argument("--minutes", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--width", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--init", default=None, help="carry on from this attacker's run")
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--dev-n", type=int, default=900)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--shots", type=int, default=ve.SHOTS, help="a flight")
    args = ap.parse_args()

    import torch as th

    th.manual_seed(args.seed)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args)))
    logf = open(out / "log.txt", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    conns = []
    for w in range(args.workers):
        a, b = MP.Pipe()
        MP.Process(target=worker, args=(b, args.pilot, args.envs, args.seed * 1000 + w, args.shots),
                   daemon=True).start()  # fmt: skip
        conns.append(a)
    first = [c.recv() for c in conns]
    x, mask = (np.concatenate([p[k] for p in first]) for k in range(2))
    pool = MP.Pool(args.workers)
    N, T = len(x), args.steps

    def mlp(sizes, gain):
        mods = []
        for a, b in zip(sizes[:-2], sizes[1:-1], strict=True):
            lin = th.nn.Linear(a, b)
            th.nn.init.orthogonal_(lin.weight, 2**0.5)
            th.nn.init.zeros_(lin.bias)
            mods += [lin, th.nn.ReLU()]
        lin = th.nn.Linear(sizes[-2], sizes[-1])
        th.nn.init.orthogonal_(lin.weight, gain)
        th.nn.init.zeros_(lin.bias)
        return th.nn.Sequential(*mods, lin)

    actor = mlp([ve.N_IN, *args.width, ve.N_ACT], 0.01)
    critic = mlp([ve.N_IN, *args.width, 1], 1.0)
    with th.no_grad():  # at first it fires about once in a dozen decisions, not at once
        actor[-1].bias[ve.BIRD0 :] = -5.0
    if args.init:
        for model, file in ((actor, "last.npz"), (critic, "critic.npz")):
            lin = [m for m in model if hasattr(m, "weight")]
            with th.no_grad():
                for m, (w, b) in zip(lin, load(RUNS / args.init / file).layers, strict=True):
                    m.weight.copy_(th.from_numpy(w.T))
                    m.bias.copy_(th.from_numpy(b))
    params = [*actor.parameters(), *critic.parameters()]
    opt = th.optim.Adam(params, lr=args.lr, eps=1e-5)

    def numpy_net(model) -> SoloNet:
        lin = [m for m in model if hasattr(m, "weight")]
        return SoloNet([(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                        for m in lin], np.zeros(ve.N_IN), np.ones(ve.N_IN))  # fmt: skip

    def logits(x, mask):
        return actor(x).masked_fill(~mask, -1e9)

    X = th.zeros((T, N, ve.N_IN))
    MK = th.zeros((T, N, ve.N_ACT), dtype=th.bool)
    A = th.zeros((T, N), dtype=th.long)
    LP, R, DN = th.zeros((T, N)), th.zeros((T, N)), th.zeros((T, N))
    V = th.zeros((T + 1, N))
    recent: deque = deque(maxlen=8000)
    t0, it, best, hist = time.monotonic(), 0, -1, []
    while time.monotonic() - t0 < args.minutes * 60:
        it += 1
        left = 1.0 - (time.monotonic() - t0) / (args.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = args.lr * (0.1 + 0.9 * left)
        with th.no_grad():
            for t in range(T):
                X[t], MK[t] = th.from_numpy(x), th.from_numpy(mask)
                lg = logits(X[t], MK[t])
                u = th.rand_like(lg).clamp_(1e-9, 1 - 1e-9)
                A[t] = (lg - th.log(-th.log(u))).argmax(1)
                LP[t] = th.log_softmax(lg, 1).gather(1, A[t][:, None])[:, 0]
                V[t] = critic(X[t])[:, 0]
                acts = A[t].numpy()
                for w, c in enumerate(conns):
                    c.send(acts[w * args.envs : (w + 1) * args.envs])
                parts = [c.recv() for c in conns]
                x, mask, r, d = (np.concatenate([p[k] for p in parts]) for k in range(4))
                R[t], DN[t] = th.from_numpy(r), th.from_numpy(d).float()
                recent.extend((r[d] > 0).tolist())
            V[T] = critic(th.from_numpy(x))[:, 0]
            adv, last = th.zeros((T, N)), th.zeros(N)
            for t in reversed(range(T)):
                live = 1.0 - DN[t]
                delta = R[t] + args.gamma * V[t + 1] * live - V[t]
                last = delta + args.gamma * args.lam * live * last
                adv[t] = last
            ret = adv + V[:T]
        fx, fm, fa = X.reshape(-1, ve.N_IN), MK.reshape(-1, ve.N_ACT), A.reshape(-1)
        flp, fadv, fret = LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        ents = []
        for _ in range(args.epochs):
            perm = th.randperm(T * N)
            for s in range(0, T * N, args.batch):
                i = perm[s : s + args.batch]
                lsm = th.log_softmax(logits(fx[i], fm[i]), 1)
                lp = lsm.gather(1, fa[i][:, None])[:, 0]
                ent = -(lsm.exp() * lsm.clamp(min=-50)).sum(1).mean()
                ad = (fadv[i] - fadv[i].mean()) / (fadv[i].std() + 1e-8)
                ratio = (lp - flp[i]).exp()
                pg = -th.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean()
                vl = 0.5 * (critic(fx[i])[:, 0] - fret[i]).pow(2).mean()
                opt.zero_grad()
                (pg - args.ent * ent + vl).backward()
                th.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
                ents.append(ent.item())
        mins = (time.monotonic() - t0) / 60
        row = {"round": it, "minutes": round(mins, 2), "decisions": it * T * N,
               "stopped": round(float(np.mean(recent)), 4) if recent else None,
               "entropy": round(float(np.mean(ents)), 3)}  # fmt: skip
        if it % args.eval_every == 0 or it == 1:
            net = numpy_net(actor)
            c = sc.duels(ve.NetBrain(net, budget=args.shots), 60_000, args.dev_n, pool, args.pilot)
            row["dev"] = dict(c)
            save(net, out / "last.npz")
            save(numpy_net(critic), out / "critic.npz")
            stopped = args.dev_n - c["landed"]
            if stopped > best:
                best = stopped
                save(net, out / "best.npz")
            log(f"{it:4d} {mins:5.1f} min {row['decisions'] / 1e6:6.1f}M decisions  practice: "
                f"stopped {row['stopped']}  entropy {row['entropy']}  | {args.dev_n} duels, top "
                f"order: stopped {stopped} ({stopped / args.dev_n:.3f}) {dict(c)}")  # fmt: skip
        hist.append(row)
        (out / "train.json").write_text(json.dumps(hist))
    save(numpy_net(actor), out / "last.npz")
    save(numpy_net(critic), out / "critic.npz")
    for tag in ("last", "best"):
        c = sc.duels(
            ve.NetBrain(load(out / f"{tag}.npz"), budget=args.shots), 64_000, 2000, pool, args.pilot
        )
        log(f"{tag}: stops {2000 - c['landed']} of 2000 other duels {dict(c)}")
    for c in conns:
        c.send(None)


if __name__ == "__main__":
    main()
