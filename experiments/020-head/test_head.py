"""Post 20's tools: the pilot's network with switches, and things hidden from it. Numpy only."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import head  # noqa: E402
import solo_env as se  # noqa: E402

SEEDS = list(range(80_000, 80_006))


def test_forward_matches_the_pilot_and_switches_hold_units_at_zero():
    net = head.pilot()
    x = np.random.default_rng(0).standard_normal((5, se.DIM)).astype(np.float32)
    scores, hs = head.forward(net, x)
    assert np.allclose(scores, net(x), atol=1e-5)
    assert hs.shape == (5, head.N_UNITS)
    keep = np.ones(head.N_UNITS, np.float32)
    keep[[3, 600, 1200]] = 0
    s2, h2 = head.forward(net, x, keep)
    assert (h2[:, [3, 600, 1200]] == 0).all()
    # by hand: layer 1's unit 3 at zero changes what layer 2 gets
    h = (x - net.mean) / net.std
    a = np.maximum(h @ net.layers[0][0] + net.layers[0][1], 0)
    a[:, 3] = 0
    b = np.maximum(a @ net.layers[1][0] + net.layers[1][1], 0)
    b[:, 600 - 512] = 0
    c = np.maximum(b @ net.layers[2][0] + net.layers[2][1], 0)
    c[:, 1200 - 1024] = 0
    assert np.allclose(s2, c @ net.layers[3][0] + net.layers[3][1], atol=1e-4)
    rows = np.ones((5, head.N_UNITS), np.float32)
    rows[2] = keep
    s3, _ = head.forward(net, x, rows)
    assert np.allclose(s3[2], s2[2], atol=1e-5) and np.allclose(s3[0], scores[0], atol=1e-5)


def test_flying_intact_matches_post_17():
    net = head.pilot()
    out, _, log = head.fly(net, SEEDS, record=True)
    ref, _ = se.fly(net.act, SEEDS, hold=head.HOLD)
    assert out == ref
    assert len(log["x"]) == len(log["h"]) == len(log["move"]) > 100
    off, _, _ = head.fly(net, SEEDS, keep=np.ones(head.N_UNITS))
    assert off == ref


def _pair(feat, things, steps=120):
    """The same flights sensed twice, noise off: as they are, and by an env blind to `things`."""
    feat = replace(feat, noise=0.0)
    a = se.SoloEnv(len(SEEDS), feat, hold=1, physics=se.PH45, seed=3)
    b = se.SoloEnv(len(SEEDS), feat, hold=1, physics=se.PH45, seed=3)
    b.env.hide = things
    a.start(SEEDS), b.start(SEEDS)
    m = np.full(len(SEEDS), se.expert.DEFAULT)  # cruise on, whatever comes
    pairs = []
    for _ in range(steps):
        xa, xb = a.step(m)[0], b.step(m)[0]
        pairs.append((xa, xb))
    return pairs


def test_hidden_threats_read_as_an_env_that_cannot_see_them():
    seen = 0
    for xa, xb in _pair(head.KINDS["bird + missile"], ("threats",)):
        y = head.hide(xa, {"birds", "missiles"})
        assert np.allclose(y[:, : head.HIST0], xb[:, : head.HIST0], atol=1e-6)
        assert np.array_equal(y[:, head.HIST0 :], xa[:, head.HIST0 :])
        seen += head.sees(xa)["birds"].sum() + head.sees(xa)["missiles"].sum()
        assert not head.sees(y)["birds"].any() and not head.sees(y)["missiles"].any()
    assert seen > 50


def test_hidden_frogs_read_as_no_frog_at_all():
    seen = 0
    for xa, xb in _pair(head.KINDS["frogs"], ("frogs",)):
        y = head.hide(xa, {"frogs"})
        assert np.allclose(y[:, : head.MEM0], xb[:, : head.MEM0], atol=1e-6)
        seen += head.sees(xa)["frogs"].sum()
        assert not head.sees(y)["frogs"].any()
    assert seen > 50
    # a fresh memory with no frog seen yet reads as NO_MEM
    clear = se.SoloEnv(2, head.KINDS["clear"], hold=1, physics=se.PH45, seed=0)
    x = clear.start([1, 2])
    assert np.allclose(x[:, head.MEM0 : head.PREV0], np.tile(head.NO_MEM, 2))


def test_hiding_birds_keeps_missiles_in_order():
    x = np.zeros((1, se.DIM), np.float32)
    s = head.P0
    rows = [[1, 0, 0, 0, 1, 1, 0, 0.1, 0, 0],  # bird
            [2, 0, 0, 0, 1, 0, 1, 0.2, 0, 0],  # missile
            [3, 0, 0, 0, 1, 1, 0, 0.3, 0, 0],  # bird
            [4, 0, 0, 0, 1, 0, 1, 0.4, 0, 0]]  # missile  # fmt: skip
    x[0, s : s + 40] = np.ravel(rows)
    x[0, head.WARN] = 1
    y = head.hide(x, {"birds"})[0, s : s + 40].reshape(4, 10)
    assert np.allclose(y[0], rows[1]) and np.allclose(y[1], rows[3])
    assert np.allclose(y[2], head.NO_SLOT) and np.allclose(y[3], head.NO_SLOT)
    z = head.hide(x, {"missiles"})[0]
    assert np.allclose(z[s : s + 10], rows[0]) and np.allclose(z[s + 10 : s + 20], rows[2])
    assert z[head.WARN] == 0


def test_moves_without_each_unit_match_switching_it_off():
    net = head.pilot()
    _, _, log = head.fly(net, SEEDS[:2], record=True)
    x, mask = log["x"][::7], log["mask"][::7]
    fast = head.moves_without_each(net, x, mask)
    for u in (0, 300, 511, 512, 900, 1023, 1024, 1279):
        keep = np.ones(head.N_UNITS, np.float32)
        keep[u] = 0
        assert np.array_equal(fast[:, u], head.top(head.forward(net, x, keep)[0], mask))
