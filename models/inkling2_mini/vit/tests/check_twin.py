#!/usr/bin/env python3
"""The twin (vit/twin.py) against an ordinary transformer in f64, small shape, any weights; and that the check would notice a wrong angle:  python3 models/inkling2_mini/vit/tests/check_twin.py"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.vit import pack, shape                                             # noqa: E402
from models.inkling2_mini.vit.twin import Twin                                               # noqa: E402

s = shape.SMALL
w = pack.random_weights(s)
twin, rng = Twin(s, pack.packed(s, w, .5)), np.random.default_rng(1)
phi = np.vectorize(lambda x: .5 * math.erfc(-x / math.sqrt(2)))


def exact(x, R, C, by=(0, 1)):
    T, g = R * C, s.GRID
    t, k = np.arange(4 * T) // 4, np.arange(4 * T) % 4
    at = (2 * (t % C) + k % 2, 2 * (t // C) + k // 2)                    # column, row

    def taps(i, n): u = (i + .5) * g / n - .5; a = np.floor(u); return np.clip(a, 0, g - 1).astype(int), np.clip(a + 1, 0, g - 1).astype(int), 1 - (u - a), u - a
    a, b = taps(at[1], 2 * R), taps(at[0], 2 * C)
    pos = sum((a[2 + i] * b[2 + j])[:, None] * w.places[a[i] * g + b[j]] for i in range(2) for j in range(2))
    y = np.concatenate([w.first[None], x @ w.patch.T.astype(float) + w.patch_bias + pos])
    ln = lambda y, q: (y - y.mean(1, keepdims=True)) / np.sqrt(y.var(1, keepdims=True) + s.EPS) * q[0] + q[1]
    lin = lambda z, q: z @ q[0].T.astype(float) + q[1]
    y = ln(y, w.pre)
    f = s.THETA ** (-np.arange(0, s.HD // 2, 2) / (s.HD // 2))
    ang = np.concatenate([np.pad(at[i] + 1, (1, 0))[:, None] * f for i in by], 1)[:, None]

    def rot(q): q = q.reshape(len(q), s.HEADS, -1, 2); u, v = q[..., 0], q[..., 1]; return np.stack([u * np.cos(ang) - v * np.sin(ang), v * np.cos(ang) + u * np.sin(ang)], -1).reshape(len(q), s.HEADS, -1)
    for l in w.layers:
        z = ln(y, l["n1"]); q, k_, v = rot(lin(z, l["q"])), rot(lin(z, l["k"])), lin(z, l["v"]).reshape(len(y), s.HEADS, -1)
        c = np.einsum("phd,rhd->hpr", q, k_) / math.sqrt(s.HD); c = np.exp(c - c.max(-1, keepdims=True)); c /= c.sum(-1, keepdims=True)
        y = y + l["g1"] * lin(np.einsum("hpr,rhd->phd", c, v).reshape(len(y), -1), l["o"])
        u = lin(ln(y, l["n2"]), l["up"])
        y = y + l["g2"] * lin(u * phi(u), l["down"])
    u = y[1:].reshape(T, -1) @ w.inner.T.astype(float)
    return .5 * ((u * phi(u)) @ w.outer.T.astype(float))


ok = True
for R, C in ((1, 1), (2, 1), (1, 3), (2, 4)):
    x = rng.integers(0, 256, (4 * R * C, s.PIX))
    got = twin.run(np.pad(x, ((0, s.B * (s.counts(R * C)[1] + 1) - len(x)), (0, s.W * s.pix - s.PIX))).reshape(-1, s.W, s.pix), R * C, R, C).reshape(R * C, -1)[:, :s.OUT]
    d, e = np.abs(got - exact(x, R, C)).max(), np.abs(got - exact(x, R, C, (1, 0))).max()
    ok &= d < 3e-3 and (e > 10 * d or R == C)
    print(f"{R} x {C} tiles: largest difference {d:.1e} of {np.abs(got).max():.2f}; with rows and columns of the angles exchanged {e:.1e}")
print("OK" if ok else "WRONG"); sys.exit(not ok)
