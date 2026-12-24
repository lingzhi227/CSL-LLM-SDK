"""An encoder's weights as the PEs of the region hold them (vit/csl/*.csl name the symbols).

    w = Weights(...)            matrices [out][in] and vectors, f32 or BF16 as f32
    p = packed(s, w, factor)    symbol -> array [rows][columns][values]
"""
from dataclasses import dataclass
from typing import List

import numpy as np

from .shape import N, Shape

F32, F16, U16, U32 = np.float32, np.float16, np.uint16, np.uint32


@dataclass
class Weights:
    patch: np.ndarray                 # [D][PIX], of pixels as bytes
    patch_bias: np.ndarray            # [D]
    first: np.ndarray                 # [D] class token with its place
    places: np.ndarray                # [GRID x GRID][D]
    pre: tuple                        # weight, bias [D] of the norm in front of the layers
    layers: List[dict]                # n1, n2: (weight, bias);  q, k, v, o, up, down: (weight, bias);  g1, g2: [D]
    inner: np.ndarray                 # [FF][4 D]
    outer: np.ndarray                 # [OUT][FF]


def _pad(a, axis, n):
    w = [(0, 0)] * a.ndim; w[axis] = (0, n - a.shape[axis])
    return np.pad(a, w)


def bf16(a):
    u = np.ascontiguousarray(a, F32).view(U32)
    assert not (u & 0xFFFF).any(), "these numbers must be BF16"
    return (u >> 16).astype(U16)


def of_heads(s: Shape, a):
    """[HEADS x HD]... -> [W][hd]...: a head's dims in thirds, padded"""
    a = _pad(a.reshape(s.HEADS, s.HD, *a.shape[1:]), 1, N * s.hd)
    return a.reshape(s.W, s.hd, *a.shape[2:])


def of_channels(s: Shape, a, n):
    """[any]... -> [W][n]..."""
    return _pad(a, 0, s.W * n).reshape(s.W, n, *a.shape[1:])


def packed(s: Shape, w: Weights, factor=1.0):
    """factor: of the results, on their way into f16"""
    H, W, rows2 = s.H, s.W, lambda a: a.reshape(s.H, 2, *a.shape[1:])
    cell = np.zeros((H, W, s.LAYERS * (s.wide + s.narrow) + 8 * s.ff + s.out * s.ff + 2 * s.pix), F16)
    at = 0

    def put(a):
        """a [W][n][H][m] -> [H][W][m][n]"""
        nonlocal at
        a = np.asarray(a, F32)
        assert np.abs(a).max() < 65000
        a = a.transpose(2, 0, 3, 1).reshape(H, W, -1)
        cell[:, :, at:at + a.shape[2]] = a; at += a.shape[2]
    into = lambda a: a.reshape(W, -1, H, 2)                              # [W][n][D] -> inputs by row
    for l in w.layers:
        k, v, q = (of_heads(s, l[n][0]) for n in "kvq")
        put(into(np.concatenate([k, v], 1))); put(into(q)); put(into(of_channels(s, l["up"][0], s.ff)))
        put(into(of_heads(s, l["o"][0].T))); put(into(of_channels(s, l["down"][0].T, s.ff)))
    m = of_channels(s, w.inner, s.ff).reshape(W, s.ff, 4, H, 2)          # the 4 patches of a tile, one after the other
    put(m.transpose(0, 1, 3, 2, 4).reshape(W, s.ff, H, 8))
    put(_pad(of_channels(s, w.outer.T, s.ff), 2, s.out * H).reshape(W, s.ff, H, s.out))
    put(into(of_channels(s, w.patch.T, s.pix)))
    assert at == cell.shape[2]
    lp = bf16(np.concatenate([rows2(np.asarray(a, F32)) for l in w.layers for a in (*l["n1"], *l["n2"], l["o"][1], l["g1"], l["down"][1], l["g2"])], 1))
    fix = np.concatenate([rows2(np.asarray(a, F32)) for a in (w.first, w.patch_bias, *w.pre)] + [np.full((H, 1), factor, F32), np.zeros((H, 1), F32)], 1)
    places = np.asarray(w.places.T, F32).reshape(H, 2, -1).transpose(0, 2, 1).reshape(H, -1).astype(F16)
    b = np.concatenate([a for l in w.layers for a in (of_heads(s, l["k"][1]), of_heads(s, l["v"][1]), of_heads(s, l["q"][1]), of_channels(s, l["up"][1], s.ff))], 1)
    bias = np.broadcast_to(bf16(b), (s.R[1], *b.shape))
    f = s.THETA ** (-np.arange(0, s.HD // 2, 2) / (s.HD // 2))           # rotary frequencies: a quarter of a head's dims per axis
    f = np.concatenate([f, f, np.zeros(N * s.hd // 2 - 2 * len(f))]).reshape(N, -1)
    a = np.arange(16)[:, None]
    trig = np.stack([np.stack([np.cos(16 * a * q), np.sin(16 * a * q), np.cos(a * q), np.sin(a * q)]) for q in f]).astype(F32).reshape(N, -1)
    trig = np.broadcast_to(trig[np.arange(W) % N], (s.R[1], W, trig.shape[1]))
    return dict(w=cell, lp=lp, fix=fix, places=places, bias=bias, trig=trig)


def corners(s: Shape, w: Weights):
    """[r][c][D]: the patch matrix times ones in the first r rows and c columns of a patch's pixels; for fill()"""
    side = round((s.PIX // 3) ** .5)
    o = np.zeros((side + 1, side + 1, len(w.patch)))
    o[1:, 1:] = w.patch.T.astype(np.float64).reshape(side, side, 3, -1).sum(2).cumsum(0).cumsum(1)
    return o


def fill(c, height, width):
    """what the filling adds to a patch: it arrives as 0 and counts as -1. [row][column][D], row, column: 0 without filling, 1 the first with some, 2 behind it. c: corners()"""
    side = len(c) - 1
    return (c[np.ix_((side, height % side, 0), (side, width % side, 0))] - c[-1, -1]).astype(F32)


def place(s: Shape):
    """[rows of the region][columns]: where every PE is, loaded once (csl/counts.csl): a cell's row and third of the head, a helper's row among its like"""
    cells = np.arange(s.H, dtype=U32)[:, None] | np.arange(s.W, dtype=U32)[None] % N << 16
    return np.concatenate([cells, *(np.repeat(np.arange(n, dtype=U32)[:, None], s.W, 1) for n in s.R)])


def pic(image, tiles, columns): return np.array([image & 0xFFFF | tiles << 16, columns], U32)          # what every PE below and left of the stream column hears of a picture


def ctl(s: Shape, image, tiles, rows, columns, filled=(0xFFFF, 0xFFFF)):
    """the stream PEs' words (csl/stream.csl). filled: the first patch row and column with filling"""
    assert tiles <= s.tiles, f"{tiles} tiles, the region holds {s.tiles}"
    return np.array([image, *s.counts(tiles), tiles, rows, columns, *np.array([s.GRID / (2 * rows), s.GRID / (2 * columns)], F32).view(U32), *filled], U32)


def pixels(s: Shape, tiles_u8, tiles):
    """tiles as bytes [tiles][side][side][3], side = 2 patches -> px of the pixel rows: [R][W][CAP][PIX][B]"""
    _, np_, _ = s.counts(tiles)
    side = tiles_u8.shape[1] // 2
    x = tiles_u8.reshape(tiles, 2, side, 2, side, 3).transpose(0, 1, 3, 2, 4, 5).reshape(4 * tiles, -1)
    return pixels_of(s, x, np_)


def pixels_of(s: Shape, x, np_):
    x = _pad(_pad(x, 1, s.W * s.pix), 0, s.R[2] * s.CAP * s.B)
    return x.reshape(s.R[2], s.CAP, s.B, s.W, s.pix).transpose(0, 3, 1, 4, 2)


def random_weights(s: Shape, seed=0) -> Weights:
    """for tests: any numbers of a trained model's size"""
    g = np.random.default_rng(seed)
    bf = lambda a: (np.asarray(a, F32).view(U32) & 0xFFFF0000).view(F32)
    m = lambda o, i, k=1.0: bf(g.normal(0, k / np.sqrt(i), (o, i)))
    v = lambda n, k=.3, at=0.: bf(g.normal(at, k, n))
    D, Q = s.D, s.HEADS * s.HD
    l = lambda: dict(n1=(v(D, .3, 1), v(D)), n2=(v(D, .3, 1), v(D)), q=(m(Q, D, 3), v(Q)), k=(m(Q, D, 3), v(Q)), v=(m(Q, D), v(Q)), o=(m(D, Q), v(D)), up=(m(s.FF, D, 1.5), v(s.FF)), down=(m(D, s.FF), v(D)), g1=v(D, .1, .5), g2=v(D, .1, .5))
    return Weights(patch=m(D, s.PIX, .02), patch_bias=v(D), first=v(D, 1), places=v((s.GRID ** 2, D), .5), pre=(v(D, .3, 1), v(D)), layers=[l() for _ in range(s.LAYERS)], inner=m(s.FF, 4 * D), outer=m(s.OUT, s.FF))
