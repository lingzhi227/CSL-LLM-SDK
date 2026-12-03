"""Final RMSNorm + vocabulary head + greedy argmax: numpy references.

* `engine_order`  bit-exact emulation of csl/lmhead/*.csl at any gen.lmhead.Geometry (production
                  included): the head-row RMSNorm in the device order (csl/lib/headnorm.csl: per-head
                  halving sum of squares, the generated norm.reduce tree, f32 division by D, + eps,
                  Newton rsqrt, n = bf16((h·r)·w1)), x = f16(n), one @fmachs per input column in order
                  inside a cell (f16 x f16 exact, f32 sums, flushed denormals), the generated row-reduce
                  order, ·2^-WSHIFT, bf16 RNE (Veltkamp), the first index of the maximum.
* `reference`     the pinned run.py semantics: Qwen3_5RMSNorm (f32, numpy mean, one bf16 rounding), then
                  logits = bf16(n · lm_head^T) with an exact (float64) accumulation, first-index argmax.
* `make_inputs`   synthetic bf16 h, norm gain and weights with planted exact ties of the maximum.

Weights enter as the head cells' tiles (gen.weights.lmhead_tiles: the upload layout), so the device,
this reference and host/vocab.Head(order="engine") share one packing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen import lmhead as L  # noqa: E402
from gen.collectives import reduction_feeds  # noqa: E402
from ref.gdn import rsqrt_newton  # noqa: E402

F32, F16, F64 = np.float32, np.float16, np.float64
TINY = F32(2.0 ** -126)


def _ftz(x):
    """Flush f32 denormals to zero like the PE, keeping the sign (and keeping −0 as −0)."""
    x = np.asarray(x, F32)
    return np.where(np.abs(x) < TINY, x * F32(0.0), x).astype(F32)


def round_bf16(x):
    """bf16 RNE by Veltkamp split, as csl/lib/vecmath.csl round_bf16 and rowend.csl (signed zeros kept)."""
    x = _ftz(x)
    p = _ftz(x * F32(L.SPLIT))
    t = _ftz(p - x)
    return _ftz(p - t)


def add_ftz(a, b):
    return _ftz(np.add(a, b, dtype=F32))


def line_reduce(coll, parts, op=add_ftz):
    """Value at the root of a reduce LineCollective (csl/lib/collectives.csl order: every PE emits
    (y op acc_in) op fwd_in; a PE without a partial (root with own = false) starts from its first
    input). parts: {offset: array}; arrays may carry leading batch axes."""
    feeds = reduction_feeds(coll)

    def emit(o):
        v = parts.get(o)
        for k in ("acc", "fwd"):
            if k in feeds[o]:
                w = emit(feeds[o][k])
                v = w if v is None else op(v, w)
        return v
    return emit(coll.root)


# ---------------------------------------------------------------- the final norm (heads + corner)
def head_inputs(g, h_bits, w):
    """Heads' operands: h (S, C·K) f32 and w1 = 1 + w (C·K,) f32, zero h / unit w1 past D."""
    h_bits = np.atleast_2d(np.asarray(h_bits, np.uint16))
    h = np.zeros((h_bits.shape[0], g.C * g.K), F32)
    h[:, :g.D] = (h_bits.astype(np.uint32) << np.uint32(16)).view(F32)
    w1 = np.ones(g.C * g.K, F32)
    w1[:g.D] = (F32(1.0) + (np.asarray(w, np.uint16).astype(np.uint32) << np.uint32(16)).view(F32)).astype(F32)
    return h, w1


def norm_engine(p, h, w1):
    """n = bf16((h·r)·w1) and r per position (S,), in the device order."""
    g = p.g
    S = h.shape[0]
    sq = _ftz(h * h).reshape(S, g.C, g.K)
    n = g.K
    while n > 1:                                       # headnorm.csl: ceil halves
        hh = (n + 1) // 2
        sq[:, :, :n - hh] = add_ftz(sq[:, :, :n - hh], sq[:, :, hh:n])
        n = hh
    total = line_reduce(p.colls["norm.reduce"], {g.x_of(c): sq[:, c, 0] for c in range(g.C)})
    r = np.array([rsqrt_newton(F32(F32(t / F32(g.D)) + F32(L.EPS)), L.NEWTON, L.RSQRT_MAGIC) for t in total], F32)
    return round_bf16(_ftz(_ftz(h * r[:, None]) * w1)), r


# ---------------------------------------------------------------- the head GEMV + argmax
def tile_view(g, tiles):
    """gen.weights.lmhead_tiles output (R, C, K·M) u16 -> (R, C, K, M) f16."""
    return np.asarray(tiles).view(F16).reshape(g.R, g.C, g.K, g.M)


def logits_engine(p, tiles, x16, log=None):
    """bf16 logits (S, V) of f16 inputs x16 (S, C·K) in the device order."""
    g = p.g
    S = x16.shape[0]
    T = tile_view(g, tiles)
    xk = np.asarray(x16, F16).astype(F32).reshape(S, 1, g.C, g.K)
    acc = np.zeros((S, g.R, g.C, g.M), F32)
    tmp = np.empty_like(acc)
    for j in range(g.K):                               # cell.csl: one @fmachs per input, in order
        np.multiply(T[:, :, j, :].astype(F32)[None], xk[:, :, :, j, None], out=tmp)
        np.add(acc, tmp, out=acc)
        tiny = np.abs(acc) < TINY
        if tiny.any():
            acc[tiny] *= F32(0.0)                      # flushed denormals keep their sign
        if log and j % 30 == 29:
            log(f"engine order: input {j + 1} / {g.K}")
    tot = line_reduce(p.colls["lm.row"], {g.x_of(c): acc[:, :, c, :] for c in range(g.C)})
    lg = round_bf16(_ftz(tot * F32(2.0 ** -L.WSHIFT)))
    return lg.reshape(S, g.R * g.M)[:, :g.V]


def engine_order(p, tiles, h_bits, w, log=None):
    """(logits (S, V), tokens (S,), n (S, C·K)) of final hidden states h_bits (S, D) bf16 bits."""
    h, w1 = head_inputs(p.g, h_bits, w)
    n, _ = norm_engine(p, h, w1)
    lg = logits_engine(p, tiles, n.astype(F16), log)
    return lg, np.argmax(lg, axis=1), n


# ---------------------------------------------------------------- semantics and test data
def reference(h_bits, w, table_bits, eps=L.EPS):
    """Qwen3_5RMSNorm (numpy f32) then bf16(n · W^T) accumulated exactly (float64); first-index argmax."""
    h_bits = np.atleast_2d(np.asarray(h_bits, np.uint16))
    x = (h_bits.astype(np.uint32) << np.uint32(16)).view(F32)
    w1 = (F32(1.0) + (np.asarray(w, np.uint16).astype(np.uint32) << np.uint32(16)).view(F32)).astype(F32)
    var = np.mean(x * x, axis=1, dtype=F32)
    r = (F32(1.0) / np.sqrt(var + F32(eps), dtype=F32)).astype(F32)
    n = bf16_rne((x * r[:, None]).astype(F32) * w1)
    W = (np.asarray(table_bits, np.uint16).astype(np.uint32) << np.uint32(16)).view(F32)
    lg = bf16_rne((n.astype(F64) @ W.astype(F64).T).astype(F32))
    return lg, np.argmax(lg, axis=1)


def bf16_rne(x):
    b = np.asarray(x, F32).view(np.uint32).astype(np.uint64)
    return ((((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16) & 0xFFFFFFFF).astype(np.uint32).view(F32)


def bits(x):
    """f32 (bf16 values) -> bf16 bits."""
    return (np.asarray(x, F32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def make_inputs(g, S, seed=1):
    """bf16 bits: h (S, D), norm weight w (D,), table (V, D); position s has a planted maximum:
    s % 4 == 0: two identical rows in one row end (first wins); 1: identical rows in two row ends;
    2: rows equal after bf16 rounding of the logit only (different weights); 3: three identical rows
    across row ends."""
    rng = np.random.default_rng(seed)
    D, V, M = g.D, g.V, g.M
    W = rng.normal(0, 0.02, (V, D))
    X = rng.normal(0, 1, (S, D))
    w = rng.normal(0, 0.1, D)
    planted = []
    for s in range(S):
        u = rng.normal(0, 1, D)
        u /= np.linalg.norm(u)
        X[s] = X[s] + 8.0 * u
        base = 0.35 * u
        kind = s % 4
        nre = (V + M - 1) // M
        if kind == 0:
            r0 = rng.integers(0, nre - 1)
            rows = sorted(rng.choice(M, 2, replace=False) + r0 * M)
        elif kind == 1:
            rows = sorted([min(V - 1, rng.integers(0, M) + rr * M) for rr in rng.choice(nre, 2, replace=False)])
        elif kind == 2:
            rows = sorted(rng.choice(V, 2, replace=False))
        else:
            rows = sorted([min(V - 1, rng.integers(0, M) + rr * M) for rr in rng.choice(nre, 3, replace=False)])
        for i, rw in enumerate(rows):
            W[rw] = base
            if kind == 2 and i == 1:
                W[rw, rng.integers(0, D)] += 2.0 ** -12          # changes the f32 sum, not the bf16 logit
        planted.append(dict(kind=int(kind), rows=[int(r) for r in rows]))
    return bits(bf16_rne(X.astype(F32))), bits(bf16_rne(w.astype(F32))), bits(bf16_rne(W.astype(F32))), planted
