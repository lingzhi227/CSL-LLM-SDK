"""The PE's arithmetic in numpy: every operation rounds once, to nearest even, as the device's does. f16 x f16 is exact in f32; a sum of such a product and an f32 rounds once."""
import numpy as np

F32, F16, F64, U32, U16 = np.float32, np.float16, np.float64, np.uint32, np.uint16


def bits(x): return np.ascontiguousarray(x).view(U32 if np.asarray(x).dtype.itemsize == 4 else U16)
def differ(a, b): return int((bits(np.asarray(a, np.asarray(b).dtype)) != bits(b)).sum())


def fmac(a, b, s):
    """a + b s with one rounding (@fmacs): the product is exact in f64"""
    return (np.asarray(a, F64) + np.asarray(b, F64) * np.asarray(s, F64)).astype(F32)


def fold(p, axis=-1):
    """sums over an axis by halving: first half += second half; an odd length keeps its middle element: n -> n - n // 2, the last n // 2 added to the first"""
    p = np.moveaxis(np.asarray(p), axis, -1).copy()
    n = p.shape[-1]
    while n > 1:
        h = n // 2
        p[..., :h] = p[..., :h] + p[..., n - h:n]
        n -= h
    return p[..., 0]


def rsqrt(x):
    """csl/lib/fmath.csl, any shape"""
    x = np.asarray(x, F32)
    y = (np.uint32(0x5F3759DF) - (x.view(U32) >> np.uint32(1))).view(F32)
    half = x * F32(0.5)
    for _ in range(4): y = y * (F32(1.5) - half * (y * y))
    return y


def inverse(x):
    x = np.asarray(x, F32)
    y = (np.uint32(0x7EF311C7) - x.view(U32)).view(F32)
    for _ in range(4): y = y * (F32(2.0) - x * y)
    return y


def line_sum(coll, parts, offsets):
    """The root's f32 sum of a reduce line of framework/gen/collectives.py. parts [participants, ...]; offsets[p] = offset of participant p on the line."""
    from framework.gen.collectives import reduction_feeds
    feeds = reduction_feeds(coll)
    own = {o: parts[p] for p, o in enumerate(offsets)}
    done = {}

    def value(o):                                               # iterative would be longer; the recursion is as deep as a chain
        y = own.get(o)
        for k in ("acc", "fwd"):
            if k in feeds[o]:
                v = done.pop(feeds[o][k]) if feeds[o][k] in done else value(feeds[o][k])
                y = v if y is None else y + v
        return y
    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    return value(coll.root)


def exps_any(x):
    """2^x, n rounded to even, x cut at -126 below (the vector form of csl/scores.csl)"""
    return exps(x)


def exps(x):
    """2^x of numbers <= 0, n rounded to even (models/inkling2_mini/csl/mixing.csl)"""
    x = np.maximum(np.asarray(x, F32), F32(-126))
    n = np.rint(x).astype(np.int64)
    return _poly(x - n.astype(F32), n)


def _poly(f, n):
    p = f * F32(0.0551716610789299)
    for c in (0.2426111251115799, 0.6932609677314758): p = (p + F32(c)) * f
    p = np.asarray(p + F32(0.9999280571937561), F32)
    return (p.view(np.int32).astype(np.int64) + (n << 23)).astype(np.int32).view(F32)


def keys(z):
    """values that carry their index in the low 7 mantissa bits (csl/lib/top8.csl)"""
    z = np.asarray(z, F32)
    return ((z.view(U32) & U32(0xFFFFFF80)) | (127 - np.arange(len(z))).astype(U32)).view(F32)


def top8(z):
    """csl/lib/top8.csl: the indices of the 8 largest of 128, in order; the low 7 mantissa bits of a value do not count, the lower index wins a tie (of positive values)"""
    return np.argsort(-keys(z), kind="stable")[:8]


def tanh16(y, kf):
    """csl/lib/tanh16.csl: -tanh(kf y), f32 in and out"""
    with np.errstate(over="ignore"): h = np.asarray(y, F32).astype(F16) * F16(kf)
    h = np.maximum(-np.maximum(h, F16(-4)), F16(-4))
    z = h * h
    a = z * F16(0.08132155) + F16(0.99878349)
    b = (z * F16(-0.00634682) + F16(-0.41148709)) * z + F16(-1)
    i = (~b.view(np.uint16) + np.uint16(0xF775)).astype(np.uint16).view(F16)
    for _ in range(2): i = i * (i * b + F16(2))
    return (h * (a * i)).astype(F32)
