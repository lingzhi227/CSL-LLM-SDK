"""Bit-exact numpy emulation of csl/lib/vecmath.csl.

Each function performs the same IEEE float32 operations in the same order as the
CSL module (numpy float32 arithmetic rounds to nearest even like the PE; `_ftz`
flushes denormals like the PE). Tests compare device output with these functions
exactly, and these functions with the original scalar semantics
(ref/mlp_slice.py: qwen_math.csl port) within a stated tolerance.
"""
import numpy as np

F32 = np.float32
LOG2E = F32(1.4426950408889634)
C = [F32(c) for c in (1.0, 0.6931471805599453, 0.2402265069591007, 0.05550410866482158,
                      0.009618129107628477, 0.0013333558146428443)]
TINY = F32(2.0 ** -126)


def _ftz(x):
    x = np.asarray(x, F32)
    return np.where(np.abs(x) < TINY, F32(0.0) * np.sign(x), x).astype(F32)


def round_bf16(x):
    """Veltkamp split: p = x * (2^16 + 1); x := p - (p - x)  (= RNE to bf16)."""
    x = _ftz(x)
    p = _ftz(x * F32(65537.0))
    t = _ftz(p - x)
    return _ftz(p - t)


def absmax(x):
    return F32(np.max(np.abs(np.asarray(x, F32)))) if np.size(x) else F32(0.0)


def exp_neg_abs(g):
    g = np.asarray(g, F32)
    f = _ftz(np.abs(g) * -LOG2E)
    f = np.maximum(f, F32(-125.0)).astype(F32)
    n = np.rint(f).astype(np.int64)                       # fs2xp16: round to nearest even
    n = np.clip(n, -32768, 32767)
    f = _ftz(f - n.astype(F32))
    e = _ftz(f * C[5])
    for k in (4, 3, 2, 1):
        e = _ftz(_ftz(e + C[k]) * f)
    e = _ftz(e + C[0])
    bits = e.view(np.uint32).astype(np.int64)
    hi = (((bits >> 16) + ((n << 7) & 0xFFFF)) & 0xFFFF)
    return ((hi << 16) | (bits & 0xFFFF)).astype(np.uint32).view(F32)


def recip_one_plus_e(e):
    d = _ftz(np.asarray(e, F32) + F32(1.0))
    r = _ftz(_ftz(d * F32(-0.47058823529411764)) + F32(1.411764705882353))
    for _ in range(3):
        w = _ftz(d * r)
        w = _ftz(F32(2.0) - w)
        r = _ftz(r * w)
    return r


def silu_mul(gate, up):
    """Returns (p, max|p|) exactly as vecmath.silu_mul (gate/up are raw f32 sums)."""
    g = round_bf16(gate)
    u = round_bf16(up)
    e = exp_neg_abs(g)
    r = recip_one_plus_e(e)
    gp = np.maximum(g, F32(0.0)).astype(F32)
    w = _ftz(g - gp)
    w = _ftz(w * e)
    w = _ftz(w + gp)
    p = round_bf16(_ftz(w * r))
    p = round_bf16(_ftz(p * u))
    return p, absmax(p)
