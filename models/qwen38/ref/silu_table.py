"""SiLU of bf16 inputs as a lookup table (csl/lib/vecmath.csl silu_mul_table).

a = bf16(silu(g)) for every bf16 g, computed with the original scalar semantics
(qwen_math.csl, ported in ref/mlp_slice.py, denormal results flushed like the PE).
Checked exhaustively (tests/test_silu_table.py, host part): outside the table
the original result follows three rules, so the table covers only
|g| in [2^-9, 96) for both signs:

    |g| < 2^-9          a = g / 2   (bf16 bits - 0x80; +-0 when g/2 is below the normal range)
    g >= 96             a = g       (identity already from g >= 8)
    g <= -96            a = -0

Index of bf16 bits h with magnitude m = h & 0x7FFF in [LO, HI):
    (m - LO) + (h >> 15) * SPAN
"""
import functools

import numpy as np

LO, HI = 0x3B00, 0x42C0          # 2^-9 .. 96
SPAN = HI - LO                   # 1984 entries per sign
SIZE = 2 * SPAN                  # 3968 u16 = 7.75 KB
# The wide table (csl/lib/vecmath.csl SILU_LO_WIDE): the same function from 2^-24, so the g / 2 rule
# below 2^-9 comes from the table too (its entries there are bits - 0x80). The device's SiLU then
# needs its out-of-range fix only below 2^-24 (csl/lib/lut.csl); the MLP row ends and the GDN q/k
# row ends use it (15.25 KB). Same values as the narrow table plus its rules: the emulator and
# every reference keep the narrow one.
LO_WIDE = 0x3380
SIZE_WIDE = 2 * (HI - LO_WIDE)   # 7808 u16
F32 = np.float32


def original_bits(h):
    """bf16 bits of bf16(silu(g)) for bf16 bits h, original scalar semantics + flush to zero."""
    from ref import mlp_slice          # late import: mlp_slice imports this module
    g = np.uint32(int(h) << 16).view(F32)
    v = mlp_slice._silu(g)
    if v != 0 and abs(v) < 2.0 ** -126:
        v = F32(0.0) * np.sign(v)
    return int(mlp_slice.bf16(np.array([v], F32)).view(np.uint32)[0] >> 16)


def build_table(lo=LO):
    """Device table for |g| in [lo, 96), both signs: entry (m - lo) + sign * (HI - lo) (a new array)."""
    return _build(lo).copy()


@functools.lru_cache(maxsize=None)
def _build(lo):
    span = HI - lo
    t = np.zeros(2 * span, np.uint32)
    for sign in (0, 1):
        for m in range(lo, HI):
            t[sign * span + (m - lo)] = original_bits((sign << 15) | m)
    return t


def lookup(h, table):
    """bf16 bits of silu for bf16 bits h (array), exactly as the device does it."""
    h = np.asarray(h, np.uint32)
    m = h & 0x7FFF
    neg = (h >> 15) & 1
    inside = (m >= LO) & (m < HI)
    idx = np.where(inside, (m - LO) + neg * SPAN, 0)
    small = m < LO
    half = np.where(m >= 0x0100, h - 0x0080, h & 0x8000)     # g/2 below the normal range flushes to +-0
    big = np.where(neg == 1, 0x8000, h)
    return np.where(inside, table[idx], np.where(small, half, big)).astype(np.uint32)


def silu_mul(gate, up, table):
    """(p, max |p|) as vecmath.silu_mul_table: g, u = bf16(gate), bf16(up); p = bf16(table(g) * u)."""
    from ref import vecmath
    g = vecmath.round_bf16(gate)
    u = vecmath.round_bf16(up)
    a_bits = lookup(g.view(np.uint32) >> 16, table)
    a = (a_bits << 16).astype(np.uint32).view(F32)
    p = vecmath.round_bf16(vecmath._ftz(a * u))
    return p, vecmath.absmax(p)
