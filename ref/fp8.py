"""numpy reference for FP8 E4M3FN activation quantization (csl/lib/fp8.csl).

Semantics are those of vLLM's dynamic per-128-group W8A8 activation quantization
as pinned by the engine (engine/csl/fp8_activation.csl, VLLM-SOURCE.json):

    m     = max |x| over the group                         (f32)
    s     = f32(max(m, 1e-10)) * f32(0.002232142857142857) (f32 multiply by 1/448,
                                                            not a division by 448)
    q     = f32(x / s)                                     (IEEE f32 division, RNE)
    code  = E4M3FN(q): round to nearest, ties to even, on the E4M3 grid
            (3 mantissa bits, bias 7, subnormals k * 2^-9 below 2^-6);
            |q| >= 448 (also +-inf) saturates to +-448 (code 0x7E / 0xFE);
            the sign is kept, so x = -0 or a tiny negative x gives code 0x80.

The matrix kernel consumes each code as an f16 equal to (E4M3 value) * 2^-8, whose
bits are ((c & 0x7F) << 7) | ((c & 0x80) << 8)  (exact, including subnormals).

Everything here is exact: decoded values and the midpoints between neighbouring
E4M3 values have at most 5 significant bits, so float64 comparisons against an f32
q are exact, and numpy's float32 division is correctly rounded.
"""
import numpy as np

F32 = np.float32
INV448 = F32(0.002232142857142857)   # the f32 constant the engine multiplies by
SCALE_FLOOR = F32(1e-10)
GROUP = 128


# --------------------------------------------------------------- E4M3FN codec
def e4m3_decode(code):
    """Exact float32 value of E4M3FN codes (NaN codes 0x7F / 0xFF are not used)."""
    c = np.asarray(code, np.int64)
    sign = np.where(c & 0x80, -1.0, 1.0)
    e, m = (c >> 3) & 15, c & 7
    mag = np.where(e == 0, m * 2.0 ** -9, (8 + m) * 2.0 ** (e - 10.0))
    return (sign * mag).astype(F32)


MAGS = e4m3_decode(np.arange(127)).astype(np.float64)   # code 0..126, ascending, 0 .. 448
MIDS = (MAGS[:-1] + MAGS[1:]) / 2                       # MIDS[i] between codes i and i+1 (exact)


def e4m3_encode(q):
    """E4M3FN code (uint8) of f32 values q: RNE, saturating, signed zero."""
    q = np.asarray(q, F32)
    if np.isnan(q).any():
        raise ValueError("NaN input")
    sign = ((q.view(np.uint32) >> 24) & 0x80).astype(np.int64)
    mag = np.abs(q).astype(np.float64)
    lo = np.clip(np.searchsorted(MAGS, mag, side="right") - 1, 0, 126)   # largest code <= mag
    mid = MIDS[np.minimum(lo, 125)]
    up = (lo < 126) & ((mag > mid) | ((mag == mid) & (lo % 2 == 1)))   # tie -> even code
    code = np.where(mag >= 448.0, 126, lo + up)
    return (sign | code).astype(np.uint8)


def f16_bits(code):
    """uint16 bits of the kernel operand (E4M3 value * 2^-8) for codes."""
    c = np.asarray(code, np.uint32)
    return (((c & 0x7F) << 7) | ((c & 0x80) << 8)).astype(np.uint16)


# ------------------------------------------------------------ quantization
def absmax(x):
    return F32(np.max(np.abs(np.asarray(x, F32))))


def group_scale(m):
    """Scale of a group with absmax m (f32 multiply by the f32 constant 1/448)."""
    return (np.maximum(np.asarray(m, F32), SCALE_FLOOR) * INV448).astype(F32)


def quantize(x, scale):
    """Codes of x for a given scale: E4M3FN(f32(x / scale))."""
    x = np.asarray(x, F32)
    with np.errstate(over="ignore", divide="ignore"):
        q = (x / F32(scale)).astype(F32)
    return e4m3_encode(q)


def quantize_groups(x, group=GROUP):
    """Dynamic per-group quantization: (codes uint8, scales f32 per group)."""
    g = np.asarray(x, F32).reshape(-1, group)
    s = group_scale(np.abs(g).max(axis=1))
    with np.errstate(over="ignore"):
        q = (g / s[:, None]).astype(F32)
    return e4m3_encode(q).reshape(-1), s


# ----------------------------------------------- model of the device algorithm
# Bit-exact numpy model of csl/lib/fp8.csl quantize_f16 (same ops, same order), so
# the algorithm can be checked on many more inputs than the simulator can run.
# Hardware op semantics assumed (verified in the WSE-3 simulator): @fs2h, @fmulh,
# @fmach round to nearest even with f16 subnormals; @fmachs adds the exact f16 x f16
# product to the f32 operand with one RNE rounding.
RQ_TABLE = np.array([np.float16(2.0 ** -12 / (1 + (i + 0.5) / 64)) for i in range(64)], np.float16)


def _rn32(s64, err):
    """RNE to f32 of the exact value s64 + err, where s64 = fl64(a + b) and err is
    the exact float64 rounding error of that sum (TwoSum)."""
    r = s64.astype(F32)
    r64 = r.astype(np.float64)
    up = np.nextafter(r, F32(np.inf)).astype(np.float64)
    dn = np.nextafter(r, F32(-np.inf)).astype(np.float64)
    r = np.where((s64 - r64 == (up - r64) / 2) & (err > 0), np.nextafter(r, F32(np.inf)), r)
    r = np.where((r64 - s64 == (r64 - dn) / 2) & (err < 0), np.nextafter(r, F32(-np.inf)), r)
    return r.astype(F32)


def _fmachs(acc, h, c):
    a = acc.astype(np.float64)
    p = h.astype(np.float64) * np.float64(c)            # f16 x f16: exact in float64
    s = a + p
    bb = s - a
    return _rn32(s, (a - (s - bb)) + (p - bb))


def quantize_f16_model(x, scale, clamp=True):
    """uint16 f16 operands as computed by csl/lib/fp8.csl quantize_f16 (clamp=True)
    or quantize_group_f16 (clamp=False, valid when scale comes from absmax(x))."""
    x = np.asarray(x, F32)
    sb = int(np.asarray(scale, F32).view(np.uint32))
    J = 131 - ((sb >> 23) & 0xFF)
    f_hi, f_lo = (sb >> 13) & 0x3FF, sb & 0x1FFF
    c1 = np.uint16(0x4C00 | f_hi).view(np.float16)
    s2 = (f_lo + 2) >> 2
    s3 = f_lo - 4 * s2
    c2 = np.float16(s2) * np.float16(2.0 ** -17)
    c3 = np.uint16({0: 0, 1: 0x0020, -1: 0x8020, -2: 0x8040}[s3]).view(np.float16)
    two_k1 = 17 + 2 * (f_hi >> 7)
    thr = np.uint16(two_k1).view(np.float16)
    rq = RQ_TABLE[f_hi >> 4]
    xhi = (x.view(np.uint32) >> 16).astype(np.uint16)
    out = xhi | np.uint16(0x7FFF)
    ax = np.abs(x)
    if J >= 0:
        ab = ax.view(np.uint32)
        hi = (((ab >> 16) + (J << 7) + 0x8000) & 0xFFFF).astype(np.uint32)
        xs = ((hi << 16) | (ab & 0xFFFF)).astype(np.uint32).view(F32)
    else:
        xs = (ax * F32(-(2.0 ** J))).astype(F32)
    with np.errstate(over="ignore", invalid="ignore"):
        q8 = (xs.astype(np.float16) * rq).astype(np.float16)
    if clamp:
        q8 = np.maximum(q8, np.float16(-1.7490234375))
    A = q8.view(np.uint16) & np.uint16(0xFF80)
    m = ((A | np.uint16(0x40)).view(np.float16) * np.float16(-256.0)).astype(np.float16)
    r = _fmachs(_fmachs(xs, m, c1), m, c2)
    P = (((A.astype(np.uint32) << 8) & 0xFFFF).astype(np.uint16) ^ m.view(np.uint16)) & np.uint16(0xFC00)
    if s3 == 0:
        d = _fmachs(r, P.view(np.float16), thr)
    else:
        tc = 0x3800 | ((two_k1 - 16) << 6)
        tc = {1: tc, -1: tc | 0x8000, -2: (tc - 0x400) | 0x8000}[s3]
        V = (m.astype(np.float64) + P.view(np.float16).astype(np.float64)
             * float(np.uint16(tc).view(np.float16))).astype(np.float16)   # exact (<= 8 bits)
        d = _fmachs(r, V, c3)
    up = ((d.view(np.uint32) >> 24) & 0x80).astype(np.uint16)
    return (out & (A + up)).astype(np.uint16)


# ------------------------------------------------------------- self-check
def _encode_scalar_engine(q):
    """Vectorized transcription of engine/csl/fp8_codec.csl encode(): binary search
    for the smallest code >= |q|, then nearest of (code-1, code) with f32
    distances, ties to the even code; |q| >= 448 saturates. Used only to show that
    e4m3_encode() and the engine's scalar codec agree."""
    q = np.asarray(q, F32)
    sign = ((q.view(np.uint32) >> 24) & 0x80).astype(np.int64)
    mag = np.abs(q).astype(F32)
    m32 = MAGS.astype(F32)
    upper = np.minimum(np.searchsorted(m32, mag, side="left"), 126)
    before = np.maximum(upper - 1, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        ld = (mag - m32[before]).astype(F32)
        ud = (m32[upper] - mag).astype(F32)
    pick = (ud < ld) | ((ud == ld) & (upper % 2 == 0))
    code = np.where(upper == 0, 0, np.where(pick, upper, before))
    code = np.where(mag >= F32(448.0), 126, code)
    return (sign | code).astype(np.uint8)


def self_check(seed=0):
    rng = np.random.default_rng(seed)
    codes = np.arange(256)
    codes = codes[(codes & 0x7F) != 0x7F]
    v = e4m3_decode(codes)
    assert np.array_equal(e4m3_encode(v), codes.astype(np.uint8))                # round trip
    assert np.array_equal(f16_bits(codes).view(np.float16).astype(F32), (v * F32(2.0 ** -8)).astype(F32))
    # midpoints and their f32 neighbours, saturation, zeros, huge / tiny values
    mids = MIDS.astype(F32)
    near = np.concatenate([mids, np.nextafter(mids, F32(0)), np.nextafter(mids, F32(np.inf)),
                           F32([0, 447.99997, 448, 448.00003, 463.99997, 464, 480, 1e30, np.inf, 1e-45, 2.0 ** -149])])
    near = np.concatenate([near, -near])
    rnd = (rng.standard_normal(1 << 20) * 10.0 ** rng.uniform(-14, 4, 1 << 20)).astype(F32)
    bits = rng.integers(0, 1 << 32, 1 << 20, dtype=np.uint64).astype(np.uint32)
    bits = bits[(bits & 0x7F800000) != 0x7F800000].view(F32)
    for t in (near, rnd, bits):
        assert np.array_equal(e4m3_encode(t), _encode_scalar_engine(t))
    # tie behaviour spot checks
    assert e4m3_encode(F32(2.0 ** -10)) == 0 and e4m3_encode(F32(3 * 2.0 ** -10)) == 2
    assert e4m3_encode(F32(-2.0 ** -10)) == 0x80 and e4m3_encode(F32(-0.0)) == 0x80
    assert e4m3_encode(F32(464.0)) == 126 and e4m3_encode(F32(-1e30)) == 0xFE
    # device-algorithm model on random groups, values near E4M3 boundaries and ties
    for it in range(64):
        m = F32(10.0 ** rng.uniform(-12, 6))
        s = group_scale(m)
        t = (np.float64(s) * rng.choice(np.concatenate([MIDS, MAGS[1:]]), 4096)).astype(F32)
        t = (t.view(np.int32) + rng.integers(-3, 4, t.size).astype(np.int32)).view(F32)
        t = np.where(rng.random(t.size) < 0.5, -t, t).astype(F32)
        t[:2048] = (rng.uniform(-1, 1, 2048) * m).astype(F32)
        assert np.array_equal(quantize_f16_model(t, s), f16_bits(quantize(t, s)))
        g = t[2048:2048 + 128]
        assert np.array_equal(quantize_f16_model(g, group_scale(absmax(g)), clamp=False),
                              f16_bits(quantize_groups(g)[0]))
    return True


if __name__ == "__main__":
    print("ref.fp8 self-check:", self_check())
