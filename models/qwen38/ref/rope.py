"""cos/sin of the partial rotary embedding computed on the band PEs from the position (WSE-3 f32
vector ops, csl/attn/rope_math.csl), emulated op by op in numpy f32 with flush-to-zero.

Model path (Transformers Qwen3_5TextRotaryEmbedding, rope_theta 1e7, partial_rotary_factor 0.25):
inv_freq[i] = f32(1 / 1e7^(2i/64)), i = 0..31 (model constants, host-loaded once); per position t:
theta = f32(inv_freq · t); cos, sin = f32 cos/sin(theta); then .to(bf16).

Device, per RoPE row end (16 frequencies of its dim slice):
  theta = inv · t                                   (the same single f32 product as torch)
  k     = rne(theta · 2/pi)                         (magic-number add/sub; k <= 83,443 at t = 131,071)
  r     = theta − k·P1 − k·P2 − k·P3 − k·P4         (Cody–Waite: P1..P3 7 significant bits each,
                                                     so k·Pi and the first three differences are exact
                                                     for k < 2^17, i.e. every t < 131,072)
  s, c  = sin r, cos r on [−pi/4, pi/4]             (Cephes sinf/cosf polynomials, f32 Horner)
  q     = k mod 4 from two exact floor steps; A = (1 − q0)(1 − 2 q1), B = q0 (2 q1 − 1)
  cos   = c·A + s·B, sin = s·A − c·B                (exact: A, B ∈ {−1, 0, 1})
  bf16 RNE (Veltkamp split, as band_math), then the band's 32-vectors [cos, cos], [−sin, sin].
"""
from __future__ import annotations

import numpy as np

F32 = np.float32
MAGIC = F32(12582912.0)                 # 1.5 · 2^23: (x + M) − M = rne(x) for |x| < 2^22
TWO_OVER_PI = F32(2.0 / np.pi)
SPLIT = F32(65537.0)                    # bf16 Veltkamp split (2^16 + 1)
T_MAX = 131072                          # positions covered exactly by the reduction (k < 2^17)
PART_BITS = 7


def _pio2_parts():
    # pi/2 to 60 digits
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    pio2 = Decimal("1.570796326794896619231321691639751442098584699687552910487472296153908203143104")
    parts = []
    rest = pio2
    for _ in range(3):
        e = int(np.floor(np.log2(abs(float(rest)))))
        q = Decimal(2) ** (e - PART_BITS + 1)           # PART_BITS significant bits
        p = (rest / q).to_integral_value(rounding="ROUND_HALF_EVEN") * q
        parts.append(F32(float(p)))
        assert float(F32(float(p))) == float(p)
        rest -= p
    parts.append(F32(float(rest)))
    return parts


P1, P2, P3, P4 = _pio2_parts()
S1, S2, S3 = F32(-1.6666654611e-1), F32(8.3321608736e-3), F32(-1.9515295891e-4)
C1, C2, C3 = F32(4.166664568298827e-2), F32(-1.388731625493765e-3), F32(2.443315711809948e-5)


def _ftz(x):
    x = np.asarray(x, F32)
    return np.where(np.abs(x) < F32(2.0 ** -126), F32(0.0), x).astype(F32)


def mul(a, b):
    return _ftz(np.multiply(F32(a) if np.isscalar(a) else a, b, dtype=F32))


def add(a, b):
    return _ftz(np.add(a, b, dtype=F32))


def sub(a, b):
    return _ftz(np.subtract(a, b, dtype=F32))


def bf16(x):
    p = mul(x, SPLIT)
    t = sub(p, x)
    return sub(p, t)


def rne(x):
    return sub(add(x, MAGIC), MAGIC)


def floor_half(h):
    """floor(h) for h ∈ ½ℤ, h ≥ 0: rne(h − 1/4)."""
    return rne(sub(h, F32(0.25)))


def device_cos_sin(t, inv, rounded=True):
    """inv: (n,) f32 inverse frequencies; t: position (int). Returns cos, sin (n,) f32 (bf16 values
    when rounded), in the device op order."""
    inv = np.asarray(inv, F32)
    tf = F32(t)
    th = mul(inv, tf)
    kf = rne(mul(th, TWO_OVER_PI))
    r = sub(th, mul(kf, P1))
    r = sub(r, mul(kf, P2))
    r = sub(r, mul(kf, P3))
    r = sub(r, mul(kf, P4))
    z = mul(r, r)
    # sin r = r + r·z·(S1 + z·(S2 + z·S3))
    ps = add(mul(z, S3), S2)
    ps = add(mul(ps, z), S1)
    ps = mul(ps, z)
    ps = mul(ps, r)
    s = add(ps, r)
    # cos r = 1 − z/2 + z²·(C1 + z·(C2 + z·C3))
    pc = add(mul(z, C3), C2)
    pc = add(mul(pc, z), C1)
    pc = mul(pc, z)
    pc = mul(pc, z)
    hz = mul(z, F32(0.5))
    c = add(sub(F32(1.0), hz), pc)
    # quadrant
    fl = floor_half(mul(kf, F32(0.5)))
    q0 = sub(kf, add(fl, fl))
    fl2 = floor_half(mul(fl, F32(0.5)))
    q1 = sub(fl, add(fl2, fl2))
    A = mul(sub(F32(1.0), q0), sub(F32(1.0), add(q1, q1)))
    Bq = mul(q0, sub(add(q1, q1), F32(1.0)))
    cs = add(mul(c, A), mul(s, Bq))
    sn = sub(mul(s, A), mul(c, Bq))
    if rounded:
        cs, sn = bf16(cs), bf16(sn)
    return cs, sn


def band_vectors(cs16, sn16):
    """The band's RoPE inputs from the 16 frequencies of a slice: cos [c, c], sin_signed [−s, s]."""
    return np.concatenate([cs16, cs16]).astype(F32), np.concatenate([-sn16, sn16]).astype(F32)


def table(inv, T):
    """Device cos/sin (bf16 values and the f32 values before rounding) for t = 0 .. T−1."""
    out = {k: np.zeros((T, len(inv)), F32) for k in ("cos", "sin", "cos_f32", "sin_f32")}
    tt = np.arange(T, dtype=F32)[:, None]
    # vectorized over t (the same elementwise ops as device_cos_sin)
    inv = np.asarray(inv, F32)[None, :]
    th = mul(inv, tt)
    kf = rne(mul(th, TWO_OVER_PI))
    r = sub(sub(sub(sub(th, mul(kf, P1)), mul(kf, P2)), mul(kf, P3)), mul(kf, P4))
    z = mul(r, r)
    s = add(mul(mul(add(mul(add(mul(z, S3), S2), z), S1), z), r), r)
    c = add(sub(F32(1.0), mul(z, F32(0.5))), mul(mul(add(mul(add(mul(z, C3), C2), z), C1), z), z))
    fl = floor_half(mul(kf, F32(0.5)))
    q0 = sub(kf, add(fl, fl))
    fl2 = floor_half(mul(fl, F32(0.5)))
    q1 = sub(fl, add(fl2, fl2))
    A = mul(sub(F32(1.0), q0), sub(F32(1.0), add(q1, q1)))
    Bq = mul(q0, sub(add(q1, q1), F32(1.0)))
    out["cos_f32"] = add(mul(c, A), mul(s, Bq))
    out["sin_f32"] = sub(mul(s, A), mul(c, Bq))
    out["cos"], out["sin"] = bf16(out["cos_f32"]), bf16(out["sin_f32"])
    out["theta"] = th
    return out


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", default=str(Path(__file__).resolve().parents[1] / "csl/attn/build/rope/torch_rope_131k.npz"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "tests/result-rope-table.json"))
    a = ap.parse_args()
    z = np.load(a.torch)
    T = int(z["T"])
    inv = z["inv_freq"].astype(F32)
    d = table(inv, T)
    assert np.array_equal(d["theta"], z["freqs"]), "theta differs from torch's freqs"
    th64 = d["theta"].astype(np.float64)
    c64, s64 = np.cos(th64), np.sin(th64)

    def ulps(x, ref):
        x = x.astype(np.float64)
        sp = np.spacing(np.abs(ref).astype(F32)).astype(np.float64)
        return np.abs(x - ref) / sp

    res = dict(T=T, values=int(d["cos"].size), parts=[float(p) for p in (P1, P2, P3, P4)])
    for name, dv, tv, ref in (("cos", d["cos_f32"], z["cos_f32"], c64), ("sin", d["sin_f32"], z["sin_f32"], s64)):
        res[name] = dict(
            device_f32_max_abs_err_vs_f64=float(np.max(np.abs(dv - ref))),
            device_f32_max_ulps_vs_f64=float(np.max(ulps(dv, ref))),
            torch_f32_max_ulps_vs_f64=float(np.max(ulps(tv, ref))),
            device_f32_equals_torch_f32=float(np.mean(dv == tv)),
            bf16_differs_from_torch=int(np.sum(d[name] != z[name])),
            bf16_torch_differs_from_bf16_of_f64=int(np.sum(z[name] != bf16(ref.astype(F32)))),
            bf16_device_differs_from_bf16_of_f64=int(np.sum(d[name] != bf16(ref.astype(F32)))))
        for TT in (4096, 32768, 65536):
            res[name][f"bf16_differs_from_torch_t<{TT}"] = int(np.sum(d[name][:TT] != z[name][:TT]))
    # where they differ: positions, frequencies
    bad = np.argwhere((d["cos"] != z["cos"]) | (d["sin"] != z["sin"]))
    res["differing_entries_first"] = bad[:12].tolist()
    print(json.dumps(res, indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
