"""Rotary embedding of the window layers: the official f32 frequencies (pairs (d, d + 64), theta 500,000), and the device's cos / sin (framework/csl/lib/rope_math.csl) op by op. numpy.

INV_FREQ_BITS holds torch's f32 values bit for bit (a numpy power in f32 does not round as torch's does):   python3 models/muse/ref/rope.py [--torch]   compares them and the device's cos, sin for every position
"""
import sys
from pathlib import Path

import numpy as np

F32 = np.float32
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen.rope_consts import VALUES                # noqa: E402

THETA, HALF, POSITIONS = 500000.0, 64, 131072
INV_FREQ_BITS = (0x3F800000, 0x3F508AC1, 0x3F29E1C6, 0x3F0A6384, 0x3EE177BC, 0x3EB7AB7D, 0x3E959EE3, 0x3E73C461, 0x3E4693B0, 0x3E21C3A0, 0x3E03C6A0, 0x3DD6B19C,
                 0x3DAEE4AD, 0x3D8E7898, 0x3D681E67, 0x3D3D1684, 0x3D1A08C8, 0x3CFAF53F, 0x3CCC6F49, 0x3CA68939, 0x3C87A9C3, 0x3C5D06EC, 0x3C340D6D, 0x3C12AC7F,
                 0x3BEEF74F, 0x3BC2AA76, 0x3B9E9402, 0x3B812E35, 0x3B527720, 0x3B2B72DC, 0x3B0BAA41, 0x3AE38C10, 0x3AB95D21, 0x3A970023, 0x3A7603EA, 0x3A486886,
                 0x3A23418D, 0x3A04FDBF, 0x39D8AC81, 0x39B08199, 0x398FC8F8, 0x396A426F, 0x393ED4F4, 0x391B7475, 0x38FD45C3, 0x38CE51F5, 0x38A8126B, 0x3888EA0F,
                 0x385F10C4, 0x3835B687, 0x381406CB, 0x37F12B80, 0x37C47610, 0x37A00A69, 0x37825F34, 0x37546808, 0x372D07A7, 0x370CF400, 0x36E5A54D, 0x36BB12C7,
                 0x369864A7, 0x367848C2, 0x364A41B0, 0x3624C2FF)

P1, P2, P3, P4, MAGIC, TWO_OVER_PI, S1, S2, S3, C1, C2, C3, CONC = (
    F32(VALUES[k]) for k in ("p1", "p2", "p3", "p4", "magic", "two_over_pi", "s1", "s2", "s3", "c1", "c2", "c3", "conc"))


def cos_sin(t, inv):
    """t: [...] positions, inv: [n] f32 -> cos, sin [..., n] f32, in the device's op order."""
    inv = np.asarray(inv, F32)
    t = np.asarray(t).astype(F32)[..., None]
    rne = lambda x: (x + MAGIC) - MAGIC
    th = inv * t
    kf = rne(th * TWO_OVER_PI)
    r = th - kf * P1
    r = r - kf * P2
    r = r - kf * P3
    r = r - kf * P4
    z = r * r
    ps = ((z * S3 + S2) * z + S1) * z * r
    s = ps + r
    pc = ((z * C3 + C2) * z + C1) * z * z
    c = (F32(1.0) - z * F32(0.5)) + pc
    fl = rne(kf * F32(0.5) - F32(0.25))
    q0 = kf - (fl + fl)
    f2 = rne(fl * F32(0.5) - F32(0.25))
    q1 = fl - (f2 + f2)
    A = (F32(1.0) - q0) * (F32(1.0) - (q1 + q1))
    B = q0 * ((q1 + q1) - F32(1.0))
    return (c * A + s * B) * CONC, (s * A - c * B) * CONC


INV_FREQ = np.array(INV_FREQ_BITS, np.uint32).view(F32)


def main():
    exact = F32(1) / (THETA ** (np.arange(HALF) / HALF)).astype(F32)                # a correctly rounded power, then an f32 division
    if not len(INV_FREQ): print("INV_FREQ_BITS = (" + ", ".join(f"0x{b:08X}" for b in exact.view(np.uint32)) + ")"); return
    print("table = rounded power, f32 division:", bool((INV_FREQ == exact).all()))
    if "--torch" in sys.argv:
        import torch
        inv = 1.0 / (THETA ** (torch.arange(0, 2 * HALF, 2, dtype=torch.float) / (2 * HALF)))
        print("table = torch's:", bool((inv.numpy() == INV_FREQ).all()))
        ang = torch.arange(POSITIONS, dtype=torch.float32)[:, None] * inv[None]
        tc, ts = ang.cos().numpy(), ang.sin().numpy()
    else:
        ang = np.arange(POSITIONS, dtype=F32)[:, None] * INV_FREQ[None]
        tc, ts = np.cos(ang), np.sin(ang)
    a64 = (np.arange(POSITIONS, dtype=F32)[:, None] * INV_FREQ[None]).astype(np.float64)                  # (the official code's f32 angle, then an exact cos)
    dc, ds = cos_sin(np.arange(POSITIONS), INV_FREQ)
    for n, d, o, e in (("cos", dc, tc, np.cos(a64)), ("sin", ds, ts, np.sin(a64))):
        print(f"{n}: every position below {POSITIONS:,}: device against exact {np.abs(d - e).max():.2e}, {'torch' if '--torch' in sys.argv else 'numpy'} f32 against exact {np.abs(o - e).max():.2e}, device against it {np.abs(d - o).max():.2e}")


if __name__ == "__main__": main()
