"""YaRN rotary embedding of GPT-OSS: the official f32 angles, and the device's cos / sin (csl/lib/rope_math.csl) op by op.

Official (gpt_oss/torch/model.py): angle = f32(t) * inv_freq (one f32 product), cos and sin in f32, times the concentration
0.1 ln 32 + 1. INV_FREQ holds torch's f32 values bit for bit (tools: python3 ref/rope.py --torch), because a
numpy power need not round as torch's does. Checked over all 131,072 positions: device within 1.8e-7 of exact (torch's f32: 1.1e-7).

Device: theta = inv t;  k = rne(theta 2/pi);  r = theta - k pi/2 in four parts (7 significant bits in the first three: exact
for k < 2^17, i.e. every t < 131,072, as inv <= 1);  Cephes polynomials on [-pi/4, pi/4];  quadrant by exact float steps;
times the concentration. All f32.
"""
import sys
from pathlib import Path

import numpy as np

F32 = np.float32
INV_FREQ_BITS = (0x3F800000, 0x3F306535, 0x3EF316A2, 0x3EA77FAA, 0x3E66D3FA, 0x3E1F0CFD, 0x3DDB2F9F, 0x3D970764,
                 0x3D502194, 0x3D01DDD5, 0x3C9E646F, 0x3C3DEC94, 0x3BDEA840, 0x3B7CFE14, 0x3B093803, 0x3A89F778,
                 0x39EF543C, 0x390799B9, 0x3820ADC6, 0x37DD6DFC, 0x37989328, 0x375242FA, 0x3710E12C, 0x36C7A82B,
                 0x3689928C, 0x363D9647, 0x3602A245, 0x35B40668, 0x35781728, 0x352AF200, 0x34EB93EB, 0x34A252D3)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gptoss20b.gen.rope_consts import VALUES                # noqa: E402

P1, P2, P3, P4, MAGIC, TWO_OVER_PI, S1, S2, S3, C1, C2, C3, CONC = (
    F32(VALUES[k]) for k in ("p1", "p2", "p3", "p4", "magic", "two_over_pi", "s1", "s2", "s3", "c1", "c2", "c3", "conc"))


def cos_sin(t, inv):
    """t: [...] positions, inv: [n] f32 -> cos, sin [..., n] f32, concentration included, in the device's op order."""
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

if __name__ == "__main__" and "--torch" in sys.argv:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from config import GPTOSS20B as C
    d, base = C.head_dim, C.rope_theta
    freq = base ** (torch.arange(0, d, 2, dtype=torch.float) / d)
    import math
    half = d / 2
    low = half * math.log(C.rope_original / (C.rope_beta_fast * 2 * math.pi)) / math.log(base)
    high = half * math.log(C.rope_original / (C.rope_beta_slow * 2 * math.pi)) / math.log(base)
    mask = 1 - ((torch.arange(half, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    inv = 1.0 / (C.rope_factor * freq) * (1 - mask) + 1.0 / freq * mask
    bits = inv.numpy().view(np.uint32)
    print("INV_FREQ_BITS = (" + ", ".join(f"0x{b:08X}" for b in bits) + ")")
    t = torch.arange(C.max_positions, dtype=torch.float32)
    ang = t[:, None] * inv[None]
    conc = 0.1 * math.log(C.rope_factor) + 1.0
    tc, ts = (ang.cos() * conc).numpy(), (ang.sin() * conc).numpy()
    dc, ds = cos_sin(np.arange(C.max_positions), inv.numpy())
    a64 = ang.double()
    ec, es = (a64.cos() * conc).numpy(), (a64.sin() * conc).numpy()
    for n, dv, tv, ev in (("cos", dc, tc, ec), ("sin", ds, ts, es)):
        print(n, "device vs exact", float(np.abs(dv - ev).max()), " torch f32 vs exact", float(np.abs(tv - ev).max()),
              " device vs torch", float(np.abs(dv - tv).max()), " equal", float((dv == tv).mean()))
