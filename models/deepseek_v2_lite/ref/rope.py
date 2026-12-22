"""YaRN rotary embedding of DeepSeek-V2-Lite: the official f32 frequencies, and the device's cos / sin (framework/csl/lib/rope_math.csl) op by op. numpy.

INV_FREQ_BITS holds torch's f32 values bit for bit (python3 ref/rope.py --torch prints and checks them), because a numpy power need not round as torch's does.
"""
import sys
from pathlib import Path

import numpy as np

F32 = np.float32
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v2_lite.gen.rope_consts import VALUES                # noqa: E402

INV_FREQ_BITS = (0x3F800000, 0x3F3FF911, 0x3F0FF59A, 0x3ED7E89B, 0x3EA1E89B, 0x3E72D423, 0x3E361887, 0x3E088D77,
                 0x3DCCCCCD, 0x3D99940D, 0x3D6655C2, 0x3D1FC5BA, 0x3CDC321B, 0x3C968DC3, 0x3C4BF283, 0x3C088D77,
                 0x3BB43959, 0x3B697066, 0x3B136A16, 0x3AB3A2CD, 0x3A4F3E37, 0x39D99312, 0x393A7753, 0x380BD471,
                 0x37D1B717, 0x379D43A3, 0x376BDCF0, 0x3730DF51, 0x3704A2B3, 0x36C6ECDD, 0x36952C42, 0x365FBA4F)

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

if __name__ == "__main__" and "--torch" in sys.argv:
    import torch
    from models.deepseek_v2_lite.config import DSV2LITE as C
    from models.deepseek_v2_lite.ref.model import inv_freq
    inv = inv_freq()
    bits = inv.numpy().view(np.uint32)
    print("INV_FREQ_BITS = (" + ", ".join(f"0x{b:08X}" for b in bits) + ")")
    print("table in this file is torch's:", bool(len(bits) == len(INV_FREQ_BITS) and (bits == np.array(INV_FREQ_BITS, np.uint32)).all()))
    t = torch.arange(C.max_positions, dtype=torch.float32)
    ang = t[:, None] * inv[None]
    dc, ds = cos_sin(np.arange(C.max_positions), inv.numpy())
    a64 = ang.double()
    for n, dv, tv, ev in (("cos", dc, ang.cos().numpy(), a64.cos().numpy()), ("sin", ds, ang.sin().numpy(), a64.sin().numpy())):
        print(n, "device vs exact", float(np.abs(dv - ev).max()), " torch f32 vs exact", float(np.abs(tv - ev).max()), " device vs torch", float(np.abs(dv - tv).max()))
