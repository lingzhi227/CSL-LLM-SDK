"""Constants of framework/csl/lib/rope_math.csl: one source for the layout generators (as CSL literals) and ref/rope.py. No numpy here.
pi/2 is split into three parts of 6 significant bits and an f32 remainder (Cody-Waite): k times a part is exact for k < 2^18, so the angles are good to position 262,143 (the
model's limit; the GPT-OSS constants, with 7 bits, stop at 131,071)."""
import math
import struct
from decimal import Decimal, getcontext


def f32(x) -> float: return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def pio2_parts(bits=6):
    getcontext().prec = 80
    rest = Decimal("1.570796326794896619231321691639751442098584699687552910487472296153908203143104")
    parts = []
    for _ in range(3):
        q = Decimal(2) ** (math.floor(math.log2(abs(float(rest)))) - (bits - 1))
        p = (rest / q).to_integral_value(rounding="ROUND_HALF_EVEN") * q
        assert f32(p) == float(p)
        parts.append(float(p))
        rest -= p
    return parts + [f32(rest)]


VALUES = dict(zip(("p1", "p2", "p3", "p4"), pio2_parts()))
VALUES.update(two_over_pi=f32(2 / math.pi), magic=12582912.0, s1=f32(-1.6666654611e-1), s2=f32(8.3321608736e-3),
              s3=f32(-1.9515295891e-4), c1=f32(4.166664568298827e-2), c2=f32(-1.388731625493765e-3), c3=f32(2.443315711809948e-5), conc=1.0)
CONSTS = {k: repr(v) for k, v in VALUES.items()}
