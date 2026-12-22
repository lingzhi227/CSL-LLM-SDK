"""Bit-exact twin of csl/sig16.csl."""
import numpy as np

f16 = np.float16
C0, C1, C2, C3 = f16(2048), f16(1420), f16(496.25), f16(114.4375)


def sigma(x, up=False):
    """x: f16 array -> f16 array, sigma(x); up: 2^11 sigma(x)"""
    x = np.asarray(x, f16)
    with np.errstate(over="ignore"):
        y = np.maximum(f16(np.abs(x) * f16(-1.4426950408889634)), f16(-24))
        n = np.rint(y).astype(np.int16)
        f = f16(y - n.astype(f16))
        p = f16(f16(f * C3) + C2)
        p = f16(f16(p * f) + C1)
        p = f16(f16(p * f) + C0)
        q = (p.view(np.int16) + (n << 10)).astype(np.int16).view(f16)
        p = f16(q * f16(2.0 ** -11))
        d = f16(p + f16(1))
        r = f16(f16(d * f16(-0.47058823529411764)) + f16(1.4117647058823528))
        for _ in range(2): r = f16(r * f16(f16(2) - f16(d * r)))
        return f16(r * np.where(x > 0, f16(2048 if up else 1), q if up else p))
