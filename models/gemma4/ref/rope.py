"""Rotary embedding of Gemma 4: the official f32 frequencies, and the device's cos / sin (framework/csl/lib/rope_math.csl) op by op.

Official: angle = f32(t) * inv_freq (one f32 product), cos and sin in f32. Window layers: theta 1e4, all 256 dims of a head, pairs (i, i + 128). Full layers: theta 1e6 over 512 dims,
only the first 64 pairs (i, i + 256) rotate. The frequencies are torch's f32 values (inv(full) below gives the formula; python3 ref/rope.py --torch prints the bits and the errors).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.gemma4.gen.rope_consts import VALUES                # noqa: E402

F32 = np.float32
P1, P2, P3, P4, MAGIC, TWO_OVER_PI, S1, S2, S3, C1, C2, C3, CONC = (F32(VALUES[k]) for k in ("p1", "p2", "p3", "p4", "magic", "two_over_pi", "s1", "s2", "s3", "c1", "c2", "c3", "conc"))


def cos_sin(t, inv):
    """t: [...] positions, inv: [n] f32 -> cos, sin [..., n] f32 in the device's op order."""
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


_BITS = Path(__file__).with_name("rope_bits.json")          # f32 bits, written by: python3 ref/rope.py --torch OUT.json


def inv_freq(full: bool) -> np.ndarray:
    """torch's f32 frequencies: 128 (window) or 64 (full) of them"""
    return np.array([int(v, 16) for v in json.loads(_BITS.read_text())["full" if full else "window"]], np.uint32).view(F32)


if __name__ == "__main__" and "--torch" in sys.argv:
    import torch
    from models.gemma4.ref.model import rope as official
    from models.gemma4.config import G
    w = 1.0 / (G.theta ** (torch.arange(0, G.head_dim, 2, dtype=torch.int64).float() / G.head_dim))
    f = 1.0 / (G.full_theta ** (torch.arange(0, G.full_rotated, 2, dtype=torch.int64).float() / G.full_head_dim))
    out = Path(sys.argv[sys.argv.index("--torch") + 1])
    out.write_text(json.dumps({k: [f"{v:08X}" for v in x.numpy().view(np.uint32)] for k, x in (("window", w), ("full", f))}, indent=0))
    t = np.arange(G.max_positions)
    for name, inv in (("window", w), ("full", f)):
        worst = 0.0; wt = 0.0
        a = inv.numpy()
        for k in range(0, len(t), 16384):
            c, s = cos_sin(t[k:k + 16384], a)
            th = t[k:k + 16384].astype(np.float32)[:, None] * a[None]                   # the official angle is this f32 product
            ec, es = np.cos(th.astype(np.float64)), np.sin(th.astype(np.float64))
            worst = max(worst, np.abs(c - ec).max(), np.abs(s - es).max())
            tc, ts = torch.from_numpy(th).cos().numpy(), torch.from_numpy(th).sin().numpy()
            wt = max(wt, np.abs(tc - ec).max(), np.abs(ts - es).max())
        print(name, f"positions 0 .. {len(t) - 1}: device against exact {worst:.2e}, torch's f32 against exact {wt:.2e}")
