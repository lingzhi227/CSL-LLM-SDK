"""The cell's kernels (csl/slices.csl) on a few PEs against numpy, and their cycles. On the CS-3 it shows that the hardware computes with subnormal f16 numbers as the simulator does.

    python3 framework/tools/sim.py micro cell --node NODE --model models/gemma4             simulator, one PE
    ... --mode hw --artifact A --size 8x4 --rounds 100                                      CS-3 (framework/tools/alcf_job.py)
"""
import argparse
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.host.device import Device                         # noqa: E402
p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--mode", default="sim"); p.add_argument("--artifact"); p.add_argument("--size", default="1x1"); p.add_argument("--rounds", type=int, default=3)
a = p.parse_args()
W, H = (int(v) for v in a.size.split("x"))
F32, F16, U32 = np.float32, np.float16, np.uint32
bits = lambda v: np.ascontiguousarray(v).view(U32)
dev = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode, 1)
rng = np.random.default_rng(1)
SL = 19
P = (H, W)
ca, cb = rng.integers(-8, 8, (*P, SL, 8, 16)), rng.integers(-8, 8, (*P, SL, 8, 8))                       # [slice][output][input], [slice][output r][channel]
sa = np.exp(rng.uniform(np.log(5e-5), np.log(0.06), (*P, SL, 8))).astype(F16 if False else F32)
sa, sb = (sa * F32(2 ** 20)).astype(F16), rng.uniform(1e-4, 0.1, (*P, SL, 8)).astype(F16)                 # A steps times 2^20
nib = lambda c: ((c[..., 0] & 15) << 12 | (c[..., 1] & 15) << 8 | (c[..., 2] & 15) << 4 | (c[..., 3] & 15)).astype(np.uint16)
wa = np.concatenate([nib((ca + 8).reshape(*P, SL, 8, 4, 4).swapaxes(-3, -2)).reshape(*P, SL, 32), sa.view(np.uint16)], -1)
wb = np.concatenate([nib(np.moveaxis(cb.reshape(*P, SL, 8, 4, 2), (-1, -3, -2), (-3, -2, -1))).reshape(*P, SL, 16), sb.view(np.uint16)], -1)
w = np.concatenate([wa.reshape(*P, -1), wb.reshape(*P, -1)], -1)
bad, worst = 0, 0.0
try:
    dev.launch("f_init")
    dev.put("w", bits(w), 0, 0, W, H)
    for n in range(a.rounds):
        ids = np.stack([rng.permutation(16)[:8] for _ in range(W * H)]).reshape(*P, 8)
        xs, ps = rng.normal(0, 2, (*P, 16)).astype(F16), rng.normal(0, 2, (*P, 32)).astype(F16)
        if n == 1: xs = (xs * F16(1e-3)).astype(F16)                                                      # small inputs: products far below the smallest f16
        for s, v in (("ids", ids.astype(np.uint8)), ("xs", xs), ("ps", ps)): dev.put(s, bits(v), 0, 0, W, H)
        dev.launch("f_run")
        acc, out, tm = dev.get("acc", 0, 0, W, H, 64), dev.get("out", 0, 0, W, H, 8), dev.get("tm", 0, 0, W, H, 12, U32).astype(int)
        take = lambda v, i: np.take_along_axis(v, i.reshape(*P, 4, *([1] * (v.ndim - 3))), 2)
        sums = lambda c, s, start: None
        f = xs.astype(F32)
        for h in (8, 4, 2): f[..., :h] = f[..., :h] + f[..., h:2 * h]
        start = ((f[..., 0] + f[..., 1]) * F32(-2.0 ** -17))[..., None, None]

        def phase_a(c, s, y):
            for i in range(16): y = (y + c[..., i].astype(F32) * F32(2 ** -20) * xs[..., None, None, i].astype(F32)).astype(F32)
            return y * s.astype(F32)
        c4, s4 = take(ca, 3 + ids[..., :4]), take(sa, 3 + ids[..., :4])
        e1 = phase_a(c4 + 8, s4, np.broadcast_to(start, (*P, 4, 8)).astype(F32))
        e2 = phase_a(ca[:, :, 3:7], sa[:, :, 3:7], np.zeros((*P, 4, 8), F32))
        exact = np.einsum("yxeoi,yxi->yxeo", c4.astype(float), xs.astype(float)) * s4.astype(float) * 2.0 ** -20
        worst = max(worst, float(np.sqrt(((e1 - exact) ** 2).sum() / (exact ** 2).sum())))
        b4, t4 = take(cb, 3 + ids[..., 4:]), take(sb, 3 + ids[..., 4:])
        wt = (b4.astype(F32) * t4[..., None].astype(F32)).astype(F16)                                      # [e][r][c]
        o = np.zeros((*P, 8), F32)
        for k in range(4):
            for e in range(4):
                for c in range(2): o = (o + wt[:, :, e, :, 2 * k + c].astype(F32) * ps[..., 8 * k + 2 * e + c, None].astype(F32)).astype(F32)
        d = [int((bits(u.reshape(*P, -1)) != bits(v)).sum()) for u, v in ((e1, acc[..., :32]), (e2, acc[..., 32:]), (o, out))]
        bad += sum(d)
        if n < 3 or sum(d): print(n, "differ: experts", d[0], "dense", d[1], "B", d[2])
    d = np.median(np.diff(tm[..., :10], axis=-1), axis=(0, 1)).astype(int)
    print("cycles", dict(zip(("start", "copy A", "expand A", "products A", "scale A", "copy B", "expand B", "products B", "expand A, no offset"), d.tolist())), "| A", int(d[1:5].sum()), "B", int(d[5:8].sum()))
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values", f"{a.rounds} rounds on {W} x {H} PEs; relative error of the experts' sums {worst:.1e}")
sys.exit(bad != 0)
