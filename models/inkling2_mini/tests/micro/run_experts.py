"""The expert kernels of a cell against numpy, bit for bit, and their cycles.

    python3 framework/tools/sim.py micro experts --node NODE --model models/inkling2_mini [--params FMT:8 -- --fmt 8]             simulator, one PE
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F16, F32, bits, differ                     # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.gen import formats as fm                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--mode", default="sim"); p.add_argument("--artifact"); p.add_argument("--size", default="1x1"); p.add_argument("--rounds", type=int, default=3); p.add_argument("--fmt", type=int, default=4)
a = p.parse_args()
W, H = (int(v) for v in a.size.split("x"))
out = a.artifact if a.mode == "hw" else Path(a.dir) / "out"
fmt = a.fmt
dev = Device(out, a.mode, 1)
rng = np.random.default_rng(1)
EX, P = 16, (H, W)
E = fm.Nvfp4 if fmt == 4 else fm.Mxfp8
A = E.random(rng, (*P, EX), 8, 16)                                    # [.., expert][output][input]
B = E.random(rng, (*P, EX), 16, 4)
w = np.concatenate([E.pack_a(A).reshape(*P, -1), E.pack_b(B).reshape(*P, -1)], -1)
bad = 0
try:
    dev.launch("f_init")
    dev.put("w", bits(w).view(np.uint32), 0, 0, W, H)
    for n in range(a.rounds):
        ids = np.stack([rng.permutation(EX)[:8] for _ in range(W * H)]).reshape(*P, 8)
        xs, ps = rng.normal(0, 2 * 64, (*P, 16)).astype(F16), rng.normal(0, 2, (*P, 32)).astype(F16)
        if n == 1: xs = (xs * F16(1e-3)).astype(F16)
        for s, v in (("ids", ids.astype(np.uint8)), ("xs", xs), ("ps", ps)): dev.put(s, v.reshape(H, W, -1).view(np.uint32), 0, 0, W, H)
        dev.launch("f_run")
        acc, o, tm = dev.get("acc", 0, 0, W, H, 64), dev.get("out", 0, 0, W, H, 16), dev.get("tm", 0, 0, W, H, 8, np.uint32).astype(int)
        for y in range(H):
            for x in range(W):
                ta, sa = E.tile_a({k: v[y, x][ids[y, x]] for k, v in A.items()})                        # [input][e][o], scales [e][o]
                e1 = E.scaled_a(fm.products16(ta.reshape(16, 64), xs[y, x]), sa.reshape(64))
                tb = E.tile_b({k: v[y, x][ids[y, x]] for k, v in B.items()})
                e2 = fm.products(tb.reshape(32, 16), ps[y, x])
                d = differ(e1, acc[y, x]), differ(e2, o[y, x])
                bad += sum(d)
                if sum(d): print("round", n, "PE", x, y, "differ: A", d[0], "B", d[1])
    d = np.median(np.diff(tm[..., [0, 6, 1, 2, 3, 4, 5]], axis=-1), axis=(0, 1)).astype(int)
    print("cycles", dict(zip(("expand 4 of A", "the others", "products A", "scale A", "expand B", "products B"), d.tolist())), "| A", int(d[:4].sum()), "B", int(d[4:].sum()))
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values", f"{a.rounds} rounds on {W} x {H} PEs, format {fmt}")
sys.exit(bad != 0)
