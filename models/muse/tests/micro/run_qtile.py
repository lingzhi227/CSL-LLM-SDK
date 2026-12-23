"""K-quant tiles (csl/qtile.csl) on one or a few PEs against the numpy twin, bit for bit, and cycles per step.   sh models/muse/tools/micro.sh NODE qtile"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.gen import qtile                                        # noqa: E402
from models.muse.host.device import Device                               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--mode", default="sim"); p.add_argument("--artifact"); p.add_argument("--size", default="1x1"); p.add_argument("--rounds", type=int, default=2)
a = p.parse_args()
W, H = (int(v) for v in a.size.split("x"))
F32, F16, U32 = np.float32, np.float16, np.uint32
P = (H, W)
bits = lambda v: np.ascontiguousarray(v).view(U32)
dev = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode, 1)
rng = np.random.default_rng(3)
bad = 0
try:
    dev.launch("f_init")
    for ni, no, name in ((32, 32, "MLP"), (32, 8, "attention q, gate"), (32, 16, "attention k, v"), (8, 32, "attention o")):
        for b in (4, 5, 6):
            n = ni * no
            cycles = []
            for r in range(a.rounds):
                c = rng.integers(-2 ** (b - 1), 2 ** (b - 1), (*P, ni, no))
                nb = 2 if b == 6 and ni > 16 else 1
                s = np.exp(rng.uniform(np.log(1e-3), np.log(8.0), (*P, nb, no))).astype(F16)
                m = rng.normal(0, 4.0, (*P, no)).astype(F16)
                xs = rng.normal(0, 1.5 if r else 30.0, (*P, ni)).astype(F16)
                f = xs.astype(F32).sum(-1) / 32
                mean = f.astype(F16)
                w = qtile.pack_codes(c, b)
                st = np.concatenate([s.reshape(*P, -1), m] if b < 6 else [s.reshape(*P, -1)], -1).view(np.uint16)
                wc, ws = qtile.words(n, b, no, ni)
                assert w.shape[-1] == wc and st.shape[-1] == ws, (w.shape, wc, st.shape, ws)
                full = np.concatenate([w, st], -1)
                full = np.concatenate([full, np.zeros((*P, 768 - full.shape[-1]), np.uint16)], -1)
                x = np.concatenate([xs, np.zeros((*P, 32 - ni), F16), mean[..., None], np.zeros((*P, 1), F16)], -1)
                dev.put("w", bits(full), 0, 0, W, H)
                dev.put("xs", bits(x), 0, 0, W, H)
                dev.put("cfg", np.tile(np.array([ni, no, b, wc | (r & 1) << 16 | (r & 1) << 17], U32), (*P, 1)), 0, 0, W, H)
                dev.launch("f_run")
                t = dev.get("tile", 0, 0, W, H, n // 2, np.uint16)
                out = dev.get("out", 0, 0, W, H, no)
                tm = dev.get("tm", 0, 0, W, H, 4, U32).astype(int)
                e_t = qtile.decoded(c, b).reshape(*P, n).view(np.uint16)
                e = qtile.sums(c, b, s, m, xs, mean)
                d = int((t != e_t).sum()), int((bits(out) != bits(e.astype(F32))).sum())
                bad += sum(d)
                assert not any(d), (name, b, r, d)
                cycles.append(np.median(np.diff(tm, axis=-1), axis=(0, 1)).astype(int))
            cyc = cycles[0]
            print(f"{name:18} {ni:2} x {no:2}, {b} bits, {wc + ws:4} words: wrong tile / sums {d[0]} / {d[1]}; decode {cyc[0]} cycles ({cyc[0] / n:.2f} per weight; {cycles[1][0]} for the head), registers {cyc[1]}, sums {cyc[2]} ({cyc[2] / n:.2f})")
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values")
sys.exit(bad != 0)
