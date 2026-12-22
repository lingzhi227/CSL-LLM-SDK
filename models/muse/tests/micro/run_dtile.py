"""The drafter's tile kernel (csl/dtile.csl) against its twin, bit for bit, and cycles per step.   sh models/muse/tools/micro.sh NODE dtile"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.gen import draft_pack as dp                             # noqa: E402
from models.muse.host.device import Device                               # noqa: E402
from models.muse.ref import draft_engine as ref                          # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--mode", default="sim"); p.add_argument("--artifact"); p.add_argument("--rounds", type=int, default=2)
a = p.parse_args()
F32, F16, U32, U16 = np.float32, np.float16, np.uint32, np.uint16
bits = lambda v: np.ascontiguousarray(v).view(U32)
dev = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode, 1)
rng = np.random.default_rng(3)
bad = 0
# name, kind, inputs, outputs, block, positions, K-quant blocks with mins, outputs with mins
CASES = (("gate | up", 4, 32, 48, 32, 6, 1, 48), ("down", 6, 24, 64, 16, 6, 0, 0), ("q | k | v", 7, 64, 24, 16, 9, 2, 16), ("o", 4, 8, 64, 8, 6, 1, 64), ("source", 4, 32, 32, 32, 6, 1, 32), ("vocabulary", 5, 32, 48, 32, 5, 1, 48))
try:
    dev.launch("f_init")
    for name, kind, ni, no, size, P, nm, mo in CASES:
        for r in range(a.rounds):
            b = np.full(no, kind) if kind < 7 else np.r_[np.full(16, 4), np.full(8, 6)]
            c = np.stack([rng.integers(-2 ** (k - 1), 2 ** (k - 1), ni) for k in b], 1)[None, None].astype(np.int8)
            nb = -(-ni // size)
            s = np.exp(rng.uniform(np.log(1e-3), np.log(8.0), (1, 1, nb, no))).astype(F16)
            if kind == 7: s[:, :, 1::2, :16] = s[:, :, ::2, :16]
            m = None
            if nm: m = rng.normal(0, 40.0, (1, 1, nm, no)).astype(F16); m[..., mo:] = 0
            t = dp.Tile(c, b, size, s, m)
            x = (rng.normal(0, 1.0, (P, ni)) * (1, 80)[r] / 1024).astype(F16)
            sums = x.astype(F32).reshape(P, max(nm, 1), -1).sum(-1).astype(F16) if nm else np.zeros((P, 1), F16)
            w = t.words()[0, 0]
            nc = len(w) - (no * nb + mo * nm if kind < 7 else 96)
            xs = np.zeros((12, 66), F16); xs[:P, :ni] = x; xs[:P, 64:64 + sums.shape[1]] = sums
            dev.put("w", bits(np.r_[w, np.zeros(1024 - len(w), U16)]), 0, 0, 1, 1)
            dev.put("xs", bits(xs), 0, 0, 1, 1)
            cfg = [kind, ni * no, size, no, nb, nc, 66, P, nc + (no * nb if kind < 7 else 32), nm, mo, ni - size * (nb - 1)]
            dev.put("cfg", np.array(cfg, U32), 0, 0, 1, 1)
            dev.launch("f_run")
            got_t = dev.get("tile", 0, 0, 1, 1, ni * no // 2, U16)[0, 0]
            out = dev.get("out", 0, 0, 1, 1, 768)[0, 0].reshape(12, 64)
            tm = dev.get("tm", 0, 0, 1, 1, 4, U32)[0, 0].astype(int)
            e = ref.tile_sums(np.zeros((1, 1, P, no), F32), t, x[None, None], sums[None, None])[0, 0]
            # the twin of one tile keeps y's order [P, O]; the kernel puts a position every 64 sums
            d = int((got_t != t.decoded().reshape(-1).view(U16)).sum()), int((bits(out[:P, :no]) != bits(e)).sum())
            bad += sum(d)
        n = ni * no
        print(f"{name:11} {ni:2} x {no:2}, {len(w):4} words: wrong tile / sums {d[0]} / {d[1]}; decode {tm[1] - tm[0]} cycles ({(tm[1] - tm[0]) / n:.2f} per weight), sums of {P} positions {tm[3] - tm[2]} ({(tm[3] - tm[2]) / n / P:.2f} per product)")
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values")
sys.exit(bad != 0)
