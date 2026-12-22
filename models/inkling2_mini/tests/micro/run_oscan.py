"""csl/oscan.csl on one PE against numpy, bit for bit, at the production size (576 slots, chunks of 64); cycles.

    python3 framework/tools/sim.py micro oscan --node NODE --model models/inkling2_mini [--params SO:608,CM:32 -- --SO 608 --CM 32]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F16, F32, differ, fmac                     # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); p.add_argument("--SO", type=int, default=576); p.add_argument("--CM", type=int, default=64); p.add_argument("--rounds", type=int, default=10); p.add_argument("--trace", action="store_true")
a = p.parse_args()
SO, CM, bad = a.SO, a.CM, 0
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(3)
mac = lambda T, x: np.add.accumulate(np.concatenate([np.zeros((1, T.shape[1]), F32), T.astype(F32) * x.astype(F32)[:, None]]), 0, dtype=F32)[-1]         # sum over i of T[i] x[i], in order
try:
    dev.launch("f_init")
    K, V = rng.normal(0, 2, (SO, 16)).astype(F16), rng.normal(0, 2, (SO, 16)).astype(F16)                  # [slot][dim]
    put = lambda s, v: dev.put(s, np.ascontiguousarray(v).reshape(-1).view(np.uint32), 0, 0, 1, 1)
    put("kv", np.concatenate([K.reshape(-1, CM, 16).transpose(0, 2, 1).reshape(-1), V.reshape(-1)]))
    acc = np.zeros((3, 16), F32)
    for r in range(a.rounds):
        slot, h, j0, m = (SO - 1, 2, SO - CM, CM) if r == 0 else (SO - CM - 1, 1, 0, CM) if r == 1 else (int(rng.integers(SO)), int(rng.integers(3)), CM * int(rng.integers(SO // CM)), int(rng.integers(1, CM + 1)))
        q, kn, vn = rng.normal(0, 3, (3, 16)).astype(F16), rng.normal(0, 1, 16).astype(F16), rng.normal(0, 1, 16).astype(F16)
        w, g = np.abs(rng.normal(0, 9, CM)).astype(F16), np.exp2(rng.integers(-9, 9, 1)).astype(F32)
        put("pkt", np.concatenate([q.reshape(3, 4, 4), kn.reshape(1, 4, 4), vn.reshape(1, 4, 4)]).transpose(1, 0, 2)); put("wts", np.r_[g.view(F16), w])
        put("ctl", np.array([slot, h, j0, m], np.uint32))
        dev.launch("f_run")
        K[slot], V[slot] = kn, vn
        T = mac(K[j0:j0 + m].T, q[h]); acc[h] = fmac(acc[h], mac(V[j0:j0 + m], w[:m]), g[0])
        d = [differ(dev.get("T", 0, 0, 1, 1, CM)[0, 0][:m], T), differ(dev.get("acc", 0, 0, 1, 1, 48)[0, 0], acc.reshape(-1))]
        bad += sum(d)
        print(r, "slot", slot, "head", h, "chunk", j0, m, "differ T, acc:", d, "cycles store, scores, values:", np.diff(dev.get("tm", 0, 0, 1, 1, 4, np.uint32)[0, 0].astype(int)).tolist())
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
