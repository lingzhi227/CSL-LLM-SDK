"""csl/rscan.csl on one PE against numpy, bit for bit, by default at the production size (17 slots, 64 pages, 6 applications, 2 tables); cycles.

    python3 framework/tools/sim.py micro rscan --node NODE --model models/inkling2_mini [--params S:5,P:8,APPS:2,LA:1 -- --S 5 --P 8 --apps 2 --la 1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F16, F32, differ                           # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); p.add_argument("--S", type=int, default=17); p.add_argument("--P", type=int, default=64); p.add_argument("--apps", type=int, default=6); p.add_argument("--la", type=int, default=2)
p.add_argument("--trace", action="store_true"); p.add_argument("--rounds", type=int, default=12)
a = p.parse_args()
S, P, A, bad = a.S, a.P, a.apps, 0
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(3)
u32 = lambda v: np.r_[np.ascontiguousarray(v, F16).reshape(-1), np.zeros(v.size % 2, F16)].view(np.uint32)
mac = lambda T, x: np.add.accumulate(np.concatenate([np.zeros((1, T.shape[1]), F32), T.astype(F32) * x.astype(F32)[:, None]]), 0, dtype=F32)[-1]         # sum over i of T[i] x[i], in order
try:
    dev.launch("f_init")
    K, V = rng.normal(0, 2, (A, 16, S)).astype(F16), rng.normal(0, 2, (A, S, 16)).astype(F16)
    put = lambda s, v: dev.put(s, u32(v), 0, 0, 1, 1)
    table = rng.normal(0, .5, (a.la, 2, P * S)).astype(F16)                                   # [layer][row][distance]
    n = np.arange(2 * S - 1)
    put("w", np.concatenate([table[l][:, d + P * ((S - 1 - n) % S)].reshape(-1) for l in range(a.la) for d in range(P)] + [np.r_[K[a].reshape(-1), V[a].reshape(-1)] for a in range(A)]))
    for r in range(a.rounds):
        ctl = [int(rng.integers(v)) for v in (A, S, P, S, S + 1, a.la)] if r else [A - 1, S - 1, P - 1, S - 1, 1, a.la - 1]                     # (the first one: the last entry of everything)
        app, slot, d0, newest, nh, l = ctl
        q, kn, vn, rel = rng.normal(0, 3, (3, 16)).astype(F16), rng.normal(0, 1, 16).astype(F16), rng.normal(0, 1, 16).astype(F16), rng.normal(0, 3, (3, 2)).astype(F16)
        w, g = np.abs(rng.normal(0, 9, (3, S))).astype(F16), np.exp2(rng.integers(-60, 60, 3)).astype(F32)
        seg = np.concatenate([q.reshape(3, 4, 4), kn.reshape(1, 4, 4), vn.reshape(1, 4, 4)]).transpose(1, 0, 2)
        put("pkt", seg); put("rel", rel); put("wts", np.concatenate([np.r_[g[h:h + 1].view(F16), w[h], np.zeros(S % 2, F16)] for h in range(3)]))
        dev.put("ctl", np.array(ctl, np.uint32), 0, 0, 1, 1)
        dev.launch("f_run")
        K[app][:, slot], V[app][slot] = kn, vn
        dist = d0 + P * ((newest - np.arange(S)) % S)
        T = np.stack([mac(K[app], q[h]) for h in range(3)]); B = np.stack([mac(table[l][:, dist], rel[h]) for h in range(3)]); X = np.stack([mac(V[app], w[h]) * g[h] for h in range(3)])
        B[:, [(newest + 1 + i) % S for i in range(nh)]] = -1000
        tb, acc = dev.get("tb", 0, 0, 1, 1, 6 * S)[0, 0].reshape(3, 2, S), dev.get("acc", 0, 0, 1, 1, 48)[0, 0].reshape(3, 16)
        d = [differ(tb[:, 0], T), differ(tb[:, 1], B), differ(acc, X)]
        bad += sum(d)
        print(r, "differ T, B, acc:", d, "hidden", nh, "cycles store, scores, bias, values:", np.diff(dev.get("tm", 0, 0, 1, 1, 5, np.uint32)[0, 0].astype(int)).tolist())
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
