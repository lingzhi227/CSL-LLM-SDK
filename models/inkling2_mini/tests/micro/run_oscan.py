"""csl/oscan.csl on one PE against its twin, bit for bit, at the production size; cycles.

    python3 framework/tools/sim.py micro oscan --node NODE --model models/inkling2_mini [--params SP:336,PASSES:3 -- --SP 336 --PASSES 3]        (--params SP:576,INT8:0 -- --SP 576 --INT8 0: keys and values in f16)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F16, F32, differ, fmac                     # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.gen.pool_data import pack_old                # noqa: E402
from models.inkling2_mini.ref.pool_engine import codes, old_scores, old_values   # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--dir", default="."); p.add_argument("--SP", type=int, default=1024); p.add_argument("--PASSES", type=int, default=1); p.add_argument("--CM", type=int, default=64); p.add_argument("--INT8", type=int, default=1)
p.add_argument("--rounds", type=int, default=12); p.add_argument("--trace", action="store_true")
a = p.parse_args()
SP, PS, CM, bad = a.SP, a.PASSES, a.CM, 0
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(3)
some = lambda s, *n: (rng.normal(0, s, n) * np.exp(rng.normal(0, 1, (*n[:-1], 1)))).astype(F16)                 # (sizes differ from slot to slot)
form = lambda x: codes(x) if a.INT8 else x
def put(s, v):
    v = np.ascontiguousarray(v).reshape(-1)
    dev.put(s, v if v.dtype.itemsize == 4 else v.view(np.uint32), 0, 0, 1, 1)
try:
    dev.launch("f_init")
    K, V = some(2, PS, SP, 16), some(2, PS, SP, 16)                                                             # [pass][slot][dim]
    kv = [form(K), form(V)]
    put("kv", pack_old(*kv, CM))
    for r in range(a.rounds):
        ps = int(rng.integers(PS))
        j0 = CM * int(rng.integers((SP + CM - 1) // CM)) if r > 1 else (SP - 1) // CM * CM
        st = min(CM, SP - j0)
        slot, m = (SP - 1, st) if r == 0 else (SP - 10, st - 1) if r == 1 else (int(rng.integers(SP)), st) if r % 3 else (j0, int(rng.integers(1, st + 1)))
        q, kn, vn = some(3, 3, 16), some(1, 16), some(1, 16)
        if r == 4: kn[:] = 0
        w = np.abs(some(3, 3, m)).astype(F32); w, g = (w / w.sum(1, keepdims=True) * (.5 if a.INT8 else 30)).astype(F16), np.exp2(rng.integers(-9, 9, 3)).astype(F32)
        put("pkt", np.concatenate([q.reshape(3, 4, 4), kn.reshape(1, 4, 4), vn.reshape(1, 4, 4)]).transpose(1, 0, 2))
        wts = np.concatenate([np.concatenate([g[h:h + 1].view(F16), w[h], np.zeros(m % 2, F16)]) for h in range(3)])
        put("wts", np.concatenate([wts, np.zeros(3 * (2 + CM) - len(wts), F16)]))
        put("ctl", np.array([ps * SP, slot, j0, m], np.uint32))
        dev.launch("f_run")
        for x, n in zip(kv, (kn, vn)):
            if a.INT8: x[0][ps, slot], x[1][ps, slot] = codes(n)
            else: x[ps, slot] = n
        at = lambda x: tuple(y[ps, j0:j0 + m] for y in x) if a.INT8 else x[ps, j0:j0 + m]
        T = np.stack([old_scores(at(kv[0]), q[h]) for h in range(3)])
        acc = np.zeros((3, 16), F32)
        for h in range(3): acc[h] = fmac(acc[h], old_values(at(kv[1]), w[h]).astype(F32), g[h])
        got = dev.get("T", 0, 0, 1, 1, 3 * CM // 2, np.uint32)[0, 0].view(F16)
        d = [differ(got[:3 * m], T.reshape(-1)), differ(dev.get("acc", 0, 0, 1, 1, 48)[0, 0], acc.reshape(-1))]
        bad += sum(d)
        print(r, "pass", ps, "slot", slot, "chunk", j0, "slots", m, "differ T, acc:", d, "cycles take, store, scores, values:", np.diff(dev.get("tm", 0, 0, 1, 1, 5, np.uint32)[0, 0].astype(int)).tolist())
    n = len(pack_old(*kv, CM))
    d = differ(dev.get("kv", 0, 0, 1, 1, n // 2, np.uint32)[0, 0].view(np.uint16), pack_old(*kv, CM)); bad += d
    print("what is kept, words that differ:", d, "of", n)
    if d:
        x, y = dev.get("kv", 0, 0, 1, 1, n // 2, np.uint32)[0, 0].view(np.uint16), pack_old(*kv, CM)
        i = np.where(x != y)[0]; print(i[:80].tolist(), [hex(v) for v in x[i[:40]]], [hex(v) for v in y[i[:40]]])
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
sys.exit(bad != 0)
