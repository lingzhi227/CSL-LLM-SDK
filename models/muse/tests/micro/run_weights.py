"""csl/weights.csl on one PE against ref/pool_engine.py, bit for bit, and cycles.   sh models/muse/tools/micro.sh host weights          (CS-3: --mode hw --artifact A)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.host.device import Device                               # noqa: E402
from models.muse.ref import pool_engine as ref                           # noqa: E402

F32, F16, U32 = np.float32, np.float16, np.uint32
NH, CM, N = 16, 16, 256
PW = (NH + N) // 2 + 4
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dev = Device(arg("--artifact", str(Path(arg("--dir", ".")) / "out")), arg("--mode", "sim"), 1)
rng = np.random.default_rng(3)
bits = lambda v: np.ascontiguousarray(v).view(U32)
bad = 0
try:
    for m0, m1, new, hide, scale in ((1, 0, 0, None, 10), (1, 0, None, None, 60), (2, 0, 1, 0, 20), (3, 0, 1, 2, 60), (3, 0, None, None, 63), (4, 0, None, 1, 5), (6, 0, 5, None, 40), (16, 16, 15, None, 63), (16, 9, None, None, 30)):
        ss = np.append(rng.uniform(1, 4000, NH + 1), 0).astype(F32)
        fq, rk = ref.factors(ss[:-1], *ref.consts(128))
        S = (rng.uniform(-scale, scale, (2, CM, NH)) / fq).astype(F32)
        if new is not None: S[1 if m1 else 0, new] /= rk
        no = lambda v: 0xFFFF if v is None else v
        dev.put("inp", bits(np.concatenate([ss, S.ravel()])), 0, 0, 1, 1)
        dev.put("cfg", np.array([m0, m1, no(new), no(hide)], U32), 0, 0, 1, 1)
        dev.launch("f_run")
        pk, l, r, tm = dev.get("pk", 0, 0, 1, 1, 2 * PW, U32)[0, 0].reshape(2, PW), dev.get("l", 0, 0, 1, 1, NH)[0, 0], dev.get("r", 0, 0, 1, 1, NH + 3)[0, 0], dev.get("tm", 0, 0, 1, 1, 9, U32)[0, 0].astype(int)
        d = [int((bits(r[2:2 + NH]) != bits(fq)).sum())]
        tot = None
        for c, m in enumerate((m0, m1)):
            if not m: continue
            last = c == 1 or m1 == 0
            p, k, lc = ref.weigh(S[c, :m], fq, rk, new if last else None, hide if last else None)
            tot = lc if tot is None else tot + lc
            h = pk[c, :NH // 2].view(np.int16)
            d += [int((h != (k + 64) << 7).sum()), int((pk[c, NH // 2:(NH + m * NH) // 2].view(np.uint16) != p.view(np.uint16).ravel()).sum()), int(pk[c, (NH + m * NH) // 2] != rk.view(U32))]
        d += [int((bits(l) != bits(tot)).sum())]
        bad += sum(d)
        t = np.diff(tm)
        print(f"slots {m0:2} + {m1:2}, new {new}, hidden {hide}: wrong {d}; cycles: factors {t[0]}, spread {t[1]}, ready {t[2]}, weights {t[3]} ({t[3] / m0:.0f} per slot), sum {t[4]}" + (f"; second: ready {t[5]}, weights {t[6]}, sum {t[7]}" if m1 else ""))
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values")
