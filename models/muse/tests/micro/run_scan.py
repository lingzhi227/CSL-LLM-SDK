"""csl/scan.csl on one PE against ref/pool_engine.py, bit for bit, and cycles.   sh models/muse/tools/micro.sh host scan          (CS-3: --mode hw --artifact A)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.host.device import Device                               # noqa: E402
from models.muse.ref import pool_engine as ref                           # noqa: E402

F32, F16, U32 = np.float32, np.float16, np.uint32
NH, CM = 16, 16
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dev = Device(arg("--artifact", str(Path(arg("--dir", ".")) / "out")), arg("--mode", "sim"), 1, trace="--trace" in sys.argv)
rng = np.random.default_rng(3)
bits = lambda v: np.ascontiguousarray(v).view(U32)
bad = 0
try:
    for m0, m1 in ((1, 0), (2, 0), (3, 0), (4, 0), (6, 0), (16, 16), (16, 9)):
        T = rng.normal(0, 2, (10, NH + 2, 2)).astype(F16)
        T[[4, 9]] = rng.uniform(1, 9, (2, NH + 2)).astype(F32).view(F16).reshape(2, NH + 2, 2)
        K, V = rng.normal(0, 1, (2 * CM, 16)).astype(F16), rng.normal(0, 4, (2 * CM, 16)).astype(F16)
        V[:, 3] = 0                                                      # sums that are exactly zero
        k = rng.integers(-64, 65, (2, NH))
        p = np.exp2(-rng.uniform(0, 26, (2, CM, NH))).astype(F16)
        w = np.concatenate([((k + ref.KB) << 7).astype(np.int16), p.view(np.int16).reshape(2, -1)], 1)
        dev.put("inp", np.concatenate([bits(T).ravel(), bits(K).ravel(), bits(V).ravel(), bits(w).ravel()]), 0, 0, 1, 1)
        dev.put("cfg", np.array([m0, m1], U32), 0, 0, 1, 1)
        dev.launch("f_run")
        s, acc, tm = dev.get("s", 0, 0, 1, 1, 2 * CM * NH)[0, 0].reshape(-1, NH), dev.get("acc", 0, 0, 1, 1, 16 * NH)[0, 0].reshape(16, NH), dev.get("tm", 0, 0, 1, 1, 8, U32)[0, 0].astype(int)
        q = np.stack([T[5 - 5 * (i // 8) + i % 8 // 2, 1:NH + 1, i % 2] for i in range(16)])
        S = np.zeros((2 * CM, NH), F32); S[:m0] = ref.scores(K[:m0], q); S[CM:CM + m1] = ref.scores(K[m0:m0 + m1], q)      # (the PE has a place for either chunk)
        a = ref.values(V[:m0], p[0, :m0], k[0])
        if m1: a = a + ref.values(V[m0:m0 + m1], p[1, :m1], k[1])
        d = int((bits(s[:m0]) != bits(S[:m0])).sum() + (bits(s[CM:CM + m1]) != bits(S[CM:CM + m1])).sum()), int((bits(acc) != bits(a)).sum())
        sq = np.ascontiguousarray(T[4, 1:NH + 1]).view(F32)[:, 0] + np.ascontiguousarray(T[9, 1:NH + 1]).view(F32)[:, 0]
        d += (int((bits(dev.get("hdr", 0, 0, 1, 1, NH)[0, 0]) != bits(sq)).sum()),)
        bad += sum(d)
        t = np.diff(tm[:7])
        print(f"slots {m0:2} + {m1:2}: wrong scores / values / squares {d}; cycles: squares, untangle {t[0]}, scores of the first chunk {t[1]} ({t[1] / m0:.0f} per slot), values {t[3]} ({t[3] / m0:.0f}; first half {tm[7] - tm[3]}), clear {t[4]}, values of the second {t[5]}")
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values")
