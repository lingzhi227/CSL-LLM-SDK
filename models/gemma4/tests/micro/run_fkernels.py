"""csl/fkernels.csl on one PE against numpy; cycles."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.host.device import Device                         # noqa: E402
F32, F16, U32 = np.float32, np.float16, np.uint32
dev = Device(Path(sys.argv[sys.argv.index("--dir") + 1]) / "out", "sim", 1)
rng = np.random.default_rng(3)
S, bad = 562, 0
bits = lambda v: np.ascontiguousarray(v).view(U32)
put = lambda s, v: dev.put(s, bits(v), 0, 0, 1, 1)
try:
    K, V = (rng.normal(0, 1, (S, 8)).astype(F16) for _ in range(2))
    put("k", K); put("v", V); dev.launch("f_init")
    for j0, m in ((0, 32), (32, 16), (64, 1), (96, 4), (7, 9), (530, 32)):
        q, w = rng.normal(0, 1, (8, 8)).astype(F16), rng.uniform(0, 100, (32, 8)).astype(F16)          # q [dim][head], w [slot][head]
        put("q", q); put("w", w); put("c", np.array([j0, m], U32))
        dev.launch("f_run")
        s, a, tm = dev.get("s", 0, 0, 1, 1, 256)[0, 0].reshape(32, 8)[:m], dev.get("a", 0, 0, 1, 1, 64)[0, 0].reshape(8, 8), dev.get("tm", 0, 0, 1, 1, 8, U32)[0, 0].astype(int)
        e = np.zeros((m, 8), F32)
        for i in range(8): e = e + K[j0:j0 + m, i].astype(F32)[:, None] * q[i].astype(F32)[None]
        g = np.zeros((8, 8), F32)
        for j in range(m): g = g + V[j0 + j].astype(F32)[None] * w[j].astype(F32)[:, None]
        d = int((bits(s) != bits(e)).sum()), int((bits(a) != bits(g)).sum()); bad += sum(d)
        print("from slot", j0, "slots", m, "differ", d, "cycles: scores", tm[1] - tm[0], "values", tm[2] - tm[1])
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
