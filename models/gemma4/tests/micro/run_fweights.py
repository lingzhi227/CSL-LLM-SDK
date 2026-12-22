"""csl/fweights.csl on one PE against its twin (ref/pool_engine.page_weights) and against exact softmax weights; cycles."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.host.device import Device                         # noqa: E402
from models.gemma4.ref.pool_engine import page_weights               # noqa: E402
F32, F16, U32 = np.float32, np.float16, np.uint32
dev = Device(Path(sys.argv[sys.argv.index("--dir") + 1]) / "out", "sim", 1)
CM, PS, KB, POLY = 32, 10, 60, (0.9999280571937561, 0.6932609677314758, 0.2426111251115799, 0.0551716610789299)
rng = np.random.default_rng(3)
bad = 0
bits = lambda v: np.ascontiguousarray(v).view(U32)
put = lambda s, v: dev.put(s, bits(v), 0, 0, 1, 1)
try:
    dev.launch("f_init")
    for n, m in enumerate((16, 16, 1, 2, 3, 7, 12)):
        sc = rng.uniform(-30, 30, (m, 8)).astype(F32)
        fk, fq = rng.uniform(.5, 2, CM).astype(F32), rng.uniform(.01, .1, 8).astype(F32)
        T = np.zeros((CM, 8), F32); T[:m] = (sc / fk[:m, None] / fq * F32(np.log2(np.e))).astype(F32)
        put("T", np.r_[np.zeros(2, F32), T.reshape(-1)]); put("q", fq); put("f", fk); put("c", np.array([m], U32))
        dev.launch("f_run")
        pk, l, tm = dev.get("p", 0, 0, 1, 1, 4 + 4 * m, U32)[0, 0], dev.get("l", 0, 0, 1, 1, 8)[0, 0], dev.get("tm", 0, 0, 1, 1, 2, U32)[0, 0].astype(int)
        kk, w, el = page_weights(T[:m].T[None], fq, fk[None, :m], fk[None, :m], np.ones((1, m), bool), PS, KB, POLY)
        want = np.concatenate([(kk[0].astype(np.uint16) << 7), w[0].T.reshape(-1).view(np.uint16)]).view(U32)
        d = int((pk != want).sum()), int((bits(l) != bits(el[0])).sum())
        bad += sum(d)
        ex = 2.0 ** (T[:m].astype(float) * fq * fk[:m, None]); exact = ex / ex.sum(0) * fk[:m, None]
        mine = w[0].T.astype(float) * 2.0 ** kk[0] / el[0].astype(float)
        print("slots", m, "differ", d, "cycles", int(tm[1] - tm[0]), f"largest error of a weight {float(np.abs(mine - exact).max() / exact.max()):.1e}")
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
