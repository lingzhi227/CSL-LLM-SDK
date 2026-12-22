"""csl/wweights.csl on one PE against its twin (ref/pool_engine.page_weights) and against exact softmax weights; cycles."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.host.device import Device                         # noqa: E402
from models.gemma4.ref.pool_engine import page_weights               # noqa: E402
F32, F16, U32 = np.float32, np.float16, np.uint32
dev = Device(Path(sys.argv[sys.argv.index("--dir") + 1]) / "out", "sim", 1)
S, PS, KB, POLY = 19, 10, 60, (0.9999280571937561, 0.6932609677314758, 0.2426111251115799, 0.0551716610789299)
rng = np.random.default_rng(3)
bad = 0
bits = lambda v: np.ascontiguousarray(v).view(U32)
try:
    dev.launch("f_init")
    for n in range(8):
        sc = rng.normal(0, 8, (2, S)).astype(F32) if n % 2 else rng.uniform(-30, 30, (2, S)).astype(F32)
        fk, fv, fq = rng.uniform(.5, 2, S).astype(F32), rng.uniform(.2, 5, S).astype(F32), rng.uniform(.01, .1, 2).astype(F32)
        T = (sc / fk / fq[:, None] * F32(np.log2(np.e))).astype(F32)
        filled, old = (S, 0xFFFF) if n < 4 else (int(rng.integers(0, S + 1)), 0xFFFF) if n < 6 else (S, int(rng.integers(0, S)))
        dev.put("T", T, 0, 0, 1, 1); dev.put("f", np.r_[fq, fk, fv], 0, 0, 1, 1); dev.put("c", np.array([filled, old], U32), 0, 0, 1, 1)
        dev.launch("f_run")
        pk, l, tm = dev.get("p", 0, 0, 1, 1, 1 + S, U32)[0, 0], dev.get("l", 0, 0, 1, 1, 2)[0, 0], dev.get("tm", 0, 0, 1, 1, 2, U32)[0, 0].astype(int)
        ok = np.arange(S) < filled
        if old != 0xFFFF: ok[old] = False
        kk, w, el = page_weights(T[None], fq, fk[None], fv[None], ok[None], PS, KB, POLY)
        want = np.concatenate([(kk[0].astype(np.uint16) << 7), w[0].reshape(-1).view(np.uint16)]).view(U32)
        d = int((pk != want).sum()) + int((bits(l) != bits(el[0])).sum())
        bad += d
        y = T.astype(float) * fq[:, None] * fk
        e = np.where(ok, 2.0 ** y, 0)
        if ok.any():
            mine = w[0].astype(float) * 2.0 ** kk[0][:, None] / el[0][:, None].astype(float) 
            exact = e / e.sum(1, keepdims=True) * fv
            err = float(np.abs(mine - exact).max() / exact.max())
        print(n, "filled", filled, "old", old, "differ", d, "cycles", int(tm[1] - tm[0]), f"largest error of a weight {err:.1e}")
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
