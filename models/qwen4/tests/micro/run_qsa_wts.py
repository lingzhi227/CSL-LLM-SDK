"""csl/qsa/wts.csl against ref/qsa_engine.py weights, bit for bit, and against exp in f64; cycles:
    python3 framework/tools/sim.py micro qsa_wts --node NODE --model models/qwen4"""
import argparse, sys
from pathlib import Path
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref import qsa_engine as E                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
F16, F32 = np.float16, np.float32
def get(n, k):
    o = np.zeros(k, np.uint32)
    r.memcpy_d2h(o, sym(n), 0, 0, 1, 1, k, streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR, nonblock=False)
    return o
r.launch("f_init", nonblock=False)
rng = np.random.default_rng(5)
r.launch("f_run", np.int16(2), np.int16(16), nonblock=False)
tot = np.zeros(8, F32)
bad = 0
worst = 0
for j, (mean, sd, n) in enumerate(((10, 4, 16), (20, 2, 16), (-5, 8, 13), (60, 10, 3), (0, .1, 1), (26, 5, 16))):
    b = j & 1
    y = rng.normal(mean, sd, (8, 16)).astype(F32)
    # (what older steps left where there is no position yet)
    y[:, n:] = np.resize(np.array([np.inf, np.nan, -np.inf, 1e30, 0], F32), (8, 16 - n))
    buf = np.zeros((2, 8, 16), F32)
    buf[b] = y
    r.memcpy_h2d(sym("y"), buf.ravel().view(np.uint32), 0, 0, 1, 1, 256, streaming=False, data_type=T.MEMCPY_32BIT,
        order=O.ROW_MAJOR, nonblock=False)
    r.launch("f_run", np.int16(b), np.int16(n), nonblock=False)
    t = get("tm", 2).astype(int)
    w = get("w", 136)[68 * b:68 * b + 68].view(np.int16)
    l = get("l", 8).view(F32)
    y[:, n:] = F32(-1e9)
    p, k8, s = E.weights(y)
    tot = tot + s
    e = int((w[:8] != (k8 << 7)).sum()), int((w[8:].view(np.uint16) != p.ravel().view(np.uint16)).sum()), int((l != tot).sum())
    bad += sum(e)
    ex = 2. ** np.minimum(y.astype(float) - np.round(y.max(-1, keepdims=True)), 1) * 256
    err = np.abs(p - ex)[:, :n].max() / 256
    worst = max(worst, err)
    print(f"scores {mean} +- {sd}, {n} positions: wrong k' {e[0]}, p {e[1]}, l {e[2]};  largest error of a weight against exp: {err:.1e} of the largest;  {t[1] - t[0]} cycles",
        flush=True)
r.stop()
print("EXACT" if not bad else f"{bad} WRONG")
