"""csl/sig16.csl against ref/sig16.py, bit for bit, 64 numbers at a time; cycles for n = 16, 32, 64:
    python3 framework/tools/sim.py micro sig16 --node NODE --model models/qwen4"""
import argparse, sys
from pathlib import Path
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref.sig16 import sigma                           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
def put(n, v):
    r.memcpy_h2d(sym(n), np.asarray(v).astype(np.uint32), 0, 0, 1, 1, len(v), streaming=False, data_type=T.MEMCPY_16BIT,
        order=O.ROW_MAJOR, nonblock=False)

def get(n, k, t=T.MEMCPY_16BIT):
    o = np.zeros(k, np.uint32)
    r.memcpy_d2h(o, sym(n), 0, 0, 1, 1, k, streaming=False, data_type=t, order=O.ROW_MAJOR, nonblock=False)
    return o
r.launch("f_init", nonblock=False)
rng = np.random.default_rng(0)
bad = 0
n = 0
special = np.array([0, -0., 1e-7, -1e-7, 9, -9, 9.01, -9.01, 17, -17, 400, -400, 65504, -65504, -14.5, -11] * 4,
    np.float16)
for k in range(6):
    x = special if k == 0 else (rng.normal(0, [1, 3, 6, .1, 10][k - 1], 64)).astype(np.float16)
    put("x", x.view(np.uint16))
    for up in (False, True):
        r.launch("f_run", np.int16(-64 if up else 64), nonblock=False)
        o = get("out", 64).astype(np.uint16)
        w = sigma(x, up).view(np.uint16)
        n += 64
        bad += int((o != w).sum())
        if (o != w).any():
            i = np.flatnonzero(o != w)[0]
            print("x", x[i], "2^11" if up else "1", "PE", o.view(np.float16)[i], "twin", w.view(np.float16)[i])
print(f"{n - bad} of {n} results equal bit for bit")
for m in (16, 32, 64):
    r.launch("f_run", np.int16(m), nonblock=False)
    t = get("tm", 2, T.MEMCPY_32BIT).astype(np.int64)
    print(f"n = {m}: {t[1] - t[0]} cycles")
r.stop()
