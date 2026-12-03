#!/usr/bin/env cs_python
"""P1 on the simulator: exactness against numpy and cycles per kernel.
    cslc layout.csl --arch=wse3 --fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 -o out && cs_python run.py
"""
import json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=import-error,no-name-in-module
    SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)

E, K, COLS, ROWS = 32, 4, 8, 16
N, NW = COLS * ROWS, COLS * ROWS // 4
FP4 = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.], np.float32)
rng = np.random.default_rng(3)
codes = rng.integers(0, 16, (E, N)).astype(np.uint16)                 # tile order: column after column
words = np.zeros((E, NW), np.uint16)
for k in range(4):                                                    # nibble k from the top holds entries k NW ..
    words |= codes[:, k * NW:(k + 1) * NW] << (12 - 4 * k)
ks = rng.integers(0, 14, (E, ROWS)).astype(np.uint16)
x = rng.normal(0, 1, COLS).astype(np.float16)
sel = np.array([5, 0, 31, 17], np.uint16)

r = SdkRuntime("out", get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3))
r.load(); r.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_16BIT)
def put(name, a): r.memcpy_h2d(r.get_id(name), a.ravel().astype(np.uint32), 0, 0, 1, 1, a.size, **kw)
put("words", words); put("exps", ks << 7); put("xs", x.view(np.uint16)); put("sel", sel)
r.launch("f_run", nonblock=False)
kw["data_type"] = DT.MEMCPY_32BIT
acc = np.zeros(3 * K * ROWS, np.float32); cyc = np.zeros(24, np.uint32)
r.memcpy_d2h(acc, r.get_id("acc"), 0, 0, 1, 1, acc.size, **kw)
r.memcpy_d2h(cyc, r.get_id("cycles"), 0, 0, 1, 1, cyc.size, **kw)
kw["data_type"] = DT.MEMCPY_16BIT
t = np.zeros(K * N, np.uint32)
r.memcpy_d2h(t, r.get_id("tiles"), 0, 0, 1, 1, t.size, **kw)
r.stop()

want_tile = (FP4[codes[sel]] * np.float32(2.0 ** -14)).astype(np.float16)
a = np.zeros((K, ROWS), np.float32)
for c in range(COLS):
    a = a + (want_tile[:, c * ROWS:(c + 1) * ROWS].astype(np.float32) * np.float32(x[c]))
want = np.ldexp(a, ks[sel].astype(np.int32))
got_tile = t.astype(np.uint16).view(np.float16).reshape(K, N)
ov = int(cyc[0])
names = {1: "select 4 x 32 words", 2: "decode 512 weights (contiguous)", 3: "products 4 x 8 cols x 16 rows",
         4: "scale 4 x 16 rows", 5: "decode all 32 experts (4,096 weights)", 6: "products from decoded-ahead tiles, for loop",
         7: "products from decoded-ahead tiles, @map", 8: "decode 512 weights straight from the packed slices",
         12: "mov16 512", 13: "and16 512", 14: "mov16 128"}
print(json.dumps(dict(
    tile_exact=bool(np.array_equal(got_tile, want_tile)),
    acc_exact=bool(np.array_equal(acc[:K * ROWS], want.ravel())),
    ahead_acc_twice=bool(np.array_equal(acc[K * ROWS:2 * K * ROWS], want.ravel())),
    cycles={v: int(cyc[k]) - ov for k, v in names.items()}), indent=1))
