#!/usr/bin/env cs_python
"""P1 on the simulator: cycles of the scan kernels. sh models/deepseek_v2_lite/probes/sim1.sh models/deepseek_v2_lite/probes/p1-scan"""
import json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=import-error,no-name-in-module
    SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
D, CM, NH = 14, 32, 16
rng = np.random.default_rng(1)
c, q, p = (rng.normal(0, 1, s).astype(np.float16) for s in ((D, CM), (D, NH), (CM, NH)))
r = SdkRuntime("out", get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3))
r.load(); r.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_16BIT)
for n, a in (("c", c), ("q", q), ("p", p)):
    r.memcpy_h2d(r.get_id(n), a.ravel().view(np.uint16).astype(np.uint32), 0, 0, 1, 1, a.size, **kw)
r.launch("f_run", nonblock=False)
kw["data_type"] = DT.MEMCPY_32BIT
cyc = np.zeros(32, np.uint32); r.memcpy_d2h(cyc, r.get_id("cycles"), 0, 0, 1, 1, 32, **kw)
kw["data_type"] = DT.MEMCPY_16BIT
s = np.zeros(NH * CM, np.uint32); r.memcpy_d2h(s, r.get_id("s16"), 0, 0, 1, 1, s.size, **kw)
r.stop()
s = s.astype(np.uint16).view(np.float16).reshape(NH, CM)
acc = np.zeros((NH, CM), np.float16)
for i in range(D):
    acc = (acc.astype(np.float64) + q[i, :, None].astype(np.float64) * c[i].astype(np.float64)).astype(np.float16)   # one rounding per step
ov = int(cyc[0])
names = ["scores f16 heads n=1", "n=4", "n=32", "scores f32 heads n=1", "n=4", "n=32", "values f16 n=1", "n=4", "n=32", "values f32 n=1", "n=4", "n=32",
         "scores f32 slots n=32", "scores f16 slots n=32", "fh2s transposed 512", "faddhs 224", "fh2s 512", "fmulh 224"]
print(json.dumps(dict(scores_slots16_exact=bool(np.array_equal(acc, s)), cycles={f"{i + 1} {n}": int(cyc[i + 1]) - ov for i, n in enumerate(names)}), indent=1))
