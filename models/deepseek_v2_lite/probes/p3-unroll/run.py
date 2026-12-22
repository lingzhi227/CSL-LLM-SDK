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
g = [int(cyc[i + 1]) - ov for i in range(6)]
print(json.dumps(dict(map_1=g[0], map_16_per_slot=g[1] / 16, pairs_2_per_slot=g[2] / 2, pairs_16_per_slot=g[3] / 16, over_32_slots_per_slot=g[4] / 32, pairs_32_per_slot=g[5] / 32)))
