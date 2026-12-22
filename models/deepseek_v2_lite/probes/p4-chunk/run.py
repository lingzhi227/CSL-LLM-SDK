#!/usr/bin/env cs_python
"""P4 on the simulator: fixed costs of a chunk. sh models/deepseek_v2_lite/probes/sim1.sh models/deepseek_v2_lite/probes/p4-chunk"""
import json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=import-error,no-name-in-module
    SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
D, NH, NA = 14, 16, 224
rng = np.random.default_rng(1)
a16 = rng.normal(0, 1, NA).astype(np.float16)
k = rng.integers(-12, 1, NH)
r = SdkRuntime("out", get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3))
r.load(); r.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_16BIT)
for n, a in (("a16", a16.view(np.uint16)), ("ks", (k << 7).astype(np.int16).view(np.uint16)), ("sc", np.exp2(k).astype(np.float16).view(np.uint16))):
    r.memcpy_h2d(r.get_id(n), a.astype(np.uint32), 0, 0, 1, 1, a.size, **kw)
r.launch("f_run", nonblock=False)
kw["data_type"] = DT.MEMCPY_32BIT
cyc = np.zeros(32, np.uint32); r.memcpy_d2h(cyc, r.get_id("cycles"), 0, 0, 1, 1, 32, **kw)
acc = np.zeros(3 * NA, np.uint32); r.memcpy_d2h(acc, r.get_id("acc"), 0, 0, 1, 1, 3 * NA, **kw)
r.stop()
acc = acc.view(np.float32).reshape(3, D, NH)
want = a16.reshape(D, NH).astype(np.float32) * np.exp2(k).astype(np.float32)
ov = int(cyc[0])
names = ("clear_272_f16", "widen_256", "widen_224", "exponents_224", "now_widen_exponents_add", "f32_plus_f16_times_f16", "widen_then_f32_mac")
names_b = {7: "fmuls_224_by_wrapped_16", 8: "make_2_to_k", 9: "widen_multiply_add_whole"}
print(json.dumps({v: int(cyc[k + 1]) - ov for k, v in names_b.items()}))
print(json.dumps(dict({n: int(cyc[i + 1]) - ov for i, n in enumerate(names)}, exact=[bool((x == want).all()) for x in acc])))
