#!/usr/bin/env cs_python
"""p1-scan and p2-relay together: exactness against numpy, and cycles. run.py [--mode hw --artifact A]"""
import argparse
import json
import numpy as np

a = argparse.ArgumentParser(); a.add_argument("--mode", default="sim"); a.add_argument("--artifact"); a.add_argument("--dir", default="out"); a = a.parse_args()
if a.mode == "hw":
    from cerebras.sdk.client import SdkRuntime                                            # pylint: disable=import-error
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD  # pylint: disable=import-error
    ctx = SdkRuntime(a.artifact, simulator=False, disable_version_check=True); r = ctx.__enter__()
else:
    from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=import-error,no-name-in-module
        SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
    r = SdkRuntime(a.dir, get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3)); r.load(); r.run()
print("runtime up", flush=True)
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
kh = dict(kw, data_type=DT.MEMCPY_16BIT)
D, CM, NH = 14, 32, 16
rng = np.random.default_rng(1)
c, q, p = (rng.normal(0, 1, s).astype(np.float16) for s in ((D, CM), (D, NH), (CM, NH)))
for n, v in (("c", c), ("q", q), ("p", p)):
    r.memcpy_h2d(r.get_id(n), v.ravel().view(np.uint16).astype(np.uint32), 3, 0, 1, 1, v.size, **kh)
r.launch("f_run", nonblock=False)
def get(name, x, y, w, h, n, dt, k=kw):
    o = np.zeros(w * h * n, dt); r.memcpy_d2h(o, r.get_id(name), x, y, w, h, n, **k); return o.reshape(h, w, n)
cyc = get("cycles", 3, 0, 1, 1, 32, np.uint32)[0, 0]
s = get("s16", 3, 0, 1, 1, NH * CM, np.uint32, kh)[0, 0].astype(np.uint16).view(np.float16).reshape(NH, CM)
v = get("a16", 3, 0, 1, 1, D * NH, np.uint32, kh)[0, 0].astype(np.uint16).view(np.float16).reshape(D, NH)
buf = get("buf", 0, 0, 3, 2, 120, np.uint32); t = get("t", 0, 0, 3, 2, 4, np.uint32)
if a.mode == "hw": ctx.__exit__(None, None, None)
else: r.stop()
f = lambda x: x.astype(np.float64)
S = np.zeros((NH, CM), np.float16)
for i in range(D): S = (f(S) + f(q[i])[:, None] * f(c[i])).astype(np.float16)
A = np.zeros((D, NH), np.float16)
for j in range(CM): A = (f(A) + f(c[:, j])[:, None] * f(p[j])).astype(np.float16)
A = (f(A) * f(q)).astype(np.float16)                                                      # the last kernel of p1 multiplies it by q
ov = int(cyc[0]); want = np.arange(120) * 3 + 7
names = ["scores f16 heads n=1", "n=4", "n=32", "scores f32 heads n=1", "n=4", "n=32", "values f16 n=1", "n=4", "n=32", "values f32 n=1", "n=4", "n=32",
         "scores f32 slots n=32", "scores f16 slots n=32", "fh2s transposed 512", "faddhs 224", "fh2s 512", "fmulh 224"]
out = dict(mode=a.mode, scores_exact=bool(np.array_equal(S, s)), values_exact=bool(np.array_equal(A, v)), relay_exact=[bool(np.array_equal(buf[1, x], want)) for x in range(3)],
           relay_cycles=(t[1, :, 1] - t[1, :, 0]).astype(np.int32).tolist(), cycles={f"{i + 1} {n}": int(cyc[i + 1]) - ov for i, n in enumerate(names)})
print(json.dumps(out, indent=1), flush=True)
print("DONE")
