#!/usr/bin/env python3
"""route probe: python3 run.py --dir hw/route-probe [--mode hw --artifact A]; ROUTES SET AT RUN TIME WORK if every PE
after the first got PE 0's words"""
import argparse, sys
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--dir", default=".")
p.add_argument("--mode", default="sim")
p.add_argument("--artifact")
a = p.parse_args()
W, M = 8, 16
U32 = np.uint32
if a.mode == "hw":
    from cerebras.sdk.client import SdkRuntime
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD
    rt = SdkRuntime(a.artifact, simulator=False, disable_version_check=True)
    rt.__enter__()
    stop = lambda: rt.__exit__(None, None, None)
else:
    from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD
    rt = SdkRuntime(f"{a.dir}/out")
    rt.load()
    rt.run()
    stop = rt.stop
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
try:
    rt.launch("f_init", nonblock=False)
    rt.launch("f_run", nonblock=False)
    g = np.zeros(W * 2 * M, U32)
    rt.memcpy_d2h(g, rt.get_id("got"), 0, 0, W, 2, M, **kw)
    g = g.reshape(2, W, M)
    c = np.zeros(W * 2 * 2, U32)
    rt.memcpy_d2h(c, rt.get_id("cfg"), 0, 0, W, 2, 2, **kw)
    c = c.reshape(2, W, 2)
finally: stop()
want = (0x5A000000 + np.arange(M)).astype(U32)
ok = True
for y in range(2):
    for x in range(1, W):
        good = (g[y, x] == want).all()
        ok &= bool(good)
        print(f"row {y} PE {x}: config {c[y, x, 0]:#06x} -> {c[y, x, 1]:#06x}, words {'all right' if good else g[y, x][:4]}")
print("ROUTES SET AT RUN TIME WORK" if ok else "ROUTES SET AT RUN TIME FAIL")
sys.exit(0 if ok else 1)
