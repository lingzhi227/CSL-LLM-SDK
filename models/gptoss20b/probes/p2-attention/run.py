#!/usr/bin/env cs_python
"""P2: cycles of the attention pool's inner loops (pe.csl)."""
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform   # pylint: disable=import-error,no-name-in-module

NAMES = ("lap", "scores today (slot-major, vectors of 8)", "scores dim-major, vectors of 64", "scores slot-major, strided vectors of 64",
         "values today (vectors of 8)", "values, vectors of 16", "values, vectors of 16, one map per head", "fmachs 8", "fmachs 16", "fmachs 64",
         "fmachs 128", "fmachs 64, source stride 16", "fmach 128 (f16)")
rt = SdkRuntime("out", get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3))
rt.load(); rt.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
rng = np.random.default_rng(0)
rt.memcpy_h2d(rt.get_id("kv"), rng.normal(size=1024).astype(np.float16).view(np.uint32), 0, 0, 1, 1, 512, **kw)
rt.memcpy_h2d(rt.get_id("q"), rng.normal(size=128).astype(np.float16).view(np.uint32), 0, 0, 1, 1, 64, **kw)
rt.launch("f_run", nonblock=False)
c = np.zeros(24, np.uint32)
rt.memcpy_d2h(c, rt.get_id("cycles"), 0, 0, 1, 1, 24, **kw)
rt.stop()
for n, v in zip(NAMES, c):
    print(f"{int(v) - int(c[0]):7d}  {n}" + (f"   {(int(v) - int(c[0])) / 64:.0f} per slot" if n.startswith(("scores", "values")) else ""))
