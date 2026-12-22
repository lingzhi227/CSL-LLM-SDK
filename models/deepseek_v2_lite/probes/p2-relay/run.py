import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=import-error,no-name-in-module
    SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
r = SdkRuntime("out", get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3)); r.load(); r.run()
r.launch("f_run", nonblock=False)
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
b = np.zeros((2, 3, 120), np.uint32); r.memcpy_d2h(b.ravel(), r.get_id("buf"), 0, 0, 3, 2, 120, **kw)
bb = np.zeros(720, np.uint32); r.memcpy_d2h(bb, r.get_id("buf"), 0, 0, 3, 2, 120, **kw); bb = bb.reshape(2, 3, 120)
t = np.zeros(24, np.uint32); r.memcpy_d2h(t, r.get_id("t"), 0, 0, 3, 2, 4, **kw); r.stop()
want = np.arange(120) * 3 + 7
print("received exactly (left, relay itself, right):", [bool(np.array_equal(bb[1, x], want)) for x in range(3)])
print("cycles launch to done:", (t.reshape(2, 3, 4)[..., 1] - t.reshape(2, 3, 4)[..., 0]).astype(np.int32).tolist())
