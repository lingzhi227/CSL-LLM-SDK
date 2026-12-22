"""Strides of memory descriptors: which are honoured?:
    python3 framework/tools/sim.py micro stride --node NODE --model models/qwen4"""
import argparse
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
S = [200, 256, 511]
n = len(S) * 20
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
r.load()
r.run()
r.launch("f_run", nonblock=False)
o = np.zeros(n, np.uint32)
r.memcpy_d2h(o, r.get_id("o"), 0, 0, 1, 1, n, streaming=False, data_type=T.MEMCPY_16BIT, order=O.ROW_MAJOR,
    nonblock=False)
r.stop()
o = o.astype(np.int64).reshape(len(S), 5, 4)
for s, x in zip(S, o):
    w = [[0, s, 2 * s, 3 * s]] * 4 + [[0, 1, s, s + 1]]
    print(f"stride {s:3}: "
        + "  ".join(f"{n} {'refused by the compiler' if n == 'tensor_access' and s > 127 else 'ok' if list(v) == u else 'WRONG ' + str(list(v))}"
        for n, v, u in zip(("base+stride", "tensor_access", "mem4d outer", "mem4d inner", "mem4d 2x2"), x, w)))
