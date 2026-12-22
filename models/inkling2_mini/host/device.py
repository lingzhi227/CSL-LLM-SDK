"""A compiled program as the host sees it: simulator or CS-3, symbols in and out, launches."""
import sys
import time

import numpy as np

U32, F32, F16 = np.uint32, np.float32, np.float16
T0 = time.monotonic()


def log(m): print(f"[{time.monotonic() - T0:7.1f} s] {m}", file=sys.stderr, flush=True)


class Device:
    """out = compiled directory (simulator) or artifact (CS-3). 32-bit transfers only; data is (height, width, words)."""

    def __init__(self, out, mode="sim", threads=8, trace=False):
        self.mode = mode
        if mode == "hw":
            from cerebras.sdk.client import SdkRuntime                       # pylint: disable=import-error
            from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD   # pylint: disable=import-error
            log("starting SdkRuntime (artifact upload, program load)")
            self.rt = SdkRuntime(out, simulator=False, disable_version_check=True)
            self.rt.__enter__()
            self._stop = lambda: self.rt.__exit__(None, None, None)
        else:
            from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=import-error,no-name-in-module
                SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform)
            self.rt = SdkRuntime(str(out), get_platform(None, SimfabConfig(num_threads=threads, suppress_trace=not trace, dump_core=False), SdkTarget.WSE3))
            self.rt.load(); self.rt.run()
            self._stop = self.rt.stop
        self.kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
        log("runtime up")

    def stop(self): self._stop()
    def launch(self, f, *args): self.rt.launch(f, *(np.int16(a) for a in args), nonblock=False)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1).view(U32)
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **self.kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, -1)
