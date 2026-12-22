"""The device as the host sees it: the simulator or a CS-3, one interface for every part of the engine.

    put(symbol, data [height][width][n], x, y, w, h)       32-bit words (any 4-byte dtype, or u16 pairs packed by the
      caller)
    get(symbol, x, y, w, h, n, dtype) -> [h][w][n]
    launch(function, *i16 arguments)

All calls block until the host's side is done. On a CS-3 a launch can overtake uploads to other PEs (docs/design.md,
rule 8): every loader reads back from every PE it wrote (`barrier`) before the first launch that uses the data.
"""
import sys
import time

import numpy as np

U32, F32 = np.uint32, np.float32
T0 = time.monotonic()


def log(m): print(f"[{time.monotonic() - T0:8.1f} s] {m}", file=sys.stderr, flush=True)


class Device:
    """out: the compiled directory (simulator) or the artifact (CS-3)"""

    def __init__(self, out, mode="sim", threads=8):
        self.mode, self.bytes_up = mode, 0
        if mode == "hw":
            from cerebras.sdk.client import SdkRuntime  # pylint: disable=import-error
            # pylint: disable=import-error
            from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD
            log("starting SdkRuntime (artifact upload, program load)")
            self.rt = SdkRuntime(str(out), simulator=False, disable_version_check=True)
            self.rt.__enter__()
            self._stop = lambda: self.rt.__exit__(None, None, None)
        else:
            # pylint: disable=import-error,no-name-in-module
            from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform
            self.rt = SdkRuntime(str(out), get_platform(None,
                SimfabConfig(num_threads=threads, suppress_trace=True, dump_core=False), SdkTarget.WSE3))
            self.rt.load()
            self.rt.run()
            self._stop = self.rt.stop
        self.kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
        log("runtime up")

    def stop(self): self._stop()
    def launch(self, f, *a): self.rt.launch(f, *(np.int16(x) for x in a), nonblock=False)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1)
        if v.dtype.itemsize != 4: v = np.ascontiguousarray(v.reshape(h, w, -1)).view(U32)
        v = np.ascontiguousarray(v).view(U32)
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **self.kw)
        self.bytes_up += v.nbytes

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, n)
