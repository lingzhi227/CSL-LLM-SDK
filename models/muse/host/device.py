"""The device as the host sees it: simulator or CS-3, symbols in and out."""
import sys
import time

import numpy as np

U32, F32, F16 = np.uint32, np.float32, np.float16
T0 = time.monotonic()


def log(m): print(f"[{time.monotonic() - T0:7.1f} s] {m}", file=sys.stderr, flush=True)


class Device:
    """out = compiled directory (simulator) or artifact (CS-3). 32-bit transfers only; data is (height, width, words)."""

    def __init__(self, out, mode="sim", threads=16, trace=False, core=False):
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
            self.rt = SdkRuntime(str(out), get_platform(None, SimfabConfig(num_threads=threads, suppress_trace=not trace, dump_core=core), SdkTarget.WSE3))
            self.rt.load(); self.rt.run()
            def stop():
                if core: self.rt.dump_core("corefile.cs1")                   # (for tools/stack_used.py)
                self.rt.stop()
            self._stop = stop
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


class Region:
    """One region on the device: its weights, its position, its hidden vector. Coordinates below are the region's own; `at` places (and mirrors) them."""

    def __init__(self, dev: Device, plan, layers=None, z=None, at=None, head=None):
        from framework.gen.emit import HERE
        self.dev, self.plan, self.layers, self.z, self.at = dev, plan, layers, z, at or HERE
        self.head = head                                                     # (matrix of gen/pack.head_mat, output norm weights, vocabulary)
        self.xs = self._runs(plan.cell_x)                                    # (first x, count, first index)
        self.ys = self._runs(plan.cell_y)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1)
        if self.at.flip: self.dev.put(sym, v[::-1], *self.at.xy(x, y + h - 1), w, h)
        else: self.dev.put(sym, v, *self.at.xy(x, y), w, h)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        if self.at.flip: return self.dev.get(sym, *self.at.xy(x, y + h - 1), w, h, n, dtype)[::-1]
        return self.dev.get(sym, *self.at.xy(x, y), w, h, n, dtype)

    @staticmethod
    def _runs(c):
        out = []
        for i, v in enumerate(c):
            if out and out[-1][0] + out[-1][1] == v: out[-1][1] += 1
            else: out.append([v, 1, i])
        return [tuple(r) for r in out]

    def put_stream(self, sym, data):
        for y, n, i in self.ys: self.put(sym, data[i:i + n], self.plan.XC, y, 1, n)

    def get_stream(self, sym, n, dtype=F32):
        return np.concatenate([self.get(sym, self.plan.XC, y, 1, k, n, dtype)[:, 0] for y, k, _ in self.ys])

    def put_row(self, sym, data, y):
        for x, n, j in self.xs: self.put(sym, data[j:j + n], x, y, n, 1)

    def get_row(self, sym, n, y, dtype=F32):
        return np.concatenate([self.get(sym, x, y, k, 1, n, dtype)[0] for x, k, _ in self.xs])

    def put_cells(self, sym, data):
        """data [H, W, words (u32 or a pair of u16)]"""
        for y, n, i in self.ys:
            for x, m, j in self.xs: self.put(sym, data[i:i + n, j:j + m], x, y, m, n)

    def get_cells(self, sym, n, dtype=U32):
        return np.concatenate([np.concatenate([self.get(sym, x, y, w, h, n, dtype) for x, w, _ in self.xs], 1) for y, h, _ in self.ys], 0)

    def load(self, words=None):
        """words [H, W, plan.nw] u16 (gen/pack.cell_words), made here if absent"""
        from models.muse.gen import pack
        p, s = self.plan, self.plan.shape
        hw = pack.head_words(s, self.head[0], p.head) if p.head else None
        at = hw.shape[2] if p.head else 0
        words = pack.cell_words_fast(s, self.layers, p.nw, hw) if words is None else words
        log(f"{words.nbytes / 2**20:.1f} MiB of cell words")
        self.put_cells("w", words)
        role = np.array([pack.role_of(s, j) for j in range(s.W)])
        f = np.stack([pack.fmt_of(self.layers, int(r), at)[0] for r in role])                # [W, 6 NL]
        self.put_cells("fmt", np.broadcast_to(f[None], (s.H, *f.shape)))
        self.put_cells("role", np.broadcast_to(role.astype(U32)[None, :, None], (s.H, s.W, 1)))
        c = pack.stream_constants(s, self.layers, self.z).reshape(s.H, -1)
        if p.head:
            c = np.concatenate([c, np.ldexp(self.head[1].astype(np.float64), -self.z.XS).astype(F32).reshape(s.H, 32)], 1)
            self.put_row("ctl", pack.head_columns(s, p.head, self.head[2]), p.YC)
        if p.lane >= 0: c = np.concatenate([c, pack.lane_constant(s, self.feature)], 1)
        self.put_stream("c32", c)
        self.put("c32", pack.norm_constants(self.layers, self.z), p.XC, p.YC, 1, 1)
        self.put_row("tab", np.tile(pack.sigma_table(), (s.W, 1)), p.YC)
        self.put_row("k32", np.tile(pack.mid_constants(self.layers, self.z), (s.W, 1)), p.YC)
        log("weights and constants uploaded")

    def set_position(self, tag, init=True):
        """The next pass carries this tag (a region without one before it: later the tag counts by itself)."""
        self.put("h", np.r_[np.zeros(32, U32), np.array([tag, 0], U32)].reshape(1, 1, 34), self.plan.XC, self.plan.YC - 1, 1, 1)
        if init: self.dev.launch("f_init", 0)
