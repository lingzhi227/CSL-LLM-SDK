"""A region (gen/region.RegionPlan) wherever it lies on the wafer: its weights and constants (gen/pack.py: cells,
stream, mid, router), read back before any launch.

Coordinates of a region are its own (x, y < N + 1); `at` (framework/gen/emit.Place) puts them on the wafer, mirrored
north-south if at.flip.
"""
import numpy as np

from .device import log

U32, F32 = np.uint32, np.float32


class Region:
    def __init__(self, dev, plan, at):
        self.dev, self.plan, self.at = dev, plan, at
        # (first local coordinate, count, first index) on both sides of the stream column / mid row
        self.half = [(0, plan.XC, 0), (plan.XC + 1, plan.N - plan.XC, plan.XC)]

    # ---- rectangles in local coordinates; d [h][w][n] as the region has them
    def _y(self, y, h): return self.at.xy(0, y + h - 1 if self.at.flip else y)[1]
    def put(self, sym, d, x, y):
        d = np.asarray(d)
        h, w = d.shape[:2]
        self.dev.put(sym, d[::-1] if self.at.flip else d, self.at.x0 + x, self._y(y, h), w, h)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        v = self.dev.get(sym, self.at.x0 + x, self._y(y, h), w, h, n, dtype)
        return v[::-1] if self.at.flip else v

    def put_cells(self, sym, d, cols=None):
        for y, n, i in self.half:
            for x, w, j in self.half:
                js = [k for k in range(j, j + w) if cols is None or k in cols]
                if js:
                    assert js == list(range(js[0], js[-1] + 1))
                    self.put(sym, d[i:i + n, js[0]:js[-1] + 1], x + js[0] - j, y)

    def get_cells(self, sym, n, dtype=F32):
        return np.concatenate([np.concatenate([self.get(sym, x, y, w, h, n, dtype) for x, w, _ in self.half], 1)
            for y, h, _ in self.half], 0)

    def put_stream(self, sym, d):
        for y, n, i in self.half: self.put(sym, d[i:i + n, None], self.plan.XC, y)

    def get_stream(self, sym, n, dtype=F32):
        return np.concatenate([self.get(sym, self.plan.XC, y, 1, h, n, dtype)[:, 0] for y, h, _ in self.half])

    def put_mid(self, sym, d):
        for x, n, j in self.half: self.put(sym, d[None, j:j + n], x, self.plan.YC)

    def get_mid(self, sym, n, dtype=F32):
        return np.concatenate([self.get(sym, x, self.plan.YC, w, 1, n, dtype)[0] for x, w, _ in self.half])

    def load(self, d, bands=4, name=""):
        """d: the arrays of gen/pack.py (cells, stream, mid, router), e.g. a file of tools/pack_wafer.py"""
        c = d["cells"]
        k = c["wm"].shape[-1] - int(c["rt_words"])
        self.put_cells("hd", c["hd"])
        self.put_cells("wm", c["wm"][..., :k])
        self.put_cells("wm", c["wm"], [int(j) for j in c["rt_cols"]])
        for y, n, i in self.half:
            m = max(1, -(-n // bands))
            for r in range(0, n, m):
                for x, w, j in self.half: self.put("wx", c["wx"][i + r:i + min(n, r + m), j:j + w], x, y + r)
        for part, put in (("stream", self.put_stream), ("mid", self.put_mid)):
            for s, v in d[part].items(): put(s, v)
        self.put("c32", np.asarray(d["router"]["c32"])[None, None], self.plan.XC, self.plan.YC)
        if self.plan.rtr: self.put_cells("rtw", self.plan.route_words(self.at))  # the cells' own routes, set in f_init
        if name:
            log(f"{name}: {sum(np.asarray(v).nbytes for p in d.values() if isinstance(p, dict) for v in p.values() if hasattr(v, 'nbytes')) / 2 ** 20:.0f} MiB sent")

    def barrier(self, d):
        """reads back a word of every PE and the cells' heads, compares those"""
        assert (self.get_cells("hd", 2, U32) == d["cells"]["hd"]).all(), "cells' hd"
        if self.plan.rtr:
            assert (self.get_cells("rtw", self.plan.NRT,
                U32) == self.plan.route_words(self.at)).all(), "cells' route words"
        self.get_stream("stats", 1, U32)
        self.get_mid("stats", 1, U32)
        self.get("stats", self.plan.XC, self.plan.YC, 1, 1, 1, U32)
