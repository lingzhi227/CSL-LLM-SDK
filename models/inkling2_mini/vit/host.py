"""The encoder region as the host sees it.

    e = OnDevice(dev, INKLING, x0, y0); e.load(weights, factor)
    v = e.encode(tiles_u8, rows, columns, height, width)             # [tiles][OUT] f16, times the factor;  e.seconds: {pixels, encoder, results}, e.cycles
"""
import time

import numpy as np

from .pack import corners, ctl, fill, packed, pic, pixels, place
from .shape import Shape

U32, F16 = np.uint32, np.float16


class OnDevice:
    pause = .001                                                      # seconds between two looks at a picture's end: every look takes the PEs a few thousand cycles

    def __init__(self, dev, s: Shape, x0=0, y0=0): self.dev, self.s, self.x0, self.y0, self.image, self.seconds, self.cycles = dev, s, x0, y0, 0, {}, 0

    def _put(self, sym, a, x=0, y=0):
        h, w = a.shape[:2]
        self.dev.put(sym, np.ascontiguousarray(a).reshape(h, w, -1), self.x0 + x, self.y0 + y, w, h)

    def load(self, w, factor=1.0):
        """w: pack.Weights"""
        s, H, p = self.s, self.s.H, packed(self.s, w, factor)
        self.corners = corners(s, w)
        self._put("weights", p["w"])
        for k in ("lp", "fix", "places"): self._put(k, p[k][:, None], s.W)
        for k in ("bias", "trig"): self._put(k, p[k], 0, H + s.R[0])
        self._put("place", place(s)[..., None])

    def start(self, tiles_u8, rows, columns, height, width):
        """tiles_u8 [tiles][side][side][3], 0 where the picture, height x width pixels, does not reach"""
        s, n = self.s, len(tiles_u8)
        t = time.monotonic()
        side = tiles_u8.shape[1] // 2
        self.seconds = {}
        px, fills = pixels(s, tiles_u8, n), fill(self.corners, height, width)
        self._part("packing", t)
        self._start(px, n, rows, columns, fills, (height // side, width // side))

    def _part(self, name, since):
        t = time.monotonic(); self.seconds[name] = t - since
        return t

    def _start(self, px, n, rows, columns, fills, filled):
        s = self.s
        self.image += 1; self.n = n
        t, batches = time.monotonic(), s.counts(n)[1]
        used = -(-batches // s.CAP)                                      # pixel rows with batches; whole ones go, but of a single one only its batches
        self._put("px", px[:used, :, :batches], 0, s.H + s.R[0] + s.R[1])
        t = self._part("pixels", t)
        self._put("fill", np.ascontiguousarray(fills.reshape(9, s.H, 2).transpose(1, 0, 2))[:, None], s.W)
        every = lambda a, h, w: np.broadcast_to(a, (h, w, len(a)))
        word = pic(self.image, n, columns)
        self._put("ctl", every(ctl(s, self.image, n, rows, columns, filled), s.H, 1), s.W)
        self._put("pic", every(word[:1], s.H, s.W)); self._put("pic", every(word, sum(s.R), s.W), 0, s.H)
        self.t = self._part("control", t)
        self.dev.launch("f_run")

    def done(self): return bool((self.stats()[:, 0] == self.image).all())
    def stats(self): return self.dev.get("stats", self.x0 + self.s.W, self.y0, 1, self.s.H, 4, U32)[:, 0]

    def result(self, limit=60.):
        s = self.s
        while not self.done():
            time.sleep(self.pause)
            if time.monotonic() - self.t > limit: raise TimeoutError(f"the encoder does not end: batches of rows that came to the stream column {np.unique(self.stats()[:, 3]).tolist()}")
        self.seconds["encoder"] = time.monotonic() - self.t; t = time.monotonic()
        op = s.out + s.out % 2
        v = self.dev.get("x", self.x0 + s.W, self.y0, 1, s.H, self.n * op // 2, U32).reshape(s.H, -1).view(F16).reshape(s.H, self.n, op)[:, :, :s.out]
        self.seconds["results"] = time.monotonic() - t
        c = self.stats(); self.cycles = int(((c[:, 2] - c[:, 1]) & 0xFFFFFFFF).max())
        return v.transpose(1, 0, 2).reshape(self.n, -1)[:, :s.OUT]

    def encode(self, tiles_u8, rows, columns, height, width, limit=60.):
        self.start(tiles_u8, rows, columns, height, width)
        return self.result(limit)
