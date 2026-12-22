"""A small wafer (gen/wafer.py small) with random layers and its twin: what every region is loaded with, and a position's way through all of them."""
import numpy as np

from models.inkling2_mini.host.arith import F32
from ..gen.region import PASSES
from ..ref import region_engine as ref
from . import make_region


class SmallWafer:
    """Every region's control words are those of the same place in the model: the region before the loop begins it (layer 0), the loop's first and last region have layers 6 and 17, the last region ends with the last mixing."""

    def __init__(self, w, seed=3):
        self.w, (F, L), N = w, w.loop, len(w.spots)
        self.made = [make_region.make(q, seed=seed + r) for r, q in enumerate(w.plans)]
        self.last = np.random.default_rng(seed + 100).normal(0, 1, w.p0.D).astype(F32)
        self.ctl = []
        for r, q in enumerate(w.plans):
            part = 0 if r < F else 1 if r <= L else 2
            o = [(1, 2, 4)[part]] * q.NB                                                         # finished states in the mixing
            if r in (0, F, L + 1): o[0] = (0, 1, 3)[part] | 16 | (32 if r == F else 0)           # a block of layers begins
            if r == L: o[-1] |= 64
            if r == N - 1: o[-1] |= 128
            self.ctl.append(o)
        self.order = [*range(F)] + [r for _ in range(PASSES) for r in range(F, L + 1)] + [*range(L + 1, N)]
        self.reset()

    def reset(self):
        self.hists = [{} for _ in self.made]
        self.bands = [ref.Band(q, *m) if q.pool else ref.stub_band for q, m in zip(self.w.plans, self.made)]

    def load(self, regions):
        for rg, m, c in zip(regions, self.made, self.ctl): rg.load(*m, c, last=self.last)

    def visit(self, r, S, G, tag):
        S, G, tag, _ = ref.visit(self.w.plans[r], *self.made[r], self.ctl[r], S, tag, G, self.hists[r], self.bands[r], self.last)
        if self.ctl[r][-1] & 64 and (tag >> 20) & 3 != PASSES - 1:                              # csl/stream.csl early_out, csl/root.csl next_pass
            S = S.copy(); S[3], S[4] = S[2], S[5]
            G = G.copy(); G[3, :6] = G[2, :6]; G[3, 3] = G[2, 2]; G[:6, 3] = G[3, :6]
            tag += 1 << 20
        return S, G, tag

    def wave(self, h, first):
        """h [n][D], the positions from `first` on -> per position (states [6][D], tag) behind the last region. An application sees the positions in their order, which is all that matters."""
        n, D = len(h), self.w.p0.D
        pts = []
        for i in range(n):
            S = np.zeros((6, D), F32); S[5] = h[i]
            pts.append((S, np.zeros((6, 8), F32), first + i | (n - 1) << 22))
        for r in self.order: pts = [self.visit(r, *p) for p in pts]
        return [(S.reshape(6, D), tag) for S, _, tag in pts]
