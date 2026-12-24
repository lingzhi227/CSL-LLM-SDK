"""The whole wafer as the host sees it: weights in, bundles at the ends of the chain of regions (until the vocabulary strip stands there: host/engine.py)."""
import numpy as np

from models.inkling2_mini.host.device import Device, log
from models.inkling2_mini.vit.host import OnDevice
from ..encoder import PREFIX, weights
from ..gen import real
from ..gen.wafer import CAP, WaferPlan
from ..tools import convert
from .region import RegionOnDevice

U32, F32 = np.uint32, np.float32


class WaferOnDevice:
    def __init__(self, dev: Device, plan: WaferPlan):
        self.dev, self.plan = dev, plan
        self.regions = [RegionOnDevice(dev, p, at) for p, at in zip(plan.plans, plan.lays)]
        self.src, self.snk = self._line(plan.entry), self._line(plan.exit)         # (without the vocabulary strip)
        e = plan.encoder
        self.encoder = OnDevice(dev, e.s, e.x0, e.y0) if e else None
        self.done = 0                                                             # bundles that the sink has counted

    @staticmethod
    def _line(pes):
        """a line of PEs along the wafer's x: the host's rectangle, and the order of n in it"""
        xs = [x for x, _ in pes]
        return (min(xs), pes[0][1], len(xs), 1), slice(None, None, 1 if xs[-1] > xs[0] else -1)

    def load(self, packed, ck):
        """weights from tools/convert.py's files, the pools' constants from the checkpoint"""
        for r, rg in enumerate(self.regions):
            d, ctl = convert.load(packed, r)
            rg.load_packed(d, ctl)
            if rg.plan.pool: rg.load_pool([(real.pool_record(ck, l), 1 / real.scales(l).att) for l in real.LAYERS[r]])
            log(f"region {r} loaded")
        if self.encoder: self.encoder.load(weights(ck.part(PREFIX))); log("image encoder loaded")

    def start(self): self.dev.launch("f_init", 0)

    def wave(self, h, first, polls=3000):
        """h [n][D]: the sums h that n positions from `first` on begin with (their embeddings) -> the states [n][6][D] behind the last region, or None after a stall"""
        p, n = self.plan, len(h)
        assert n <= CAP
        b = np.zeros((p.RH, CAP, 97), U32)
        b[:, :n, 0] = [first + i | (n - 1) << 22 for i in range(n)]
        b[p.p0.cell_y, :n, 81:] = np.asarray(h, F32).reshape(n, p.H, 16).transpose(1, 0, 2).view(U32)
        (r, o), (s, q) = self.src, self.snk
        self.dev.put("bundles", b[o], *r)
        self.dev.put("ctl", np.full(p.RH, n, U32), *r)
        self.dev.launch("f_run")
        for _ in range(polls):
            have = self.dev.get("ctl", *s, 1, U32)
            if (have >= self.done + n).all(): break
        else: self.state(have); return None
        got = self.dev.get("bundles", *s, CAP * 97, U32)[0][q].reshape(p.RH, CAP, 97)[:, [(self.done + i) % CAP for i in range(n)]]
        at = lambda r, k: int(np.median(self.dev.get("stats", *r, CAP, U32)[0][:, k].astype(np.int64)))
        self.times = [at(s, (self.done + i) % CAP) for i in range(n)]               # TSC at which the positions arrived
        self.cycles = (self.times[0] - at(r, 0)) & 0xFFFFFFFF                      # of the first position, from the source to the sink (the PEs' counters start within a few thousand cycles of each other)
        self.done += n
        self.tags = got[:, :, 0]
        return got[p.p0.cell_y, :, 1:].copy().view(F32).reshape(p.H, n, 6, 16).transpose(1, 2, 0, 3).reshape(n, 6, -1)

    def visit_times(self):
        """per region: cycles of the blocks of its last visit (stream PEs, median; the first one from the arrival of h on)"""
        o = []
        for rg in self.regions:
            st = rg.get_stream("stats", 8 + rg.plan.NB, U32).astype(np.int64)
            t = np.median(np.concatenate([st[:, :1], st[:, 8:]], 1) - st[:, :1], 0)
            o.append([int(v) for v in np.diff(t)])
        return o

    def state(self, have):
        """after a stall: which visit every stream line is in, and how far"""
        log(f"sink has {sorted(set(have.reshape(-1).tolist()))}")
        tags = lambda t: sorted({(int(v) & 0xFFFFF, int(v) >> 20 & 3) for v in t.reshape(-1)})
        for r, rg in enumerate(self.regions):
            p = rg.plan
            st = rg.get_stream("stats", 8 + p.NB, U32).astype(np.int64)
            ends = [sorted({int(v) for v in (st[:, 8 + i] - st[:, 0])})[:3] for i in range(p.NB)]
            log(f"region {r}: (position, pass) of the stream PEs {tags(rg.get_stream('bundle', 1, U32))}, of the root PE {tags(rg.get('bundle', p.XC, p.YC, 1, 1, 1, U32))}; cycles since the visit's start at the ends of its blocks {ends}")
