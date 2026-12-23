"""One region on the device: its weights and constants, a visit's bundle. Coordinates are the region's own; `at` places them."""
import numpy as np

from models.inkling2_mini.gen.place import HERE
from models.inkling2_mini.host.device import Device, log
from ..gen import pack, pool_data

U32, F32 = np.uint32, np.float32


def words(a):
    """any 16- or 32-bit array as u32 words along its last axis (an odd number of halves is filled up)"""
    a = np.ascontiguousarray(a)
    if a.dtype.itemsize == 2 and a.shape[-1] % 2: a = np.concatenate([a, np.zeros((*a.shape[:-1], 1), a.dtype)], -1)
    return np.ascontiguousarray(a).view(U32)


class RegionOnDevice:
    def __init__(self, dev: Device, plan, at=HERE):
        self.dev, self.plan, self.at = dev, plan, at
        self.xs, self.ys = self._runs(plan.cell_x), self._runs(plan.cell_y)

    @staticmethod
    def _runs(c):
        """(first coordinate, count, first index) of the runs of neighbouring coordinates"""
        out = []
        for i, v in enumerate(c):
            if out and out[-1][0] + out[-1][1] == v: out[-1][1] += 1
            else: out.append([v, 1, i])
        return [tuple(r) for r in out]

    def _runs_of(self, js):
        """(x, count, first column) of neighbouring PEs among the cell columns js"""
        return [(x, n, js[i]) for x, n, i in self._runs([self.plan.cell_x[j] for j in js])]

    def put(self, sym, data, x, y, w, h):
        """data [h][w][words] in local order"""
        self.dev.put(sym, self._turn(words(np.ascontiguousarray(data).reshape(h, w, -1))), *self.at.rect(x, y, w, h))

    def get(self, sym, x, y, w, h, n, dtype=F32):
        r = self.at.rect(x, y, w, h)
        return self._turn(self.dev.get(sym, *r, n, dtype), back=True)

    def _turn(self, a, back=False):
        """[local y][local x] <-> [wafer y][wafer x]: the host's rectangles are in wafer order"""
        u, v = self.at.u, self.at.v
        if back and u[0] == 0: a = a.transpose(1, 0, 2)                                        # wafer rows are local columns
        if not back and u[0] == 0: a = a[::v[0], ::u[1]].transpose(1, 0, 2)
        else: a = a[::v[0] or v[1], ::u[1] or u[0]]
        return np.ascontiguousarray(a)

    # ---- along the stream line / a line parallel to the mid line ----
    def put_stream(self, sym, data):
        for y, n, i in self.ys: self.put(sym, data[i:i + n], self.plan.XC, y, 1, n)

    def get_stream(self, sym, n, dtype=F32): return np.concatenate([self.get(sym, self.plan.XC, y, 1, k, n, dtype)[:, 0] for y, k, _ in self.ys])

    def put_line(self, sym, data, y):
        for x, n, j in self.xs: self.put(sym, data[j:j + n], x, y, n, 1)

    def get_line(self, sym, n, y, dtype=F32): return np.concatenate([self.get(sym, x, y, k, 1, n, dtype)[0] for x, k, _ in self.xs])
    def get_cells(self, sym, n, dtype=U32): return np.concatenate([np.concatenate([self.get(sym, x, y, w, h, n, dtype) for x, w, _ in self.xs], 1) for y, h, _ in self.ys], 0)

    # ---- weights and constants ----
    def load(self, blocks, scs, ctl, bands=12, last=None):
        self.load_packed(pack.region_data(self.plan, blocks, scs, last), ctl, bands)
        if self.plan.pool: self.load_pool([(L, 1 / s.att) for L, s in zip(blocks, scs) if isinstance(L, pack.Attention)])

    def load_pool(self, layers):
        """constants and tables of the band and the ring. layers: (record, 1 / scale of the A matrices) of the attention layers"""
        for sym, x, y, w, h, data in pool_data.uploads(self.plan.pool, [L for L, _ in layers], [k for _, k in layers]): self.put(sym, data, x, y, w, h)

    def load_old(self, heads):
        """everything that the old pool holds, from the twins of the KV heads (ref/pool_engine.py Head): for tests at long context"""
        for g, h in enumerate(heads):
            for sym, x, y, w, n, data in pool_data.old_uploads(self.plan.pool, g, h.oK, h.oV, h.ofk, h.ofv): self.put(sym, data, x, y, w, n)

    def old_differs(self, heads, pos, ps):
        """what the old pool kept of position pos, against the twins: per KV head {what: differing words} of the page that owns it"""
        p, o = self.plan.pool, []
        for g, h in enumerate(heads):
            (r, c), j = divmod(pos % h.PO, 4), pos // h.PO
            bad = {}
            for s in range(8):
                held = lambda q: tuple(x[:, s, 4 * r + c] for x in q) if h.int8 else q[:, s, 4 * r + c]
                want = pool_data.pack_old(held(h.oK), held(h.oV), p.CM)
                got = self.get("w", p.gx[g] + p.dx[pool_data.column_of(s, c)], p.yo + r, 1, 1, len(want) // 2, U32)[0, 0].view(np.uint16)
                at = np.where(got != want)[0]
                if len(at): bad[f"slice {s}"] = [len(at), [(int(i), hex(got[i]), hex(want[i])) for i in at[:4]]]
            f = self.get("c32", p.gx[g] + p.dx[pool_data.SOFT + c], p.yo + r, 1, 1, 2 + 2 * h.ofk[:, 0].size, F32)[0, 0][2:].reshape(2, p.passes, p.SP)[:, ps, j]
            if f[0] != h.ofk[ps, 4 * r + c, j] or f[1] != h.ofv[ps, 4 * r + c, j]: bad["fk, fv"] = [f.tolist(), float(h.ofk[ps, 4 * r + c, j]), float(h.ofv[ps, 4 * r + c, j])]
            if bad: o.append((g, bad))
        return o

    def load_packed(self, d, ctl, bands=12):
        """d: gen/pack.py region_data, perhaps from tools/convert.py's files"""
        p = self.plan
        cells = d["cells"]
        step = max(1, p.H // bands) if p.H > 64 else p.H                                       # (in the simulator a transfer costs a thousand cycles, whatever its size)
        rt = {int(j): i for i, j in enumerate(d["rt_cols"])} if p.LM else {}                  # the router columns have further words
        parts = [(x, j, j, n, cells) for x, n, j in self._runs_of([j for j in range(p.W) if j not in rt])] + [(x, j, rt[j], n, d["rt"]) for x, n, j in self._runs_of(sorted(rt))]
        for y, ny, i in self.ys:
            for k in range(0, ny, step):
                q = min(step, ny - k)
                for x, _, j, n, src in parts: self.put("w", src[i + k:i + k + q, j:j + n], x, y + k, n, q)
                if p.H > 64: log(f"cell rows {i + k} .. {i + k + q - 1} uploaded")
        self.put_stream("c32", d["stream"])
        c = np.array(ctl, U32)
        self.put_stream("ctl", np.repeat(c[None], p.H, 0))
        self.put("ctl", c, p.XC, p.YC, 1, 1)
        if p.LM: self.put("c32", d["root"], p.XC, p.YC, 1, 1)
        self.put_line("c32", d["mid"], p.YC)
        self.put_line("ctl", d["role"], p.YC)

    def put_bundle(self, S, G, tag):
        p = self.plan
        b = np.zeros((p.H, 97), U32); b[:, 0] = tag
        b[:, 1:] = np.asarray(S, F32).reshape(6, p.H, 16).transpose(1, 0, 2).reshape(p.H, 96).view(U32)
        self.put_stream("bundle", b)
        r = np.zeros(97, U32); r[0] = tag; r[1:49] = np.asarray(G, F32).reshape(-1).view(U32)
        self.put("bundle", r, p.XC, p.YC, 1, 1)

    def get_bundle(self):
        p = self.plan
        b = self.get_stream("bundle", 97, U32)
        r = self.get("bundle", p.XC, p.YC, 1, 1, 97, U32)[0, 0]
        return b[:, 1:].copy().view(F32).reshape(p.H, 6, 16).transpose(1, 0, 2), r[1:49].copy().view(F32).reshape(6, 8), int(r[0])
