"""The device as the host sees it: simulator or CS-3, symbols in and out, the uploads of a region (gen/region.RegionPlan) wherever it sits on the wafer."""
import sys
import time

import numpy as np

from framework.gen.emit import HERE
from models.gemma4.gen import pack
from models.gemma4.gen import pool as P
from models.gemma4.ref import rope

U16, U32, F32, F16 = np.uint16, np.uint32, np.float32, np.float16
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
            self._stop = self.rt.stop
        self.kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
        log("runtime up")

    def stop(self): self._stop()
    def launch(self, f, *args): self.rt.launch(f, *(np.int16(a) for a in args), nonblock=False)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1).view(U32)
        if not v.flags.writeable: v = v.copy()                               # (memcpy_h2d refuses views that cannot be written)
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **self.kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, -1)


class Region:
    """One region on the device: its weights, its position, its hidden vector. Coordinates below are the region's own; `at` places (and mirrors) them."""

    def __init__(self, dev: Device, plan, blocks=None, at=HERE):
        self.dev, self.plan, self.blocks, self.at = dev, plan, blocks, at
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

    # ---- along the stream column / the mid row ----
    def put_stream(self, sym, data):
        for y, n, i in self.ys: self.put(sym, data[i:i + n], self.plan.XC, y, 1, n)

    def get_stream(self, sym, n, dtype=F32):
        return np.concatenate([self.get(sym, self.plan.XC, y, 1, k, n, dtype)[:, 0] for y, k, _ in self.ys])

    def put_row(self, sym, data, y):
        for x, n, j in self.xs: self.put(sym, data[j:j + n], x, y, n, 1)

    def get_row(self, sym, n, y, dtype=F32):
        return np.concatenate([self.get(sym, x, y, k, 1, n, dtype)[0] for x, k, _ in self.xs])

    def get_cells(self, sym, n, dtype=U32):
        return np.concatenate([np.concatenate([self.get(sym, x, y, w, h, n, dtype) for x, w, _ in self.xs], 1) for y, h, _ in self.ys], 0)

    # ---- weights and constants ----
    def load(self, data=None, bands=12):
        """data: gen/pack.region_data of the region's blocks (made here if absent)."""
        p = self.plan
        d = data if data is not None else pack.region_data(p, self.blocks)
        cells = d["cells"]
        log(f"{cells.nbytes / 2**20:.0f} MiB of cell words")
        step = max(1, p.H // bands)
        for y, ny, i in self.ys:
            for k in range(0, ny, step):
                q = min(step, ny - k)
                for x, nx, j in self.xs: self.put("w", cells[i + k:i + k + q, j:j + nx], x, y + k, nx, q)
                if p.H > 64: log(f"cell rows {i + k} .. {i + k + q - 1} uploaded")
        js = [int(j) for j in d["rt_cols"]]                                   # the router columns again, with their further words
        for y, ny, i in self.ys:
            for x, nx, j0 in self._runs([p.cell_x[j] for j in js]): self.put("w", d["rt"][i:i + ny, j0:j0 + nx], x, y, nx, ny)
        self.put_stream("c32", d["stream"])
        self.put_row("tab", np.tile(pack.gelu_table(), (p.W, 1)), p.YC)
        self.put_row("ctl", (16 * (np.arange(p.W) % 2)).astype(U32)[:, None], p.YC)
        if p.LM: self.put("c32", d["router"], p.XC, p.YC, 1, 1)
        if p.band: self.load_pool(d["wqk"])
        log("weights and constants uploaded")

    def load_pool(self, wqk):
        """Constants of the band row, and every pool PE's page."""
        p = self.plan
        c = np.zeros((p.W, 12 + len(p.kinds)), F32)
        c[:, 12:] = wqk
        winv, finv = rope.inv_freq(False), rope.inv_freq(True)
        for j in range(p.W):
            if p.wpool and pack.column_slice(j): s = pack.column_slice(j)[1]; c[j, :8] = winv[8 * s:8 * s + 8]
            if p.fpool and pack.full_slice(j) and pack.full_slice(j)[1] < P.FROT: s = pack.full_slice(j)[1]; c[j, 8:12] = finv[4 * s:4 * s + 4]
        self.put_row("c32", c, p.RH)
        for q, y, n, width in ((p.wpool, p.RH + 1, p.win[0], P.USED), (p.fpool, p.fpool.yf if p.fpool else 0, p.full[0] if p.full else 0, P.FUSED)):
            for x in q.gx if q else (): self.put("ctl", np.tile(np.arange(n, dtype=U32)[:, None, None], (1, width, 1)), x, y, width, n)

    def set_position(self, t, init=True):
        """The next pass is position t (a region without one before it: later the tag counts by itself)."""
        self.put("h", np.r_[np.zeros(16, U32), np.array([t], U32)].reshape(1, 1, 17), self.plan.XC, self.plan.YC - 1, 1, 1)
        if init: self.dev.launch("f_init", 0)

    def stage_stamps(self):
        """The PEs' own time stamps of their last block, by role (csl/*.csl, `stats`). Differences within one PE are cycles; the PEs' clocks are not aligned with each other."""
        p = self.plan
        o = dict(cell=self.get_cells("stats", 8), stream=self.get_stream("stats", 8 + p.NB, U32), mid=self.get_row("stats", 8, p.YC, U32),
                 router=self.get("stats", p.XC, p.YC, 1, 1, 8, U32)[0, 0])
        if p.wpool:
            n = p.win[0]
            o.update(band=self.get_row("stats", 8, p.RH, U32), slice_cols=[j for j in range(p.W) if pack.column_slice(j)],
                     cache=np.concatenate([self.get("stats", x, p.RH + 1, P.SC, n, 8, U32) for x in p.wpool.gx], 1), softmax=np.concatenate([self.get("stats", x + P.SC, p.RH + 1, 1, n, 8, U32) for x in p.wpool.gx], 1))
        return o


class Wafer:
    """All regions of a gen/wafer.WaferPlan, and the vocabulary strip with the token loop. Without the strip the host gives the hidden vector of a position to the first region and takes it from the last."""

    def __init__(self, dev: Device, plan):
        self.dev, self.plan = dev, plan
        self.regions = [Region(dev, p, None, at) for p, at in zip(plan.regions, plan.at)]
        self.strip = Strip(dev, plan.strip) if plan.strip else None

    def load_strip(self, rows, norm):
        """rows(a, b): embedding of tokens a .. b - 1, f16 (Strip.load); norm: the model's last norm, f32 [hidden]"""
        self.strip.load(rows)
        self.regions[-1].put_stream("tab", np.asarray(norm, F32).reshape(self.plan.H, 16).view(U32))
        log("vocabulary strip loaded")

    def load_drafter(self, w):
        """w: host/drafter.Packed"""
        from models.gemma4.host.drafter import SHAPE, DrafterArray
        q = self.plan.strip.draft
        DrafterArray(self.dev, q, SHAPE, at=(q.x0, q.y0)).load(w)
        log("drafter's array loaded")
        self.strip.load_own(w.own, w.own_mult)

    def hidden(self):
        """The regions' hidden vectors as they are: after a turn those of its last position"""
        return np.stack([g.get_stream("h", 16).reshape(-1) for g in self.regions])

    def stage_cycles(self): return [self.region_cycles(g) for g in self.regions]

    def load(self, source):
        """source(r): the region's blocks, or its gen/pack.region_data"""
        for r, g in enumerate(self.regions):
            d = source(r)
            g.load(d if isinstance(d, dict) or hasattr(d, "files") else pack.region_data(g.plan, d))
            log(f"region {r} loaded")

    def set_position(self, t):
        self.regions[0].set_position(t, init=False)
        self.dev.launch("f_init", 0)

    def run(self, h, want_cycles=True):
        """One position. Returns the last region's hidden vector and the cycles of every region from the arrival of h to its end."""
        first, last = self.regions[0], self.regions[-1]
        first.put_stream("h", h.reshape(self.plan.H, 16))
        self.dev.launch("f_run")
        out = last.get_stream("h", 16).reshape(-1)
        return out, [self.region_cycles(g) for g in self.regions] if want_cycles else None

    @staticmethod
    def region_cycles(g):
        st = g.get_stream("stats", 8 + g.plan.NB, U32).astype(np.int64)
        return int(np.median((st[:, 7 + g.plan.NB] - st[:, 0]) & 0xFFFFFFFF))


class Strip:
    """The vocabulary strip (gen/strip.Strip): the embedding and the drafter's head, turns of the token loop."""

    def __init__(self, dev: Device, plan):
        self.dev, self.plan = dev, plan

    def load(self, rows):
        """rows(a, b): the embedding of tokens a .. b - 1 as f16 [tokens, hidden]; the rows past the vocabulary are made here (copies of row 0)"""
        p = self.plan
        def words(lo, hi):
            w = np.asarray(rows(lo, hi), F16).reshape(-1, p.NT, p.TC, 64).transpose(0, 2, 3, 1).reshape(-1, p.TC, 64 * p.NT)      # [row][column][value][token]
            return np.concatenate([w, np.zeros((*w.shape[:2], 1), F16)], 2) if w.shape[2] % 2 else w
        self._put_rows("w", words, "embedding")
        lo = np.array([p.lo(y) for y in range(p.height)], U32)
        first = [min(6, (32 - 24 * c % 32) // 4) for c in range(p.TC)]                                        # groups of four inputs of the drafter's head before the border of a block of 32
        for y0, n in self._runs([y for y in range(p.height) if y not in p.zone and y != p.RH]):
            self.dev.put("ctl", np.stack([np.broadcast_to(lo[y0:y0 + n, None], (n, p.TC)), np.broadcast_to(first, (n, p.TC))], 2).astype(U32), p.x0, y0, p.TC, n)
        for y0, n in self._runs(p.token_rows): self.dev.put("ctl", lo[y0:y0 + n], p.XP, y0, 1, n)

    def load_own(self, rows, mult):
        """The drafter's head: rows(a, b) -> 4-bit codes [tokens, its hidden size], steps [tokens, per 32 inputs]; mult brings the steps to numbers near 1"""
        p = self.plan
        def words(lo, hi):
            codes, steps = rows(lo, hi)
            c = np.full((hi - lo, 24 * p.TC), 8, U16)
            n = min(c.shape[1], codes.shape[1])
            c[:, :n] = codes[:, :n].astype(np.int16) + 8
            c = c.reshape(hi - lo, p.TC, 6, 4)
            st = np.concatenate([steps, np.zeros((hi - lo, p.TC + 1 - steps.shape[1] if p.TC >= steps.shape[1] else 1), F32)], 1)
            b = 24 * np.arange(p.TC) // 32
            st = (np.stack([st[:, b], st[:, b + 1]], 2) * mult).astype(F16).view(U16)                            # [token][column][two blocks]
            w = np.concatenate([c[..., 0] << 12 | c[..., 1] << 8 | c[..., 2] << 4 | c[..., 3], st], 2)          # [token][column][8]
            return np.ascontiguousarray(w.reshape(-1, p.NT, p.TC, 8).transpose(0, 2, 3, 1)).reshape(-1, p.TC, 8 * p.NT)
        self._put_rows("own", words, "drafter's head")

    def _put_rows(self, sym, words, what):
        """words(a, b): the content of the rows of tokens a .. b - 1, 16-bit [row][column][..]"""
        p = self.plan
        for k in range(0, len(p.token_rows), 64):
            for y0, n in self._runs(p.token_rows[k:k + 64]):
                self.dev.put(sym, np.ascontiguousarray(words(p.lo(y0), p.lo(y0) + n * p.NT)).view(U32), p.x0, y0, p.TC, n)
            if p.height > 100: log(f"{what}: rows up to {p.token_rows[min(k + 63, len(p.token_rows) - 1)]} uploaded")

    @staticmethod
    def _runs(ys):
        out = []
        for y in ys:
            if out and sum(out[-1]) == y: out[-1][1] += 1
            else: out.append([y, 1])
        return [tuple(r) for r in out]

    def start_turn(self, prompt, max_new, stops=(), guesses=8):
        p = self.plan
        stops = (list(stops) + [0xFFFFFFFF] * 3)[:3]
        assert 0 < len(prompt) <= P_MAX, "a prompt of this length goes in as several turns"
        self.dev.put("prompt", np.array(prompt, U32), p.XP, p.yd, 1, 1)
        self.ctl = np.array([len(prompt), max_new, *stops, guesses], U32)
        self.dev.put("ctl", self.ctl, p.XP, p.yd, 1, 1)
        self.dev.launch("f_run")

    def end_soon(self):
        """The turn under way ends with its next token."""
        self.ctl[1] = 1
        self.dev.put("ctl", self.ctl, self.plan.XP, self.plan.yd, 1, 1)

    def counters(self):
        """[results, generated, done, TSC at the start, guesses fed, right ones, position of the turn's first token, of the next one's]. The words are read while the driver works: after `done` they are read again."""
        get = lambda: self.dev.get("cnt", self.plan.XP, self.plan.yd, 1, 1, 8, U32)[0, 0]
        c = get()
        return get() if c[2] else c

    def read_log(self, n):
        """(token, TSC) of the first n generated tokens of the turn (n <= the driver's log)"""
        return self.dev.get("log", self.plan.XP, self.plan.yd, 1, 1, 2 * n, U32)[0, 0].reshape(n, 2)

    def vocabulary_cycles(self):
        """Cycles of the last pass through the vocabulary, {part: [smallest, middle, largest] over the PEs}: in the table's PEs from the head's packet to the products and to the next id, in the PEs behind the
        rows from the logits to the best one sent. A part is None if most PEs have a later packet in already (a guess that nobody waited for).
        With a drafter the last packets of a run are those of the model's own head, not of the drafter's."""
        p = self.plan
        t = np.concatenate([self.dev.get("stats", p.x0, y0, p.TC, n, 8, U32).reshape(-1, 8) for y0, n in self._runs(p.token_rows)]).astype(np.int64)
        g = np.concatenate([self.dev.get("stats", p.XP, y0, 1, n, 8, U32).reshape(-1, 8) for y0, n in self._runs(p.token_rows)]).astype(np.int64)
        def part(a, i, j):
            d = (a[:, j] - a[:, i]) & 0xFFFFFFFF
            d = d[d < 1 << 31]
            return [int(v) for v in np.percentile(d, (0, 50, 100))] if 2 * len(d) > len(a) else None
        return {"head packet to products": part(t, 0, 1), "head packet to id": part(t, 0, 2), "logits to own best": part(g, 0, 1), "logits to best sent": part(g, 0, 2)}


P_MAX = 4096
