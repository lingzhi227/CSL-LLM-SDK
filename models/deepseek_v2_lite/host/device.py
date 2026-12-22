"""The device as the host sees it: simulator or CS-3, symbols in and out, the uploads of a region (gen/region.RegionPlan) wherever it
sits on the wafer, and the four-region engine (gen/wafer.WaferPlan)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from framework.gen.emit import HERE
from models.deepseek_v2_lite.config import DSV2LITE
from models.deepseek_v2_lite.gen import pack
from models.deepseek_v2_lite.gen.region import LMAX, PMAX
from models.deepseek_v2_lite.gen.shape import D, GU, NH
from models.deepseek_v2_lite.host import packed
from models.deepseek_v2_lite.ref import pool_engine, rope

BIAS = Path(__file__).resolve().parents[1] / "data/score_bias.json"          # the heads' biases
U32, F32, F16 = np.uint32, np.float32, np.float16
T0 = time.monotonic()


def log(m):
    print(f"[{time.monotonic() - T0:7.1f} s] {m}", file=sys.stderr, flush=True)


class Device:
    """out = compiled directory (simulator) or artifact (CS-3). 32-bit transfers only; data is (height, width, words)."""

    def __init__(self, out, mode="sim", threads=16, trace=False):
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
            self.rt = SdkRuntime(str(out), get_platform(None, SimfabConfig(num_threads=threads, suppress_trace=not trace, dump_core=False),
                                                        SdkTarget.WSE3))
            self.rt.load(); self.rt.run()
            self._stop = self.rt.stop
        self.kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
        log("runtime up")

    def stop(self): self._stop()
    def launch(self, f, *args): self.rt.launch(f, *(np.int16(a) for a in args), nonblock=False)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1).view(U32)
        v = v if v.flags.writeable else v.copy()                             # (memcpy_h2d refuses read-only memory maps)
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **self.kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, -1)


class Stall(RuntimeError):
    """The wafer has given no result for a long time."""


class Region:
    """One region on the device: its weights, its position and cache, its hidden vector. Coordinates below are the region's own;
    `at` places (and mirrors) them."""

    def __init__(self, dev: Device, plan, blocks, at=HERE):
        self.dev, self.plan, self.blocks, self.at = dev, plan, blocks, at
        self.max_guesses = 3                                                 # tokens fed ahead at most (csl/router.csl); 0: plain decoding
        self.attn = [b for b in blocks if isinstance(b, pack.AttnLayer)]
        self.xs = self._runs(plan.cell_x)                                    # (first x, count, first index)
        self.ys = self._runs(plan.cell_y)

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1)
        if self.at.flip:
            self.dev.put(sym, v[::-1], *self.at.xy(x, y + h - 1), w, h)
        else:
            self.dev.put(sym, v, *self.at.xy(x, y), w, h)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        if self.at.flip:
            return self.dev.get(sym, *self.at.xy(x, y + h - 1), w, h, n, dtype)[::-1]
        return self.dev.get(sym, *self.at.xy(x, y), w, h, n, dtype)

    @staticmethod
    def _runs(c):
        out = []
        for i, v in enumerate(c):
            if out and out[-1][0] + out[-1][1] == v:
                out[-1][1] += 1
            else:
                out.append([v, 1, i])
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
        return np.concatenate([np.concatenate([self.get(sym, x, y, w, h, n, dtype) for x, w, _ in self.xs], 1)
                               for y, h, _ in self.ys], 0)

    # ---- weights and constants ----
    def load(self, bands=12):
        p = self.plan
        cells = pack.region_cells(self.blocks, p.W, p.H, p.vc, p.shape)
        log(f"{cells.nbytes / 2**20:.0f} MiB of cell words packed")
        step = max(1, p.H // bands)
        for y, ny, i in self.ys:
            for k in range(0, ny, step):
                q = min(step, ny - k)
                for x, nx, j in self.xs:
                    self.put("w", cells[i + k:i + k + q, j:j + nx], x, y + k, nx, q)
                log(f"cell rows {i + k}..{i + k + q} uploaded")
        c32, w = pack.stream_consts(self.blocks)
        self.put_stream("c32", c32)
        self.put_stream("w", w)
        self.put_row("c32", pack.mid_consts(self.blocks, p.W), p.YC)
        self.put_row("tab", np.tile(pack.sigma_table(), (p.W, 1)), p.YC)
        vocab = [b for b in self.blocks if isinstance(b, (pack.Embedding, pack.Head))]
        if vocab:
            self.put_row("ctl", pack.column_tokens(vocab[0].w.shape[0], p.W, p.vc), p.YC)
        if p.LM:
            self.put("c32", pack.router_consts(self.blocks), p.XC, p.YC, 1, 1)
        if p.pool:
            self.put_row("c32", pack.band_consts(self.attn, p.W, p.shape, rope.INV_FREQ), p.RH)
        log("weights and constants uploaded")

    # ---- range of the softmax ----
    def put_bias(self, bias):
        """bias [attention layers, 16]: what the softmax PEs add to a head's scores (log2) so that the sums stay inside f32's range (csl/softmax.csl)."""
        p, q = self.plan, self.plan.pool
        for k in range(q.R):
            self.put("nkb", np.tile(-np.asarray(bias, F32).ravel(), (q.PW, 1)), 0, p.RH + q.y_of(k, p.shape.S_ROW), q.PW, 1)

    def seen(self, clear=False):
        """[attention layers, 2, 16]: the smallest and the largest log2 of the sum of a head's weights over all steps since the last clearing, bias included."""
        p, q = self.plan, self.plan.pool
        x = next(q.col(g, u) for g in range(p.W // GU) for u in range(GU) if q.band_kind(g, u) == 0)
        w = self.get("seen", x, p.RH, 1, 1, 2 * q.NL * NH)[0, 0].reshape(q.NL, 2, NH)
        if clear:
            self.put("seen", np.zeros((1, 2 * q.NL * NH), F32), x, p.RH, 1, 1)
        with np.errstate(all="ignore"):
            return np.stack([-np.log2(w[:, 1]), np.log2(w[:, 0])], 1)

    # ---- position and cache ----
    def set_position(self, t, caches=None, init=True):
        """The next position is t. caches: per attention block a ref/region_engine.Cache with rows 0 .. t - 1 filled. init: f_init makes the PEs read it
        (the engine does that once for all regions)."""
        p = self.plan
        if p.pool:
            q, s = p.pool, p.shape
            page = lambda k: np.stack([np.full(q.PW, t), (k << 16) | np.arange(q.PW)], 1).astype(U32)
            y = lambda k, r: p.RH + q.y_of(k, r)
            for k in range(q.R):
                kv = np.zeros((s.slices, q.PW, q.NL, q.SF, D), F16)
                if t and caches:
                    row, col, sl = pool_engine.place(q, np.arange(t))
                    here = np.nonzero(row == k)[0]
                    for l, c in enumerate(caches):
                        for g in range(s.slices):
                            kv[g, col[here], l, sl[here]] = c.N[here, D * g:D * g + D] if g < s.nl else c.K[here, g - s.nl]
                for r in range(s.PR):
                    g = s.slice_at(r)
                    if g != s.ctl and t and caches:
                        self.put("kv", kv[g], 0, y(k, r), q.PW, 1)
                    self.put("ctl", page(k), 0, y(k, r), q.PW, 1)
            self.put_row("ctl", np.tile(np.array([t, 0], U32), (p.W, 1)), p.RH)
        if init: self.init(0)

    def init(self, op):
        self.dev.launch("f_init", op)
        self.fence()

    def fence(self):
        """After f_init: a launch does not wait for the PEs, and a pass may overtake it on a band PE, which works on its angles for 10,000 cycles. Reading
        a word from every band and pool PE waits for them."""
        p, q = self.plan, self.plan.pool
        if q:
            self.get_row("ctl", 2, p.RH, U32)
            self.get("ctl", 0, p.RH + q.y_of(0, 0), q.PW, p.shape.PR * q.R, 1, U32)

    def stage_stamps(self):
        """The PEs' own time stamps of their last step, by role (csl/*.csl, `stats`). Differences within one PE are cycles; the PEs' clocks
        are not aligned with each other."""
        p = self.plan
        out = dict(stream=self.get_stream("stats", 8 + p.NB, U32), mid=self.get_row("stats", 8, p.YC, U32),
                   router=self.get("stats", p.XC, p.YC, 1, 1, 8, U32)[0, 0])
        return out

    def overflows(self):
        """Attention steps whose sums of weights came near the end of f32's range, since the start (0: none; csl/band.csl)."""
        return int(self.get_row("stats", 8, self.plan.RH, U32)[:, 4].sum()) if self.plan.pool else 0

    # ---- closed token loop (a region with the embedding: csl/router.csl) ----
    def start_turn(self, prompt, max_new, stops=()):
        p = self.plan
        self.turn_ctl = [len(prompt), max_new, *(list(stops) + [0xFFFFFFFF] * 3)[:3], self.max_guesses]
        self.put("prompt", np.array(prompt, U32), p.XC, p.YC, 1, 1)
        self.put("ctl", np.array(self.turn_ctl, U32), p.XC, p.YC, 1, 1)
        self.dev.launch("f_run")

    def stop_turn(self):
        """End the turn under way at its next token."""
        self.turn_ctl[1] = 1
        self.put("ctl", np.array(self.turn_ctl, U32), self.plan.XC, self.plan.YC, 1, 1)

    def poll(self):
        """(results so far, generated tokens, done, tsc at the turn's start, guesses fed, right ones)."""
        return [int(v) for v in self.get("cnt", self.plan.XC, self.plan.YC, 1, 1, 6, U32)[0, 0]]

    def tokens(self, a, b):
        """Generated tokens a .. b - 1 of the turn and their tsc stamps. The device's log is a ring of LMAX: b - a <= LMAX and token a
        not yet overwritten."""
        out, k = [], a
        while k < b:
            at = k % LMAX
            n = min(b - k, LMAX - at)
            out.append(self.get_log(at, n))
            k += n
        v = np.concatenate(out) if out else np.zeros(0, U32)
        return v[0::2].astype(int).tolist(), v[1::2].astype(np.int64)

    def get_log(self, at, n):
        """Entries at .. at + n - 1 of the log. Transfers start at the symbol, so the words before them come along: polling reads at most
        the log (16 KB)."""
        return self.get("log", self.plan.XC, self.plan.YC, 1, 1, 2 * (at + n), U32)[0, 0][2 * at:]


class Engine:
    """The whole model on the wafer: regions of a WaferPlan, one closed token loop. blocks: the regions' blocks, or a function
    region index -> blocks or packed arrays (host/packed.py; a production region is ~5 GB in host memory: one at a time)."""

    def __init__(self, dev: Device, wafer, blocks):
        self.dev, self.blocks = dev, blocks
        self.regions = [Region(dev, p, [], at) for p, at in zip(wafer.regions, wafer.at)]
        self.driver = self.regions[0]
        self.first = packed.first_layers(wafer)
        pool = wafer.regions[0].pool
        self.max_positions = min(DSV2LITE.max_positions, pool.positions - 4 if pool else 1 << 31)           # guesses run up to 3 ahead
        self.has_checkpoint = True
        self.guesses = (0, 0)                                                # of the last turn: fed, right
        self.stall_s = 120.0 if dev.mode == "hw" else float("inf")           # no new result for so long: Stall (the slowest prompt part takes 2 s)
        self.parts, self.part = [], PMAX                                     # tokens per prompt part (tests make it smaller)

    def load(self):
        for k, r in enumerate(self.regions):
            b = self.blocks(k) if callable(self.blocks) else self.blocks[k]
            log(f"region {k}: weights read")
            if isinstance(b, dict):
                packed.upload(r, b, log)
            else:
                r.blocks, r.attn = b, [x for x in b if isinstance(x, pack.AttnLayer)]
                r.load()
            r.set_position(0, init=False)                                    # every pool PE learns its page
            r.blocks = r.attn = None
        if BIAS.exists():
            self.put_bias(json.loads(BIAS.read_text())["bias"])
        self.init(0)

    def init(self, op):
        self.dev.launch("f_init", op)
        for r in self.regions:
            r.fence()

    def overflows(self): return sum(r.overflows() for r in self.regions)

    def put_bias(self, table):
        """table [27 layers, 16 heads]: Region.put_bias for the whole model (data/score_bias.json, tools/score_bias.py)."""
        for r, a in zip(self.regions, self.first):
            r.put_bias(table[a:a + r.plan.NL])

    def seen(self, clear=False):
        """[27 layers, 2, 16]: Region.seen for the whole model."""
        return np.concatenate([r.seen(clear) for r in self.regions])

    # Only while no token is under way: between turns. One launch each, nothing is uploaded.
    def new_conversation(self): self.init(1)
    def checkpoint(self): self.init(2)
    def restore(self): self.init(3)

    def _moves(self, seen, c):
        """seen: the counters at their last change and when that was."""
        now, c = time.monotonic(), tuple(c[:3])
        if c != seen[0]:
            return c, now
        if now - seen[1] > self.stall_s:
            raise Stall(f"no new result for {self.stall_s:.0f} s; results, generated tokens, done: {c}")
        return seen

    def save_state(self, d):
        """The PEs' time stamps of their last step and the stored latents' first slice, to files in directory d: shows after a stall which PEs stopped and where
        (docs/lessons.md). Reads only; a PE in an endless loop would not answer."""
        d.mkdir(parents=True, exist_ok=True)
        for k, r in enumerate(self.regions):
            p, q = r.plan, r.plan.pool
            np.savez_compressed(d / f"region{k}_stages.npz", cnt=np.array(self.driver.poll(), np.int64), **r.stage_stamps())
            if q:
                np.savez_compressed(d / f"region{k}_band.npz", band=r.get_row("stats", 8, p.RH, U32))
                ys = [(a, b, p.RH + q.y_of(a, b)) for a in range(q.R) for b in range(p.shape.PR)]
                np.savez_compressed(d / f"region{k}_pool.npz", **{f"row{a}_{b:02d}": r.get("stats", 0, y, q.PW, 1, 8, U32)[0] for a, b, y in ys})
                s0 = next(b for b in range(p.shape.PR) if p.shape.slice_at(b) == 0)
                np.savez_compressed(d / f"region{k}_kv.npz", **{f"row{a}": r.get("kv", 0, p.RH + q.y_of(a, s0), q.PW, 1, q.NL * q.SF * D // 2, U32)[0] for a in range(q.R)})
            log(f"region {k}: state saved to {d}")

    def feed(self, tokens):
        """Read tokens into the conversation without keeping an answer: a turn of one token, which is dropped (a turn's last token is
        never fed). Returns the cycles."""
        d, n0 = self.driver, len(self.parts)
        for a in range(0, len(tokens), self.part):
            d.start_turn(tokens[a:a + self.part], 1)
            seen = (None, 0.0)
            while True:
                c = d.poll()
                if c[2]:
                    break
                seen = self._moves(seen, c)
                time.sleep(0.001)
            self.parts.append((len(tokens[a:a + self.part]), int((d.tokens(0, 1)[1][0] - d.poll()[3]) & 0xFFFFFFFF)))
        return sum(c for _, c in self.parts[n0:])

    def turn(self, prompt, max_new, stops=(), poll_s=0.0, on_tokens=None, cancelled=None, trace=False):
        """Run one turn; returns the tokens, their tsc stamps and the cycles from the start to the first token. A prompt longer than the device's buffer goes in parts; self.parts is then
        [(tokens, cycles from the part's start to its result)]. on_tokens(list) gets new tokens as they come; cancelled() true ends the turn early."""
        d, self.parts = self.driver, []
        head = (len(prompt) - 1) // self.part * self.part
        self.feed(prompt[:head])
        d.start_turn(prompt[head:], max_new, stops)
        toks, tsc, seen = [], [], (None, 0.0)
        while True:
            n_res, n_gen, done, t0, *self.guesses = c = d.poll()
            seen = self._moves(seen, c)
            if trace:
                log(f"results {n_res}, generated {n_gen}, guesses {self.guesses}")
            if n_gen - len(toks) > LMAX:
                raise RuntimeError("the host read the token log too late")
            if n_gen > len(toks) and (done or on_tokens or n_gen - len(toks) > LMAX // 4):
                a, b = d.tokens(len(toks), n_gen)
                toks += a
                tsc.append(b)
                if on_tokens:
                    on_tokens(a)
            if cancelled and not done and cancelled():
                d.stop_turn()
                cancelled = None
            if done:
                tsc = np.concatenate(tsc)
                self.parts.append((len(prompt) - head, int((tsc[0] - t0) & 0xFFFFFFFF)))
                return toks, tsc, sum(c for _, c in self.parts)
            time.sleep(poll_s)
