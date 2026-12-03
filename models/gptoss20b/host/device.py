"""The device as the host sees it: simulator or CS-3, symbols in and out, the uploads of a region (gen/region.RegionPlan) wherever it
sits on the wafer, and the four-region engine (gen/wafer.WaferPlan)."""
import sys
import time

import numpy as np

from framework.gen.emit import HERE
from models.gptoss20b.config import GPTOSS20B
from models.gptoss20b.gen import pack
from models.gptoss20b.gen import pool as P
from models.gptoss20b.gen.region import LMAX, PMAX
from models.gptoss20b.ref import pool_engine, rope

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
        self.rt.memcpy_h2d(self.rt.get_id(sym), v.reshape(-1), x, y, w, h, v.shape[2], **self.kw)

    def get(self, sym, x, y, w, h, n, dtype=F32):
        b = np.zeros(w * h * n, U32)
        self.rt.memcpy_d2h(b, self.rt.get_id(sym), x, y, w, h, n, **self.kw)
        return b.view(dtype).reshape(h, w, -1)


class Region:
    """One region on the device: its weights, its position and cache, its hidden vector. Coordinates below are the region's own;
    `at` places (and mirrors) them."""

    def __init__(self, dev: Device, plan, blocks, at=HERE):
        self.dev, self.plan, self.blocks, self.at = dev, plan, blocks, at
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
        p, dev = self.plan, self.dev
        cells = pack.region_cells(self.blocks, p.W, p.H, p.vc)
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
        self.put_row("tab", np.tile(pack.glu_table(), (p.W, 1)), p.YC)
        vocab = [b for b in self.blocks if isinstance(b, (pack.Embedding, pack.Head))]
        if vocab:
            self.put_row("ctl", pack.column_tokens(vocab[0].w.shape[0], p.W, p.vc), p.YC)
        if p.LM:
            self.put("c32", pack.router_consts(self.blocks), p.XC, p.YC, 1, 1)
        if p.pool:
            self.put_row("c32", pack.band_consts(self.attn, p.W, rope.INV_FREQ), p.RH)
            for g, x in enumerate(p.group_x):
                s = np.stack([-8 * L.sinks[8 * g:8 * g + 8] for L in self.attn]).astype(F32).reshape(1, -1)
                for k in range(p.R):
                    self.put("c32", np.tile(s, (P.GW, 1)), x, p.RH + 1 + 5 * k + P.S_ROW, P.GW, 1)
        log("weights and constants uploaded")

    # ---- position and cache ----
    def set_position(self, t, cache=None, init=True):
        """The next position is t (init: f_init makes the PEs read it; the engine does that once for all regions). cache: per attention block (K, V) [positions, groups, 64] f16 with rows 0 .. t - 1 filled."""
        p, dev = self.plan, self.dev
        if not p.pool:
            if init: dev.launch("f_init", 0)
            return
        q, SF, D, LF = p.pool, p.pool.SF, P.D, p.pool.LF
        self.put_row("ctl", np.tile(np.array([t, 0], U32), (p.W, 1)), p.RH)
        for g, x in enumerate(p.group_x):
            kv = np.zeros((p.R, 4, P.GW, LF * 2 * SF * D + (q.NL - LF) * 2 * D), F16)
            nf = nw = 0
            for l, L in enumerate(self.attn if t and cache else []):
                at, slots = (nf * 2 * SF * D, SF) if L.full else (LF * 2 * SF * D + nw * 2 * D, 1)
                nf += L.full; nw += not L.full
                K, V = cache[l]
                u = np.arange(0 if L.full else max(0, t - P.WIN), t)
                r, col, sl = pool_engine.place(q, u, L.full)
                for c in range(4):
                    ix = at + sl[:, None] * D + np.arange(D)
                    kv[r[:, None], c, col[:, None], ix] = K[u, g][:, pool_engine.DIMS[c]]
                    kv[r[:, None], c, col[:, None], ix + slots * D] = V[u, g][:, pool_engine.DIMS[c]]
            for r in range(p.R):
                for c in range(4):
                    y = p.RH + 1 + 5 * r + P.ROW_OF[c]
                    if t and cache:
                        self.put("w", kv[r, c], x, y, P.GW, 1)
                    self.put("ctl", np.stack([np.full(P.GW, t), (r << 16) | np.arange(P.GW)], 1).astype(U32), x, y, P.GW, 1)
        if init: dev.launch("f_init", 0)

    def stage_stamps(self):
        """The PEs' own time stamps of their last step, by role (csl/*.csl, `stats`). Differences within one PE are cycles; the PEs' clocks
        are not aligned with each other."""
        p = self.plan
        out = dict(stream=self.get_stream("stats", 8 + p.NB, U32), mid=self.get_row("stats", 8, p.YC, U32),
                   router=self.get("stats", p.XC, p.YC, 1, 1, 8, U32)[0, 0])
        if p.pool:
            out["band"] = self.get_row("stats", 8, p.RH, U32)
            out["pool"] = np.stack([np.stack([self.get("stats", x, p.RH + 1 + P.PR * k, P.GW, P.PR, 8, U32) for x in p.group_x])
                                    for k in (0, p.R - 1)])                  # [first and last page row, group, PE row, column, 8]
        return out

    def overflows(self):
        """Attention steps whose sums of weights came near the end of f32's range, since the start (0: none; csl/band.csl)."""
        return int(self.get_row("stats", 8, self.plan.RH, U32)[:, 4].sum()) if self.plan.pool else 0

    # ---- closed token loop (a region with the embedding: csl/router.csl) ----
    def start_turn(self, prompt, max_new, stops=()):
        p = self.plan
        self.turn_ctl = [len(prompt), max_new, *(list(stops) + [0xFFFFFFFF] * 3)[:3]]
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
    region index -> blocks (a production region is ~8 GB in host memory: one at a time)."""

    def __init__(self, dev: Device, wafer, blocks):
        self.dev, self.blocks = dev, blocks
        self.regions = [Region(dev, p, [], at) for p, at in zip(wafer.regions, wafer.at)]
        self.driver = self.regions[0]
        pool = wafer.regions[0].pool
        self.max_positions = min(GPTOSS20B.max_positions, pool.positions - 4 if pool else 1 << 31)           # guesses run up to 3 ahead
        self.has_checkpoint = True
        self.guesses = (0, 0)                                                # of the last turn: fed, right
        self.parts, self.part = [], PMAX                                     # tokens per prompt part (tests make it smaller)

    def load(self):
        for k, r in enumerate(self.regions):
            b = self.blocks(k) if callable(self.blocks) else self.blocks[k]
            log(f"region {k}: blocks read")
            r.blocks, r.attn = b, [x for x in b if isinstance(x, pack.AttnLayer)]
            r.load()
            r.set_position(0, init=False)                                    # every pool PE learns its page
            r.blocks = r.attn = None
        self.dev.launch("f_init", 0)

    def overflows(self): return sum(r.overflows() for r in self.regions)

    # Only while no token is under way: between turns. One launch each, nothing is uploaded.
    def new_conversation(self): self.dev.launch("f_init", 1)
    def checkpoint(self): self.dev.launch("f_init", 2)
    def restore(self): self.dev.launch("f_init", 3)

    def feed(self, tokens):
        """Read tokens into the conversation without keeping an answer: a turn of one token, which is dropped (a turn's last token is
        never fed). Returns the cycles."""
        d, n0 = self.driver, len(self.parts)
        for a in range(0, len(tokens), self.part):
            d.start_turn(tokens[a:a + self.part], 1)
            while not d.poll()[2]:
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
        toks, tsc = [], []
        while True:
            n_res, n_gen, done, t0, *self.guesses = d.poll()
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
