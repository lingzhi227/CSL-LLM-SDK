"""The vocabulary strip on the device, and the model as the serving layer sees it (framework/serve/session.py, `Engine interface`): turns of the resident conversation.

A turn: write the prompt and ctl, launch f_run, poll cnt, read the log. The driver works on its own; a read of several words is not atomic, so after `done` everything is read once more.
"""
import time
from typing import Callable, List, Sequence

import numpy as np

from models.inkling2_mini.host.device import Device, log
from ..config import MINI as M
from ..gen.vocab import D, LMAX, PMAX, X, Vocab
from ..images import FIRST

U32, F32, F16 = np.uint32, np.float32, np.float16
CLOCK = 749e6                                                          # Hz, of the CS-3's PEs
NONE = 0xFFFFFFFF
SNAPSHOT, BACK = 1 << 27, 1 << 28                                       # tag bits of a turn's first position (docs/pool.md, the way back)
STALL = 120.0                                                          # seconds without a new token after which a turn is given up
RESULTS, NEW, DONE, START, WAVES, GUESSES, RIGHT, NEXT, END = range(9)           # csl/driver.csl cnt


def runs(c):
    """[first, count] of the runs of neighbouring numbers"""
    out = []
    for v in c:
        if out and sum(out[-1]) == v: out[-1][1] += 1
        else: out.append([v, 1])
    return [tuple(r) for r in out]


class Tables:
    """What Strip.load takes, from the checkpoint. The embedding's rows are stored after their norm, f16(2^ke w rms(e)); the head's as they are, f16 2^kh, kh the largest power of two that fits."""

    def __init__(self, ck, ke=0):
        self.ck, self.wn, self.we, self.ke = ck, ck.f32("norm.weight"), ck.f32("embed_norm.weight"), ke
        raw = ck.raw("unembed.weight")                                 # BF16
        top = max(int((raw[a:a + 4096] & 0x7FFF).max()) for a in range(0, len(raw), 4096))
        self.kh = 14 + 127 - (top >> 7)                                # the largest value lies in 2^14 .. 2^15
        self.scale = F32(2.0 ** -ke)

    def _rows(self, name, a, b):
        x = self.ck.raw(name)[a:b]
        o = np.zeros((b - a, x.shape[1]), F32)
        o[:len(x)] = (x.astype(U32) << 16).view(F32)
        return o

    def emb(self, a, b):
        e = self._rows("embed.weight", a, b)
        return (self.we * (e * (1 / np.sqrt(np.square(e).mean(-1, keepdims=True) + F32(M.EPS)))) * F32(2.0 ** self.ke)).astype(F16)

    def head(self, a, b): return (self._rows("unembed.weight", a, b) * F32(2.0 ** self.kh)).astype(F16)

    def load_to(self, strip): strip.load(self.emb, self.head, self.wn, self.scale, M.TOKENS)


class Strip:
    def __init__(self, dev: Device, plan: Vocab): self.dev, self.p, self.scale, self.free, self.turns = dev, plan, F32(1), 0, 0          # (free: the next row with free slots, counted without the special one)

    # ---- tables and constants ----
    def load(self, emb: Callable, head: Callable, wn, scale, count, step=48):
        """emb(a, b), head(a, b): rows a .. b - 1 of the tables as f16 [tokens][hidden] (zeros past their end); wn [hidden]: weights of the last norm; scale: 2^-k of the embedding; count: tokens of the head that count.
        emb None: only the constants"""
        p, dev = self.p, self.dev
        self.scale = F32(scale)
        for y0, n in runs(p.rows):
            for y in range(y0, y0 + n, step) if emb else ():
                k = min(step, y0 + n - y)
                a = p.lo(y); b = a + k * p.NT
                e, h = (np.asarray(f(a, b), F16).reshape(k, p.NT, p.TC, D) for f in (emb, head))
                w = np.concatenate([e.transpose(0, 2, 1, 3).reshape(k, p.TC, -1), h.transpose(0, 2, 3, 1).reshape(k, p.TC, -1)], 2)          # [token][value], [value][token]
                dev.put("w", np.ascontiguousarray(w).view(U32), p.x0, y, p.TC, k)
                if p.height > 100: log(f"vocabulary rows up to {y + k - 1} uploaded")
            lo = np.array([p.lo(y) for y in range(y0, y0 + n)])
            dev.put("ctl", np.repeat(np.array([[p.lo(y), p.slot(y)] for y in range(y0, y0 + n)], U32)[:, None], p.TC, 1), p.x0, y0, p.TC, n)
            dev.put("ctl", np.stack([lo, np.clip(count - lo, 0, p.NT)], 1).astype(U32), p.XP, y0, 1, n)
        dev.put("ctl", np.arange(p.TC, dtype=U32), p.x0, p.yd, p.TC, 1)
        i = 0
        for y, n in runs(p.look_rows()): dev.put("ctl", np.arange(i, i + n, dtype=U32), p.XL, y, 1, n); i += n
        self.put_line(p.entry, "ctl", [p.entry_ctl(i) for i in range(p.H + 1)], U32)
        self.put_line(p.entry, "c32", np.full((p.H + 1, 1), scale), F32)
        self.put_line(p.exit, "ctl", [p.exit_ctl(i) for i in range(p.H + 1)], U32)
        self.put_line(p.exit, "c32", np.insert(np.asarray(wn, F32).reshape(p.H, X), p.YC, 0, 0), F32)

    landed = True                                                     # False: without the wait below, for a test of what goes wrong then

    def put_vectors(self, x):
        """x [n][hidden] f32: vectors that are no token's, those of images, into free slots of the table PEs -> the id of the first one, the others' follow. The slots are a ring, the oldest are written over: all that one turn feeds
        must go in with one call, after the turn before is over.
        A copy returns before its data has landed, and the turn is started by another PE, the driver. So one word of every PE is read back: a PE does what the host wants in order."""
        p = self.p
        n = -(-len(x) // p.NI)
        assert n < p.height - 1, "more vectors than slots"
        if self.free + n > p.height - 1: self.free = 0
        r, self.free = self.free, self.free + n
        b = np.zeros((n, p.NI, p.TC, D), F16)
        b.reshape(-1, p.hidden)[:len(x)] = x / self.scale
        b, rows = np.ascontiguousarray(b.transpose(0, 2, 1, 3)), p.rows[r:r + n]
        for y, k in runs(rows): self.dev.put("slots", b[rows.index(y):][:k], p.x0, y, p.TC, k)
        if self.landed:
            for y, k in runs(rows): self.dev.get("slots", p.x0, y, p.TC, k, 1, U32)
        return p.slot(rows[0])

    def put_line(self, line, sym, a, dtype):
        """a [local index][words] to the entry or the exit line"""
        self.dev.put(sym, np.ascontiguousarray(np.asarray(a, dtype)[::line.step]), min(line.at(0), line.at(self.p.H)), line.y, self.p.H + 1, 1)

    def get_line(self, line, sym, n, dtype=U32, y=None):
        a = self.dev.get(sym, min(line.at(0), line.at(self.p.H)), line.y if y is None else y, self.p.H + 1, 1, n, dtype)[0]
        return a[::line.step]

    # ---- turns ----
    def driver(self, sym, n): return self.dev.get(sym, self.p.XL, self.p.yd, 1, 1, n, U32)[0, 0]

    def start_turn(self, prompt, max_new, position, before=(NONE, NONE), stops=(), wave=6, guesses=0, flags=0):
        """position: of the prompt's first token; before: the token before it and the one before that; wave: positions of a prompt's wave; guesses: of a wave, at most;
        flags: SNAPSHOT or BACK"""
        assert 0 < len(prompt) <= PMAX and len(stops) <= 4 and 1 <= wave <= 8 and 0 <= guesses <= 7 and position + len(prompt) + max_new <= self.p.tokens_known
        stops = (list(stops) + [NONE] * 4)[:4]
        self.dev.put("prompt", np.array(prompt, U32), self.p.XL, self.p.yd, 1, 1)
        self.turns += 1
        self.dev.put("ctl", np.array([0, len(prompt), max_new, position, *before, wave, guesses, *stops, flags, self.turns], U32), self.p.XL, self.p.yd, 1, 1)
        self.dev.launch("f_run")

    def end_soon(self):
        """the turn under way ends with its next token"""
        self.dev.put("ctl", np.array([1], U32), self.p.XL, self.p.yd, 1, 1)

    def counters(self):
        c = self.driver("cnt", 9)
        return self.driver("cnt", 9) if c[DONE] else c

    def state(self):
        """who has done how much: the first thing to look at when a turn does not end"""
        p, get = self.p, lambda x, w, n: np.concatenate([self.dev.get("stats", x, y, w, k, n, U32) for y, k in runs(p.rows)])
        t, k, e = get(p.x0, p.TC, 6), get(p.XP, 1, 5), self.dev.get("stats", p.x0, p.yd, p.TC, 1, 2, U32)[0]
        span = lambda a: [int(a.min()), int(a.max())]
        return dict(driver=self.driver("cnt", 9).tolist(), tokens_at_the_tables=span(t[..., 5]), embeddings_sent=span(e[:, 0]), head_packets_sent=span(e[:, 1]), head_packets_at_the_tables=span(t[..., 4]), rows_summed=span(k[..., 3]), rows_picked=span(k[..., 4]))

    def wait(self, pause=0.002, limit=None):
        t0 = time.time()
        while not (c := self.counters())[DONE]:
            if limit and time.time() - t0 > limit: raise TimeoutError(f"the turn does not end: {self.state()}")
            time.sleep(pause)
        return c

    def read_log(self, n):
        """[token, logit (bits), runner-up's logit (bits), TSC] of the first n <= LMAX tokens of the turn"""
        return self.driver("log", 4 * n).reshape(n, 4)


    def read_text(self, a, b):
        """tokens at the positions a .. b - 1 of the conversation, from the lookup column (csl/lookup.csl)"""
        PB, SB, blocks = self.p.look
        S = 1 << SB
        t = np.concatenate([self.dev.get("look", self.p.XL, y, 1, n, blocks * (S + 2), U32)[:, 0] for y, n in runs(self.p.look_rows())]).reshape(1 << PB, blocks, S + 2)[:, :, 2:]
        return t.transpose(1, 0, 2).reshape(-1)[a:b].tolist()


class Engine:
    has_checkpoint = True

    def __init__(self, strip: Strip, max_positions, wave=6, guesses=7, buffer=PMAX, vector=None):
        """wave: positions of a prompt's wave; guesses: of a wave, at most; buffer: tokens of a prompt that go to the driver at once; vector(id) -> [hidden] of an image token (images.py)"""
        self.buffer, self.s, self.max_positions, self.wave, self.most = buffer, strip, min(max_positions, strip.p.tokens_known), wave, guesses
        self.vector, self.upload_s = vector, 0.0                       # (upload_s: seconds that image vectors took on their way to the wafer, all together)
        self.text: List[int] = []                                      # the tokens the wafer has been fed, image tokens by the ids of their slots
        self.mark = self.flags = 0
        self.guesses = (0, 0)
        self.logits = []                                               # of the last turn, per token [its logit, the runner-up's]

    def new_conversation(self): self.text, self.flags = [], 0
    def checkpoint(self): self.mark, self.flags = len(self.text), self.flags or SNAPSHOT           # (with BACK the wafer has the snapshot of this position already)
    def restore(self): self.text, self.flags = self.text[:self.mark], BACK

    def _slots(self, ids):
        """ids as the wafer knows them: the vectors of image tokens go into slots first"""
        at = [i for i, t in enumerate(ids) if t >= FIRST]
        if at:
            x = np.stack([self.vector(ids[i]) for i in at])
            t = time.monotonic()
            first = self.s.put_vectors(x)
            self.upload_s += time.monotonic() - t
            for k, i in enumerate(at): ids[i] = first + k
        return ids

    def _start(self, ids, max_new, stops=(), guesses=0):
        ids = self._slots(ids)
        before = ([NONE, NONE] + self.text)[-2:]
        self.s.start_turn(ids, max_new, len(self.text), (before[1], before[0]), stops, self.wave, guesses, self.flags)
        self.flags = 0
        self.text += ids

    def feed(self, ids: Sequence[int]):
        """Read ids, no answer. A turn is over when its last token has left the driver: the regions are still busy with it. -> cycles"""
        cycles = 0
        for k in range(0, len(ids), self.buffer):
            self._start(list(ids[k:k + self.buffer]), 0)
            c = self.s.wait(limit=STALL)
            cycles += (int(c[END]) - int(c[START])) & 0xFFFFFFFF
        return cycles

    def turn(self, ids, max_new, stops, on_tokens=None, cancelled=None):
        """Read ids and generate. The last token generated is not fed. -> (tokens, their time stamps, cycles from the start to the first token)"""
        head = (len(ids) - 1) // self.buffer * self.buffer
        before = self.feed(ids[:head]) if head else 0
        self._start(list(ids[head:]), max_new, stops, self.most)
        base = len(self.text)                                          # position of the first token generated
        out, cut, seen = [], False, time.monotonic()
        c = self.s.counters()
        while not (c[DONE] and len(out) >= int(c[NEW])):
            n, had = int(c[NEW]), len(out)
            if n > had:
                g = self.s.read_log(min(n, LMAX))                      # a ring: read while it fills
                c = self.s.counters()
                kept = max(had, int(c[NEW]) - LMAX + 1)                # entries before this one may have been overwritten, if the host was slow: the lookup column has their tokens
                new = [g[i % LMAX] for i in range(kept, n)]
                if kept > had:
                    t = new[0][3] if new else c[START]                 # (their times are lost)
                    new = [np.array([x, 0, 0, t], U32) for x in self.s.read_text(base + had, base + min(kept, n))] + new
                out += new
                seen = time.monotonic()
                if on_tokens: on_tokens([int(v[0]) for v in new])
            if not cut and cancelled and cancelled(): cut = True; self.s.end_soon()
            if time.monotonic() - seen > STALL: raise TimeoutError(f"no new token for {STALL:.0f} s: {self.s.state()}")
            if n == had: time.sleep(0.003); c = self.s.counters()
        self.guesses = (int(c[GUESSES]), int(c[RIGHT]))
        g = np.array(out, U32).reshape(-1, 4)
        tokens = [int(v) for v in g[:, 0]]
        self.logits = g[:, 1:3].astype(U32).view(F32).tolist()
        self.text += tokens[:-1]
        return tokens, g[:, 3].astype(np.int64), before + ((int(g[0, 3]) - int(c[START])) & 0xFFFFFFFF)
