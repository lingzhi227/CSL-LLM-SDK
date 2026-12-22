"""One GPU serving engine, step by step, in the way vLLM 0.19 works (version 3 of 4 December).  Version 1 is in git at c00919b and failed the validation (data/derived/s1_validation_result.csv); version 2, at b2d6701,
had TTFT and the time of a call within 5 % but TPOT only within 14 % (s1_validation2_result.csv), because its table knew conversations of equal length only.

Every step writes one token for each conversation that is writing and uses the rest of its token budget to read prompts in the order of arrival.  The time of a step:

    nobody writes:   s0 + (cost of the tokens read, by their depth in the conversation)
    somebody writes: write(number of conversations, mean context);  if the same step also reads: s0 + (what the writers add to a reading step, measured) + (cost of the tokens read), at least write + cost.
                     Reason: steps that only write run from recorded CUDA graphs, steps that read do not.

write() is a measured table (gpu/vllm_serve.py), interpolated.  s0, the cost of a token at a depth and a fixed delay r0 per call are fitted to the measured single reads of the same runs, never to a replay.

Memory, from the source of vLLM (v1/core: block_pool, single_type_kv_cache_manager, kv_cache_coordinator, scheduler), because version 1 had only "room for so many tokens" and was wrong at high load:
  * one pool of blocks for all kinds of layers.  A block that nobody uses any more keeps its content until it is needed; the one that was given back first is taken first.
  * GPT-OSS: full-attention layers and window layers each take a block for every 16 tokens.  Window blocks are given back as soon as the window has moved on, so every token read or written also leaves rubbish behind.
  * Qwen3.8: blocks hold 784 tokens.  Each of the three groups of recurrent layers takes a new block for its state at the end of every step that reads, and at every 784th token written.  Prompts are read in whole blocks, the rest in a step of
    its own.  A conversation can only be taken up again where such a state exists.
  * a call starts only if its whole prompt fits into the blocks nobody uses; a writer that finds no block throws out the call that started last."""
import bisect
import heapq
import json
import math
from collections import OrderedDict

import numpy as np

SPECS = {"gptoss20b": dict(b=128, kind="window", w=1, tokens=950_528),             # 8 real blocks of 16 tokens are handled as one
         "qwen38_27b": dict(b=784, kind="state", w=3, tokens=1_439_424)}           # pool in tokens: vLLM's "GPU KV cache size" times the number of groups


def steps_of(spec, hit, total, budget=4096):
    """sizes of the steps in which a lonely prompt is read"""
    out, done = [], hit
    while done < total:
        n = chunk(spec, done, total, budget)
        out.append(n); done += n
    return out


def chunk(spec, done, total, left):
    n = min(left, total - done)
    if spec["kind"] == "state":
        last = total // spec["b"] * spec["b"]
        if done < last:
            n = min(n, last - done) // spec["b"] * spec["b"]
    return n


class Tables:
    def __init__(self, model, files):
        self.spec, self.w, rows, self.outside = SPECS[model], {}, [], 0
        b = self.spec["b"]
        for f in files:
            d = json.load(open(f))
            for x in d["write"]:
                if "ms_per_step" in x:
                    self.w.setdefault(x["context"], {})[x["conversations"]] = x["ms_per_step"] / 1e3
            for x in d["read"]:
                rows.append((0, x["old"] + x["new"], x["from_empty_s"]))
                if x["old"]:
                    rows.append((x["cached"] if self.spec["kind"] == "state" else x["old"], x["old"] + x["new"], x["with_prefix_cache_s"]))
        self.wc = sorted(self.w)
        self.w1 = self.w[self.wc[0]][1]
        self.nodes = sorted({0, *(r[0] // 1000 * 1000 for r in rows if r[0])})
        self.nodes = [x for i, x in enumerate(self.nodes) if i == 0 or x - self.nodes[i - 1] > 2000]
        A, y = [], []
        for hit, total, t in rows:
            k = steps_of(self.spec, hit, total)
            A.append([1.0 / t, len(k) / t] + [v / t for v in self._hats(hit, total)]); y.append(1.0)
        A, y, use = np.array(A), np.array(y), list(range(len(A[0])))
        while True:                                                         # least squares of the relative errors; what would come out negative is left out
            x = np.zeros(A.shape[1])
            x[use], *_ = np.linalg.lstsq(A[:, use], y, rcond=None)
            if x.min() >= 0:
                break
            use.remove(int(x.argmin()))
        self.r0, self.s0, self.rho = float(max(0, x[0])), float(max(0, x[1])), [float(v) for v in x[2:]]
        self.fit_error = float(np.abs(A @ x - 1).max())
        self.fit_median = float(np.median(np.abs(A @ x - 1)))
        self.cum = [0.0]
        for (a, p), (c, q) in zip(zip(self.nodes, self.rho), zip(self.nodes[1:], self.rho[1:])):
            self.cum.append(self.cum[-1] + (c - a) * (p + q) / 2)

        self.x = {}                                                         # what the writers add to a step that also reads, measured (`mix` of gpu/vllm_serve.py): beyond the time of the same reading alone
        for f in files:
            for m in json.load(open(f)).get("mix", []):
                if "seconds" in m and m["read"] >= 60000:
                    k = len(steps_of(self.spec, 0, m["read"], 4096 - m["conversations"]))
                    self.x.setdefault(m["context"], {}).setdefault(m["conversations"], []).append((m["seconds"] - self.read_alone(0, m["read"])) / k)
        self.x = {c: {n: max(0.0, sum(v) / len(v)) for n, v in d.items()} for c, d in self.x.items()}

        self.u = None                                                       # conversations of different lengths, measured (`uneven` of gpu/vllm_serve.py): the longest one costs more than its share
        rows = [(m["conversations"], sum(m["contexts"]) / len(m["contexts"]), max(m["contexts"]), m["ms_per_step"] / 1e3) for f in files for m in json.load(open(f)).get("uneven", []) if "ms_per_step" in m]
        if rows:
            rows += [(n, c, c, t) for c, d in self.w.items() for n, t in d.items()]
            A = np.array([self._form(n, me, mx) for n, me, mx, _ in rows]) / np.array([[r[3]] for r in rows])
            self.u, *_ = np.linalg.lstsq(A, np.ones(len(rows)), rcond=None)
            self.u = [float(v) for v in self.u]

    @staticmethod
    def _form(n, mean, longest):
        """a step that writes, as a straight line of: number of conversations, all positions, the longest conversation, and the same times the number up to four.  Fitted to measured steps of equal and unequal conversations, never to a replay"""
        return 1.0, n, n * mean / 1e5, longest / 1e5, min(n, 4) * longest / 1e5

    def uneven(self, n, mean, longest):
        """factor on the table, which has equal lengths only"""
        if self.u is None or n < 2 or longest <= mean:
            return 1.0
        f = lambda mx: sum(a * b for a, b in zip(self.u, self._form(n, mean, mx)))
        return max(1.0, f(longest) / f(mean))

    def extra(self, n, ctx, write):
        """n writers of mean context ctx in a step that reads"""
        e = max(0.0, write - self.w1)
        if self.x:
            cs = sorted(self.x)
            at = lambda c: self._line([0, *sorted(self.x[c])], [0.0, *[self.x[c][k] for k in sorted(self.x[c])]], n)
            v = self._line([0, *cs], [0.0, *[at(c) for c in cs]], ctx)
            if ctx > cs[-1]:                                                # longer than measured: the writers' scans grow with the context
                v *= ctx / cs[-1]
            e = max(e, v)
        return e

    def _hats(self, lo, hi):
        """integral of every node's triangle over [lo, hi]"""
        n, out = self.nodes, [0.0] * len(self.nodes)
        for i in range(len(n)):
            a, c = n[i], n[i + 1] if i + 1 < len(n) else 10 ** 9
            l, h = max(lo, a), min(hi, c)
            if h <= l:
                continue
            if i + 1 == len(n):
                out[i] += h - l
            else:
                u, v = (l - a) / (c - a), (h - a) / (c - a)
                out[i + 1] += (c - a) * (v * v - u * u) / 2
                out[i] += (h - l) - (c - a) * (v * v - u * u) / 2
        return out

    def _cost(self, d):
        """reading everything from 0 to depth d"""
        n = self.nodes
        i = bisect.bisect_right(n, d) - 1
        if i + 1 == len(n):
            return self.cum[i] + (d - n[i]) * self.rho[i]
        u = (d - n[i]) / (n[i + 1] - n[i])
        return self.cum[i] + (d - n[i]) * (self.rho[i] + (self.rho[i + 1] - self.rho[i]) * u / 2)

    def tokens(self, n, done):
        return self._cost(done + n) - self._cost(done)

    def read_alone(self, hit, total):
        return self.r0 + self.s0 * len(steps_of(self.spec, hit, total)) + self.tokens(total - hit, hit)

    @staticmethod
    def _line(xs, ys, x):
        if len(xs) == 1 or x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_right(xs, x)
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])

    def _w1(self, c, n):
        t = self.w[c]
        xs = sorted(t)
        if n > xs[-1]:                                                      # more conversations than were measured at this context: the last slope goes on (the room for the cache ends there anyway)
            self.outside += 1
            s = (t[xs[-1]] - t[xs[-2]]) / (xs[-1] - xs[-2]) if len(xs) > 1 else 0.0
            return t[xs[-1]] + s * (n - xs[-1])
        return self._line(xs, [t[x] for x in xs], n)

    def write(self, n, ctx, longest=0):
        return self._write(n, ctx) * self.uneven(n, ctx, longest)

    def _write(self, n, ctx):
        i = bisect.bisect_right(self.wc, ctx)
        if i == 0 or i == len(self.wc):
            return self._w1(self.wc[max(0, i - 1)], n)
        a, c = self.wc[i - 1], self.wc[i]
        p = self._w1(a, n)
        return p + (self._w1(c, n) - p) * (ctx - a) / (c - a)


class Pool:
    def __init__(self, spec):
        self.spec, self.empty, self.lru, self.lruw, self.ref = spec, spec["tokens"] // spec["b"], OrderedDict(), 0, {}
        self.unique = 0

    def free(self):
        return self.empty + self.lruw

    def has(self, k):
        return k in self.lru or k in self.ref

    def take(self, k, w):
        """a new block (or w of them) with the coming content k"""
        while self.empty < w:
            _, x = self.lru.popitem(last=False)
            self.lruw -= x; self.empty += x
        self.empty -= w
        self.lru_drop(k)
        self.ref[k] = [1, w]

    def lru_drop(self, k):
        if k in self.lru:
            w = self.lru.pop(k)
            self.lruw -= w; self.empty += w

    def touch(self, k):
        if k in self.ref:
            self.ref[k][0] += 1
        else:
            w = self.lru.pop(k)
            self.lruw -= w
            self.ref[k] = [1, w]

    def release(self, k, keep=True):
        r = self.ref[k]
        r[0] -= 1
        if r[0]:
            return
        del self.ref[k]
        if not keep:                                                        # not full, so nobody can find it: it waits in the queue like the others, under a name of its own
            self.unique += 1
            k = ("x", self.unique)
        elif k in self.lru:
            self.lru_drop(k)
        self.lru[k] = r[1]
        self.lruw += r[1]


class Call:
    __slots__ = ("sid", "prompt", "old", "out", "arrive", "done", "first", "end", "made", "hit", "data", "keys", "full", "second", "sfirst", "total")

    def __init__(self, sid, prompt, old, out, arrive, data=None, keys=None):
        self.sid, self.prompt, self.old, self.out, self.arrive, self.data, self.keys = sid, prompt, old, out, arrive, data, keys
        self.done = self.made = self.hit = 0
        self.first = self.end = None
        self.full, self.second, self.sfirst = [], [], 0
        self.total = prompt                                                 # what has to be read before the next token: the prompt, after a throw-out also the answer so far


class Engine:
    def __init__(self, tables, budget=4096, seats=16):
        self.t, self.spec, self.budget, self.seats = tables, tables.spec, budget, seats
        self.b, self.kind, self.weight = self.spec["b"], self.spec["kind"], self.spec["w"]
        self.pool = Pool(self.spec)
        self.now, self.waiting, self.running, self.fresh = 0.0, [], [], []
        self.ver, self.count = {}, 0                                        # conversation -> number of the call that wrote each of its blocks
        self.busy, self.steps, self.thrown = 0.0, 0, 0

    def add(self, sid, prompt, old, out, arrive, data=None, blocks=None):
        """blocks: numbers of 512-token blocks for calls that share prefixes; otherwise the conversation's own history counts"""
        self.count += 1
        b, n = self.b, (prompt + out) // self.b + 2
        if blocks is not None:
            c = self.count
            keys = [("h", j, blocks[((j + 1) * b - 1) // 512]) if (j + 1) * b <= min(prompt, 512 * len(blocks)) else (sid, j, -c) for j in range(n)]
        else:
            v = self.ver.setdefault(sid, [])
            keep = old // b
            del v[keep:]
            v.extend([self.count] * (n - len(v)))
            keys = [(sid, j, v[j]) for j in range(n)]
        c = Call(sid, prompt, old, out, arrive, data, keys)
        (self.fresh if self.running else self.waiting).append(c)            # the next step is planned while the last one runs (asynchronous scheduling): a call that comes while the engine works is seen one step later
        return c

    # ---- blocks of one call
    def _hit(self, c):
        """number of blocks that are still there and can be used"""
        p, h, top = self.pool, 0, (c.total - 1) // self.b
        while h < top and p.has(("f",) + c.keys[h]):
            h += 1
        while h > 0 and not p.has(("s",) + c.keys[h - 1]):                  # the window or the state that ends there must exist too
            h -= 1
        return h

    def _enter(self, c, h):
        for j in range(h):
            self.pool.touch(("f",) + c.keys[j])
            c.full.append(("f",) + c.keys[j])
        if h:
            k = ("s",) + c.keys[h - 1]
            self.pool.touch(k)
            c.second, c.sfirst = [k if self.kind == "window" else (k, h - 1)], h - 1
        else:
            c.second, c.sfirst = [], 0
        c.done = h * self.b

    def _need(self, c, length):
        f = max(0, -(-length // self.b) - len(c.full))
        return f + (f if self.kind == "window" else (self.weight if f else 0))

    def _grow(self, c, length):
        """blocks so that `length` tokens fit; False if there are not enough"""
        p, b = self.pool, self.b
        n = -(-length // b)
        if self.kind == "window":                                           # blocks that have left the window go back first
            while c.sfirst < max(0, c.done - 127) // b and c.second:
                p.release(c.second.pop(0)); c.sfirst += 1
        else:                                                               # a state goes back as soon as a token after it has been computed: long before the call ends, so it is old when somebody looks for room
            while c.second and c.second[0][-1] < (c.done - 1) // b:
                p.release(c.second.pop(0)[0])
        if n <= len(c.full):
            return True
        if self._need(c, length) > p.free():
            return False
        for j in range(len(c.full), n):
            k = ("f",) + c.keys[j]
            p.touch(k) if p.has(k) else p.take(k, 1)
            c.full.append(k)
            if self.kind == "window":
                k = ("s",) + c.keys[j]
                p.touch(k) if p.has(k) else p.take(k, 1)
                if not c.second:
                    c.sfirst = j
                c.second.append(k)
        if self.kind == "state":                                            # one state per step and group
            k = ("s",) + c.keys[n - 1]
            p.touch(k) if p.has(k) else p.take(k, self.weight)
            c.second.append((k, n - 1))
        return True

    def _leave(self, c):
        p, b = self.pool, self.b
        for k in reversed(c.full):
            p.release(k, keep=(k[2] + 1) * b <= c.done if k[1] != "h" else True)
        for k in reversed(c.second):
            if self.kind == "state":
                p.release(k[0], keep=(k[1] + 1) * b <= c.done)
            else:
                p.release(k, keep=(k[2] + 1) * b <= c.done if k[1] != "h" else True)
        c.full, c.second = [], []

    def _throw(self):
        c = self.running.pop()
        self._leave(c)
        c.total, c.done = c.prompt + c.made, 0
        self.waiting.insert(0, c)
        self.thrown += 1
        return c

    def step(self, leap_to=None):
        """one step from self.now; returns the calls that ended in it.  Call only if something is running or waiting.
        leap_to: if nobody waits or reads, several equal steps at once (not beyond a call's end, a full block or this time): for long runs"""
        left, reading, writers, gone = self.budget, [], [], False
        m = 1
        if leap_to is not None and not self.waiting and not self.fresh and self.running and all(c.done >= c.total for c in self.running):
            dt = self.t.write(len(self.running), sum(c.prompt + c.made for c in self.running) / len(self.running), max(c.prompt + c.made for c in self.running))
            m = max(1, min([32, int((leap_to - self.now) / dt)] + [c.out - c.made for c in self.running] + [self.b - c.done % self.b for c in self.running]))
        i = 0
        while i < len(self.running):                                        # in the order in which they came in
            c = self.running[i]
            n = chunk(self.spec, c.done, c.total, left) if c.done < c.total else 1
            if n <= 0:
                i += 1
                continue
            while not self._grow(c, c.done + (n if c.done < c.total else m)):
                gone = True
                if self._throw() is c:
                    c = None
                    break
            if c is None:
                break
            (reading.append((c, n)) if c.done < c.total else writers.append(c))
            left -= n
            i += 1
        while not gone and self.waiting and left > 0 and len(self.running) < self.seats:
            c = self.waiting[0]
            h = self._hit(c)
            n = chunk(self.spec, h * self.b, c.total, left)
            if n <= 0:
                break
            whole = -(-c.total // self.b)
            there = sum(1 for j in range(h) if ("f",) + c.keys[j] in self.pool.lru)
            if (whole - h) * (2 if self.kind == "window" else 1) + (2 * self.weight if self.kind == "state" else 0) + there > self.pool.free() and self.running:
                break
            self._enter(c, h)
            if not self._grow(c, c.done + n):
                self._leave(c)
                if not self.running and not reading:
                    raise RuntimeError("a prompt is larger than the cache")
                break
            if c.first is None:
                c.hit = c.done
            self.waiting.pop(0)
            self.running.append(c)
            reading.append((c, n))
            left -= n
        cost = sum(self.t.tokens(n, c.done) for c, n in reading)
        if writers:
            mean, longest = sum(c.prompt + c.made for c in writers) / len(writers), max(c.prompt + c.made for c in writers)
            dt = self.t.write(len(writers), mean, longest)
            if reading:                                                     # a step that also reads has the fixed cost of a reading step, and the writers add what they cost beyond one short conversation
                dt = max(dt, self.t.s0 + self.t.extra(len(writers), mean, dt)) + cost
        else:
            dt = self.t.s0 + cost
        self.now += dt * m; self.busy += dt * m; self.steps += m
        self.waiting += self.fresh
        self.fresh = []
        finished = []
        for c, n in reading:
            c.done += n
            if c.done >= c.total:
                if c.first is None:
                    c.first = self.now
                c.made += 1
                if c.made >= c.out:
                    finished.append(c)
        for c in writers:
            c.made += m; c.done += m
            if c.made >= c.out:
                finished.append(c)
        for c in finished:
            c.end = self.now
            self.running.remove(c)
            self._leave(c)
        return finished


def run(engine, episodes, until=math.inf, leap=False):
    """closed loop: the next call of an episode starts `gap` seconds after the last one ended.  Calls that would start after `until` are not sent; what runs is finished.  Returns the calls that ended."""
    q, seq, ended = [], 0, []
    r0 = engine.t.r0
    for sid, e in enumerate(episodes):
        heapq.heappush(q, (e["start"] + r0, seq, sid, 0, e["start"])); seq += 1
    while True:
        if not engine.running and not engine.waiting:
            if not q or q[0][4] > until:
                break
            engine.now = max(engine.now, q[0][0])
        while q and q[0][0] <= engine.now:
            _, _, sid, i, asked = heapq.heappop(q)
            if asked > until:
                continue
            p, old, out, gap, user = episodes[sid]["calls"][i]
            engine.add(sid, p, old, out, asked, (sid, i), episodes[sid].get("blocks"))
        if not engine.running and not engine.waiting:
            continue
        for c in engine.step(q[0][0] if leap and q else None):
            ended.append(c)
            sid, i = c.data
            calls = episodes[sid]["calls"]
            if i + 1 < len(calls):
                t = engine.now + calls[i + 1][3]
                heapq.heappush(q, (t + r0, seq, sid, i + 1, t)); seq += 1
    return ended


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else math.nan


def summary(rows):
    """rows: dicts with ttft, tpot (or None), total, hit, old [seconds, tokens]"""
    out = dict(calls=len(rows))
    for k in ("ttft", "tpot", "total"):
        v = [r[k] for r in rows if r[k] is not None]
        out.update({f"{k}_mean": sum(v) / len(v) if v else math.nan, f"{k}_p50": pct(v, .5), f"{k}_p90": pct(v, .9), f"{k}_p99": pct(v, .99)})
    o = sum(r["old"] for r in rows)
    out["cache_hit"] = sum(min(r["hit"], r["old"]) for r in rows) / o if o else math.nan
    return out


def as_rows(calls):
    return [dict(sid=c.data[0], i=c.data[1], arrive=c.arrive, ttft=c.first - c.arrive, tpot=(c.end - c.first) / (c.out - 1) if c.out > 1 else None, total=c.end - c.arrive, hit=c.hit, old=c.old, prompt=c.prompt, out=c.out) for c in calls]
