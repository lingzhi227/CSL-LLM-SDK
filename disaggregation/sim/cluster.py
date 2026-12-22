#!/usr/bin/env python3
"""S1: how many agent episodes per hour do a few machines carry within the promised times?      python3 sim/cluster.py [--quick]   ->  data/derived/s1_capacity.csv

Configurations (docs/sizing.md, section 6), one small cell of each; larger systems are several cells:
  G   one node of GPUs, vLLM-like batches (sim/engine.py).  Caches that do not fit any more are read again (G) or come back from the node's CPU memory (G+)
  W   wafers that read and write; for Qwen3.8 each has one A100 that scans what does not fit into the SRAM
  R   one node of GPUs reads the prompts, wafers write (for Qwen3.8 again with one A100 each for the overflow)

Times, all [measured] unless marked:
  GPU         tables of gpu/vllm_serve.py
  wafer       writing: CS-3 records; beyond 44K tokens of Qwen3.8 composed (analysis/placement.py, link `R`).  Reading: prompts of 1K to 130K tokens on the CS-3; beyond 40K of Qwen3.8 slower in proportion to writing [MODELLED]
  moving KV   bytes over LINK [ASSUMED: 100 Gb/s between machines, 20 GB/s per GPU from CPU memory]
`k` conversations at once on a wafer: 1 is what our engines do; 4 is the upper bound from the rate at which they read prompts [DERIVED, not built]; every conversation is then as fast as alone, but has only 1/k of the KV room.  Reading a prompt uses the whole pipeline of four regions, so prompts are read one after the other, in what the writers leave: with j of them
writing, (4 - j) / 4 of the speed.

Promises: TTFT <= 2 s + 1 s per 1,000 NEW tokens, TPOT <= 5, 10, 20 or 50 ms.  The form is SMetric's (arXiv 2607.08565: 1 s + 62.5 ms per 1,000 prompt tokens, TPOT 20 ms), the numbers are not: with theirs the first call of an
episode, which finds no cache, breaks the promise on an A100 even when it is alone.  Rule for the number: every configuration must be able to keep the reading promise when it is alone (our Qwen3.8 wafer reads 1,500 to
2,000 tokens/s).  --ttft 0.5 gives the stricter version.  A load is carried if 90 % of the calls keep both.  Not modelled: failures, scheduling beyond "where the
conversation's cache is", several models."""
import bisect
import csv
import heapq
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "analysis")]
import engine as E           # noqa: E402
import load as L             # noqa: E402
import placement as P        # noqa: E402
from validate import MODELS, tables  # noqa: E402

LINK, PCIE = 12.5e9, 20e9                                                   # bytes/s
KW = dict(wafer=23.0, gpu=0.4)                                              # nameplate: CS-3 and A100 as in arXiv 2610.39222, Table 2; hosts not counted on either side
line = E.Tables._line
READ = float(sys.argv[sys.argv.index("--ttft") + 1]) if "--ttft" in sys.argv else 1.0     # seconds per 1,000 new tokens


class WaferModel:
    """times of one model on a CS-3"""
    def __init__(self, m, k=1, R=10):
        self.k = k
        if m == "gptoss20b":
            self.kv, self.state, self.room, self.helper = 24_576, 3.3e6, 131_072 // k, 0
            xs, ys = [85, 8000, 32000, 64000, 130000], [482e-6, 523e-6, 588e-6, 659e-6, 786e-6]
            self._w = lambda T: line(xs, ys, T)
            self.rx, self.ry = [0, 8000, 32000, 130000], [0, 0.98, 4.2, 20.6]
            self.slow = lambda T: 1.0
        else:
            self.kv, self.state, self.room, self.helper = 33_792, 159e6, 44_352 // k, 1
            grid = [1500, 5000, 10000, 20000, 30000, 44000, 50000, 65536, 80000, 100000, 130000]
            ys = [P.placements(T, R, "1x40", 1.0 / k)["best mix"][0] * 1e-6 for T in grid]
            last = (ys[-1] - ys[-2]) / (grid[-1] - grid[-2])                 # above 130K the A100 scans in proportion [EXTRAPOLATED; the FP8 sweep up to 262K is linear]
            self._w = lambda T: line(grid, ys, T) if T <= grid[-1] else ys[-1] + last * (T - grid[-1])
            self.rx, self.ry = [0, 1024, 8192, 40417], [0, 0.5, 4.2, 25.9]
            w44 = self._w(44000)
            self.slow = lambda T: max(1.0, self._w(T) / w44)

    def write(self, ctx, n):
        return n * self._w(ctx + n / 2)

    def _read(self, T):
        if T <= self.rx[-1]:
            return line(self.rx, self.ry, T)
        return self.ry[-1] + (self.ry[-1] - self.ry[-2]) / (self.rx[-1] - self.rx[-2]) * (T - self.rx[-1])

    def read(self, old, new):
        return (self._read(old + new) - self._read(old)) * self.slow(old + new)

    def load(self, tokens):
        """bring a conversation's cache onto the wafer"""
        return (min(tokens, self.room) * self.kv + self.state) / LINK


def meets(rows, tpot):
    ok = sum(r["ttft"] <= 2 + READ * (r["prompt"] - r["old"]) / 1e3 and (r["tpot"] is None or r["tpot"] <= tpot) for r in rows)
    return ok / len(rows) if rows else 0.0


def gpu_cell(m, episodes, until, cpu_tier):
    c = MODELS[m]
    g = E.Engine(tables(m), c["kv"], c["each"])
    gpus = int(c["gpus"][0])
    kvb = 65_536 if m == "qwen38_27b" else 24_576
    q, seq, ended, warm = [], 0, [], until / 4
    for s, e in enumerate(episodes):
        heapq.heappush(q, (e["start"], seq, s, 0, e["start"])); seq += 1
    while True:
        if not g.running and not g.waiting:
            if not q or q[0][0] > until:
                break
            g.now = max(g.now, q[0][0])
        while q and q[0][0] <= min(g.now, until):
            t, _, s, i, asked = heapq.heappop(q)
            p, old, out, gap, user = episodes[s]["calls"][i]
            miss = old - g.kept.get(s, 0)
            if cpu_tier and miss > 0 and asked == t and "blocks" not in episodes[s]:                        # first its cache comes back from CPU memory, beside the running work
                heapq.heappush(q, (t + miss * kvb / (PCIE * gpus), seq, s, i, t)); seq += 1
                g.kept[s] = g.kept.pop(s, 0) + miss                         # room is taken now
                g._free(0)
                continue
            call = E.Call(s, p, old, out, asked, (s, i))
            call.shared = "blocks" in episodes[s]
            g.add(call)
        if not g.running and not g.waiting:                                 # only caches on their way back from CPU memory
            continue
        for c2 in g.step(q[0][0] if q else until):
            ended.append(c2)
            s, i = c2.data
            calls = episodes[s]["calls"]
            if i + 1 < len(calls):
                t = g.now + calls[i + 1][3]
                heapq.heappush(q, (t, seq, s, i + 1, t)); seq += 1
        if g.now > until * 1.5:                                             # far behind: overloaded
            break
    rows = [r for r in E.as_rows(ended) if r["arrive"] >= warm]
    late = sum(1 for c2 in g.running + g.waiting if c2.arrive >= warm)
    return rows, late, g.busy / max(g.now, 1)


def wafer_cell(m, episodes, until, wafers, k, readers, R):
    """`wafers` CS-3 with k seats each, and `readers` GPU nodes that read (0: the wafer reads itself)"""
    W, T, c = WaferModel(m, k, R), tables(m), MODELS[m]
    gpus, kvb = int(c["gpus"][0]), 65_536 if m == "qwen38_27b" else 24_576
    seats = [dict(free=0.0, sid=None, wafer=i // k) for i in range(wafers * k)]
    pipe = [0.0] * wafers                                                   # until when a wafer reads a prompt
    nodes = [dict(free=0.0, kept={}) for _ in range(readers)]
    q, seq, rows, warm, wait = [], 0, [], until / 4, []
    for s, e in enumerate(episodes):
        heapq.heappush(q, (e["start"], seq, "call", s, 0, e["start"], None)); seq += 1
    busy = rbusy = now = 0.0

    def gpu_read(old, new):
        t, o = 0.0, old
        while new > 0:
            n = min(4096, new); t += T.read(n, o); o += n; new -= n
        return t

    def start(now):
        """give waiting calls to free seats; a call prefers the seat that still has its conversation"""
        nonlocal seq, busy
        while wait:
            free = [x for x in seats if x["free"] <= now + 1e-12]
            if not free:
                return
            pick = next(((w, x) for w in wait for x in free if x["sid"] == w[0]), None) or (wait[0], min(free, key=lambda x: x["free"]))
            w, seat = pick
            wait.remove(w)
            s, i, asked = w
            p, old, out, gap, user = episodes[s]["calls"][i]
            there = old if seat["sid"] == s else 0                          # a shared prefix (toolagent) has to be brought to the wafer like any other cache
            if readers:
                move = (min(p, W.room) * W.kv + W.state) / LINK if not there else ((p - there) * W.kv + W.state) / LINK
                t = move
            else:
                writing = sum(x["free"] > now + 1e-12 for x in seats if x["wafer"] == seat["wafer"])
                begin = max(now + (W.load(old) if old and not there else 0.0), pipe[seat["wafer"]])
                pipe[seat["wafer"]] = begin + W.read(old, p - old) / max(0.25, (4 - writing) / 4)
                t = pipe[seat["wafer"]] - now
            write = W.write(p, out)
            first = now + t + write / out
            end = now + t + write
            seat["free"], seat["sid"] = end, s
            busy += end - now
            rows.append(dict(sid=s, i=i, arrive=asked, ttft=first - asked, tpot=(end - first) / (out - 1) if out > 1 else None, total=end - asked, hit=there, old=old, prompt=p, out=out))
            heapq.heappush(q, (end, seq, "free", s, i, end, None)); seq += 1

    while q:
        now, _, kind, s, i, asked, _x = heapq.heappop(q)
        if kind == "call":
            if now > until:
                continue
            p, old, out, gap, user = episodes[s]["calls"][i]
            if readers:
                n = min(nodes, key=lambda x: (max(x["free"], now) + (0 if s in x["kept"] else 1e-3)))
                have = old if "blocks" in episodes[s] else min(old, n["kept"].pop(s, 0))
                t0 = max(now, n["free"])
                t = (old - have) * kvb / (PCIE * gpus) + gpu_read(old, p - old)
                n["free"] = t0 + t; rbusy += t
                n["kept"][s] = p + out
                while sum(n["kept"].values()) > c["kv"]:
                    n["kept"].pop(next(iter(n["kept"])))
                heapq.heappush(q, (n["free"], seq, "read", s, i, asked, None)); seq += 1
            else:
                wait.append((s, i, asked)); start(now)
        elif kind == "read":
            wait.append((s, i, asked)); start(now)
        else:
            calls = episodes[s]["calls"]
            if i + 1 < len(calls):
                t = now + calls[i + 1][3]
                heapq.heappush(q, (t, seq, "call", s, i + 1, t, None)); seq += 1
            start(now)
        if now > until * 1.5:
            break
    late = sum(1 for w in wait if w[2] >= warm)
    return [r for r in rows if r["arrive"] >= warm], late, busy / (len(seats) * max(now, 1)), rbusy / (max(readers, 1) * max(now, 1))


def carried(run, m, trace, tpots, hours, seeds):
    """{tpot: largest episodes per hour with 90 % of the calls inside}, by doubling and halving"""
    cache = {}

    def good(rate):
        if rate not in cache:
            share = {x: 0.0 for x in tpots}
            for sd in seeds:
                h = min(80, max(hours, 60 / rate))                          # at least about 60 episodes in the window
                e = L.make(trace, rate, 60 * h, MODELS[m]["limit"], 3600, sd, thin=True)
                r = run(e, 3600 * h)
                n = len(r[0]) + r[1]
                for x in tpots:
                    share[x] += (meets(r[0], x) * len(r[0]) / n if n else 1.0) / len(seeds)
            cache[rate] = share
        return cache[rate]
    out = {}
    for x in tpots:
        lo, hi = 1.0, None
        if good(lo)[x] < 0.9:
            out[x] = 0.0
            continue
        while hi is None:
            if good(lo * 2)[x] >= 0.9 and lo < 5e4:
                lo *= 2
            else:
                hi = lo * 2
        for _ in range(4):
            mid = round((lo * hi) ** 0.5, 4)
            lo, hi = (mid, hi) if good(mid)[x] >= 0.9 else (lo, mid)
        out[x] = lo
    return out


def main():
    quick = "--quick" in sys.argv
    hours, seeds, tp = (2, (1,), (0.005, 0.01, 0.02, 0.05)) if quick else (6, (1, 2, 3), (0.005, 0.01, 0.02, 0.05))
    rows = []
    for m, c in MODELS.items():
        g = int(c["gpus"][0])
        for trace in ("toolagent", "copilot", "tracelab"):
            cells = [("G", 0, g, None, lambda e, u: gpu_cell(m, e, u, False)), ("G+", 0, g, None, lambda e, u: gpu_cell(m, e, u, True))]
            help_ = WaferModel(m).helper
            for k in (1, 4):
                cells.append((f"W, k={k}", 1, help_, k, lambda e, u, k=k: wafer_cell(m, e, u, 1, k, 0, 10)))
                for n in (1, 2, 4):
                    cells.append((f"R, k={k}", n, g + n * help_, k, lambda e, u, k=k, n=n: wafer_cell(m, e, u, n, k, 1, 10)))
            for name, nw, ng, k, run in cells:
                r = carried(run, m, trace, tp, hours, seeds)
                kw = nw * KW["wafer"] + ng * KW["gpu"]
                for x, v in r.items():
                    rows.append(dict(model=m, trace=trace, config=name, wafers=nw, gpus=ng, kW=round(kw, 1), tpot_ms=1e3 * x, episodes_per_hour=round(v, 2), per_device=round(v / (nw + ng), 3), per_kW=round(v / kw, 3)))
                print(m, trace, name, f"wafers {nw} gpus {ng} {kw:.1f} kW ", "  ".join(f"TPOT {1e3 * x:.0f} ms: {v:.1f}/h" for x, v in r.items()), flush=True)
    with open(ROOT / ("data/derived/s1_capacity_quick.csv" if quick else "data/derived/s1_capacity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
