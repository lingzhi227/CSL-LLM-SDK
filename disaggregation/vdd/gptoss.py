"""A State of GPT-OSS-20B into the memories of the real engine (CSL-LLM-SDK, models/gptoss20b), and back for checks.

No new kernel is needed.  The engine's cache PEs already take a position and a filled cache from the host (`ctl`, `w`) and start from them at
f_init(0); its region tests use that.  This module does it for the whole wafer, from a transferred State, with fewer and larger copies.

What the wafer stores for one KV group and layer (csl/cache.csl, gen/pool.py): page = 5 PEs in a column (4 cache PEs with 16 of the 64 head
dims each, one softmax PE), 45 pages per page row.  Per cache PE, f16: every full layer [K slots][V slots], then every window layer [K][V].

Known limit: the driver's own token count restarts at 0, so the guesses find only text that came after the load.  Guesses never change the
output, only the speed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .clock import Log
from .state import State, StateError, to_f16

SDK = Path(__file__).resolve().parents[2]                       # the repository root: models/gptoss20b is the released engine


def sdk():
    """The engine's generator and reference modules, from models/gptoss20b of this repository."""
    if not (SDK / "models" / "gptoss20b").exists():
        raise ImportError(f"{SDK}/models/gptoss20b is missing: vdd/ must stay inside the repository")
    if str(SDK) not in sys.path:
        sys.path.insert(0, str(SDK))
    from models.gptoss20b.gen import pool
    from models.gptoss20b.ref import pool_engine
    return pool, pool_engine


NAME, REVISION = "openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"


def attention_layers(wafer) -> List[List[Tuple[int, bool]]]:
    """Per region, in the order of its attention blocks: (layer of the model, full?)."""
    out, l = [], 0
    for b in wafer.args["blocks"]:
        kinds = [k for k in b if k in "wf"]
        out.append([(l + i, k == "f") for i, k in enumerate(kinds)])
        l += len(kinds)
    return out


def region_caches(state: State, layers: Sequence[Tuple[int, bool]], window: int, stats: Optional[dict] = None):
    """Per attention block: (first position, K, V), f16 [rows, groups, 64]."""
    out, t = [], state.header.position
    specs = {s.name: s for s in state.header.specs}
    for l, full in layers:
        kk, kv = ("kv_k", "kv_v") if full else ("win_k", "win_v")
        sk, sv = specs.get(f"{kk}.{l}"), specs.get(f"{kv}.{l}")
        if sk is None or sv is None:
            raise StateError(f"layer {l}: no {'full' if full else 'window'} cache in the state")
        need = t if full else min(t, window - 1)
        if sk.shape[0] < need or sk.shape[2] != 64:
            raise StateError(f"layer {l}: {sk.shape}, need the last {need} positions with 64 dims")
        K, i1 = to_f16(state.arrays[sk.name], sk.dtype)
        V, i2 = to_f16(state.arrays[sv.name], sv.dtype)
        if stats is not None:
            stats["inexact"] = stats.get("inexact", 0) + i1["inexact"] + i2["inexact"]
            stats["largest"] = max(stats.get("largest", 0.0), i1["largest"], i2["largest"])
        out.append((sk.first, K, V))
    return out


def region_words(plan, layers: Sequence[Tuple[int, bool]], caches, t: int) -> np.ndarray:
    """[page rows, slices, groups, columns, f16 values]: what every cache PE holds at position t."""
    P, pe = sdk()
    q = plan.pool
    SF, D, LF, G = q.SF, P.D, q.LF, len(plan.group_x)
    kv = np.zeros((plan.R, P.SLICES, G, P.GW, LF * 2 * SF * D + (q.NL - LF) * 2 * D), np.float16)
    nf = nw = 0
    for (l, full), (first, K, V) in zip(layers, caches):
        at, slots = (nf * 2 * SF * D, SF) if full else (LF * 2 * SF * D + nw * 2 * D, 1)
        nf += full
        nw += not full
        u = np.arange(0 if full else max(first, t - P.WIN), t)
        if not len(u):
            continue
        r, col, s = pe.place(q, u, full)
        ix = at + s[:, None] * D + np.arange(D)
        for c in range(P.SLICES):
            kv[r[:, None], c, :, col[:, None], ix] = K[u - first][:, :, pe.DIMS[c]].transpose(0, 2, 1)
            kv[r[:, None], c, :, col[:, None], ix + slots * D] = V[u - first][:, :, pe.DIMS[c]].transpose(0, 2, 1)
    return kv


def runs(group_x: Sequence[int], gw: int) -> List[Tuple[int, int, int]]:
    """Neighbouring groups: (x of the first, first group, number)."""
    out = []
    for g, x in enumerate(group_x):
        if out and out[-1][0] + out[-1][2] * gw == x:
            out[-1][2] += 1
        else:
            out.append([x, g, 1])
    return [tuple(r) for r in out]


def uploads(plan, words: np.ndarray, t: int) -> Iterator[Tuple[str, np.ndarray, int, int, int, int]]:
    """Copies for one region: (symbol, data [h, w, words], x, y, w, h), region coordinates.  Two neighbouring cache rows of a page row and all
    neighbouring groups go in one copy."""
    P, _ = sdk()
    yield from ((("ctl"), np.tile(np.array([t, 0], np.uint32), (n, 1))[None], x, plan.RH, n, 1) for x, n in _cell_runs(plan))
    for r in range(plan.R):
        for c0 in (0, 2):                                                      # slices 0, 1 and 2, 3 are neighbours; the softmax row lies between
            y = plan.RH + 1 + P.PR * r + P.ROW_OF[c0]
            for x, g, n in runs(plan.group_x, P.GW):
                w = n * P.GW
                ctl = np.stack([np.full(w, t), (r << 16) | np.tile(np.arange(P.GW), n)], 1).astype(np.uint32)
                if t:
                    yield "w", words[r, c0:c0 + 2, g:g + n].reshape(2, w, -1), x, y, w, 2
                yield "ctl", np.stack([ctl, ctl]), x, y, w, 2


def _cell_runs(plan):
    """The band row's PEs: the columns that have cells, in runs."""
    out = []
    for x in plan.cell_x:
        if out and out[-1][0] + out[-1][1] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


def load(engine, wafer, state: State, tokens=None, log: Optional[Log] = None, revision: str = REVISION, name: str = NAME) -> dict:
    """Bring a running engine (weights loaded, no token under way) to the State's position.  Then engine.turn(prompt[position:], ...) continues.
    Returns sizes and what the conversion to f16 changed."""
    P, _ = sdk()
    log = log or Log()
    state.expect(name, revision, tokens)
    t, info = state.header.position, dict(copies=0, bytes=0)
    if t >= engine.max_positions:
        raise StateError(f"{t} positions, the wafer holds {engine.max_positions}")
    for k, (reg, layers) in enumerate(zip(engine.regions, attention_layers(wafer))):
        with log.stage("convert", f"region.{k}"):
            words = region_words(reg.plan, layers, region_caches(state, layers, P.WIN, info), t)
        t0, n = time.monotonic(), info["bytes"]
        for sym, data, x, y, w, h in uploads(reg.plan, words, t):
            reg.put(sym, data, x, y, w, h)
            info["copies"] += 1
            info["bytes"] += data.nbytes
        log.add("wafer_load", f"region.{k}", t0, time.monotonic(), info["bytes"] - n)
    with log.stage("wafer_load", "f_init"):
        engine.dev.launch("f_init", 0)
    return info


def read_state(engine, wafer, tokens, numerics: str = "wafer-f16", revision: str = REVISION, name: str = NAME, log: Optional[Log] = None) -> State:
    """The other direction: the resident conversation out of the cache PEs.  `tokens` are the tokens fed so far (the wafer is at len(tokens));
    only while no token is under way.  Reads whole PEs, as load() writes them."""
    P, pe = sdk()
    log = log or Log()
    t, e = len(tokens), []
    for k, (reg, layers) in enumerate(zip(engine.regions, attention_layers(wafer))):
        plan, q = reg.plan, reg.plan.pool
        SF, D, LF, G = q.SF, P.D, q.LF, len(plan.group_x)
        n = LF * 2 * SF * D + (q.NL - LF) * 2 * D                              # f16 values per PE
        words = np.zeros((plan.R, P.SLICES, G, P.GW, n), np.float16)
        with log.stage("wafer_read", f"region.{k}", words.nbytes):
            for r in range(plan.R):
                for c0 in (0, 2):
                    for x, g, m in runs(plan.group_x, P.GW):
                        v = reg.get("w", x, plan.RH + 1 + P.PR * r + P.ROW_OF[c0], m * P.GW, 2, n // 2, np.float16)
                        words[r, c0:c0 + 2, g:g + m] = v.reshape(2, m, P.GW, n)
        nf = nw = 0
        for l, full in layers:
            at, slots = (nf * 2 * SF * D, SF) if full else (LF * 2 * SF * D + nw * 2 * D, 1)
            nf += full
            nw += not full
            first = 0 if full else max(0, t - (P.WIN - 1))
            u = np.arange(first, t)
            K, V = np.zeros((len(u), G, 64), np.float16), np.zeros((len(u), G, 64), np.float16)
            if len(u):
                r, col, s_ = pe.place(q, u, full)
                ix = at + s_[:, None] * D + np.arange(D)
                for c in range(P.SLICES):
                    K[:, :, pe.DIMS[c]] = words[r[:, None], c, :, col[:, None], ix].transpose(0, 2, 1)
                    V[:, :, pe.DIMS[c]] = words[r[:, None], c, :, col[:, None], ix + slots * D].transpose(0, 2, 1)
            a, b = ("kv_k", "kv_v") if full else ("win_k", "win_v")
            e += [(a, l, "f16", K, first), (b, l, "f16", V, first)]
    return State.build(name, revision, numerics, tokens, e)


# ---- checks ------------------------------------------------------------------------------------------------------------------------------------

class Memory:
    """Records what the host writes, word by word, as host/device.Device would send it."""

    def __init__(self):
        self.pe: Dict[Tuple[str, int, int], np.ndarray] = {}
        self.launches: List[tuple] = []
        self.copies = 0

    def put(self, sym, data, x, y, w, h):
        v = np.ascontiguousarray(data).reshape(h, w, -1).view(np.uint32)
        self.copies += 1
        for j in range(h):
            for i in range(w):
                self.pe[sym, x + i, y + j] = v[j, i].copy()

    def get(self, sym, x, y, w, h, n, dtype=np.float32):
        zero = np.zeros(n, np.uint32)
        return np.stack([np.stack([self.pe.get((sym, x + i, y + j), zero)[:n] for i in range(w)]) for j in range(h)]).view(dtype).reshape(h, w, -1)

    def launch(self, f, *a): self.launches.append((f, *a))


class Fill:
    """csl/fill.csl, line by line: the position counters every pool PE runs.  Written from the PE program, not from the host's closed form."""

    def __init__(self, segs, GW, RING):
        self.r0, self.r1, self.n, self.GW, self.RING = [s[0] for s in segs], [s[1] for s in segs], [s[2] for s in segs], GW, RING
        self.t = self.seg = self.um = self.ud = self.wm = 0

    def pages(self, s): return self.GW * (self.r1[s] - self.r0[s])

    def next(self):
        self.t += 1
        self.um += 1
        if self.um == self.pages(self.seg):
            self.um = 0
            self.ud += 1
            if self.ud == self.n[self.seg] and self.seg < len(self.n) - 1:
                self.ud = 0
                self.seg += 1
        self.wm += 1
        if self.wm == self.RING:
            self.wm = 0

    def home(self, full) -> Tuple[int, int]:
        return (self.r0[self.seg] + self.um // self.GW, self.um % self.GW) if full else (self.wm // self.GW, self.wm % self.GW)


def read_back(mem: Memory, reg, layers: Sequence[Tuple[int, bool]], t: int, capacity: int):
    """The caches as the PEs would use them, positions 0 .. t - 1 (window layers: only what a step at t can see), from the recorded memories."""
    P, pe = sdk()
    plan, q = reg.plan, reg.plan.pool
    SF, D, LF, G = q.SF, P.D, q.LF, len(plan.group_x)
    out, where = [], {True: [], False: []}
    f, used = Fill(q.segs, P.GW, P.RING), {}
    for p in range(t):
        h = f.home(True)
        used[h] = used.get(h, 0) + 1
        where[True].append((*h, used[h] - 1))
        where[False].append((*f.home(False), 0))
        f.next()
    nf = nw = 0
    for l, full in layers:
        K, V = np.zeros((capacity, G, 64), np.float16), np.zeros((capacity, G, 64), np.float16)
        at, slots = (nf * 2 * SF * D, SF) if full else (LF * 2 * SF * D + nw * 2 * D, 1)
        nf += full
        nw += not full
        for p in range(0 if full else max(0, t - P.WIN + 1), t):
            r, col, s = where[full][p]
            for c in range(P.SLICES):
                for g in range(G):
                    x, y = reg.at.xy(plan.group_x[g] + col, plan.RH + 1 + P.PR * r + P.ROW_OF[c])
                    v = mem.pe["w", x, y].view(np.float16)
                    K[p, g, pe.DIMS[c]] = v[at + s * D:at + (s + 1) * D]
                    V[p, g, pe.DIMS[c]] = v[at + (slots + s) * D:at + (slots + s + 1) * D]
        out.append((K, V))
    return out
