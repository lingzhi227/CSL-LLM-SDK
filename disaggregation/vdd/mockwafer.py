"""A stand-in for the wafer: the same model, but its state lives in many small memories, as on the PEs.

Growing KV is paged like the GPT-OSS pool: position p of a full layer is on page p mod PAGES, slot p div PAGES, and every page keeps SLICES
pieces of the head dimension on different PEs.  Window layers are a ring of pages.  Recurrent state is cut into value columns.  `load`
converts an incoming State into these memories; decoding only ever reads the memories.  A wrong conversion therefore changes logits.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .clock import Log
from .state import GROWING, State, StateError
from .tiny import F16, F32, Model

PAGES, SLICES = 10, 2


class Paged:
    def __init__(self, m: Model, capacity: int):
        self.m, self.slots, self.ring = m, -(-capacity // PAGES), m.window + 3                 # 3 spare positions, as the engine's ring has
        sl = m.hd // SLICES
        self.pe_kv = {l: np.full((PAGES, SLICES, 2, self.slots, m.kvh, sl), np.nan, F16) for l, k in enumerate(m.layers) if k == "f"}
        self.pe_ring = {l: np.full((self.ring, SLICES, 2, m.kvh, sl), np.nan, F16) for l, k in enumerate(m.layers) if k == "w"}
        self.pe_rnn = {l: np.zeros((m.rh, m.dv, m.dk), F32) for l, k in enumerate(m.layers) if k == "g"}        # one PE per value column
        self.pe_conv = {l: np.zeros((m.rh * (2 * m.dk + m.dv) + 2 * m.rh, m.taps), F32) for l, k in enumerate(m.layers) if k == "g"}

    def get(self, kind, l):                             # contiguous, so that numpy adds in the same order as on the other side
        return np.ascontiguousarray(self.pe_rnn[l].transpose(0, 2, 1) if kind == "rnn" else self.pe_conv[l].T)

    def set(self, kind, l, a):
        if kind == "rnn":
            self.pe_rnn[l] = np.ascontiguousarray(a.transpose(0, 2, 1))
        else:
            self.pe_conv[l] = np.ascontiguousarray(a.T)

    def put_rows(self, l, first, k, v):
        """Rows of K and V, positions first .., into the pages."""
        n = len(k)
        if not n:
            return
        p = np.arange(first, first + n)
        sl = self.m.hd // SLICES
        for c in range(SLICES):
            for j, a in enumerate((k, v)):
                part = a[:, :, c * sl:(c + 1) * sl]
                if l in self.pe_kv:
                    self.pe_kv[l][p % PAGES, c, j, p // PAGES] = part
                else:
                    self.pe_ring[l][p % self.ring, c, j] = part

    def append(self, l, t, k, v): self.put_rows(l, t, k[None], v[None])

    def read(self, l, t, rows):
        p = np.arange(t + 1 - rows, t + 1)
        out = []
        for j in (0, 1):
            x = [self.pe_kv[l][p % PAGES, c, j, p // PAGES] if l in self.pe_kv else self.pe_ring[l][p % self.ring, c, j] for c in range(SLICES)]
            out.append(np.concatenate(x, -1))
        return out


class Wafer:
    """h2d: bytes per second of the pretended host path (None: no waiting)."""

    def __init__(self, m: Model, capacity: int = 2048, h2d: Optional[float] = None):
        self.m, self.mem, self.capacity, self.h2d = m, Paged(m, capacity), capacity, h2d
        self.position, self.tokens = 0, []

    def load(self, s: State, log: Optional[Log] = None):
        """A whole state, or a delta on what is resident."""
        log = log or Log()
        s.expect(self.m.NAME, self.m.revision)
        h = s.header
        start = h.base[0] if h.base else 0
        if h.base:
            from .state import token_hash
            if start > len(self.tokens) or token_hash(self.tokens[:start]) != h.base[1]:
                raise StateError("the delta does not continue the resident conversation")
        if h.position >= self.capacity:
            raise StateError(f"{h.position} positions, the wafer holds {self.capacity}")
        want = {(k, l) for l, c in enumerate(self.m.layers) for k in {"g": ("rnn", "conv"), "f": ("kv_k", "kv_v"), "w": ("win_k", "win_v")}[c]}
        got = {(x.kind, x.layer) for x in h.specs if x.kind != "tokens"}
        if want != got:
            raise StateError(f"state lacks {sorted(want - got)}, has unknown {sorted(got - want)}")
        for l, c in enumerate(self.m.layers):
            t0, n = time.monotonic(), 0
            if c == "g":
                for k in ("rnn", "conv"):
                    self.mem.set(k, l, np.array(s.get(k, l)))
                    n += s.get(k, l).nbytes
            else:
                kk, kv = ("kv_k", "kv_v") if c == "f" else ("win_k", "win_v")
                first = next(x.first for x in h.specs if x.name == f"{kk}.{l}")
                if c == "w" and h.position - first < min(h.position, self.m.window - 1):
                    raise StateError(f"layer {l}: the window is too short")
                self.mem.put_rows(l, first, np.array(s.get(kk, l)), np.array(s.get(kv, l)))
                n += s.get(kk, l).nbytes + s.get(kv, l).nbytes
            if self.h2d:
                time.sleep(max(0.0, n / self.h2d - (time.monotonic() - t0)))
            log.add("wafer_load", f"layer.{l}", t0, time.monotonic(), n)
        self.tokens = list(self.tokens[:start]) + [int(x) for x in s["tokens"]]
        self.position = h.position
        assert len(self.tokens) == self.position and "kv_k" in GROWING

    def turn(self, prompt: Sequence[int], max_new: int) -> Tuple[List[int], np.ndarray]:
        """Feed the prompt's tail (at least one token) and generate.  As on the wafer, the last token generated is not fed."""
        out, ls = [], []
        feed = [int(x) for x in prompt]
        assert feed
        while True:
            for x in feed:
                logits = self.m.step(x, self.position, self.mem)
                self.tokens.append(x)
                self.position += 1
            ls.append(logits)
            out.append(int(np.argmax(logits)))
            if len(out) == max_new:
                return out, np.array(ls)
            feed = out[-1:]
