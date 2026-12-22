"""Qwen4 on the wafer as the serving layer sees it (CSL-LLM-SDK framework/serve/session.py, "Engine interface"): one
conversation resident on the wafer, turns of it.

    max_positions                    positions the pools hold (212 slots of 129 pages, 4 positions a slot)
    new_conversation()               position 0
    feed(ids)                        read ids, no answer; returns the cycles it took
    turn(ids, max_new, stops, on_tokens=, cancelled=)   read ids and generate greedily: (tokens, time stamps, cycles
      to the first token); the last token generated is not fed
    guesses                          (drafts fed, right ones) of the last turn
    finite                           False: the last turn ended because the model's numbers left the engine's formats. Its
      tokens are right, but the conversation cannot go on (serve/main.py starts a new one)

No checkpoint: the GDN states keep 8 versions for drafts only, so going back to an earlier turn means a new
conversation (the session then feeds the whole prompt again).
"""
import time

import numpy as np

from ..gen.strip import LMAX, PMAX, STOPS

U32 = np.uint32
SLOTS, PAGES = 212, 129
LIMIT, NO_NUMBER = 2, 4  # the driver's counter "why": at the turn's limit of tokens; no logit was a number
STALL = 120.0  # seconds without any change of the driver's counters after which a turn is given up


class Stall(RuntimeError):
    """The wafer makes no progress. args[0]: the driver's counters. The server ends with it and releases the CS-3
    (framework/serve/server.py)."""


class Engine:
    has_checkpoint = False
    max_positions = SLOTS * PAGES * 4

    def __init__(self, wafer, drafts=7, stall=STALL):
        self.w, self.v, self.most, self.guesses, self.finite = wafer, wafer.vocab, drafts, (0, 0), True
        self.stall, self.seen, self.since = stall, None, 0.0

    def new_conversation(self): self.w.new_conversation()

    def _start(self, *a, **k):
        self.v.start_turn(*a, gap=self.w.PACE, **k)
        self.seen, self.since = None, time.monotonic()

    def _counters(self):
        """the driver's counters; Stall if they have been the same for too long since _start"""
        c, now = self.v.counters(), time.monotonic()
        if c != self.seen: self.seen, self.since = c, now
        elif now - self.since > self.stall: raise Stall(c)
        return c

    def _wait(self, pause=0.002):
        while True:
            c = self._counters()
            if c["done"]: return c
            time.sleep(pause)

    def feed(self, ids):
        """turns of one result each, which is dropped (its token is not fed: the next part starts at its position)"""
        cycles = 0
        for k in range(0, len(ids), PMAX):
            self._start(ids[k:k + PMAX], 1, guesses=0)
            c = self._wait()
            cycles += int((int(self.v.read_log(1)[0, 1]) - c["start"]) & 0xFFFFFFFF)
        return cycles

    def turn(self, ids, max_new, stops=STOPS, on_tokens=None, cancelled=None):
        head = (len(ids) - 1) // PMAX * PMAX
        before = self.feed(ids[:head]) if head else 0
        out, cut, self.guesses, first = [], False, (0, 0), None
        part = ids[head:]
        while True:                                     # (more than once only if the host reads late)
            c, new = self._part(part, max_new - len(out), stops, out, on_tokens, None if cut else cancelled)
            cut |= new
            self.guesses = (self.guesses[0] + c["fed_guesses"], self.guesses[1] + c["right"])
            if first is None: first = before + int((int(out[0][1]) - c["start"]) & 0xFFFFFFFF)
            self.finite = c["why"] != NO_NUMBER
            if cut or c["why"] != LIMIT or len(out) >= max_new: break
            part = [int(out[-1][0])]                    # generated, not fed yet
        g = np.array(out, U32).reshape(-1, 2)
        return [int(x) for x in g[:, 0]], g[:, 1].astype(np.int64), first

    def _part(self, ids, most, stops, out, on_tokens, cancelled):
        """One turn of the driver, its tokens behind those in `out`; returns the driver's counters and whether it was
        cancelled. The driver's log is a ring of LMAX tokens, so the driver may be at most LMAX tokens ahead of what
        was read: its limit goes up with the reading, and a host that reads late finds the turn ended there.
        The newest token waits for the next one or for the turn's end: only the end says whether it is one (the last
        "token" is none if no logit was a number), and the driver counts it before it says that it has ended."""
        limit, n0, cut = min(most, LMAX), len(out), False
        self._start(ids, limit, stops, guesses=self.most)
        while True:
            c = self._counters()
            n, read = c["generated"] if c["done"] else max(c["generated"] - 1, 0), len(out) - n0
            if c["done"] and c["why"] == NO_NUMBER and n0 + n > 1: n -= 1  # (where a turn would have none it stays)
            if n > read:
                g = self.v.read_log(min(n, LMAX))
                new = [g[i % LMAX] for i in range(read, n)]
                out += new
                if on_tokens and new: on_tokens([int(x[0]) for x in new])
            if c["done"] and len(out) - n0 >= n: return c, cut
            if not cut and cancelled and cancelled():
                cut = True
                self.v.end_soon()
            elif not cut and limit < most and n > limit - LMAX // 2:
                limit = min(most, n + LMAX)
                self.v.allow(limit)
            if n == read: time.sleep(0.003)
