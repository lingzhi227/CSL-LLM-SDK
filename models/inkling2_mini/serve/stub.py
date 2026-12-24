"""A stand-in for the strip on the device (host/engine.py Strip), to try the service without a CS-3: csl/driver.csl's protocol with recorded replies instead of a model.

It keeps the text as the wafer would and refuses a turn that does not fit it, so `Engine` and framework/serve/session.py are tested along. A turn whose whole text is a record's prompt gets that record's reply, any other one the next
record's in turn (but those that say `only`). Tokens appear at `speed` per second.
"""
import time

import numpy as np

from ..gen.vocab import LMAX, PMAX
from ..host.engine import BACK, CLOCK, DONE, END, NEW, NEXT, NONE, SNAPSHOT, START

SPARE = 12                                                             # positions the text may be cut by without a snapshot (docs/pool.md, the way back)

SLOT = 201068                                                          # the lowest id of an image vector's slot


class StubStrip:
    class p: tokens_known = 1 << 18                                    # (the part of gen/vocab.py Vocab that Engine looks at)

    def __init__(self, records, speed=4000.0):
        """records: {prompt: ids, generated: ids, only: true (if so)}"""
        self.records, self.speed, self.turns, self.text, self.out, self.t0, self.halted = records, speed, 0, [], [], 0.0, False
        self.any = [r for r in records if not r.get("only")]
        self.whole = True                                              # the turn gives no output
        self.kept = None                                               # the text before the snapshot's position
        self.slots = 0                                                 # image vectors that came

    def start_turn(self, prompt, max_new, position, before=(NONE, NONE), stops=(), wave=6, guesses=0, flags=0):
        assert self.counters()[DONE], "a turn is under way"
        assert 0 < len(prompt) <= PMAX and len(stops) <= 4 and 1 <= wave <= 8 and 0 <= guesses <= 7 and position + len(prompt) + max_new <= self.p.tokens_known
        assert position <= len(self.text) and list(before) == ([NONE, NONE] + self.text[:position])[:-3:-1], "the turn does not continue what the wafer holds"
        if flags == BACK: assert self.kept == self.text[:position], "the wafer's snapshot is of another text"
        else: assert position == 0 or len(self.text) - position <= SPARE, "the text is cut further back than the wafer can go without its snapshot"
        if flags == SNAPSHOT: self.kept = self.text[:position]
        self.text[position:] = prompt
        self.whole, self.halted, self.t0, self.out = max_new == 0, False, time.monotonic(), []
        if self.whole: return
        r = next((r for r in self.records if r["prompt"] == self.text), None) or self.any[self.turns % len(self.any)]
        self.turns += 1
        self.out = r["generated"][:max_new]
        ends = [i for i, t in enumerate(self.out) if t in stops]
        if ends: del self.out[ends[0] + 1:]

    def put_vectors(self, x):
        """as engine.Strip's: ids above the vocabulary"""
        first = SLOT + self.slots; self.slots += len(x)
        return first

    def tsc(self, k): return int((self.t0 + (k + 1) / self.speed) * CLOCK) & 0xFFFFFFFF             # of token k

    def counters(self):
        n = min(len(self.out), int((time.monotonic() - self.t0) * self.speed))
        if self.halted: del self.out[n + 1:]; self.halted = False      # (the next token is the last one, at its own time: the counter never goes back)
        done = n == len(self.out)
        c = np.zeros(9, np.uint32)
        c[[NEW, DONE, START, NEXT, END]] = n, done, int(self.t0 * CLOCK) & 0xFFFFFFFF, len(self.text) + max(n - 1, 0), self.tsc(n - 1)
        if done and self.out and not self.whole: self.text += self.out[:-1]; self.whole = True       # (the last one is not fed)
        return c

    def wait(self, pause=0.002, limit=None):
        while not (c := self.counters())[DONE]: time.sleep(pause)
        return c

    def read_log(self, n):
        g = np.zeros((LMAX, 4), np.uint32)
        have = int(self.counters()[NEW])
        for k in range(max(0, have - LMAX), have): g[k % LMAX] = self.out[k], 0, 0, self.tsc(k)
        return g[:n]

    def read_text(self, a, b): return (self.text if self.whole else self.text + self.out)[a:b]
    def end_soon(self): self.halted = True
    def state(self): return dict(driver=self.counters().tolist())
