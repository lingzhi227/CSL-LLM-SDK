"""Small random tables for the vocabulary strip, and a text model in them: without the stand-in's turning, the token after t is after[t], so texts run in circles and guesses are often right."""
import numpy as np

from ..ref import vocab_engine as ref

F16, F32 = np.float16, np.float32


class Small:
    """circles: lengths of the circles of `after` (the rest of the tokens is one more); past: tokens at the tables' end that do not count, with rows that would always win.
    Token tie[0] has a twin row tie[1] > tie[0] in the same row of PEs, tie[2] one in a later row, so whoever wins there has a tie."""

    def __init__(self, v, seed=7, circles=(1, 2, 3, 4, 5, 6), past=5):
        rng = np.random.default_rng(seed)
        T, self.count = v.tokens, v.tokens - past
        self.scale = F32(0.25)
        self.wn = (rng.normal(1, .2, v.hidden) * 2 ** -3).astype(F32)
        self.emb = (rng.normal(0, 4, (T, v.hidden))).astype(F16)
        self.emb[1, :7] = -0.0
        order, self.after, at = rng.permutation(self.count), np.zeros(T, int), 0
        for n in (*circles, self.count):
            c = order[at:at + n]; at += n
            if len(c): self.after[c] = np.roll(c, -1)
        self.head = rng.normal(0, .3, (T, v.hidden))
        for t in range(self.count): self.head[self.after[t]] += self.emb[t] * .25
        self.head = self.head.astype(F16)
        a = 2
        self.tie = (a, a + 1, self.count - 2)
        for b in self.tie[1:]: self.head[b] = self.head[a]
        self.head[self.count:] = (3 * self.head[self.after[:past]]).astype(F16)
        self.strip = ref.Strip(v, self.emb, self.head, self.wn, self.scale, self.count)
        self.rot = np.zeros(128, int)
        self._known = {}

    def u(self, token, position): return np.roll(self.strip.embedding(token).reshape(-1, 16), -int(self.rot[position % 128]), 1).reshape(-1)

    def step(self, token, position):
        """what the model of no layers (csl/echo.csl) answers"""
        k = token, int(self.rot[position % 128])
        if k not in self._known: self._known[k] = tuple(self.strip.next(self.u(token, position)))
        i, a, b = self._known[k]
        return int(i), a, b
