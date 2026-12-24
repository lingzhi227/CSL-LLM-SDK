"""Twin of the vocabulary strip and the token loop (gen/vocab.py, csl/{table,edge,entry,exit,pick,driver,lookup}.csl), bit for bit: what a token becomes, what a hidden vector becomes, what the driver feeds and counts."""
from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Tuple

import numpy as np

from models.inkling2_mini.host.arith import line_sum

F16, F32, U32 = np.float16, np.float32, np.uint32
D, X, G = 48, 16, 7
NONE = 0xFFFFFFFF
NO_RESULT = 1 << 26


def tag(pos, n, result): return pos | (n - 1) << 22 | (0 if result else NO_RESULT)


class Strip:
    """v: gen.vocab.Vocab; emb, head: [tokens][hidden] f16, v.tokens of them; wn: the last norm's weights [hidden]; scale: 2^-k of the embedding; count: tokens of the head that count"""

    def __init__(self, v, emb, head, wn, scale, count):
        self.v, self.emb, self.head, self.wn, self.scale, self.count = v, emb.astype(F16), head.astype(F16), wn.astype(F32), F32(scale), count
        self.slots = np.zeros((v.slots, v.hidden), F16)                                # vectors of images, by id less v.tokens

    def embedding(self, token):
        """[hidden] f32 as the first region gets it (the zeros of the other rows turn -0 into 0)"""
        return ((self.emb[token] if token < self.v.tokens else self.slots[token - self.v.tokens]).astype(F32) + F32(0)) * self.scale

    def bundles(self, token, t):
        """[H + 1][97] words of the entry line"""
        b = np.zeros((self.v.H + 1, 97), U32)
        b[:, 0] = t
        b[[i for i in range(self.v.H + 1) if i != self.v.YC], 81:] = self.embedding(token).reshape(self.v.H, X).view(U32)
        return b

    def head_input(self, u): return (self.wn * u).astype(F16)

    def logits(self, x):
        """[rows][tokens of a row]: the sums as the pick PEs get them"""
        v = self.v
        w = self.head.reshape(v.height - 1, v.NT, v.TC, D).astype(F32)
        xs = x.astype(F32).reshape(v.TC, D)
        acc = np.zeros((v.TC, v.height - 1, v.NT), F32)
        for j in range(D): acc = acc + w[:, :, :, j].transpose(2, 0, 1) * xs[:, j][:, None, None]
        return line_sum(v.lines["vr"].coll, acc, range(v.TC))

    def pick(self, z):
        """(token, logit, runner-up's logit)"""
        z = z.reshape(-1)[:self.count]
        i = int(z.argmax())
        return i, z[i], np.delete(z, i).max()

    def next(self, u): return self.pick(self.logits(self.head_input(u)))


def find(text: Sequence[int], g: int) -> List[int]:
    """csl/lookup.csl and the driver's part: g guesses for what follows the text: what followed the place where its last tokens occurred before, the longest match of up to three tokens, the latest of those"""
    k, best = len(text), (0, -1)
    at = lambda p: text[p] if p >= 0 else NONE
    for p in range(k - 1):
        if text[p] != text[-1]: continue
        n = 1
        if at(p - 1) == at(k - 2): n = 3 if at(p - 2) == at(k - 3) else 2
        best = max(best, (n, p))
    if not best[0]: return []
    p, out = best[1], []
    for i in range(g): out.append(text[p + 1 + i] if p + 1 + i < k else out[i - (k - 1 - p)])
    return out


@dataclass
class Turn:
    results: List[Tuple[int, float, float]] = field(default_factory=list)          # (token, logit, runner-up's)
    fed: List[Tuple[int, int]] = field(default_factory=list)                       # [token, tag] in the order they went in
    waves: int = 0
    guesses: int = 0
    right: int = 0
    owed: int = 0                                                                  # results of the last wave that nobody wants: the turn is over when they have come
    outcomes: List[Tuple[int, int]] = field(default_factory=list)                 # per wave with guesses that was used to its end or to a wrong guess: (guesses, right ones)


class Driver:
    """csl/driver.csl. step(token, position) -> (token, logit, runner-up's logit), what the model answers after that position"""

    def __init__(self, step: Callable): self.step, self.text = step, []

    def go_back(self, position): self.text = self.text[:position]

    def turn(self, prompt, max_new, stops=(), wp=8, gm=0) -> Turn:
        t, text = Turn(), self.text
        head = list(prompt) if max_new == 0 else list(prompt[:-1])
        for k in range(0, len(head), wp):
            n = len(head[k:k + wp])
            t.waves += 1
            for x in head[k:k + wp]: t.fed.append((x, tag(len(text), n, False))); text.append(x)
        if max_new == 0: return t
        text.append(prompt[-1])
        want = 1
        while True:
            m = min(want, gm, max_new - len(t.results) - 1)
            guess = find(text, m) if m > 0 else []
            m = len(guess)
            wave = [text[-1], *guess]
            p = len(text) - 1
            t.waves += 1; t.guesses += m
            t.fed += [(x, tag(p + i, m + 1, True)) for i, x in enumerate(wave)]
            for i in range(m + 1):
                r = self.step(wave[i], p + i)
                t.results.append(r)
                if r[0] in stops or len(t.results) >= max_new: t.owed = m - i; return t
                text.append(r[0])
                if i < m:
                    if guess[i] != r[0]: want = 1; t.outcomes.append((m, i)); break
                    t.right += 1
                elif m: want = min(G, 2 * want); t.outcomes.append((m, m))
