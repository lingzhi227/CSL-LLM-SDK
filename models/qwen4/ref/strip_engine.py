"""Twin of the vocabulary (gen/strip.py, csl/vocab/): the tables in few bits, the embedding a token gives, the token a
hidden vector gives, bit for bit as the PEs compute them."""
import json

import numpy as np

from models.qwen4.ref.region_engine import line_sum

F16, F32, F64, U16, U32 = np.float16, np.float32, np.float64, np.uint16, np.uint32
HEAD_PIECE, EMBED_PIECE = 64, 16                         # hidden values of a PE


class Table:
    """A matrix [tokens, hidden] in `bits` bits: value = (u - 2^(bits - 1)) s, u = 0 .. 2^bits - 1, a scale s (of either
    sign) per token and piece of hidden values. s16 [tokens, pieces]: s 2^k as f16, u [tokens, pieces, piece]. k is
    one number for the matrix; a head cut into parts needs the same k in all of them."""

    def __init__(self, u, s16, k, bits):
        self.u, self.s16, self.k, self.bits = u, s16, int(k), bits
        self.tokens, self.pieces, self.piece = u.shape
        self.half = 1 << (bits - 1)
        # (a head scale is stored divided by 32 at most and must stay a normal f16)
        assert (bits == 8
            or int(u.max()) < 2 * self.half) and s16.dtype == F16 and float(np.abs(s16).min()) >= 2.0 ** -9

    @classmethod
    def rounded(cls, w, bits, piece, k=None):
        """plain rounding with the largest magnitude at the last code"""
        w = np.asarray(w, F32)
        p = w.reshape(len(w), -1, piece)
        return cls.from_scales(p, np.abs(p).max(2) / ((1 << (bits - 1)) - 1), bits, k)

    @classmethod
    def fitted(cls, w, bits, piece, k=None, chunk=4096):
        """The scale with the smallest squared error of 24 candidates, as the precision study rounds (ref/quant.c
        `one`), for the real weights"""
        w = np.asarray(w, F32)
        half = 1 << (bits - 1)
        return cls.from_scales(w.reshape(len(w), -1, piece),
            np.concatenate([fit(w[a:a + chunk].reshape(-1, w.shape[1] // piece, piece), half)
            for a in range(0, len(w), chunk)]), bits, k)

    @classmethod
    def from_scales(cls, p, s, bits, k=None):
        """p [tokens, pieces, piece], scales s [tokens, pieces]: the codes are made for the scale as it is stored"""
        half = 1 << (bits - 1)
        k = int(k if k is not None else np.floor(np.log2(60000.0 / max(float(np.abs(s).max()), 1e-30))))
        s16 = s.astype(F64) * 2.0 ** k
        s16 = np.where(np.abs(s16) < 2.0 ** -9, 2.0 ** -9, s16).astype(F16)
        u = (np.clip(np.rint(p / (s16.astype(F64) * 2.0 ** -k)[:, :, None]), -half, half - 1) + half).astype(np.uint8)
        return cls(u, s16, k, bits)

    def split(self, piece):
        """The same numbers with pieces of `piece` values: every scale as often as needed (an embedding PE holds 16
        values and a scale of its own)"""
        f = self.piece // piece
        assert f * piece == self.piece
        return self if f == 1 else Table(self.u.reshape(self.tokens, -1, piece), np.repeat(self.s16, f, 1), self.k,
            self.bits)

    def save(self, d, name):
        """files of tools/pack_vocab.py"""
        u = self.u.reshape(self.tokens, -1)
        np.save(f"{d}/{name}.u.npy", u[:, 0::2] | (u[:, 1::2] << 4) if self.bits <= 4 else u)
        np.save(f"{d}/{name}.s.npy", self.s16)
        with open(f"{d}/{name}.json", "w", encoding="utf8") as f:
            json.dump(dict(bits=self.bits, k=self.k, tokens=self.tokens, hidden=u.shape[1], piece=self.piece), f)

    @classmethod
    def load(cls, d, name):
        with open(f"{d}/{name}.json", encoding="utf8") as f: m = json.load(f)
        u = np.load(f"{d}/{name}.u.npy", mmap_mode="r")
        s = np.load(f"{d}/{name}.s.npy")
        if m["bits"] <= 4: u = np.stack([u & 15, u >> 4], 2)
        return cls(u.reshape(m["tokens"], -1, m["piece"]), s, m["k"], m["bits"])

    def rows(self, lo, n):
        """token numbers of a PE: past the end copies of token 0, which can never win against it (the lower id wins a
        tie)"""
        t = np.arange(lo, lo + n)
        return np.where(t < self.tokens, t, 0)

    def values(self, t=slice(None)):
        """f32 [tokens, hidden], exact"""
        v = (self.u[t].astype(F32) - F32(self.half)) * (self.s16[t].astype(F32) * F32(2.0 ** -self.k))[..., None]
        return v.reshape(*v.shape[:-2], -1)


def fit(p, half):
    """scales [..] for p [.., piece]: candidates around the largest value at either end of the codes, each replaced by
    the best scale for its codes"""
    v = np.take_along_axis(p, np.abs(p).argmax(-1)[..., None], -1)[..., 0]
    best = np.full(v.shape, np.inf, F32)
    out = np.zeros_like(v)
    for end in (-half, half - 1):
        for f in 0.60 + 0.04 * np.arange(12):
            s = np.where(v == 0, 1, v / F32(end) * F32(f))[..., None]
            c = np.clip(np.rint(p / s), -half, half - 1)
            cc = (c * c).sum(-1)
            t = np.where(cc > 0, (p * c).sum(-1) / np.maximum(cc, 1), 0).astype(F32)
            e = ((p - t[..., None] * c) ** 2).sum(-1)
            b = (e < best) & (cc > 0)
            best, out = np.where(b, e, best), np.where(b, t, out)
    return out


# ---------------------------------------------------------------- the PEs' memory
def field_factor(bits, n):
    """[n]: 2^.. by which the sum of token t of a batch is larger, because its code stays where it is in the word
    (csl/vocab/logits.csl)"""
    f = {8: (1, 1), 5: (1, 32, 1), 4: (1, 16, 1, 16), 6: (1,)}[bits]
    return np.repeat(np.array(f, F32), n // len(f))


def head_words(t: Table, lo, NT, NB, g):
    """csl/vocab/logits.csl: tokens lo .. lo + NT - 1, piece g"""
    r = t.rows(lo, NT)
    n = NT // NB
    b = t.bits
    out = []
    s = t.s16[r, g] / np.tile(field_factor(b, n), NB).astype(F16)
    assert (s * np.tile(field_factor(b, n), NB).astype(F16) == t.s16[r, g]).all()
    for q in range(NB):
        c = t.u[r[q * n:(q + 1) * n], g].T.astype(U16)                       # [value 64][token n]
        if b == 6:
            L = 3 * n // 8
            T = L // 3
            # the two last eighths: 12 bits, as three nibbles at the top of the three thirds
            p = c[:, 2 * L:2 * L + T] | (c[:, 2 * L + T:] << 6)
            top = np.concatenate([p & 15, (p >> 4) & 15, (p >> 8) & 15], 1)
            w = c[:, :L] | (c[:, L:2 * L] << 6) | (top << 12)
        else:
            F = 16 // b
            L = n // F
            w = c[:, :L].copy()
            for j in range(1, F): w |= c[:, j * L:(j + 1) * L] << (b * j)
        out.append(w.astype(U16).reshape(-1))
    return np.concatenate([s.view(U16), *out])


def embed_words(t: Table, lo, NT, i):
    """csl/vocab/values.csl: tokens lo .. , the 16 hidden values from 16 i on"""
    assert t.piece == EMBED_PIECE
    r = t.rows(lo, NT)
    b = t.bits
    bits = ((t.u[r, i][:, :, None] >> np.arange(b, dtype=np.uint8)) & 1).reshape(NT, b, 16).astype(np.uint32)
    c = (bits << np.arange(16, dtype=np.uint32)).sum(2).astype(U16)  # 16 codes of b bits, lowest bit first, are b words
    return np.concatenate([t.s16[r, i].view(U16)[:, None], c], 1).reshape(-1)


# ---------------------------------------------------------------- arithmetic
def halving(x):
    """f32 sum over the last axis (a power of two long) by halving"""
    while x.shape[-1] > 1:
        n = x.shape[-1] // 2
        x = x[..., :n] + x[..., n:]
    return x[..., 0]


def start(x, bits):
    """start value of the sums of one piece (csl/vocab/hroot.csl): x [64] f16"""
    return halving(x.astype(F32)) * F32(-(1 << (bits - 1)) * 2.0 ** -24)


def partial(u, s16, x, bits):
    """The products of one piece for tokens [.., 64], their scales [..], x [64] f16: one f32 rounding per value, values
    in order"""
    acc = np.full(u.shape[:-1], start(x, bits), F32)
    c = u.astype(F64) * 2.0 ** -24
    for v in range(HEAD_PIECE): acc = (acc + c[..., v] * F64(x[v])).astype(F32)  # (exact in f64: 8 + 11 bits and f32)
    return acc * s16.astype(F32)


class Twin:
    """plan: gen/strip.Vocab; head, embed: Table"""

    def __init__(self, plan, head: Table, embed: Table): self.plan, self.head, self.embed = plan, head, embed

    # f32 [hidden]: one PE of a column gives its 16 values, all others zeros
    def embedding(self, token): return self.embed.values(token)

    def logits(self, x):
        """f32 [tokens of the plan] times 2^(k - 24); x: f16 [hidden]"""
        out = np.empty(self.plan.tokens, F32)
        for b in self.plan.blocks():  # a block: tokens lo .. lo + rows NT, its pieces' reduce line
            t = self.head.rows(b.lo, b.rows * b.NT)
            acc = np.stack([partial(self.head.u[t, g], self.head.s16[t, g], x[64 * g:64 * g + 64], self.head.bits)
                for g in b.pieces])
            out[b.lo:b.lo + len(t)] = line_sum(b.line, acc, b.offsets)
        return out

    def next_token(self, x): return int(np.argmax(self.logits(x)))           # the first of equal logits: the lowest id
