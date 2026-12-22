"""Rounded forms of the weights, for the precision study. A spec is a comma-separated list of key=format:

  e = expert matrices      symB@RxC   B-bit integers, one scale per tile of R hidden values x C channels (the piece
    of an expert's matrix that one PE holds)
                           fp8        the official FP8 release (codes and scales read from its files);   dir:PATH
                             the codes of tools/quantize.py
  s = shared expert        symB@RxC;   dir:PATH   the codes of tools/quantize.py (shared.npz)
  t = n-gram table         rowB       B-bit integers, one scale per row of 128;  pqDxK: product quantization, K-bit
        index per D values (codebook trained on random rows), one gain per row;  pqnDxK: the same with one gain for
        the whole table (all rows have nearly the same size), the form a table PE would hold: 4 x 8 bits = 16 values
        in one 32-bit word
                           fp8        the official FP8 release;   zero: no n-gram contribution;   dir:PATH   the
                             indices and codebooks of tools/table.py (the form the wafer holds)
  x = which rows of the table are exact in spite of t:   prompt   those of the tokens before the reply (the host
        sends a prompt's rows with its tokens);   seen   also an n-gram that occurred at least LAG positions earlier
        in the text (a cache on the wafer that the host fills as the conversation goes; LAG = 8 positions for its
        round trip)
  o = all other matrices of the layers (GDN, attention, residual gates, router, shared expert)   symB@RxC with R
    inputs, C outputs
  b = embedding, h = vocabulary head:   symB   B-bit integers, one scale per token and piece of 64 values;
    dir:PATH:NAME   the tables of tools/pack_vocab.py as the wafer holds them (NAME: head, embed, embed16)
  k = K, V and index keys of the sparse layers, as they are stored:   e4m3: FP8 E4M3 with one power of two per 32
    values (the codec of the Qwen3.8 engine, the largest magnitude at 240 to 480);   f16
"""
import ctypes

import numpy as np
import torch
import torch.nn.functional as F

from ..config import C
from . import ngram
from .checkpoint import Checkpoint, e4m3_table
from .model import Weights, _limit, kernel


LIB = kernel("quant")
LIB.sym_tiles.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5


def sym(w, bits, inp, out):
    """w [outputs, inputs]: one scale per tile of `out` outputs x `inp` inputs"""
    O, I = w.shape
    assert O % out == 0 and I % inp == 0 and out * inp <= 4096, (w.shape, inp, out)
    x = w.contiguous().clone()
    LIB.sym_tiles(x.numpy().ctypes.data, O, I, out, inp, bits)
    return x


def e4m3(x, block=32):
    """x [.., n]: rounded to E4M3 (to nearest, ties to even) with a power of two per `block` consecutive values"""
    sh = x.shape
    y = x.reshape(*sh[:-1], -1, block)
    m = y.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = torch.exp2(torch.floor(torch.log2(m)) - 7)  # m / s in [128, 256): 4 exponent bits below it, far from 448
    z = y / s
    e = torch.floor(torch.log2(z.abs().clamp_min(2.0 ** -6))).clamp(-6, 8)
    q = torch.exp2(e - 3)
    return (torch.round(z / q) * q * s).reshape(sh)                       # (torch.round: half to even)


def parse_tile(f):                                           # "sym5@16x4" -> (5, 16, 4)
    b, t = f[3:].split("@")
    r, c = t.split("x")
    return int(b), int(r), int(c)


def expand(q, e):
    """gate, up, down of expert e from the packed codes and scales of one layer (tools/quantize.py; shared.npz: e = the
    layer, -1 the drafting layer)"""
    def codes(b):
        o = np.empty((b.shape[0], b.shape[1] * 2), np.float32)
        o[:, 0::2], o[:, 1::2] = ((b & 15) ^ 8).astype(np.int8) - 8, ((b >> 4) ^ 8).astype(np.int8) - 8
        return o
    a = codes(q["a"][e]) * np.repeat(np.repeat(q["sa"][e], 4, 0), 16, 1)
    b = codes(q["b"][e]) * np.repeat(np.repeat(q["sb"][e], 16, 0), 4, 1)
    h = C.expert_inter
    return torch.from_numpy(a[:h]), torch.from_numpy(a[h:]), torch.from_numpy(b)


class Codebooks:
    """k-means codebook on random rows of the table (gain removed); deterministic"""
    _c = {}

    @classmethod
    def get(cls, base, d, k):
        if (d, k) not in cls._c:
            rng = np.random.default_rng(0)
            n = 24000 if k <= 8 else 60000
            r = np.sort(rng.integers(0, 160_000_000, n))
            x = base.table(r).numpy()
            x = x / np.maximum(np.sqrt((x ** 2).mean(1, keepdims=True)), 1e-12)
            s = torch.from_numpy(x.reshape(-1, d)[rng.permutation(n * 128 // d)[:400_000]])
            c = s[torch.from_numpy(rng.permutation(len(s))[:1 << k])].clone()
            for _ in range(25):
                a = torch.cat([torch.cdist(p, c).argmin(1) for p in s.split(50_000)])
                cnt = torch.bincount(a, minlength=1 << k)
                new = torch.zeros_like(c).index_add_(0, a, s) / cnt.clamp_min(1)[:, None]
                c = torch.where(cnt[:, None] > 0, new, s[torch.from_numpy(rng.integers(0, len(s), 1 << k))])
            cls._c[d, k] = c
        return cls._c[d, k]


class Rounded(Weights):
    """Weights of a chain; `base` = the checkpoint's Weights, `fp8` = a Checkpoint of the official FP8 release (only for
    the fp8 formats)"""

    def __init__(self, base: Weights, spec: str, fp8=None):
        super().__init__(base.ck)
        _limit(LIB)
        self.base, self.fp8 = base, fp8
        self.spec = dict(s.split("=", 1) for s in spec.split(",") if s)
        self._e4m3 = torch.from_numpy(e4m3_table())
        self._shard8 = None
        self._q_at = None

    def _vocab(self, f):
        from .strip_engine import Table
        _, d, name = f.split(":")
        return Table.load(d, name)

    def embed_rows(self, ids):
        f = self.spec.get("b")
        if f and f.startswith("dir:"):
            if not hasattr(self, "_emb"): self._emb = self._vocab(f)
            return torch.from_numpy(self._emb.values(np.asarray(ids)))
        x = torch.from_numpy(self.ck.f32("embed_tokens.weight", ids))
        return sym(x.reshape(-1, x.shape[-1]), int(f[3:]), 64, 1).view(x.shape) if f else x

    def __call__(self, name):
        if name in self._c: return self._c[name]
        t = self.base(name)
        if name == "lm_head.weight" and self.spec.get("h", "").startswith("dir:"):
            # (the padded rows: the gate looks at real tokens only)
            v = self._vocab(self.spec["h"])
            t = t.clone()
            t[:v.tokens] = torch.from_numpy(v.values())
            t[v.tokens:] = 0
            self._c[name] = t
            return t
        if name == "lm_head.weight" and self.spec.get("h"):
            t = self._c[name] = sym(t, int(self.spec["h"][3:]), 64, 1)
            return t
        f = self.spec.get("s")
        if f and ".shared_expert." in name:
            p, k = name.split("shared_expert.")
            k = k.split("_")[0]
            if f.startswith("dir:"):
                if not hasattr(self, "_sh"):
                    z = np.load(f[4:] + "/shared.npz")
                    self._sh = {n: z[n] for n in z.files}
                g = dict(zip(("gate", "up", "down"), expand(self._sh, int(p.split(".")[1]) if p.startswith("layers")
                    else -1)))
            else:
                b, r, c = parse_tile(f)
                g = dict(gate=lambda: sym(t, b, r, c), up=lambda: sym(t, b, r, c), down=lambda: sym(t, b, c, r))
                g[k] = g[k]()
            self._c[name] = g[k]
            return g[k]
        f = self.spec.get("o")
        if f and name.startswith("layers.") and t.dim() == 2 and "conv1d" not in name and "experts" not in name and min(t.shape) > 8:
            b, i, o = parse_tile(f)
            t = sym(t, b, i, o if t.shape[0] % o == 0 else 1)
        self._c[name] = t
        return t

    def expert(self, l, e):
        f = self.spec.get("e")
        if f == "fp8":
            out = []
            p = f"layers.{l}.mlp.experts.{e}." if l >= 0 else f"mtp.layers.0.mlp.experts.{e}."
            for k in ("gate_proj", "up_proj", "down_proj"):
                w = self._e4m3[torch.from_numpy(self.fp8.raw(p + k + ".weight").astype(np.int64))]
                s = torch.from_numpy(np.array(self.fp8.raw(p + k + ".weight_scale_inv")))
                out.append(w * s.repeat_interleave(128, 0).repeat_interleave(128, 1))
            return tuple(out)
        if f and f.startswith("dir:"):
            if self._q_at != l:
                self._q, self._q_at = np.load(f"{f[4:]}/L{l}.npz" if l >= 0 else f"{f[4:]}/mtp.npz"), l
                self._q = {k: self._q[k] for k in self._q.files}
            return expand(self._q, e)
        g, u, d = self.base.expert(l, e)
        if not f: return g, u, d
        b, r, c = parse_tile(f)
        return sym(g, b, r, c), sym(u, b, r, c), sym(d, b, c, r)  # gate, up: inputs = hidden; down: inputs = channels

    def kv(self, x):
        f = self.spec.get("k")
        return x if not f else e4m3(x) if f == "e4m3" else x.half().float()

    def expert_out(self, l, e, x):
        if not self.spec.get("e"): return self.base.expert_out(l, e, x)
        g, u, d = self.expert(l, e)
        return F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d)

    first_reply = 0  # compare.py sets it: the first position whose token the model made itself
    LAG = 8

    def table(self, rows):
        y = self._table(rows)
        x = self.spec.get("x")
        if not x: return y
        # per position: bigram rows, trigram rows
        T = rows.shape[0]
        exact = np.zeros((T, 2), bool)
        exact[:self.first_reply + 1] = True
        if x == "seen":
            for n in range(2):
                last = {}
                for t in range(T):
                    k = tuple(rows[t, 8 * n:8 * n + 8].tolist())
                    if k in last and t - last[k] >= self.LAG: exact[t, n] = True
                    last.setdefault(k, t)
        self.share_exact = exact[self.first_reply + 1:].mean(0)             # of the reply's bigrams, trigrams
        return torch.where(torch.from_numpy(np.repeat(exact, 8, 1))[..., None], self.base.table(rows), y)

    def _table(self, rows):
        f = self.spec.get("t")
        if f == "fp8":
            if self._shard8 is None:
                self._shard8 = self.fp8.raw("layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight").shape[0]
            s = self.fp8.f32("layers.1.ple.ple_embedding.ngram_embedding.weight_scale")[0]
            out = np.empty(rows.shape + (C.ple_head_dim,), np.uint8)
            for i in np.ndindex(rows.shape):
                k, r = divmod(int(rows[i]), self._shard8)
                out[i] = self.fp8.raw(f"layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight")[r]
            return self._e4m3[torch.from_numpy(out.astype(np.int64))] * float(s)
        if f and f.startswith("dir:"):
            if not hasattr(self, "_tb"):
                self._tb = (np.load(f[4:] + "/codebooks.npy"),
                    [np.load(f"{f[4:]}/H{h}.npy", mmap_mode="r") for h in range(C.ple_heads)])
            cb, idx = self._tb
            o = np.empty(rows.shape + (C.ple_head_dim,), np.float32)
            for h in range(C.ple_heads):
                o[..., h, :] = cb[h][np.asarray(idx[h][rows[..., h] - ngram.OFFSETS[h]])].reshape(rows.shape[:-1]
                    + (C.ple_head_dim,))
            return torch.from_numpy(o)
        x = self.base.table(rows)
        if not f: return x
        if f == "zero": return torch.zeros_like(x)
        y = x.reshape(-1, C.ple_head_dim).clone()
        if f.startswith("row"): return sym(y, int(f[3:]), C.ple_head_dim, 1).view(x.shape)
        one = f.startswith("pqn")
        d, k = (int(v) for v in f[3 if one else 2:].split("x"))
        g = y.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
        # root mean square of the entries of the table (192,000 rows, both n-gram orders)
        if one: g = torch.full_like(g, 0.2446)
        c = Codebooks.get(self.base, d, k)
        z = (y / g).view(-1, d)
        z = torch.cat([c[torch.cdist(p, c).argmin(1)] for p in z.split(50_000)]).view(y.shape)
        if one: return (z * 0.2446).view(x.shape)
        # best gain for the chosen shapes
        g = (y * z).sum(1, keepdim=True) / z.pow(2).sum(1, keepdim=True).clamp_min(1e-12)
        return (z * g).view(x.shape)
