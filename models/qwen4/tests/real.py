"""Real layers for the region's twin and tests: which kind a layer is, its numbers, and stand-ins with exact arithmetic
for what a region is connected to. Needs torch."""
from pathlib import Path

import numpy as np
import torch

from ..gen import pack
from ..gen.region import RegionPlan
from ..ref import ngram
from ..ref.model import Weights, rms, rope
from ..ref.region_engine import Region


# (-1: the drafting layer)
def kind(layer):
    return "m" if layer < 0 else "n" if layer == 1 else "f" if layer == 39 else "s" if layer % 4 == 3 else "g"


def numbers(w, layer, codes, books=None):
    """gen/pack.Numbers of a layer; books: the n-gram table's codebooks (layer 1)"""
    L = pack.load_sparse(w, layer, codes, "hyper_connection_mixer." if layer == 39
        else None) if kind(layer) in "sfm" else pack.load_layer(w, layer, codes)
    P = pack.prepare(L, **pack.ranges(layer))
    P.ng = pack.prepare_ngram(pack.load_ngram(w, books)) if layer == 1 else None
    return P


class Table(Weights):
    """the checkpoint with the n-gram table in its 2-bit form; codes(row numbers [.., 16]) -> u8 [.., 16, 32]"""
    def __init__(self, root, d):
        super().__init__(root)
        self.books = np.load(Path(d) / "codebooks.npy")
        self.H = [np.load(Path(d) / f"H{h}.npy", mmap_mode="r") for h in range(16)]

    def codes(self, rows):
        r = np.asarray(rows).reshape(-1, 16)
        return np.stack([[self.H[h][int(x[h]) - ngram.OFFSETS[h]] for h in range(16)]
            for x in r]).reshape(*np.shape(rows), 32)

    def table(self, rows):
        c = self.codes(rows)
        return torch.from_numpy(self.books[np.arange(16)[:, None], c].reshape(*c.shape[:-1], 128))


class Pool:
    """the attention of a sparse layer from the words of the link, as ref/model.py computes it (f32): everything up to t
    is seen, so at most 2,051 positions. A smaller t again overwrites, as after a wrong draft"""
    def __init__(self, w, layer):
        p = f"layers.{layer}.self_attn." if layer >= 0 else "mtp.layers.0.self_attn."
        self.wq, self.wk = w(p + "q_norm.weight"), w(p + "k_norm.weight")
        self.kd = pack.kv_dims(128)
        self.K, self.V, self.asked, self.given = {}, {}, [], []

    def __call__(self, t, link):
        x = torch.from_numpy(np.ascontiguousarray(link))
        part = lambda k, n: x[:, slice(*pack.SUMS[k])].reshape(128, n, 2)
        pos = torch.tensor([t])
        v = {}
        for k, n in (("q", 16), ("k", 2), ("v", 2)):
            v[k] = torch.empty(n, 256)
            v[k][:, self.kd] = part(k, n).transpose(0, 1)
        q = rope(rms(v["q"][None], self.wq), pos)[0]
        self.K[t], self.V[t] = rope(rms(v["k"][None], self.wk), pos)[0], v["v"]
        K, V = (torch.stack([s[i] for i in range(t + 1)]) for s in (self.K, self.V))
        o = torch.stack([torch.softmax(q[h] @ K[:, h // 8].T / 16, -1) @ V[:, h // 8] for h in range(16)])
        lu = (o[:, self.kd].transpose(0, 1).reshape(128,
            32).numpy() * np.float32(2.0 ** -pack.POOL_DOWN)).astype(np.float16)
        self.asked.append(np.array(link))
        self.given.append(lu)
        return lu


def twin(w, layer, P, V=8, ex=256):
    c = kind(layer)
    return Region(RegionPlan(128, V, ex, "CS3", sparse=c in "sfm", ngram=c == "n", final=c in "fm", draft=c == "m"), P,
        Pool(w, layer) if c in "sfm" else None)
