"""Attention over a KV cache that is kept in two places, merged exactly from one answer per place.

Each place scans its own positions and returns, per head, three things: the largest score m, the sum l of exp(score - m), and the weighted value sum a of exp(score - m) * value.
Nothing has to be agreed on before the scan, so a layer that is shared between a wafer and a GPU needs ONE crossing: the query goes out, (m, l, a) comes back.
(Known technique: split KV in FlashInfer, decode context parallelism, arXiv 2609.14507.  Here only to state what a crossing must carry and to test it.)"""
import numpy as np


def scan(q, K, V, scale):
    """q [heads, dim], K and V [heads, positions, dim] -> m [heads], l [heads], a [heads, dim]; no positions gives the neutral element"""
    if K.shape[1] == 0:
        return np.full(len(q), -np.inf), np.zeros(len(q)), np.zeros_like(q)
    s = np.einsum("hd,hpd->hp", q, K) * scale
    m = s.max(1)
    e = np.exp(s - m[:, None])
    return m, e.sum(1), np.einsum("hp,hpd->hd", e, V)


def merge(parts):
    """[(m, l, a), ...] -> attended value [heads, dim]"""
    m = np.max([p[0] for p in parts], axis=0)
    f = [np.exp(p[0] - m) for p in parts]
    return sum(x[:, None] * p[2] for x, p in zip(f, parts)) / sum(x * p[1] for x, p in zip(f, parts))[:, None]


def crossing_bytes(heads, dim, kv_heads, kv_on_gpu, word=2):
    """(to the GPU, back) for one token and layer: the query, with the new token's own key and value if they are kept on the GPU; the answer is the weighted sum and two f32 per head"""
    return heads * dim * word + (2 * kv_heads * dim * word if kv_on_gpu else 0), heads * dim * word + heads * 8
