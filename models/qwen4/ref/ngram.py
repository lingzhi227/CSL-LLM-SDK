"""Row numbers of the hashed n-gram embedding (published rule: modeling_qwen4_moe.Qwen4MoeTextNGramEmbedding). Integers
only."""
import numpy as np
from ..config import C

M64 = (1 << 64) - 1


def _splitmix64(v):
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return v ^ (v >> 31)


def multipliers():
    half = max(1, ((1 << 63) - 1) // C.vocab // 2)
    return [2 * (_splitmix64((C.seed + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % half) + 1 for i in range(C.ngram)]


def _prime(n):
    if n % 2 == 0: return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0: return False
        d += 2
    return n > 1


def head_sizes():
    out, p = [], C.ngram_base - 1
    for _ in range(C.ple_heads):
        p += 1
        while not _prime(p): p += 1
        out.append(p)
    return out


MULT = multipliers()
SIZES = head_sizes()
OFFSETS = [sum(SIZES[:i]) for i in range(C.ple_heads)]


def rows(ids, before=()) -> np.ndarray:
    """global table rows [T, 16] for the tokens `ids` that follow `before`. An end-of-text token starts a new context:
    earlier tokens then count as end-of-text."""
    full = list(before)[-(C.ngram - 1):]
    full = [C.eos] * (C.ngram - 1 - len(full)) + full + list(ids)
    out = np.empty((len(ids), C.ple_heads), np.int64)
    for t in range(len(ids)):
        p = t + C.ngram - 1
        w = [full[p]]
        seen = False
        for s in range(1, C.ngram):
            # the token before the current one ended a text: it and everything before it do not count
            seen = seen or full[p - s] == C.eos
            w.append(C.eos if seen else full[p - s])
        mix = w[0] * MULT[0]
        h = 0
        for n in range(2, C.ngram + 1):
            mix ^= w[n - 1] * MULT[n - 1]
            for _ in range(C.ple_heads // (C.ngram - 1)):
                out[t, h] = mix % SIZES[h] + OFFSETS[h]
                h += 1
    return out
