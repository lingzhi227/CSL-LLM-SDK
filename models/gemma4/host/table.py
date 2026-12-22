"""The embedding's rows as the wafer holds them: f16(code f16(step)), from the exact 4-bit form (tools/convert.py). numpy."""
import numpy as np

F16, F32 = np.float16, np.float32
NAME = "embed_tokens.weight"
VOCAB = 262144


def rows(q4, lo, hi):
    """Tokens lo .. hi - 1 as f16 [tokens, hidden]; past the vocabulary: copies of token 0, which can never win against it"""
    n = min(hi, VOCAB) - lo
    one = lambda a, b: (q4.codes(NAME, a, b).astype(F32) * np.repeat(q4.step(NAME, a, b).astype(F16).astype(F32), 32, 1)).astype(F16)
    out = [one(lo, lo + n)] if n > 0 else []
    if n < hi - lo: out.append(np.repeat(one(0, 1), hi - lo - max(n, 0), 0))
    return np.concatenate(out)


def lowered(q4, hidden):
    """[hidden] a host-side embedding of one token is rows(...) * 53 (csl/table.csl, SCALE)"""
    return rows(q4, hidden, hidden + 1)[0].astype(F32) * F32(53.0)
