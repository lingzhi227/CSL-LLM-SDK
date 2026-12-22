"""Twin of the vocabulary strip (gen/strip.py, csl/table.csl, csl/pick.csl): the embedding a token gives, and the token a hidden vector gives, bit for bit. table: [tokens, hidden] f16."""
import numpy as np

from models.gemma4.ref.region_engine import line_sum

F16, F32 = np.float16, np.float32
D = 64


def embed(table, token, scale=53.0): return table[token].astype(F32) * F32(scale)


def head_input(h, wn): return (h * wn.astype(F32)).astype(F16)


def fold_argmax(v):
    """Maximum by pairwise folds, its place by going back through the levels (csl/pick.csl)"""
    lv = [v]
    while len(lv) < 9:
        a = lv[-1]; n = len(a); h = n // 2; r = n - h
        b = a[:r].copy()
        b[:h] = np.maximum(a[:h], a[r:])
        lv.append(b)
    top, i = lv[-1][0], 0
    for a in lv[-2::-1]:
        if a[i] != top: i += len(a) - len(a) // 2
    return top, i


def logits(strip, table, x):
    """[rows, NT]: the sums as the row reduce makes them. table must have strip.tokens rows (rows past the vocabulary are copies of row 0)."""
    n = len(strip.token_rows)
    t = table.reshape(n, strip.NT, strip.TC, D)
    xs = x.reshape(strip.TC, D).astype(F32)
    acc = np.zeros((strip.TC, n, strip.NT), F32)
    for c in range(D): acc = acc + t[:, :, :, c].transpose(2, 0, 1).astype(F32) * xs[:, c][:, None, None]
    return line_sum(strip.lines["vr"].coll, acc, range(strip.TC))


def next_token(strip, table, x):
    best = None
    for r, v in enumerate(logits(strip, table, x)):
        top, i = fold_argmax(v)
        if best is None or top > best[0]: best = (top, strip.NT * r + i)
    return best[1]
