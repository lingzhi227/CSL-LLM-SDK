"""Lossless packing of the token embedding for the on-wafer table (csl/embed/table.csl, gen/embed.py).

The BF16 table [V x 5,120] (2.54 GB) does not fit the strip of PEs below the regions at 16 bits per value
(docs/embedding.md §2), so every value is split into
    sign | mantissa   8 bits, stored as is
    exponent          a prefix code of 2-bit digits (gen/embed.py EXP_LEVELS): level l = l digits 3,
                      then a digit 0 .. 2; the 3 most common exponents (73 % of the values) are one
                      digit, the 15 most common at most 5; at the last level digit 3 escapes to the
                      raw 8 bits (4 digits)
Every value's first digit sits at a fixed place (the primary field, 2 words per row), so a lookup
reads its own row directly and decodes 73 % of the values from it; only the other values read
their remaining digits (the continuation) from one stream per PE, located by a 4-bit length per
row and a digit offset per group of 16 rows. Decoding is exact: bf16 = sign << 15 | exponent << 7
| mantissa. ~11 bits per value with the index (docs/embedding.md §3).

A table PE holds rows [lo, lo + n) of one 16-channel slice s (channels 16s .. 16s + 15). Its `tab`
symbol (u32 words; the u16 view is little-endian, word 2i = low half of u32 word i):

  u32 [0] lo   [1] n | nch << 16   [2] SMB | PRB << 16   [3] EXB | IXB << 16   [4] CKB | RWB << 16
  u32 [5 + 3k], [6 + 3k], [7 + 3k]: child k's token range lo, hi (exclusive) and color
  u16 SMB + 8r + k    sign/mantissa bytes of values 2k (low byte) and 2k + 1 (high byte) of row r
  u16 PRB + 2r + h    first digits of values 8h .. 8h + 7 of row r (value 8h + j in bits 15-2j, 14-2j)
  u16 EXB + ...       continuations of all rows, row after row, value after value (2-bit digits,
                      MSB first): level l >= 1 -> l - 1 digits 3 and the final digit
  u16 IXB + r // 4    4-bit continuation length codes, 4 per word (row 4k + j in bits 15 - 4j ..
                      12 - 4j): digits of row r; 15 = raw row: 15 filler digits in the stream (so
                      row r's continuation starts at the checkpoint + the codes before it)
  u16 CKB + g         digit offset (from EXB) of row 16g's continuation
  u16 RWB             number of raw rows, their row indices (ascending), then 8 words each: the
                      16 exponent bytes (value 2k low byte of word k)

Rows whose continuation is longer than MAX_CONT digits are raw rows (0.64 % of the rows and slices
of the checkpoint).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from gen.embed import EXP_LEVELS, LMAX, sym7  # noqa: F401  (the code is part of the plan)

ESC_DIGITS = LMAX + 4                  # LMAX digits 3, then the raw exponent
MAX_CONT = 14                          # length codes 0 .. 14; 15 = raw row
RAW = 15
GROUP = 16                             # rows per digit-offset checkpoint
HEADER_U32 = 5
CHILD_U32 = 3


def _code_tables():
    """Per exponent value (0..255): code length in digits and the digits (padded to ESC_DIGITS)."""
    ndig = np.full(256, ESC_DIGITS, np.int64)
    code = np.zeros((256, ESC_DIGITS), np.uint16)
    for e in range(256):
        ds = [3] * LMAX + [(e >> 6) & 3, (e >> 4) & 3, (e >> 2) & 3, e & 3]
        for l, row in enumerate(EXP_LEVELS):
            if e in row:
                ds = [3] * l + [row.index(e)]
                ndig[e] = l + 1
        code[e, :len(ds)] = ds
    return ndig, code


NDIG, CODE = _code_tables()
_J = np.arange(ESC_DIGITS)[None, :]
_CMASK = (_J >= 1) & (_J < NDIG[:, None])          # [256, ESC_DIGITS]: the continuation digits


def split(rows: np.ndarray):
    """bf16 bits [n, 16] -> (sign/mantissa bytes [n, 16] u8, exponents [n, 16] u8)."""
    rows = np.asarray(rows, np.uint16)
    sm = (((rows >> 15) << 7) | (rows & 0x7F)).astype(np.uint8)
    ex = ((rows >> 7) & 0xFF).astype(np.uint8)
    return sm, ex


def cont_digits(ex: np.ndarray) -> np.ndarray:
    """Continuation length in digits of each row (ex: [..., 16] exponents)."""
    return (NDIG[ex] - 1).sum(axis=-1)


@dataclass
class Child:
    lo: int
    hi: int
    color: int


def _pack_digits(d: np.ndarray) -> np.ndarray:
    """2-bit digits -> u16 words, 8 per word, MSB first."""
    n = (len(d) + 7) // 8
    full = np.zeros(n * 8, np.uint16)
    full[:len(d)] = d
    return (full.reshape(n, 8) << (2 * np.arange(7, -1, -1, dtype=np.uint16))).sum(axis=1).astype(np.uint16)


def pe_words(lo: int, rows: np.ndarray, children: Sequence[Child] = ()) -> np.ndarray:
    """The tab words (u32) of one PE: rows = bf16 bits [n, 16] of tokens lo .. lo + n - 1."""
    rows = np.asarray(rows, np.uint16).reshape(-1, 16)
    n = len(rows)
    sm, ex = split(rows)
    nc = cont_digits(ex)
    raw = nc > MAX_CONT
    lens = np.where(raw, RAW, nc)
    # continuations, row after row; a raw row contributes RAW filler digits instead
    X = np.concatenate([CODE[ex].reshape(n, 16 * ESC_DIGITS), np.zeros((n, RAW), np.uint16)], axis=1)
    M = np.concatenate([_CMASK[ex].reshape(n, 16 * ESC_DIGITS) & ~raw[:, None],
                        np.repeat(raw[:, None], RAW, axis=1)], axis=1)
    stream = X[M]
    starts = np.concatenate([[0], np.cumsum(lens)])[:-1]
    ckpt = starts[0::GROUP].astype(np.int64)
    assert len(stream) < 65536, "digit offsets are u16"
    ew = _pack_digits(stream)
    prim = _pack_digits(CODE[ex][:, :, 0].reshape(-1))                 # 2 words per row
    c4 = np.zeros(((n + 3) // 4) * 4, np.uint16)
    c4[:n] = lens
    iw = ((c4[0::4] << 12) | (c4[1::4] << 8) | (c4[2::4] << 4) | c4[3::4]).astype(np.uint16)
    rawrows = np.nonzero(raw)[0]
    rexp = (ex[rawrows, 0::2].astype(np.uint16) | (ex[rawrows, 1::2].astype(np.uint16) << 8)).reshape(-1)
    rw = np.concatenate([[len(rawrows)], rawrows, rexp]).astype(np.uint16)
    smw = (sm[:, 0::2].astype(np.uint16) | (sm[:, 1::2].astype(np.uint16) << 8)).reshape(-1)
    nch = len(children)
    SMB = 2 * (HEADER_U32 + CHILD_U32 * nch)
    PRB = SMB + len(smw)
    EXB = PRB + len(prim)
    IXB = EXB + len(ew)
    CKB = IXB + len(iw)
    RWB = CKB + len(ckpt)
    assert RWB + len(rw) < 65536
    body = np.concatenate([smw, prim, ew, iw, ckpt.astype(np.uint16), rw]).astype(np.uint16)
    if len(body) % 2:
        body = np.concatenate([body, np.zeros(1, np.uint16)])
    head = [lo, n | (nch << 16), SMB | (PRB << 16), EXB | (IXB << 16), CKB | (RWB << 16)]
    for c in children:
        head += [c.lo, c.hi, c.color]
    return np.concatenate([np.array(head, np.uint32), body.view(np.uint32)])


def pe_size(n: int, ncont: int, nraw: int, nch: int) -> int:
    """u32 words of pe_words: n rows, ncont continuation digits of the non-raw rows, nraw raw rows."""
    u16 = 10 * n + (ncont + RAW * nraw + 7) // 8 + (n + 3) // 4 + (n + GROUP - 1) // GROUP + 1 + 9 * nraw
    return HEADER_U32 + CHILD_U32 * nch + (u16 + 1) // 2


def fill_slice(nc: np.ndarray, caps: Sequence[int]) -> List[int]:
    """Greedy fill of one slice: rows (continuation lengths nc, in token order) into PEs of
    capacities caps (u32 words each, in the slice's token order). Returns every PE's row count."""
    d = np.where(nc > MAX_CONT, 0, nc).astype(np.int64)
    r = (nc > MAX_CONT).astype(np.int64)
    Dc = np.concatenate([[0], np.cumsum(d)])
    Rc = np.concatenate([[0], np.cumsum(r)])
    out, start, N = [], 0, len(nc)
    for cap in caps:
        lo, hi = 0, N - start
        while lo < hi:
            m = (lo + hi + 1) // 2
            if pe_size(m, int(Dc[start + m] - Dc[start]), int(Rc[start + m] - Rc[start]), 0) <= cap:
                lo = m
            else:
                hi = m - 1
        out.append(lo)
        start += lo
    if start < N:
        raise ValueError(f"slice holds {start} of {N} rows: more PEs per slice or a larger NTAB needed")
    return out


def _merge(ivs):
    out = []
    for lo, hi in sorted(ivs):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


class TableLayout:
    """Token ranges and child tables of every table PE (from gen/embed.py's spec.json).

    Every slice fills its PEs in token order (spec slices: head column, then extras); a PE's child
    entries are the maximal token intervals of each child's subtree."""

    def __init__(self, spec: dict, nc: np.ndarray):
        g = spec["geometry"]
        self.NTAB, self.S = g["NTAB"], g["S"]
        self.slices = [[tuple(pe) for pe in pes] for pes in spec["slices"]]
        self.parents = [[tuple(pe) if pe else None for pe in ps] for ps in spec["parents"]]
        self.colors = spec["link_colors"]
        self.V = nc.shape[0]
        assert nc.shape[1] == self.S
        self.ranges, self.children = {}, {}
        for s in range(self.S):
            pes = self.slices[s]
            idx = {pe: i for i, pe in enumerate(pes)}
            kids = [[] for _ in pes]
            for i, par in enumerate(self.parents[s]):
                if par is not None:
                    kids[idx[par]].append(i)
            caps = [self.NTAB - CHILD_U32 * 2 * len(k) for k in kids]       # <= 2 intervals per child
            ns = fill_slice(nc[:, s], caps)
            los = np.concatenate([[0], np.cumsum(ns)])[:-1]

            def sub(i):                                  # token intervals of i's subtree
                ivs = [(int(los[i]), int(los[i] + ns[i]))] if ns[i] else []
                for c in kids[i]:
                    ivs += sub(c)
                return ivs

            for i, pe in enumerate(pes):
                self.ranges[pe] = (int(los[i]), int(ns[i]), s)
                ent = [Child(lo, hi, self.colors[s][c]) for c in kids[i] for lo, hi in _merge(sub(c))]
                assert len(ent) <= 2 * len(kids[i])
                self.children[pe] = ent

    def words(self, pe, rows: np.ndarray) -> np.ndarray:
        lo, n, _ = self.ranges[pe]
        w = pe_words(lo, rows, self.children[pe])
        assert len(w) <= self.NTAB, (pe, len(w), self.NTAB)
        out = np.zeros(self.NTAB, np.uint32)
        out[:len(w)] = w
        return out


# ---------------------------------------------------------------- reference decoder (table.csl's order)
def decode_row(tab: np.ndarray, t: int) -> Optional[np.ndarray]:
    """bf16 bits [16] of token t from a PE's tab words, or None if t is not this PE's."""
    tab = np.asarray(tab, np.uint32)
    t16 = tab.view(np.uint16)
    lo, n = int(tab[0]), int(t16[2])
    if not (lo <= t < lo + n):
        return None
    r = t - lo
    SMB, PRB, EXB, IXB, CKB, RWB = (int(t16[i]) for i in (4, 5, 6, 7, 8, 9))
    code = lambda i: (int(t16[IXB + i // 4]) >> (12 - 4 * (i % 4))) & 15  # noqa: E731
    off = int(t16[CKB + r // GROUP]) + sum(code(i) for i in range(GROUP * (r // GROUP), r))
    if code(r) == RAW:
        nraw = int(t16[RWB])
        k = list(t16[RWB + 1:RWB + 1 + nraw]).index(r)
        w = t16[RWB + 1 + nraw + 8 * k:RWB + 1 + nraw + 8 * k + 8]
        ex = [int(w[i >> 1]) >> (8 * (i & 1)) & 0xFF for i in range(16)]
    else:
        pos = [off]

        def digit():
            p = pos[0]
            pos[0] += 1
            return (int(t16[EXB + (p >> 3)]) >> (14 - 2 * (p & 7))) & 3

        ex = []
        for i in range(16):
            d = (int(t16[PRB + 2 * r + (i >> 3)]) >> (14 - 2 * (i & 7))) & 3
            lv = 0
            while d == 3:
                lv += 1
                if lv == LMAX:
                    d = None
                    break
                d = digit()
            if d is None:
                e = 0
                for _ in range(4):
                    e = (e << 2) | digit()
                ex.append(e)
            else:
                ex.append(EXP_LEVELS[lv][d])
    out = np.zeros(16, np.uint16)
    for i in range(16):
        b = int(t16[SMB + 8 * r + (i >> 1)]) >> (8 * (i & 1)) & 0xFF
        out[i] = ((b & 0x80) << 8) | (ex[i] << 7) | (b & 0x7F)
    return out


# ---------------------------------------------------------------- the table in a wafer program
def slice_digits(table_bits, S: int, chunk: int = 8192) -> np.ndarray:
    """(V, S) continuation digits of every row and slice (TableLayout's fill input); table_bits: (V, 16 S)
    bf16 bits (a memory map is fine)."""
    V = table_bits.shape[0]
    nd = np.zeros((V, S), np.int32)
    for r0 in range(0, V, chunk):
        x = np.asarray(table_bits[r0:r0 + chunk], np.uint16)
        nd[r0:r0 + len(x)] = cont_digits(((x >> 7) & 0xFF).reshape(len(x), S, 16))
    return nd


def table_blocks(spec: dict, table_bits, log=None):
    """The etab words of the table, one plan row at a time: yields (y, (XT, NTAB) u32) for y = 1 .. HT
    (gen/embed.py spec; host/wafer_device.py uploads row y at the table body's row y - 1)."""
    g = spec["geometry"]
    S, XT, HT, NTAB = g["S"], g["XT"], g["HT"], g["NTAB"]
    lay = TableLayout(spec, slice_digits(table_bits, S))
    for y in range(1, HT + 1):
        blk = np.zeros((XT, NTAB), np.uint32)
        for x in range(XT):
            if (x, y) in lay.ranges:
                lo, n, s = lay.ranges[(x, y)]
                blk[x] = lay.words((x, y), np.asarray(table_bits[lo:lo + n, 16 * s:16 * s + 16], np.uint16))
        if log and y % 10 == 0:
            log(f"embedding table rows 1..{y} packed")
        yield y, blk
