"""Fixed 12-bit embedding records for the holders (csl/lib/embed_holder.csl; plan: gen/embed_holders.py;
docs/embedding.md §9.3).

A value v (bf16 bits) with exponent e = (v >> 7) & 0xFF in [base, base + 15] is the 12-bit code
    c = sign << 11 | (e - base) << 7 | mantissa  =  (v & 0x8000) >> 4 | ((v & 0x7FFF) - (base << 7)),
and region 0's head turns it back (csl/lib/embed_decode.csl) with
    v = (c & 0x800) << 4 | ((c & 0x7FF) + (base << 7)).
A row of one 16-channel slice is a record of 6 u32 words:
    u16 words 0..7   the low bytes of the 16 codes (code 2k in the low byte of u16 word k, 2k + 1 in its high byte)
    u16 words 8..11  the high nibbles (code 4k + j in bits 4j .. 4j + 3 of u16 word 8 + k)
A raw row (some value's exponent outside [base, base + 15], e.g. a zero; or a record whose first word would
read as the marker) is kept as its 8 words of bf16 pairs (value 2w in the low half of word w) in the PE's raw
list, and its record is [MARK, k, 0, 0, 0, 0] (k: its index in that list). BASE = 107 leaves 0.15 % of the
checkpoint's slice-rows raw (at most 662 in one slice).

A holder's tab (u32 words):
    [0] lo   [1] n | entries << 16   [2] RB | WB << 16   [3] base | cfg << 16 (cfg: cfg_bits, holders whose
    colors are set at run time, csl/lib/embed_holder.csl rt_cfg, e.g. memcpy-free cells; else 0)
    [4 ..)   3 words per child entry: lo, hi (exclusive), color of the child's link
    [RB + 6 r]  record of token lo + r      [WB + 8 k]  raw row k
The plan fills each slice's holders in DFS pre-order of its tree (spec.json `slices`), so every subtree
holds one contiguous token range and each child needs one entry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

BASE = 107
LEVELS = 16
MARK = 0xFFFFFFFF
REC_WORDS, RAW_WORDS, HDR_WORDS, CHILD_WORDS = 6, 8, 4, 3


# ----------------------------------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------------------------------

def pairs(rows: np.ndarray) -> np.ndarray:
    """[n, 16] bf16 bits -> [n, 8] u32 words of bf16 pairs (what the head delivers)."""
    r = rows.astype(np.uint32).reshape(len(rows), 8, 2)
    return r[:, :, 0] | (r[:, :, 1] << 16)


def encode(rows: np.ndarray, base: int = BASE) -> Tuple[np.ndarray, np.ndarray]:
    """[n, 16] bf16 bits -> (records [n, 6] u32, raw [n] bool)."""
    v = rows.astype(np.int32)
    e = (v >> 7) & 0xFF
    raw = ((e < base) | (e > base + LEVELS - 1)).any(axis=1)
    c = ((v & 0x8000) >> 4) | ((v & 0x7FFF) - (base << 7))
    c = np.where(raw[:, None], 0, c).astype(np.uint32)
    u16 = np.zeros((len(rows), 12), np.uint32)
    u16[:, :8] = (c[:, 0::2] & 0xFF) | ((c[:, 1::2] & 0xFF) << 8)
    hi = (c >> 8) & 0xF
    u16[:, 8:] = hi[:, 0::4] | (hi[:, 1::4] << 4) | (hi[:, 2::4] << 8) | (hi[:, 3::4] << 12)
    rec = u16[:, 0::2] | (u16[:, 1::2] << 16)
    raw |= rec[:, 0] == MARK
    return rec, raw


def raw_mask(rows: np.ndarray, base: int = BASE) -> np.ndarray:
    return encode(rows, base)[1]


def decode_words(w8: np.ndarray) -> np.ndarray:
    """Reference of csl/lib/embed_decode.csl: [n, 8] words as they reach the head -> [n, 8] u32 of bf16
    pairs. Word 7 == MARK: a record (words 0..5) with its base (word 6); otherwise already pairs."""
    w8 = np.asarray(w8, np.uint32)
    out = w8.copy()
    rec = w8[:, 7] == MARK
    if rec.any():
        r = w8[rec]
        u16 = np.zeros((len(r), 12), np.uint32)
        u16[:, 0::2] = r[:, :6] & 0xFFFF
        u16[:, 1::2] = r[:, :6] >> 16
        k = np.arange(16)
        lo = (u16[:, k >> 1] >> ((k & 1) * 8)) & 0xFF
        hi = (u16[:, 8 + (k >> 2)] >> ((k & 3) * 4)) & 0xF
        c = lo | (hi << 8)
        v = ((c & 0x800) << 4) | ((c & 0x7FF) + (r[:, 6:7] << 7))
        out[rec] = v[:, 0::2] | (v[:, 1::2] << 16)
    return out


# ----------------------------------------------------------------------------------------------
# Filling a slice's holders
# ----------------------------------------------------------------------------------------------

@dataclass
class SliceFill:
    """Token ranges of one slice's holders (DFS pre-order), their child entries."""
    lo: np.ndarray            # [P] first token of each holder
    n: np.ndarray             # [P] records
    entries: List[List[Tuple[int, int, int]]]   # per holder: (lo, hi, color) of each non-empty child

    def owner(self, t: int) -> int:
        i = int(np.searchsorted(self.lo, t, side="right")) - 1
        while self.n[i] == 0 or not self.lo[i] <= t < self.lo[i] + self.n[i]:
            i -= 1
        return i


def fill_slice(sl: dict, raw: np.ndarray) -> SliceFill:
    """sl: spec.json slice (pes, parent, color, cap), raw: [V] raw mask of the slice's rows."""
    V = len(raw)
    P = len(sl["pes"])
    parent = sl["parent"]
    kids: List[List[int]] = [[] for _ in range(P)]
    for i, p in enumerate(parent):
        if p >= 0:
            kids[p].append(i)
    R = np.concatenate([[0], np.cumsum(raw, dtype=np.int64)])
    lo = np.zeros(P, np.int64)
    n = np.zeros(P, np.int64)
    t = 0
    for i in range(P):
        avail = sl["cap"][i] - HDR_WORDS - CHILD_WORDS * len(kids[i])
        lo[i] = t
        a, b = 0, V - t                         # the largest m with 6 m + 8 raws(t, t + m) <= avail
        while a < b:
            m = (a + b + 1) // 2
            if REC_WORDS * m + RAW_WORDS * (R[t + m] - R[t]) <= avail:
                a = m
            else:
                b = m - 1
        n[i] = a
        t += a
    if t < V:
        raise ValueError(f"slice holds {t} of {V} rows")
    size = np.ones(P, np.int64)                 # subtree sizes (DFS pre-order: subtree of i = i .. i + size)
    for i in range(P - 1, 0, -1):
        size[parent[i]] += size[i]
    end = np.append(lo, V)
    entries = []
    for i in range(P):
        e = []
        for c in kids[i]:
            a, b = int(lo[c]), int(end[c + size[c]] if c + size[c] < P else V)
            if b > a:
                e.append((a, b, int(sl["color"][c])))
        entries.append(e)
    return SliceFill(lo, n, entries)


def cfg_bits(tok_c: int, up_c: int, tok_out_c: int = 0, fwd: bool = False) -> int:
    """tab[3] >> 16 of a holder with run-time colors: token color, link color, re-send color, re-send flag."""
    assert max(tok_c, up_c, tok_out_c) < 32
    return tok_c | (up_c << 5) | (tok_out_c << 10) | (int(fwd) << 15)


from host.embed_rt import RX_CODE, TX_BIT, entry_words, route_entry  # noqa: E402,F401  (route tables)


def route_words(routes, nrt: int) -> np.ndarray:
    """The last nrt words of a tab with run-time routes: routes {color: (rx, tx)} (gen/embed_cells routes of
    the PE), two entries per word (the first in the low half), 0 after the last."""
    return pack_entries([route_entry(c, rx, tx) for c, (rx, tx) in sorted(routes.items())], nrt)


def pack_entries(entries: Sequence[int], nrt: int) -> np.ndarray:
    """Route entries (route_entry) as the nrt route-table words (host/embed_rt.entry_words), as u32."""
    return np.array(entry_words(entries, nrt), np.uint32)


def tab_words(cap: int, lo: int, n: int, entries: Sequence[Tuple[int, int, int]], rec: np.ndarray,
              raw: np.ndarray, prs: np.ndarray, base: int = BASE, cfg: int = 0) -> np.ndarray:
    """One holder's tab: rec / raw / prs are the slice's records, raw mask and bf16 pairs for its rows
    lo .. lo + n (already sliced)."""
    tab = np.zeros(cap, np.uint32)
    ne = len(entries)
    RB = HDR_WORDS + CHILD_WORDS * ne
    WB = RB + REC_WORDS * n
    k_raw = np.nonzero(raw)[0]
    assert WB + RAW_WORDS * len(k_raw) <= cap and WB < 65536 and n < 65536, (cap, n, len(k_raw))
    tab[0], tab[1], tab[2], tab[3] = lo, n | (ne << 16), RB | (WB << 16), base | (cfg << 16)
    for j, (a, b, c) in enumerate(entries):
        tab[HDR_WORDS + 3 * j:HDR_WORDS + 3 * j + 3] = (a, b, c)
    r = rec.copy()
    r[k_raw] = 0
    r[k_raw, 0] = MARK
    r[k_raw, 1] = np.arange(len(k_raw))
    tab[RB:WB] = r.reshape(-1)
    if len(k_raw):
        tab[WB:WB + RAW_WORDS * len(k_raw)] = prs[k_raw].reshape(-1)
    return tab


def owner_send(tab: np.ndarray, t: int) -> Optional[np.ndarray]:
    """Reference of the holder's owner step: the 8 words it sends for token t, or None."""
    lo, n = int(tab[0]), int(tab[1] & 0xFFFF)
    if not lo <= t < lo + n:
        return None
    RB, WB = int(tab[2] & 0xFFFF), int(tab[2] >> 16)
    p = RB + REC_WORDS * (t - lo)
    if tab[p] == MARK:
        k = int(tab[p + 1])
        return tab[WB + RAW_WORDS * k:WB + RAW_WORDS * (k + 1)].copy()
    return np.concatenate([tab[p:p + 6], [tab[3] & 0xFFFF, MARK]]).astype(np.uint32)


def decode_tab(tab: np.ndarray) -> np.ndarray:
    """Every row a holder's tab holds, as [n, 8] u32 bf16 pairs (the host-side exactness check)."""
    lo, n = int(tab[0]), int(tab[1] & 0xFFFF)
    if n == 0:
        return np.zeros((0, 8), np.uint32)
    RB, WB = int(tab[2] & 0xFFFF), int(tab[2] >> 16)
    rec = tab[RB:RB + REC_WORDS * n].reshape(n, REC_WORDS)
    w8 = np.zeros((n, 8), np.uint32)
    w8[:, :6], w8[:, 6], w8[:, 7] = rec, tab[3] & 0xFFFF, MARK
    isr = rec[:, 0] == MARK
    if isr.any():
        k = rec[isr, 1].astype(np.int64)
        w8[isr] = tab[WB + RAW_WORDS * k[:, None] + np.arange(8)]
    return decode_words(w8)
