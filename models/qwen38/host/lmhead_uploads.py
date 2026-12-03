"""Host transfers of the vocabulary head (gen/lmhead.py), as host/wafer_device.Upload rectangles in head
coordinates (a wafer program adds the head's origin, as for the regions in host/region_uploads.py).

Before f_init (once):
    cells     wt    the f16 tiles as u32 pairs (gen.weights.lmhead_tiles), in chunks of row ends
    heads     wt    [1 + w of model.norm (K, f32 bits) | words to forward on a hand-off receive]; two gains:
                    [1 + w | 1 + w of mtp.norm | count | select], two sources (MTP): + the y lane's forward count,
                    the g chain's forward count (gen/handoff.py plan_json head counts2 / gcounts)
    row ends  wt    [first vocabulary index of the row end] as f32 bits
Per pass (standalone program only; in the wafer program the hand-off brings h):
    heads     x     h of the position (K f32, bf16 values; zero past D)
After a pass: the token is rec[0] of the corner (`token`); records and logits of the last pass are
the programs' rec / lrec (read_*).
The cell rectangle is split by the row-end column (XR) and the head row (YH): x runs (first x, count,
first column) and y runs (first y, count, first row end).
"""
from __future__ import annotations

from typing import Callable, Iterator, List, Optional

import numpy as np

from host.wafer_device import Upload

F32 = np.float32


def x_runs(g):
    return [(0, g.XR, 0), (g.XR + 1, g.C - g.XR, g.XR)]


def y_runs(g):
    return [(0, g.YH, 0), (g.YH + 1, g.R - g.YH, g.YH)]


def head_words(g, norm_bits, counts=None, norm2_bits=None, select=0, counts2=None, gcounts=None) -> np.ndarray:
    """(C, K + 1) u32: every head's wt (its chunk of 1 + w, then its hand-off forward count). norm2_bits (a head
    with gains = 2, gen/lmhead.py --gains 2): (C, 2K + 2) = [1 + w | 1 + w of norm2 | count | select]. counts2,
    gcounts (two sources, the MTP's y lane and g chain: csl/lmhead/head.csl WT_CNT2, WT_GCNT): (C, 2K + 4)."""
    from ref.lmhead import head_inputs
    gains = 1 if norm2_bits is None else 2
    two = counts2 is not None
    assert not two or (gains == 2 and gcounts is not None), "two sources: two gains, the y and g counts"
    out = np.zeros((g.C, gains * g.K + gains + (2 if two else 0)), np.uint32)
    for i, nb in enumerate([norm_bits] + ([] if norm2_bits is None else [norm2_bits])):
        _, w1 = head_inputs(g, np.zeros((1, g.D), np.uint16), nb)
        out[:, i * g.K:(i + 1) * g.K] = w1.reshape(g.C, g.K).view(np.uint32)
    if counts is not None:
        out[:, gains * g.K] = np.asarray(counts, np.uint32)
    if gains == 2:
        out[:, 2 * g.K + 1] = select
    if two:
        out[:, 2 * g.K + 2] = np.asarray(counts2, np.uint32)
        out[:, 2 * g.K + 3] = np.asarray(gcounts, np.uint32)
    return out


def head_uploads(g, norm_bits, counts=None, norm2_bits=None, select=0, counts2=None, gcounts=None) -> List[Upload]:
    """The heads' wt (head_words): with two gains, uploaded again before a pass to set its gain (select)."""
    hw = head_words(g, norm_bits, counts, norm2_bits, select, counts2, gcounts)
    return [Upload("wt", hw[c0:c0 + n][None], x0, g.YH, n, 1, hw.shape[1]) for x0, n, c0 in x_runs(g)]


def small_uploads(g, norm_bits, counts=None, norm2_bits=None, select=0, counts2=None, gcounts=None) -> List[Upload]:
    """Heads' and row ends' wt (a few KB). counts: words each head forwards on a hand-off receive
    (head order; gen/handoff.py plan_json head counts), None in the standalone program. norm2_bits, select: the
    second gain (mtp.norm) and the gain of the next pass (gen/lmhead.py --gains 2)."""
    out = head_uploads(g, norm_bits, counts, norm2_bits, select, counts2, gcounts)
    base = (np.arange(g.R, dtype=F32) * F32(g.M)).view(np.uint32)
    out += [Upload("wt", base[r0:r0 + n].reshape(n, 1, 1), g.XR, y0, 1, n, 1) for y0, n, r0 in y_runs(g)]
    return out


def h_uploads(g, h_bits) -> List[Upload]:
    """One position's h (D bf16 bits) into the heads' x (standalone program)."""
    from ref.lmhead import head_inputs
    h, _ = head_inputs(g, np.asarray(h_bits, np.uint16)[None], np.zeros(g.D, np.uint16))
    hh = h.reshape(g.C, g.K)
    return [Upload("x", hh[c0:c0 + n][None], x0, g.YH, n, 1, g.K) for x0, n, c0 in x_runs(g)]


def token(g, d2h) -> int:
    """The last pass's token (u32 vocabulary id): the corner's rec[0], a 1-word read."""
    return int(d2h("rec", g.XR, g.YH, 1, 1, 1)[0, 0, 0])


def cell_uploads(g, tiles: Callable[[int, int], np.ndarray], rows: Optional[int] = None) -> Iterator[Upload]:
    """Cells' wt in chunks of `rows` row ends (None: whole quadrants). tiles(r0, r1) returns the
    gen.weights.lmhead_tiles of row ends r0 .. r1 (so the caller decides what stays in memory)."""
    for y0, ny, r0 in y_runs(g):
        step = ny if rows is None else rows
        for a in range(0, ny, step):
            b = min(ny, a + step)
            t = tiles(r0 + a, r0 + b).view(np.uint32)            # (b − a, C, K·M/2)
            for x0, nx, c0 in x_runs(g):
                yield Upload("wt", np.ascontiguousarray(t[:, c0:c0 + nx]), x0, y0 + a, nx, b - a, t.shape[2])


def read_rowends(g, d2h, sym: str, n: int) -> np.ndarray:
    """(R, n) words of a row-end symbol; d2h(sym, x0, y0, w, h, n) -> (h, w, n) u32."""
    return np.concatenate([d2h(sym, g.XR, y0, 1, ny, n)[:, 0] for y0, ny, _ in y_runs(g)])


def read_heads(g, d2h, sym: str, n: int) -> np.ndarray:
    """(C, n) words of a head symbol."""
    return np.concatenate([d2h(sym, x0, g.YH, nx, 1, n)[0] for x0, nx, _ in x_runs(g)])


def read_cells(g, d2h, sym: str, n: int) -> np.ndarray:
    """(R, C, n) words of a cell symbol."""
    rows = []
    for y0, ny, _ in y_runs(g):
        rows.append(np.concatenate([d2h(sym, x0, y0, nx, ny, n) for x0, nx, _ in x_runs(g)], axis=1))
    return np.concatenate(rows, axis=0)
