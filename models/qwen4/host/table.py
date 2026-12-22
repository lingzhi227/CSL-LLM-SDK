"""The n-gram table on the device (gen/ngram.py, docs/ngram.md): every table PE's rows and numbers, every collector PE's
numbers.

data: the directory of tools/table.py (H<h>.npy: u8 [rows of head h][32], 4 values per byte, the first index in the
  low byte of word 0). The codebooks go to layer 1's mid PEs with that region's weights (gen/pack.py).
"""
from pathlib import Path

import numpy as np

from .device import log

U32 = np.uint32


def load(dev, t, data, rows_at_once=8):
    """t: gen/ngram.NgramTable. 321 MB per head, sent in pieces of `rows_at_once` PE rows"""
    me, row = t.numbers()
    x0, y0 = t.x0, t.y0
    dev.put("me", me, x0 + 1, y0, t.w, t.H)
    dev.put("row", row, x0, y0, 1, t.H)
    for h in range(16):
        idx = np.load(Path(data) / f"H{h}.npy", mmap_mode="r")
        assert idx.shape == (t.sizes[h], 32), (h, idx.shape)
        band = t.band(h, np.ascontiguousarray(idx).view(U32))                          # [bh][w][rows bw]
        for k in range(0, t.bh, rows_at_once):
            n = min(rows_at_once, t.bh - k)
            dev.put("rows", band[k:k + n], x0 + 1, y0 + h * t.bh + k, t.w, n)
        log(f"n-gram table: head {h} sent")


def barrier(dev, t, data):
    """reads back the numbers of every PE and the first row of every table PE (a transfer reads from the start of a
    symbol), and compares them"""
    me, row = t.numbers()
    x0, y0 = t.x0, t.y0
    assert (dev.get("me", x0 + 1, y0, t.w, t.H, 2, U32) == me).all() and (dev.get("row", x0, y0, 1, t.H, 2,
        U32) == row).all(), "n-gram table: numbers"
    for h in range(16):
        band = t.band(h, np.ascontiguousarray(np.load(Path(data) / f"H{h}.npy", mmap_mode="r")).view(U32))
        got = dev.get("rows", x0 + 1, y0 + h * t.bh, t.w, t.bh, t.bw, U32)
        assert (got == band[..., :t.bw]).all(), f"n-gram table: rows of head {h}"
