"""Fast, bit-identical form of the region's cell sums (ref.region_gdn.cell_partials + line_sum) for
whole-model emulation (host/emu_device.py).

A block's FP8 cell tiles are a segmented dot product: every cell multiplies its L operands by the
tile's codes and sums the f32 products in increasing input order from 0 (the cell's gemv loop),
then scales the partial by f32(f32(s_in · s_block) · 2^16); the reduction collectives sum the
partials along the row (A) or column (B) in their tree order. ref.region_gdn.cell_partials does that
on (rows, inputs) arrays with large temporaries (~17 s per decoder layer); here the codes are kept
input-major, (L, rows, cells) uint8, and every row chunk accumulates in place in a thread pool
(numpy releases the GIL). Same f32 operations in the same order, so the results are bit-identical
(asserted by tests/check_cell_tiles.py on real layers).

`CellTiles(kind, tiles)` takes gen/weights.block_tiles' output; `a_sums` / `b_sums` replace
ref.real_layer.a_sums / b_sums. `save` / `load` keep the input-major codes as .npy memory maps
(about 400 MB per decoder layer).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ref.mlp_slice import F32, TWO16, f16_operand, line_sum, quantize_groups

LUT = f16_operand(np.arange(256))                                           # code -> kernel f16 operand (f32)
_POOL = None
CHUNK = 512                                                                 # rows per task


def pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(int(os.environ.get("EMU_THREADS", os.cpu_count() or 8)))
    return _POOL


def input_major(codes, L):
    """(R, C) codes -> (L, R, C / L): [c, r, s] = codes[r, s L + c] (contiguous per input slot c)."""
    R, C = codes.shape
    return np.ascontiguousarray(np.asarray(codes).reshape(R, C // L, L).transpose(2, 0, 1))


def seg_dot(t, q):
    """t: (L, R, S) codes (input_major), q: (S L,) f32 operands. Returns (R, S) f32:
    P[r, s] = (((0 + w0 q0) + w1 q1) + ...) over the segment's L inputs in order, f32 products and sums."""
    L, R, S = t.shape
    qv = np.asarray(q, F32).reshape(S, L).T.copy()                         # [c, s]
    out = np.empty((R, S), F32)

    def run(r0):
        r1 = min(R, r0 + CHUNK)
        acc = np.zeros((r1 - r0, S), F32)
        w = np.empty_like(acc)
        for c in range(L):
            np.take(LUT, t[c, r0:r1], out=w, mode="clip")
            np.multiply(w, qv[c], out=w)
            np.add(acc, w, out=acc)
        out[r0:r1] = acc

    list(pool().map(run, range(0, R, CHUNK)))
    return out


class CellTiles:
    """One block's cell tiles in input-major form with its block scales (gen/weights.block_tiles)."""

    def __init__(self, kind, arrays):
        self.kind = kind
        self.a = arrays

    @classmethod
    def from_tiles(cls, kind, tiles):
        a = dict(A_gate=input_major(tiles["A_gate"], 16), s_a=tiles["s_a"], B=input_major(tiles["B"], 32 if kind == "m" else 16),
                 s_b=tiles["s_b"])
        if kind == "m":
            a.update(A_up=input_major(tiles["A_up"], 16), s_up=tiles["s_up"])
        return cls(kind, a)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for k, v in self.a.items():
            np.save(folder / f"{k}.npy", np.ascontiguousarray(v))

    @classmethod
    def load(cls, kind, folder):
        names = ["A_gate", "s_a", "B", "s_b"] + (["A_up", "s_up"] if kind == "m" else [])
        return cls(kind, {k: np.asarray(np.load(Path(folder) / f"{k}.npy", mmap_mode="r")) for k in names})

    # ------------------------------------------------------------ the region's sums
    def a_sums(self, x, plan, which="gate"):
        """Row sums (32H,) of the normalized input x (ref.real_layer.a_sums, bit for bit)."""
        qx, sx = quantize_groups(x)
        qxf, sx_el = f16_operand(qx), np.repeat(sx, 128)
        t = self.a["A_gate" if which == "gate" else "A_up"]
        P = seg_dot(t, qxf)                                                 # (32H, W)
        s_in = sx_el.reshape(-1, 16)[:, 0]                                  # (W,)
        blocks = np.asarray(self.a["s_a"] if which == "gate" else self.a["s_up"])
        rows_per = P.shape[0] // blocks.shape[0]                            # 16 (half tiles) or 32
        factor = ((s_in[None, :] * blocks).astype(F32) * TWO16).astype(F32)
        P = (P * np.repeat(factor, rows_per, axis=0)).astype(F32)
        return line_sum(plan.colls["A.reduce"], {plan.cell_x(j): P[:, j] for j in range(P.shape[1])})

    def b_sums(self, qpf, sp_el, plan, per_row):
        """Column sums (16W,) of the row-end packets (ref.real_layer.b_sums, bit for bit)."""
        t = self.a["B"]
        assert t.shape[0] == per_row
        P = seg_dot(t, qpf)                                                 # (16W, H)
        s_in = np.asarray(sp_el, F32).reshape(-1, per_row)[:, 0]            # (H,)
        factor = ((s_in[None, :] * np.asarray(self.a["s_b"])).astype(F32) * TWO16).astype(F32)   # (W, H)
        P = (P * np.repeat(factor, 16, axis=0)).astype(F32)
        return line_sum(plan.colls["B.reduce"], {plan.cell_y(i): P[:, i] for i in range(P.shape[1])})
