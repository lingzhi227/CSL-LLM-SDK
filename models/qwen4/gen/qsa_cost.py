"""Sparse-attention pool of one layer: cycles of a step and capacity, model (docs/qsa.md).   python3
models/qwen4/gen/qsa_cost.py
Collectives: the framework's cost model fitted on the CS-3; kernels: one-PE simulations (tests/micro), f16 versions
  measured, the FP8 decoding added from the rates of wse3-lowlevel-study."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import CS3, best_segment          # noqa: E402

N, W, BUD, TASK = 128, 129, 512, 75


def red(L, n): return CS3.centre(L, n, best_segment(L, n, CS3, centre=True)) + TASK
def chain(k, n): return k * CS3.stage + n * CS3.elem + CS3.fixed_chain + TASK
def mc(d, n): return d * CS3.hop + n * CS3.word + CS3.fixed_mcast + TASK
def op(n, rate): return n / rate + 3


class Shape:
    """D dims of K and V per slice, W pages (columns of the pool); 8 index slices of 16 dims make an index group"""
    def __init__(s, D, W, fp8=True, spread=True):
        s.D, s.W, s.fp8, s.spread = D, W, fp8, spread
        s.HR = 256 // D
        s.groups = 2 * s.HR // 8
        s.rows = 2 * s.HR + 2
        # bytes of a slot (4 positions) per slice: K, V, a power of two per 32 values; index keys
        s.slot = (8 * D + D / 4 + 16 / s.groups * 1 + 1 / s.groups) if fp8 else (16 * D + 32 / s.groups)
        s.pes = s.W * s.rows + 2 * 129

    def fixed(s):
        """bytes of a slice that are not slots: linked program of the f16 version without the tests' code (text 9.2 KB,
        of it SDK 4.2 KB; task table and constants 1.6 KB; its roots 3.6 KB more), what FP8 and the spread ranking
        add, buffers with those overlaid that never live together"""
        code = 9744 - 600 + 1588 + (700 if s.fp8 else 0) + (1500 if s.spread else 3600)
        buf = 168 + 20 * s.D + 128 + 16 * s.D + 4 * max(8 * s.D,
            64) + 264 + 64 * s.D // 2 + 1024 + 544 + 168 + 200 + 500
        return code + buf

    # (what the linker really gives: 216 slots of the f16 version link at N = 32, 224 do not)
    def slots(s): return int((48000 - s.fixed()) // s.slot)
    def positions(s): return s.slots() * s.W * 4


def chunk(s):
    """kernels for 4 blocks: K scores, V sums"""
    D = s.D
    dec = (4 * op(4 * D, 8) + 3 * op(8 * D, 4) + op(16 * D, 5) + 4 * op(4 * D, 4) + 40) if s.fp8 else 4 * (op(4 * D, 6)
        + 10)
    k = dec + D * (8 * (16 / 4 + 3.2) + 15) + 100                      # measured at D = 8, f16: 681
    v = dec + 8 * (17 + 16 * (D / 4 + 1.5)) + 30 + op(8 * D, 2) * 2 + op(8 * D, 4) + 30  # measured at D = 8, f16: 885
    return k + 60, v + 60                                              # control


def step(s, n, fullest):
    full = n // 4
    sel = full > BUD
    o = {}
    per = full / s.W
    blocks = fullest if sel else -(-full // s.W) + 1
    K, V = chunk(s)
    S = 826 + 40
    H = s.HR
    o["link from the mid PE (index words first)"] = mc(N // 2, 12)
    o["band: weights, rotation, f16; gathered over 16 columns, to the taps"] = 250 + 40 + 7 * 25 + TASK + mc(12, 42)
    o["trunk, tap, along the row"] = mc(s.rows, 42) + mc(N // 2, 42)
    if sel:
        ne = -(-per // s.groups)
        nd = -(-ne // 8)
        o["index sums: 64 products over the group's slots"] = 64 * (ne / 4 + 2) + 4 * (17
            + op(ne, 1)) + (8 * (3 * op(ne, 4) + op(2 * ne, 5)) + 100 if s.fp8 else 0)
        if s.spread:
            o["sums over the 8 slices of a group, every slice gets 8 slots"] = chain(7, 32 * nd) + TASK
            o["scores of 8 slots, histogram"] = 60 + 8 * 8.5 + 100 + 8 * 13.4
            o["histogram: over the half's slices, the halves, the pages"] = chain(H, 64) + chain(1, 64) + red(s.W, 64)
            o["threshold, back to the slices"] = 250 + mc(s.W // 2, 3) + mc(H, 3)
            o["chosen slots as bits along the chain, exchanged, list to the slices"] = 150 + chain(H, 8) + mc(1,
                8) + 350 + mc(H, 21)
        else:
            o["sums over the 8 slices of a group, to its root"] = chain(7, 4 * ne)
            o["root: scores and histogram"] = 168 + 8.5 * ne + 180 + 13.4 * ne
            o["histogram: over the roots, the halves, the pages"] = chain(s.groups // 2, 64) + chain(1, 64) + red(s.W,
                64)
            o["threshold, back to the roots"] = 250 + mc(s.W // 2, 3) + mc(H, 3)
            o["roots choose, list along the roots, exchanged, to the slices"] = 35 + 15.5 * ne + 110 * s.groups // 2 + 265 + mc(H,
                21) + 60
    c = -(-blocks // 4)
    ch = chain(H, 128)
    w = mc(H, 68)
    o[f"attention, {blocks} blocks on the fullest page: {c} chunks (K {K:.0f}, V {V:.0f}, softmax {S})"] = max(c * (K
        + V) + 150, K + ch + S + w + V + (c - 1) * max(S, K, V))
    o["sum over the pages"] = red(s.W, 8 * s.D)
    o["up the trunk, divided, f16, link to the mid PE"] = mc(s.rows, 8 * s.D) + 150 + mc(N // 2, 16)
    return o


if __name__ == "__main__":
    L = (("now built (f16, 129 pages)", Shape(8, 129, False, False), (9, 12)),
        ("D 16, 129 pages, FP8, ranking spread over the slices", Shape(16, 129), (9, 12)),
        ("D 8, 64 pages, FP8, ranking spread", Shape(8, 64), (14, 17)), ("D 16, 114 pages", Shape(16, 114), (9, 12)))
    for name, s, (a, b) in L:
        print(f"{name}: slice of {s.D} dims, {s.rows} rows x {s.W} pages + 2 band rows x 129 = {s.pes} PEs; {s.fixed()} bytes fixed, {s.slot:.2f} per slot, {s.slots()} slots, {s.positions():,} positions;  PEs for 131,072: {s.pes * 131072 / s.positions():.0f}")
        print("   positions: "
            + "  ".join(f"{n // 1024} K {sum(step(s, n, a).values()):.0f} ({sum(step(s, n, b).values()):.0f})"
            for n in (1024, 2048, 8192, 16384, 32768, 65536, 131072)))
    s = L[1][1]
    for n in (16384, 131072):
        print(f"\nD 16, 129 pages, FP8, at {n} positions: {sum(step(s, n, 9).values()):.0f} cycles")
        for k, v in step(s, n, 9).items(): print(f"  {v:6.0f}  {k}")
