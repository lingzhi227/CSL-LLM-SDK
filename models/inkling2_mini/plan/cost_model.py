"""Critical path, memory and context of Inkling 2 Mini on one wafer, for choosing the tiling.  python3 -m models.inkling2_mini.plan.cost_model

Collectives: framework/gen/collectives.py CS3 (fitted; on GPT-OSS it predicted 1,873 tokens/s where the CS-3 measured 2,063, on Gemma 4 a window block of 7.1 k where 7.2 k was measured).
Vector rates (measured on a CS-3): f16 x f16 + f32 2 per cycle, f32 product 1, f32 sum 2, shifts 4; OP = start of an operation with descriptors made by the compiler,
TASK = one hand-over between a fabric event and the program. Everything else is an operation count (estimate), to be replaced by stage times of a region on the CS-3.

A region: H rows (hidden values, D / H per row) x W columns (channels, FF / W per column and expert), a stream column and a mid row through its middle.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import CS3, best_segment          # noqa: E402
from models.inkling2_mini.config import MINI as M                # noqa: E402

CLOCK = 749e6
OP, TASK = 30, 75
PES = 755 * 1170


def red(n, words): return CS3.centre(n, words, best_segment(n, words, CS3, centre=True))
def edge(n, words): return CS3.tree(n, words, best_segment(n, words, CS3)) if n > 1 else 0
def mc(n, words): return 45 + CS3.multicast(n // 2, words)                         # (+45: the fixed part measured on the CS-3)
def products(cols, rows): return cols * (rows * .52 + 4)                           # `cols` scalar x vector additions


@dataclass
class T:
    H: int = 144
    W: int = 288
    nv: int = 2                      # NVFP4 layers of a region
    fp: int = 1                      # MXFP8 layers of a region
    ring: int = 16                   # pool lines of the 1,024 newest positions
    pages: int = 4                   # pages of a KV head side by side on a line (8 cache PEs of 16 dims and a softmax PE each)
    b_share: int = 1                 # columns that share a scale of the down matrix: each then makes 1 / b_share of the row's outputs

    @property
    def a(s): return M.D / s.H

    @property
    def c(s): return M.FF / s.W

    # ---- memory of a cell, bytes ----
    def layer_bytes(s, nvfp4=True, looped=True):
        a, c = s.a, s.c
        if nvfp4: ex = a * 2 * c / 2 + 2 * c * max(1, a / 16) + a * c / 2 + a / s.b_share * max(1, c * s.b_share / 16)
        else: ex = a * 2 * c + 1 + a * c + 1
        q = M.QH * M.HD
        att = (M.D * (2 * q + 2 * M.KVH * M.HD + M.QH * M.DR + M.QH + M.D * 0) + q * M.D) * 2 / (s.H * s.W)
        gate = 4 * M.RANK * (2 * M.D + 2 * M.D) * 2 / (s.H * s.W) if looped else 0
        return ex * M.EXPERTS + att + gate + M.EXPERTS * M.D * 2 / (s.H * s.W)

    def regions(s): return -(-20 // s.nv) + -(-4 // s.fp)
    def cell_kb(s): return s.nv * s.layer_bytes() / 1024, s.fp * s.layer_bytes(False, False) / 1024

    # ---- critical path of the stages ----
    def mix(s, words=16):
        """round trip to the router PE: products with the states, reduce, softmax and norm, coefficients back, the mixed input"""
        return {"mix: dots": TASK + 2 * OP + 7 * s.a + 60, "mix: reduce": red(s.H, words), "mix: softmax, norms": TASK + 330, "mix: coefficients": mc(s.H, 12), "mix: input": TASK + 3 * OP + 6 * s.a}

    def gate(s, n):
        """n message gates: the down products ran beside the round trip of the mixing; z = their combination, its products, tanh, the gated input"""
        late = max(0, mc(s.W, 48) + TASK + 60 + red(s.H, 6) - (red(s.H, 24) + TASK + 330 + mc(s.W, 12) + 40))
        return {"gate: down sums after the mixing": late, "gate: z": TASK + 2 * OP, "gate: z to the cells": mc(s.H, 1), "gate: products": TASK + 2 * 20, "gate: reduce": red(s.W, 2 * n * int(s.a)),
                "gate: tanh, input": TASK + 2 * n * s.a * 5 + 4 * OP}

    def pool(s, main=None, n=0):
        """band PE in to band PE out. main: pool lines of the older positions of a full-attention layer, n of them in use"""
        slots = -(-(M.EXT + 64) // (s.ring * s.pages))
        o = {"band: convolution, gather, f16": TASK + 4 * OP + 30, "band: packet": 45 + CS3.multicast(s.ring, 44)}
        sc = lambda j: 54 * (j * .52 + 6)
        o["scores"] = TASK + sc(slots)
        o["scores: chain"] = 4 * CS3.stage + 2 * 6 * slots * 1.125 + 40
        o["softmax"] = TASK + 220 + 3 * slots * 5
        o["weights"] = 45 + CS3.multicast(16, 3 * slots // 2 + 2)
        o["values"] = TASK + 3 * slots * (16 * .52 + 5)
        o["sum over the lines"] = edge(s.ring, 48)
        o["sum over the pages, 1 / l, gate, f16"] = TASK + 120 + 6 * OP
        if main:
            j = -(-n // (main * s.pages))                                                      # slots of a page in use
            far = min(main, -(-n // s.pages))                                                  # lines in use
            step = 48 * (j * .52 + 6) * 1.35 + max(48 * (j * .52 + 6) * 0, 3 * j * 13.3) + 4 * CS3.stage + 300 + 3 * min(j, 32) * 5 + CS3.multicast(s.ring + far, 44) + edge(far, 48) + 2.33 * s.ring
            o["older positions, beyond the ring"] = max(0, step - sum(v for k, v in o.items() if k in ("scores", "scores: chain", "softmax", "weights", "values", "sum over the lines", "band: packet")))
        return o

    def attn(s, gated=False, main=None, n=0):
        o = s.mix(24 if main else 16)
        if gated: o |= s.gate(3)
        out = (2 * M.QH * M.HD + 2 * M.KVH * M.HD) / s.W
        o |= {"x to the cells": mc(s.W, 24), "cell: q, k, v, gate": TASK + products(s.a, out * .75) + 2 * products(s.a, out / 8), "column reduce": red(s.H, int(out)),
              "mid to band": 45 + CS3.multicast(s.H // 2, int(out) + 5)}
        o |= s.pool(main, n)
        o |= {"band to mid, column": 45 + CS3.multicast(s.H // 2, 6) + mc(s.H, 6), "cell: o": TASK + products(M.QH * M.HD / s.W, s.a), "row reduce": red(s.W, int(s.a)), "stream: convolution, sum": TASK + 3 * OP + 4 * s.a}
        return o

    def moe(s, gated=False, nvfp4=True, fold=True):
        a, c, K = s.a, s.c, M.TOPK
        o = s.mix()
        router = {"router: x, products": mc(32, int(a / 2)) + TASK + products(a, 4), "router: reduce": red(s.H, 4)}
        if gated: o |= s.gate(1) | router
        elif fold:                                                                           # router products of every state beside the mixing round trip
            late = mc(32, 24) + TASK + 6 * products(a, 4) + red(s.H, 24) - (red(s.H, 16) + TASK + 330 + mc(32, 12) + 2 * OP)
            o["router: products after the mixing"] = max(0, late) + 2 * OP
        else: o |= router
        o |= {"router: scores to the middle": TASK + 5 * OP + 16 * 2.33 + 64 * 1.125, "router: top 8": 500, "ids to the cells": mc(s.H, 2) + TASK + mc(s.W, 2)}
        ga = K * 2 * c
        dec = .78 if nvfp4 else 1.05
        o |= {"cell: choose and expand": TASK + K * 22 + dec * a * ga, "cell: A products": products(a, ga) + ga + OP, "A reduce": red(s.H, int(ga)),
              "mid: activations": TASK + 8 * OP + K * c * 14, "B packet": mc(s.H, int(K * c / 2)), "cell: B products": TASK + products(K * c, a), "B reduce": red(s.W, int(a)),
              "stream: convolution, sum": TASK + 3 * OP + 4 * a}
        return o

    def hand(s): return 60 + CS3.multicast(s.W + 20, 97)

    def token(s, n, lines, fold=True):
        """cycles of one position with n positions behind it; lines: pool lines of the older positions of layers 5, 11, 17, 23"""
        t = lambda d: sum(d.values())
        total = 0
        for l, p in M.APPS:
            g = p > 0
            if l in M.GLOBAL: total += t(s.attn(g, lines[M.GLOBAL.index(l)], max(1, n - M.EXT)) if n > M.EXT else s.attn(g))
            else: total += t(s.attn(g))
            total += t(s.moe(g, l < 20, fold))
        hops = -(-6 // s.nv) + 3 * -(-12 // s.nv) + -(-2 // s.nv) + -(-4 // s.fp)
        return total + hops * s.hand() + 9000                                                # embedding, last mixing, head, choice of the token


def main():
    print("H x W, layers NVFP4 / MXFP8 | regions, PEs of cells | weights per cell KB | attention, gated | experts, gated | tokens/s at 1K (no folded router) | ring of looped regions")
    for t in (T(), T(b_share=4), T(144, 144, 1, 1), T(144, 384, 3, 1), T(144, 576, 4, 2), T(288, 288, 4, 2), T(72, 288, 1, 1), T(288, 144, 2, 1)):
        a, b = t.cell_kb()
        s = lambda d: sum(d.values())
        ln = (48, 143, 143, 48)
        print(f"{t.H}x{t.W} {t.nv}/{t.fp} share {t.b_share} | {t.regions():2} {t.regions() * (t.H + 1) * (t.W + 1) / 1e3:4.0f}k | {a:4.1f} {b:4.1f} | {s(t.attn()):5.0f} {s(t.attn(True)):5.0f} | "
              f"{s(t.moe()):5.0f} {s(t.moe(True)):5.0f} | {CLOCK / t.token(1000, ln):4.0f} ({CLOCK / t.token(1000, ln, False):4.0f}) | {-(-12 // t.nv)}")
    t = T()
    for name, d in (("window attention", t.attn()), ("window attention, gated pass", t.attn(True)), ("experts", t.moe()), ("experts, gated pass", t.moe(True))):
        print(f"\n{name}: {sum(d.values()):.0f}")
        print("   " + ", ".join(f"{k} {v:.0f}" for k, v in d.items()))
    print("\nArea and context (143 lines for the layers with 3 caches, 48 for those with 1, scaled)")
    cells = t.regions() * (t.H + 1) * (t.W + 1)
    ring = t.regions() * (1 + t.ring) * (t.W + 1)
    for vocab, draft in ((60000, 0), (60000, 32000)):
        free = PES - cells - ring - vocab - draft - 14 * 755
        lines = free / (t.W + 1)
        for bytes_, name in ((2, "16-bit"), (1, " 8-bit")):
            per = 8 * 32 / 36 * 33 * 1024 * 36 * lines * (1 / (8 * 8 * 2 * M.HD * bytes_ * 1))          # groups x cache share x room x columns x lines / bytes of a position
            print(f"  vocabulary {vocab // 1000}k, draft model {draft // 1000}k PEs: {lines:.0f} lines of 289 for the older positions; {name} cache: {per / 1e3:.0f}K positions")
    ln = (48, 143, 143, 48)
    print("\ntokens/s, one position at a time, at 1K 8K 32K 64K 130K 196K:", " ".join(f"{CLOCK / t.token(n, ln):.0f}" for n in (1000, 8000, 32000, 64000, 130000, 196000)))
    tr = sum(t.moe(True).values()) * 2 + sum(t.attn(True).values()) * 2 + t.hand()
    one = t.token(1000, ln)
    print(f"one visit of a looped region {tr:.0f} cycles; a round of n positions takes {one:.0f} + (n - 1) x {tr:.0f} up to n = 6")
    for n in (1, 2, 4, 6): print(f"  n = {n}: {one + (n - 1) * tr:.0f} cycles; tokens/s if 1 / 2 / 3 are kept: " + " ".join(f"{k * CLOCK / (one + (n - 1) * tr):.0f}" for k in (1, 2, 3) if k <= n))


if __name__ == "__main__": main()
