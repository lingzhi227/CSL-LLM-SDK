"""Critical-path and memory model of one decoded token, for choosing the tiling. python3 models/gemma4/plan/cost_model.py

Collectives: framework/gen/collectives.py CS3 (fitted; the GPT-OSS model built on it said 1,873 tokens/s where the CS-3 measured 2,063). OP, TASK as there.
Vector rates: wse3-lowlevel-study (f16 x f16 + f32: 2 per cycle; shifts 4; f32 x f32 1; start of a vector operation about 3 cycles with preloaded registers).
Everything marked (est) is an operation count, not a measurement.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import CS3, best_segment          # noqa: E402

CLOCK = 749e6
OP, TASK = 30, 75
D, KE, NE, CH, DENSE = 2816, 8, 128, 704, 2112


def red(N, n): return CS3.centre(N, n, best_segment(N, n, CS3, centre=True))
def mc(N, n): return CS3.multicast(N // 2, n)
def axpy(cols, rows): return cols * (rows * .52 + 3)             # cols vector-times-scalar additions of `rows` elements


@dataclass
class T:
    H: int; W: int                  # cell rows, cell columns
    layers: int                     # per region
    pool: int                       # PEs of a full-attention layer's pool
    b_pair: int = 1                 # columns that share their channels in the B phase, each computing its part of the outputs

    @property
    def regions(s): return -(-30 // s.layers)
    @property
    def a(s): return D / s.H        # hidden per row
    @property
    def c(s): return CH / s.W       # channels per column and expert

    def bytes_expert(s):            # per cell: codes, and one 16-bit step per output and block of 32 inputs that the cell touches
        a, c, p = s.a, s.c, s.b_pair
        A = a * 2 * c / 2 + 2 * c * 2 * max(1, a / 32)
        B = a * c / 2 + a / p * 2 * max(1, c * p / 32)
        return A + B

    def cell_kb(s):
        attn = (D * 8192 + 4096 * D) / (s.H * s.W) * 5.4 / 8
        return s.layers * (s.bytes_expert() * (NE + DENSE / CH) + attn) / 1024

    def moe(s):
        a, c, H, W = s.a, s.c, s.H, s.W
        o = {}
        o["stream: 3 inputs, f16 (est)"] = TASK + 6 * OP + a * 4
        o["router: x to the centre columns, 8 logits each, down, gather"] = CS3.multicast(8, int(a / 2)) + 60 + axpy(a, 8) + red(H, 9) + 150
        o["top 8 of 128 and first ids (est)"] = 700
        o["ids to the cells"] = mc(H, 4) + TASK + mc(W, 4)
        ga = KE * 2 * c
        o["cell: decode the chosen A tiles"] = TASK + KE * 25 + .6 * a * ga
        o["cell: A products, steps"] = axpy(a, ga) + ga + 60
        o["A reduce"] = red(H, int(ga))
        o["mid: r, GELU, products, weights (est)"] = TASK + 400 + 14 * c * KE * .5 + (60 if s.b_pair > 1 else 0)
        o["B multicast"] = mc(H, int(c * KE * s.b_pair / 2))
        o["cell: B products"] = TASK + axpy(c * KE * s.b_pair, a / s.b_pair) + 60
        o["B reduce (dense and experts)"] = red(W, int(2 * a))
        o["post norms: sums, reduce, factors back"] = TASK + 8 * OP + a * 5 + red(H, 5) + 200 + mc(H, 3)
        o["stream: residual"] = TASK + 5 * OP + a * 3
        return o

    def attn(s, n, full):
        a, H, W = s.a, s.H, s.W
        d, g, hp = (512, 2, 8) if full else (256, 8, 2)
        gw = W // g                                                # columns of a KV group
        ds = 8 if full and gw < 64 * 16 / 8 and gw >= 64 else 16   # dims per slice (one column per slice)
        while d // ds > gw - 1: ds *= 2
        S = d // ds
        out = (hp + (1 if full else 2)) * ds
        o = {}
        o["stream: input"] = TASK + 4 * OP + a * 2
        o["x to the cells"] = mc(W, int(a / 2))
        o["cell: A products, steps (decoded ahead)"] = TASK + axpy(a, out) + out + 30
        o["A reduce"] = red(H, out)
        o["mid to band, scale, rotate, f16 (est)"] = 130 + 8 * OP + out * 4
        P = s.pool if full else 57 * W
        seen = n if full else min(n, 1024)
        pages = P // g // (S + 1)                                   # S cache PEs and one softmax PE in a row of the pool
        depth = pages / (gw // (S + 1))                             # page rows
        slots = max(1, -(-seen // pages))
        use = min(1, seen / pages)
        hops = depth * use
        o["q, k, v into the pool"] = CS3.multicast(int(hops), (hp + 2) * ds // 2)
        o["scores"] = TASK + slots * ds * hp * .62 + ds * hp * 1.5
        o["scores to the softmax PE"] = S / 2 * CS3.stage + hp * slots * 1.125 + 40
        o["exp, weights, sum"] = TASK + 350 + 8 * hp * slots
        o["weights to the cache PEs"] = CS3.multicast(S // 2, hp * slots // 2 + 4)
        o["values"] = TASK + slots * hp * (ds * .52 + 3)
        o["sum over the pages"] = (CS3.tree(int(hops) + 1, hp * ds, best_segment(int(hops) + 1, hp * ds, CS3)) if hops >= 1 else 100) + 40
        o["band: divide, f16, to mid (est)"] = TASK + 4 * OP + hp * ds + 100
        o["B multicast"] = mc(H, hp * ds // 2)
        o["cell: o products (decoded ahead)"] = TASK + axpy(hp * ds, a) + 40
        o["B reduce"] = red(W, int(a))
        o["post norm"] = TASK + 3 * OP + a * 2                      # its factor comes back with the router's round trip (moe)
        return o

    def token(s, n):
        m, w, f = (sum(x.values()) for x in (s.moe(), s.attn(n, False), s.attn(n, True)))
        hand = s.regions * (250 + CS3.multicast(s.W + 40, int(s.a)))
        return dict(total=30 * m + 25 * w + 5 * f + hand + 13000, moe=m, win=w, full=f, hand=hand)


if __name__ == "__main__":
    c = [T(352, 352, 6, 60000, 4), T(352, 176, 3, 52000, 2), T(176, 352, 3, 52000, 4), T(176, 176, 2, 51500, 2), T(176, 176, 2, 51500, 1), T(352, 88, 2, 51500, 1), T(88, 176, 1, 51500, 2), T(176, 88, 1, 51500, 1)]
    print("H x W  layers regions  cells  weights per cell | moe  window  full | tokens/s at 1K 8K 32K 131K 262K")
    for t in c:
        r = {n: t.token(n) for n in (1024, 8192, 32768, 131072, 262144)}
        print(f"{t.H}x{t.W} pair {t.b_pair}  {t.layers}  {t.regions:2}  {t.regions * t.H * t.W / 1e3:4.0f}k  {t.cell_kb():5.1f} KB | {r[1024]['moe']:.0f} {r[1024]['win']:.0f} {r[1024]['full']:.0f} | " +
              " ".join(f"{CLOCK / v['total']:.0f}" for v in r.values()))
    t = c[3]
    for name, b in (("MoE", t.moe()), ("window attention, full window", t.attn(5000, False)), ("full attention at 131K", t.attn(131072, True))):
        print(f"\n{name}: {sum(b.values()):.0f}")
        for k, v in b.items(): print(f"  {v:6.0f}  {k}")
