"""Critical path and memory of one decoded token, for choosing the tiling. python3 models/qwen4/plan/cost_model.py

Collectives: framework/gen/collectives.py CS3 (fitted; the model built on it was 10 % above what GPT-OSS measured on
the CS-3). Vector rates: wse3-lowlevel-study (f16 x f16 + f32: 2 per cycle; f16 elementwise: 4; f32 x f32: 1 to 2;
start of a vector operation about 3 cycles). Everything marked (est) is an operation count, not a measurement.

A region is H x W weight cells with a stream column and a mid row through its centre and holds `L` layers. Stream PE
of row i: 2048 / H hidden values of each of the 4 residual streams.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import CS3, best_segment          # noqa: E402

CLOCK = 749e6
TASK, OP = 75, 30                    # a task switch with its bookkeeping, a scalar f32 operation group
D, S, R = 2048, 4, 256               # hidden, streams, rank of the residual gate
NE, CH, TOPK = 256, 512, 8


def red(N, n): return CS3.centre(N, max(1, n), best_segment(N, max(1, n), CS3, centre=True))
def mc(N, n): return CS3.multicast(N // 2, max(1, n))
def axpy(inputs, outputs): return inputs * (outputs * .52 + 3)   # f32 += f16 x scalar, one vector per input


@dataclass
class T:
    H: int
    W: int
    L: int
    ebits: float = 5.0               # expert codes
    obits: float = 8.0               # GDN, attention and gate matrices
    versions: int = 8                # GDN states kept for going back

    @property
    def a(s): return D / s.H         # hidden values per row and stream
    @property
    def c(s): return CH / s.W        # channels per column and expert
    @property
    def regions(s): return -(-40 // s.L)

    def cell(s):                     # bytes per cell
        n = s.H * s.W
        scale = 2 * 3 * (NE + 1) * 2048 * 512 / 64 / n                  # one 16-bit scale per 64 weights of a tile
        ex = (NE + 1) * 3 * 2048 * 512 / n * s.ebits / 8 + scale
        gdn = (8192 + 4096 + 64 + 4096) * 2048 / n * s.obits / 8
        mix = 2 * 2 * 8192 * R / n * s.obits / 8
        state = 32 * 128 * 128 / n * 4 * s.versions
        return dict(experts=s.L * ex, gdn=s.L * gdn, mix=s.L * mix, state=s.L * state * .75)

    def mix(s):
        a, H, W = s.a, s.H, s.W
        k = max(1, R / W)
        n = int(S * a)
        o = {}
        o["stream: h (1 + g), f16 (est)"] = TASK + n * 2.3 + 2 * OP
        o["4 streams along the row"] = mc(W, n / 2)
        o["cell: down products, one sum per stream (est)"] = TASK + n * k * .5 + 60
        o["sums of 4 streams down the column"] = red(H, int(S * k))
        o["mid: factors r, silu (est)"] = TASK + 80 + 20 * k
        o["gate along the column"] = mc(H, k / 2)
        o["cell: up products"] = TASK + axpy(k, n)
        o["up sums along the row"] = red(W, n)
        o["stream: sigmoid, mix of 4 streams (est)"] = TASK + n * 5 + 60
        return o

    def gdn(s):
        # value dims, q and k dims per column
        a, H, W = s.a, s.H, s.W
        v = 4096 / W
        q = 4096 / W
        out = int(2 * v + q + 64 / W)
        o = {}
        o["x along the row"] = mc(W, a / 2)
        o["cell: q k v z products"] = TASK + axpy(a, out)
        o["sums down the column"] = red(H, out)
        o["mid: short convolution, silu (est)"] = TASK + (q + v) * 12 + 2 * OP
        o["q, k to the rows (diagonal)"] = CS3.multicast(H // 2, q / 2) + CS3.multicast(W // 2, q / 2)
        o["cell: state x k, state x q"] = TASK + 2 * 4096 / H * max(3, v / 32 * 1.5 + 3)
        o["state sums down the column"] = red(H, int(2 * v))
        o["mid: delta, o, squares (est)"] = TASK + v * 10
        o["norm of a head over the mid row"] = red(W, 32) + mc(W, 32)
        o["mid: norm, gate (est)"] = TASK + v * 8
        o["o along the column"] = mc(H, v / 2)
        o["cell: out products"] = TASK + axpy(v, a)
        o["sums along the row"] = red(W, int(a))
        o["stream: 4 injections (est)"] = TASK + S * a * 2
        return o

    def moe(s):
        a, c, H, W = s.a, s.c, s.H, s.W
        ga = (TOPK + 1) * 2 * c
        RT = 16
        o = {}
        o["x to the router columns"] = CS3.multicast(RT // 2, int(a / 2)) + TASK + axpy(a, NE / RT)
        o["256 logits down, to the router PE, top 8 (est)"] = red(H, NE // RT) + CS3.multicast(RT // 2, NE // 2) + 500
        o["ids to the cells"] = mc(H, 4) + TASK + mc(W, 4)
        w = a * ga
        o["cell: decode the chosen gate, up tiles (est)"] = TASK + (TOPK + 1) * 25 + .7 * w
        o["cell: products"] = axpy(a, ga)
        o["sums down the column"] = red(H, int(ga))
        o["mid: silu, products, weights (est)"] = TASK + 100 + 14 * c * (TOPK + 1)
        o["activations along the column"] = mc(H, c * (TOPK + 1) / 2)
        o["cell: down products (decoded while the sums travel)"] = TASK + axpy(c * (TOPK + 1), a)
        o["sums along the row"] = red(W, int(a))
        o["stream: 4 injections (est)"] = TASK + S * a * 2
        return o

    def qsa(s, n, pool=6000):
        a, H, W = s.a, s.H, s.W
        blocks = n / 4
        sel = min(n, 2051)
        o = {}
        o["x along the row, products, sums (q, gate, k, v, index)"] = mc(W, a / 2) + TASK + axpy(a, 9856 / W) + red(H,
            int(9856 / W))
        o["mid to the pool, norms, rotation (est)"] = 900
        o["index scores: 4 queries x 128 dims x blocks (est)"] = TASK + 300 + blocks * 512 / pool * .6
        o["threshold of the best 512 blocks: 3 rounds of counting (est)"] = (3 * (red(100, 64) + mc(100, 64)
            + 150)) if blocks > 512 else 0
        o["scores, weights, values of the selected positions (est)"] = 4 * TASK + 600 + sel * 16 * 512 / pool * .6 * 1.5
        o["sums over the pool, to the mid row (est)"] = 1000
        o["out products, sums along the row, injection"] = mc(H, 4096 / W / 2) + TASK + axpy(4096 / W, a) + red(W,
            int(a)) + TASK + S * a * 2
        return o

    def token(s, n, pool=6000):
        m, g, e, q = (sum(x.values()) for x in (s.mix(), s.gdn(), s.moe(), s.qsa(n, pool)))
        hand = s.regions * (250 + CS3.multicast(int(s.W), int(S * s.a)))
        return dict(total=80 * m + 30 * g + 40 * e + 10 * q + hand + 13000, mix=m, gdn=g, moe=e, qsa=q, hand=hand,
            stage=s.L * (2 * m + max(g, q) + e))


if __name__ == "__main__":
    c = [T(128, 128, 1), T(128, 256, 1), T(128, 256, 2), T(256, 128, 2), T(256, 256, 4), T(64, 256, 1), T(64, 128, 1)]
    print("H x W  layers regions cells | cell KB (experts 5 b, others 8 b, 8 states) | mix gdn moe qsa@32K | stage | plain tokens/s at 1K 32K 128K 256K")
    for t in c:
        b = t.cell()
        r = {n: t.token(n) for n in (1024, 32768, 131072, 262144)}
        x = r[32768]
        print(f"{t.H}x{t.W}  {t.L}  {t.regions}  {t.regions * t.H * t.W / 1e3:.0f}k | {sum(b.values()) / 1024:5.1f} ("
            + " ".join(f"{k} {v / 1024:.1f}" for k, v in b.items())
            + f") | {x['mix']:.0f} {x['gdn']:.0f} {x['moe']:.0f} {x['qsa']:.0f} | {x['stage']:.0f} | "
            + " ".join(f"{CLOCK / v['total']:.0f}" for v in r.values()))
    t = c[0]
    for name, b in (("residual gate (twice per layer)", t.mix()), ("Gated DeltaNet", t.gdn()),
            ("mixture of experts", t.moe()), ("sparse attention at 128K", t.qsa(131072))):
        print(f"\n{name}: {sum(b.values()):.0f}")
        for k, v in b.items(): print(f"  {v:6.0f}  {k}")
