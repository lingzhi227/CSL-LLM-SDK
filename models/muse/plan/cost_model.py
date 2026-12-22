"""Critical-path and memory model of a group of P positions, for choosing the tiling of Muse.   python3 models/muse/plan/cost_model.py

Collectives: framework/gen/collectives.py CS3 (within ~5 % of the Qwen and GPT-OSS block profiles on CS-3). OP, TASK as in the earlier models.
Vector rates (wse3-lowlevel-study, measured on CS-3 where it says so): @fmachs 0.52 cycles per element, @fmach (f16 sums) 0.27, about 3 cycles per operation, shifts 0.25,
and / or / mov 0.2, i16 -> f16 0.125.
A cell decodes ahead: the tile of a block is expanded while the fabric works on the block before. The model checks that there is time for it, it does not add it.
"""
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import CS3, best_segment          # noqa: E402

CLOCK = 749e6
OP, TASK = 30, 75
D, FF, LAYERS, VOCAB = 6656, 19968, 52, 202048
HEADS, DH, KVG = 32, 128, 2
WAFER_W, WAFER_H = 755, 1170
FMT = {k: v for k, v in json.load(open(Path(__file__).with_name("gguf_formats.json"))).items()}
TARGET = FMT["Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf"]
def bits(layer, name): return {"Q4_K": 4, "Q5_K": 5, "Q6_K": 6}[TARGET[f"blk.{layer}.{name}.weight"][0]]


def red(N, n): return CS3.centre(N, n, best_segment(N, n, CS3, centre=True))
def mc(hops, words): return CS3.multicast(hops, int(words))


def scale_bytes(b, n_in, n_out):
    """steps (and mins) of a tile with n_in inputs: f16 step per 16 inputs (Q6), or step + min per 32 (Q4, Q5)"""
    blk = 16 if b == 6 else 32
    return n_out * max(1, math.ceil(n_in / blk)) * (2 if b == 6 else 4)


@dataclass
class T:
    H: int                       # cell rows: hidden D / H per row
    W: int                       # cell columns: channels FF / W per column
    R: int                       # regions
    pool: int                    # PEs of a region's pool
    f16: bool = True             # f16 sums inside a tile
    at_dims: int = 8             # dims of a head per active column (attention A outputs, B inputs)

    @property
    def a(s): return D / s.H
    @property
    def c(s): return FF / s.W
    def mac(s, n): return n * (0.27 if s.f16 else 0.52) + 3

    # ---- memory per cell
    def layer_bytes(s, l):
        a, c = s.a, s.c
        out = 0.0
        for n in ("ffn_gate", "ffn_up"):
            b = bits(l, n); out += a * c * b / 8 + scale_bytes(b, a, c)
        b = bits(l, "ffn_down"); out += c * a * b / 8 + scale_bytes(b, c, a)
        active = min(1.0, (2 * HEADS * DH + 2 * KVG * DH) / (2 * s.at_dims) / s.W)         # (average over the columns is what a balanced placement could reach)
        q = s.at_dims
        for n in ("attn_q", "attn_gate"):
            b = bits(l, n); out += a * q * b / 8 + scale_bytes(b, a, q)
        b = bits(l, "attn_output"); out += q * a * b / 8 + scale_bytes(b, q, a)
        return out, active

    # ---- one block
    def mlp(s, P):
        a, c, H, W = s.a, s.c, s.H, s.W
        o = {}
        o["stream: scale, f16"] = TASK + 4 * OP + a * P
        o["x to the cells"] = mc(W / 2, a * P / 2)
        o["cell: A products"] = TASK + P * (a * s.mac(2 * c) + 2 * c * 1.2 + 60)
        o["A reduce"] = red(H, int(2 * c * P))
        o["mid: r, SwiGLU"] = TASK + 12 * (OP + c * P * .8)
        o["B multicast"] = mc(H / 2, c * P / 2)
        o["cell: B products"] = TASK + P * (c * s.mac(a) + a * 1.2 + 60)
        o["B reduce"] = red(W, int(a * P))
        o["stream: sums for the norms"] = TASK + P * (3 * (12 + a * 1.1))
        o["norm reduce"] = red(H, 4 * P)
        o["router: factors (est)"] = TASK + 100 + 60 * P
        o["factors back"] = mc(H / 2, 2 * P)
        o["stream: residual"] = TASK + 2 * OP + a * P
        return o

    def attn(s, P, seen, full):
        a, H, W, q = s.a, s.H, s.W, s.at_dims
        out = 2 * q
        o = {}
        o["stream: scale, f16"] = TASK + 4 * OP + a * P
        o["x to the cells"] = mc(W / 2, a * P / 2)
        o["cell: A products"] = TASK + P * (a * s.mac(out) + out * 1.2 + 60)
        o["A reduce"] = red(H, int(out * P))
        o["mid to band: norm sums, r, rotate, f16 (est)"] = 130 + TASK + 12 * (OP + q * P * 1.0) + 150
        # the pool: a page = 8 cache PEs (16 dims each) and a softmax PE, one KV group
        pages = s.pool // 9 // KVG
        words = 16 * 16 * P / 2                                     # q of the 16 heads for one 16-dim slice
        depth = s.pool / WAFER_W
        o["queries into the pool"] = mc(depth + 40, words) + 100
        slots = math.ceil(seen / pages)
        score = 16 * (16 * P * .27 + 3); value = score
        per = score + value + 25 + 8 * P
        o["softmax of the first chunk (est)"] = 500 + 40 * P
        o["scan"] = slots * per
        o["sums over the page's row and the pages"] = red(int(depth) + 2, int(16 * 16 * P // 4)) + red(64, int(16 * 16 * P // 8))
        o["band: divide, f16, to the mid PE (est)"] = 2 * TASK + 4 * OP + q * P * 2 + mc(H / 2, q * P / 2)
        o["mid: gate sigma(ag) * o (est)"] = TASK + 10 * (OP + q * P * .8)
        o["B multicast"] = mc(H / 2, q * P / 2)
        o["cell: B products"] = TASK + P * (q * s.mac(a) + a * 1.2 + 60)
        o["B reduce"] = red(W, int(a * P))
        o["stream: sums for the norms"] = TASK + P * (3 * (12 + a * 1.1))
        o["norm reduce"] = red(H, 4 * P)
        o["router: factors (est)"] = TASK + 100 + 60 * P
        o["factors back"] = mc(H / 2, 2 * P)
        o["stream: residual"] = TASK + 2 * OP + a * P
        return o

    def group(s, P, t):
        """cycles of a group of P positions through the 52 layers at position t, and of one region"""
        m = sum(s.mlp(P).values())
        loc = sum(s.attn(P, min(t, 2048), False).values()); glo = sum(s.attn(P, t, True).values())
        hand = s.R * (700 + mc(650, s.a * P))
        tot = 52 * m + 39 * loc + 13 * glo + hand + 14000
        return tot, m, loc, glo

    def round(s, K, P, t, draft):
        """K + 1 positions in groups of P through R regions: draft, first group, the others behind it"""
        g = math.ceil((K + 1) / P); tot = s.group(P, t)[0]
        return draft + tot + (g - 1) * tot / s.R


CANDS = {
    "5 x 208x624 (a32 c32)": T(208, 624, 5, 17000),
    "5 x 208x624, f32 sums": T(208, 624, 5, 17000, f16=False),
    "10 x 208x312 (a32 c64)": T(208, 312, 10, 8500),
    "2.5 x 416x624 (a16 c32)": T(416, 624, 3, 28000),
    "5 x 416x312 (a16 c64)": T(416, 312, 5, 17000),
    "20 x 104x312 (a64 c64)": T(104, 312, 20, 4200),
}
if __name__ == "__main__":
    print("per cell: bytes of the heaviest 11 layers, average layer | cycles of a group of P = 1, 2, 4, 8 positions at 1K | verify 8 / 16 positions | at 131K (P 4)")
    for n, t in CANDS.items():
        lb = [t.layer_bytes(l)[0] for l in range(LAYERS)]
        area = t.R * (t.H + 2) * (t.W + 1)
        g = {P: t.group(P, 1024)[0] for P in (1, 2, 4, 8)}
        v8 = min((t.round(7, P, 1024, 0), P) for P in (1, 2, 3, 4, 8)); v16 = min((t.round(15, P, 1024, 0), P) for P in (2, 4, 6, 8, 16))
        long = t.group(4, 131072)
        print(f"{n:26} cells+ {area / 1e3:4.0f}k, {sum(lb) / t.R / 1024:5.1f} KB per cell | " + " ".join(f"{v / 1e6:.2f}M" for v in g.values()) +
              f" ({CLOCK / g[1]:.0f} tok/s plain) | {v8[0] / 1e6:.2f}M (P {v8[1]}) {v16[0] / 1e6:.2f}M (P {v16[1]}) | {long[0] / 1e6:.2f}M")
    t = CANDS["5 x 208x624 (a32 c32)"]
    for name, b in (("MLP, P 4", t.mlp(4)), ("window attention, P 4", t.attn(4, 2048, False)), ("global attention at 131K, P 4", t.attn(4, 131072, True))):
        print(f"\n{name}: {sum(b.values()):.0f}")
        for k, v in b.items(): print(f"  {v:6.0f}  {k}")
    print("\nlayer bytes per cell (5 x 208x624):", " ".join(f"{t.layer_bytes(l)[0]:.0f}" for l in range(LAYERS)))
