"""Critical-path model of one decoded token, for choosing the tiling and the pool. python3 models/deepseek_v2_lite/plan/cost_model.py

Where the numbers come from:
  * collectives: framework/gen/collectives.py CS3 (within ~5 % of the Qwen and GPT-OSS block profiles on CS-3);
  * OP 30, TASK 75, f32 products 0.54 cycles per element + 2 per column: the GPT-OSS model, which came out at 7,130 cycles per MoE
    block where it had said 7,0xx (gptoss20b docs/design.md section 8);
  * cache kernels: SCORE, VALUE, SOFT below, cycles per slot. They start as op counts and are replaced by probes/p1-scan numbers.
Everything is cycles at 749 MHz. It is a plan number until a region has run on CS-3.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import CS3, best_segment   # noqa: E402

CLOCK = 749e6
OP, TASK = 30, 75
HIDDEN, INTER, K = 2048, 1408, 8                           # 6 routed + 2 shared slices
LAYERS, HEADS, LAT, ROPE = 27, 16, 512, 64
WAFER_W, WAFER_H = 755, 1170


def reduce_c(N, n):
    return CS3.centre(N, n, best_segment(N, n, CS3, centre=True))


@dataclass
class Tiling:
    n: int                      # regions
    W: int                      # mid PEs (columns)
    H: int                      # stream PEs (rows)
    pool_w: int                 # columns and rows of one region's pool
    pool_h: int
    D: int = 16                 # latent dims per cache PE
    SOFT: int = 2               # softmax PEs per page
    score: float = 112.0        # cycles per slot and cache PE at D = 16, 16 heads, f16 accumulation
    value: float = 112.0
    chunk: float = 19.0         # per slot: chunk overhead spread over 16 slots
    share: int = 1              # pools a layer can use

    @property
    def a(self): return -(-HIDDEN // self.H)
    @property
    def m(self): return -(-INTER // self.W)
    @property
    def slices(self): return (LAT + ROPE) // self.D
    @property
    def page(self): return self.slices + self.SOFT
    @property
    def pages(self): return self.pool_w * self.share * (self.pool_h // self.page)

    def moe(self):
        a, m, W, H = self.a, self.m, self.W, self.H
        s = {}
        s["stream: scale, f16, router partial"] = TASK + 4 * OP + a * (64 * .54 + 1.4) + 45
        s["norm + router reduce to the root"] = reduce_c(H, 65)
        s["root: r, 64 logits, top-6 ids (est)"] = TASK + 750
        s["ids to stream PEs, to cells"] = CS3.multicast(H // 2, 2) + TASK + CS3.multicast(W // 2, 2)
        au = 6 * a * 2 * m                                  # the 2 shared slices are done while the ids are on their way
        s["cell: decode gate/up (6 slices)"] = 90 + 60 + .45 * au
        s["cell: products, exponents"] = 45 + a * (6 * 2 * m * .54 + 2) + 60
        s["gate/up column reduce"] = reduce_c(H, K * 2 * m)
        s["mid: r, SiLU, p (est)"] = TASK + 24 * (OP + m * K * .4)
        s["B multicast"] = CS3.multicast(H // 2, K * m // 2)
        s["cell: down products"] = TASK + 45 + K * m * (a * .54 + 3) + 40
        s["down row reduce"] = reduce_c(W, a)
        s["stream: residual"] = TASK + 3 * OP
        return s

    def attn(self, T):
        a, W, H, D = self.a, self.W, self.H, self.D
        out_a = -(-(HEADS * (LAT + ROPE) + LAT + ROPE) // W)
        in_b = -(-HEADS * LAT // W)
        out_a, in_b = -(-out_a // 8) * 8, -(-in_b // 8) * 8
        qn = HEADS * D                                       # values of a slice's query
        src = -(-qn // out_a) + 1                             # band PEs of a slice
        s = {}
        s["stream: scale, f16"] = TASK + 4 * OP
        s["A multicast"] = CS3.multicast(W // 2, (a + 1) // 2)
        s["cell: q~, c products"] = TASK + 45 + a * (out_a * .54 + 2)
        s["column reduce"] = reduce_c(H, out_a)
        s["mid, link down, band (r, RoPE)"] = 2 * TASK + 11 * (OP + out_a * .5) + CS3.multicast(H // 2, out_a + 2)
        s["gather chain"] = src * CS3.stage + qn / 2 * CS3.elem + 40
        s["spread: trunk, relay, row"] = CS3.multicast(self.pool_w * self.share - self.pool_w // (2 if self.share == 1 else 1) // 2, 0) + 100
        s["  words of the query"] = qn / 2 * 1.4
        slots = -(-T // self.pages)
        per = (self.score + self.value) * D / 16 + self.chunk
        rows = self.pool_h // self.page
        used = min(rows, -(-T // (6 * self.pool_w * self.share)))
        s["page row distance (both ways)"] = 2 * 2.33 * self.page * (used - .5) + (used - 1) * CS3.stage
        s["page: score reduce, weights"] = (self.page / 2) * CS3.stage + 16 * 1.125 + CS3.multicast(self.page // 2, 8)
        s["softmax of the first chunk (est)"] = 600
        s["scan"] = slots * per
        s["acc row reduce"] = reduce_c(self.pool_w * self.share, qn)
        s["to the band, normalise, link up"] = CS3.multicast(8, qn) - qn * 1.4 + 2 * TASK + 4 * OP + CS3.multicast(H // 2, in_b // 2)
        s["B multicast"] = CS3.multicast(H // 2, in_b // 2)
        s["cell: o products"] = TASK + 45 + in_b * (a * .54 + 3)
        s["row reduce"] = reduce_c(W, a)
        s["stream: residual"] = TASK + 3 * OP
        return s, slots

    def token(self, T):
        moe = sum(self.moe().values())
        at, slots = self.attn(T)
        at = sum(at.values())
        hand = 900 * self.n
        ends = 2000 + 5500
        return dict(total=LAYERS * (moe + at) + hand + ends, moe=moe, attn=at, slots=slots)

    def cell_bytes(self, layers, vocab=102400):
        """One region's cell with `layers` MoE layers, attention fused in f16, exponents 4 bits per A output and per B input."""
        a, m, W = self.a, self.m, self.W
        w16 = lambda n: 2 * -(-n // 2)
        A = w16(a * 2 * m) + w16(-(-2 * m // 2)); B = w16(a * m) + w16(-(-m // 2))
        out_a = -(-(-(-(HEADS * (LAT + ROPE) + LAT + ROPE) // W)) // 8) * 8
        in_b = -(-(-(-HEADS * LAT // W)) // 8) * 8
        return layers * (66 * (A + B) + 2 * a * (out_a + in_b)), 2 * a * -(-vocab // W)


CANDS = {
    "4 x 352x410 (a5 m4)": Tiling(4, 352, 410, 377, 173),
    "4 x 352x410 D32": Tiling(4, 352, 410, 377, 173, D=32),
    "4 x 352x410, pools shared by 2": Tiling(4, 352, 410, 377, 173, share=2),
    "3 x 704x256 (a8 m2)": Tiling(3, 704, 256, 755, 132),
    "6 x 352x256 (a8 m4)": Tiling(6, 352, 256, 377, 132),
    "2 x 704x410 (a5 m2)": Tiling(2, 704, 410, 755, 173),
}

if __name__ == "__main__":
    print("f32 accumulation: score = value = 176; f16: 112 (cycles per slot, D 16)")
    for name, c in CANDS.items():
        for f in (112, 176):
            c.score = c.value = f
            cells = c.n * c.W * c.H
            b, v = c.cell_bytes(LAYERS / c.n)
            t = {T: c.token(T) for T in (1024, 8192, 32768, 131072, 163840)}
            print(f"{name:32} {'f16' if f == 112 else 'f32'}  cells {cells / 1e3:.0f}k  weights/cell ~{b / 1024:.1f} KB + vocab {v / 1024:.1f}  pages {c.pages}  moe {t[1024]['moe']:.0f} attn(1K) {t[1024]['attn']:.0f} | tok/s " +
                  " / ".join(f"{CLOCK / v['total']:.0f}" for v in t.values()) + f" | slots {[v['slots'] for v in t.values()]}")
    c = CANDS["4 x 352x410 (a5 m4)"]; c.score = c.value = 112
    print("\nMoE block")
    for k, v in c.moe().items(): print(f"  {v:6.0f}  {k}")
    print("attention block at 1K")
    for k, v in c.attn(1024)[0].items(): print(f"  {v:6.0f}  {k}")
