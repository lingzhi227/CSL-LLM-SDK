"""Critical-path model of one decoded token, for choosing the tiling. python3 cost_model.py

What the numbers are:
  * collectives: framework/gen/collectives.py CS3 (fitted in the simulator, hop and stage from CS-3 probes; against the
    Qwen block profile on CS-3 it is within ~5 %: A reduce 906 measured / 868 modelled, B reduce 998 / 1,040);
  * MXFP4 cell kernels: probes/p1-mxfp4 (simulator, exact): select 91, decode 0.78 per weight, products 393, scale 133;
  * OP: fixed cost of a short DSD op, 25-40 measured -> 30 here; TASK: hand-over between stages, 50-100 -> 75;
  * stages marked (est) are op counts times OP, not measured. They are what the stage-0 probes have to replace.
Everything is cycles at 749 MHz. The total is a plan number until one region has run on CS-3.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import CS3, best_segment   # noqa: E402

CLOCK = 749e6
OP, TASK = 30, 75
HIDDEN, INTER, EXPERTS, K = 2880, 2880, 32, 4


def reduce_c(N, n):
    return CS3.centre(N, n, best_segment(N, n, CS3, centre=True))


def op(n, per):                     # one DSD op over n elements
    return OP + n * per


@dataclass
class Tiling:
    regions: int
    W: int                          # cell columns (inputs per head = 2880 / W)
    H: int                          # cell rows (intermediates per row end = 2880 / H)
    pool_w: int                     # KV columns beside the region
    ahead: bool = False             # decode all experts while the cell idles (8 KB)
    D: int = 16                     # head dims per cache PE

    @property
    def layers(self): return 24 // self.regions
    @property
    def a(self): return -(-HIDDEN // self.W)
    @property
    def m(self): return -(-INTER // self.H)

    # ---- one MoE block ----
    def moe(self):
        a, m, W, H = self.a, self.m, self.W, self.H
        s = {}
        s["head: scale, f16, router partial, sum of squares (est)"] = TASK + 4 * OP + a * (32 * .54 + 1.4) + 45
        s["norm + router allreduce to the centre"] = reduce_c(W, 33)
        s["root: r, 32 logits, top-4 (est)"] = TASK + 600
        s["record to heads, head to cells"] = CS3.multicast(W // 2, 2) + TASK + CS3.multicast(H // 2, 2)
        gu = K * a * 2 * m
        s["cell: decode gate/up"] = 0 if self.ahead else 91 + 25 * 3 + .64 * gu
        s["cell: gate/up products and scales"] = TASK + K * (45 + a * (2 * m * .54 + 1.6)) + K * 33
        s["gate/up row reduce"] = reduce_c(W, 2 * m * K)
        s["row end: r, bias, SwiGLU, p (est)"] = TASK + 26 * op(m * K, .5)
        s["B multicast"] = CS3.multicast(W // 2, 2 * m)
        s["cell: down products"] = TASK + K * (45 + m * (a * .54 + 1.6)) + 60
        s["down column reduce"] = reduce_c(H, a)
        s["head: residual (est)"] = TASK + 3 * OP
        return s

    # ---- one attention block; T cached positions, n_full = full layers sharing the pool ----
    def attn(self, T, sliding):
        a, W, H, D = self.a, self.W, self.H, self.D
        s = {}
        s["head: scale, f16"] = TASK + 4 * OP
        s["A multicast"] = CS3.multicast(H // 2, (a + 1) // 2)
        s["cell: q/k/v products"] = TASK + 45 + a * (16 * .54 + 1.6)
        s["row reduce"] = reduce_c(W, 16)
        s["row end: r, bias, RoPE (est)"] = TASK + 11 * op(16, .5)
        link = CS3.multicast(W // 2, 8)
        s["link to the pool"] = link
        C = 64 // D
        rows_g = H // 8                                              # rows of a KV group
        blocks = rows_g * (self.pool_w // (C + 1))                   # (C cache PEs + 1 softmax PE) blocks per group
        T = min(T, 128) if sliding else T
        use = max(1, min(blocks, T))                                 # breadth first
        # wide use costs wire: pick the number of block columns that minimises the step
        best = None
        for cols in range(1, self.pool_w // (C + 1) + 1):
            b = rows_g * cols
            slots = -(-T // b)
            span = cols * (C + 1)
            p = {}
            p["gather q/k/v of the group (est)"] = 10 * CS3.lead + 80 * CS3.elem + 40
            p["q to the cache PEs"] = CS3.multicast(rows_g // 2 + span, (8 * D + 2 * D) // 2)
            p["QK (position major)"] = TASK + D * (40 / D + slots * (8 * .54 + 1.6) + 2)
            p["row sum of scores"] = C * CS3.stage + 8 * slots * CS3.elem + 40
            p["softmax max round trip"] = reduce_c(rows_g, 8) + CS3.multicast(rows_g // 2, 8) + 2 * 2.33 * span / 2 + 2 * TASK
            p["exp, sum"] = TASK + 320 + 12.8 * 8 * slots
            p["p to the cache PEs"] = CS3.multicast(C, 4 * slots)
            p["PV (position major)"] = TASK + D * (40 / D + slots * (8 * .54 + 1.6) + 2)
            p["o reduce to the band"] = reduce_c(rows_g, 8 * D) + 2.33 * span + 60
            p["scatter to row ends"] = 8 * CS3.lead + 64 * CS3.elem + 40
            t = sum(p.values())
            if best is None or t < best[0]:
                best = (t, p, cols, slots)
        s.update(best[1])
        s["link back"] = link
        s["B multicast"] = CS3.multicast(W // 2, 8)
        s["cell: o products"] = TASK + 45 + 16 * (a * .54 + 1.6)
        s["column reduce"] = reduce_c(H, a)
        s["head: residual"] = TASK + 3 * OP
        return s, best[2], best[3]

    def token(self, T):
        moe = sum(self.moe().values())
        sl, _, _ = self.attn(T, True)
        fu, cols, slots = self.attn(T, False)
        sl, fu = sum(sl.values()), sum(fu.values())
        hand = 900 * self.regions                                    # region to region (Qwen: ~0.6-0.9k)
        ends = 3200 + 6500                                           # embedding lookup (measured), vocabulary head (est)
        return dict(total=24 * moe + 12 * sl + 12 * fu + hand + ends, moe=moe, sliding=sl, full=fu, pool_columns=cols,
                    slots=slots)

    def cell_bytes(self):
        a, m = self.a, self.m
        pad = lambda n: -(-n // 2) * 2                               # decode planes need even column counts
        moe = EXPERTS * (pad(a) * 2 * m / 2 + m + pad(m) * a / 2 + a)  # codes; 4-bit (gate/up) and 8-bit (down) exponents
        attn = a * 16 * 2 + 16 * a * 2
        return self.layers * (moe + attn)


if __name__ == "__main__":
    # pool_w is the pool's depth away from the region: columns beside a 270-wide region, rows above / below a
    # transposed 360 x 360 one (docs/design.md section 2; the collectives are symmetric, so the model is the same)
    cands = [Tiling(4, 360, 360, 160), Tiling(4, 360, 360, 160, ahead=True), Tiling(4, 270, 450, 106),
             Tiling(4, 270, 450, 106, ahead=True), Tiling(6, 270, 270, 106), Tiling(6, 270, 270, 106, ahead=True),
             Tiling(8, 180, 360, 60), Tiling(3, 360, 450, 100), Tiling(2, 450, 540, 150)]
    print("regions x layers   W x H  ahead  cells  weights/cell |  moe  slide full(1K) | tok/s at 1K / 8K / 32K / 131K")
    for c in cands:
        t = {T: c.token(T) for T in (1024, 8192, 32768, 131072)}
        print(f"{c.regions} x {c.layers}   {c.W}x{c.H}  {str(c.ahead):5}  {c.regions * c.W * c.H / 1e3:.0f}k  {c.cell_bytes() / 1024:5.1f} KB | "
              f"{t[1024]['moe']:.0f} {t[1024]['sliding']:.0f} {t[1024]['full']:.0f} | " +
              " / ".join(f"{CLOCK / v['total']:.0f}" for v in t.values()) +
              f"   pool columns {[v['pool_columns'] for v in t.values()]} slots {[v['slots'] for v in t.values()]}")
    c = cands[0]
    print("\nMoE block", c)
    for k, v in c.moe().items(): print(f"  {v:6.0f}  {k}")
    print("full-attention block at 1K")
    for k, v in c.attn(1024, False)[0].items(): print(f"  {v:6.0f}  {k}")
