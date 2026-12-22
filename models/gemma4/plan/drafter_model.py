"""Critical path of one draft step for the shapes the drafter's array could have. python3 models/gemma4/plan/drafter_model.py

The array: W cell columns (1,024 / W hidden values each) and H cell rows (8,192 / H channels each), a row of x PEs and a column of relay PEs in the middle. One array holds all four layers and the drafter's
keys and values; the drafter's head lies in the vocabulary PEs. Collectives and TASK, OP as in cost_model.py. Drafts never change the output, so sums are f16 (4 products per cycle).
UNPACK, SUM: cycles per 4-bit code and per product. Marked (est): operation counts, not measurements.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import CS3, best_segment          # noqa: E402

TASK, OP, UNPACK, SUM = 75, 30, .40, .25


def red(N, n): return CS3.centre(N, n, best_segment(N, n, CS3, centre=True))
def mc(N, n): return CS3.multicast(N // 2, n)
def mat(n_in, n_out): return TASK + 2 * OP + n_in * (n_out * (UNPACK + SUM) + 3) + n_out          # a 4-bit matrix part in a cell, steps included


def layer(W, H, full, slots):
    h, c = 1024 // W, 8192 // H                                    # hidden values per column, channels per row
    q = (8192 if full else 4096) // H                              # query values per row
    heads, group = (8, H // 2) if full else (2, H // 8)            # query heads of a KV head, rows of a KV head
    o = {}
    o["x to the cells"] = mc(H, h // 2)
    o["q products"] = mat(h, q)
    o["q sums"] = red(W, q)
    o["rotate, f16 (est)"] = TASK + 4 * OP + 3 * q
    o["q to the cells"] = mc(W, q // 2 + 1)
    s = slots // W                                                 # positions in a cell
    o["scores"] = TASK + 2 * OP + q * (s * SUM + 4)
    o["score sums over the head's rows"] = red(group, heads * s)
    o["softmax (est)"] = TASK + 250 + 8 * heads * s
    o["weights to the cells"] = mc(group, heads * s // 2 + 4)
    o["values"] = TASK + 2 * OP + heads * s * (q // heads * SUM + 4)
    o["value sums"] = red(W, q)
    o["divide (est)"] = TASK + 3 * OP + q
    o["o to the cells"] = mc(W, q // 2)
    o["o products"] = mat(q, h)
    o["o sums"] = red(H, h)
    o["norms: sums, round trip, x"] = 2 * TASK + 6 * OP + 3 * h + red(W, 3) + mc(W, 2)
    o["x to the cells, feed-forward"] = mc(H, h // 2)
    o["gate, up products"] = mat(h, 2 * c)
    o["gate, up sums"] = red(W, 2 * c)
    o["GELU (est)"] = TASK + 3 * OP + 6 * c
    o["channels to the cells"] = mc(W, c // 2)
    o["down products"] = mat(c, h)
    o["down sums"] = red(H, h)
    o["norms: sums, round trip, x "] = o["norms: sums, round trip, x"]
    return o


def outside(way, nt=256, rows=1025):
    """Everything between the last layer and the next step's x: way = (hops from the embedding's root to the array, from the array to the head's root)"""
    o = {}
    o["x to the head's root"] = way[1] * CS3.hop + 32 * CS3.word + TASK + 200
    o["to the vocabulary PEs"] = mc(rows, 33)
    o["products"] = mat(32, nt)
    o["sums along the row"] = red(88, nt)                          # (one arm of 44)
    o["largest of a row, of all rows (est)"] = 900 + 25 * 35 + rows / 2 * CS3.hop
    o["driver (est)"] = 200
    o["id to the vocabulary PEs"] = mc(rows, 2)
    o["embedding's sums"] = red(rows, 64)
    o["to the array"] = way[0] * CS3.hop + 32 * CS3.word + TASK
    o["projection of the embedding"] = mat(32, 16) + red(128, 16) + mc(64, 16)
    return o


def kb(W, H, slots): return (4 * 3 * 8192 * 1024 + 2 * (3 * 4096 + 8192) * 1024 + 2 * 1024 * 2816 + 1024 * 1024) / W / H * (.5 + 2 / 16) / 1024 + slots / W * 2 * 2 * (4096 / 2 + 1024) / H / 1024


if __name__ == "__main__":
    far = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    for name, W, H, way in (("bottom of the strip", 32, 128, (870, 390)), ("beside the last region's pool", 64, 128, (120, 390)), ("the same, 32 columns", 32, 128, (120, 390)), ("64 x 64", 64, 64, (120, 390))):
        w, f, o = layer(W, H, False, 1024), layer(W, H, True, far), outside(way)
        t = [sum(v.values()) for v in (w, f, o)]
        print(f"{name:32} {W} x {H}: window layer {t[0]:6.0f}, full layer {t[1]:6.0f}, outside {t[2]:6.0f}, step {3 * t[0] + t[1] + t[2]:7.0f} cycles; {kb(W, H, 1024):.1f} KB of weights, keys and values per cell")
        if W == 64 and H == 128:
            for d in (w, o):
                for k, v in d.items(): print(f"      {v:6.0f}  {k}")
