"""Fill order of the KV pool: which pages take the next positions of the global layers, and the ring of the window layers, by the cost of a step (csl/fill.csl, gen/pool.py).

    python3 models/muse/plan/fill_plan.py [--rows 2] [--json FILE]          (models/muse/plan/fill.json: the file that host/engine.py gives to host/pool.py)
    python3 models/muse/plan/fill_plan.py --times models/muse/plan/fill.json                      cycles of a step, and of all 52 attention layers of a token, with the fill order of a file (`page`, COLUMN)

Cost of a step beyond its fixed part, for r page rows in use, the w nearest pages of every row (both groups: a step takes as long as the slower one) and n slots on the fullest page:
    SLOT n + CHUNK (chunks) + ROW (r - 1) + HOP far(w),    far(w): columns from the farthest slice's tap to the farthest page and from there to the slice's root
The plan grows: every segment adds slots everywhere, the next columns on both sides, or a page row, whichever leads to the cheapest shape for the positions to come. Several step sizes are tried.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen.pool import NSEG, PROD, PoolPlan                  # noqa: E402
from models.muse.gen.shape import BACK, REGIONS, WINDOW, Pool, is_global             # noqa: E402
from models.muse.ref.pool_engine import Fill, chunk_len                # noqa: E402

PG = 377
# cycles; where they come from: docs/design.md section 7
SLOT, CHUNK, ROW, HOP = 250.0, 0.0, 110.0, 2.6


# The straight line above made the order in plan/fill.json. What a step really takes, NH 16, no time stamps, from the sums of q, k, v in the band to o: the slowest page's  page(n) + COLUMN far(its rank)  + ROW (r - 1).
# page(n): simulator, 1 to 174 slots. COLUMN: the CS-3, wafer-hw-003 with the window ring in two shapes (the differences of the two at four lengths of 305 to 2,475 fit within 100 cycles per token).
# An order planned with these numbers is at most 2 K cycles per token (0.2 %) faster at some lengths and as much slower at others: the one that is there stays. The same for the ring on 352 pages (2 K faster above
# 2,200 positions, up to 13 K slower below 1,000).
COLUMN, EIGHT = 1.83, 295                                # EIGHT: 8 slices instead of the 2 of the measurement (simulator, NH 16, 280 columns, 1 and 4 slots on every page)


def page(n):
    """One chunk (n <= 6): scores, softmax and sums one after the other, 330 cycles per slot. More chunks: the cache PE is busy all the time, 216 per slot (two products of 108) and 1,165 per chunk (widening, the
    reduce of the scores, weights coming in). Within 4 % of what the simulator measured at 1, 3, 4, 11, 29, 43, 115 and 173 slots"""
    return EIGHT - 43 * COLUMN + (2480 + 330 * n if n <= 6 else 1311 + 216 * n + 1165 * -(-n // chunk_len(n)))


class Cost:
    def __init__(self, rows):
        self.rows, self.plan = rows, PoolPlan(PROD, rows, PG, "CS3", None, 755)
        self.far = [0] + [max(self.plan.far[g][w] for g in (0, 1)) for w in range(PG)]          # [w]

    def __call__(self, r, w, n): return SLOT * n + ROW * (r - 1) + HOP * self.far[w]

    def best(self, T, r_max=None):
        """The cheapest rectangle for T positions, any shape: (cost, r, w, n)"""
        out = []
        for r in range(1, (r_max or self.rows) + 1):
            for w in range(8, PG + 1):
                n = -(-T // (r * w))
                out.append((self(r, w, n), r, w, n))
        return min(out)

    def ring(self, win=WINDOW, spare=BACK, slots=8):
        """The window layers' ring: the cheapest (r, w, S) with win + spare .. win + r w entries"""
        out = []
        for r in range(1, self.rows + 1):
            for S in range(1, slots + 1):
                w = -(-(win + spare) // (r * S))
                if w <= PG and r * w >= r * w * S - win: out.append((self(r, w, S), r, w, S))
        return min(out), sorted(out)


def grow(cost, total, w0, f, ahead):
    """One plan: start with w0 pages of the first row; a widening adds the part f of the columns, a deepening the part f of the slots; `ahead`: the shape aimed at holds so many times the positions so far."""
    r, w, n = 1, w0, 1
    segs, have = [(0, 1, 0, w, 1)], w
    slots = -(-total // (cost.rows * PG))
    while have < total:
        opts = []
        if n < slots: opts.append((r, w, min(slots, n + max(1, int(n * f)))))
        if w < PG: opts.append((r, PG if w * (1 + f) > .93 * PG else int(w * (1 + f)), n))
        if r < cost.rows: opts.append((r + 1, w, n))
        _, br, bw, bn = cost.best(min(total, int(have * ahead)))
        r2, w2, n2 = min(opts, key=lambda o: (max(0, o[0] - br) * 2 + max(0, o[1] - bw) / 24 + max(0, o[2] - bn), cost(*o) / (o[0] * o[1] * o[2])))
        new = (0, r, 0, w, n2 - n) if n2 > n else (0, r, w, w2, n) if w2 > w else (r, r2, 0, w, n)
        if segs[-1][:4] == new[:4]: segs[-1] = (*new[:4], segs[-1][4] + new[4])          # the same pages again
        else: segs.append(new)
        r, w, n = r2, w2, n2
        have = r * w * n
    return segs


CHECK = [int(40 * 1.25 ** i) for i in range(37)]                 # positions at which a plan is judged, evenly in the logarithm


def excess(cost, segs):
    """mean of (cost / cheapest possible) - 1 over CHECK, by the pages and slots that are really in use"""
    out = []
    for T in CHECK:
        at, r, w, n = 0, 0, 0, np.zeros((cost.rows, PG), int)
        for a, b, c, d, k in segs:
            r, w = max(r, b), max(w, d)
            full = min(k, -(-(T - at) // ((b - a) * (d - c))))
            n[a:b, c:d] += full
            at += (b - a) * (d - c) * k
            if at >= T: break
        out.append(cost(r, w, int(n.max())) / cost.low[T])
    return float(np.mean(out)) - 1, max(out) - 1


def plan(cost, total, most=NSEG):
    """the best plan of at most `most` segments among those `grow` makes"""
    cost.low = {T: cost.best(T)[0] for T in CHECK}
    best = None
    for w0 in (24, 32, 48, 64):
        for f in (.25, .35, .5, .7, 1.0):
            for ahead in (1.3, 1.6, 2.0, 2.5):
                s = grow(cost, total, w0, f, ahead)
                if len(s) <= most:
                    x = excess(cost, s)
                    if best is None or x < best[0]: best = (x, s)
    return best[1], best[0]


def fills(rows=(2, 3)):
    """{page rows: dict(segs, ring, win)}: what ref/pool_engine.Fill takes. The ring is gen/shape.Pool's."""
    return {n: dict(segs=plan(Cost(n), Pool(n).positions)[0], ring=Pool(n).ring, win=WINDOW) for n in rows}


def times(order, positions=(100, 300, 1000, 2500, 8000, 16000, 32000, 64000, 130500)):
    """cycles of a window and a global layer's step and of all attention layers of a token, with so many positions"""
    f = {int(r): (Fill("wg", o["segs"], o["ring"], o["win"]), Cost(int(r)).far) for r, o in order.items()}
    print("positions | window layer, 2 page rows: slots, cycles | global | window, 3 page rows | global | all 52 attention layers of a token")
    for T in positions:
        t = {}
        for r, (fill, far) in f.items():
            for kind in "wg":
                n = (fill.table(T - 1, kind)[0] >= 0).sum(2).max(0)                         # per rank
                t[r, kind] = int(n.max()), max(page(int(v)) + COLUMN * far[i + 1] for i, v in enumerate(n) if v) + ROW * (fill.active(T - 1, kind) - 1)
        total = sum(t[r, "g" if is_global(l) else "w"][1] for a, b, r in REGIONS for l in range(a, b))
        print(f"{T:9,} | " + " | ".join(f"{t[r, k][0]:3}, {t[r, k][1]:6,.0f}" for r in (2, 3) for k in "wg") + f" | {total:9,.0f}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("--rows", type=int); a.add_argument("--json"); a.add_argument("--times", metavar="FILE"); a = a.parse_args()
    if a.times: times(json.loads(Path(a.times).read_text())); return
    for rows in (a.rows,) if a.rows else (2, 3):
        c, p = Cost(rows), Pool(rows)
        segs, ex = plan(c, p.positions)
        (rc, *best), others = c.ring()
        print(f"\n{rows} page rows: {len(segs)} segments, {sum((b - x) * (d - y) * n for x, b, y, d, n in segs):,} positions; on average {100 * ex[0]:.1f} % above the cheapest possible shape (at most {100 * ex[1]:.0f} %)")
        print("  segments", ",".join(":".join(map(str, s)) for s in segs))
        print(f"  window ring (gen/shape.py) {p.ring[0]} rows x {p.ring[1]} pages x {p.ring[2]} slots = {p.entries} entries, cost {c(*p.ring):.0f};  the cheapest by this model: " +
              ", ".join(f"{r}x{w}x{s}: {v:.0f}" for v, r, w, s in others[:5]))
        if tuple(best) != p.ring: print(f"  NOTE: the model prefers {tuple(best)}")
        for T in (50, 100, 200, 400, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 131072):
            v, r, w, n = c.best(T)
            print(f"  {T:7,} positions: cheapest shape {r} rows x {w} pages x {n} slots, cost {v:.0f}")
    if a.json:
        Path(a.json).write_text(json.dumps(fills()) + "\n")
        print("written:", a.json)


if __name__ == "__main__": main()
